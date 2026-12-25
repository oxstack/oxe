//! Weight store: every tensor the plan reads, in one arena laid out by `arena_layout`.
//!
//! - Quantised matmul weights (Q3_K/Q4_K/Q5_K/Q6_K 8-row, Q8_0 4-row) are repacked into ggml's
//!   interleaved layouts, per expert for 3-D tensors (`[expert][row-group][block]`).
//! - F32 tensors are copied, the token embedding is copied row-major (raw quantised rows).
//!
//! Backing (M2 item 4): the arena is a FILE. On the first load of a model the repacked arena
//! is written once to `~/.cache/local-ai/snapdragon-engine/<model-sha256>-<engine-id>.bin`
//! (temp file + fsync + rename, then a full checksum verification read from disk); later
//! loads map that file read-only, check its header and a random sample of tensor checksums,
//! and never touch the GGUF again. The source GGUF's pages are released (madvise + fadvise
//! DONTNEED) as each tensor is repacked. `Backing::Anon` copies the cache file into an
//! anonymous THP-advised arena instead (the M0 configuration, for A/B speed runs).
//!
//! Cache location: `LoadOptions::cache_dir` (CLI `--cache-dir D`) selects the directory
//! explicitly; otherwise `$XDG_CACHE_HOME/local-ai/snapdragon-engine` (or
//! `$HOME/.cache/local-ai/snapdragon-engine`) is used. The cache is never moved or copied to
//! another volume automatically, and the opt-in fault-in (N8) only reads the existing file.
//! Fault-in is off by default; when enabled it touches every base page of the verified mapping
//! on bounded workers/chunks and reports its own phase timing.

use crate::desc::qtype;
use crate::plan::{Plan, Tid};
use gguf::{GgmlType, Gguf, TensorInfo};
use kernels_sys::QType;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Bump when the arena layout or any repack format changes.
pub const LAYOUT_VERSION: &str = "w1";
/// llama.cpp commit the vendored kernels/repack come from.
pub const KERNEL_COMMIT: &str = "ee6b9a1";
const MAGIC: &[u8; 8] = b"OXEWC001";
const HUGE: usize = 2 << 20;

/// Engine identity used in the cache key: layout version, kernel commit, build flags.
pub fn engine_id() -> String {
    format!(
        "{LAYOUT_VERSION}-{KERNEL_COMMIT}-{:08x}",
        hash_bytes(kernels_sys::KERNEL_CFLAGS.as_bytes()) as u32
    )
}

// ------------------------------------------------------------------ mappings

/// An owned memory mapping (anonymous or file), unmapped on drop.
pub struct Mapping {
    #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
    pub(crate) prompt: Option<Box<oxe_gpu::resident::Prompt>>,
    #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
    pub(crate) dma: Option<(File, PathBuf)>,
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the mapping is written only during load (disjoint ranges per item, one writer each)
// and is read-only during decode.
unsafe impl Send for Mapping {}
unsafe impl Sync for Mapping {}

impl Mapping {
    #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
    fn dma_sync(file: &File, flags: u64) -> std::io::Result<()> {
        use std::os::fd::AsRawFd;
        loop {
            // SAFETY: DMA_BUF_IOCTL_SYNC takes one u64 on this owned fd.
            if unsafe { libc::ioctl(file.as_raw_fd(), libc::_IOW::<u64>(b'b' as u32, 0), &flags) }
                == 0
            {
                return Ok(());
            }
            let err = std::io::Error::last_os_error();
            if err.kind() != std::io::ErrorKind::Interrupted {
                return Err(err);
            }
        }
    }
    #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
    pub(crate) fn imported(file: File, path: PathBuf, len: usize) -> std::io::Result<Self> {
        // The caller passes the exact length of the just-exported arena.
        let mut m = Self::file(&file, len, true)?;
        Self::dma_sync(&file, 3)?; // START | READ | WRITE
        m.dma = Some((file, path));
        Ok(m)
    }
    #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
    pub(crate) fn prompt(mut prompt: oxe_gpu::resident::Prompt) -> Result<Self, String> {
        let (ptr, len) = prompt.map().map_err(|e| e.to_string())?;
        Ok(Self {
            ptr,
            len,
            prompt: Some(Box::new(prompt)),
            dma: None,
        })
    }
    pub fn anon(len: usize, hugepages: bool) -> std::io::Result<Mapping> {
        let len = len.max(1);
        // SAFETY: anonymous private mapping; checked for MAP_FAILED.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        #[cfg(target_os = "macos")]
        let _ = hugepages;
        #[cfg(target_os = "linux")]
        if hugepages {
            // SAFETY: advisory on our own mapping.
            unsafe { libc::madvise(ptr, len, libc::MADV_HUGEPAGE) };
        }
        Ok(Mapping {
            #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
            prompt: None,
            #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
            dma: None,
            ptr: ptr as *mut u8,
            len,
        })
    }
    fn file(f: &File, len: usize, writable: bool) -> std::io::Result<Mapping> {
        use std::os::unix::io::AsRawFd;
        let prot = if writable {
            libc::PROT_READ | libc::PROT_WRITE
        } else {
            libc::PROT_READ
        };
        // SAFETY: shared mapping of a file we own; checked for MAP_FAILED.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                prot,
                libc::MAP_SHARED,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Mapping {
            #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
            prompt: None,
            #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
            dma: None,
            ptr: ptr as *mut u8,
            len,
        })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn base(&self) -> *mut u8 {
        self.ptr
    }
    fn slice(&self, off: usize, len: usize) -> &[u8] {
        assert!(off + len <= self.len);
        // SAFETY: within the mapping.
        unsafe { std::slice::from_raw_parts(self.ptr.add(off), len) }
    }
    /// Issue bounded, read-only readahead for the selected expert in our file mapping.
    #[cfg(target_os = "linux")]
    pub(crate) fn hint_expert(&self, w: &WeightRef, expert: usize, page: usize) {
        if expert >= w.n_expert || page == 0 {
            return;
        }
        let bytes = w.expert_bytes();
        let Some(start) = w
            .ptr
            .checked_sub(self.ptr as usize)
            .and_then(|off| off.checked_add(expert * bytes))
        else {
            return;
        };
        let Some(end) = start.checked_add(bytes).filter(|&end| end <= self.len) else {
            return;
        };
        let off = start - start % page;
        // SAFETY: expert * bytes <= w.bytes, the page-aligned range is in this
        // live mapping, and WILLNEED cannot change the mapped contents.
        unsafe {
            libc::madvise(self.ptr.add(off).cast(), end - off, libc::MADV_WILLNEED);
        }
    }
    fn advise(&self, advice: i32) {
        // SAFETY: advisory on our own mapping.
        unsafe { libc::madvise(self.ptr as *mut libc::c_void, self.len, advice) };
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
        if self.prompt.is_some() {
            return;
        }
        #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
        if let Some((fd, _)) = &self.dma {
            let _ = Self::dma_sync(fd, 7);
        } // END | READ | WRITE
          // SAFETY: unmapping exactly what we mapped.
        unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
    }
}

/// Back-compat alias (M0 name).
pub type AnonArena = Mapping;

// ------------------------------------------------------------------ layout

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Row-major f32.
    F32,
    /// Interleaved, `[expert][row-group][block]`.
    Packed(QType),
    /// Row-major quantised rows (token embedding).
    Raw(QType),
}

impl Layout {
    fn tag(self) -> (u8, u8) {
        let q = |q: QType| QType::STORAGE.iter().position(|&x| x == q).unwrap() as u8;
        match self {
            Layout::F32 => (0, 0),
            Layout::Packed(t) => (1, q(t)),
            Layout::Raw(t) => (2, q(t)),
        }
    }
    fn from_tag(a: u8, b: u8) -> Option<Layout> {
        let q = *QType::STORAGE.get(b as usize)?;
        match a {
            0 => Some(Layout::F32),
            1 => Some(Layout::Packed(q)),
            2 => Some(Layout::Raw(q)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WeightRef {
    pub(crate) projection: Option<std::num::NonZeroU32>,
    pub ptr: usize,
    pub layout: Layout,
    /// Row length (ggml ne0).
    pub k: usize,
    /// Rows per expert (ne1).
    pub rows: usize,
    /// Experts (ne2, 1 for 2-D).
    pub n_expert: usize,
    pub bytes: usize,
}

impl WeightRef {
    pub fn expert_bytes(&self) -> usize {
        self.bytes / self.n_expert
    }
    pub fn qtype(&self) -> QType {
        match self.layout {
            Layout::Packed(q) | Layout::Raw(q) => q,
            l => panic!("not a quantised layout: {l:?}"),
        }
    }
    pub fn is_f32(&self) -> bool {
        self.layout == Layout::F32
    }
    /// Pointer to the interleaved block of row `row` (multiple of the type's row group) of expert `e`.
    #[inline]
    #[expect(clippy::manual_is_multiple_of)]
    pub fn rows_ptr(&self, e: usize, row: usize) -> *const u8 {
        let q = self.qtype();
        // Stays a debug_assert (N1 audit, deliberately): this runs per GEMM tile in prefill;
        // promoting it needs a timing window. Layout and k are checked at load (layout_for).
        debug_assert!(matches!(self.layout, Layout::Packed(_)) && row % q.nr() == 0);
        (self.ptr + e * self.expert_bytes() + q.group_offset(row, self.k)) as *const u8
    }
    #[inline]
    pub fn f32(&self) -> *const f32 {
        // N1 (audit): a real check; a wrong layout here reads quantised bytes as floats.
        assert!(
            self.layout == Layout::F32,
            "f32() on a {:?} tensor",
            self.layout
        );
        self.ptr as *const f32
    }
    /// F32 tensor as a slice (all experts).
    #[expect(clippy::manual_is_multiple_of)]
    pub fn f32_slice(&self) -> &[f32] {
        assert!(
            self.layout == Layout::F32,
            "f32_slice() on a {:?} tensor",
            self.layout
        );
        // N1 (audit): from_raw_parts needs an aligned pointer and a whole number of floats.
        assert!(
            self.ptr % std::mem::align_of::<f32>() == 0,
            "F32 tensor at unaligned offset {:#x}",
            self.ptr
        );
        assert!(
            self.bytes % 4 == 0,
            "F32 tensor of {} bytes is not a whole number of floats",
            self.bytes
        );
        // SAFETY: the tensor's own read-only arena range, checked aligned and sized above.
        unsafe { std::slice::from_raw_parts(self.ptr as *const f32, self.bytes / 4) }
    }
}

#[expect(clippy::manual_is_multiple_of)]
fn layout_for(t: &TensorInfo, embd: bool) -> Result<Layout, String> {
    if t.ty == GgmlType::F32 {
        return Ok(Layout::F32);
    }
    let q = qtype(t.ty)
        .ok_or_else(|| format!("{}: type {} has no projection kernel", t.name, t.ty.name()))?;
    if embd {
        if t.shape
            .first()
            .is_none_or(|&k| k == 0 || k % q.qk() as u64 != 0)
        {
            return Err(format!("{}: incomplete embedding block", t.name));
        }
        return Ok(Layout::Raw(q));
    }
    if t.shape.len() < 2 || t.shape[1] % q.nr() as u64 != 0 || t.shape[0] % q.qk() as u64 != 0 {
        return Err(format!(
            "{}: shape {:?} cannot be {}-row repacked",
            t.name,
            t.shape,
            q.nr()
        ));
    }
    Ok(Layout::Packed(q))
}

/// Geometry `k x rows x n_expert` of a tensor, checked against its byte size (REVIEW-v0.1.1 S1):
/// the kernels address rows by this shape, so a size that does not match it would read past
/// the tensor (a crafted file).
fn checked_geometry(t: &TensorInfo) -> Result<(usize, usize, usize, usize), String> {
    let bad = || {
        format!(
            "{}: shape {:?} does not match its {} data bytes",
            t.name,
            t.shape,
            t.bytes()
        )
    };
    let (_, blk, size) = t.ty.info().ok_or_else(bad)?;
    let k = t.shape.first().copied().unwrap_or(0);
    let rows = t.shape.get(1).copied().unwrap_or(1);
    let n_expert = t.shape.get(2).copied().unwrap_or(1);
    if k == 0
        || rows == 0
        || n_expert == 0
        || k % blk != 0
        || t.shape.iter().skip(3).any(|&d| d != 1)
    {
        return Err(bad());
    }
    let want = (k / blk)
        .checked_mul(size)
        .and_then(|r| r.checked_mul(rows))
        .and_then(|r| r.checked_mul(n_expert));
    let want = match want {
        Some(w) if Some(w) == t.checked_bytes() => w,
        _ => return Err(bad()),
    };
    let u = |x: u64| usize::try_from(x).map_err(|_| bad());
    Ok((u(k)?, u(rows)?, u(n_expert)?, u(want)?))
}

fn make_ref(t: &TensorInfo, embd: bool, ptr: usize) -> Result<WeightRef, String> {
    let (k, rows, n_expert, bytes) = checked_geometry(t)?;
    Ok(WeightRef {
        projection: None,
        ptr,
        layout: layout_for(t, embd)?,
        k,
        rows,
        n_expert,
        bytes,
    })
}

/// Arena offsets: tensors >= 2 MiB start on a 2 MiB boundary, smaller ones on 4 KiB.
/// Checked arithmetic: every `(off, bytes)` lies inside the returned total.
fn arena_layout(tensors: &[TensorInfo], ids: &[Tid]) -> Result<(Vec<(Tid, usize)>, usize), String> {
    let over = || "weight arena size overflows".to_string();
    let up = |x: usize, a: usize| x.checked_add(a - 1).map(|v| v / a * a);
    let mut off = 0usize;
    let mut out = Vec::new();
    for &id in ids {
        let b =
            usize::try_from(tensors[id].checked_bytes().ok_or_else(over)?).map_err(|_| over())?;
        let align = if b >= HUGE { HUGE } else { 4096 };
        off = up(off, align).ok_or_else(over)?;
        out.push((id, off));
        off = off.checked_add(b).ok_or_else(over)?;
    }
    Ok((out, up(off, HUGE).ok_or_else(over)?))
}

// ------------------------------------------------------------------ hashing

/// Fast non-cryptographic 64-bit checksum (4 independent lanes over u64 words).
pub fn hash_bytes(b: &[u8]) -> u64 {
    const K: [u64; 4] = [
        0x9E3779B97F4A7C15,
        0xC2B2AE3D27D4EB4F,
        0x165667B19E3779F9,
        0xD6E8FEB86659FD93,
    ];
    let mut h = [
        0x243F6A8885A308D3u64,
        0x13198A2E03707344,
        0xA4093822299F31D0,
        0x082EFA98EC4E6C89,
    ];
    let words = b.len() / 32;
    for i in 0..words {
        for l in 0..4 {
            let w = u64::from_le_bytes(b[i * 32 + l * 8..i * 32 + l * 8 + 8].try_into().unwrap());
            h[l] = (h[l] ^ w).wrapping_mul(K[l]).rotate_left(31);
        }
    }
    let mut x = (b.len() as u64).wrapping_mul(K[0]);
    for &v in &b[words * 32..] {
        x = (x ^ v as u64).wrapping_mul(K[1]).rotate_left(17);
    }
    for (l, v) in h.iter().enumerate() {
        x = (x ^ v).wrapping_mul(K[l]).rotate_left(23);
    }
    x ^ (x >> 29)
}

fn combine(acc: u64, h: u64) -> u64 {
    (acc ^ h).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(27)
}

// ------------------------------------------------------------------ cache file

#[derive(Clone, Debug)]
struct Entry {
    name: String,
    layout: Layout,
    k: u64,
    rows: u64,
    n_expert: u64,
    off: u64,
    bytes: u64,
    hash: u64,
}

#[derive(Clone, Debug)]
struct CacheHeader {
    engine_id: String,
    model_sha: String,
    model_bytes: u64,
    data_off: u64,
    total: u64,
    entries: Vec<Entry>,
}

struct W(Vec<u8>);
impl W {
    fn u8(&mut self, v: u8) {
        self.0.push(v)
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes())
    }
    fn s(&mut self, v: &str) {
        self.u64(v.len() as u64);
        self.0.extend_from_slice(v.as_bytes())
    }
}
struct R<'a>(&'a [u8], usize);
impl R<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        if self.1 + n > self.0.len() {
            return Err("cache header truncated".into());
        }
        let s = &self.0[self.1..self.1 + n];
        self.1 += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn s(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        if n > 1 << 20 {
            return Err("cache header string too long".into());
        }
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| "bad utf8 in cache header".into())
    }
}

impl CacheHeader {
    fn encode(&self) -> Vec<u8> {
        let mut w = W(Vec::new());
        w.0.extend_from_slice(MAGIC);
        w.s(&self.engine_id);
        w.s(&self.model_sha);
        w.u64(self.model_bytes);
        w.u64(self.data_off);
        w.u64(self.total);
        w.u64(self.entries.len() as u64);
        for e in &self.entries {
            w.s(&e.name);
            let (a, b) = e.layout.tag();
            w.u8(a);
            w.u8(b);
            for v in [e.k, e.rows, e.n_expert, e.off, e.bytes, e.hash] {
                w.u64(v);
            }
        }
        let h = hash_bytes(&w.0);
        w.u64(h);
        let mut out = (w.0.len() as u64 + 8).to_le_bytes().to_vec();
        out.extend_from_slice(&w.0);
        out
    }
    fn decode(buf: &[u8]) -> Result<CacheHeader, String> {
        if buf.len() < 8 {
            return Err("cache header truncated".into());
        }
        let n = u64::from_le_bytes(buf[..8].try_into().unwrap()) as usize;
        if n < 16 || n > buf.len() {
            return Err("cache header length invalid".into());
        }
        let body = &buf[8..n];
        let (data, hb) = body.split_at(body.len() - 8);
        if hash_bytes(data) != u64::from_le_bytes(hb.try_into().unwrap()) {
            return Err("cache header checksum mismatch".into());
        }
        let mut r = R(data, 0);
        if r.take(8)? != MAGIC {
            return Err("not an oxe weight cache (magic)".into());
        }
        let engine_id = r.s()?;
        let model_sha = r.s()?;
        let model_bytes = r.u64()?;
        let data_off = r.u64()?;
        let total = r.u64()?;
        let ne = r.u64()? as usize;
        let mut entries = Vec::with_capacity(ne);
        for _ in 0..ne {
            let name = r.s()?;
            let (a, b) = (r.u8()?, r.u8()?);
            let layout = Layout::from_tag(a, b).ok_or("bad layout tag")?;
            let mut v = [0u64; 6];
            for x in v.iter_mut() {
                *x = r.u64()?;
            }
            entries.push(Entry {
                name,
                layout,
                k: v[0],
                rows: v[1],
                n_expert: v[2],
                off: v[3],
                bytes: v[4],
                hash: v[5],
            });
        }
        Ok(CacheHeader {
            engine_id,
            model_sha,
            model_bytes,
            data_off,
            total,
            entries,
        })
    }
}

/// The cache directory (created 0700 if missing; must be ours and not group/other-writable).
pub fn cache_dir(override_dir: Option<&Path>) -> Result<PathBuf, String> {
    let dir = match override_dir {
        Some(d) => d.to_path_buf(),
        None => {
            let base = std::env::var_os("XDG_CACHE_HOME")
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
                .ok_or("no HOME")?;
            base.join("local-ai/snapdragon-engine")
        }
    };
    if !dir.exists() {
        std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
            .map_err(|e| e.to_string())?;
    }
    let md = std::fs::symlink_metadata(&dir).map_err(|e| e.to_string())?;
    // SAFETY: trivial libc call.
    let uid = unsafe { libc::getuid() };
    if !md.is_dir() || md.uid() != uid || md.mode() & 0o022 != 0 {
        return Err(format!("unsafe cache dir {} (must be a directory owned by the current user, not group/other-writable)", dir.display()));
    }
    Ok(dir)
}

/// SHA-256 of the model file, computed once with `sha256sum` and remembered in
/// `<cache>/sha256-index.tsv` keyed by (dev, inode, size, mtime, ctime). `OXE_MODEL_SHA256`
/// overrides.
pub fn model_sha256(path: &Path, dir: &Path) -> Result<String, String> {
    model_sha256_opt(path, dir, true)
}

/// [`model_sha256`]; `from_env` false ignores `OXE_MODEL_SHA256` (a file that is not the model).
pub fn model_sha256_opt(path: &Path, dir: &Path, from_env: bool) -> Result<String, String> {
    if let Ok(s) = std::env::var("OXE_MODEL_SHA256")
        .map_err(|_| ())
        .and_then(|s| if from_env { Ok(s) } else { Err(()) })
    {
        if s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()) {
            return Ok(s.to_ascii_lowercase());
        }
        return Err("OXE_MODEL_SHA256 must be 64 hex digits".into());
    }
    let md = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let key = format!(
        "{} {} {} {}.{} {}.{}",
        md.dev(),
        md.ino(),
        md.size(),
        md.mtime(),
        md.mtime_nsec(),
        md.ctime(),
        md.ctime_nsec()
    );
    let index = dir.join("sha256-index.tsv");
    if let Ok(s) = std::fs::read_to_string(&index) {
        for line in s.lines() {
            if let Some((k, rest)) = line.split_once('\t') {
                if k == key {
                    if let Some(sha) = rest.split('\t').next() {
                        return Ok(sha.to_string());
                    }
                }
            }
        }
    }
    eprintln!(
        "load: computing sha256 of {} (once; cached in {})",
        path.display(),
        index.display()
    );
    let out = std::process::Command::new("sha256sum")
        .arg(path)
        .output()
        .map_err(|e| format!("sha256sum: {e}"))?;
    if !out.status.success() {
        return Err("sha256sum failed".into());
    }
    let sha = String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_string();
    if sha.len() != 64 {
        return Err("sha256sum: unexpected output".into());
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(&index)
        .map_err(|e| e.to_string())?;
    let _ = writeln!(f, "{key}\t{sha}\t{}", path.display());
    Ok(sha)
}

// ------------------------------------------------------------------ load timing

/// Monotonic source for load phase timings. Tests use a deterministic fixture clock.
pub trait Clock {
    fn now(&self) -> Duration;
}

/// The real clock: elapsed time since the load started.
pub struct MonotonicClock {
    t0: Instant,
}

impl MonotonicClock {
    pub fn new() -> Self {
        Self { t0: Instant::now() }
    }
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for MonotonicClock {
    fn now(&self) -> Duration {
        self.t0.elapsed()
    }
}

/// One recorded load phase: `[start, end)` on the load clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseSpan {
    pub label: &'static str,
    pub start: Duration,
    pub end: Duration,
}

impl PhaseSpan {
    pub fn seconds(&self) -> f64 {
        self.end.saturating_sub(self.start).as_secs_f64()
    }
    fn overlaps(&self, o: &PhaseSpan) -> bool {
        self.start < o.end && o.start < self.end
    }
}

/// Phase timings of one load. A span that intersects another span is labelled `overlapping`
/// and is never added into [`LoadTimingReport::exclusive_total`]: overlapping work is not
/// summed into a duration claim.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadTimingReport {
    pub spans: Vec<PhaseSpan>,
}

impl LoadTimingReport {
    /// Does span `i` intersect any other recorded span?
    pub fn overlapping(&self, i: usize) -> bool {
        let s = &self.spans[i];
        self.spans
            .iter()
            .enumerate()
            .any(|(j, o)| j != i && s.overlaps(o))
    }
    /// Sum of the spans that overlap nothing (exclusive phases only).
    pub fn exclusive_total(&self) -> Duration {
        self.spans
            .iter()
            .enumerate()
            .filter(|(i, _)| !self.overlapping(*i))
            .map(|(_, s)| s.end.saturating_sub(s.start))
            .sum()
    }
    /// First start to last end.
    pub fn wall(&self) -> Duration {
        match (
            self.spans.iter().map(|s| s.start).min(),
            self.spans.iter().map(|s| s.end).max(),
        ) {
            (Some(a), Some(b)) => b.saturating_sub(a),
            _ => Duration::ZERO,
        }
    }
    /// One line per span: `label 0.001 s exclusive|overlapping`.
    pub fn lines(&self) -> Vec<String> {
        (0..self.spans.len())
            .map(|i| {
                let s = &self.spans[i];
                format!(
                    "{} {:.3} s {}",
                    s.label,
                    s.seconds(),
                    if self.overlapping(i) {
                        "overlapping"
                    } else {
                        "exclusive"
                    }
                )
            })
            .collect()
    }
}

/// Records [`PhaseSpan`]s on a [`Clock`].
pub struct LoadTiming<C: Clock> {
    clock: C,
    spans: Vec<PhaseSpan>,
}

impl<C: Clock> LoadTiming<C> {
    pub fn new(clock: C) -> Self {
        Self {
            clock,
            spans: Vec::new(),
        }
    }
    pub fn now(&self) -> Duration {
        self.clock.now()
    }
    /// Close a phase that started at `start` (the clock's current time is its end).
    pub fn record(&mut self, label: &'static str, start: Duration) {
        self.spans.push(PhaseSpan {
            label,
            start,
            end: self.clock.now(),
        });
    }
    pub fn finish(self) -> LoadTimingReport {
        LoadTimingReport { spans: self.spans }
    }
}

// ------------------------------------------------------------------ fault-in

/// Base page size used for fault-in coverage (touching one byte in a base page faults the
/// whole page in, including a huge page's base pages).
const FAULT_IN_PAGE: usize = 4096;
/// Bounded fault-in: at most this many workers and this many bytes per chunk.
pub const FAULT_IN_MAX_THREADS: usize = 4;
pub const FAULT_IN_MAX_CHUNK: usize = 4 << 20;

/// Opt-in bounded read-only fault-in of the verified weight mapping (N8). Default off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaultIn {
    pub threads: usize,
    pub chunk: usize,
}

impl FaultIn {
    /// Clamp to the bounded worker/chunk counts: 1..=4 workers, 4 KiB..=4 MiB per chunk,
    /// page-aligned so chunks partition whole pages.
    pub fn new(threads: usize, chunk: usize) -> Self {
        Self {
            threads: threads.clamp(1, FAULT_IN_MAX_THREADS),
            chunk: chunk.clamp(FAULT_IN_PAGE, FAULT_IN_MAX_CHUNK) & !(FAULT_IN_PAGE - 1),
        }
    }
}

/// Chunk plan: `chunks()` chunks of at most `chunk` bytes covering `len` exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FaultInPlan {
    len: usize,
    chunk: usize,
}

impl FaultInPlan {
    fn new(len: usize, chunk: usize) -> Self {
        Self {
            len,
            chunk: chunk.clamp(FAULT_IN_PAGE, FAULT_IN_MAX_CHUNK) & !(FAULT_IN_PAGE - 1),
        }
    }
    fn chunks(&self) -> usize {
        self.len.div_ceil(self.chunk)
    }
    fn chunk(&self, i: usize) -> (usize, usize) {
        let off = i * self.chunk;
        (off, self.chunk.min(self.len - off))
    }
    fn pages(&self) -> usize {
        self.len.div_ceil(FAULT_IN_PAGE)
    }
}

/// What a fault-in covered. `skipped` is set for an anonymous arena, which the chunked copy
/// already made resident.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaultInReport {
    pub bytes: u64,
    pub chunks: u64,
    pub pages: u64,
    pub threads: usize,
    pub chunk: usize,
    pub skipped: bool,
}

/// Touch every base page of `m` once, in bounded chunks on bounded workers, so the verified
/// mapping is resident before decode. Read-only: nothing is written. `cancel` is checked
/// before each chunk; a cancelled fault-in returns an error and publishes nothing.
fn fault_in_mapping(
    m: &Mapping,
    fi: FaultIn,
    cancel: Option<&AtomicBool>,
) -> Result<FaultInReport, String> {
    let plan = FaultInPlan::new(m.len(), fi.chunk);
    let next = AtomicUsize::new(0);
    let pages = AtomicU64::new(0);
    let cancelled = AtomicBool::new(false);
    let base = m.base() as usize;
    std::thread::scope(|s| {
        for _ in 0..fi.threads {
            s.spawn(|| loop {
                if cancel.is_some_and(|c| c.load(Relaxed)) {
                    cancelled.store(true, Relaxed);
                    break;
                }
                let i = next.fetch_add(1, Relaxed);
                if i >= plan.chunks() {
                    break;
                }
                let (off, len) = plan.chunk(i);
                let mut p = off;
                while p < off + len {
                    // SAFETY: p is inside the mapping; a volatile read keeps the touch.
                    unsafe { std::ptr::read_volatile((base + p) as *const u8) };
                    p += FAULT_IN_PAGE;
                }
                pages.fetch_add(len.div_ceil(FAULT_IN_PAGE) as u64, Relaxed);
            });
        }
    });
    if cancelled.load(Relaxed) {
        return Err("fault-in cancelled".into());
    }
    let touched = pages.load(Relaxed);
    if touched != plan.pages() as u64 {
        return Err(format!(
            "fault-in touched {touched} pages, expected {}",
            plan.pages()
        ));
    }
    Ok(FaultInReport {
        bytes: m.len() as u64,
        chunks: plan.chunks() as u64,
        pages: touched,
        threads: fi.threads,
        chunk: fi.chunk,
        skipped: false,
    })
}

/// Fault-in a file-backed mapping after re-checking that the file still covers it: a cache
/// file truncated after the mapping was made is refused here instead of faulting into SIGBUS.
fn fault_in_file_mapping(
    m: &Mapping,
    f: &File,
    fi: FaultIn,
    cancel: Option<&AtomicBool>,
) -> Result<FaultInReport, String> {
    let flen = f
        .metadata()
        .map_err(|e| format!("fault-in stat: {e}"))?
        .len();
    if flen < m.len() as u64 {
        return Err(format!(
            "cache file is {flen} bytes but the verified mapping is {}; refusing fault-in",
            m.len()
        ));
    }
    fault_in_mapping(m, fi, cancel)
}

// ------------------------------------------------------------------ store

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing {
    /// mmap the cache file read-only (default).
    File,
    /// copy the cache file into an anonymous THP-advised arena.
    Anon,
}

/// Minimum RAM headroom above the weight file size required before auto-selecting
/// [`Backing::Anon`] (2 MiB `MADV_HUGEPAGE` anonymous arena) for THP TLB reach.
pub const AUTO_THP_HEADROOM_BYTES: u64 = 2 << 30;

#[cfg(target_os = "linux")]
fn mini_read_budget(available: Option<u64>, len: usize, page: usize) -> usize {
    let bytes = available
        .unwrap_or_default()
        .saturating_sub(AUTO_THP_HEADROOM_BYTES);
    let limit = usize::try_from(bytes).unwrap_or(usize::MAX).min(len);
    limit.checked_div(page).unwrap_or_default() * page
}

/// Linux `MemAvailable` in bytes from `/proc/meminfo`, if readable.
#[cfg(target_os = "linux")]
pub fn mem_available_bytes() -> Option<u64> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_mem_available_bytes(&txt)
}

#[cfg(target_os = "macos")]
pub fn mem_available_bytes() -> Option<u64> {
    sched::available_memory().ok()
}
#[cfg(any(test, target_os = "linux"))]
fn parse_mem_available_bytes(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

/// Resolve `(Backing, thp_collapse)` for `model`:
/// - Explicit `OXE_WEIGHTS` or `OXE_WEIGHTS_BACKING` (`file` | `anon`) always wins.
/// - `OXE_THP=0` disables THP (`Backing::File`, `thp_collapse: false`).
/// - Otherwise, when the model file is >= 2 MiB and `MemAvailable` has at least
///   [`AUTO_THP_HEADROOM_BYTES`] (2 GiB) headroom above the file size, select [`Backing::Anon`]
///   (chunked copy + `POSIX_FADV_DONTNEED` + `MADV_HUGEPAGE` -> 2 MiB `AnonHugePages` without
///   double-counting page cache); else keep [`Backing::File`] with advisory `thp_collapse: true`.
pub fn resolve_thp_backing(model: &Path) -> Result<(Backing, bool), String> {
    let thp_on = std::env::var("OXE_THP")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);
    let explicit = std::env::var("OXE_WEIGHTS")
        .ok()
        .or_else(|| std::env::var("OXE_WEIGHTS_BACKING").ok());
    let file_bytes = std::fs::metadata(model).map(|m| m.len()).unwrap_or(0);
    resolve_thp_backing_with(
        explicit.as_deref(),
        thp_on,
        file_bytes,
        mem_available_bytes(),
    )
}

pub fn resolve_thp_backing_with(
    explicit: Option<&str>,
    thp_on: bool,
    file_bytes: u64,
    mem_avail: Option<u64>,
) -> Result<(Backing, bool), String> {
    if let Some(raw) = explicit {
        return match raw.trim() {
            "anon" => Ok((Backing::Anon, false)),
            "file" => Ok((Backing::File, thp_on)),
            x => Err(format!("--oxe-weights {x}: file|anon")),
        };
    }
    if !thp_on {
        return Ok((Backing::File, false));
    }
    let enough_ram = file_bytes >= HUGE as u64
        && mem_avail.is_some_and(|a| a >= file_bytes.saturating_add(AUTO_THP_HEADROOM_BYTES));
    if enough_ram {
        Ok((Backing::Anon, false))
    } else {
        Ok((Backing::File, true))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verify {
    /// header + a random sample of tensor checksums (default on a warm load).
    Sample,
    /// every tensor checksum.
    Full,
    None,
}

/// One launch-time decision for the automatic MiniCPM5 companion and its target.
/// Keep the normal 2 GiB THP margin plus 1 GiB for the companion and its KV
/// (823 + 80 MiB on the measured Air). A large context alone cannot opt in.
#[derive(Clone, Copy, Debug)]
pub struct TightMiniCpm5(u64);

impl TightMiniCpm5 {
    pub fn detect(desc: &crate::desc::ModelDesc, target: &Gguf) -> Option<Self> {
        if !cfg!(target_os = "linux") || desc.is_dense() {
            return None;
        }
        Self::select(
            desc.arch_kind(),
            desc.n_expert,
            target.file_bytes,
            mem_available_bytes,
        )
    }

    /// A launch decision must never apply to a different architecture or size.
    pub fn matches(self, target: &Gguf) -> bool {
        self.0 == target.file_bytes && target.header.architecture() == Some("minicpm5_moe")
    }

    pub(crate) fn select(
        arch: crate::desc::Arch,
        experts: usize,
        file: u64,
        available: impl FnOnce() -> Option<u64>,
    ) -> Option<Self> {
        if arch != crate::desc::Arch::MiniCpm5Moe || experts == 0 {
            return None;
        }
        let budget = available()?.saturating_sub(AUTO_THP_HEADROOM_BYTES + (1 << 30));
        (file > budget).then_some(Self(file))
    }
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// Only the pressure-selected target skips whole-file readahead.
    pub tight_mini: Option<TightMiniCpm5>,
    pub backing: Backing,
    pub verify: Verify,
    pub threads: usize,
    pub cache_dir: Option<PathBuf>,
    pub progress: bool,
    /// MADV_HUGEPAGE + MADV_COLLAPSE attempt on the file mapping (needs file THP support).
    pub thp_collapse: bool,
    /// mlock the arena after loading; failure is an error (never silently unlocked)
    pub mlock: bool,
    /// `OXE_MODEL_SHA256` names THIS file (the target model). False for any other file loaded with
    /// these options (a sidecar MTP head): its sha is computed from its own bytes, so its weight
    /// cache and the session identity carry the head's sha (W4-4 b).
    pub sha_from_env: bool,
    /// Opt-in bounded read-only fault-in of the verified mapping (N8). `None` (default) leaves
    /// the load exactly as before: pages are faulted in by the first decode that reads them.
    pub fault_in: Option<FaultIn>,
    /// Cooperative cancellation for the opt-in fault-in (checked before each chunk). A cancelled
    /// load returns an error before any weight pointer is published.
    pub cancel: Option<Arc<AtomicBool>>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions {
            backing: Backing::File,
            verify: Verify::Sample,
            threads: 8,
            cache_dir: None,
            progress: true,
            thp_collapse: false,
            mlock: false,
            sha_from_env: true,
            tight_mini: None,
            fault_in: None,
            cancel: None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct LoadInfo {
    #[cfg(target_os = "linux")]
    pub(crate) hint_page: usize,
    pub cache_path: String,
    pub cache_hit: bool,
    pub built_seconds: f64,
    pub verify_seconds: f64,
    pub verified_tensors: usize,
    pub backing: String,
    pub model_sha256: String,
    /// Phase timings of this load (exclusive/overlapping labels; see [`LoadTimingReport`]).
    pub timing: LoadTimingReport,
    /// The opt-in fault-in report, when fault-in was requested.
    pub fault_in: Option<FaultInReport>,
}

pub struct WeightStore {
    pub(crate) sidecar: Option<Box<Sidecar>>,
    pub refs: Vec<Option<WeightRef>>,
    pub arena: Mapping,
    /// Offset of the data region inside `arena` (header for file backing).
    pub data_off: usize,
    pub embd_row_bytes: usize,
    pub load_seconds: f64,
    pub repacked_bytes: u64,
    pub info: LoadInfo,
    // CPU allocations own native expert bytes independently of any DSP session.
    // No pointer is published until every selected tensor has been staged.
    shared_experts: Vec<(Tid, oxn::shared_memory::SharedMemory)>,
}

pub(crate) struct Sidecar {
    image: gguf::oxe2::DenseImage,
    count: usize,
    streaming: AtomicBool,
    panel_lanes: usize,
    // Whole pages inside the corresponding immutable native cache tensors.
    packed_pages: Vec<std::ops::Range<usize>>,
}

// Keep a single weight layout throughout an adaptive verify sequence.
// Switching on every small/large step would repeatedly discard and refault
// both mappings. The X1 resident kernels win above these continuous ranges
// (see docs/lab-notes/X-ELITE-WAVE7-OXE2-LIVE.md).
pub(crate) fn is_x1_elite(compatible: &[u8]) -> bool {
    compatible.split(|&b| b == 0).any(|s| s == b"qcom,x1e80100")
}

fn panel_lanes(compatible: &[u8], q6_only: bool) -> usize {
    if is_x1_elite(compatible) {
        if q6_only {
            4
        } else {
            2
        }
    } else {
        16
    }
}

fn sidecar_image(
    g: &Gguf,
    explicit: Option<&Path>,
) -> Result<Option<gguf::oxe2::DenseImage>, String> {
    let mode = std::env::var("OXE_OXE2_SIDECAR").unwrap_or_else(|_| "auto".into());
    let required = match mode.as_str() {
        "off" => return Ok(None),
        "on" => true,
        "auto" => explicit.is_some(),
        _ => return Err("OXE_OXE2_SIDECAR must be auto, on or off".into()),
    };
    if !required
        && (!kernels_sys::fused::enabled() || !g.path.extension().is_some_and(|s| s == "gguf"))
    {
        return Ok(None);
    }
    let path = explicit
        .map(Path::to_path_buf)
        .unwrap_or_else(|| g.path.with_extension("oxe2"));
    if !required && !path.is_file() {
        return Ok(None);
    }
    match gguf::oxe2::DenseImage::open(&path, g) {
        Ok(image) if kernels_sys::fused::enabled() => Ok(Some(image)),
        Ok(_) => Ok(None),
        Err(e) if required => Err(format!("{}: {e}", path.display())),
        Err(e) => {
            eprintln!("load: ignoring {} ({e})", path.display());
            Ok(None)
        }
    }
}

impl Sidecar {
    pub(crate) fn gate_up(
        &self,
        g: &WeightRef,
        u: &WeightRef,
        rows: std::ops::Range<usize>,
        acts: &[&[u8]],
        outs: &mut [&mut [f32]],
    ) -> bool {
        // The X1 two-lane i8mm path has a different cost model.
        if !self.streaming.load(Relaxed)
            || (acts.len() == 2 && self.panel_lanes < 16)
            || outs.len() > 2
            || outs.iter().any(|y| y.len() != rows.len())
        {
            return false;
        }
        let lookup = |w: &WeightRef| self.image.matrix_at(w.projection?.get() as usize - 1);
        let (Some(gate), Some(up)) = (lookup(g), lookup(u)) else {
            return false;
        };
        // Clip both mappings at the same logical row. If either mapping
        // has a hole the caller recomputes the entire destination.
        gate.visit(rows.clone(), |a| {
            up.visit(a.rows.clone(), |b| {
                if a.rows != b.rows {
                    return false;
                }
                let start = a.rows.start - rows.start;
                let lanes = outs.len();
                let mut dst: [&mut [f32]; 2] = [&mut [], &mut []];
                for (y, row) in dst.iter_mut().zip(outs.iter_mut()) {
                    *y = &mut row[start..start + a.rows.len()];
                }
                kernels_sys::wave9::dense(&a, &b, acts, &mut dst[..lanes])
            })
        })
    }

    /// # Safety
    /// Each activation spans Q8_K(w.k) bytes and each output exclusively
    /// owns rows.len() floats. Both arrays have the same length in 2..=16.
    pub(crate) unsafe fn gemv_lanes(
        &self,
        w: &WeightRef,
        e: usize,
        rows: std::ops::Range<usize>,
        acts: &[*const u8],
        outs: &[*mut f32],
    ) -> bool {
        if !self.streaming.load(Relaxed) {
            return false;
        }
        let Some(matrix) = w
            .projection
            .and_then(|id| self.image.matrix_at(id.get() as usize - 1))
        else {
            return false;
        };
        // Geometry is validated before publishing the WeightRef. A rejected
        // chunk causes the caller to overwrite every lane from the native cache.
        let start = e * w.rows + rows.start;
        let mut a: [&[u8]; 16] = [&[]; 16];
        for (dst, &src) in a.iter_mut().zip(acts) {
            // SAFETY: caller supplies one complete activation per lane.
            *dst = unsafe { std::slice::from_raw_parts(src, kernels_sys::ActType::Q8K.bytes(w.k)) };
        }
        matrix.visit(start..start + rows.len(), |chunk| {
            let offset = chunk.rows.start - start;
            let mut y: [&mut [f32]; 16] = std::array::from_fn(|_| &mut [][..]);
            for (dst, &src) in y.iter_mut().zip(outs) {
                // SAFETY: visit clips every chunk to the requested range.
                *dst = unsafe { std::slice::from_raw_parts_mut(src.add(offset), chunk.rows.len()) };
            }
            let q4 = matches!(chunk.kind, gguf::oxe2::Kind::Q4);
            // X1 benefits from paired activations at Q4 M=2 and Q6 M=4.
            let i8mm = if self.panel_lanes < 16 {
                q4 || acts.len() == 4
            } else {
                q4 && acts.len() >= 5
            };
            kernels_sys::wave5::stream_lanes(&chunk, &a[..acts.len()], &mut y[..outs.len()], i8mm)
        })
    }

    pub(crate) fn gemv(
        &self,
        w: &WeightRef,
        e: usize,
        rows: std::ops::Range<usize>,
        act: &[u8],
        out: &mut [f32],
    ) -> bool {
        if !self.streaming.load(Relaxed) {
            return false;
        }
        let Some(matrix) = w
            .projection
            .and_then(|id| self.image.matrix_at(id.get() as usize - 1))
        else {
            return false;
        };
        // Geometry was bounded by checked_geometry when publishing the WeightRef.
        let start = e * w.rows + rows.start;
        matrix.visit(start..start + rows.len(), |chunk| {
            let range = chunk.rows.start - start..chunk.rows.end - start;
            kernels_sys::wave5::stream_gemv(&chunk, act, &mut out[range])
        })
    }
}

impl WeightStore {
    /// Under pressure, a sequential scan of the file pulls in unused experts
    /// and evicts routed pages. Warm only the dense projections shared by
    /// every token. Charge complete pages, including any partial endpoints.
    #[cfg(target_os = "linux")]
    fn warm_dense(&self, embd: Option<Tid>, cancel: Option<&AtomicBool>) -> Result<(), String> {
        let page = self.info.hint_page;
        let mut left = mini_read_budget(mem_available_bytes(), self.arena.len(), page);
        for (id, w) in self.refs.iter().enumerate() {
            let Some(w) = w else { continue };
            if w.n_expert != 1 || Some(id) == embd {
                continue;
            }
            let Some(start) = w.ptr.checked_sub(self.arena.base() as usize) else {
                continue;
            };
            let Some(end) = start
                .checked_add(w.bytes)
                .filter(|&end| end <= self.arena.len())
            else {
                continue;
            };
            let off = start - start % page;
            let len = end - off;
            let charge = len.div_ceil(page).saturating_mul(page);
            if charge > left {
                continue;
            }
            left -= charge;
            self.arena.hint_expert(w, 0, page);
            for chunk in self.arena.slice(off, len).chunks(32 << 20) {
                if cancel.is_some_and(|c| c.load(Relaxed)) {
                    return Err("fault-in cancelled".into());
                }
                for row in chunk.chunks(page) {
                    std::hint::black_box(row[0]);
                }
            }
        }
        Ok(())
    }

    fn ids(plan: &Plan) -> Vec<Tid> {
        let mut ids: Vec<Tid> = plan.tensors();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    /// Check that the kernel set covers every tensor of the plan.
    pub fn check_supported(plan: &Plan, tensors: &[TensorInfo]) -> Result<(), String> {
        for id in Self::ids(plan) {
            layout_for(&tensors[id], id == plan.embd)?;
        }
        for layer in &plan.layers {
            let crate::plan::Ffn::Dense(ffn) = &layer.ffn else {
                continue;
            };
            let down = &tensors[ffn.down];
            if down.ty == GgmlType::F32 {
                return Err(format!(
                    "{}: F32 dense down projection is not supported by decode",
                    down.name
                ));
            }
        }
        Ok(())
    }

    /// Load the plan's tensors: from the cache file if present and valid, else build it
    /// from the GGUF first. The GGUF is closed (unmapped) before this returns.
    pub fn load(g: Gguf, plan: &Plan, opt: &LoadOptions) -> Result<WeightStore, String> {
        Self::load_model(g, plan, opt, None)
    }

    pub(crate) fn load_model(
        g: Gguf,
        plan: &Plan,
        opt: &LoadOptions,
        explicit: Option<&Path>,
    ) -> Result<Self, String> {
        Self::check_supported(plan, &g.header.tensors)?;
        let Some(image) = sidecar_image(&g, explicit)? else {
            return Self::load_ids(g, Self::ids(plan), Some(plan.embd), opt, "");
        };
        let ids = Self::ids(plan);
        let compatible = std::fs::read("/proc/device-tree/compatible")
            .or_else(|_| std::fs::read("/sys/firmware/devicetree/base/compatible"))
            .unwrap_or_default();
        // MiniCPM5 on X1 faults large, disjoint expert working sets when
        // prefill and decode alternate layouts. Keep the native backing
        // policy and bit-plane head after mandatory verification above.
        if plan.desc.arch == "minicpm5_moe" && is_x1_elite(&compatible) {
            drop(image);
            if opt.progress {
                eprintln!("load: verified OXE2 v2, using native MiniCPM5 weights on X1 Elite");
            }
            return Self::load_ids(g, ids, Some(plan.embd), opt, "");
        }
        let names: Vec<_> = ids
            .iter()
            .filter_map(|&id| {
                let name = &g.header.tensors[id].name;
                image.matrix_id(name).map(|index| (id, index))
            })
            .collect();
        if names.is_empty() {
            return Self::load_ids(g, ids, Some(plan.embd), opt, "");
        }
        let mut options = opt.clone();
        options.backing = Backing::File;
        options.thp_collapse = false;
        let mut store = Self::load_ids(g, ids, Some(plan.embd), &options, "")?;
        if !options.mlock && options.fault_in.is_none() {
            // Drop native verification faults. Prefill and non-panel rows
            // can fault their packed pages back in on demand.
            store.arena.advise(libc::MADV_DONTNEED);
        }
        // The cache can be mapped on hosts with larger pages than its
        // 4 KiB tensor alignment. Never discard a neighbour's partial page.
        // SAFETY: sysconf takes no pointers and reports the host page size.
        let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
            .ok()
            .filter(|&n| n != 0)
            .ok_or("invalid host page size")?;
        let mut packed_pages: Vec<std::ops::Range<usize>> = Vec::new();
        if !options.mlock {
            for &(id, _) in &names {
                let w = store.get(id);
                let off = w.ptr - store.arena.base() as usize;
                let start = off.div_ceil(page) * page;
                let end = (off + w.bytes) / page * page;
                if start >= end {
                    continue;
                }
                if let Some(prev) = packed_pages.last_mut().filter(|r| r.end == start) {
                    prev.end = end;
                } else {
                    packed_pages.push(start..end);
                }
            }
        }
        for &(id, index) in &names {
            store.refs[id].as_mut().unwrap().projection = std::num::NonZeroU32::new(
                u32::try_from(index + 1).map_err(|_| "too many OXE2 projections")?,
            );
        }
        let q6_only = names
            .iter()
            .all(|&(id, _)| matches!(store.get(id).layout, Layout::Packed(QType::Q6K)));
        // Validation leaves the final windows mapped. Start with the native
        // layout resident even when this engine never switches to panels.
        image.release_pages();
        store.sidecar = Some(Box::new(Sidecar {
            panel_lanes: panel_lanes(&compatible, q6_only),
            image,
            count: names.len(),
            streaming: AtomicBool::new(false),
            packed_pages,
        }));
        if options.progress {
            eprintln!(
                "load: mapped OXE2 v2 panels for {} projections",
                store.streaming_matrices()
            );
        }
        Ok(store)
    }

    /// Whether this engine's verify capacity permits direct panel reads.
    /// On X1 keep wide engines on native weights even during short steps.
    #[inline]
    pub fn streams_for_capacity(&self, capacity: usize) -> bool {
        self.sidecar
            .as_ref()
            .is_some_and(|s| s.panel_lanes == 16 || capacity <= s.panel_lanes)
    }

    /// Called by the owner before starting workers. Keep consecutive jobs
    /// on the same layout warm. Eviction is advisory and never changes bytes.
    #[inline]
    pub(crate) fn select_streaming(&self, streaming: bool) {
        let Some(sidecar) = &self.sidecar else {
            return;
        };
        if sidecar.streaming.load(Relaxed) == streaming {
            return;
        }
        if streaming {
            for pages in &sidecar.packed_pages {
                let bytes = self.arena.slice(pages.start, pages.len());
                // SAFETY: these are page-aligned, checked subranges of the
                // immutable file cache. Discarding PTEs leaves mappings valid.
                unsafe {
                    libc::madvise(
                        bytes.as_ptr().cast_mut().cast(),
                        bytes.len(),
                        libc::MADV_DONTNEED,
                    );
                }
            }
        } else {
            sidecar.image.release_pages();
        }
        sidecar.streaming.store(streaming, Relaxed);
    }

    pub(crate) fn streams(&self, w: &WeightRef, capacity: usize) -> bool {
        w.projection.is_some() && self.streams_for_capacity(capacity)
    }

    /// Number of loaded projections with at least one streaming panel.
    pub fn streaming_matrices(&self) -> usize {
        self.sidecar.as_ref().map_or(0, |s| s.count)
    }

    /// Load an explicit set of tensors (sorted, unique) into their own cache file
    /// `<sha>-<engine-id><tag>.bin` (M3.1: the MTP head uses tag "-mtp"). `embd` is the
    /// token-embedding tensor if it is among `ids` (raw rows), else None.
    pub fn load_ids(
        g: Gguf,
        ids: Vec<Tid>,
        embd: Option<Tid>,
        opt: &LoadOptions,
        tag: &str,
    ) -> Result<WeightStore, String> {
        let t0 = Instant::now();
        let mut timing = LoadTiming::new(MonotonicClock::new());
        let tensors = g.header.tensors.clone();
        let t = timing.now();
        for &id in &ids {
            layout_for(&tensors[id], Some(id) == embd)?;
        }
        let (offs, total) = arena_layout(&tensors, &ids)?;
        for &id in &ids {
            checked_geometry(&tensors[id])?;
        }
        timing.record("validate", t);

        let t = timing.now();
        let dir = cache_dir(opt.cache_dir.as_deref())?;
        let sha = model_sha256_opt(&g.path, &dir, opt.sha_from_env)?;
        let eid = engine_id();
        let path = dir.join(format!("{sha}-{eid}{tag}.bin"));
        let mut info = LoadInfo {
            cache_path: path.display().to_string(),
            model_sha256: sha.clone(),
            ..Default::default()
        };
        let mut hdr = None;
        if path.exists() {
            match open_cache(&path, &eid, &sha, g.file_bytes) {
                Ok(h) => hdr = Some(h),
                Err(e) => {
                    eprintln!("load: cache {} unusable ({e}); rebuilding", path.display());
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
        timing.record("lookup", t);

        let streaming = opt.tight_mini.is_some_and(|policy| policy.matches(&g));
        let built = hdr.is_none();
        let (map, hdr, f) = match hdr {
            Some((f, h)) => {
                let t = timing.now();
                drop(g); // warm load: the GGUF is not needed at all
                let len = (h.data_off + h.total) as usize;
                let m = Mapping::file(&f, len, false).map_err(|e| format!("mmap cache: {e}"))?;
                timing.record("map", t);
                (m, h, f)
            }
            None => {
                let t = timing.now();
                let (h, f) = build_cache(
                    &g, &tensors, &ids, embd, &offs, total, &path, &eid, &sha, opt,
                )?;
                drop(g); // unmap the GGUF (its pages were already released per tensor)
                info.built_seconds = (timing.now() - t).as_secs_f64();
                timing.record("build", t);
                let t = timing.now();
                // Use the descriptor whose contents we just hashed, even across a competing rename.
                let len = (h.data_off + h.total) as usize;
                let m = Mapping::file(&f, len, false).map_err(|e| format!("mmap cache: {e}"))?;
                timing.record("map", t);
                (m, h, f)
            }
        };
        info.cache_hit = !built;
        let t = timing.now();
        // entries must match the plan's layout exactly (and the arena its size: every ref below
        // points into [base, base + total))
        if hdr.total != total as u64 {
            return Err("cache arena size does not match the plan".into());
        }
        if hdr.entries.len() != ids.len() {
            return Err("cache entry count does not match the plan".into());
        }
        for (e, &(id, off)) in hdr.entries.iter().zip(&offs) {
            let t = &tensors[id];
            let want = make_ref(t, Some(id) == embd, 0)?;
            if e.name != t.name
                || e.off as usize != off
                || e.bytes as usize != want.bytes
                || e.layout != want.layout
                || e.n_expert != want.n_expert as u64
            {
                return Err(format!(
                    "cache entry {} does not match the model/plan",
                    e.name
                ));
            }
        }
        // verification
        let tv = Instant::now();
        // Every expert was hashed in its final layout before msync and publication.
        let verify = if built { Verify::None } else { opt.verify };
        let sel: Vec<usize> = match verify {
            Verify::Full => (0..hdr.entries.len()).collect(),
            Verify::None => vec![],
            Verify::Sample => {
                let mut x = (t0.elapsed().as_nanos() as u64 ^ 0x9E3779B97F4A7C15) | 1;
                let mut v: Vec<usize> = (0..8)
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        (x % hdr.entries.len() as u64) as usize
                    })
                    .collect();
                v.sort_unstable();
                v.dedup();
                v
            }
        };
        verify_entries(&map, &hdr, &sel, opt.threads)?;
        info.verify_seconds = tv.elapsed().as_secs_f64();
        info.verified_tensors = sel.len();
        timing.record("validate", t);

        let (arena, data_off) = match opt.backing {
            Backing::File => {
                if !streaming {
                    #[cfg(target_os = "linux")]
                    if opt.thp_collapse {
                        map.advise(libc::MADV_HUGEPAGE);
                        map.advise(25 /* MADV_COLLAPSE */);
                    }
                    map.advise(libc::MADV_WILLNEED);
                }
                info.backing = "file".into();
                (map, hdr.data_off as usize)
            }
            Backing::Anon => {
                // Chunked copy into a THP-advised anonymous arena (ENGINE-AUDIT F4): read the
                // cache file in chunks with pread and drop each chunk's page cache right after,
                // so the peak stays ~ the arena size instead of arena + whole file mapping
                // (27.68 GiB peak for Ornith with the old full-map copy).
                let t = timing.now();
                drop(map);
                let a = Mapping::anon(hdr.total as usize, true)
                    .map_err(|e| format!("anon arena: {e}"))?;
                chunked_read_into(
                    &f,
                    hdr.data_off,
                    a.base(),
                    hdr.total as usize,
                    opt.threads
                        .clamp(1, 8)
                        .min(std::thread::available_parallelism().map_or(1, usize::from)),
                )?;
                timing.record("copy", t);
                info.backing = "anon".into();
                (a, 0)
            }
        };
        if opt.mlock {
            lock_arena(&arena)?;
            info.backing += "+mlock";
        }
        // N8: opt-in bounded read-only fault-in of the verified mapping. Default off; a failure
        // or cancellation returns before any weight pointer is published.
        if let Some(fi) = opt.fault_in {
            let t = timing.now();
            let report = match opt.backing {
                Backing::File => {
                    let f = open_ro_nofollow(&path)?;
                    fault_in_file_mapping(&arena, &f, fi, opt.cancel.as_deref())?
                }
                // The chunked copy already made the anonymous arena resident.
                Backing::Anon => FaultInReport {
                    threads: fi.threads,
                    chunk: fi.chunk,
                    skipped: true,
                    ..Default::default()
                },
            };
            timing.record("fault-in", t);
            info.fault_in = Some(report);
        }
        let t = timing.now();
        let base = arena.base() as usize + data_off;
        let mut refs = vec![None; tensors.len()];
        for &(id, off) in &offs {
            refs[id] = Some(make_ref(&tensors[id], Some(id) == embd, base + off)?);
        }
        timing.record("ready", t);
        info.timing = timing.finish();
        #[cfg(target_os = "linux")]
        if streaming && info.backing == "file" {
            // SAFETY: sysconf takes a numeric selector only.
            info.hint_page =
                usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(0);
        }
        let store = WeightStore {
            refs,
            arena,
            data_off,
            embd_row_bytes: embd
                .map(|e| (tensors[e].bytes() / tensors[e].shape[1]) as usize)
                .unwrap_or(0),
            load_seconds: t0.elapsed().as_secs_f64(),
            repacked_bytes: total as u64,
            info,
            sidecar: None,
            shared_experts: Vec::new(),
        };
        #[cfg(target_os = "linux")]
        if store.info.hint_page != 0 {
            if opt.fault_in.is_none() && std::env::var("OXE_MINI_WARM_DENSE").as_deref() == Ok("1")
            {
                store.warm_dense(embd, opt.cancel.as_deref())?;
            } else {
                // Default to advisory reads. Synchronous page touches can
                // evict routed experts when the working set exceeds RAM.
                for w in store.refs.iter().flatten().filter(|w| w.n_expert == 1) {
                    store.arena.hint_expert(w, 0, store.info.hint_page);
                }
            }
        }
        Ok(store)
    }

    /// Touch the verified cache after sizing the engine and its draft. Skip
    /// anonymous/locked stores and partial sweeps under memory pressure.
    pub fn warm_file_cache(&self, budget: usize) -> Result<Option<FaultInReport>, String> {
        if self.info.backing != "file" || self.arena.len() > budget {
            return Ok(None);
        }
        let file = open_ro_nofollow(Path::new(&self.info.cache_path))?;
        fault_in_file_mapping(
            &self.arena,
            &file,
            FaultIn::new(2, FAULT_IN_MAX_CHUNK),
            None,
        )
        .map(Some)
    }

    /// Exact CPU-owned DMA bytes. Imported DSP views must NOT add these again.
    pub fn shared_expert_bytes(&self) -> usize {
        self.shared_experts.iter().map(|(_, m)| m.len()).sum()
    }

    /// Borrow a sealed native-layout tensor for a bounded DSP window. CPU decode
    /// retains the same object through this WeightStore even after DSP teardown.
    pub fn shared_expert(&self, id: Tid) -> Option<&oxn::shared_memory::SharedMemory> {
        self.shared_experts
            .binary_search_by_key(&id, |(i, _)| *i)
            .ok()
            .map(|i| &self.shared_experts[i].1)
    }

    /// Experimental storage change only: no DSP session or arithmetic change.
    /// Requires exclusive store access BEFORE constructing any Engine. Publish
    /// all replacement pointers together; on error the original refs stay valid.
    #[cfg(feature = "npu-device")]
    pub fn relocate_experts(
        &mut self,
        plan: &Plan,
        allocator: &oxn::shared_memory::SharedAllocator,
    ) -> Result<usize, String> {
        if self.info.backing != "file" || !self.shared_experts.is_empty() {
            return Err("shared experts require an unmodified file-backed store".into());
        }
        let mut ids: Vec<_> = plan
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                crate::plan::Ffn::Moe(m) => Some([m.gate_exps, m.up_exps, m.down_exps]),
                crate::plan::Ffn::Dense(_) => None,
            })
            .flatten()
            .collect();
        ids.sort_unstable();
        ids.dedup();
        // Hold the already-validated cache inode while advising away source pages.
        // fadvise is advisory and does not alter file contents or invalidate refs.
        let cache = open_ro_nofollow(Path::new(&self.info.cache_path))?;
        let staged = self.stage_shared_backings(
            &ids,
            |src| {
                let mut m = allocator.allocate(src.len())?;
                m.as_mut_bytes().copy_from_slice(src);
                Ok(m.seal())
            },
            |ptr, bytes| {
                let page = 4096usize;
                let begin = (ptr + page - 1) & !(page - 1);
                let end = (ptr + bytes) & !(page - 1);
                if end > begin {
                    // SAFETY: aligned inward, wholly inside the live file mapping.
                    unsafe {
                        libc::madvise(begin as *mut libc::c_void, end - begin, libc::MADV_DONTNEED);
                    }
                    if let (Ok(off), Ok(len)) = (
                        i64::try_from(begin - self.arena.base() as usize),
                        i64::try_from(end - begin),
                    ) {
                        fadvise_dontneed(&cache, off, len);
                    }
                }
            },
        )?;
        // Everything is validated and owned. No fallible action after publishing.
        for (id, memory) in &staged {
            self.refs[*id].as_mut().unwrap().ptr = memory.as_bytes().as_ptr() as usize;
        }
        self.shared_experts = staged;
        self.info.backing = "file+shared-experts".into();
        Ok(self.shared_expert_bytes())
    }

    #[cfg(any(feature = "npu-device", test))]
    fn stage_shared_backings<B: AsRef<[u8]>>(
        &self,
        ids: &[Tid],
        mut allocate_copy: impl FnMut(&[u8]) -> Result<B, String>,
        mut copied: impl FnMut(usize, usize),
    ) -> Result<Vec<(Tid, B)>, String> {
        if ids.is_empty() || ids.windows(2).any(|p| p[0] >= p[1]) {
            return Err("shared expert IDs must be nonempty, unique and sorted".into());
        }
        let start = self.arena.base() as usize;
        let end = start
            .checked_add(self.arena.len())
            .ok_or("arena range overflow")?;
        // Preflight ALL bounds/types before allocating or releasing source pages.
        for &id in ids {
            let r = self
                .refs
                .get(id)
                .and_then(Option::as_ref)
                .ok_or("expert tensor not loaded")?;
            if r.n_expert < 2
                || !matches!(r.layout, Layout::Packed(_))
                || r.bytes == 0
                || r.bytes % 4096 != 0
                || r.bytes > 512 << 20
                || r.ptr < start
                || r.ptr.checked_add(r.bytes).is_none_or(|e| e > end)
            {
                return Err("shared expert layout/range/size is not supported".into());
            }
        }
        let mut staged = Vec::with_capacity(ids.len());
        for &id in ids {
            let r = self.refs[id].as_ref().unwrap();
            // SAFETY: checked file arena range; exclusive store, no running engine.
            let source = unsafe { std::slice::from_raw_parts(r.ptr as *const u8, r.bytes) };
            let owned = allocate_copy(source)?;
            if owned.as_ref() != source {
                return Err("native packed expert copy differs".into());
            }
            staged.push((id, owned));
            copied(r.ptr, r.bytes);
        }
        Ok(staged)
    }

    #[inline]
    pub fn get(&self, id: Tid) -> &WeightRef {
        self.refs[id].as_ref().expect("tensor not loaded")
    }

    /// Bytes of embedding row `token`.
    pub fn embedding_row(&self, plan: &Plan, token: usize) -> &[u8] {
        let r = self.get(plan.embd);
        assert!(token < r.rows, "token id {token} out of range");
        // SAFETY: row `token` of the raw embedding inside the read-only arena.
        unsafe {
            std::slice::from_raw_parts(
                (r.ptr + token * self.embd_row_bytes) as *const u8,
                self.embd_row_bytes,
            )
        }
    }
}

fn open_ro_nofollow(path: &Path) -> Result<File, String> {
    let f = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let md = f.metadata().map_err(|e| e.to_string())?;
    // SAFETY: trivial libc call.
    let uid = unsafe { libc::getuid() };
    if !md.is_file() || md.uid() != uid || md.mode() & 0o022 != 0 {
        return Err(format!("unsafe cache file {}", path.display()));
    }
    Ok(f)
}

/// Read `len` bytes of `f` from `file_off` into `dst` (an anonymous mapping of at least `len`
/// bytes) in 64 MiB chunks on `threads` threads, dropping each chunk's page cache after the copy.
fn chunked_read_into(
    f: &File,
    file_off: u64,
    dst: *mut u8,
    len: usize,
    threads: usize,
) -> Result<(), String> {
    use std::os::unix::fs::FileExt;
    const CHUNK: usize = 64 << 20;
    let n = len.div_ceil(CHUNK);
    let next = AtomicUsize::new(0);
    let failed = std::sync::Mutex::new(None::<String>);
    let base = dst as usize;
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= n {
                    break;
                }
                let (o, l) = (i * CHUNK, CHUNK.min(len - i * CHUNK));
                // SAFETY: chunk i of the destination mapping; chunks are disjoint and each is
                // written by exactly one thread.
                let buf = unsafe { std::slice::from_raw_parts_mut((base + o) as *mut u8, l) };
                if let Err(e) = f.read_exact_at(buf, file_off + o as u64) {
                    *failed.lock().unwrap() =
                        Some(format!("cache read at {}: {e}", file_off + o as u64));
                    break;
                }
                fadvise_dontneed(f, (file_off + o as u64) as i64, l as i64);
            });
        }
    });
    match failed.into_inner().unwrap() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// mlock the whole arena, or explain why it cannot be (RLIMIT_MEMLOCK).
fn lock_arena(m: &Mapping) -> Result<(), String> {
    // SAFETY: locking our own mapping.
    if unsafe { libc::mlock(m.base() as *const libc::c_void, m.len()) } == 0 {
        return Ok(());
    }
    let e = std::io::Error::last_os_error();
    let mut rl = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: plain getrlimit into a local.
    unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) };
    Err(format!(
        "--mlock: mlock of {:.2} GiB failed: {e} (RLIMIT_MEMLOCK soft {} / hard {} bytes); raise it (systemd LimitMEMLOCK=infinity, or ulimit -l unlimited) or run without --mlock",
        m.len() as f64 / (1u64 << 30) as f64,
        rl.rlim_cur,
        rl.rlim_max
    ))
}

#[cfg(target_os = "macos")]
fn fadvise_dontneed(_: &File, _: i64, _: i64) {}
#[cfg(target_os = "linux")]
fn fadvise_dontneed(f: &File, off: i64, len: i64) {
    use std::os::unix::io::AsRawFd;
    // SAFETY: advisory syscall on our own fd.
    unsafe { libc::posix_fadvise(f.as_raw_fd(), off, len, libc::POSIX_FADV_DONTNEED) };
}

fn open_cache(
    path: &Path,
    eid: &str,
    sha: &str,
    model_bytes: u64,
) -> Result<(File, CacheHeader), String> {
    let mut f = open_ro_nofollow(path)?;
    let mut lenb = [0u8; 8];
    f.read_exact(&mut lenb).map_err(|e| e.to_string())?;
    let n = u64::from_le_bytes(lenb) as usize;
    if !(16..=64 << 20).contains(&n) {
        return Err("cache header length invalid".into());
    }
    let mut buf = vec![0u8; n];
    buf[..8].copy_from_slice(&lenb);
    f.read_exact(&mut buf[8..]).map_err(|e| e.to_string())?;
    let h = CacheHeader::decode(&buf)?;
    if h.engine_id != eid {
        return Err(format!("engine id {} != {eid}", h.engine_id));
    }
    if h.model_sha != sha || h.model_bytes != model_bytes {
        return Err("model identity mismatch".into());
    }
    let flen = f.metadata().map_err(|e| e.to_string())?.len();
    if h.data_off.checked_add(h.total) != Some(flen) {
        return Err(format!(
            "cache file is {flen} bytes, header says {} + {}",
            h.data_off, h.total
        ));
    }
    Ok((f, h))
}

fn verify_entries(
    map: &Mapping,
    h: &CacheHeader,
    sel: &[usize],
    threads: usize,
) -> Result<(), String> {
    let next = AtomicUsize::new(0);
    let bad = std::sync::Mutex::new(Vec::<String>::new());
    std::thread::scope(|s| {
        for _ in 0..threads.clamp(1, 16) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= sel.len() {
                    break;
                }
                let e = &h.entries[sel[i]];
                let eb = (e.bytes / e.n_expert) as usize;
                let mut acc = 0u64;
                for x in 0..e.n_expert as usize {
                    acc = combine(
                        acc,
                        hash_bytes(map.slice(h.data_off as usize + e.off as usize + x * eb, eb)),
                    );
                }
                if acc != e.hash {
                    bad.lock().unwrap().push(e.name.clone());
                }
            });
        }
    });
    let bad = bad.into_inner().unwrap();
    if !bad.is_empty() {
        return Err(format!(
            "weight cache checksum mismatch in {} tensor(s), e.g. {}; delete the cache file",
            bad.len(),
            bad[0]
        ));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_cache(
    g: &Gguf,
    tensors: &[TensorInfo],
    ids: &[Tid],
    embd_id: Option<Tid>,
    offs: &[(Tid, usize)],
    total: usize,
    path: &Path,
    eid: &str,
    sha: &str,
    opt: &LoadOptions,
) -> Result<(CacheHeader, File), String> {
    let t0 = Instant::now();
    let _ = ids;
    // header size bound: fixed part + entries
    let mut entries: Vec<Entry> = offs
        .iter()
        .map(|&(id, off)| {
            let t = &tensors[id];
            let r = make_ref(t, Some(id) == embd_id, 0)?;
            Ok(Entry {
                name: t.name.clone(),
                layout: r.layout,
                k: r.k as u64,
                rows: r.rows as u64,
                n_expert: r.n_expert as u64,
                off: off as u64,
                bytes: r.bytes as u64,
                hash: 0,
            })
        })
        .collect::<Result<_, String>>()?;
    let probe = CacheHeader {
        engine_id: eid.into(),
        model_sha: sha.into(),
        model_bytes: g.file_bytes,
        data_off: 0,
        total: total as u64,
        entries: entries.clone(),
    };
    let data_off = (probe.encode().len() + 4096).div_ceil(HUGE) * HUGE;
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&tmp)
        .map_err(|e| format!("{}: {e}", tmp.display()))?;
    let cleanup = |e: String| {
        let _ = std::fs::remove_file(&tmp);
        e
    };
    f.set_len((data_off + total) as u64)
        .map_err(|e| cleanup(format!("ftruncate: {e}")))?;
    let map = Mapping::file(&f, data_off + total, true)
        .map_err(|e| cleanup(format!("mmap tmp cache: {e}")))?;
    if opt.progress {
        eprintln!(
            "load: building weight cache {} ({:.2} GiB) with {} threads",
            path.display(),
            total as f64 / (1u64 << 30) as f64,
            opt.threads
        );
    }
    // work items: (entry index, expert)
    let mut items = Vec::new();
    for (ei, e) in entries.iter().enumerate() {
        for x in 0..e.n_expert as usize {
            items.push((ei, x));
        }
    }
    let hashes: Vec<Vec<AtomicU64>> = entries
        .iter()
        .map(|e| (0..e.n_expert).map(|_| AtomicU64::new(0)).collect())
        .collect();
    let remaining: Vec<AtomicUsize> = entries
        .iter()
        .map(|e| AtomicUsize::new(e.n_expert as usize))
        .collect();
    let next = AtomicUsize::new(0);
    let done = AtomicU64::new(0);
    let base = map.base() as usize + data_off;
    let entries_ro = &entries;
    std::thread::scope(|s| {
        for _ in 0..opt.threads.max(1) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Relaxed);
                if i >= items.len() {
                    break;
                }
                let (ei, x) = items[i];
                let e = &entries_ro[ei];
                let t = &tensors[offs[ei].0];
                let eb = (e.bytes / e.n_expert) as usize;
                let src = &g.tensor_data(t)[x * eb..(x + 1) * eb];
                // arena_layout keeps every (off, bytes) inside total; a cheap release assert
                assert!(
                    e.off as usize + (x + 1) * eb <= total,
                    "weight cache item outside the arena"
                );
                // SAFETY: each (tensor, expert) item owns a disjoint range of the mapping, inside
                // [data_off, data_off + total) by the assert above.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((base + e.off as usize + x * eb) as *mut u8, eb)
                };
                match e.layout {
                    Layout::F32 | Layout::Raw(_) => dst.copy_from_slice(src),
                    Layout::Packed(q) => {
                        kernels_sys::repack(q, src, dst, e.rows as usize, e.k as usize)
                    }
                }
                hashes[ei][x].store(hash_bytes(dst), Relaxed);
                g.release_range(t, x * eb, eb);
                if remaining[ei].fetch_sub(1, AcqRel) == 1 {
                    g.drop_cache(t);
                }
                let before = done.fetch_add(eb as u64, Relaxed);
                if opt.progress && (before >> 30) != ((before + eb as u64) >> 30) {
                    eprintln!(
                        "load: {:.1}/{:.1} GiB repacked, {:.0} s",
                        (before + eb as u64) as f64 / (1u64 << 30) as f64,
                        total as f64 / (1u64 << 30) as f64,
                        t0.elapsed().as_secs_f64()
                    );
                }
            });
        }
    });
    for (ei, e) in entries.iter_mut().enumerate() {
        e.hash = hashes[ei]
            .iter()
            .fold(0u64, |acc, h| combine(acc, h.load(Relaxed)));
    }
    let h = CacheHeader {
        engine_id: eid.into(),
        model_sha: sha.into(),
        model_bytes: g.file_bytes,
        data_off: data_off as u64,
        total: total as u64,
        entries,
    };
    let enc = h.encode();
    assert!(enc.len() <= data_off);
    // SAFETY: the header region [0, data_off) of our own writable mapping.
    unsafe { std::ptr::copy_nonoverlapping(enc.as_ptr(), map.base(), enc.len()) };
    // SAFETY: msync of our own mapping.
    let rc = unsafe { libc::msync(map.base() as *mut libc::c_void, map.len(), libc::MS_SYNC) };
    if rc != 0 {
        return Err(cleanup(format!(
            "msync: {}",
            std::io::Error::last_os_error()
        )));
    }
    drop(map);
    f.sync_all().map_err(|e| cleanup(format!("fsync: {e}")))?;
    std::fs::rename(&tmp, path).map_err(|e| cleanup(format!("rename: {e}")))?;
    if let Some(d) = path.parent() {
        if let Ok(df) = File::open(d) {
            let _ = df.sync_all();
        }
    }
    if opt.progress {
        eprintln!(
            "load: weight cache written in {:.1} s",
            t0.elapsed().as_secs_f64()
        );
    }
    Ok((h, f))
}

#[cfg(test)]
mod s1_tests {
    use super::*;

    fn t(shape: &[u64], ty: GgmlType) -> TensorInfo {
        TensorInfo {
            name: "w".into(),
            shape: shape.to_vec(),
            ty,
            offset: 0,
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mini_read_budget_keeps_two_gib_and_rounds_down() {
        let headroom = AUTO_THP_HEADROOM_BYTES;
        assert_eq!(mini_read_budget(None, 65536, 16384), 0);
        assert_eq!(mini_read_budget(Some(headroom - 1), 65536, 16384), 0);
        assert_eq!(
            mini_read_budget(Some(headroom + 32767), 65536, 16384),
            16384
        );
        assert_eq!(mini_read_budget(Some(u64::MAX), 65535, 16384), 49152);
        assert_eq!(mini_read_budget(Some(u64::MAX), 65535, 0), 0);
    }

    #[test]
    fn tight_mini_requires_oversized_minicpm5_moe() {
        use crate::desc::Arch::*;
        let file = 8704 << 20;
        let tight = |free| TightMiniCpm5::select(MiniCpm5Moe, 32, file, || Some(free)).is_some();
        for gib in [20, 24, 32] {
            assert!(!tight(gib << 30));
        }
        for gib in 7..=11 {
            assert!(tight(gib << 30));
        }
        assert!(!tight(file + (3 << 30)));
        assert!(tight(file + (3 << 30) - 1));
        assert!(TightMiniCpm5::select(MiniCpm5Moe, 32, file, || None).is_none());
        for mib in [2560, 3072, 4096] {
            assert!(TightMiniCpm5::select(Nanbeige, 0, mib << 20, || Some(7 << 30)).is_none());
        }
        for (arch, experts) in [(Nanbeige, 0), (MiniCpm5Moe, 0), (Qwen35Moe, 32)] {
            assert!(TightMiniCpm5::select(arch, experts, file, || panic!(
                "unexpected memory probe"
            ))
            .is_none());
        }
    }

    /// REVIEW-v0.1.1 S1: the refs the kernels address by shape must have exactly that many bytes,
    /// and the arena layout must not wrap.
    #[test]
    #[expect(clippy::identity_op)]
    fn thp_backing_policy_respects_headroom_and_overrides() {
        let gib = 1u64 << 30;
        // 8.5 GiB model with 24 GiB available -> auto-promotes to Backing::Anon (2 MiB THP).
        assert_eq!(
            resolve_thp_backing_with(None, true, 9 * gib, Some(24 * gib)).unwrap(),
            (Backing::Anon, false)
        );
        // Tight RAM (< 2 GiB headroom over file) -> stays Backing::File + advisory thp_collapse.
        assert_eq!(
            resolve_thp_backing_with(None, true, 22 * gib, Some(23 * gib)).unwrap(),
            (Backing::File, true)
        );
        // Tiny test model (< 2 MiB) -> stays Backing::File + advisory thp_collapse.
        assert_eq!(
            resolve_thp_backing_with(None, true, 512 << 10, Some(24 * gib)).unwrap(),
            (Backing::File, true)
        );
        // OXE_THP=0 disables THP completely.
        assert_eq!(
            resolve_thp_backing_with(None, false, 9 * gib, Some(24 * gib)).unwrap(),
            (Backing::File, false)
        );
        // Explicit OXE_WEIGHTS / OXE_WEIGHTS_BACKING override wins.
        assert_eq!(
            resolve_thp_backing_with(Some("file"), true, 9 * gib, Some(24 * gib)).unwrap(),
            (Backing::File, true)
        );
        assert_eq!(
            resolve_thp_backing_with(Some("file"), false, 9 * gib, Some(24 * gib)).unwrap(),
            (Backing::File, false)
        );
        assert_eq!(
            resolve_thp_backing_with(Some("anon"), false, 512 << 10, Some(1 * gib)).unwrap(),
            (Backing::Anon, false)
        );
        assert!(resolve_thp_backing_with(Some("bogus"), true, 9 * gib, Some(24 * gib)).is_err());
        assert_eq!(
            parse_mem_available_bytes("MemTotal:       32213824 kB\nMemAvailable:   24853732 kB\n"),
            Some(24_853_732 * 1024)
        );
    }

    #[test]
    fn geometry_and_arena_are_checked() {
        // normal 2-D / 3-D tensors pass
        let r = make_ref(&t(&[256, 8], GgmlType::Q4_K), false, 0).unwrap();
        assert_eq!((r.k, r.rows, r.n_expert, r.bytes), (256, 8, 1, 8 * 144));
        let r = make_ref(&t(&[256, 8, 4], GgmlType::Q8_0), false, 0).unwrap();
        assert_eq!(r.bytes, 4 * 8 * (256 / 32) * 34);
        assert!(make_ref(&t(&[64], GgmlType::F32), false, 0).is_ok());
        // a 4th dimension the kernels ignore would make the data larger than the shape they read
        assert!(make_ref(&t(&[64, 1, 1, 2], GgmlType::F32), false, 0).is_err());
        // zero experts (divide by zero in the cache build) and overflowing shapes
        assert!(make_ref(&t(&[64, 8, 0], GgmlType::F32), false, 0).is_err());
        assert!(make_ref(&t(&[1 << 40, 1 << 40], GgmlType::F32), false, 0).is_err());
        // arena: sizes that wrap usize are an error, not a small arena
        let ts = vec![t(&[1 << 61], GgmlType::F32), t(&[1 << 61], GgmlType::F32)];
        assert!(arena_layout(&ts, &[0, 1]).is_err());
        let ts = vec![
            t(&[1024], GgmlType::F32),
            t(&[(HUGE / 4) as u64], GgmlType::F32),
        ];
        let (offs, total) = arena_layout(&ts, &[0, 1]).unwrap();
        for (id, off) in offs {
            assert!(off + ts[id].bytes() as usize <= total);
        }
    }
    /// The real model headers (header only, no weights read; skipped when absent) still pass.
    #[test]
    fn real_model_headers_pass_the_geometry_check() {
        let dir = std::path::PathBuf::from(std::env::var("HOME").unwrap_or_default())
            .join(".local/share/ai-stack/models/llm");
        for f in [
            "Ornith-1.5-35B-A3B-APEX-MTP-Compact.gguf",
            "Qwen3.6-35B-A3B-MTP-UD-Q4_K_M.gguf",
            "Qwen3.8-27B-Q4_K_M.gguf",
        ] {
            let p = dir.join(f);
            if !p.is_file() {
                eprintln!("skip: {f}");
                continue;
            }
            let g = Gguf::open(&p).unwrap();
            for t in &g.header.tensors {
                checked_geometry(t).unwrap_or_else(|e| panic!("{f}: {e}"));
            }
            let ids: Vec<Tid> = (0..g.header.tensors.len()).collect();
            arena_layout(&g.header.tensors, &ids).unwrap();
        }
    }
}

#[cfg(test)]
mod shared_expert_tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    const BYTES: usize = 36 * 4096; // valid Q4_K [256,512,2], not fake geometry
    fn store() -> WeightStore {
        let arena = Mapping::anon(2 * BYTES, false).unwrap();
        unsafe {
            std::slice::from_raw_parts_mut(arena.base(), 2 * BYTES)
                .iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v = (i % 251) as u8);
        }
        let refs = (0..2)
            .map(|i| {
                Some(WeightRef {
                    projection: None,
                    ptr: arena.base() as usize + i * BYTES,
                    layout: Layout::Packed(QType::Q4K),
                    k: 256,
                    rows: 512,
                    n_expert: 2,
                    bytes: BYTES,
                })
            })
            .collect();
        WeightStore {
            refs,
            arena,
            data_off: 0,
            embd_row_bytes: 0,
            load_seconds: 0.,
            repacked_bytes: (2 * BYTES) as u64,
            info: LoadInfo::default(),
            sidecar: None,
            shared_experts: vec![],
        }
    }
    struct Owned {
        data: Vec<u8>,
        live: Arc<AtomicUsize>,
    }
    impl Owned {
        fn new(src: &[u8], live: &Arc<AtomicUsize>) -> Self {
            live.fetch_add(1, Ordering::Relaxed);
            Self {
                data: src.to_vec(),
                live: live.clone(),
            }
        }
    }
    impl AsRef<[u8]> for Owned {
        fn as_ref(&self) -> &[u8] {
            &self.data
        }
    }
    impl Drop for Owned {
        fn drop(&mut self) {
            self.live.fetch_sub(1, Ordering::Relaxed);
        }
    }
    #[test]
    fn allocation_failure_rolls_back_all_staging_without_publishing_pointers() {
        let ws = store();
        let old: Vec<_> = ws.refs.iter().map(|r| r.unwrap().ptr).collect();
        let live = Arc::new(AtomicUsize::new(0));
        let mut calls = 0;
        let mut advised = 0;
        let got = ws.stage_shared_backings(
            &[0, 1],
            |src| {
                calls += 1;
                if calls == 2 {
                    Err("injected allocation failure".into())
                } else {
                    Ok(Owned::new(src, &live))
                }
            },
            |_, _| advised += 1,
        );
        assert!(got.is_err());
        assert_eq!(calls, 2);
        assert_eq!(advised, 1);
        assert_eq!(live.load(Ordering::Relaxed), 0);
        assert_eq!(
            old,
            ws.refs.iter().map(|r| r.unwrap().ptr).collect::<Vec<_>>()
        );
        assert_eq!(ws.shared_expert_bytes(), 0);
        assert_eq!(
            ws.arena.slice(0, 2 * BYTES),
            (0..2 * BYTES).map(|i| (i % 251) as u8).collect::<Vec<_>>()
        );
    }
    #[test]
    fn all_ranges_preflight_before_first_allocation_or_advice() {
        for ids in [vec![], vec![0, 0], vec![1, 0], vec![0, 2]] {
            let ws = store();
            let mut calls = 0;
            let got = ws.stage_shared_backings(
                &ids,
                |src| {
                    calls += 1;
                    Ok(src.to_vec())
                },
                |_, _| panic!("advice before preflight"),
            );
            assert!(got.is_err());
            assert_eq!(calls, 0);
        }
        let mut ws = store();
        ws.refs[1].as_mut().unwrap().ptr = usize::MAX - 4;
        let got = ws.stage_shared_backings(
            &[0, 1],
            |_: &[u8]| -> Result<Vec<u8>, String> { panic!("allocation before range preflight") },
            |_, _| panic!("advice before preflight"),
        );
        assert!(got.is_err());
    }
    #[test]
    fn wrong_copy_is_rejected_and_success_preserves_exact_native_bytes() {
        let ws = store();
        let live = Arc::new(AtomicUsize::new(0));
        let mut advised = 0;
        let bad = ws.stage_shared_backings(
            &[0, 1],
            |src| {
                let mut o = Owned::new(src, &live);
                o.data[9] ^= 1;
                Ok(o)
            },
            |_, _| advised += 1,
        );
        assert!(bad.is_err());
        assert_eq!(advised, 0);
        assert_eq!(live.load(Ordering::Relaxed), 0);
        let good = ws
            .stage_shared_backings(
                &[0, 1],
                |src| Ok(Owned::new(src, &live)),
                |_, bytes| {
                    assert_eq!(bytes, BYTES);
                    advised += 1;
                },
            )
            .unwrap();
        assert_eq!(advised, 2);
        assert_eq!(live.load(Ordering::Relaxed), 2);
        for (id, m) in &good {
            assert_eq!(m.as_ref(), ws.arena.slice(id * BYTES, BYTES));
        }
        drop(good);
        assert_eq!(live.load(Ordering::Relaxed), 0);
    }
}

#[cfg(test)]
mod real_native_reader_tests {
    use super::*;
    #[test]
    #[ignore = "explicit real-weight proof; requires canonical inference lease"]
    fn native_expert_tiles_match_real_original_gguf() {
        let home = PathBuf::from(std::env::var("HOME").unwrap());
        assert!(
            !crate::load::lease_free(&home.join(".local/state/oxc/inference.lock")),
            "hold canonical inference lease before touching real weights"
        );
        let path =
            home.join(".local/share/ai-stack/models/llm/Ornith-1.5-35B-A3B-APEX-MTP-Compact.gguf");
        let g = Gguf::open(&path).unwrap();
        let mut checked = 0;
        for (name, ty) in [
            ("blk.0.ffn_gate_exps.weight", QType::Q4K),
            ("blk.5.ffn_down_exps.weight", QType::Q3K),
        ] {
            let tensor = g.header.tensors.iter().find(|t| t.name == name).unwrap();
            assert_eq!(qtype(tensor.ty), Some(ty));
            assert_eq!(tensor.shape.len(), 3);
            let (k, rows, experts) = (
                tensor.shape[0] as usize,
                tensor.shape[1] as usize,
                tensor.shape[2] as usize,
            );
            assert_eq!(experts, 256);
            let raw = g.tensor_data(tensor);
            let rb = ty.row_bytes(k);
            let bb = ty.block_bytes();
            for e in [0, 1, 127, 255] {
                for row0 in [0, rows - 32] {
                    for kb in [0, k / 512, k / 256 - 1] {
                        let mut group = vec![0u8; 32 * bb];
                        for r in 0..32 {
                            let at = (e * rows + row0 + r) * rb + kb * bb;
                            group[r * bb..(r + 1) * bb].copy_from_slice(&raw[at..at + bb]);
                        }
                        let mut packed = vec![0u8; group.len()];
                        kernels_sys::repack(ty, &group, &mut packed, 32, 256);
                        let mut floats = vec![0f32; 32 * 256];
                        for r in 0..32 {
                            kernels_sys::dequantize_row(
                                ty,
                                &group[r * bb..(r + 1) * bb],
                                &mut floats[r * 256..(r + 1) * 256],
                            );
                        }
                        let mut expected = vec![0u16; floats.len()];
                        kernels_sys::f32_to_f16(&floats, &mut expected);
                        for c0 in (0..256).step_by(32) {
                            let mut tile = [0u16; 1024];
                            kernels_sys::native_expert_tile(
                                ty, &packed, 256, 32, 1, 0, 0, c0, &mut tile,
                            )
                            .unwrap();
                            for r in 0..32 {
                                for c in 0..32 {
                                    assert_eq!(
                                        tile[(c / 2) * 64 + 2 * r + c % 2],
                                        expected[r * 256 + c0 + c],
                                        "{name} expert{e} row{} k{}",
                                        row0 + r,
                                        kb * 256 + c0 + c
                                    );
                                    checked += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(checked, 393216);
        println!("W2b native reader real-GGUF fp16 elements checked={checked}, all exact, no model graph/DSP session");
    }
}

#[cfg(test)]
mod n1_tests {
    use super::*;

    #[test]
    fn x1_panel_limits_are_specific_to_the_soc_and_layout() {
        let yoga = b"lenovo,yoga-slim7x\0qcom,x1e80100\0";
        assert_eq!(panel_lanes(yoga, true), 4);
        assert_eq!(panel_lanes(yoga, false), 2);
        assert_eq!(panel_lanes(b"other,qcom,x1e80100\0", true), 16);
        assert_eq!(panel_lanes(b"", false), 16);
    }

    fn f32_ref(ptr: usize, bytes: usize) -> WeightRef {
        WeightRef {
            projection: None,
            ptr,
            layout: Layout::F32,
            k: bytes / 4,
            rows: 1,
            n_expert: 1,
            bytes,
        }
    }

    #[test]
    fn f32_slice_reads_an_aligned_whole_tensor() {
        let v = [1.0f32, 2.0, 3.0];
        assert_eq!(f32_ref(v.as_ptr() as usize, 12).f32_slice(), &v);
    }

    #[test]
    #[should_panic(expected = "unaligned")]
    fn f32_slice_refuses_an_unaligned_pointer() {
        let v = [0u32; 4];
        let _ = f32_ref(v.as_ptr() as usize + 1, 8).f32_slice();
    }

    #[test]
    #[should_panic(expected = "whole number of floats")]
    fn f32_slice_refuses_a_partial_float() {
        let v = [0u32; 4];
        let _ = f32_ref(v.as_ptr() as usize, 7).f32_slice();
    }

    #[test]
    #[should_panic(expected = "f32() on a")]
    fn f32_pointer_refuses_a_quantised_layout() {
        let w = WeightRef {
            projection: None,
            ptr: 0,
            layout: Layout::Raw(QType::Q8_0),
            k: 32,
            rows: 1,
            n_expert: 1,
            bytes: 34,
        };
        let _ = w.f32();
    }
}

#[cfg(test)]
mod n8_tests {
    use super::*;
    use std::cell::Cell;

    /// Deterministic fixture clock: tests advance it by hand, so phase labels and totals are
    /// exact and never depend on wall time.
    struct FakeClock(Cell<Duration>);

    impl FakeClock {
        fn new() -> Self {
            Self(Cell::new(Duration::ZERO))
        }
        fn advance(&self, ms: u64) {
            self.0.set(self.0.get() + Duration::from_millis(ms));
        }
    }

    impl Clock for FakeClock {
        fn now(&self) -> Duration {
            self.0.get()
        }
    }

    impl Clock for &FakeClock {
        fn now(&self) -> Duration {
            self.0.get()
        }
    }

    fn scratch(tag: &str, bytes: &[u8]) -> (std::path::PathBuf, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("oxe-n8-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("cache.bin");
        std::fs::write(&p, bytes).unwrap();
        (dir, p)
    }

    /// Bounded worker/chunk counts: no per-page threads, no unbounded chunk.
    #[test]
    fn fault_in_bounds_workers_and_chunks() {
        let fi = FaultIn::new(64, 1);
        assert_eq!(fi.threads, FAULT_IN_MAX_THREADS);
        assert_eq!(fi.chunk, FAULT_IN_PAGE);
        let fi = FaultIn::new(0, usize::MAX);
        assert_eq!(fi.threads, 1);
        assert_eq!(fi.chunk, FAULT_IN_MAX_CHUNK);
        // chunks are page-aligned so they partition whole pages
        let fi = FaultIn::new(2, 3 * FAULT_IN_PAGE + 7);
        assert_eq!(fi.chunk, 3 * FAULT_IN_PAGE);
    }

    /// Chunk boundaries: the chunks cover `[0, len)` exactly, in order, with no gap or overlap.
    #[test]
    fn fault_in_chunks_partition_the_mapping_exactly() {
        for len in [
            0usize,
            1,
            FAULT_IN_PAGE - 1,
            FAULT_IN_PAGE,
            FAULT_IN_PAGE + 1,
            1 << 20,
            (1 << 20) + 1,
            5 << 20,
        ] {
            let plan = FaultInPlan::new(len, 1 << 20);
            let mut covered = 0usize;
            for i in 0..plan.chunks() {
                let (off, l) = plan.chunk(i);
                assert_eq!(
                    off, covered,
                    "len {len}: chunk {i} starts at the previous end"
                );
                assert!(l > 0 && l <= plan.chunk, "len {len}: chunk {i} length {l}");
                covered += l;
            }
            assert_eq!(covered, len, "len {len}: chunks cover the mapping exactly");
            assert_eq!(plan.pages(), len.div_ceil(FAULT_IN_PAGE));
        }
    }

    /// Every base page is touched once and the file (and mapping) content is unchanged.
    #[test]
    fn fault_in_touches_every_page_and_leaves_the_file_unchanged() {
        let len = 3 * FAULT_IN_PAGE + 100;
        let bytes: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let (dir, path) = scratch("cover", &bytes);
        let f = open_ro_nofollow(&path).unwrap();
        let m = Mapping::file(&f, len, false).unwrap();
        let r = fault_in_file_mapping(&m, &f, FaultIn::new(2, FAULT_IN_PAGE), None).unwrap();
        assert_eq!(r.bytes, len as u64);
        assert_eq!(r.chunks, 4);
        assert_eq!(r.pages, 4);
        assert_eq!((r.threads, r.chunk), (2, FAULT_IN_PAGE));
        assert!(!r.skipped);
        assert_eq!(
            m.slice(0, len),
            &bytes[..],
            "fault-in must not change the mapping"
        );
        drop(m);
        drop(f);
        assert_eq!(
            std::fs::read(&path).unwrap(),
            bytes,
            "fault-in must not write"
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A cache file truncated after the mapping is refused before any page beyond EOF is
    /// touched (that touch would be SIGBUS, not an error).
    #[test]
    fn fault_in_refuses_a_truncated_cache_file() {
        let len = 2 * FAULT_IN_PAGE;
        let bytes = vec![7u8; len];
        let (dir, path) = scratch("trunc", &bytes);
        let f = open_ro_nofollow(&path).unwrap();
        let m = Mapping::file(&f, len, false).unwrap();
        let t = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        t.set_len((len - 1) as u64).unwrap();
        let e = fault_in_file_mapping(&m, &f, FaultIn::new(1, FAULT_IN_PAGE), None).unwrap_err();
        assert!(e.contains("refusing fault-in"), "{e}");
        drop(m);
        drop(f);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Cancellation is checked before the first chunk: nothing is touched and the file stays
    /// exactly as it was.
    #[test]
    fn fault_in_cancels_before_touching_anything() {
        let len = 4 * FAULT_IN_PAGE;
        let bytes = vec![3u8; len];
        let (dir, path) = scratch("cancel", &bytes);
        let f = open_ro_nofollow(&path).unwrap();
        let m = Mapping::file(&f, len, false).unwrap();
        let cancel = AtomicBool::new(true);
        let e = fault_in_file_mapping(&m, &f, FaultIn::new(2, FAULT_IN_PAGE), Some(&cancel))
            .unwrap_err();
        assert_eq!(e, "fault-in cancelled");
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        drop(m);
        drop(f);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Overlapping spans are labelled `overlapping` and are never summed into the exclusive
    /// total; contiguous spans are all exclusive and their total is the wall time.
    #[test]
    fn timing_labels_exclusive_and_overlapping_spans() {
        let clock = FakeClock::new();
        let mut t = LoadTiming::new(&clock);
        let start = t.now();
        clock.advance(10);
        t.record("lookup", start); // [0, 10]
        let start = t.now();
        clock.advance(5);
        t.record("map", start); // [10, 15]
        let start = t.now();
        clock.advance(20);
        t.record("fault-in", start); // [15, 35]
        let r = t.finish();
        assert!(!r.overlapping(0) && !r.overlapping(1) && !r.overlapping(2));
        assert_eq!(r.exclusive_total(), Duration::from_millis(35));
        assert_eq!(r.wall(), Duration::from_millis(35));
        assert_eq!(
            r.lines().join("|"),
            "lookup 0.010 s exclusive|map 0.005 s exclusive|fault-in 0.020 s exclusive"
        );

        // A span that starts inside another one overlaps it: both are labelled overlapping and
        // neither is added to the exclusive total (no summed overlapping duration claim).
        let clock = FakeClock::new();
        let mut t = LoadTiming::new(&clock);
        let start = t.now();
        clock.advance(10);
        t.record("lookup", start); // [0, 10]
        let start = t.now();
        clock.advance(5);
        t.record("map", start); // [10, 15]
        let start = Duration::from_millis(12);
        clock.advance(17);
        t.record("fault-in", start); // [12, 32]
        let r = t.finish();
        assert!(!r.overlapping(0));
        assert!(r.overlapping(1) && r.overlapping(2));
        assert_eq!(r.exclusive_total(), Duration::from_millis(10));
        assert_eq!(r.wall(), Duration::from_millis(32));
        assert_eq!(
            r.lines().join("|"),
            "lookup 0.010 s exclusive|map 0.005 s overlapping|fault-in 0.020 s overlapping"
        );
        // the exclusive total is not the sum of every span
        assert_ne!(r.exclusive_total(), Duration::from_millis(35));
    }
}
pub(crate) mod expert_arena;
