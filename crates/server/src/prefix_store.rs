//! Persistent prefix store: engine states of prompt prefixes on disk, reused across server
//! restarts and conversations (the Rust counterpart of the controller's llama.cpp
//! PrefixStore, `oxc/runtime/prefix_store.py`).
//!
//! What is stored: only the system prompt + tool definitions ("anchor" prefix, the tokens
//! before the first user message, cut down to the prefill ubatch grid). No user turns, tool
//! results or generated text are ever written, the same scope as the controller's store.
//!
//! Identity: an entry is usable only by a server with the same identity string, made of the
//! model (`OXE_MODEL_SHA256`, as the controller sets it, else path + size + mtime), the
//! server binary (SHA-256 of the running executable), the engine's state layout (MTP head
//! or not) and the prefill ubatch. The file name is SHA-256(identity, token ids); the file
//! repeats both and they are compared in full before a load.
//!
//! Exactness: entries are saved at ubatch-grid positions of a state that was prefilled from
//! position 0 on the same grid, and a load continues on that grid, so a request that loads
//! an entry computes bit for bit what a cold server computes for the same prompt.
//!
//! Layout: `DIR/<key>.bin` (mode 0600, DIR 0700) = magic `OXEPFX02`, u32 identity length,
//! identity, u64 n_tokens, n_tokens u32 token ids, u64 state length, u64 state checksum
//! ([`Check64`]), the engine state ([`Engine::save_state`]). Entries of the older `OXEPFX01`
//! layout (no length / checksum) are still read. A load whose state length, checksum or trailing
//! bytes do not match is an error: the entry is deleted and the caller resets the engine (a
//! flipped bit inside a Flash state would otherwise load silently).
//! Writes go to `<key>.<nonce>.pending` and are renamed when complete; size is capped with LRU
//! eviction by persistent access sequence (mtime is only for TTL). After the write (fsync) and after a load the
//! file's page cache is dropped (POSIX_FADV_DONTNEED): a 285 MB Flash state would otherwise sit
//! in the engine scope's memory charge next to the expert cache.

use crate::engine::Engine;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

const MAGIC: &[u8; 8] = b"OXEPFX01";
const MAGIC2: &[u8; 8] = b"OXEPFX02";

/// Streaming 64-bit checksum (moved to `model::check` so the kernel-path probe can use it).
pub use model::check::Check64;

pub fn check64(d: &[u8]) -> u64 {
    let mut c = Check64::default();
    c.update(d);
    c.finish()
}

/// Reader over exactly `left` state bytes that checksums what the engine reads.
struct CheckedReader<'a> {
    r: &'a mut dyn Read,
    left: u64,
    sum: Check64,
}

impl Read for CheckedReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = (buf.len() as u64).min(self.left) as usize;
        if n == 0 {
            return Ok(0);
        }
        let k = self.r.read(&mut buf[..n])?;
        self.sum.update(&buf[..k]);
        self.left -= k as u64;
        Ok(k)
    }
}

/// File writer that writes behind: every `DROP_BEHIND` bytes it waits for that window's writeback
/// and drops its page cache, so a multi-GiB state never sits in the page cache (charged to the
/// model's memory cgroup: reclaim pressure / PSI next to the weights). LONG-CTX.
struct DropBehind {
    f: fs::File,
    off: u64,
    done: u64,
}

const DROP_BEHIND: u64 = 64 << 20;

impl Write for DropBehind {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.f.write(buf)?;
        self.off += n as u64;
        if self.off - self.done >= DROP_BEHIND {
            #[cfg(target_os = "macos")]
            self.f.sync_data()?;
            #[cfg(target_os = "linux")]
            {
                use std::os::fd::AsRawFd;
                let (fd, start, len) = (
                    self.f.as_raw_fd(),
                    self.done as i64,
                    (self.off - self.done) as i64,
                );
                // SAFETY: valid fd, a range of this file; advisory calls (errors ignored: best effort).
                unsafe {
                    libc::sync_file_range(
                        fd,
                        start,
                        len,
                        libc::SYNC_FILE_RANGE_WAIT_BEFORE
                            | libc::SYNC_FILE_RANGE_WRITE
                            | libc::SYNC_FILE_RANGE_WAIT_AFTER,
                    );
                    libc::posix_fadvise(fd, start, len, libc::POSIX_FADV_DONTNEED);
                }
            }
            self.done = self.off;
        }
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.f.flush()
    }
}

/// Writer that checksums (and counts, `sum.len`) what the engine writes.
struct CheckedWriter<'a> {
    w: &'a mut dyn Write,
    sum: Check64,
}

impl Write for CheckedWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.w.write(buf)?;
        self.sum.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> std::io::Result<()> {
        self.w.flush()
    }
}

/// MemAvailable from /proc/meminfo.
#[cfg(target_os = "macos")]
pub fn proc_mem_available() -> Option<u64> {
    sched::available_memory().ok()
}
#[cfg(target_os = "linux")]
pub fn proc_mem_available() -> Option<u64> {
    let s = fs::read_to_string("/proc/meminfo").ok()?;
    let l = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    l.split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}

/// Drop the page cache of `f` (whole file). Best effort.
#[cfg(target_os = "macos")]
fn drop_pages(_: &fs::File) {}
#[cfg(target_os = "linux")]
fn drop_pages(f: &fs::File) {
    use std::os::fd::AsRawFd;
    // SAFETY: valid open file descriptor.
    unsafe {
        libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

/// Hardware-accelerated SHA-256 (FIPS 180-4): uses ARMv8 SHA-256 crypto instructions when
/// available on `aarch64`, with a zero-allocation scalar fallback elsewhere.
#[derive(Clone)]
pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    len: u64,
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Default for Sha256 {
    fn default() -> Self {
        Sha256 {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            len: 0,
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "sha2")]
unsafe fn compress_blocks_arm_sha2(state: &mut [u32; 8], blocks: &[u8]) {
    use std::arch::aarch64::{
        vaddq_u32, vld1q_u32, vld1q_u8, vreinterpretq_u32_u8, vrev32q_u8, vsha256h2q_u32,
        vsha256hq_u32, vsha256su0q_u32, vsha256su1q_u32, vst1q_u32,
    };
    let mut s0 = vld1q_u32(state.as_ptr());
    let mut s1 = vld1q_u32(state.as_ptr().add(4));
    let kp = K.as_ptr();

    macro_rules! load_be {
        ($ptr:expr) => {
            vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8($ptr)))
        };
    }
    macro_rules! rounds4 {
        ($m:expr, $k_idx:expr) => {{
            let wk = vaddq_u32($m, vld1q_u32(kp.add($k_idx)));
            let t = s0;
            s0 = vsha256hq_u32(s0, s1, wk);
            s1 = vsha256h2q_u32(s1, t, wk);
        }};
    }
    macro_rules! sched4 {
        ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {{
            $m0 = vsha256su1q_u32(vsha256su0q_u32($m0, $m1), $m2, $m3);
        }};
    }

    #[expect(clippy::chunks_exact_to_as_chunks)]
    for chunk in blocks.chunks_exact(64) {
        let p = chunk.as_ptr();
        let orig_s0 = s0;
        let orig_s1 = s1;
        let mut m0 = load_be!(p);
        let mut m1 = load_be!(p.add(16));
        let mut m2 = load_be!(p.add(32));
        let mut m3 = load_be!(p.add(48));

        rounds4!(m0, 0);
        sched4!(m0, m1, m2, m3);
        rounds4!(m1, 4);
        sched4!(m1, m2, m3, m0);
        rounds4!(m2, 8);
        sched4!(m2, m3, m0, m1);
        rounds4!(m3, 12);
        sched4!(m3, m0, m1, m2);

        rounds4!(m0, 16);
        sched4!(m0, m1, m2, m3);
        rounds4!(m1, 20);
        sched4!(m1, m2, m3, m0);
        rounds4!(m2, 24);
        sched4!(m2, m3, m0, m1);
        rounds4!(m3, 28);
        sched4!(m3, m0, m1, m2);

        rounds4!(m0, 32);
        sched4!(m0, m1, m2, m3);
        rounds4!(m1, 36);
        sched4!(m1, m2, m3, m0);
        rounds4!(m2, 40);
        sched4!(m2, m3, m0, m1);
        rounds4!(m3, 44);
        sched4!(m3, m0, m1, m2);

        rounds4!(m0, 48);
        rounds4!(m1, 52);
        rounds4!(m2, 56);
        rounds4!(m3, 60);

        s0 = vaddq_u32(s0, orig_s0);
        s1 = vaddq_u32(s1, orig_s1);
    }

    vst1q_u32(state.as_mut_ptr(), s0);
    vst1q_u32(state.as_mut_ptr().add(4), s1);
}

fn compress_block_scalar(state: &mut [u32; 8], b: &[u8]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b_, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b_) ^ (a & c) ^ (b_ & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b_;
        b_ = a;
        a = t1.wrapping_add(t2);
    }
    for (x, y) in state.iter_mut().zip([a, b_, c, d, e, f, g, h]) {
        *x = x.wrapping_add(y);
    }
}

#[expect(clippy::chunks_exact_to_as_chunks)]
fn compress_blocks(state: &mut [u32; 8], blocks: &[u8]) {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            // SAFETY: runtime feature check confirmed ARMv8 SHA2 instructions are supported.
            unsafe {
                compress_blocks_arm_sha2(state, blocks);
            }
            return;
        }
    }
    for chunk in blocks.chunks_exact(64) {
        compress_block_scalar(state, chunk);
    }
}

impl Sha256 {
    pub fn update(&mut self, mut data: &[u8]) {
        self.len += data.len() as u64;
        if self.buf_len > 0 {
            let n = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + n].copy_from_slice(&data[..n]);
            self.buf_len += n;
            data = &data[n..];
            if self.buf_len == 64 {
                compress_blocks(&mut self.h, &self.buf);
                self.buf_len = 0;
            }
        }
        let full = data.len() & !63;
        if full > 0 {
            compress_blocks(&mut self.h, &data[..full]);
            data = &data[full..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn hex(mut self) -> String {
        let bits = self.len * 8;
        let mut pad = [0u8; 72];
        pad[0] = 0x80;
        let pad_len = if self.buf_len < 56 {
            56 - self.buf_len
        } else {
            120 - self.buf_len
        };
        pad[pad_len..pad_len + 8].copy_from_slice(&bits.to_be_bytes());
        let len = self.len;
        self.update(&pad[..pad_len + 8]);
        self.len = len;
        let mut out = String::with_capacity(64);
        use std::fmt::Write as _;
        for x in self.h {
            let _ = write!(out, "{x:08x}");
        }
        out
    }
}

pub fn sha256_hex(data: &[u8]) -> String {
    let mut s = Sha256::default();
    s.update(data);
    s.hex()
}

// Cache names can be replaced between indexing and load. Check the opened
// descriptor too, and never wait for a writer on an unexpected FIFO.
fn open_regular(path: &Path) -> std::io::Result<fs::File> {
    let file = fs::File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    if !file.metadata()?.is_file() {
        return Err(std::io::Error::other("expected a regular prefix file"));
    }
    Ok(file)
}

fn regular_metadata(path: &Path) -> Option<fs::Metadata> {
    fs::symlink_metadata(path)
        .ok()
        .filter(fs::Metadata::is_file)
}

// Another worker can still own a recent pending file, or it may have
// crashed. Never reuse its name. Keep the cleanup guard until publication.
fn pending_file(dir: &Path, stem: &str) -> std::io::Result<tempfile::NamedTempFile> {
    tempfile::Builder::new()
        .prefix(&format!("{stem}."))
        .suffix(".pending")
        .make_in(dir, |path| {
            fs::File::options()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW)
                .open(path)
        })
}

/// Hash the executable for the prefix and state cache identities. A versioned
/// install can launch through a symlink. Only resolve it here, outside the cache.
pub fn sha256_file(p: &Path) -> std::io::Result<String> {
    let executable = fs::canonicalize(p)?;
    let mut f = BufReader::with_capacity(1 << 20, open_regular(&executable)?);
    let mut s = Sha256::default();
    let mut b = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut b)?;
        if n == 0 {
            return Ok(s.hex());
        }
        s.update(&b[..n]);
    }
}

fn tokens_bytes(t: &[u32]) -> Vec<u8> {
    t.iter().flat_map(|x| x.to_le_bytes()).collect()
}

// The identity-scoped index is advisory. Only keys already validated by
// read_header enter the live cache. Missing or damaged records sort cold.
fn order_path(dir: &Path, identity: &str) -> PathBuf {
    dir.join(format!("{}.lru", entry_key(identity, &[])))
}
fn record_access(
    dir: &Path,
    identity: &str,
    entries: &mut [Entry],
    key: &str,
) -> std::io::Result<()> {
    use std::io::Write;
    let seq = entries.iter().map(|e| e.seq).max().unwrap_or(0);
    if seq == u64::MAX {
        entries.sort_by_key(|e| e.seq);
        for (i, e) in entries.iter_mut().enumerate() {
            e.seq = i as u64;
        }
    }
    let next = entries.iter().map(|e| e.seq).max().unwrap_or(0) + 1;
    let Some(entry) = entries.iter_mut().find(|e| e.key == key) else {
        return Ok(());
    };
    entry.seq = next;
    let path = order_path(dir, identity);
    let mut f = pending_file(dir, "lru")?;
    for e in entries.iter() {
        writeln!(f, "{} {}", e.key, e.seq)?;
    }
    f.as_file().sync_all()?;
    f.persist(path)?;
    fsync_dir(dir);
    Ok(())
}
struct Entry {
    seq: u64,
    key: String,
    tokens: Vec<u32>,
    stamp: Option<FileStamp>,
}

// The manifest is a disposable, per-identity snapshot. An unmatched record
// (including a foreign .bin) is checked against the file's header on open.
const MANIFEST_MAGIC: &[u8; 8] = b"OXEPFM01";
const MANIFEST_LIMIT: u64 = 64 << 20;
const MANIFEST_RECORD_BYTES: u64 = 64 + 7 * 8 + 4;
const MAX_PREFIX_TOKENS: u64 = 1 << 22;
const FOREIGN: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileStamp {
    size: u64,
    metadata: [u64; 6],
}

impl From<fs::Metadata> for FileStamp {
    fn from(m: fs::Metadata) -> Self {
        Self {
            size: m.len(),
            metadata: [
                m.dev(),
                m.ino(),
                m.mtime() as u64,
                m.mtime_nsec() as u64,
                m.ctime() as u64,
                m.ctime_nsec() as u64,
            ],
        }
    }
}

type Manifest = HashMap<String, (FileStamp, Option<Vec<u32>>)>;

fn manifest_path(dir: &Path, identity: &str) -> PathBuf {
    order_path(dir, identity).with_extension("manifest")
}

fn read_bytes<const N: usize>(r: &mut dyn Read) -> std::io::Result<[u8; N]> {
    let mut bytes = [0; N];
    r.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn valid_key(key: &str) -> bool {
    key.len() == 64
        && key
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn read_manifest(path: &Path) -> Option<Manifest> {
    let file = open_regular(path).ok()?;
    let metadata = file.metadata().ok()?;
    let len = metadata.len();
    if !(80..=MANIFEST_LIMIT).contains(&len) {
        return None;
    }
    let mut file = BufReader::new(file);
    let mut r = CheckedReader {
        r: &mut file,
        left: len - 8,
        sum: Check64::default(),
    };
    if &read_bytes::<8>(&mut r).ok()? != MANIFEST_MAGIC
        || read_bytes::<64>(&mut r).ok()? != path.file_stem()?.as_encoded_bytes()
    {
        return None;
    }
    let mut records = HashMap::new();
    while r.left > 0 {
        let key = String::from_utf8(read_bytes::<64>(&mut r).ok()?.into()).ok()?;
        if !valid_key(&key) {
            return None;
        }
        let size = u64::from_le_bytes(read_bytes(&mut r).ok()?);
        let mut metadata = [0; 6];
        for field in &mut metadata {
            *field = u64::from_le_bytes(read_bytes(&mut r).ok()?);
        }
        let nt = u32::from_le_bytes(read_bytes(&mut r).ok()?);
        let tokens = if nt == FOREIGN {
            None
        } else {
            let nt = u64::from(nt);
            if nt > MAX_PREFIX_TOKENS || nt * 4 > r.left || nt * 4 > size {
                return None;
            }
            let mut tokens = Vec::with_capacity(nt as usize);
            let mut bytes = [[0; 4]; 1024];
            while tokens.len() < nt as usize {
                let take = bytes.len().min(nt as usize - tokens.len());
                let chunk = &mut bytes[..take];
                r.read_exact(chunk.as_flattened_mut()).ok()?;
                tokens.extend(chunk.iter().copied().map(u32::from_le_bytes));
            }
            Some(tokens)
        };
        if records
            .insert(key, (FileStamp { size, metadata }, tokens))
            .is_some()
        {
            return None;
        }
    }
    (r.sum.finish() == u64::from_le_bytes(read_bytes(&mut file).ok()?)
        && file.fill_buf().ok()?.is_empty())
    .then_some(records)
}

fn write_manifest(path: &Path, entries: &[Entry], foreign: &HashMap<String, FileStamp>) {
    let dir = path.parent().unwrap();
    let write = || -> std::io::Result<()> {
        let mut f = pending_file(dir, "manifest")?;
        let mut w = BufWriter::new(f.as_file_mut());
        let mut checked = CheckedWriter {
            w: &mut w,
            sum: Check64::default(),
        };
        checked.write_all(MANIFEST_MAGIC)?;
        checked.write_all(path.file_stem().unwrap().as_encoded_bytes())?;
        let mut record =
            |key: &str, stamp: FileStamp, tokens: Option<&[u32]>| -> std::io::Result<()> {
                let nt = tokens.map_or(FOREIGN, |ts| ts.len() as u32);
                let tokens = tokens.unwrap_or_default();
                if checked.sum.len + MANIFEST_RECORD_BYTES + tokens.len() as u64 * 4 + 8
                    > MANIFEST_LIMIT
                {
                    return Err(std::io::Error::other("prefix manifest size limit"));
                }
                checked.write_all(key.as_bytes())?;
                checked.write_all(&stamp.size.to_le_bytes())?;
                for field in stamp.metadata {
                    checked.write_all(&field.to_le_bytes())?;
                }
                checked.write_all(&nt.to_le_bytes())?;
                let mut bytes = [[0; 4]; 1024];
                for chunk in tokens.chunks(bytes.len()) {
                    for (dst, token) in bytes.iter_mut().zip(chunk) {
                        *dst = token.to_le_bytes();
                    }
                    checked.write_all(bytes[..chunk.len()].as_flattened())?;
                }
                Ok(())
            };
        for entry in entries {
            if let Some(stamp) = entry
                .stamp
                .filter(|_| entry.tokens.len() as u64 <= MAX_PREFIX_TOKENS)
            {
                record(&entry.key, stamp, Some(&entry.tokens))?;
            }
        }
        if !foreign.is_empty() {
            let owned: HashSet<_> = entries.iter().map(|e| &e.key).collect();
            for (key, stamp) in foreign {
                if !owned.contains(key) {
                    record(key, *stamp, None)?;
                }
            }
        }
        let sum = checked.sum.finish();
        w.write_all(&sum.to_le_bytes())?;
        w.into_inner()?.sync_all()?;
        f.persist(path)?;
        fsync_dir(dir);
        Ok(())
    };
    // The .bin files remain authoritative if the index cannot be published.
    let _ = write();
}

pub struct PrefixStore {
    pub dir: PathBuf,
    pub max_bytes: u64,
    /// smallest prefix worth storing (tokens)
    pub min_tokens: usize,
    /// FLASH-PREFIX-2: skip a save unless MemAvailable >= this floor + 2 x the entry (the state buffer + its
    /// page cache until the write drops it). 0 = always save (the MoE default).
    pub save_floor_bytes: u64,
    /// MemAvailable reader (tests replace it)
    pub mem_available: fn() -> Option<u64>,
    identity: String,
    entries: Arc<Mutex<Vec<Entry>>>,
    foreign: Arc<HashMap<String, FileStamp>>,
    in_flight: Arc<Mutex<std::collections::HashSet<String>>>,
    writers: Vec<std::thread::JoinHandle<()>>,
}

/// Outcome of [`PrefixStore::load`].
pub struct Loaded {
    pub n: usize,
    pub ms: f64,
}

/// fsync a directory (after a rename into it), best effort.
fn fsync_dir(p: &Path) {
    if let Ok(f) = fs::File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY)
        .open(p)
    {
        let _ = f.sync_all();
    }
}

impl PrefixStore {
    /// Open (create) `dir` for entries of `identity`; drops stale `.pending` files, indexes
    /// the entries of this identity and applies the size cap.
    pub fn open(
        dir: &Path,
        identity: String,
        max_bytes: u64,
        min_tokens: usize,
    ) -> Result<PrefixStore, String> {
        fs::create_dir_all(dir).map_err(|e| format!("prefix store {}: {e}", dir.display()))?;
        let root = fs::File::options()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY)
            .open(dir)
            .map_err(|e| format!("prefix store {}: {e}", dir.display()))?;
        let _ = root.set_permissions(fs::Permissions::from_mode(0o700));
        let manifest_path = manifest_path(dir, &identity);
        let manifest = read_manifest(&manifest_path);
        let mut refresh = manifest.is_none();
        let mut manifest = manifest.unwrap_or_default();
        let mut entries = Vec::new();
        let mut foreign = HashMap::new();
        for de in fs::read_dir(dir)
            .map_err(|e| format!("prefix store {}: {e}", dir.display()))?
            .flatten()
        {
            let p = de.path();
            match p.extension().and_then(|e| e.to_str()) {
                Some("pending") => {
                    // only stale ones: a fresh .pending may be another server's write in progress
                    // in a shared directory (W4-4 c)
                    let stale = regular_metadata(&p)
                        .and_then(|m| m.modified().ok())
                        .and_then(|t| t.elapsed().ok())
                        .map(|a| a.as_secs() > 600)
                        .unwrap_or(false);
                    if stale {
                        let _ = fs::remove_file(&p);
                    }
                }
                Some("bin") => {
                    let Some(key) = p
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .filter(|key| valid_key(key))
                    else {
                        continue;
                    };
                    let cached = manifest.remove(key).filter(|(stamp, _)| {
                        regular_metadata(&p).is_some_and(|m| FileStamp::from(m) == *stamp)
                    });
                    let Some((stamp, tokens)) = cached.or_else(|| {
                        refresh = true;
                        let (stamp, tokens) = read_header(&p, &identity).ok()?;
                        Some((stamp, tokens.filter(|t| key == entry_key(&identity, t))))
                    }) else {
                        continue;
                    };
                    if let Some(tokens) = tokens {
                        entries.push(Entry {
                            seq: 0,
                            key: key.to_owned(),
                            tokens,
                            stamp: Some(stamp),
                        });
                    } else {
                        foreign.insert(key.to_owned(), stamp);
                    }
                }
                _ => {}
            }
        }
        if let Ok(f) = open_regular(&order_path(dir, &identity)) {
            use std::io::Read;
            let mut order = String::new();
            if f.take(16 << 20).read_to_string(&mut order).is_ok() {
                let index: std::collections::HashMap<_, _> = order
                    .lines()
                    .filter_map(|line| {
                        let (k, v) = line.split_once(' ')?;
                        Some((k, v.parse::<u64>().ok()?))
                    })
                    .collect();
                for entry in &mut entries {
                    entry.seq = index.get(entry.key.as_str()).copied().unwrap_or(0);
                }
            }
        }
        let st = PrefixStore {
            dir: dir.to_path_buf(),
            max_bytes,
            min_tokens,
            save_floor_bytes: 0,
            mem_available: proc_mem_available,
            identity,
            entries: Arc::new(Mutex::new(entries)),
            foreign: Arc::new(foreign),
            in_flight: Arc::new(Mutex::new(std::collections::HashSet::new())),
            writers: Vec::new(),
        };
        if prune(&st.dir, st.max_bytes, None, &st.entries) || refresh || !manifest.is_empty() {
            st.refresh_manifest();
        }
        Ok(st)
    }

    fn refresh_manifest(&self) {
        let entries = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        write_manifest(
            &manifest_path(&self.dir, &self.identity),
            &entries,
            &self.foreign,
        );
    }

    /// Delete this store's entries not used for `ttl` (file mtime; a load touches it). Other
    /// identities' files in the same directory are never touched (W4-4 c). Returns how many.
    pub fn prune_older_than(&mut self, ttl: std::time::Duration) -> usize {
        // Writers publish a manifest with their own snapshot of foreign keys.
        // Join before taking the entries lock or changing that snapshot.
        self.flush();
        let mut es = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        let mut gone = 0;
        let older = |p: &Path| {
            regular_metadata(p)
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.elapsed().ok())
                .map(|a| a > ttl)
                .unwrap_or(false)
        };
        es.retain(|e| {
            let p = self.dir.join(format!("{}.bin", e.key));
            if older(&p) && fs::remove_file(&p).is_ok() {
                gone += 1;
                false
            } else {
                true
            }
        });
        // Orphans of this model from an older build (another server sha or ubatch): every rebuild
        // starts a new identity, and nothing else would ever remove them. Only files with the
        // store's magic, the SAME model component and an mtime past the TTL (a live server of that
        // identity touches its files on load); other models' files and foreign files stay.
        let own: std::collections::HashSet<String> = es.iter().map(|e| e.key.clone()).collect();
        drop(es);
        let mine = model_of(&self.identity);
        if let (Some(mine), Ok(rd)) = (mine, fs::read_dir(&self.dir)) {
            for d in rd.flatten() {
                let p = d.path();
                if p.extension().and_then(|e| e.to_str()) != Some("bin") {
                    continue;
                }
                let stem = p
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if own.contains(&stem) || !older(&p) {
                    continue;
                }
                let same_model = read_identity(&p).as_deref().and_then(model_of) == Some(mine);
                if same_model && fs::remove_file(&p).is_ok() {
                    gone += 1;
                }
            }
        }
        if gone > 0 {
            // The sweep may have removed foreign entries as well.
            Arc::make_mut(&mut self.foreign)
                .retain(|key, _| regular_metadata(&self.dir.join(format!("{key}.bin"))).is_some());
            self.refresh_manifest();
        }
        gone
    }

    /// Delete this store's entries whose tokens match `f` (cache clear / session clear across the
    /// legacy stores, Codex P2/P3 review 1-3). Waits for pending writes first. Returns how many.
    pub fn remove_where(&mut self, f: &dyn Fn(&[u32]) -> bool) -> usize {
        self.flush();
        let mut es = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        let before = es.len();
        es.retain(|e| {
            if f(&e.tokens) {
                let _ = fs::remove_file(self.dir.join(format!("{}.bin", e.key)));
                false
            } else {
                true
            }
        });
        let gone = before - es.len();
        drop(es);
        if gone > 0 {
            self.refresh_manifest();
        }
        gone
    }

    /// FLASH-PREFIX-2: may an entry of about `entry_bytes` be built and written now? False when a floor is set and
    /// MemAvailable (unknown = no) is below floor + 2 x entry, or while an earlier write still holds its buffer
    /// (never two ~285 MB Flash states in memory at once). A skipped save only costs the disk hit later.
    pub fn save_allowed(&mut self, entry_bytes: u64) -> Result<(), String> {
        self.writers.retain(|h| !h.is_finished());
        if self.save_floor_bytes == 0 {
            return Ok(());
        }
        if !self.writers.is_empty() {
            return Err("an earlier entry is still being written".into());
        }
        let need = entry_bytes
            .saturating_mul(2)
            .saturating_add(self.save_floor_bytes);
        match (self.mem_available)() {
            Some(a) if a >= need => Ok(()),
            Some(a) => Err(format!(
                "MemAvailable {} MiB < floor {} MiB + 2 x entry {} MiB",
                a >> 20,
                self.save_floor_bytes >> 20,
                entry_bytes >> 20
            )),
            None => Err("MemAvailable unknown".into()),
        }
    }

    pub fn n_entries(&self) -> usize {
        self.entries.lock().unwrap_or_else(|p| p.into_inner()).len()
    }

    /// Length of the longest stored prefix of `prompt` that is <= `limit` tokens.
    pub fn best(&self, prompt: &[u32], limit: usize) -> Option<usize> {
        let es = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        es.iter()
            .filter(|e| e.tokens.len() <= limit && prompt.starts_with(&e.tokens))
            .map(|e| e.tokens.len())
            .max()
    }

    pub fn contains(&self, tokens: &[u32]) -> bool {
        if self
            .entries
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .any(|e| e.tokens == tokens)
        {
            return true;
        }
        let key = entry_key(&self.identity, tokens);
        self.in_flight
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&key)
    }

    /// Load the entry for `prompt[..n]` into `eng`, and on success seed `prompt[..n]` into the
    /// active tenant-scoped `WorkspaceSam` (if any) so cold restarts immediately get `SAM-15` hits.
    pub fn load_and_seed<E: Engine>(
        &self,
        eng: &mut E,
        prompt: &[u32],
        n: usize,
        sam_scope: Option<&crate::workspace_sam::WorkspaceSamScope>,
    ) -> Result<Loaded, String> {
        let loaded = self.load(eng, prompt, n)?;
        if let Some(scope) = sam_scope {
            scope.observe_tokens(&prompt[..n]);
        }
        Ok(loaded)
    }

    /// Load the entry for `prompt[..n]` into `eng`. On error the entry is discarded and the
    /// engine state is undefined (the caller resets it).
    pub fn load<E: Engine>(&self, eng: &mut E, prompt: &[u32], n: usize) -> Result<Loaded, String> {
        let t0 = std::time::Instant::now();
        let key = entry_key(&self.identity, &prompt[..n]);
        let path = self.dir.join(format!("{key}.bin"));
        let r = (|| -> Result<fs::File, String> {
            let f = open_regular(&path).map_err(|e| e.to_string())?;
            let file_len = f.metadata().map_err(|e| e.to_string())?.len();
            let mut r = BufReader::with_capacity(4 << 20, f);
            let (toks, check) = read_header_v(&mut r, &self.identity, file_len)
                .map_err(|e| e.to_string())?
                .ok_or("identity mismatch or bad header")?;
            if toks[..] != prompt[..n] {
                return Err("token mismatch".into());
            }
            match check {
                Some((len, sum)) => {
                    // the stored state length must be exactly what follows the header in this file
                    let hdr =
                        header_len(&self.identity, toks.len()).ok_or("header size overflow")?;
                    if file_len.checked_sub(hdr) != Some(len) {
                        return Err(format!("state length {len} does not match the file ({file_len} bytes, header {hdr})"));
                    }
                    let mut cr = CheckedReader {
                        r: &mut r,
                        left: len,
                        sum: Check64::default(),
                    };
                    let res = eng.load_state(&mut cr, n).map_err(|e| e.0);
                    let (left, got) = (cr.left, cr.sum.finish());
                    res?;
                    if left != 0 {
                        return Err(format!(
                            "the engine read {left} bytes less than the stored state"
                        ));
                    }
                    if got != sum {
                        return Err("state checksum mismatch".into());
                    }
                }
                None => eng.load_state(&mut r, n).map_err(|e| e.0)?,
            }
            let mut extra = [0u8; 1];
            if r.read(&mut extra).map_err(|e| e.to_string())? != 0 {
                return Err("trailing bytes".into());
            }
            drop_pages(r.get_ref());
            Ok(r.into_inner())
        })();
        match r {
            Ok(f) => {
                let _ = f.set_modified(SystemTime::now());
                let mut entries = self.entries.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(entry) = entries.iter_mut().find(|e| e.key == key) {
                    entry.stamp = f.metadata().ok().map(FileStamp::from);
                }
                let _ = record_access(&self.dir, &self.identity, &mut entries, &key);
                Ok(Loaded {
                    n,
                    ms: t0.elapsed().as_secs_f64() * 1e3,
                })
            }
            Err(e) => {
                let _ = fs::remove_file(&path);
                self.entries
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .retain(|x| x.key != key);
                self.refresh_manifest();
                Err(format!("prefix store: {}: {e}", path.display()))
            }
        }
    }

    /// Store `state` (bytes of [`Engine::save_state`]) for `tokens` in the background.
    pub fn save_async(&mut self, tokens: Vec<u32>, state: Vec<u8>) {
        self.writers.retain(|h| !h.is_finished());
        let key = entry_key(&self.identity, &tokens);
        {
            let mut fl = self.in_flight.lock().unwrap_or_else(|p| p.into_inner());
            if !fl.insert(key.clone()) {
                return; // already being written in the background
            }
        }
        let (dir, identity, entries, foreign, in_flight, max_bytes) = (
            self.dir.clone(),
            self.identity.clone(),
            self.entries.clone(),
            self.foreign.clone(),
            self.in_flight.clone(),
            self.max_bytes,
        );
        let h = std::thread::spawn(move || {
            struct InFlightGuard {
                set: Arc<Mutex<std::collections::HashSet<String>>>,
                key: String,
            }
            impl Drop for InFlightGuard {
                fn drop(&mut self) {
                    self.set
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .remove(&self.key);
                }
            }
            let _guard = InFlightGuard {
                set: in_flight,
                key: key.clone(),
            };
            let fin = dir.join(format!("{key}.bin"));
            let w = (|| -> std::io::Result<Option<FileStamp>> {
                let mut w = BufWriter::with_capacity(4 << 20, pending_file(&dir, &key)?);
                w.write_all(MAGIC2)?;
                w.write_all(&(identity.len() as u32).to_le_bytes())?;
                w.write_all(identity.as_bytes())?;
                w.write_all(&(tokens.len() as u64).to_le_bytes())?;
                w.write_all(&tokens_bytes(&tokens))?;
                w.write_all(&(state.len() as u64).to_le_bytes())?;
                w.write_all(&check64(&state).to_le_bytes())?;
                w.write_all(&state)?;
                let pending = w.into_inner().map_err(|e| e.into_error())?;
                pending.as_file().sync_all()?;
                drop_pages(pending.as_file());
                let f = pending.persist(&fin)?;
                fsync_dir(&dir); // audit v0.1.2 N5: the rename itself survives a power cut
                Ok(f.metadata().ok().map(FileStamp::from))
            })();
            match w {
                Ok(stamp) => {
                    let mut es = entries.lock().unwrap_or_else(|p| p.into_inner());
                    if let Some(entry) = es.iter_mut().find(|e| e.key == key) {
                        entry.stamp = stamp;
                    } else {
                        es.push(Entry {
                            seq: 0,
                            key: key.clone(),
                            tokens,
                            stamp,
                        });
                    }
                    let _ = record_access(&dir, &identity, &mut es, &key);
                    drop(es);
                    prune(&dir, max_bytes, Some(&key), &entries);
                    let es = entries.lock().unwrap_or_else(|p| p.into_inner());
                    write_manifest(&manifest_path(&dir, &identity), &es, &foreign);
                }
                Err(e) => eprintln!("oxe-server: prefix store write failed: {e}"),
            }
        });
        self.writers.push(h);
    }

    /// LONG-CTX: store an entry for `tokens` synchronously, streaming the state from `write` (the
    /// engine's `save_state`) straight into the file: no state buffer in RAM (a 128K f16 state is
    /// 2.75 GiB). Same file bytes as [`PrefixStore::save_async`] of the same state: the header is
    /// written with a zero length / checksum, both patched after the stream. The page cache of the
    /// file is dropped after the sync. Returns the state's length.
    pub fn save_stream(
        &mut self,
        tokens: &[u32],
        write: &mut dyn FnMut(&mut dyn Write) -> Result<(), String>,
    ) -> Result<u64, String> {
        use std::io::{Seek, SeekFrom};
        let key = entry_key(&self.identity, tokens);
        let fin = self.dir.join(format!("{key}.bin"));
        let hdr = header_len(&self.identity, tokens.len()).ok_or("header size overflow")?;
        let (len, stamp) = (|| -> Result<(u64, Option<FileStamp>), String> {
            let io = |e: std::io::Error| e.to_string();
            let (f, pending) = pending_file(&self.dir, &key).map_err(io)?.into_parts();
            let mut w = BufWriter::with_capacity(4 << 20, DropBehind { f, off: 0, done: 0 });
            w.write_all(MAGIC2).map_err(io)?;
            w.write_all(&(self.identity.len() as u32).to_le_bytes())
                .map_err(io)?;
            w.write_all(self.identity.as_bytes()).map_err(io)?;
            w.write_all(&(tokens.len() as u64).to_le_bytes())
                .map_err(io)?;
            w.write_all(&tokens_bytes(tokens)).map_err(io)?;
            w.write_all(&[0u8; 16]).map_err(io)?;
            let mut cw = CheckedWriter {
                w: &mut w,
                sum: Check64::default(),
            };
            write(&mut cw)?;
            let (len, sum) = (cw.sum.len, cw.sum.finish());
            let mut f = w.into_inner().map_err(|e| e.into_error().to_string())?.f;
            f.seek(SeekFrom::Start(hdr - 16)).map_err(io)?;
            f.write_all(&len.to_le_bytes()).map_err(io)?;
            f.write_all(&sum.to_le_bytes()).map_err(io)?;
            f.sync_all().map_err(io)?;
            drop_pages(&f);
            pending.persist(&fin).map_err(|e| io(e.error))?;
            fsync_dir(&self.dir); // audit v0.1.2 N5
            Ok((len, f.metadata().ok().map(FileStamp::from)))
        })()
        .map_err(|e| format!("prefix store stream write: {e}"))?;
        let mut es = self.entries.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = es.iter_mut().find(|e| e.key == key) {
            entry.stamp = stamp;
        } else {
            es.push(Entry {
                seq: 0,
                key: key.clone(),
                tokens: tokens.to_vec(),
                stamp,
            });
        }
        let _ = record_access(&self.dir, &self.identity, &mut es, &key);
        drop(es);
        prune(&self.dir, self.max_bytes, Some(&key), &self.entries);
        self.refresh_manifest();
        Ok(len)
    }

    /// Wait for background writes (tests, shutdown).
    pub fn flush(&mut self) {
        for h in self.writers.drain(..) {
            let _ = h.join();
        }
    }
}

fn entry_key(identity: &str, tokens: &[u32]) -> String {
    let mut s = Sha256::default();
    s.update(&(identity.len() as u64).to_le_bytes());
    s.update(identity.as_bytes());
    s.update(&tokens_bytes(tokens));
    s.hex()
}

fn read_header(p: &Path, identity: &str) -> std::io::Result<(FileStamp, Option<Vec<u32>>)> {
    let f = open_regular(p)?;
    let stamp = FileStamp::from(f.metadata()?);
    let mut r = BufReader::new(f);
    let tokens = match read_header_v(&mut r, identity, stamp.size) {
        Ok(header) => header.map(|h| h.0),
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => None,
        Err(e) => return Err(e),
    };
    if FileStamp::from(r.get_ref().metadata()?) != stamp {
        return Err(std::io::Error::other("prefix file changed during indexing"));
    }
    Ok((stamp, tokens))
}

/// Bytes of an `OXEPFX02` header (magic .. checksum) for `identity` and `n_tokens` tokens.
fn header_len(identity: &str, n_tokens: usize) -> Option<u64> {
    (n_tokens as u64)
        .checked_mul(4)?
        .checked_add(8 + 4 + identity.len() as u64 + 8 + 16)
}

/// Header of an entry: Some(tokens) if it belongs to `identity`.
/// The identity string of an entry file (magic checked), whatever identity it has.
fn read_identity(p: &Path) -> Option<String> {
    let mut r = BufReader::new(open_regular(p).ok()?);
    let mut m = [0u8; 8];
    r.read_exact(&mut m).ok()?;
    if &m != MAGIC && &m != MAGIC2 {
        return None;
    }
    let mut u = [0u8; 4];
    r.read_exact(&mut u).ok()?;
    let n = u32::from_le_bytes(u) as usize;
    if n == 0 || n > 4096 {
        return None;
    }
    let mut id = vec![0u8; n];
    r.read_exact(&mut id).ok()?;
    String::from_utf8(id).ok()
}

/// The `model=...` component of an identity string (see [`identity`]).
fn model_of(identity: &str) -> Option<&str> {
    identity.split(' ').find(|c| c.starts_with("model="))
}

/// Header of an entry: Some(tokens) if it belongs to `identity`, plus the state's (length, checksum) of an `OXEPFX02` entry (None:
/// an `OXEPFX01` entry, which has neither).
/// `file_len` bounds every count before it sizes an allocation (a corrupt or crafted header is a miss).
#[expect(clippy::type_complexity)]
fn read_header_v(
    r: &mut dyn Read,
    identity: &str,
    file_len: u64,
) -> std::io::Result<Option<(Vec<u32>, Option<(u64, u64)>)>> {
    let mut m = [0u8; 8];
    r.read_exact(&mut m)?;
    let v2 = &m == MAGIC2;
    if &m != MAGIC && !v2 {
        return Ok(None);
    }
    let mut u = [0u8; 4];
    r.read_exact(&mut u)?;
    let n = u32::from_le_bytes(u) as usize;
    if n != identity.len() {
        return Ok(None);
    }
    let mut id = vec![0u8; n];
    r.read_exact(&mut id)?;
    if id != identity.as_bytes() {
        return Ok(None);
    }
    let mut u8b = [0u8; 8];
    r.read_exact(&mut u8b)?;
    let nt = u64::from_le_bytes(u8b);
    if nt > MAX_PREFIX_TOKENS || nt.checked_mul(4).is_none_or(|b| b > file_len) {
        return Ok(None);
    }
    let nt = nt as usize;
    let mut b = vec![0u8; nt * 4];
    r.read_exact(&mut b)?;
    let toks = b
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    if !v2 {
        return Ok(Some((toks, None)));
    }
    let mut l = [0u8; 8];
    r.read_exact(&mut l)?;
    let mut c = [0u8; 8];
    r.read_exact(&mut c)?;
    Ok(Some((
        toks,
        Some((u64::from_le_bytes(l), u64::from_le_bytes(c))),
    )))
}

/// Delete this store's least recently used entries until they fit `max_bytes`. Only files
/// indexed under this store's identity (header magic + identity checked at open, or written by
/// it) are counted or deleted: a directory shared with another model or engine is left alone
/// (W4-4 c), so the cap is per identity.
fn prune(dir: &Path, max_bytes: u64, keep: Option<&str>, entries: &Mutex<Vec<Entry>>) -> bool {
    let mut entries = entries.lock().unwrap_or_else(|p| p.into_inner());
    let before = entries.len();
    let mut files: Vec<_> = entries
        .iter()
        .filter_map(|e| {
            let path = dir.join(format!("{}.bin", e.key));
            Some((e.seq, regular_metadata(&path)?.len(), path))
        })
        .collect();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    files.sort();
    for (_, len, p) in files {
        if total <= max_bytes {
            break;
        }
        let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
        if Some(stem.as_str()) == keep {
            continue;
        }
        if fs::remove_file(&p).is_ok() {
            total -= len;
            entries.retain(|e| e.key != stem);
        }
    }
    entries.len() != before
}

/// The directory of `file` when `dir` lies inside it (both canonicalized; `dir` may not exist
/// yet: its nearest existing ancestor is used). Flash refuses a prefix store there (O-21: the
/// expert sidecar may sit on an unencrypted partition; prompts must not).
pub fn inside_dir_of(dir: &Path, file: Option<&Path>) -> Option<PathBuf> {
    let side = fs::canonicalize(file?.parent()?).ok()?;
    let mut probe = if dir.is_absolute() {
        dir.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(dir)
    };
    let mut rest = Vec::new();
    let base = loop {
        if let Ok(c) = fs::canonicalize(&probe) {
            break c;
        }
        rest.push(probe.file_name()?.to_os_string());
        probe = probe.parent()?.to_path_buf();
    };
    let full = rest.iter().rev().fold(base, |p, c| p.join(c));
    full.starts_with(&side).then_some(side)
}

pub fn engine_identity(model: &Path, state_id: &str, ubatch: usize, arith: &str) -> String {
    version_identity(identity(model, state_id, ubatch), arith)
}

fn version_identity(base: String, arith: &str) -> String {
    format!("{base} prefix-v2 arith={arith}")
}

#[test]
fn prefix_namespace_isolates_arithmetic_and_legacy_entries() {
    let cpu = version_identity("same".into(), "cpu");
    assert_ne!(cpu, "same");
    assert_ne!(cpu, version_identity("same".into(), "metal"));
}

/// Identity string for a model file and engine (see the module docs).
pub fn identity(model: &Path, state_id: &str, ubatch: usize) -> String {
    let model_id = model_id(model);
    let exe = std::env::current_exe()
        .ok()
        .and_then(|p| sha256_file(&p).ok())
        .unwrap_or_else(|| "unknown".into());
    format!("model={model_id} server=sha256:{exe} state={state_id} ubatch={ubatch}")
}

/// The model component of an identity: `sha256:<OXE_MODEL_SHA256>` (the controller sets it), else
/// the file's canonical path, size and mtime.
pub fn model_id(model: &Path) -> String {
    if model.is_dir() {
        // Never share GGUF identities, including controller-supplied hashes.
        return format!(
            "safetensors:{}",
            fs::canonicalize(model)
                .unwrap_or_else(|_| model.to_owned())
                .display()
        );
    }
    match std::env::var("OXE_MODEL_SHA256") {
        Ok(s) if s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()) => {
            format!("sha256:{}", s.to_ascii_lowercase())
        }
        _ => {
            let m = fs::metadata(model).ok();
            let mtime = m
                .as_ref()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            format!(
                "file:{}:{}:{}",
                fs::canonicalize(model)
                    .unwrap_or(model.to_path_buf())
                    .display(),
                m.map(|m| m.len()).unwrap_or(0),
                mtime
            )
        }
    }
}

#[cfg(test)]
mod v055_prefix_sam_tests {
    use super::*;
    use crate::engine::StubEngine;
    use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};

    #[test]
    fn executable_identity_follows_a_versioned_link_but_cache_opens_refuse_it() {
        let root = tempfile::tempdir().unwrap();
        let bin = root.path().join("bin");
        let release = root.path().join("lib/oxe/v1");
        fs::create_dir(&bin).unwrap();
        fs::create_dir_all(&release).unwrap();
        let target = release.join("oxe-server");
        let link = bin.join("oxe-server");
        fs::write(&target, b"versioned executable").unwrap();
        std::os::unix::fs::symlink("../lib/oxe/v1/oxe-server", &link).unwrap();

        assert_eq!(
            sha256_file(&link).unwrap(),
            sha256_hex(b"versioned executable")
        );
        assert!(open_regular(&link).is_err());
        assert!(sha256_file(&release).is_err());
    }

    #[test]
    fn ignores_symlinked_cache_files_and_leaves_pending_links_untouched() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let open = || PrefixStore::open(path, "fixture".into(), 1 << 20, 1).unwrap();
        let mut store = open();
        let tokens = [7; 16];
        let key = entry_key("fixture", &tokens);
        store.save_stream(&tokens, &mut |_| Ok(())).unwrap();
        for file in [
            path.join(format!("{key}.bin")),
            manifest_path(path, "fixture"),
            order_path(path, "fixture"),
        ] {
            let target = file.with_extension(format!(
                "{}-target",
                file.extension().unwrap().to_str().unwrap()
            ));
            fs::rename(&file, &target).unwrap();
            symlink(target, &file).unwrap();
            assert!(open_regular(&file).is_err());
            assert!(regular_metadata(&file).is_none());
        }
        assert!(read_manifest(&manifest_path(path, "fixture")).is_none());
        assert!(!open().contains(&tokens));
        let mut engine = StubEngine::new(1024, 256, 255, vec![]);
        assert!(store.load(&mut engine, &tokens, tokens.len()).is_err());
        let pending = path.join(format!("{key}.pending"));
        let target = path.join("outside");
        fs::write(&target, b"unchanged").unwrap();
        symlink(&target, &pending).unwrap();
        store.save_stream(&tokens, &mut |_| Ok(())).unwrap();
        store.save_async(tokens.to_vec(), vec![0; 16]);
        store.flush();
        assert!(open().contains(&tokens));
        assert_eq!(fs::read(target).unwrap(), b"unchanged");
        assert!(pending.is_symlink());
    }

    #[test]
    fn recent_abandoned_pending_files_do_not_block_either_writer() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let open = || PrefixStore::open(path, "fixture".into(), 1 << 20, 1).unwrap();
        let tokens = [7; 16];
        let key = entry_key("fixture", &tokens);
        let legacy = path.join(format!("{key}.pending"));
        fs::write(&legacy, b"partial").unwrap();
        // Simulate a crash after creation, before the temporary file is renamed.
        let (mut file, abandoned) = pending_file(path, &key).unwrap().keep().unwrap();
        file.write_all(b"partial").unwrap();
        drop(file);
        let mut engine = StubEngine::new(1024, 256, 255, vec![]);
        engine.prefill(&tokens).unwrap();
        let state = engine.save_state_vec().unwrap();
        for background in [false, true] {
            let mut store = open();
            assert!(!store.contains(&tokens));
            if background {
                store.save_async(tokens.to_vec(), state.clone());
                store.flush();
            } else {
                store
                    .save_stream(&tokens, &mut |w| {
                        w.write_all(&state).map_err(|e| e.to_string())
                    })
                    .unwrap();
            }
            engine.reset();
            open().load(&mut engine, &tokens, tokens.len()).unwrap();
            assert_eq!(fs::read(&legacy).unwrap(), b"partial");
            assert_eq!(fs::read(&abandoned).unwrap(), b"partial");
            fs::remove_file(path.join(format!("{key}.bin"))).unwrap();
        }
        assert!(open()
            .save_stream(&tokens, &mut |_| Err("cancelled".into()))
            .is_err());
        let pending = || {
            fs::read_dir(path)
                .unwrap()
                .flatten()
                .filter(|e| e.path().extension().is_some_and(|x| x == "pending"))
                .count()
        };
        assert_eq!(pending(), 2);
        for file in [&legacy, &abandoned] {
            fs::File::options()
                .write(true)
                .open(file)
                .unwrap()
                .set_modified(SystemTime::UNIX_EPOCH)
                .unwrap();
        }
        drop(open());
        assert_eq!(pending(), 0);
    }

    #[test]
    fn ttl_sweep_joins_writers_before_removing_old_identity() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let open = |id: &str| PrefixStore::open(path, id.into(), 1 << 20, 1).unwrap();
        let old = "model=test server=old";
        let new = "model=test server=new";
        open(old).save_stream(&[1], &mut |_| Ok(())).unwrap();
        let key = entry_key(old, &[1]);
        fs::File::options()
            .write(true)
            .open(path.join(format!("{key}.bin")))
            .unwrap()
            .set_modified(SystemTime::UNIX_EPOCH)
            .unwrap();
        let mut store = open(new);
        assert!(store.foreign.contains_key(&key));
        store.save_async(vec![2], vec![3]);
        assert_eq!(
            store.prune_older_than(std::time::Duration::from_secs(60)),
            1
        );
        assert!(store.writers.is_empty());
        let manifest = read_manifest(&manifest_path(path, new)).unwrap();
        assert!(!manifest.contains_key(&key));
        assert!(manifest.contains_key(&entry_key(new, &[2])));
    }

    #[test]
    fn manifest_indexes_cold_legacy_and_streamed_entries() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let open = |id: &str| PrefixStore::open(path, id.into(), 1 << 20, 1).unwrap();
        let legacy = vec![1; 32];
        let legacy_key = entry_key("fixture", &legacy);
        let mut bytes = MAGIC.to_vec();
        bytes.extend(7u32.to_le_bytes());
        bytes.extend(b"fixture");
        bytes.extend(32u64.to_le_bytes());
        bytes.extend(tokens_bytes(&legacy));
        fs::write(path.join(format!("{legacy_key}.bin")), &bytes).unwrap();
        open("foreign")
            .save_stream(&[3; 16], &mut |_| Ok(()))
            .unwrap();
        let mut store = open("fixture");
        assert!(store.contains(&legacy));
        store.save_stream(&[2; 32], &mut |_| Ok(())).unwrap();
        let manifest = manifest_path(path, "fixture");
        let records = read_manifest(&manifest).unwrap();
        assert_eq!(records[&legacy_key].1.as_ref(), Some(&legacy));
        assert!(records[&entry_key("foreign", &[3; 16])].1.is_none());
        let file = fs::File::open(&manifest).unwrap();
        file.set_modified(SystemTime::UNIX_EPOCH).unwrap();
        let reopened = open("fixture");
        assert_eq!(reopened.n_entries(), 2);
        assert_eq!(reopened.best(&[2; 32], 32), Some(32));
        assert_eq!(
            manifest.metadata().unwrap().modified().unwrap(),
            SystemTime::UNIX_EPOCH
        );
        assert_eq!(
            fs::read(path.join(format!("{legacy_key}.bin"))).unwrap(),
            bytes
        );
    }

    #[test]
    fn manifest_rebuilds_missing_stale_and_disappeared_records() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let identity = "fixture";
        let open = || PrefixStore::open(path, identity.into(), 1 << 20, 1).unwrap();
        let mut store = open();
        let tokens = [7; 16];
        store.save_async(tokens.to_vec(), vec![0; 32]);
        store.flush();
        let manifest = manifest_path(path, identity);
        fs::remove_file(&manifest).unwrap();
        assert!(open().contains(&tokens));
        let key = entry_key(identity, &tokens);
        let bin = path.join(format!("{key}.bin"));
        let file = fs::File::options().write(true).open(&bin).unwrap();
        file.set_modified(SystemTime::UNIX_EPOCH).unwrap();
        let stale = read_manifest(&manifest).unwrap()[&key].0;
        assert_ne!(stale, FileStamp::from(file.metadata().unwrap()));
        assert!(open().contains(&tokens));
        assert_eq!(
            read_manifest(&manifest).unwrap()[&key].0,
            FileStamp::from(file.metadata().unwrap())
        );

        file.set_len(16).unwrap();
        file.set_modified(SystemTime::UNIX_EPOCH).unwrap();
        assert!(!open().contains(&tokens));
        let (stamp, tokens) = read_manifest(&manifest).unwrap().remove(&key).unwrap();
        assert_eq!(stamp.size, 16);
        assert!(tokens.is_none());
        fs::remove_file(bin).unwrap();
        assert_eq!(open().n_entries(), 0);
        assert!(read_manifest(&manifest).unwrap().is_empty());
    }

    #[test]
    fn manifest_recovers_from_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let open = || PrefixStore::open(path, "fixture".into(), 1 << 20, 1).unwrap();
        let tokens = [7; 16];
        open().save_stream(&tokens, &mut |_| Ok(())).unwrap();
        let manifest = manifest_path(path, "fixture");
        let mut bytes = fs::read(&manifest).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        fs::write(&manifest, bytes).unwrap();
        assert!(read_manifest(&manifest).is_none());
        assert!(open().contains(&tokens));
        assert!(read_manifest(&manifest).is_some());
    }

    #[test]
    fn logical_lru_process_restart() {
        const PHASE: &str = "FITQ_TEST_PREFIX_PHASE";
        if let Ok(phase) = std::env::var(PHASE) {
            assert!(matches!(phase.as_str(), "seed" | "two" | "one"));
            let dir = std::env::current_dir().unwrap();
            let id = "bounded".to_string();
            // Stale files from a previous process with this PID cannot block publication.
            if phase == "seed" {
                let path = order_path(&dir, &id);
                std::fs::write(
                    path.with_extension(format!("lru.{}.pending", std::process::id())),
                    b"stale",
                )
                .unwrap();
                std::fs::write(
                    path.with_extension(format!("lru.{}.0.pending", std::process::id())),
                    b"stale",
                )
                .unwrap();
            }
            let hot = dir.join(format!("{}.bin", entry_key(&id, &[1; 32])));
            let capacity = if phase == "seed" {
                1 << 24
            } else {
                hot.metadata().unwrap().len() * if phase == "two" { 2 } else { 1 }
            };
            let server = crate::tests_state::server(
                &dir.join("snapshots"),
                vec![],
                crate::tests_state::ident("fixture", "strict"),
                1 << 24,
            );
            let mut worker = server.worker.lock().unwrap();
            let crate::generate::Worker { store, engine, .. } = &mut *worker;
            let store = store.insert(PrefixStore::open(&dir, id, capacity, 16).unwrap());
            if phase == "seed" {
                for i in 1..=3 {
                    engine.reset();
                    engine.prefill(&[i; 32]).unwrap();
                    store.save_async(vec![i; 32], engine.save_state_vec().unwrap());
                    store.flush();
                }
                for i in [1, 2] {
                    store.load(engine, &[i; 32], 32).unwrap();
                }
            } else {
                assert_eq!(store.contains(&[1; 32]), phase == "two");
                assert!(store.contains(&[2; 32]));
                assert!(!store.contains(&[3; 32]));
            }
            std::fs::write(dir.join(phase), b"ok").unwrap();
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        for phase in ["seed", "two", "one"] {
            assert!(std::process::Command::new(std::env::current_exe().unwrap())
                .current_dir(dir.path())
                .args([
                    "--exact",
                    concat!(module_path!(), "::logical_lru_process_restart")
                        .split_once("::")
                        .unwrap()
                        .1
                ])
                .env(PHASE, phase)
                .status()
                .unwrap()
                .success());
            assert!(dir.path().join(phase).is_file());
        }
    }
    #[test]
    fn logical_lru_survives_restart() {
        let dir = std::env::temp_dir().join(format!("oxe-lru-{}", std::process::id()));
        let id = "order".to_string();
        let mut st = PrefixStore::open(&dir, id.clone(), 1 << 24, 16).unwrap();
        let mut eng = StubEngine::new(1024, 256, 255, vec![]);
        for i in 1..=2 {
            eng.reset();
            eng.prefill(&[i; 32]).unwrap();
            st.save_async(vec![i; 32], eng.save_state_vec().unwrap());
            st.flush();
        }
        st.load(&mut eng, &[1; 32], 32).unwrap();
        drop(st);
        let hot = dir.join(format!("{}.bin", entry_key(&id, &[1; 32])));
        let f = fs::File::options().write(true).open(hot).unwrap();
        f.set_modified(SystemTime::UNIX_EPOCH).unwrap();
        let st = PrefixStore::open(&dir, id, f.metadata().unwrap().len(), 16).unwrap();
        assert!(st.contains(&[1; 32]) && !st.contains(&[2; 32]));
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn mixed_kv_restart_isolation_and_eviction() {
        use crate::state_store::{chain, Identity};
        use model::engine::KvType;
        let dir = std::env::temp_dir().join(format!("oxe-kv-restart-{}", std::process::id()));
        let tokens = vec![9; 256];
        let replacement = vec![8; 256];
        let mut keys = std::collections::HashSet::new();
        for flag in ["f16", "q8_0", "q4_0", "tq4"] {
            let id = KvType::parse(flag).unwrap().state_tag();
            let state = Identity::new("model", &id, 256, "", "", false);
            assert!(keys.insert(chain(&state.hash, &tokens).pop().unwrap()));
            let open = || PrefixStore::open(&dir, id.clone(), 3000, 16).unwrap();
            let mut st = open();
            assert!(!st.contains(&tokens));
            st.save_async(tokens.clone(), vec![1; 1024]);
            st.flush();
            assert!(open().contains(&tokens));
        }
        let id = KvType::K8V4.state_tag();
        let mut st = PrefixStore::open(&dir, id.clone(), 3000, 16).unwrap();
        st.save_async(replacement.clone(), vec![2; 1024]);
        st.flush();
        let restarted = PrefixStore::open(&dir, id, 3000, 16).unwrap();
        assert!(restarted.contains(&replacement));
        assert!(!restarted.contains(&tokens));
        for kv in [KvType::F16, KvType::KV8, KvType::Tq4] {
            assert!(PrefixStore::open(&dir, kv.state_tag(), 3000, 16)
                .unwrap()
                .contains(&tokens));
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn load_and_seed_populates_workspace_sam_on_cold_restart_and_skips_ephemeral() {
        let dir = std::env::temp_dir().join(format!(
            "oxe-v055-pfx-sam-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        let id = "v055-test-prefix-sam".to_string();
        let prompt: Vec<u32> = (10..90).collect();

        // Save a cached prefix to disk (simulating previous server process).
        {
            let mut st = PrefixStore::open(&dir, id.clone(), 1 << 24, 16).unwrap();
            let mut eng = StubEngine::new(1024, 256, 255, vec![]);
            eng.prefill(&prompt[..64]).unwrap();
            let state = eng.save_state_vec().unwrap();
            st.save_async(prompt[..64].to_vec(), state);
            // In-flight deduplication: `contains` sees the entry before flush completes.
            assert!(st.contains(&prompt[..64]));
            st.flush();
            assert_eq!(st.n_entries(), 1);
        }

        // Cold restart: fresh PrefixStore + fresh WorkspaceSamStore.
        let st = PrefixStore::open(&dir, id, 1 << 24, 16).unwrap();
        let ws_store = Arc::new(WorkspaceSamStore::with_limits(true, 8, 4096));
        let scope = WorkspaceSamScope::new(WorkspaceSamKey::new(7, "cold-restart"), ws_store);

        // Ephemeral load (`None`) must NOT populate WorkspaceSam.
        let mut eng_eph = StubEngine::new(1024, 256, 255, vec![]);
        st.load_and_seed(&mut eng_eph, &prompt, 64, None).unwrap();
        let mut draft = Vec::new();
        assert!(!scope.try_draft_min_avail(&prompt[20..28], 6, 4, 15, &mut draft));

        // Scoped load (`Some(&scope)`) seeds `prompt[..64]` into WorkspaceSam immediately!
        let mut eng_warm = StubEngine::new(1024, 256, 255, vec![]);
        st.load_and_seed(&mut eng_warm, &prompt, 64, Some(&scope))
            .unwrap();
        assert!(
            scope.try_draft_min_avail(&prompt[20..28], 6, 4, 15, &mut draft),
            "cold restart PrefixStore::load must immediately seed WorkspaceSam for SAM-15 hits"
        );
        assert_eq!(&draft[..15], &prompt[28..43]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn hw_sha256_matches_fips_vectors_and_scalar_across_all_boundaries() {
        // FIPS 180-4 standard vectors
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(
            sha256_hex(&vec![b'a'; 1_000_000]),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );

        // Reference pure-scalar SHA-256 over arbitrary boundary lengths and streaming splits.
        let scalar_hex = |data: &[u8]| -> String {
            let mut h = [
                0x6a09e667u32,
                0xbb67ae85,
                0x3c6ef372,
                0xa54ff53a,
                0x510e527f,
                0x9b05688c,
                0x1f83d9ab,
                0x5be0cd19,
            ];
            let mut padded = data.to_vec();
            padded.push(0x80);
            while padded.len() % 64 != 56 {
                padded.push(0);
            }
            padded.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
            for chunk in padded.chunks_exact(64) {
                compress_block_scalar(&mut h, chunk);
            }
            h.iter().map(|x| format!("{x:08x}")).collect()
        };

        for len in [0usize, 1, 55, 56, 57, 63, 64, 65, 127, 128, 129, 513, 4096] {
            let data: Vec<u8> = (0..len).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
            let want = scalar_hex(&data);
            assert_eq!(sha256_hex(&data), want, "one-shot mismatch at len={len}");

            // Multi-chunk streaming update with odd chunk sizes
            let mut s = Sha256::default();
            for chunk in data.chunks(17) {
                s.update(chunk);
            }
            assert_eq!(s.hex(), want, "streaming mismatch at len={len}");
        }
    }
}

#[test]
fn prefix_lookup_recovers_poisoned_locks() {
    let dir = tempfile::tempdir().unwrap();
    let store = PrefixStore::open(dir.path(), "test".into(), 1024, 1).unwrap();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _entries = store.entries.lock().unwrap_or_else(|p| p.into_inner());
        let _flight = store.in_flight.lock().unwrap_or_else(|p| p.into_inner());
        panic!("poison test");
    }));
    assert!(!store.contains(&[1]));
    assert_eq!(store.best(&[1], 1), None);
}
