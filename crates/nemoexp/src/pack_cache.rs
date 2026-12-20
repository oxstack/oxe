//! Sparse arena images. A single process owns the file lock. Within it,
//! writers lock one slot, then its bitmap byte for publication.
//! Fast reads sample trusted local slots. Use full verification after an unclean shutdown.
use crate::{
    cache::{Expert, Source, Span},
    weights::Plan,
    Shape,
};
use rayon::prelude::*;
use std::{
    fs::File,
    io,
    os::unix::fs::{FileExt, OpenOptionsExt},
    path::Path,
    sync::{Arc, Mutex},
};

const PAGE: usize = 4096;
const BITMAP: usize = 128;
const MAGIC: &[u8; 8] = b"OXENPACK";
const VERSION: u32 = 2;
// V2 record: keyed BLAKE3, whole-slot CRC32C, three cache-line CRC32Cs.
const RECORD: usize = 48;

#[derive(Clone, Copy)]
pub(crate) enum Verify {
    Fast,
    Crc32,
    Full,
}

const fn crc_scalar(mut crc: u32, data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut j = 0;
            while j < 8 {
                c = (c >> 1) ^ ((0u32.wrapping_sub(c & 1)) & 0x82f63b78);
                j += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    let mut i = 0;
    while i < data.len() {
        let b = data[i];
        i += 1;
        crc = (crc >> 8) ^ TABLE[(crc as u8 ^ b) as usize];
    }
    crc
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc_arm(mut crc: u32, data: &[u8]) -> u32 {
    use std::arch::aarch64::__crc32cd;
    // Four independent chains hide CRC instruction latency. Appending
    // 1024 zero bytes is linear over GF(2), so combine partial CRCs with
    // four byte lookups, preserving the ordinary seeded CRC32C result.
    const SHIFT: [[u32; 256]; 4] = {
        let mut table = [[0; 256]; 4];
        let mut bit = 0;
        while bit < 32 {
            let delta = crc_scalar(1 << bit, &[0; 1024]);
            let n = 1 << (bit % 8);
            let mut j = 0;
            while j < n {
                table[bit / 8][j + n] = table[bit / 8][j] ^ delta;
                j += 1;
            }
            bit += 1;
        }
        table
    };
    let (pages, data) = data.as_chunks::<4096>();
    for page in pages {
        let w = page.as_chunks::<8>().0;
        let mut c = [crc, 0, 0, 0];
        for j in 0..128 {
            for i in 0..4 {
                c[i] = __crc32cd(c[i], u64::from_le_bytes(w[i * 128 + j]));
            }
        }
        crc = c[0];
        for next in &c[1..] {
            let [a, b, c, d] = crc.to_le_bytes();
            crc = SHIFT[0][a as usize]
                ^ SHIFT[1][b as usize]
                ^ SHIFT[2][c as usize]
                ^ SHIFT[3][d as usize]
                ^ next;
        }
    }
    let (words, tail) = data.as_chunks::<8>();
    for word in words {
        crc = __crc32cd(crc, u64::from_le_bytes(*word));
    }
    crc_scalar(crc, tail)
}

fn crc32c(seed: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("crc") {
        // SAFETY: guarded by runtime CRC feature detection.
        return !unsafe { crc_arm(!seed, data) };
    }
    !crc_scalar(!seed, data)
}

const LAYOUT: &[u8] = b"w1:mx17:lo16-hi16;w2:scales-then-codes:tile32:v1";

pub struct PackCache {
    source: Arc<Source>,
    // Model block indices include dense layers. Only routed blocks occupy disk.
    index: Vec<Option<usize>>,
    stride: usize,
    start: usize,
    bitmap: Vec<Mutex<u8>>,
    hashes: Vec<Mutex<[u8; RECORD]>>,
    record: usize,
    verify: Verify,
    key: [u8; 32],
}

impl Drop for PackCache {
    fn drop(&mut self) {
        // A retired io_uring batch can retain read-only spans indefinitely.
        // Only PackCache owns the write lock, never those spans.
        #[cfg(target_os = "linux")]
        {
            // Complete deferred sidecar writes before advising clean pages
            // away. Registered files may outlive the writer lock.
            let _ = self.source.file.sync_data();
            self.discard_cache();
        }
        let _ = self.source.file.unlock();
    }
}

impl PackCache {
    pub fn configured(
        plan: &Plan,
        s: Shape,
        pool: &rayon::ThreadPool,
    ) -> crate::Result<Option<Arc<Self>>> {
        let Some(path) = std::env::var_os("OXE_NEMO_PACK_CACHE") else {
            return Ok(None);
        };
        let build = std::env::var("OXE_NEMO_PACK_CACHE_BUILD").as_deref() == Ok("1");
        let cache = match Self::open(Path::new(&path), plan, s) {
            Ok(cache) => cache,
            Err(e) if !build => {
                eprintln!("ignoring Nano pack cache: {e}");
                return Ok(None);
            }
            Err(e) => return Err(format!("Nano pack cache: {e}")),
        };
        if build {
            cache.build(plan, s, pool)?
        }
        Ok(Some(Arc::new(cache)))
    }
    pub fn open(path: &Path, plan: &Plan, s: Shape) -> io::Result<Self> {
        let verify = match std::env::var_os("OXE_NEMO_PACK_VERIFY").as_deref() {
            None => Verify::Fast,
            Some(v) if v == "fast" => Verify::Fast,
            Some(v) if v == "crc32" => Verify::Crc32,
            Some(v) if v == "full" => Verify::Full,
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid OXE_NEMO_PACK_VERIFY",
                ))
            }
        };
        Self::open_with(path, plan, s, verify)
    }
    pub(crate) fn open_with(
        path: &Path,
        plan: &Plan,
        s: Shape,
        verify: Verify,
    ) -> io::Result<Self> {
        let mut index = vec![None; plan.blocks.len() * s.experts];
        let mut count = 0usize;
        let mut layout = blake3::Hasher::new();
        layout.update(LAYOUT);
        for v in [s.latent, s.hidden, s.experts] {
            layout.update(&(v as u64).to_le_bytes());
        }
        for (b, (_, w)) in plan.blocks.iter().enumerate() {
            if w.experts.is_empty() {
                continue;
            }
            layout.update(&(b as u64).to_le_bytes());
            for id in 0..w.experts.len() {
                index[b * s.experts + id] = Some(count);
                count += 1;
            }
        }
        let invalid = || io::Error::new(io::ErrorKind::InvalidData, "incompatible Nano pack cache");
        if count == 0 || count.div_ceil(8) > PAGE - BITMAP {
            return Err(invalid());
        }
        let stride = s
            .latent
            .checked_mul(s.hidden)
            .and_then(|n| (n / 32).checked_mul(34))
            .filter(|&n| n > 0)
            .ok_or_else(invalid)?;
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)?;
        file.try_lock().map_err(io::Error::other)?;
        let len = file.metadata()?.len();
        // Keep existing v1 sidecars usable without rebuilding 46 GiB. Their
        // records only contain BLAKE3, so all modes retain full verification.
        let mut version = VERSION.to_le_bytes();
        if len != 0 {
            file.read_exact_at(&mut version, 8)?;
        }
        let (record, verify) = match u32::from_le_bytes(version) {
            1 => (32, Verify::Full),
            VERSION => (RECORD, verify),
            _ => return Err(invalid()),
        };
        let start = PAGE + (count * record).next_multiple_of(PAGE);
        let size = stride
            .checked_next_multiple_of(PAGE)
            .ok_or_else(invalid)?
            .checked_mul(count)
            .and_then(|n| n.checked_add(start))
            .ok_or_else(invalid)?;
        let mut header = [0; PAGE];
        header[..8].copy_from_slice(MAGIC);
        header[8..12].copy_from_slice(&version);
        header[12..16].copy_from_slice(&(count as u32).to_le_bytes());
        header[16..24].copy_from_slice(&(stride as u64).to_le_bytes());
        header[24..56].copy_from_slice(layout.finalize().as_bytes());
        header[56..88].copy_from_slice(&plan.checkpoint_fingerprint);
        let key = *blake3::hash(&header[..BITMAP]).as_bytes();
        if len == 0 {
            file.set_len(size as u64)?;
            file.write_all_at(&header, 0)?;
        } else {
            let mut existing = [0; PAGE];
            file.read_exact_at(&mut existing, 0)?;
            // Never truncate an unknown file or a cache for another checkpoint.
            if len != size as u64 || existing[..BITMAP] != header[..BITMAP] {
                return Err(invalid());
            }
            header = existing;
        }
        let mut hashes = vec![0; count * record];
        file.read_exact_at(&mut hashes, PAGE as u64)?;
        let hashes = hashes
            .chunks_exact(record)
            .map(|bytes| {
                let mut entry = [0; RECORD];
                entry[..record].copy_from_slice(bytes);
                Mutex::new(entry)
            })
            .collect();
        let bitmap = header[BITMAP..][..count.div_ceil(8)]
            .iter()
            .copied()
            .map(Mutex::new)
            .collect();
        let source = Source::from_file(path, file).map_err(io::Error::other)?;
        crate::cache::discard_file_cache(&source.file);
        Ok(Self {
            source,
            index,
            stride,
            start,
            bitmap,
            hashes,
            record,
            verify,
            key,
        })
    }
    pub(crate) fn discard_cache(&self) {
        crate::cache::discard_file_cache(&self.source.file);
    }
    fn offset(&self, i: usize) -> u64 {
        (self.start + i * self.stride.next_multiple_of(PAGE)) as u64
    }
    pub fn span(&self, k: usize) -> Option<Span> {
        let i = self.index.get(k).copied().flatten()?;
        if *self.bitmap[i / 8].lock().unwrap() & (1 << (i % 8)) == 0 {
            return None;
        }
        Span::new(&self.source, self.offset(i), self.stride).ok()
    }
    fn digest(&self, i: usize, data: &[u8]) -> [u8; 32] {
        let mut h = blake3::Hasher::new_keyed(&self.key);
        h.update(&(i as u64).to_le_bytes());
        *h.update(data).finalize().as_bytes()
    }
    fn sample(&self, i: usize, data: &[u8]) -> [[u8; 4]; 3] {
        let n = data.len().min(64);
        [0, (data.len() - n) / 2, data.len() - n].map(|off| self.crc(i, &data[off..off + n]))
    }
    fn crc(&self, i: usize, data: &[u8]) -> [u8; 4] {
        let seed = u32::from_le_bytes(self.key[..4].try_into().unwrap()) ^ i as u32;
        crc32c(seed, data).to_le_bytes()
    }
    pub fn valid(&self, k: usize, data: &[u8]) -> bool {
        let Some(i) = self.index.get(k).copied().flatten() else {
            return false;
        };

        let expected = self.hashes[i].lock().unwrap();
        let valid = data.len() == self.stride
            && match self.verify {
                Verify::Fast => self.sample(i, data).as_flattened() == &expected[36..],
                Verify::Crc32 => self.crc(i, data) == expected[32..36],
                Verify::Full => self.digest(i, data) == expected[..32],
            };
        let mut bits = self.bitmap[i / 8].lock().unwrap();
        let mask = 1 << (i % 8);
        if *bits & mask == 0 {
            return false;
        }
        if valid {
            return true;
        }
        *bits &= !mask;
        false
    }
    pub fn store(&self, k: usize, data: &[u8]) -> io::Result<()> {
        let i = self
            .index
            .get(k)
            .copied()
            .flatten()
            .filter(|_| data.len() == self.stride)
            .ok_or(io::ErrorKind::InvalidInput)?;
        let mut digest = [0; RECORD];
        digest[..32].copy_from_slice(&self.digest(i, data));
        if self.record == RECORD {
            digest[36..].copy_from_slice(self.sample(i, data).as_flattened());
            digest[32..36].copy_from_slice(&self.crc(i, data));
        }
        let mut expected = self.hashes[i].lock().unwrap();
        let mask = 1 << (i % 8);
        if *self.bitmap[i / 8].lock().unwrap() & mask != 0 {
            return Ok(());
        }
        let f = &self.source.file;
        f.write_all_at(data, self.offset(i))?;
        f.write_all_at(&digest[..self.record], (PAGE + self.record * i) as u64)?;
        let mut bits = self.bitmap[i / 8].lock().unwrap();
        f.write_all_at(&[*bits | mask], (BITMAP + i / 8) as u64)?;
        *expected = digest;
        *bits |= mask;
        Ok(())
    }
    pub fn build(&self, plan: &Plan, s: Shape, pool: &rayon::ThreadPool) -> crate::Result<()> {
        let jobs: Vec<(usize, &Expert)> = plan
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, (_, w))| {
                w.experts
                    .iter()
                    .enumerate()
                    .map(move |(id, e)| (b * s.experts + id, e))
            })
            .collect();
        pool.install(|| {
            jobs.par_iter().try_for_each(|&(k, expert)| {
                if self.span(k).is_none() {
                    self.store(k, &expert.load(s)?).map_err(|e| e.to_string())?
                }
                Ok::<_, String>(())
            })
        })?;
        self.source.file.sync_data().map_err(|e| e.to_string())?;
        self.discard_cache();
        Ok(())
    }
}

#[test]
fn castagnoli_check_vector_and_tail() {
    assert_eq!(crc32c(0, b"123456789"), 0xe3069283);
    let bytes: Vec<u8> = (0..12500).map(|i| (i * 31 + i / 257) as u8).collect();
    for n in [4095, 4096, 4097, 8192, 12500] {
        assert_eq!(crc32c(123, &bytes[..n]), !crc_scalar(!123, &bytes[..n]));
    }
    for n in 0..=255 {
        let data = &[73; 255][..n];
        assert_eq!(crc32c(123, data), !crc_scalar(!123, data));
    }
}
