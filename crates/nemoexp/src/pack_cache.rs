//! Sparse arena images. A single process owns the file lock. Within it,
//! writers lock one slot, then its bitmap byte for publication.
//! A torn write after power loss is a miss, never an unchecked arena image.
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
const VERSION: u32 = 1;
const LAYOUT: &[u8] = b"w1:mx17:lo16-hi16;w2:scales-then-codes:tile32:v1";

pub struct PackCache {
    source: Arc<Source>,
    // Model block indices include dense layers. Only routed blocks occupy disk.
    index: Vec<Option<usize>>,
    stride: usize,
    start: usize,
    bitmap: Vec<Mutex<u8>>,
    hashes: Vec<Mutex<[u8; 32]>>,
    key: [u8; 32],
}

impl Drop for PackCache {
    fn drop(&mut self) {
        // A retired io_uring batch can retain read-only spans indefinitely.
        // Only PackCache owns the write lock, never those spans.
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
        let start = PAGE + (count * 32).next_multiple_of(PAGE);
        let size = stride
            .checked_next_multiple_of(PAGE)
            .ok_or_else(invalid)?
            .checked_mul(count)
            .and_then(|n| n.checked_add(start))
            .ok_or_else(invalid)?;
        let mut header = [0; PAGE];
        header[..8].copy_from_slice(MAGIC);
        header[8..12].copy_from_slice(&VERSION.to_le_bytes());
        header[12..16].copy_from_slice(&(count as u32).to_le_bytes());
        header[16..24].copy_from_slice(&(stride as u64).to_le_bytes());
        header[24..56].copy_from_slice(layout.finalize().as_bytes());
        header[56..88].copy_from_slice(&plan.fingerprint);
        let key = *blake3::hash(&header[..BITMAP]).as_bytes();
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
        let mut hashes = vec![0; count * 32];
        file.read_exact_at(&mut hashes, PAGE as u64)?;
        let hashes = hashes
            .as_chunks::<32>()
            .0
            .iter()
            .copied()
            .map(Mutex::new)
            .collect();
        let bitmap = header[BITMAP..][..count.div_ceil(8)]
            .iter()
            .copied()
            .map(Mutex::new)
            .collect();
        let source = Source::from_file(path, file).map_err(io::Error::other)?;
        Ok(Self {
            source,
            index,
            stride,
            start,
            bitmap,
            hashes,
            key,
        })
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
    pub fn valid(&self, k: usize, data: &[u8]) -> bool {
        let Some(i) = self.index.get(k).copied().flatten() else {
            return false;
        };
        let hash = self.digest(i, data);
        let expected = self.hashes[i].lock().unwrap();
        let mut bits = self.bitmap[i / 8].lock().unwrap();
        let mask = 1 << (i % 8);
        if *bits & mask == 0 {
            return false;
        }
        if data.len() == self.stride && hash == *expected {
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
        let digest = self.digest(i, data);
        let mut expected = self.hashes[i].lock().unwrap();
        let mask = 1 << (i % 8);
        if *self.bitmap[i / 8].lock().unwrap() & mask != 0 {
            return Ok(());
        }
        let f = &self.source.file;
        f.write_all_at(data, self.offset(i))?;
        f.write_all_at(&digest, (PAGE + 32 * i) as u64)?;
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
        self.source.file.sync_data().map_err(|e| e.to_string())
    }
}
