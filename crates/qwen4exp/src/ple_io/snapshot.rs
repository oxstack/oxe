//! Best-effort local IQ4_NL snapshots. The worker owns the Clock cache
//! exclusively between load and join. Never publish a partially read file.
use super::{RowCache, EMPTY_SLOT};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

const MAGIC: &[u8; 8] = b"OXPLE001";
const RECORD: usize = 4 + 72;

pub(super) struct Snapshot {
    path: PathBuf,
    identity: [u8; 32],
    rows: u64,
}

impl Snapshot {
    pub(super) fn new(model: &Path, offset: u64, rows: u64) -> Option<Self> {
        let root = std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| std::env::var_os("HOME").map(|p| PathBuf::from(p).join(".cache")))?;
        let meta = model.metadata().ok()?;
        // Bind to the immutable local backing shard, including replacement
        // and in-place modification, without scanning 11 GiB on startup.
        let mut hash = blake3::Hasher::new();
        for v in [
            meta.dev(),
            meta.ino(),
            meta.size(),
            meta.mtime() as u64,
            meta.mtime_nsec() as u64,
            meta.ctime() as u64,
            meta.ctime_nsec() as u64,
            offset,
            rows,
        ] {
            hash.update(&v.to_le_bytes());
        }
        let id = hash.finalize();
        Some(Self {
            path: root
                .join("oxe")
                .join(format!("qwen4-ple-hot-{}.bin", id.to_hex())),
            identity: *id.as_bytes(),
            rows,
        })
    }

    fn read(&self, cache: &mut RowCache) -> io::Result<usize> {
        let f = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(&self.path)?;
        let meta = f.metadata()?;
        let invalid = || io::Error::from(io::ErrorKind::InvalidData);
        if !meta.is_file()
            || meta.len() < 72
            || meta.len() > 72 + (cache.capacity() * RECORD) as u64
            || !(meta.len() - 72).is_multiple_of(RECORD as u64)
        {
            return Err(invalid());
        }
        let count = (meta.len() as usize - 72) / RECORD;
        let mut reader = BufReader::new(f);
        let mut header = [0; 40];
        reader.read_exact(&mut header)?;
        if &header[..8] != MAGIC || header[8..] != self.identity {
            return Err(invalid());
        }
        let mut hash = blake3::Hasher::new();
        hash.update(&header);
        for _ in 0..count {
            let mut record = [0; RECORD];
            reader.read_exact(&mut record)?;
            hash.update(&record);
            let key = u32::from_le_bytes(record[..4].try_into().unwrap());
            if key == EMPTY_SLOT || u64::from(key) >= self.rows || cache.get(key).is_some() {
                return Err(invalid());
            }
            cache.insert(key, &record[4..]);
        }
        let mut digest = [0; 32];
        reader.read_exact(&mut digest)?;
        if hash.finalize().as_bytes() != &digest || reader.read(&mut [0])? != 0 {
            return Err(invalid());
        }
        Ok(count)
    }

    pub(super) fn load(&self, cache: &mut RowCache) -> usize {
        self.read(cache).unwrap_or_else(|_| {
            if cache.hand != 0 || cache.owner[0] != EMPTY_SLOT {
                cache.owner.fill(EMPTY_SLOT);
                cache.buckets.fill(EMPTY_SLOT);
                cache.refb.fill(0);
                cache.hand = 0;
            }
            0
        })
    }

    pub(super) fn save(&self, cache: &RowCache) -> io::Result<()> {
        let dir = self.path.parent().unwrap();
        std::fs::create_dir_all(dir)?;
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        {
            let mut writer = BufWriter::new(tmp.as_file_mut());
            let mut hash = blake3::Hasher::new();
            for field in [MAGIC.as_slice(), &self.identity] {
                writer.write_all(field)?;
                hash.update(field);
            }
            for (&key, data) in cache.owner.iter().zip(cache.data.as_chunks::<72>().0) {
                if key == EMPTY_SLOT {
                    continue;
                }
                writer.write_all(&key.to_le_bytes())?;
                writer.write_all(data)?;
                hash.update(&key.to_le_bytes()).update(data);
            }
            writer.write_all(hash.finalize().as_bytes())?;
            writer.flush()?;
        }
        tmp.persist(&self.path)?;
        Ok(())
    }
}

#[test]
fn round_trip_rejects_stale_corrupt_and_oversized() {
    let dir = tempfile::tempdir().unwrap();
    let mut file = Snapshot {
        path: dir.path().join("cache"),
        identity: [7; 32],
        rows: 100,
    };
    let fresh = || RowCache::new(72, 4096);
    let mut cache = fresh();
    cache.insert(42, &[9; 72]);
    file.save(&cache).unwrap();
    let mut loaded = fresh();
    assert_eq!(file.load(&mut loaded), 1);
    assert_eq!(loaded.get(42), Some(&[9; 72][..]));
    file.identity[0] += 1;
    assert_eq!(file.load(&mut fresh()), 0);
    file.identity[0] -= 1;
    let mut bytes = std::fs::read(&file.path).unwrap();
    bytes[46] ^= 1;
    std::fs::write(&file.path, bytes).unwrap();
    let mut bad = fresh();
    assert_eq!(file.load(&mut bad), 0);
    assert!(bad.get(42).is_none());
    std::fs::write(&file.path, [0; 8192]).unwrap();
    assert_eq!(file.load(&mut fresh()), 0);
}
