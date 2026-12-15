//! Single process-local entry. Only immutable, native W4 Ideogram encoders participate.
use sha2::{Digest, Sha256};
use std::{fs::File, path::Path, sync::Mutex};
type Hash = [u8; 32];
type Stamp = [u64; 7];
static MODEL: Mutex<Option<(Stamp, Hash)>> = Mutex::new(None);
static ENTRY: Mutex<Option<(Hash, Vec<f32>)>> = Mutex::new(None);
const WIDTH: usize = 4096 * 13;
const MAX_ROWS: usize = 128;

fn stamp(path: &Path) -> Option<Stamp> {
    use std::os::unix::fs::MetadataExt;
    let m = path.metadata().ok()?;
    Some([
        m.dev(),
        m.ino(),
        m.len(),
        m.ctime() as _,
        m.ctime_nsec() as _,
        m.mtime() as _,
        m.mtime_nsec() as _,
    ])
}

fn key(model: Hash, tokens: &[u32], threads: usize) -> Hash {
    let mut h = Sha256::new()
        .chain_update(b"ideogram46-v1-hmx-w4-g64")
        .chain_update(model)
        .chain_update(threads.to_le_bytes());
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    h.finalize().into()
}

pub struct Request(Stamp, Hash, usize);
impl Request {
    pub fn new(
        path: &Path,
        tokens: &[u32],
        threads: usize,
        supported: impl FnOnce() -> bool,
    ) -> Option<Self> {
        if tokens.len() > MAX_ROWS
            || std::env::var("OXE_IDEOGRAM_EMBEDDINGS").as_deref() != Ok("1")
            || !supported()
        {
            return None;
        }
        let id = stamp(path)?;
        let mut model = MODEL.lock().ok()?;
        let digest = match *model {
            Some((s, d)) if s == id => d,
            _ => {
                let mut h = Sha256::new();
                let mut file = std::io::BufReader::with_capacity(1 << 20, File::open(path).ok()?);
                if std::io::copy(&mut file, &mut h).ok()? != id[2] || stamp(path)? != id {
                    return None;
                }
                let d = h.finalize().into();
                *model = Some((id, d));
                d
            }
        };
        Some(Self(id, key(digest, tokens, threads), tokens.len() * WIDTH))
    }
    pub fn get(&self) -> Option<Vec<f32>> {
        let entry = ENTRY.lock().ok()?;
        let (k, v) = entry.as_ref()?;
        (*k == self.1 && v.len() == self.2).then(|| v.clone())
    }
    pub fn store(self, path: &Path, v: &[f32]) {
        if v.len() == self.2 && v.iter().all(|x| x.is_finite()) && stamp(path) == Some(self.0) {
            if let Ok(mut entry) = ENTRY.lock() {
                *entry = Some((self.1, v.to_vec()));
            }
        }
    }
}

#[test]
fn framed_tokens_model_and_workers_are_distinct() {
    let k = key([1; 32], &[1, 2], 4);
    assert_ne!(k, key([2; 32], &[1, 2], 4));
    assert_ne!(k, key([1; 32], &[2, 1], 4));
    assert_ne!(k, key([1; 32], &[1, 2], 8));
}

#[test]
fn entry_rejects_stale_model_and_nonfinite_values() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/embedding_cache.rs");
    let path = path.as_path();
    let s = stamp(path).unwrap();
    let k = key([4; 32], &[11], 2);
    let request = || Request(s, k, WIDTH);
    let v = vec![0.5; WIDTH];
    request().store(path, &v);
    assert_eq!(request().get().unwrap(), v);
    assert!(Request(s, [0; 32], WIDTH).get().is_none());
    assert!(Request(s, k, 1).get().is_none());
    request().store(path, &vec![f32::NAN; WIDTH]);
    Request([0; 7], k, WIDTH).store(path, &vec![2.; WIDTH]);
    assert_eq!(request().get().unwrap(), v);
}
