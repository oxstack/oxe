//! OXW1. Inputs and mapped cache inodes must remain immutable during use.
pub mod dense;
pub use dense::{is_fast_dense_backbone_tensor, DensePrecisionProfile};
mod layout;
mod source;
use gguf::GgmlType;
pub use layout::Layout;
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    fs::File,
    io::{BufReader, BufWriter, Read, Seek, Write},
    path::Path,
};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub const TARGETS: [&str; 5] = [
    "metal-agx-v1",
    "aarch64-oryon-v1",
    "aarch64-apple-v1",
    "hexagon-v73-v1",
    "vulkan-coop-v1",
];
const LIMIT: u64 = 65536;
const PAGE: usize = 4096;
fn ensure(ok: bool) -> Result<()> {
    if !ok {
        return Err("invalid, stale or corrupt weight file".into());
    }
    Ok(())
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b).ok_or_else(|| "offset overflow".into())
}

fn align(n: u64) -> Result<u64> {
    n.checked_next_multiple_of(PAGE as u64)
        .ok_or_else(|| "page overflow".into())
}

fn unique(es: &[Entry]) -> Result<()> {
    let mut names = HashSet::new();
    ensure(es.iter().all(|e| names.insert(&e.name)))
}

#[derive(Debug)]
pub struct Entry {
    pub name: String,
    pub dims: [u64; 4],
    pub ty: u32,
    pub layout: Layout,
    offset: u64,
}

impl Entry {
    pub fn source_bytes(&self) -> Result<u64> {
        let (_, k, n) = GgmlType(self.ty).info().ok_or("unsupported GGML type")?;
        ensure(self.dims[0].is_multiple_of(k) && !self.dims.contains(&0))?;
        let elements = self
            .dims
            .into_iter()
            .try_fold(1u64, u64::checked_mul)
            .ok_or("shape overflow")?;
        (elements / k)
            .checked_mul(n)
            .ok_or_else(|| "size overflow".into())
    }

    pub fn bytes(&self) -> Result<u64> {
        let raw = self.source_bytes()?;
        if self.layout == Layout::Raw {
            return Ok(raw);
        }
        let [k, m, a, b] = self.dims;
        [k / self.layout.width() as u64, m.div_ceil(8), a, b]
            .into_iter()
            .try_fold(self.layout.stride() as u64, u64::checked_mul)
            .ok_or_else(|| "tile overflow".into())
    }
    fn record(&self, digest: &[u8]) -> [u8; 256] {
        let mut d = [0; 256];
        d[..self.name.len()].copy_from_slice(self.name.as_bytes());
        for (i, x) in self.dims.iter().enumerate() {
            put(&mut d, 128 + i * 8, *x);
        }
        put(&mut d, 160, self.ty.into());
        put(&mut d, 168, self.offset);
        d[176] = self.layout as u8;
        d[192..224].copy_from_slice(digest);
        d
    }
}

fn put(d: &mut [u8], i: usize, x: u64) {
    d[i..i + 8].copy_from_slice(&x.to_le_bytes())
}

fn get(d: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(d[i..i + 8].try_into().unwrap())
}

fn name(d: &[u8]) -> Result<&str> {
    Ok(std::str::from_utf8(
        &d[..d.iter().position(|&b| b == 0).ok_or("missing terminator")?],
    )?)
}

pub fn binding(file: &File) -> Result<[u8; 32]> {
    let mut f = file.try_clone()?;
    f.rewind()?;
    let mut hash = Sha256::new();
    let mut buf = vec![0; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(hash.finalize().into())
}

fn header(target: &str, source: &[u8; 32], used: Activity, dir: &[u8]) -> [u8; PAGE] {
    let mut h = [0; PAGE];
    h[..4].copy_from_slice(b"OXW1");
    h[4..4 + target.len()].copy_from_slice(target.as_bytes());
    h[32..64].copy_from_slice(source);
    put(&mut h, 64, (dir.len() / 256) as u64);
    put(&mut h, 72, used.experts);
    put(&mut h, 80, used.ple);
    let hash = Sha256::new().chain_update(h).chain_update(dir).finalize();
    h[96..128].copy_from_slice(&hash);
    h
}

fn emit(f: &mut File, w: &mut impl Write, e: &Entry) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    let mut send = |b: &[u8]| -> Result<()> {
        hash.update(b);
        w.write_all(b)?;
        Ok(())
    };
    let l = e.layout;
    if l == Layout::Raw {
        f.seek(std::io::SeekFrom::Start(e.offset))?;
        let mut left = e.bytes()?;
        let mut buf = vec![0; 1 << 20];
        while left > 0 {
            let n = left.min(buf.len() as u64) as usize;
            f.read_exact(&mut buf[..n])?;
            send(&buf[..n])?;
            left -= n as u64;
        }
    } else {
        let [k, m, a, b] = e.dims;
        let cols = k / l.width() as u64;
        let size = l.block();
        const CHUNK: usize = 1024;
        let mut rows = vec![0; 8 * CHUNK * size];
        let mut tile = vec![0; l.stride()];
        for plane in 0..a * b {
            for y in (0..m).step_by(8) {
                let count = (m - y).min(8) as usize;
                for x in (0..cols).step_by(CHUNK) {
                    let n = (cols - x).min(CHUNK as u64) as usize;
                    // Source extent was checked before computing any row address.
                    for (r, row) in rows.chunks_mut(n * size).take(count).enumerate() {
                        let pos = ((plane * m + y + r as u64) * cols + x) * size as u64;
                        f.seek(std::io::SeekFrom::Start(e.offset + pos))?;
                        f.read_exact(row)?;
                    }
                    for j in 0..n {
                        tile.fill(0);
                        for r in 0..count {
                            let p = (r * n + j) * size;
                            l.pack(&rows[p..p + size], &mut tile, r);
                        }
                        send(&tile)?;
                    }
                }
            }
        }
    }
    Ok(hash.finalize().into())
}

pub fn compile(input: &Path, output: &Path, target: &str) -> Result<()> {
    ensure(
        TARGETS.contains(&target)
            && (!output.exists() || input.canonicalize()? != output.canonicalize()?),
    )?;
    let mut f = File::open(input)?;
    let sha = binding(&f)?;
    let (mut es, used) = source::read(&f)?;
    let tmp = tempfile::NamedTempFile::new_in(output.parent().unwrap_or(Path::new(".")))?;
    let mut w = BufWriter::with_capacity(1 << 20, tmp.as_file());
    let mut dir = Vec::with_capacity(es.len() * 256);
    let mut pos = align(PAGE as u64 + es.len() as u64 * 256)?;
    w.seek(std::io::SeekFrom::Start(pos))?;
    for e in &mut es {
        e.layout = Layout::select(target, e.ty);
        let end = add(pos, e.bytes()?)?;
        let digest = emit(&mut f, &mut w, e)?;
        e.offset = pos;
        dir.extend(e.record(&digest));
        pos = align(end)?;
        w.write_all(&[0; PAGE][..(pos - end) as usize])?;
    }
    ensure(binding(&f)? == sha)?;
    w.rewind()?;
    w.write_all(&header(target, &sha, used, &dir))?;
    w.write_all(&dir)?;
    w.flush()?;
    drop(w);
    tmp.as_file().sync_all()?;
    tmp.persist(output)?;
    Ok(())
}

pub struct Cache {
    map: memmap2::Mmap,
    entries: Vec<Entry>,
    pub used: Activity,
}

impl Cache {
    /// # Safety
    /// No writes or truncation to this inode until the mapping is dropped.
    pub unsafe fn open(path: &Path, target: &str, sha: &[u8; 32]) -> Result<Self> {
        let f = File::open(path)?;
        // SAFETY: caller guarantees an immutable inode. Compiler replaces via rename.
        let map = unsafe { memmap2::Mmap::map(&f)? };
        let (entries, used) = validate(&map, target, sha)?;
        Ok(Self { map, entries, used })
    }

    pub fn tensors(&self) -> impl Iterator<Item = (&Entry, &[u8])> {
        self.entries.iter().map(|e| {
            let p = e.offset as usize;
            (e, &self.map[p..p + e.bytes().unwrap() as usize])
        })
    }
}

fn check_padding(data: &[u8], end: u64) -> Result<u64> {
    let pos = align(end)?;
    let pad = data
        .get(usize::try_from(end)?..usize::try_from(pos)?)
        .ok_or("short padding")?;
    ensure(pad.iter().all(|&b| b == 0))?;
    Ok(pos)
}

fn validate(data: &[u8], target: &str, sha: &[u8; 32]) -> Result<(Vec<Entry>, Activity)> {
    ensure((TARGETS.contains(&target) || dense::profile(target).is_some()) && data.len() >= PAGE)?;
    let count = get(data, 64);
    let used = Activity {
        experts: get(data, 72),
        ple: get(data, 80),
    };
    ensure(count <= LIMIT)?;
    let end = PAGE + count as usize * 256;
    let dir = data.get(PAGE..end).ok_or("short directory")?;
    ensure(data[..PAGE] == header(target, sha, used, dir))?;
    let mut pos = check_padding(data, end as u64)?;
    let mut es = Vec::with_capacity(count as usize);
    for d in dir.as_chunks::<256>().0 {
        let ty = get(d, 160).try_into()?;
        let e = Entry {
            name: name(&d[..128])?.into(),
            dims: std::array::from_fn(|i| get(d, 128 + i * 8)),
            ty,
            offset: pos,
            layout: Layout::select(target, ty),
        };
        let next = add(pos, e.bytes()?)?;
        let bytes = data
            .get(usize::try_from(pos)?..usize::try_from(next)?)
            .ok_or("short tensor")?;
        ensure(!e.name.is_empty() && *d == e.record(&Sha256::digest(bytes)))?;
        es.push(e);
        pos = check_padding(data, next)?;
    }
    ensure(pos == data.len() as u64)?;
    unique(&es)?;
    Ok((es, used))
}

#[derive(Default, Clone, Copy)]
pub struct Activity {
    pub experts: u64,
    pub ple: u64,
}

#[derive(Default, Debug, PartialEq)]
pub struct Bytes {
    pub stored: u64,
    pub active: Option<u64>,
    pub active_payload: Option<u64>,
}

pub type Inventory = std::collections::BTreeMap<(&'static str, &'static str), Bytes>;
/// Logical GGUF bytes for a full dense pass and selected expert / lookup rows.
/// # Safety
/// As for Cache::open, a mapped cache must remain immutable while inspected.
pub unsafe fn inspect(path: &Path) -> Result<Inventory> {
    let mut f = File::open(path)?;
    let mut h = [0; 128];
    f.read_exact(&mut h[..4])?;
    let (es, used) = if &h[..4] == b"OXW1" {
        f.read_exact(&mut h[4..])?;
        // SAFETY: caller provides the immutable file contract.
        let c = unsafe { Cache::open(path, name(&h[4..32])?, h[32..64].try_into()?)? };
        (c.entries, c.used)
    } else {
        source::read(&f)?
    };
    let tied = !es.iter().any(|e| e.name == "output.weight");
    let mut out = Inventory::new();
    for e in es {
        let n = &e.name;
        let raw = e.source_bytes()?;
        let (class, parts, count) = if n.contains("_exps.") {
            ("routed", e.dims[2], used.experts)
        } else if n.contains("_shexp") {
            ("shared", 1, 1)
        } else if n == "per_layer_token_embd.weight" {
            ("PLE", e.dims[1], used.ple)
        } else if n == "output.weight" || (tied && n == "token_embd.weight") {
            ("head", 1, 1)
        } else if n == "token_embd.weight" {
            ("embedding", e.dims[1], 1)
        } else if n.contains(".ple_") {
            ("PLE projection", 1, 1)
        } else {
            ("dense", 1, 1)
        };
        let row = out.entry((class, GgmlType(e.ty).name())).or_insert(Bytes {
            stored: 0,
            active: Some(0),
            active_payload: Some(0),
        });
        let payload = e.bytes()?;
        row.stored = add(row.stored, payload)?;
        // Individual lookup rows can share a tile. Without row IDs the number
        // of touched tiles is unknowable, even when logical bytes are known.
        row.active_payload = match row.active_payload {
            Some(x)
                if count > 0
                    && count <= parts
                    && (parts == 1 || class == "routed" || e.layout == Layout::Raw) =>
            {
                Some(add(x, payload / parts * count)?)
            }
            _ => None,
        };
        row.active = match row.active {
            Some(x) if count > 0 && count <= parts => Some(add(x, raw / parts * count)?),
            _ => None,
        };
    }
    Ok(out)
}
