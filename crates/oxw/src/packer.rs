//! Reversible panel transforms and a cooperative, quota-limited cache.
//! A dedicated directory holds immutable files. Writers serialize on the
//! directory inode. Interrupted temporary files count against quota.
use crate::{ensure, oxf3::*, Result};
use std::{
    fs::{self, File},
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
};

pub mod mxfp6;

const MAX_PANEL: usize = 64 << 20;
const HEADER: usize = 40;

pub fn should_pack(
    expected_reuse: u64,
    saved_ms_per_run: f64,
    pack_ms: f64,
    extra_bytes: u64,
    quota_bytes: u64,
) -> bool {
    let savings = expected_reuse as f64 * saved_ms_per_run;
    savings.is_finite() && pack_ms >= 0. && savings > pack_ms && extra_bytes <= quota_bytes
}

#[derive(Clone, Copy)]
pub struct Forecast {
    pub expected_reuse: u64,
    pub saved_ms_per_run: f64,
    pub pack_ms: f64,
}

#[derive(Clone, Copy)]
struct Geometry {
    blocks: usize,
    nibbles: usize,
    meta: usize,
    blocks_per_tile: usize,
    scales: usize,
    sidecar: usize,
    bytes: usize,
}

impl Geometry {
    fn new(layout: Layout, rows: usize, cols: usize) -> Result<Self> {
        let (width, nibbles, meta) = match layout {
            Layout::GpuVec4Aligned | Layout::HmxV73Tile => (256, 128, 16),
            Layout::OryonSmmla if rows.is_multiple_of(2) => (8, 8, 0),
            Layout::Mxfp4PlusEmax => (32, 16, 1),
            Layout::Mxfp6Vec4 => (32, 24, 1),
            _ => return Err("unsupported OXF-3 packer".into()),
        };
        ensure(rows > 0 && cols > 0 && cols.is_multiple_of(width))?;
        if layout == Layout::HmxV73Tile {
            // A complete HMX tile contains four consecutive eight-row strips.
            ensure(rows.is_multiple_of(32))?;
        }
        let blocks = rows
            .checked_mul(cols / width)
            .ok_or("panel shape overflow")?;
        ensure(blocks <= MAX_PANEL / (nibbles + meta))?;
        let scales = if layout == Layout::Mxfp6Vec4 {
            (blocks * nibbles).next_multiple_of(16)
        } else {
            blocks * nibbles
        };
        let end = scales + blocks * meta;
        let sidecar = end.next_multiple_of(128);
        let bytes = if layout == Layout::Mxfp4PlusEmax {
            ensure(rows <= 128 * 32)?;
            sidecar + 128
        } else {
            end
        };
        ensure(bytes <= MAX_PANEL)?;
        Ok(Self {
            blocks,
            nibbles,
            meta,
            blocks_per_tile: cols,
            scales,
            sidecar,
            bytes,
        })
    }

    fn validate_sidecar(self, packed: &[u8]) -> Result<()> {
        ensure(packed.len() == self.bytes)?;
        if self.nibbles == 24 {
            ensure(
                packed[self.blocks * 24..self.scales]
                    .iter()
                    .all(|&b| b == 0),
            )?;
        } else if self.meta == 1 {
            ensure(
                packed[self.scales + self.blocks..self.sidecar]
                    .iter()
                    .all(|&x| x == 0)
                    && packed[self.sidecar..] == self.maxima(packed),
            )?;
        }
        Ok(())
    }

    // One E8M0 maximum per strip of 32 rows, including a partial
    // final strip. Reserved codes survive reconstruction but are ignored.
    fn maxima(self, packed: &[u8]) -> [u8; 128] {
        let mut out = [0; 128];
        for (slot, tile) in out
            .iter_mut()
            .zip(packed[self.scales..self.scales + self.blocks].chunks(self.blocks_per_tile))
        {
            *slot = tile
                .iter()
                .copied()
                .filter(|&v| v != 255)
                .max()
                .unwrap_or(0);
        }
        out
    }
}

// Native v73 Q4_K strips consist of four consecutive 8-row groups.
// Transpose the packed 6-bit scales and minima together. This is an
// involution, including the high bits shared with the second quartet.
fn transpose_scales(input: &[u8; 96]) -> [u8; 96] {
    let mut out = [0; 96];
    for row in 0..8 {
        for group in 0..8 {
            let a = row * 12;
            let b = group * 12;
            for plane in [0, 4] {
                let v = if group < 4 {
                    input[a + plane + group] & 63
                } else {
                    ((input[a + plane + group - 4] >> 6) << 4)
                        | ((input[a + 8 + group - 4] >> plane) & 15)
                };
                if row < 4 {
                    out[b + plane + row] |= v;
                } else {
                    out[b + plane + row - 4] |= (v >> 4) << 6;
                    out[b + 8 + row - 4] |= (v & 15) << plane;
                }
            }
        }
    }
    out
}

fn hmx_q4k(src: &[u8], cols: usize, reverse: bool) -> Vec<u8> {
    let mut dst = vec![0; src.len()];
    let blocks = cols / 256;
    for (source, target) in src
        .chunks_exact(blocks * 1152)
        .zip(dst.chunks_exact_mut(blocks * 1152))
    {
        for block in 0..blocks {
            let base = block * 1152;
            let mut scales = [0; 96];
            for lane in 0..8 {
                let row = (lane * blocks + block) * 144;
                let mut transfer = |a: usize, b: usize, n: usize| {
                    let (from, to) = if reverse { (b, a) } else { (a, b) };
                    target[to..to + n].copy_from_slice(&source[from..from + n]);
                };
                transfer(row, base + 2 * lane, 2);
                transfer(row + 2, base + 16 + 2 * lane, 2);
                for j in 0..16 {
                    transfer(row + 16 + 8 * j, base + 128 + 64 * j + 8 * lane, 8);
                }
                let start = if reverse {
                    base + 32 + 12 * lane
                } else {
                    row + 4
                };
                scales[12 * lane..][..12].copy_from_slice(&source[start..][..12]);
            }
            for (lane, v) in transpose_scales(&scales)
                .as_chunks::<12>()
                .0
                .iter()
                .enumerate()
            {
                let start = if reverse {
                    (lane * blocks + block) * 144 + 4
                } else {
                    base + 32 + 12 * lane
                };
                target[start..][..12].copy_from_slice(v);
            }
        }
    }
    dst
}

pub fn pack(layout: Layout, rows: usize, cols: usize, src: &[u8]) -> Result<Vec<u8>> {
    let g = Geometry::new(layout, rows, cols)?;
    let (q, m) = (g.nibbles, g.meta);
    ensure(src.len() == g.blocks * (q + m))?;
    if layout == Layout::HmxV73Tile {
        return Ok(hmx_q4k(src, cols, false));
    }
    let mut out = vec![0; g.bytes];
    if layout == Layout::OryonSmmla {
        for (pair, tile) in src
            .chunks_exact(2 * cols)
            .zip(out.chunks_exact_mut(2 * cols))
        {
            for (i, op) in tile.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                op[..8].copy_from_slice(&pair[i * 8..][..8]);
                op[8..].copy_from_slice(&pair[cols + i * 8..][..8]);
            }
        }
        return Ok(out);
    }
    let (values, scales) = out.split_at_mut(g.scales);
    for (i, b) in src.chunks_exact(q + m).enumerate() {
        values[i * q..][..q].copy_from_slice(&b[m..]);
        scales[i * m..][..m].copy_from_slice(&b[..m]);
    }
    if layout == Layout::Mxfp4PlusEmax {
        let maxima = g.maxima(&out);
        out[g.sidecar..].copy_from_slice(&maxima);
    }
    Ok(out)
}

pub fn unpack(layout: Layout, rows: usize, cols: usize, packed: &[u8]) -> Result<Vec<u8>> {
    let g = Geometry::new(layout, rows, cols)?;
    g.validate_sidecar(packed)?;
    if layout == Layout::HmxV73Tile {
        return Ok(hmx_q4k(packed, cols, true));
    }
    let (q, m) = (g.nibbles, g.meta);
    if layout == Layout::OryonSmmla {
        let mut out = vec![0; g.bytes];
        for (pair, tile) in out
            .chunks_exact_mut(2 * cols)
            .zip(packed.chunks_exact(2 * cols))
        {
            for (i, op) in tile.as_chunks::<16>().0.iter().enumerate() {
                pair[i * 8..][..8].copy_from_slice(&op[..8]);
                pair[cols + i * 8..][..8].copy_from_slice(&op[8..]);
            }
        }
        return Ok(out);
    }
    let mut src = Vec::with_capacity(g.blocks * (q + m));
    for i in 0..g.blocks {
        src.extend_from_slice(&packed[g.scales + i * m..][..m]);
        src.extend_from_slice(&packed[i * q..][..q]);
    }
    Ok(src)
}

impl Oxf3Root {
    /// Derive every physical field from the canonical source and the
    /// requested whole-row slice. Never trust serialized strides or lengths.
    pub fn describe(&self) -> Result<Oxf3Extent> {
        self.validate_inventory()?;
        let e = &self.extent;
        let t = self
            .tensors
            .get(e.tensor as usize)
            .ok_or("bad tensor index")?;
        let [experts, rows, cols] = t.shape;
        let count = e.logical_shape[0];
        let layout = self.variant.layout;
        let (dtype, width, q, m) = match layout {
            Layout::GpuVec4Aligned | Layout::HmxV73Tile => (Dtype::Q4K, 256, 128, 16),
            Layout::OryonSmmla => (Dtype::I8, 8, 8, 0),
            Layout::Mxfp4PlusEmax => (Dtype::Mxfp4, 32, 16, 1),
            Layout::Mxfp6Vec4 => (Dtype::Mxfp6, 32, 24, 1),
        };
        ensure(
            t.dtype == dtype
                && e.expert < experts
                && e.first_row
                    .checked_add(count)
                    .is_some_and(|end| end <= rows)
                && matches!(e.alignment, 128 | 4096)
                && self.variant.provenance == Provenance::Reversible
                && self.variant.kernel_abi == 1,
        )?;
        let g = Geometry::new(layout, count.try_into()?, cols.try_into()?)?;
        let blocks = cols / width;
        let row_bytes = blocks * (q + m);
        ensure((experts * rows).checked_mul(row_bytes) == Some(t.bytes))?;
        let paired = layout == Layout::OryonSmmla;
        Ok(Oxf3Extent {
            tensor: e.tensor,
            expert: e.expert,
            first_row: e.first_row,
            source_offset: t.offset + (e.expert * rows + e.first_row) * row_bytes,
            source_bytes: count * row_bytes,
            logical_shape: [count, cols],
            strides: if layout == Layout::HmxV73Tile {
                // Both components share the same 8-row record and block stride.
                [[blocks * 1152, 1152]; 2]
            } else if paired {
                [[2 * cols, 16], [0, 0]]
            } else {
                [[blocks * q, q], [blocks * m, m]]
            },
            storage: dtype,
            accumulation: if paired { Dtype::I32 } else { Dtype::F32 },
            permutation: [0, 1],
            padding: [0, 0],
            scale_block: if paired { [0, 0] } else { [1, width as u32] },
            crc32: e.crc32,
            alignment: e.alignment,
            byte_length: g.bytes as u64,
            digest: e.digest,
        })
    }
}

fn offset(len: usize, alignment: u32) -> usize {
    (HEADER + len).next_multiple_of(alignment as usize)
}

/// Verify against a trusted source identity before returning the file offset.
/// Callers must also match graph, tokenizer, features and working set before use.
pub fn verify(file: &mut File, source: Digest) -> Result<(Oxf3Root, u64)> {
    file.rewind()?;
    let (root, start) = header(file, file.metadata()?.len(), source)?;
    let mut data = vec![0; root.extent.byte_length.try_into()?];
    file.read_exact(&mut data)?;
    payload(&root, &data)?;
    Ok((root, start as u64))
}

/// Borrow directly from an immutable mapping. Keep it alive until the last
/// device fence retires. As with verify, check ISA and graph before dispatch.
pub fn verified_panel(mut mapping: &[u8], source: Digest) -> Result<(Oxf3Root, &[u8])> {
    let len = mapping.len() as u64;
    let (root, _) = header(&mut mapping, len, source)?;
    ensure(
        mapping
            .as_ptr()
            .align_offset(root.extent.alignment.max(16) as usize)
            == 0,
    )?;
    payload(&root, mapping)?;
    Ok((root, mapping))
}

fn header(file: &mut impl Read, file_len: u64, source: Digest) -> Result<(Oxf3Root, usize)> {
    let mut header = [0; HEADER];
    file.read_exact(&mut header)?;
    ensure(header[..4] == MAGIC)?;
    let len = u32::from_le_bytes(header[4..8].try_into()?) as usize;
    ensure(len <= MAX_MANIFEST)?;
    let mut json = vec![0; len];
    file.read_exact(&mut json)?;
    ensure(blake3::hash(&json).as_bytes() == &header[8..])?;
    let root: Oxf3Root = serde_json::from_slice(&json)?;
    let e = &root.extent;
    ensure(root.source_digest == source && root.describe()? == *e)?;
    let start = offset(len, e.alignment);
    ensure(file_len == start as u64 + e.byte_length)?;
    let mut gap = vec![0; start - HEADER - len];
    file.read_exact(&mut gap)?;
    ensure(gap.iter().all(|&b| b == 0))?;
    Ok((root, start))
}

fn payload(root: &Oxf3Root, data: &[u8]) -> Result<()> {
    let e = &root.extent;
    if root.variant.layout == Layout::Mxfp6Vec4 {
        ensure(e.crc32.is_some())?;
    }
    if let Some(crc) = e.crc32 {
        ensure(crc32fast::hash(data) == crc)?;
    }
    ensure(blake3::hash(data).as_bytes() == &e.digest)?;
    let [rows, cols] = e.logical_shape;
    Geometry::new(root.variant.layout, rows.try_into()?, cols.try_into()?)?.validate_sidecar(data)
}

fn open_real_dir(dir: &Path) -> Result<File> {
    let lmeta = fs::symlink_metadata(dir)?;
    if !lmeta.file_type().is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "oxf3 directory must be a real directory, not a symlink",
        )
        .into());
    }
    let file = File::open(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let fmeta = file.metadata()?;
        if fmeta.dev() != lmeta.dev() || fmeta.ino() != lmeta.ino() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "oxf3 directory changed during open",
            )
            .into());
        }
    }
    Ok(file)
}

/// Pack from an immutable source. Quota covers all regular files in this
/// dedicated directory, including other variants and interrupted writes.
/// Only the directory lock owner can have live temporary files.
pub fn recover(dir: &Path) -> Result<()> {
    let directory = open_real_dir(dir)?;
    directory.try_lock()?;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        if entry.file_type()?.is_file()
            && entry
                .file_name()
                .to_str()
                .is_some_and(|s| s.starts_with(".panel-") && s.ends_with(".oxf3.tmp"))
        {
            fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

pub fn publish(
    dir: &Path,
    source: &mut Source,
    root: Oxf3Root,
    cost: Forecast,
    quota: u64,
) -> Result<Option<PathBuf>> {
    publish_inner(dir, source, root, cost, quota, false, || Ok(()))
}
pub fn publish_idle(
    dir: &Path,
    source: &mut Source,
    root: Oxf3Root,
    cost: Forecast,
    quota: u64,
    checkpoint: impl FnMut() -> std::io::Result<()>,
) -> Result<Option<PathBuf>> {
    publish_inner(dir, source, root, cost, quota, true, checkpoint)
}
fn publish_inner(
    dir: &Path,
    source: &mut Source,
    mut root: Oxf3Root,
    cost: Forecast,
    quota: u64,
    idle: bool,
    mut checkpoint: impl FnMut() -> std::io::Result<()>,
) -> Result<Option<PathBuf>> {
    root.extent = root.describe()?;
    // A zero digest gives the smallest possible JSON envelope. Reject
    // impossible quotas before reading weights, then charge the exact size.
    root.extent.digest = [0; 32];
    root.extent.crc32 = None;
    let e = &root.extent;
    let worth = |bytes| {
        should_pack(
            cost.expected_reuse,
            cost.saved_ms_per_run,
            cost.pack_ms,
            bytes,
            quota,
        )
    };
    if !worth(e.byte_length) {
        return Ok(None);
    }
    let directory = open_real_dir(dir)?;
    checkpoint()?;
    if idle {
        loop {
            checkpoint()?;
            match directory.try_lock() {
                Ok(()) => break,
                Err(std::fs::TryLockError::WouldBlock) => {
                    std::thread::park_timeout(std::time::Duration::from_millis(10))
                }
                Err(e) => return Err(e.into()),
            }
        }
    } else {
        directory.lock()?;
    }
    let mut used = 0u64;
    for entry in fs::read_dir(dir)? {
        checkpoint()?;
        let entry = entry?;
        ensure(entry.file_type()?.is_file())?;
        used = used
            .checked_add(entry.metadata()?.len())
            .ok_or("cache overflow")?;
    }
    let minimum = serde_json::to_vec(&root)?.len();
    ensure(minimum <= MAX_MANIFEST)?;
    if e.byte_length + offset(minimum, e.alignment) as u64 > quota.saturating_sub(used) {
        return Ok(None);
    }
    ensure(
        source.file.metadata()?.len() == root.source_bytes && source.digest() == root.source_digest,
    )?;
    source
        .file
        .seek(std::io::SeekFrom::Start(e.source_offset))?;
    let mut data = vec![0; e.source_bytes as usize];
    checkpoint()?;
    source.file.read_exact(&mut data)?;
    let [rows, cols] = e.logical_shape;
    checkpoint()?;
    let packed = pack(root.variant.layout, rows as usize, cols as usize, &data)?;
    drop(data);
    root.extent.crc32 = Some(crc32fast::hash(&packed));
    root.extent.digest = *blake3::hash(&packed).as_bytes();
    let json = serde_json::to_vec(&root)?;
    ensure(json.len() <= MAX_MANIFEST)?;
    let start = offset(json.len(), root.extent.alignment);
    let size = (start + packed.len()) as u64;
    if size > quota.saturating_sub(used) {
        return Ok(None);
    }
    let hash = blake3::hash(&json);
    let path = dir.join(format!("{}.oxf3", hash.to_hex()));
    checkpoint()?;
    if idle && path.try_exists()? {
        if !fs::symlink_metadata(&path)?.file_type().is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "oxf3 panel must be a regular file, not a symlink",
            )
            .into());
        }
        ensure(verify(&mut File::open(&path)?, root.source_digest)?.0 == root)?;
        return Ok(Some(path));
    }
    let mut tmp = tempfile::Builder::new()
        .prefix(".panel-")
        .suffix(".oxf3.tmp")
        .tempfile_in(dir)?;
    tmp.write_all(&MAGIC)?;
    tmp.write_all(&(json.len() as u32).to_le_bytes())?;
    tmp.write_all(hash.as_bytes())?;
    tmp.write_all(&json)?;
    tmp.write_all(&vec![0; start - HEADER - json.len()])?;
    checkpoint()?;
    tmp.write_all(&packed)?;
    drop(packed);
    checkpoint()?;
    ensure(verify(tmp.as_file_mut(), root.source_digest)?.0 == root)?;
    checkpoint()?;
    tmp.as_file().sync_all()?;
    checkpoint()?;
    tmp.persist_noclobber(&path)?;
    directory.sync_all()?;
    Ok(Some(path))
}
