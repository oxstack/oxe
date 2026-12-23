//! Reversible panel transforms and a cooperative, quota-limited cache.
//! A dedicated directory holds immutable files. Writers serialize on the
//! directory inode. Interrupted temporary files count against quota.
use crate::{ensure, oxf3::*, Result};
use std::{
    fs::{self, File},
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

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
            Layout::GpuVec4Aligned => (256, 128, 16),
            Layout::Mxfp4PlusEmax => (32, 16, 1),
            _ => return Err("unsupported OXF-3 packer".into()),
        };
        ensure(rows > 0 && cols > 0 && cols.is_multiple_of(width))?;
        let blocks = rows
            .checked_mul(cols / width)
            .ok_or("panel shape overflow")?;
        ensure(blocks <= MAX_PANEL / (nibbles + meta))?;
        let scales = blocks * nibbles;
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
        if self.meta == 1 {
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

pub fn pack(layout: Layout, rows: usize, cols: usize, src: &[u8]) -> Result<Vec<u8>> {
    let g = Geometry::new(layout, rows, cols)?;
    let (q, m) = (g.nibbles, g.meta);
    ensure(src.len() == g.blocks * (q + m))?;
    let mut out = vec![0; g.bytes];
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
    let (q, m) = (g.nibbles, g.meta);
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
            Layout::GpuVec4Aligned => (Dtype::Q4K, 256, 128, 16),
            Layout::Mxfp4PlusEmax => (Dtype::Mxfp4, 32, 16, 1),
            _ => return Err("unimplemented kernel layout".into()),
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
        Ok(Oxf3Extent {
            tensor: e.tensor,
            expert: e.expert,
            first_row: e.first_row,
            source_offset: t.offset + (e.expert * rows + e.first_row) * row_bytes,
            source_bytes: count * row_bytes,
            logical_shape: [count, cols],
            strides: [[blocks * q, q], [blocks * m, m]],
            storage: dtype,
            accumulation: Dtype::F32,
            permutation: [0, 1],
            padding: [0, 0],
            scale_block: [1, width as u32],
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
    ensure(file.metadata()?.len() == start as u64 + e.byte_length)?;
    let mut gap = vec![0; start - HEADER - len];
    file.read_exact(&mut gap)?;
    ensure(gap.iter().all(|&b| b == 0))?;
    let mut data = vec![0; e.byte_length as usize];
    file.read_exact(&mut data)?;
    ensure(blake3::hash(&data).as_bytes() == &e.digest)?;
    let [rows, cols] = e.logical_shape;
    Geometry::new(root.variant.layout, rows as usize, cols as usize)?.validate_sidecar(&data)?;
    Ok((root, start as u64))
}

/// Pack from an immutable source. Quota covers all regular files in this
/// dedicated directory, including other variants and interrupted writes.
pub fn publish(
    dir: &Path,
    source: &mut Source,
    mut root: Oxf3Root,
    cost: Forecast,
    quota: u64,
) -> Result<Option<PathBuf>> {
    root.extent = root.describe()?;
    // A zero digest gives the smallest possible JSON envelope. Reject
    // impossible quotas before reading weights, then charge the exact size.
    root.extent.digest = [0; 32];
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
    let directory = File::open(dir)?;
    directory.lock()?;
    let mut used = 0u64;
    for entry in fs::read_dir(dir)? {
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
    source.file.read_exact(&mut data)?;
    let [rows, cols] = e.logical_shape;
    let packed = pack(root.variant.layout, rows as usize, cols as usize, &data)?;
    drop(data);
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
    let mut tmp = NamedTempFile::new_in(dir)?;
    tmp.write_all(&MAGIC)?;
    tmp.write_all(&(json.len() as u32).to_le_bytes())?;
    tmp.write_all(hash.as_bytes())?;
    tmp.write_all(&json)?;
    tmp.write_all(&vec![0; start - HEADER - json.len()])?;
    tmp.write_all(&packed)?;
    drop(packed);
    ensure(verify(tmp.as_file_mut(), root.source_digest)?.0 == root)?;
    tmp.as_file().sync_all()?;
    tmp.persist_noclobber(&path)?;
    directory.sync_all()?;
    Ok(Some(path))
}
