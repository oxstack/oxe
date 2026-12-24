//! Read-only index of verified v2 panels. Only offsets survive initialization.
use super::{Archive, Chunk, Kind, Tiles};
use crate::{Error, Gguf, Result};
use memmap2::Mmap;
use std::{collections::HashMap, ops::Range, path::Path};

struct Panel {
    rows: Range<usize>,
    offset: usize,
    bytes: usize,
}

struct Projection {
    name: String,
    step: usize,
    blocks: usize,
    kind: Kind,
    paired: bool,
    panels: Vec<Option<Panel>>,
}

pub struct DenseImage {
    map: Mmap,
    names: HashMap<String, usize>,
    projections: Vec<Projection>,
}

impl DenseImage {
    /// Match the actual open GGUF, independently of any weight-cache identity override.
    pub fn open(path: &Path, source: &Gguf) -> Result<Self> {
        let (archive, digest) = std::thread::scope(|scope| -> Result<_> {
            // The two independent SHA-256 streams can overlap without
            // changing the certificate or trusting file names and timestamps.
            let digest = std::thread::Builder::new()
                .spawn_scoped(scope, || {
                    use sha2::{Digest, Sha256};
                    <[u8; 32]>::from(Sha256::digest(&source.mmap[..]))
                })
                .map_err(super::ioerr)?;
            let archive = Archive::open_inner(path, Some(&source.mmap))?;
            Ok((archive, digest.join().map_err(|_| super::invalid())?))
        })?;
        // Both readers have finished with the source mapping.
        super::discard(&source.mmap, 0, source.mmap.len());
        if !archive.dense || archive.size != source.mmap.len() || archive.source_sha256() != digest
        {
            return Err(Error("expected a v2 image of this GGUF".into()));
        }
        let mut names = HashMap::new();
        let mut projections = Vec::new();
        archive.visit(|c| {
            if let Some(bytes) = c.panel_bytes() {
                let id = *names.entry(c.name.to_owned()).or_insert_with(|| {
                    projections.push(Projection {
                        name: c.name.to_owned(),
                        blocks: c.blocks_per_row,
                        kind: c.kind,
                        paired: c.paired,
                        step: super::chunk_rows(c.blocks_per_row, archive.projections),
                        panels: Vec::new(),
                    });
                    projections.len() - 1
                });
                let p = &mut projections[id];
                let i = c.rows.start / p.step;
                p.panels.resize_with(i + 1, || None);
                p.panels[i] = Some(Panel {
                    rows: c.rows,
                    bytes,
                    offset: c.low.encoded().as_ptr() as usize - archive.map.as_ptr() as usize,
                });
            }
        })?;
        // walk() releases completed validation windows. Keep the last
        // window mapped until the owner explicitly switches to prefill.
        Ok(Self {
            map: archive.map,
            names,
            projections,
        })
    }

    pub fn release_pages(&self) {
        super::discard(&self.map, 0, self.map.len());
    }

    pub fn matrix_id(&self, name: &str) -> Option<usize> {
        self.names.get(name).copied()
    }

    pub fn matrix_at(&self, id: usize) -> Option<DenseMatrix<'_>> {
        Some(DenseMatrix {
            map: &self.map,
            projection: self.projections.get(id)?,
        })
    }

    pub fn matrix(&self, name: &str) -> Option<DenseMatrix<'_>> {
        self.matrix_at(self.matrix_id(name)?)
    }
}

pub struct DenseMatrix<'a> {
    map: &'a [u8],
    projection: &'a Projection,
}

impl DenseMatrix<'_> {
    /// Visit exactly the requested flattened rows, splitting at chunk boundaries.
    /// On a gap or rejected kernel the caller must overwrite the entire output.
    pub fn visit(&self, rows: Range<usize>, mut run: impl FnMut(Chunk<'_>) -> bool) -> bool {
        if rows.is_empty() || !rows.start.is_multiple_of(4) || !rows.end.is_multiple_of(4) {
            return false;
        }
        let mut start = rows.start;
        let m = self.projection;
        while start < rows.end {
            let Some(Some(p)) = m.panels.get(start / m.step) else {
                return false;
            };
            if !p.rows.contains(&start) || !p.rows.start.is_multiple_of(4) {
                return false;
            }
            let end = rows.end.min(p.rows.end);
            let stride = m.blocks * p.bytes;
            let offset = p.offset + (start - p.rows.start) * stride;
            let data = &self.map[offset..offset + (end - start) * stride];
            let empty = Tiles::verified_raw(&[]);
            if !run(Chunk {
                name: &m.name,
                paired: m.paired,
                kind: m.kind,
                rows: start..end,
                blocks_per_row: m.blocks,
                index: Tiles::verified_raw(if p.bytes == 210 { &[254] } else { &[255] }),
                low: Tiles::verified_raw(data),
                high: empty,
                cold: empty,
            }) {
                return false;
            }
            start = end;
        }
        true
    }
}
