//! Read-only index of verified v2 panels. Only offsets survive initialization.
use super::{Archive, Chunk, Kind, Tiles};
use crate::{Error, Gguf, Result};
use memmap2::Mmap;
use std::{collections::HashMap, ops::Range, path::Path};

struct Panel {
    rows: Range<usize>,
    offset: usize,
    kind: Kind,
    blocks: usize,
    paired: bool,
}

pub struct DenseImage {
    map: Mmap,
    panels: HashMap<String, Vec<Panel>>,
}

impl DenseImage {
    /// Match the actual open GGUF, independently of any weight-cache identity override.
    pub fn open(path: &Path, source: &Gguf) -> Result<Self> {
        let archive = Archive::open(path)?;
        if !archive.dense
            || archive.size != source.mmap.len()
            || archive.source_sha256() != &super::mapped_digest(&source.mmap, source.mmap.len())[..]
        {
            return Err(Error("expected a v2 image of this GGUF".into()));
        }
        let mut panels = HashMap::<String, Vec<Panel>>::new();
        archive.visit(|c| {
            if c.index.raw() == Some(&[255][..]) {
                panels.entry(c.name.to_owned()).or_default().push(Panel {
                    rows: c.rows,
                    offset: c.low.encoded().as_ptr() as usize - archive.map.as_ptr() as usize,
                    kind: c.kind,
                    blocks: c.blocks_per_row,
                    paired: c.paired,
                });
            }
        })?;
        let map = archive.map;
        super::discard(&map, 0, map.len());
        Ok(Self { map, panels })
    }

    /// Drop resident panel pages before a native prefill or wide verification run.
    /// The read-only mapping and index remain valid for subsequent decode.
    pub fn release_pages(&self) {
        super::discard(&self.map, 0, self.map.len());
    }

    pub fn matrix(&self, name: &str) -> Option<DenseMatrix<'_>> {
        let (name, panels) = self.panels.get_key_value(name)?;
        Some(DenseMatrix {
            map: &self.map,
            name,
            panels,
        })
    }
}

pub struct DenseMatrix<'a> {
    map: &'a [u8],
    name: &'a str,
    panels: &'a [Panel],
}

impl DenseMatrix<'_> {
    /// Visit exactly the requested flattened rows, splitting at chunk boundaries.
    /// On a gap or rejected kernel the caller must overwrite the entire output.
    pub fn visit(&self, rows: Range<usize>, mut run: impl FnMut(Chunk<'_>) -> bool) -> bool {
        if rows.is_empty() || !rows.start.is_multiple_of(4) || !rows.end.is_multiple_of(4) {
            return false;
        }
        let mut start = rows.start;
        let i = self.panels.partition_point(|p| p.rows.end <= start);
        for p in &self.panels[i..] {
            if start < p.rows.start || !p.rows.start.is_multiple_of(4) {
                return false;
            }
            let end = rows.end.min(p.rows.end);
            let stride = p.blocks * p.kind.dense_bytes();
            let offset = p.offset + (start - p.rows.start) * stride;
            let data = &self.map[offset..offset + (end - start) * stride];
            let empty = Tiles::parse(&[], 0).unwrap();
            if !run(Chunk {
                name: self.name,
                paired: p.paired,
                kind: p.kind,
                rows: start..end,
                blocks_per_row: p.blocks,
                index: Tiles::parse(&[255], 1).unwrap(),
                low: Tiles::parse(data, data.len()).unwrap(),
                high: empty,
                cold: empty,
            }) {
                return false;
            }
            if end == rows.end {
                return true;
            }
            start = end;
        }
        false
    }
}
