//! OXE2 strict v1 and opt-in dense v2. See docs/OXE2.md. All integer fields are little endian.
mod dense;
mod image;
pub use image::{DenseImage, DenseMatrix};
mod quant;
pub mod tiles;
use super::{check_bounds, parse_header, Error, Header, Result, TensorInfo};
use memmap2::Mmap;
pub use quant::Kind;
use quant::{Planes, Streams};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::File,
    io::{self, Write},
    path::Path,
};
use tiles::Tiles;

const MAGIC: &[u8; 8] = b"OXE2\x01\0\0\0";
const DENSE_MAGIC: &[u8; 8] = b"OXE2\x02\0\0\0";
// Feature tag keeps the original v2 tensor selection and chunk boundaries readable.
const PROJECTIONS: &[u8; 4] = b"PRJ1";

fn header_crc(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb88320 & (0u32.wrapping_sub(crc & 1)));
        }
    }
    !crc
}

const PAGE: usize = 4096;
const MAX_BLOCKS: usize = 8192;
const MAX_HEADER: usize = 32 << 20;
const WINDOW: usize = 8 << 20;
const MAX_DECODERS: usize = 4;

// Bound the resident validation window even for multi-GiB passthrough regions.
fn discard(map: &Mmap, offset: usize, len: usize) {
    // SAFETY: immutable, read-only file mapping. Refaulting yields identical bytes.
    unsafe {
        let _ = map.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, offset, len);
    }
}

fn mapped_digest(map: &Mmap, len: usize) -> [u8; 32] {
    let mut hash = Sha256::new();
    for (i, chunk) in map[..len].chunks(WINDOW).enumerate() {
        hash.update(chunk);
        discard(map, i * WINDOW, chunk.len());
    }
    hash.finalize().into()
}

fn invalid() -> Error {
    Error("invalid OXE2 layout or certificate".into())
}
fn ioerr(e: io::Error) -> Error {
    Error(e.to_string())
}
fn take<'a>(b: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    let (head, tail) = b.split_at_checked(n).ok_or_else(invalid)?;
    *b = tail;
    Ok(head)
}
fn number(b: &mut &[u8]) -> Result<usize> {
    u64::from_le_bytes(take(b, 8)?.try_into().unwrap())
        .try_into()
        .map_err(|_| invalid())
}
fn mapping(path: &Path) -> Result<Mmap> {
    let f = File::open(path).map_err(ioerr)?;
    // SAFETY: as for Gguf::open, callers must keep mapped input files immutable.
    unsafe { Mmap::map(&f) }.map_err(ioerr)
}
fn header(b: &[u8], size: usize) -> Result<Header> {
    let h = parse_header(&b[..b.len().min(MAX_HEADER)])?;
    check_bounds(&h, size as u64)?;
    if h.data_offset > MAX_HEADER as u64 || h.data_offset > size as u64 {
        return Err(invalid());
    }
    Ok(h)
}

struct Matrix<'a> {
    tensor: &'a TensorInfo,
    kind: Kind,
    start: usize,
    blocks: usize,
    peer: Option<(&'a TensorInfo, Kind)>,
}
impl Matrix<'_> {
    fn row_bytes(&self) -> usize {
        self.blocks * self.kind.size()
    }
    fn chunks(&self, projections: bool) -> impl Iterator<Item = std::ops::Range<usize>> {
        let rows = self.tensor.bytes() as usize / self.row_bytes();
        let step = chunk_rows(self.blocks, projections);
        (0..rows).step_by(step).map(move |i| i..rows.min(i + step))
    }
}

fn chunk_rows(blocks: usize, projections: bool) -> usize {
    let step = MAX_BLOCKS / blocks;
    if projections && step >= 4 {
        step / 4 * 4
    } else {
        step
    }
}

fn matrices(h: &Header, projections: bool) -> Result<Vec<Matrix<'_>>> {
    let mut names = HashMap::new();
    for t in &h.tensors {
        if names.insert(t.name.as_str(), t).is_some() || t.shape.is_empty() || t.shape.contains(&0)
        {
            return Err(invalid());
        }
    }
    let mut selected = Vec::new();
    for t in &h.tensors {
        let Some(kind) = Kind::of(t.ty) else { continue };
        if t.name != "output.weight"
            && !t.name.ends_with("_exps.weight")
            && !(projections
                && t.shape.len() == 2
                && t.name != "token_embd.weight"
                && t.name.ends_with(".weight")
                && t.shape[0] % 256 == 0
                && t.shape[0] / 256 <= MAX_BLOCKS as u64)
        {
            continue;
        }
        if t.shape.len() < 2 || t.shape[0] % 256 != 0 || t.shape[0] / 256 > MAX_BLOCKS as u64 {
            return Err(invalid());
        }
        let mut peer = None;
        for (a, b) in [("gate", "up"), ("up", "gate")] {
            if let Some(prefix) = t.name.strip_suffix(&format!("ffn_{a}_exps.weight")) {
                if let Some(&u) = names.get(format!("{prefix}ffn_{b}_exps.weight").as_str()) {
                    if u.shape != t.shape {
                        return Err(invalid());
                    }
                    peer = Kind::of(u.ty).map(|k| (u, k));
                }
            }
        }
        selected.push(Matrix {
            tensor: t,
            kind,
            start: (h.data_offset + t.offset) as usize,
            blocks: (t.shape[0] / 256) as usize,
            peer,
        });
    }
    selected.sort_by_key(|m| m.start);
    Ok(selected)
}

/// A bounded, read-only source model shared by compilation and report generation.
pub struct Source {
    map: Mmap,
    header: Header,
}
impl Source {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let map = mapping(path.as_ref())?;
        let header = header(&map, map.len())?;
        matrices(&header, false)?;
        Ok(Self { map, header })
    }
    pub fn header(&self) -> &Header {
        &self.header
    }
    pub fn digest(&self) -> [u8; 32] {
        mapped_digest(&self.map, self.map.len())
    }
    pub fn compile(&self, out: impl Write) -> Result<()> {
        self.write_archive(out, false)
    }
    /// Opt in to v2 four-row panels for chunks without silent rows.
    pub fn compile_dense(&self, out: impl Write) -> Result<()> {
        self.write_archive(out, true)
    }
    fn write_archive(&self, out: impl Write, dense: bool) -> Result<()> {
        let mut w = Writer {
            out,
            hash: Sha256::new(),
            pos: 0,
        };
        let mut header = Vec::from(if dense { *DENSE_MAGIC } else { *MAGIC });
        header.extend((self.map.len() as u64).to_le_bytes());
        header.extend(self.digest());
        if dense {
            header.extend(PROJECTIONS);
            header.extend(header_crc(&header).to_le_bytes());
        }
        w.put(&header)?;
        w.align()?;
        let mut pos = 0;
        for m in matrices(&self.header, dense)? {
            w.put(self.map.get(pos..m.start).ok_or_else(invalid)?)?;
            w.align()?;
            pos = m.start;
            for rows in m.chunks(dense) {
                let start = pos;
                let count = rows.len();
                let mut flags = Vec::with_capacity(count);
                for i in rows {
                    let row = &self.map[pos..pos + m.row_bytes()];
                    pos += row.len();
                    let own = m.kind.silent_row(row);
                    let paired = m.peer.is_some_and(|(t, k)| {
                        let len = m.blocks * k.size();
                        let off = (self.header.data_offset + t.offset) as usize + i * len;
                        k.silent_row(&self.map[off..off + len])
                    });
                    flags.push(own as u8 | ((paired as u8) << 1));
                }
                let raw = &self.map[start..pos];
                let planes = if dense && count.is_multiple_of(4) && flags.iter().all(|&f| f == 0) {
                    let data = m.kind.pack_dense(raw, m.blocks);
                    [
                        (1, vec![if matches!(m.kind, Kind::Q6) { 254 } else { 255 }]),
                        (data.len(), data),
                        (0, vec![]),
                        (0, vec![]),
                    ]
                } else {
                    let mut p = Planes::default();
                    for (row, f) in raw.chunks_exact(m.row_bytes()).zip(flags) {
                        p.index.push(f);
                        if f != 0 {
                            p.cold.extend(row);
                        } else {
                            for b in row.chunks_exact(m.kind.size()) {
                                m.kind.pack(b, &mut p);
                            }
                        }
                    }
                    [p.index, p.low, p.high, p.cold]
                        .map(|bytes| (bytes.len(), tiles::encode(&bytes)))
                };
                for (len, enc) in &planes {
                    w.num(*len)?;
                    w.num(enc.len())?;
                }
                w.align()?;
                for (_, enc) in planes {
                    w.put(&enc)?;
                    w.align()?;
                }
            }
        }
        w.put(&self.map[pos..])?;
        w.align()?;
        w.put(&[0; PAGE - 32])?;
        w.out.write_all(&w.hash.finalize()).map_err(ioerr)?;
        w.out.flush().map_err(ioerr)
    }
}

struct Writer<W> {
    out: W,
    hash: Sha256,
    pos: usize,
}
impl<W: Write> Writer<W> {
    fn put(&mut self, b: &[u8]) -> Result<()> {
        self.pos = self.pos.checked_add(b.len()).ok_or_else(invalid)?;
        self.hash.update(b);
        self.out.write_all(b).map_err(ioerr)
    }
    fn num(&mut self, n: usize) -> Result<()> {
        self.put(&(n as u64).to_le_bytes())
    }
    fn align(&mut self) -> Result<()> {
        static ZERO: [u8; PAGE] = [0; PAGE];
        self.put(&ZERO[..self.pos.wrapping_neg() % PAGE])
    }
}

fn align(b: &mut &[u8]) -> Result<()> {
    if take(b, b.len() % PAGE)?.iter().any(|x| *x != 0) {
        return Err(invalid());
    }
    Ok(())
}
fn plane<'a>(b: &mut &'a [u8], directory: &mut &[u8], limit: usize) -> Result<Tiles<'a>> {
    let len = number(directory)?;
    let encoded = number(directory)?;
    if len > limit {
        return Err(invalid());
    }
    let stream = Tiles::parse(take(b, encoded)?, len)?;
    align(b)?;
    Ok(stream)
}

#[derive(Default, Debug)]
pub struct Stats {
    pub cold_rows: u64,
    pub active_rows: u64,
    pub cold_groups: u64,
    pub source_bytes: u64,
    pub compiled_bytes: u64,
}
/// Borrowed page records. The cold plane is unnecessary for reading active quants.
pub struct Chunk<'a> {
    pub name: &'a str,
    pub paired: bool,
    pub kind: Kind,
    pub rows: std::ops::Range<usize>,
    pub blocks_per_row: usize,
    pub index: Tiles<'a>,
    pub low: Tiles<'a>,
    pub high: Tiles<'a>,
    pub cold: Tiles<'a>,
}

pub struct Archive {
    map: Mmap,
    header: Header,
    size: usize,
    stats: Stats,
    dense: bool,
    projections: bool,
}
impl Archive {
    /// Validate both SHA-256 certificates and the semantic index before exposing any view.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_inner(path.as_ref(), None)
    }

    fn open_inner(path: &Path, source: Option<&[u8]>) -> Result<Self> {
        let map = mapping(path)?;
        let (body, hash) = map.split_at(map.len().saturating_sub(32));
        if map.len() < PAGE * 3
            || !map.len().is_multiple_of(PAGE)
            || mapped_digest(&map, body.len())[..] != *hash
        {
            return Err(invalid());
        }
        let (mut b, padding) = body.split_at(map.len() - PAGE);
        if padding.iter().any(|b| *b != 0) {
            return Err(invalid());
        }
        let magic = take(&mut b, 8)?;
        let dense = magic == DENSE_MAGIC;
        if !dense && magic != MAGIC {
            return Err(invalid());
        }
        let size = number(&mut b)?;
        take(&mut b, 32)?;
        let projections = dense && b.starts_with(PROJECTIONS);
        if projections {
            take(&mut b, 4)?;
            if take(&mut b, 4)? != header_crc(&map[..52]).to_le_bytes() {
                return Err(invalid());
            }
        }
        align(&mut b)?;
        let header = header(b, size)?;
        let mut archive = Self {
            map,
            header,
            size,
            stats: Stats::default(),
            dense,
            projections,
        };
        // With the original GGUF available, compare decoded bytes directly.
        // The one source hash then certifies both streams.
        archive.stats = archive.decode(io::sink(), source)?;
        Ok(archive)
    }
    pub fn stats(&self) -> &Stats {
        &self.stats
    }
    pub fn source_sha256(&self) -> &[u8] {
        &self.map[16..48]
    }
    pub fn header(&self) -> &Header {
        &self.header
    }
    pub fn visit<'a>(&'a self, mut visit: impl FnMut(Chunk<'a>)) -> Result<()> {
        self.walk(|part| {
            if let Part::Packed(c) = part {
                visit(c);
            }
            Ok(())
        })
    }
    fn walk<'a>(&'a self, mut emit: impl FnMut(Part<'a>) -> Result<()>) -> Result<()> {
        let mut b = &self.map[PAGE..self.map.len() - PAGE];
        let mut pos = 0;
        let mut released = 0;
        // A decoder may still be reading any of the last four chunks.
        // Discarding these immediately lets workers fault old pages back
        // in behind the cursor and grow RSS with the size of the image.
        let mut recent = [0usize; MAX_DECODERS];
        let mut next = 0;
        let mut release_through = |current: usize| {
            let end = std::mem::replace(&mut recent[next], current);
            next = (next + 1) % MAX_DECODERS;
            if end - released >= WINDOW {
                discard(&self.map, released, end - released);
                released = end;
            }
        };
        for m in matrices(&self.header, self.projections)? {
            let raw = take(&mut b, m.start.checked_sub(pos).ok_or_else(invalid)?)?;
            for bytes in raw.chunks(WINDOW) {
                emit(Part::Raw(bytes))?;
                release_through(bytes.as_ptr() as usize - self.map.as_ptr() as usize + bytes.len());
            }
            align(&mut b)?;
            for rows in m.chunks(self.projections) {
                let limit = rows.len() * m.row_bytes();
                let mut directory = take(&mut b, 64)?;
                align(&mut b)?;
                let index = plane(&mut b, &mut directory, limit)?;
                let low_limit = if self.dense && index.raw() == Some(&[255][..]) {
                    rows.len() * m.blocks * if matches!(m.kind, Kind::Q6) { 274 } else { 148 }
                } else {
                    limit
                };
                emit(Part::Packed(Chunk {
                    name: &m.tensor.name,
                    paired: m.peer.is_some(),
                    kind: m.kind,
                    rows,
                    blocks_per_row: m.blocks,
                    index,
                    low: plane(&mut b, &mut directory, low_limit)?,
                    high: plane(&mut b, &mut directory, limit)?,
                    cold: plane(&mut b, &mut directory, limit)?,
                }))?;
                release_through(self.map.len() - PAGE - b.len());
            }
            pos = m.start + m.tensor.bytes() as usize;
        }
        for bytes in take(&mut b, self.size - pos)?.chunks(WINDOW) {
            emit(Part::Raw(bytes))?;
            release_through(bytes.as_ptr() as usize - self.map.as_ptr() as usize + bytes.len());
        }
        align(&mut b)?;
        if !b.is_empty() {
            return Err(invalid());
        }
        Ok(())
    }
    pub fn reconstruct(&self, out: impl Write) -> Result<Stats> {
        self.decode(out, None)
    }
    fn decode(&self, mut out: impl Write, mut source: Option<&[u8]>) -> Result<Stats> {
        let mut stats = Stats {
            source_bytes: self.size as u64,
            compiled_bytes: self.map.len() as u64,
            ..Stats::default()
        };
        let mut hash = Sha256::new();
        let mut flags = HashMap::<String, (Sha256, Sha256)>::new();
        let mut write = |bytes: &[u8]| {
            if let Some(input) = &mut source {
                if take(input, bytes.len())? != bytes {
                    return Err(invalid());
                }
            } else {
                hash.update(bytes);
                out.write_all(bytes).map_err(ioerr)?;
            }
            Ok(())
        };
        // Decode independent dense chunks concurrently. The owner always
        // folds bytes in file order, including passthrough and sparse gaps.
        // At most four chunks (8192 blocks each) can be in flight.
        std::thread::scope(|scope| -> Result<()> {
            let workers = if self.dense && self.map.len() >= WINDOW {
                std::thread::available_parallelism()
                    .map_or(1, usize::from)
                    .min(MAX_DECODERS)
            } else {
                0
            };
            let mut queues = Vec::new();
            for _ in 0..workers {
                let (send, jobs) = std::sync::mpsc::sync_channel::<Chunk<'_>>(1);
                let (results, recv) = std::sync::mpsc::sync_channel(1);
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        for c in jobs {
                            if results.send(c.restore_panel()).is_err() {
                                break;
                            }
                        }
                    })
                    .map_err(ioerr)?;
                queues.push((send, recv));
            }
            let mut submitted = 0usize;
            let mut completed = 0usize;
            let mut drain =
                |until: usize, write: &mut dyn FnMut(&[u8]) -> Result<()>| -> Result<()> {
                    while completed < until {
                        let buf = queues[completed % workers]
                            .1
                            .recv()
                            .map_err(|_| invalid())??;
                        write(&buf)?;
                        completed += 1;
                    }
                    Ok(())
                };
            self.walk(|part| {
                match part {
                    Part::Packed(c) if self.dense && c.panel_bytes().is_some() => {
                        let pair = flags.entry(c.name.to_owned()).or_default();
                        for _ in c.rows.clone() {
                            pair.0.update([0]);
                            pair.1.update([0]);
                            stats.active_rows += 1;
                        }
                        if workers == 0 {
                            write(&c.restore_panel()?)?;
                        } else {
                            drain((submitted + 1).saturating_sub(workers), &mut write)?;
                            queues[submitted % workers]
                                .0
                                .send(c)
                                .map_err(|_| invalid())?;
                            submitted += 1;
                        }
                    }
                    other => {
                        drain(submitted, &mut write)?;
                        match other {
                            Part::Raw(bytes) => write(bytes)?,
                            Part::Packed(c) => {
                                let pair = flags.entry(c.name.to_owned()).or_default();
                                write(&c.restore(&mut stats, pair)?)?;
                            }
                        }
                    }
                }
                Ok(())
            })?;
            drain(submitted, &mut write)
        })?;
        for m in matrices(&self.header, self.projections)? {
            if let Some((peer, _)) = m.peer {
                if flags[&m.tensor.name].0.clone().finalize()
                    != flags[&peer.name].1.clone().finalize()
                {
                    return Err(invalid());
                }
            }
        }
        if source.map_or_else(
            || &hash.finalize()[..] != self.source_sha256(),
            |rest| !rest.is_empty(),
        ) {
            return Err(invalid());
        }
        out.flush().map_err(ioerr)?;
        Ok(stats)
    }
}
enum Part<'a> {
    Raw(&'a [u8]),
    Packed(Chunk<'a>),
}
impl Chunk<'_> {
    /// Raw bytes per block. Marker 255 includes legacy expanded Q6 panels.
    pub fn panel_bytes(&self) -> Option<usize> {
        match (self.kind, self.index.raw()?) {
            (Kind::Q6, [255]) => Some(274),
            (Kind::Q6, [254]) | (Kind::Q4, [255]) => Some(self.kind.dense_bytes()),
            _ => None,
        }
    }

    fn restore_panel(&self) -> Result<Vec<u8>> {
        if self.high.decoded_len() != 0 || self.cold.decoded_len() != 0 {
            return Err(invalid());
        }
        let stride = self.blocks_per_row * self.kind.size();
        let mut buf = vec![0; stride * self.rows.len()];
        self.kind.restore_dense(
            self.panel_bytes() == Some(274),
            self.low.raw().ok_or_else(invalid)?,
            self.blocks_per_row,
            &mut buf,
        )?;
        if buf
            .chunks_exact(stride)
            .any(|row| self.kind.silent_row(row))
        {
            return Err(invalid());
        }
        Ok(buf)
    }

    fn restore(&self, stats: &mut Stats, flags: &mut (Sha256, Sha256)) -> Result<Vec<u8>> {
        let mut p = Streams {
            index: &self.index.decode(),
            low: &self.low.decode(),
            high: &self.high.decode(),
            cold: &self.cold.decode(),
            silent_groups: 0,
        };
        let len = self.blocks_per_row * self.kind.size();
        let mut buf = vec![0; len * self.rows.len()];
        for row in buf.chunks_exact_mut(len) {
            let f = take(&mut p.index, 1)?[0];
            if f > 3 || (!self.paired && f > 1) {
                return Err(invalid());
            }
            flags.0.update([f & 1]);
            flags.1.update([f >> 1]);
            if f != 0 {
                row.copy_from_slice(take(&mut p.cold, len)?);
                stats.cold_rows += 1;
            } else {
                for b in row.chunks_exact_mut(self.kind.size()) {
                    self.kind.unpack(b, &mut p)?;
                }
                stats.active_rows += 1;
            }
            if self.kind.silent_row(row) != (f & 1 != 0) {
                return Err(invalid());
            }
        }
        if !p.index.is_empty() || !p.low.is_empty() || !p.high.is_empty() || !p.cold.is_empty() {
            return Err(invalid());
        }
        stats.cold_groups += p.silent_groups;
        Ok(buf)
    }
}
