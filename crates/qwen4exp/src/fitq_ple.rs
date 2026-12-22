//! Linux direct I/O for immutable FITQ shards. No buffered fallback.
use crate::uring::Ring;
use memmap2::MmapMut;
use std::{
    collections::HashMap,
    fs::File,
    io::{Error, Result},
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
    path::Path,
};
const PAGE: usize = 4096;
fn invalid() -> Error {
    Error::other("invalid FITQ direct range")
}
pub(crate) fn direct(path: &Path) -> Result<File> {
    File::options()
        .read(true)
        .custom_flags(libc::O_DIRECT | libc::O_NOFOLLOW)
        .open(path)
}
pub(crate) struct Reader {
    ring: Ring,
    buf: Option<MmapMut>,
}
impl Reader {
    pub fn new() -> Result<Self> {
        Ok(Self {
            ring: Ring::new(8)?,
            buf: Some(MmapMut::map_anon(PAGE)?),
        })
    }
    pub fn read(&mut self, file: &File, offset: u64, len: usize) -> Result<&[u8]> {
        let skip = (offset % 4096) as usize;
        let n = skip
            .checked_add(len)
            .and_then(|x| x.checked_next_multiple_of(PAGE))
            .filter(|&x| x > 0 && x <= 8 << 20)
            .ok_or_else(invalid)?;
        let start = offset - skip as u64;
        if start
            .checked_add(n as u64)
            .is_none_or(|v| v > i64::MAX as u64)
        {
            return Err(invalid());
        }
        let buf = self.buf.as_mut().ok_or_else(invalid)?;
        if buf.len() < n {
            *buf = MmapMut::map_anon(n)?;
        }
        // SAFETY: one outstanding read, exclusive page-aligned mapping until CQE.
        if !unsafe {
            self.ring
                .push_read(file.as_raw_fd(), buf.as_mut_ptr(), n as u32, start, 0)
        } {
            return Err(invalid());
        }
        loop {
            if let Err(e) = self.ring.enter(true) {
                // Unknown completion state: poison this reader and never recycle DMA memory.
                std::mem::forget(self.buf.take());
                return Err(e);
            }
            let mut result = None;
            self.ring.reap(|c| result = Some(c.res));
            if let Some(res) = result {
                if res < 0 {
                    return Err(Error::from_raw_os_error(-res));
                }
                if (res as usize) < skip + len {
                    return Err(Error::other("short FITQ direct read"));
                }
                return Ok(&self.buf.as_ref().ok_or_else(invalid)?[skip..skip + len]);
            }
        }
    }
}
#[derive(Clone, Copy)]
struct Row {
    id: u64,
    referenced: bool,
    data: [u8; 256],
}
struct Table {
    first: u64,
    end: u64,
    base: u64,
    file: File,
}
pub struct FitqPle {
    tables: Vec<Table>,
    reader: Reader,
    cache: Vec<Row>,
    slots: HashMap<u64, usize>,
    hand: usize,
    capacity: usize,
    reads: u64,
}
impl FitqPle {
    /// Consecutive logical row ranges, each specified by (file, absolute offset, row count).
    pub fn open(parts: &[(&Path, u64, u64)], budget: usize) -> Result<Self> {
        if !(1..=128).contains(&parts.len()) || !(512..=512 << 20).contains(&budget) {
            return Err(invalid());
        }
        let mut tables = Vec::new();
        let mut first = 0u64;
        for &(path, base, count) in parts {
            let file = direct(path)?;
            let len = file.metadata()?.len();
            if count == 0 || base % 64 != 0 || base > len || count > (len - base) / 256 {
                return Err(invalid());
            }
            let end = first.checked_add(count).ok_or_else(invalid)?;
            tables.push(Table {
                first,
                end,
                base,
                file,
            });
            first = end;
        }
        // Includes Clock metadata and hash buckets, not just payload bytes.
        let capacity = budget / 384;
        Ok(Self {
            tables,
            reader: Reader::new()?,
            cache: Vec::with_capacity(capacity),
            slots: HashMap::with_capacity(capacity),
            hand: 0,
            capacity,
            reads: 0,
        })
    }
    pub fn rows(&self) -> u64 {
        self.tables.last().map_or(0, |t| t.end)
    }
    pub fn reads(&self) -> u64 {
        self.reads
    }
    fn row(&mut self, id: u64) -> Result<[u8; 256]> {
        if let Some(&slot) = self.slots.get(&id) {
            self.cache[slot].referenced = true;
            return Ok(self.cache[slot].data);
        }
        let t = self
            .tables
            .iter()
            .find(|t| id >= t.first && id < t.end)
            .ok_or_else(invalid)?;
        let data = self
            .reader
            .read(&t.file, t.base + (id - t.first) * 256, 256)?
            .try_into()
            .unwrap();
        self.reads += 1;
        let row = Row {
            id,
            referenced: true,
            data,
        };
        let slot = if self.cache.len() < self.capacity {
            self.cache.push(row);
            self.cache.len() - 1
        } else {
            loop {
                let i = self.hand;
                self.hand = (i + 1) % self.capacity;
                if self.cache[i].referenced {
                    self.cache[i].referenced = false;
                    continue;
                }
                self.slots.remove(&self.cache[i].id);
                self.cache[i] = row;
                break i;
            }
        };
        self.slots.insert(id, slot);
        Ok(data)
    }
    /// Concatenate heads in model order; the PLE key/value projections consume all 2048 lanes.
    pub fn gather(&mut self, ids: [u64; 16], out: &mut [f32; 2048]) -> Result<()> {
        for (i, id) in ids.into_iter().enumerate() {
            if let Some(j) = ids[..i].iter().position(|&x| x == id) {
                out.copy_within(j * 128..j * 128 + 128, i * 128);
                continue;
            }
            let data = self.row(id)?;
            let dst = &mut out[i * 128..][..128];
            #[cfg(target_arch = "aarch64")]
            for (src, d) in data
                .as_chunks::<8>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<4>().0)
            {
                use std::arch::aarch64::*;
                // SAFETY: NEON is baseline. One unaligned 8-byte load and 4-lane store.
                unsafe {
                    let h = vreinterpret_u16_u8(vld1_u8(src.as_ptr()));
                    vst1q_f32(
                        d.as_mut_ptr(),
                        vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(h))),
                    );
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let _ = (dst, data);
                return Err(Error::other("FITQ requires ARM64"));
            }
        }
        Ok(())
    }
}
