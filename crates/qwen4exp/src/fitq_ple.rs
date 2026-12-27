//! Immutable FITQ shards use Linux direct I/O or positional reads on macOS.
#[cfg(all(target_os = "linux", not(feature = "fitq-testkit")))]
use crate::uring::Ring;
// The synthetic fixture also runs under emulation without io_uring.
#[cfg(all(target_os = "linux", feature = "fitq-testkit"))]
#[allow(dead_code, unused_imports)]
#[path = "pread.rs"]
mod fixture_io;
#[cfg(all(target_os = "linux", feature = "fitq-testkit"))]
use fixture_io::Ring;
#[cfg(target_os = "linux")]
use memmap2::MmapMut;
use std::{
    collections::HashMap,
    fs::File,
    io::{Error, Result},
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
    path::Path,
    sync::{mpsc, Arc, Mutex},
};
// E4M3FN: exponent 15 is finite except for the two signed NaNs.
const FP8: [f32; 256] = {
    let mut out = [0.; 256];
    let mut i = 0;
    while i < 256 {
        let e = (i >> 3) & 15;
        let m = i & 7;
        let magnitude = if e == 0 {
            m as f32 / 512.
        } else if e == 15 && m == 7 {
            f32::NAN
        } else {
            f32::from_bits(((e as u32 + 120) << 23) | ((m as u32) << 20))
        };
        out[i] = if i >= 128 { -magnitude } else { magnitude };
        i += 1;
    }
    out
};
#[cfg(target_os = "linux")]
const PAGE: usize = 4096;
fn invalid() -> Error {
    Error::other("invalid FITQ direct range")
}
#[cfg(target_os = "macos")]
pub(crate) fn direct(path: &Path) -> Result<File> {
    open_stream(
        path,
        std::env::var("OXE_FITQ_NOCACHE").as_deref() == Ok("1"),
    )
}

#[cfg(target_os = "macos")]
fn open_stream(path: &Path, nocache: bool) -> Result<File> {
    let file = File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)?;
    if nocache && file.metadata()?.len() > 64 << 20 {
        // SAFETY: this newly opened descriptor remains owned for the call.
        // F_NOCACHE takes an integer flag and affects only this open file.
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) } == -1 {
            return Err(Error::last_os_error());
        }
    }
    Ok(file)
}

#[cfg(target_os = "macos")]
pub(crate) struct Reader(Vec<u8>);
#[cfg(target_os = "macos")]
impl Reader {
    pub fn new() -> Result<Self> {
        Ok(Self(Vec::new()))
    }
    pub fn read(&mut self, file: &File, offset: u64, len: usize) -> Result<&[u8]> {
        use std::os::unix::fs::FileExt;
        if !(1..=8 << 20).contains(&len)
            || offset
                .checked_add(len as u64)
                .is_none_or(|end| end > i64::MAX as u64)
        {
            return Err(invalid());
        }
        self.0.resize(len, 0);
        file.read_exact_at(&mut self.0, offset)?;
        Ok(&self.0)
    }
}
#[cfg(target_os = "linux")]
pub(crate) fn direct(path: &Path) -> Result<File> {
    #[cfg(target_os = "linux")]
    let flags = libc::O_DIRECT | libc::O_NOFOLLOW;
    #[cfg(target_os = "macos")]
    let flags = libc::O_NOFOLLOW;
    File::options().read(true).custom_flags(flags).open(path)
}
#[cfg(target_os = "linux")]
pub(crate) struct Reader {
    ring: Ring,
    buf: Option<MmapMut>,
}
#[cfg(target_os = "linux")]
impl Reader {
    pub fn new() -> Result<Self> {
        Ok(Self {
            ring: Ring::new(16)?,
            buf: Some(MmapMut::map_anon(PAGE)?),
        })
    }
    #[cfg(target_os = "linux")]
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
#[derive(Default)]
struct Batch {
    indices: Vec<[u64; 16]>,
    scale: f32,
    emb: Vec<f32>,
}

struct Worker {
    send: mpsc::SyncSender<Batch>,
    done: mpsc::Receiver<(Batch, Result<()>)>,
    handle: std::thread::JoinHandle<()>,
}

impl Worker {
    fn start(rows: Arc<Mutex<Lookup>>, pool: Option<&sched::Pool>) -> Result<Self> {
        let (send, requests) = mpsc::sync_channel::<Batch>(1);
        let (reply, done) = mpsc::sync_channel(1);
        #[cfg(target_os = "linux")]
        let cpu = pool.and_then(|pool| pool.helper_cpu(0));
        #[cfg(not(target_os = "linux"))]
        let _ = pool;
        let handle = std::thread::Builder::new()
            .name("fitq-ple".into())
            .spawn(move || {
                #[cfg(target_os = "linux")]
                if let Some(cpu) = cpu {
                    let _ = sched::pin_current_thread(cpu);
                } else {
                    sched::pin_helper(0);
                }
                #[cfg(all(test, target_os = "linux"))]
                {
                    rows.lock().unwrap().worker_cpus = sched::online_allowed_cpus();
                }
                while let Ok(mut batch) = requests.recv() {
                    let result = rows.lock().map_err(|_| invalid()).and_then(|mut rows| {
                        rows.batch(&batch.indices, batch.scale, &mut batch.emb)
                    });
                    if reply.send((batch, result)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self { send, done, handle })
    }
}

pub struct FitqPle {
    rows: Arc<Mutex<Lookup>>,
    worker: Option<Worker>,
    indices: Vec<[u64; 16]>,
}
impl Drop for FitqPle {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            drop(worker.send);
            drop(worker.done);
            let _ = worker.handle.join();
        }
    }
}

struct Lookup {
    #[cfg(all(test, target_os = "linux"))]
    worker_cpus: Vec<usize>,
    tables: Vec<Table>,
    row_bytes: usize,
    #[cfg(target_os = "linux")]
    reader: Reader,
    cache: Vec<Row>,
    slots: HashMap<u64, usize>,
    hand: usize,
    capacity: usize,
    reads: u64,
    positions: HashMap<u64, usize>,
    unique: Vec<u64>,
    remap: Vec<usize>,
}
impl FitqPle {
    /// Consecutive logical row ranges, each specified by (file, absolute offset, row count).
    pub fn open(parts: &[(&Path, u64, u64)], budget: usize) -> Result<Self> {
        Self::open_rows(parts, budget, false)
    }
    pub fn open_rows(parts: &[(&Path, u64, u64)], budget: usize, fp8: bool) -> Result<Self> {
        let row_bytes = if fp8 { 128 } else { 256 };
        if !(1..=128).contains(&parts.len()) || !(512..=512 << 20).contains(&budget) {
            return Err(invalid());
        }
        let mut tables = Vec::new();
        let mut first = 0u64;
        for &(path, base, count) in parts {
            let file = direct(path)?;
            let len = file.metadata()?.len();
            if count == 0 || base % 64 != 0 || base > len || count > (len - base) / row_bytes as u64
            {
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
        let rows = Lookup {
            #[cfg(all(test, target_os = "linux"))]
            worker_cpus: Vec::new(),
            tables,
            row_bytes,
            #[cfg(target_os = "linux")]
            reader: Reader::new()?,
            cache: Vec::with_capacity(capacity),
            slots: HashMap::with_capacity(capacity),
            hand: 0,
            capacity,
            reads: 0,
            positions: HashMap::new(),
            unique: Vec::new(),
            remap: Vec::new(),
        };
        Ok(Self {
            rows: Arc::new(Mutex::new(rows)),
            worker: None,
            indices: Vec::new(),
        })
    }
    pub fn rows(&self) -> u64 {
        self.rows.lock().unwrap().tables.last().map_or(0, |t| t.end)
    }
    pub fn reads(&self) -> u64 {
        self.rows.lock().unwrap().reads
    }
    pub(crate) fn gather_during(
        &mut self,
        pool: Option<&sched::Pool>,
        indices: &[[u64; 16]],
        scale: f32,
        emb: &mut Vec<f32>,
        compute: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        if !(1..=2048).contains(&indices.len()) {
            return Err(invalid());
        }
        // Don't wake the reader for hot decode. Only one request can
        // be outstanding and it owns both vectors until the reply.
        if indices.len() <= 4 {
            let mut rows = self.rows.lock().map_err(|_| invalid())?;
            if indices
                .iter()
                .flatten()
                .all(|id| rows.slots.contains_key(id))
            {
                compute()?;
                return rows.batch(indices, scale, emb);
            }
        }
        if self.worker.is_none() {
            self.worker = Some(Worker::start(self.rows.clone(), pool)?);
        }
        let worker = self.worker.as_ref().unwrap();
        self.indices.clear();
        self.indices.extend_from_slice(indices);
        worker
            .send
            .send(Batch {
                indices: std::mem::take(&mut self.indices),
                scale,
                emb: std::mem::take(emb),
            })
            .map_err(|_| Error::other("PLE worker stopped"))?;
        let result = compute();
        let (batch, data) = worker
            .done
            .recv()
            .map_err(|_| Error::other("PLE gather failed"))?;
        self.indices = batch.indices;
        *emb = batch.emb;
        result?;
        data
    }

    pub fn gather(&mut self, ids: [u64; 16], out: &mut [f32; 2048]) -> Result<()> {
        self.rows.lock().map_err(|_| invalid())?.gather(ids, out)
    }
}

impl Lookup {
    // Split at the ring depth, not token boundaries. First occurrences
    // are compacted into the front of emb. Reverse expansion is safe
    // because remap[i] <= i, even with a one-row eviction budget.
    fn batch(&mut self, indices: &[[u64; 16]], scale: f32, emb: &mut Vec<f32>) -> Result<()> {
        emb.resize(indices.len() * 2048, 0.);
        if indices.len() == 1 {
            self.gather(indices[0], emb.as_mut_slice().try_into().unwrap())?;
        } else {
            self.positions.clear();
            self.unique.clear();
            self.remap.clear();
            for &id in indices.iter().flatten() {
                let i = *self.positions.entry(id).or_insert_with(|| {
                    self.unique.push(id);
                    self.unique.len() - 1
                });
                self.remap.push(i);
            }
            for (i, out) in emb
                .as_chunks_mut::<2048>()
                .0
                .iter_mut()
                .enumerate()
                .take(self.unique.len().div_ceil(16))
            {
                let src = &self.unique[i * 16..];
                let mut ids = [src[0]; 16];
                let n = src.len().min(16);
                ids[..n].copy_from_slice(&src[..n]);
                self.gather(ids, out)?;
            }
            for (i, &src) in self.remap.iter().enumerate().rev() {
                if src != i {
                    emb.copy_within(src * 128..(src + 1) * 128, i * 128);
                }
            }
        }
        if scale != 1. {
            for x in emb {
                *x *= scale;
            }
        }
        Ok(())
    }
    fn insert(&mut self, id: u64, data: [u8; 256]) {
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
    }
    /// Concatenate heads in model order; the PLE key/value projections consume all 2048 lanes.
    pub fn gather(&mut self, ids: [u64; 16], out: &mut [f32; 2048]) -> Result<()> {
        // Capture hits before any eviction, including caches smaller than a gather.
        let mut rows = [[0u8; 256]; 16];
        let mut misses = [(0, 0, 0u64); 16];
        let mut count = 0;
        for (i, &id) in ids.iter().enumerate() {
            if ids[..i].contains(&id) {
                continue;
            }
            if let Some(&slot) = self.slots.get(&id) {
                self.cache[slot].referenced = true;
                rows[i] = self.cache[slot].data;
                continue;
            }
            let t = self
                .tables
                .iter()
                .find(|t| id >= t.first && id < t.end)
                .ok_or_else(invalid)?;
            let offset = t.base + (id - t.first) * self.row_bytes as u64;
            #[cfg(target_os = "macos")]
            {
                use std::os::unix::fs::FileExt;
                t.file
                    .read_exact_at(&mut rows[i][..self.row_bytes], offset)?;
            }
            misses[count] = (i, t.file.as_raw_fd(), offset);
            count += 1;
        }
        #[cfg(target_os = "linux")]
        if count != 0 {
            let buf = self.reader.buf.as_mut().ok_or_else(invalid)?;
            if buf.len() < 32 * PAGE {
                *buf = MmapMut::map_anon(32 * PAGE)?;
            }
            let ring = &mut self.reader.ring;
            let mut lengths = [0; 16];
            for (j, (&(_, fd, offset), part)) in misses[..count]
                .iter()
                .zip(buf.as_chunks_mut::<{ 2 * PAGE }>().0)
                .enumerate()
            {
                let skip = (offset % PAGE as u64) as usize;
                let n = (skip + self.row_bytes).next_multiple_of(PAGE);
                // SAFETY: each request owns two aligned pages until all CQEs
                // are drained. Poison and retain the mapping on uncertain I/O.
                if !unsafe {
                    ring.push_read(
                        fd,
                        part.as_mut_ptr(),
                        n as u32,
                        offset - skip as u64,
                        j as u64,
                    )
                } {
                    std::mem::forget(self.reader.buf.take());
                    return Err(invalid());
                }
            }
            let mut done = 0;
            while done < count {
                if let Err(e) = ring.enter(true) {
                    std::mem::forget(self.reader.buf.take());
                    return Err(e);
                }
                done += ring.reap(|c| lengths[c.user_data as usize] = c.res) as usize;
            }
            for (j, &(i, _, offset)) in misses[..count].iter().enumerate() {
                let skip = (offset % PAGE as u64) as usize;
                if lengths[j] < 0 {
                    return Err(Error::from_raw_os_error(-lengths[j]));
                }
                if (lengths[j] as usize) < skip + self.row_bytes {
                    return Err(invalid());
                }
                rows[i][..self.row_bytes]
                    .copy_from_slice(&buf[j * 2 * PAGE + skip..][..self.row_bytes]);
            }
        }
        if count != 0 {
            self.reads += count as u64;
            for &(i, _, _) in &misses[..count] {
                self.insert(ids[i], rows[i]);
            }
        }
        for (i, id) in ids.into_iter().enumerate() {
            if let Some(j) = ids[..i].iter().position(|&x| x == id) {
                out.copy_within(j * 128..j * 128 + 128, i * 128);
                continue;
            }
            let data = rows[i];
            let dst = &mut out[i * 128..][..128];
            if self.row_bytes == 128 {
                for (d, byte) in dst.iter_mut().zip(data) {
                    *d = FP8[byte as usize];
                }
                continue;
            }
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

#[test]
fn fp8_all_codes_across_files_and_pages() {
    let dir = tempfile::tempdir().unwrap();
    let paths = [dir.path().join("a"), dir.path().join("b")];
    for (i, p) in paths.iter().enumerate() {
        let mut bytes = vec![0; 4032];
        bytes.extend((0..128).map(|j| (i * 128 + j) as u8));
        std::fs::write(p, bytes).unwrap();
    }
    let mut ple =
        FitqPle::open_rows(&[(&paths[0], 4032, 1), (&paths[1], 4032, 1)], 1024, true).unwrap();
    let mut out = [0.; 2048];
    for _ in 0..2 {
        ple.gather(std::array::from_fn(|i| (i % 2) as u64), &mut out)
            .unwrap();
    }
    assert_eq!(ple.reads(), 2);
    for (i, x) in out.into_iter().enumerate() {
        let b = i as u8;
        if b & 127 == 127 {
            assert!(x.is_nan());
            continue;
        }
        let e = (b >> 3) & 15;
        let v =
            f32::from((b & 7) + if e == 0 { 0 } else { 8 }) * 2f32.powi(i32::from(e.max(1)) - 10);
        assert_eq!(x.to_bits(), (if b >= 128 { -v } else { v }).to_bits());
    }
}

#[cfg(target_os = "linux")]
#[test]
fn fitq_ple_worker_escapes_leader_pin() {
    let allowed = sched::online_allowed_cpus();
    if allowed.len() < 2 {
        return;
    }
    let leader = &allowed[..1];
    let pool = sched::Pool::new(leader, std::time::Duration::ZERO).unwrap();
    assert_eq!(sched::online_allowed_cpus(), leader);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rows");
    std::fs::write(&path, [0; 4096]).unwrap();
    let mut ple = FitqPle::open(&[(&path, 0, 16)], 1024).unwrap();
    ple.gather_during(Some(&pool), &[[0; 16]], 1., &mut Vec::new(), || Ok(()))
        .unwrap();
    let rows = ple.rows.lock().unwrap();
    assert_eq!(rows.worker_cpus.len(), 1);
    assert!(allowed[1..].contains(&rows.worker_cpus[0]));
    assert_eq!(sched::online_allowed_cpus(), leader);
}

#[test]
fn overlapped_gather_matches_serial_with_evictions() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("rows");
    std::fs::write(
        &path,
        (0..4096).map(|v| (v % 120) as u8).collect::<Vec<_>>(),
    )
    .unwrap();
    let open = || FitqPle::open_rows(&[(&path, 0, 32)], 1024, true).unwrap();
    let mut serial = open();
    let mut concurrent = open();
    let indices: Vec<[u64; 16]> = (0..8)
        .map(|i| std::array::from_fn(|j| (i + j as u64) % 19))
        .collect();
    let mut expected = vec![0.; indices.len() * 2048];
    for (&ids, out) in indices.iter().zip(expected.as_chunks_mut::<2048>().0) {
        serial.gather(ids, out).unwrap();
        for x in out {
            *x *= 0.25;
        }
    }
    let mut actual = Vec::new();
    concurrent
        .gather_during(None, &indices, 0.25, &mut actual, || Ok(()))
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(concurrent.reads(), 19);
    assert!(concurrent.reads() < serial.reads());
    let worker = concurrent.worker.as_ref().unwrap().handle.thread().id();
    assert!(concurrent
        .gather_during(None, &indices, 1., &mut actual, || Err(invalid()))
        .is_err());
    concurrent
        .gather_during(None, &indices, 0.25, &mut actual, || Ok(()))
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(
        worker,
        concurrent.worker.as_ref().unwrap().handle.thread().id()
    );

    let cached = [indices.last().unwrap()[15]; 16];
    let mut row = [0.; 2048];
    concurrent.gather(cached, &mut row).unwrap();
    let reads = concurrent.reads();
    let ptr = actual.as_ptr();
    for t in [1, 4] {
        concurrent
            .gather_during(None, &[cached; 4][..t], 0.25, &mut actual, || Ok(()))
            .unwrap();
        assert_eq!(actual.as_ptr(), ptr);
        assert_eq!(concurrent.reads(), reads);
        assert_eq!(actual.len(), t * 2048);
        for part in actual.as_chunks::<2048>().0 {
            assert!(part.iter().zip(row).all(|(a, b)| *a == b * 0.25));
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn nocache_stream_reads_unaligned_tail() {
    use std::os::unix::fs::FileExt;
    let f = tempfile::NamedTempFile::new().unwrap();
    let offset = (64 << 20) + 3;
    f.as_file().write_all_at(&[5, 7, 9], offset).unwrap();
    for enabled in [false, true] {
        let input = open_stream(f.path(), enabled).unwrap();
        let mut reader = Reader::new().unwrap();
        assert_eq!(reader.read(&input, offset, 3).unwrap(), [5, 7, 9]);
        assert!(reader.read(&input, offset, 4).is_err());
    }
}
