//! Single-owner LFU. Reserve a whole batch before parallel reads, publish
//! each slot only after both matrices have arrived. No reader can observe a recycled slot.
use super::{mxfp4, Result, Row, Shape};
use memmap2::MmapMut;

use std::{collections::HashMap, fs::File, os::unix::fs::FileExt, path::Path, sync::Arc};
pub struct Source {
    pub file: File,
    direct: Option<File>,
    size: u64,
}
impl Source {
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let size = file.metadata().map_err(|e| e.to_string())?.len();
        #[cfg(target_os = "linux")]
        let direct = {
            use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
            File::options()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(path)
                .ok()
                .filter(|f| {
                    let a = f.metadata().ok();
                    let b = file.metadata().ok();
                    a.zip(b)
                        .is_some_and(|(a, b)| a.dev() == b.dev() && a.ino() == b.ino())
                })
        };
        #[cfg(not(target_os = "linux"))]
        let direct = None;
        Ok(Arc::new(Self { file, direct, size }))
    }
}
#[derive(Clone)]
pub struct Span {
    src: Arc<Source>,
    off: u64,
    pub len: usize,
}
impl Span {
    pub fn new(src: &Arc<Source>, off: u64, len: usize) -> Result<Self> {
        if off.checked_add(len as u64).is_none_or(|x| x > src.size) {
            return Err("tensor outside file".into());
        }
        Ok(Self {
            src: src.clone(),
            off,
            len,
        })
    }
    pub fn part(&self, start: usize, len: usize) -> Self {
        assert!(start + len <= self.len);
        Self {
            src: self.src.clone(),
            off: self.off + start as u64,
            len,
        }
    }
    pub fn read(&self, cold: bool) -> Result<Vec<u8>> {
        if let (true, Some(f)) = (cold, &self.src.direct) {
            let skip = (self.off % 4096) as usize;
            let n = (skip + self.len).next_multiple_of(4096);
            let mut buf = MmapMut::map_anon(n).map_err(|e| e.to_string())?;
            if rustix::io::preadv(
                f,
                &mut [std::io::IoSliceMut::new(&mut buf)],
                self.off - skip as u64,
            )
            .is_ok_and(|got| got >= skip + self.len)
            {
                return Ok(buf[skip..][..self.len].to_vec());
            }
        }
        let mut buf = vec![0; self.len];
        self.src
            .file
            .read_exact_at(&mut buf, self.off)
            .map_err(|e| e.to_string())?;
        Ok(buf)
    }
}
#[derive(Clone)]
pub struct Expert(pub [(Span, Option<Span>); 2]);
impl Expert {
    pub(crate) fn load(&self, s: Shape) -> Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(s.latent * s.hidden / 32 * 34);
        for (i, (codes, scale)) in self.0.iter().enumerate() {
            let mut data = codes.read(true)?;
            if let Some(scale) = scale {
                let mut out = Vec::with_capacity(data.len() / 16 * 17);
                for (p, e) in data.as_chunks::<16>().0.iter().zip(scale.read(true)?) {
                    out.push(e);
                    for j in 0..16 {
                        let shift = 4 * (j % 2);
                        out.push(((p[j / 2] >> shift) & 15) | ((p[8 + j / 2] >> shift) << 4));
                    }
                }
                data = out;
            }
            if i == 0 {
                bytes.extend_from_slice(&data)
            } else {
                let packed = mxfp4::PackedW2::pack(&data, s.hidden, s.latent)?;
                bytes.resize(2 * data.len(), 0);
                packed.store(&mut bytes[data.len()..]);
            }
        }
        Ok(bytes)
    }
}
// Each pending batch is bounded by 8 positions times 10 routes.
pub struct Pending(std::sync::mpsc::Receiver<(usize, Result<Vec<u8>>)>, usize);
pub struct Cache {
    readers: rayon::ThreadPool,
    arena: MmapMut,
    base: usize,
    stride: usize,
    capacity: usize,
    slots: HashMap<usize, usize>,
    count: Vec<u32>,
    age: Vec<u64>,
    tick: u64,
    free: Vec<usize>,
    s: Shape,
}
impl Cache {
    pub fn new(s: Shape, capacity: usize) -> Result<Self> {
        let stride = s.latent * s.hidden / 32 * 34;
        let align = 2 << 20;
        let arena = MmapMut::map_anon(capacity * stride + align).map_err(|e| e.to_string())?;
        let base = arena.as_ptr().align_offset(align);
        #[cfg(target_os = "linux")]
        let _ = arena.advise(memmap2::Advice::HugePage);
        let n = s.experts * 41;
        Ok(Self {
            readers: rayon::ThreadPoolBuilder::new()
                .num_threads(3)
                .thread_name(|i| format!("nano-read-{i}"))
                .build()
                .map_err(|e| e.to_string())?,
            arena,
            base,
            stride,
            capacity,
            slots: HashMap::new(),
            count: vec![0; n],
            age: vec![0; n],
            tick: 0,
            free: (0..capacity).rev().collect(),
            s,
        })
    }
    pub fn hint(&self) -> Vec<u8> {
        let mut ids: Vec<_> = self.slots.keys().copied().collect();
        ids.sort_by_key(|&k| std::cmp::Reverse((self.count[k], self.age[k])));
        ids.into_iter()
            .flat_map(|k| (k as u32).to_le_bytes())
            .collect()
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn submit(&mut self, b: usize, experts: &[Expert], ids: &[usize]) -> Result<Pending> {
        let start = b * self.s.experts;
        self.tick += 1;
        if self.tick.is_multiple_of(256) {
            for v in &mut self.count {
                *v /= 2
            }
        }
        let mut missing = vec![];
        for &id in ids {
            let k = start + id;
            self.count[k] += 1;
            self.age[k] = self.tick;
            if !self.slots.contains_key(&k) && !missing.contains(&k) {
                missing.push(k)
            }
        }
        if missing.len() > self.free.len() {
            let mut victims: Vec<_> = self
                .slots
                .keys()
                .copied()
                .filter(|&k| self.age[k] != self.tick)
                .collect();
            let need = missing.len() - self.free.len();
            if need < victims.len() {
                victims.select_nth_unstable_by_key(need, |&k| (self.count[k], self.age[k], k));
            }
            for k in victims.into_iter().take(missing.len() - self.free.len()) {
                self.free.push(self.slots.remove(&k).unwrap())
            }
        }
        if self.free.len() < missing.len() {
            return Err("batch exceeds cache".into());
        }
        let s = self.s;
        let (tx, rx) = std::sync::mpsc::channel();
        let count = missing.len();
        for k in missing {
            let job = experts[k - start].clone();
            let send = tx.clone();
            self.readers.spawn_fifo(move || {
                let _ = send.send((k, job.load(s)));
            });
        }
        Ok(Pending(rx, count))
    }
    pub fn finish(&mut self, pending: Pending) -> Result<()> {
        // Drain even on errors so retries cannot accumulate background work.
        let mut result = Ok(());
        for _ in 0..pending.1 {
            let (k, bytes) = pending.0.recv().map_err(|e| e.to_string())?;
            let bytes = match bytes {
                Ok(bytes) => bytes,
                Err(e) => {
                    result = Err(e);
                    continue;
                }
            };
            self.insert(k, &bytes);
        }
        result
    }
    fn insert(&mut self, k: usize, bytes: &[u8]) {
        let slot = self.free.pop().unwrap();
        let off = self.base + slot * self.stride;
        self.arena[off..][..self.stride].copy_from_slice(bytes);
        self.slots.insert(k, slot);
    }
    // Hints never evict demand-loaded experts. Poll only between batches.
    pub fn admit_hint(&mut self, k: usize, bytes: &[u8]) {
        if !self.free.is_empty() && !self.slots.contains_key(&k) {
            self.insert(k, bytes);
        }
    }
    pub fn eval(&self, b: usize, id: usize, x: &[f32]) -> Row {
        let off = self.base + self.slots[&(b * self.s.experts + id)] * self.stride;
        let (up, down) = self.arena[off..][..self.stride].split_at(self.stride / 2);
        let mut a = vec![0.; self.s.hidden];
        mxfp4::gemv(up, x, &mut a).unwrap();
        for v in &mut a {
            *v = mxfp4::squared_relu(*v)
        }
        let mut out = vec![0.; self.s.latent];
        let (scales, codes) = down.split_at(self.s.hidden * self.s.latent / 32);
        mxfp4::apply(self.s.hidden, self.s.latent, scales, codes, &a, &mut out).unwrap();
        out
    }
}
