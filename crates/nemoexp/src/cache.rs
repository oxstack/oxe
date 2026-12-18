//! Single-owner LFU. Reserve a whole batch before parallel reads, publish
//! each slot only after both matrices have arrived. No reader can observe a recycled slot.
use super::{mxfp4, Batch, Result, Shape};
use memmap2::MmapMut;
use std::borrow::Cow;
#[cfg(target_os = "linux")]
mod ring;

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
        self.pack(s, |span| span.read(true).map(Cow::Owned))
    }
    fn pack<'a>(&self, s: Shape, read: impl Fn(&Span) -> Result<Cow<'a, [u8]>>) -> Result<Vec<u8>> {
        let mut bytes = Vec::with_capacity(s.latent * s.hidden / 32 * 34);
        for (i, (codes, scale)) in self.0.iter().enumerate() {
            let mut data = read(codes)?;
            if let Some(scale) = scale {
                let mut out = vec![0; data.len() / 16 * 17];
                for ((p, &e), block) in data
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .zip(read(scale)?.iter())
                    .zip(out.as_chunks_mut::<17>().0)
                {
                    block[0] = e;
                    for j in 0..16 {
                        let shift = 4 * (j % 2);
                        block[j + 1] = ((p[j / 2] >> shift) & 15) | ((p[8 + j / 2] >> shift) << 4);
                    }
                }
                data = Cow::Owned(out);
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
pub struct Pending {
    rx: std::sync::mpsc::Receiver<(usize, Result<Vec<u8>>)>,
    count: usize,
    #[cfg(target_os = "linux")]
    ring: Option<std::sync::mpsc::Receiver<io_uring::IoUring>>,
}
pub struct Cache {
    #[cfg(target_os = "linux")]
    ring: Option<io_uring::IoUring>,
    readers: rayon::ThreadPool,
    arena: MmapMut,
    base: usize,
    stride: usize,
    capacity: usize,
    retired: Vec<usize>,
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
            #[cfg(target_os = "linux")]
            ring: io_uring::IoUring::new(512).ok(),
            readers: rayon::ThreadPoolBuilder::new()
                .num_threads(3)
                .thread_name(|i| format!("nano-read-{i}"))
                .build()
                .map_err(|e| e.to_string())?,
            arena,
            base,
            stride,
            capacity,
            retired: vec![],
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
    pub fn profile(&self) -> Vec<u8> {
        let mut profile = b"NEMOLF01".to_vec();
        for id in self.hint().as_chunks::<4>().0 {
            let k = u32::from_le_bytes(*id) as usize;
            profile.extend(id);
            profile.extend(self.count[k].to_le_bytes());
        }
        profile
    }
    pub fn preload(&mut self, jobs: &[(usize, u32, Expert)]) -> Result<()> {
        use rayon::prelude::*;
        let s = self.s;
        for chunk in jobs.chunks(16) {
            let loaded = self.readers.install(|| {
                chunk
                    .par_iter()
                    .map(|(_, _, e)| e.load(s))
                    .collect::<Result<Vec<_>>>()
            })?;
            for ((k, count, _), bytes) in chunk.iter().zip(loaded) {
                self.admit_hint(*k, &bytes);
                self.count[*k] = *count;
            }
        }
        Ok(())
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    /// Return the coldest pages to the OS before committing more KV.
    /// Called under the shared cache lock, between complete batches.
    pub fn shrink(&mut self, target: usize) -> Result<()> {
        if target < 80 {
            return Err("insufficient Nano expert headroom".into());
        }
        if target >= self.capacity {
            return Ok(());
        }
        let mut cold: Vec<_> = self.slots.keys().copied().collect();
        cold.sort_unstable_by_key(|&k| (self.count[k], self.age[k], k));
        let mut victims = cold.into_iter();
        while self.capacity > target {
            let slot = self
                .free
                .pop()
                .unwrap_or_else(|| self.slots.remove(&victims.next().unwrap()).unwrap());
            let offset = self.base + slot * self.stride;
            // Production slots are 51 x 64 KiB. Never advise a partial
            // page shared with another slot (e.g. tiny test fixtures).
            if self.stride.is_multiple_of(65536) {
                // SAFETY: exclusive anonymous mapping, aligned whole slot,
                // no outstanding readers and removed from the index above.
                if let Err(e) = unsafe {
                    self.arena.unchecked_advise_range(
                        memmap2::UncheckedAdvice::DontNeed,
                        offset,
                        self.stride,
                    )
                } {
                    self.free.push(slot);
                    return Err(e.to_string());
                }
            }
            self.retired.push(slot);
            self.capacity -= 1;
        }
        Ok(())
    }
    pub fn unused_bytes(&self) -> u64 {
        (self.free.len() * self.stride) as u64
    }
    pub fn restore_capacity(&mut self, target: usize) {
        while self.capacity < target {
            let Some(slot) = self.retired.pop() else {
                break;
            };
            self.free.push(slot);
            self.capacity += 1;
        }
    }
    pub fn hidden(&self) -> usize {
        self.s.hidden
    }
    #[cfg(test)]
    pub(crate) fn touched(&self, b: usize) -> bool {
        (b * self.s.experts..(b + 1) * self.s.experts)
            .any(|k| self.count[k] != 0 || self.age[k] != 0 || self.slots.contains_key(&k))
    }
    pub fn resident(&self, b: usize, id: usize) -> bool {
        self.slots.contains_key(&(b * self.s.experts + id))
    }
    pub fn submit(
        &mut self,
        b: usize,
        experts: &[Expert],
        ids: &[usize],
        stats: &mut crate::stats::Stats,
    ) -> Result<Option<Pending>> {
        let start = b * self.s.experts;
        self.tick += 1;
        if self.tick.is_multiple_of(8192) {
            for v in &mut self.count {
                *v /= 2
            }
        }
        stats.routes += ids.len() as u64;
        let mut missing = vec![];
        for &id in ids {
            let k = start + id;
            self.count[k] = self.count[k].saturating_add(1);
            self.age[k] = self.tick;
            if self.slots.contains_key(&k) {
                stats.hits += 1
            } else if !missing.contains(&k) {
                missing.push(k)
            }
        }
        if missing.is_empty() {
            return Ok(None);
        }
        stats.misses += missing.len() as u64;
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
        #[cfg(target_os = "linux")]
        {
            use rayon::prelude::*;
            let jobs: Vec<_> = missing
                .iter()
                .map(|&k| (k, experts[k - start].clone()))
                .collect();
            if let Some(flight) = ring::Flight::start(&mut self.ring, &jobs) {
                let (back, ring) = std::sync::mpsc::channel();
                self.readers.spawn_fifo(move || {
                    let reads = flight.wait().and_then(|(ring, data)| {
                        let _ = back.send(ring);
                        data
                    });
                    jobs.par_iter().enumerate().for_each(|(i, (k, job))| {
                        let data = match &reads {
                            Some(buffers) => {
                                job.pack(s, |span| buffers[i].get(span).map(Cow::Borrowed))
                            }
                            None => job.load(s),
                        };
                        let _ = tx.send((*k, data));
                    });
                });
                return Ok(Some(Pending {
                    rx,
                    count,
                    ring: Some(ring),
                }));
            }
        }
        for k in missing {
            let job = experts[k - start].clone();
            let send = tx.clone();
            self.readers.spawn_fifo(move || {
                let _ = send.send((k, job.load(s)));
            });
        }
        Ok(Some(Pending {
            rx,
            count,
            #[cfg(target_os = "linux")]
            ring: None,
        }))
    }
    pub fn finish(&mut self, pending: Pending) -> Result<()> {
        // Drain even on errors so retries cannot accumulate background work.
        let mut result = Ok(());
        for _ in 0..pending.count {
            let (k, bytes) = match pending.rx.recv() {
                Ok(pair) => pair,
                Err(e) => {
                    result = Err(e.to_string());
                    break;
                }
            };
            let bytes = match bytes {
                Ok(bytes) => bytes,
                Err(e) => {
                    result = Err(e);
                    continue;
                }
            };
            self.insert(k, &bytes);
        }
        #[cfg(target_os = "linux")]
        if let Some(rx) = pending.ring {
            self.ring = rx.recv().ok()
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
    pub fn eval(&self, b: usize, id: usize, inputs: &[&mxfp4::Input<'_>]) -> (Batch, usize) {
        let off = self.base + self.slots[&(b * self.s.experts + id)] * self.stride;
        let (up, down) = self.arena[off..][..self.stride].split_at(self.stride / 2);
        mxfp4::expert(up, down, inputs, self.s)
    }
}

#[test]
fn shrink_preserves_hot_slots() {
    let shape = Shape {
        latent: 32,
        hidden: 32,
        ..crate::NANO
    };
    let mut cache = Cache::new(shape, 82).unwrap();
    for k in 0..82 {
        cache.admit_hint(k, &vec![k as u8; cache.stride]);
        cache.count[k] = k as u32;
    }
    cache.shrink(80).unwrap();
    assert_eq!(cache.slots.len(), 80);
    assert!(cache.slots.keys().all(|&k| k >= 2));
    assert!(cache.shrink(79).is_err());
    cache.restore_capacity(82);
    assert_eq!(cache.free.len(), 2);
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn retiring_a_slot_discards_only_its_pages() {
    let mut cache = Cache::new(crate::NANO, 81).unwrap();
    let start = cache.base;
    let end = start + cache.stride;
    cache.arena[start] = 1;
    cache.arena[end - 1] = 2;
    cache.arena[end] = 3;
    cache.shrink(80).unwrap();
    assert_eq!(cache.arena[start], 0);
    assert_eq!(cache.arena[end - 1], 0);
    assert_eq!(cache.arena[end], 3);
}

#[test]
fn disconnected_reader_restores_ring() {
    let mut cache = Cache::new(
        Shape {
            latent: 32,
            hidden: 32,
            ..crate::NANO
        },
        80,
    )
    .unwrap();
    #[cfg(target_os = "linux")]
    let (tx, ring) = std::sync::mpsc::channel();
    #[cfg(target_os = "linux")]
    let available = if let Some(r) = cache.ring.take() {
        tx.send(r).unwrap();
        true
    } else {
        false
    };
    #[cfg(target_os = "linux")]
    drop(tx);
    let rx = std::sync::mpsc::channel().1;
    assert!(cache
        .finish(Pending {
            rx,
            count: 1,
            #[cfg(target_os = "linux")]
            ring: Some(ring)
        })
        .is_err());
    #[cfg(target_os = "linux")]
    assert_eq!(cache.ring.is_some(), available);
}
