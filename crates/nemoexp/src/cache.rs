//! Single-owner LFU. Reserve a whole batch before parallel reads, publish
//! each slot only after both matrices have arrived. No reader can observe a recycled slot.
use super::{mxfp4, Result, Shape};
use crate::pack_cache::PackCache;
use memmap2::MmapMut;
use std::borrow::Cow;
use std::time::Instant;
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
        Self::from_file(path, file)
    }
    pub fn from_file(_path: &Path, file: File) -> Result<Arc<Self>> {
        let size = file.metadata().map_err(|e| e.to_string())?.len();
        #[cfg(target_os = "linux")]
        let direct = {
            use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
            File::options()
                .read(true)
                .custom_flags(libc::O_DIRECT)
                .open(_path)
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
    fn pack<'a>(
        &self,
        s: Shape,
        mut read: impl FnMut(&Span) -> Result<Cow<'a, [u8]>>,
    ) -> Result<Vec<u8>> {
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
// Ownership moves with the mapping. Neither the kernel nor a background
// worker ever borrows a range of the live cache.
pub(crate) enum Image {
    Converted(Vec<u8>),
    Slot(MmapMut),
}
struct Job {
    key: usize,
    expert: Expert,
    packed: Option<Span>,
    slot: Option<MmapMut>,
}
struct Completion {
    key: usize,
    read_end: Instant,
    result: Result<Image>,
}
impl Job {
    fn new(key: usize, expert: &Expert, cache: Option<&PackCache>) -> Self {
        Self {
            key,
            expert: expert.clone(),
            packed: cache.and_then(|c| c.span(key)),
            slot: None,
        }
    }
    fn complete(self, read_end: Instant, result: Result<Image>) -> Completion {
        Completion {
            key: self.key,
            read_end,
            result,
        }
    }
    fn converted(
        self,
        cache: Option<&PackCache>,
        read_end: Instant,
        data: Result<Vec<u8>>,
    ) -> Completion {
        let result = data.map(|bytes| {
            if let Some(cache) = cache {
                if let Err(e) = cache.store(self.key, &bytes) {
                    eprintln!("Nano cache write failed: {e}")
                }
            }
            Image::Converted(bytes)
        });
        self.complete(read_end, result)
    }
    fn load(mut self, s: Shape, cache: Option<&PackCache>) -> Completion {
        if let (Some(span), Some(cache)) = (&self.packed, cache) {
            let slot = self
                .slot
                .take()
                .map(Ok)
                .unwrap_or_else(|| MmapMut::map_anon(span.len));
            if let Ok(mut slot) = slot {
                let direct = span
                    .src
                    .direct
                    .as_ref()
                    .is_some_and(|f| f.read_exact_at(&mut slot, span.off).is_ok());
                if direct || span.src.file.read_exact_at(&mut slot, span.off).is_ok() {
                    let end = Instant::now();
                    if cache.valid(self.key, &slot) {
                        return self.complete(end, Ok(Image::Slot(slot)));
                    }
                }
            }
        }
        // Stage the two/four physical ranges before conversion, as with a CQ batch.
        let mut buffers = vec![];
        for (codes, scale) in &self.expert.0 {
            for span in std::iter::once(codes).chain(scale) {
                match span.read(true) {
                    Ok(data) => buffers.push(data),
                    Err(e) => return self.complete(Instant::now(), Err(e)),
                }
            }
        }
        let end = Instant::now();
        let mut it = buffers.into_iter();
        let data = self.expert.pack(s, |_| Ok(Cow::Owned(it.next().unwrap())));
        self.converted(cache, end, data)
    }
    #[cfg(target_os = "linux")]
    fn finish_ring(
        self,
        s: Shape,
        cache: Option<&PackCache>,
        end: Instant,
        reads: ring::Reads,
    ) -> Completion {
        if self.packed.is_some() {
            let slot = reads.into_slot();
            if cache.is_some_and(|c| c.valid(self.key, &slot)) {
                return self.complete(end, Ok(Image::Slot(slot)));
            }
            let mut retry = self;
            retry.packed = None;
            return retry.load(s, cache);
        }
        let data = self
            .expert
            .pack(s, |span| reads.get(span).map(Cow::Borrowed));
        self.converted(cache, end, data)
    }
}
pub fn load_hint(k: usize, expert: &Expert, s: Shape, cache: Option<&PackCache>) -> Result<Image> {
    Job::new(k, expert, cache).load(s, cache).result
}
// Each pending batch is bounded by 8 positions times 10 routes.
pub struct Pending {
    pub cold: u128,
    rx: std::sync::mpsc::Receiver<Completion>,
    count: usize,
    #[cfg(target_os = "linux")]
    ring: Option<std::sync::mpsc::Receiver<io_uring::IoUring>>,
}
#[derive(Clone, Copy)]
pub(crate) enum MtpSlots {
    Disabled,
    Auto,
    Fixed(usize),
}
impl MtpSlots {
    pub fn configured(depth: usize) -> Result<Self> {
        if depth == 0 {
            return Ok(Self::Disabled);
        }
        match std::env::var("OXE_NEMO_MTP_SLOTS").as_deref() {
            Ok("auto") | Err(std::env::VarError::NotPresent) => Ok(Self::Auto),
            value => value
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n <= 512)
                .map(Self::Fixed)
                .ok_or_else(|| "invalid OXE_NEMO_MTP_SLOTS (expected auto or 0..=512)".into()),
        }
    }
    fn limits(self, total: usize) -> [usize; 2] {
        let mtp = match self {
            Self::Disabled => 0,
            Self::Auto if total < 512 => 16.min(total / 4),
            Self::Auto => 192.min(total / 16),
            Self::Fixed(n) => n.min(total / 2),
        };
        [total - mtp, mtp]
    }
}

// Read directly into the reusable mapping. Unaligned checkpoint spans need
// at most two extra pages each. A packed sidecar needs no conversion.
impl Job {
    fn stage(
        &self,
        s: Shape,
        cache: Option<&PackCache>,
        slot: &mut [u8],
        loaded: bool,
    ) -> Result<Instant> {
        let stride = s.latent * s.hidden / 32 * 34;
        if let (Some(span), Some(cache)) = (&self.packed, cache) {
            if loaded || span.read_into(slot).is_ok() {
                let end = Instant::now();
                if cache.valid(self.key, &slot[..stride]) {
                    return Ok(end);
                }
            }
        }
        let loaded = loaded && self.packed.is_none();
        let mut ranges = Vec::with_capacity(4);
        let mut offset = 0;
        for (codes, scale) in &self.expert.0 {
            for span in std::iter::once(codes).chain(scale) {
                let range = if loaded {
                    0..span.len
                } else {
                    span.read_into(&mut slot[offset..])?
                };
                ranges.push(offset + range.start..offset + range.end);
                offset += range.end.next_multiple_of(4096);
            }
        }
        let end = Instant::now();
        let mut ranges = ranges.into_iter();
        let bytes = self
            .expert
            .pack(s, |_| Ok(Cow::Borrowed(&slot[ranges.next().unwrap()])))?;
        if let Some(cache) = cache {
            if let Err(e) = cache.store(self.key, &bytes) {
                eprintln!("Nano cache write failed: {e}");
            }
        }
        slot[..stride].copy_from_slice(&bytes);
        Ok(end)
    }
}
impl Span {
    fn read_into(&self, dst: &mut [u8]) -> Result<std::ops::Range<usize>> {
        let skip = (self.off % 4096) as usize;
        let end = skip + self.len;
        let dst = dst
            .get_mut(..end.next_multiple_of(4096))
            .ok_or("Nano staging overflow")?;
        if !self.src.direct.as_ref().is_some_and(|f| {
            f.read_at(dst, self.off - skip as u64)
                .is_ok_and(|n| n >= end)
        }) {
            self.src
                .file
                .read_exact_at(&mut dst[skip..end], self.off)
                .map_err(|e| e.to_string())?;
        }
        Ok(skip..end)
    }
}

type StreamResult = (usize, MmapMut, Result<Instant>);
// Cache is shared for read-only routing. Only its owner takes the receiver.
struct Prefetch {
    block: usize,
    result: std::sync::Mutex<std::sync::mpsc::Receiver<StreamResult>>,
}
struct StreamTask {
    id: usize,
    job: Job,
    slot: MmapMut,
    shape: Shape,
    cache: Option<Arc<PackCache>>,
    tx: std::sync::mpsc::Sender<StreamResult>,
}
impl StreamTask {
    fn finish(mut self, loaded: bool) {
        let result = self
            .job
            .stage(self.shape, self.cache.as_deref(), &mut self.slot, loaded);
        let _ = self.tx.send((self.id, self.slot, result));
    }
}

pub(crate) const STREAM_SLOTS: usize = 16;
const READER_THREADS: usize = 3;
fn stream_limit(bytes: usize) -> usize {
    // A raw conversion may hold a packed expert and two half-size matrices
    // beside its mapping. Reserve that scratch even on sidecar retry.
    let pages = bytes.checked_next_multiple_of(4096).unwrap_or(usize::MAX);
    STREAM_SLOTS.min(((64usize << 20) / pages).saturating_sub(2 * READER_THREADS))
}
// io-wq can retain the submitting thread's affinity. Keep the ring
// and its submitters together for the entire lifetime of each phase.
pub(crate) struct Readers {
    #[cfg(target_os = "linux")]
    ring: Option<io_uring::IoUring>,
    #[cfg(target_os = "linux")]
    pinned_io: bool,
    pub readers: Arc<rayon::ThreadPool>,
}
impl Readers {
    fn new(#[cfg(target_os = "linux")] io_mask: Option<crate::affinity::Mask>) -> Result<Self> {
        let readers = rayon::ThreadPoolBuilder::new()
            .num_threads(READER_THREADS)
            .thread_name(|i| format!("nano-read-{i}"))
            .build()
            .map_err(|e| e.to_string())?;
        #[cfg(target_os = "linux")]
        if let Some(mask) = io_mask {
            mask.bind(&readers)?;
        }
        Ok(Self {
            #[cfg(target_os = "linux")]
            ring: readers.install(|| io_uring::IoUring::new(512).ok()),
            #[cfg(target_os = "linux")]
            pinned_io: io_mask.is_some(),
            readers: Arc::new(readers),
        })
    }
}

pub struct Cache {
    staging: Vec<MmapMut>,
    #[cfg(target_os = "linux")]
    stream_qd: usize,
    hint: Option<Prefetch>,
    prefetch: bool,
    pub io: Readers,
    prefill_io: Option<Readers>,
    arena: Option<MmapMut>,
    images: Vec<Option<MmapMut>>,
    pub sidecar: Option<Arc<PackCache>>,
    base: usize,
    stride: usize,
    capacity: usize,
    retired: Vec<usize>,
    // Physical pages are interchangeable. Each partition owns its index,
    // admission quota and decay clock, including during KV resizing.
    policy: MtpSlots,
    slots: [HashMap<usize, usize>; 2],
    count: Vec<u32>,
    age: Vec<u64>,
    tick: [u64; 2],
    free: Vec<usize>,
    s: Shape,
}
impl Cache {
    #[cfg(test)]
    pub fn new(s: Shape, capacity: usize) -> Result<Self> {
        Self::init(s, capacity, None, MtpSlots::Fixed(0))
    }
    pub fn init(
        s: Shape,
        capacity: usize,
        plan: Option<&crate::weights::Plan>,
        policy: MtpSlots,
    ) -> Result<Self> {
        let io = Readers::new(
            #[cfg(target_os = "linux")]
            crate::affinity::Mask::io()?,
        )?;
        #[cfg(target_os = "linux")]
        let prefill_io = crate::affinity::Mask::prefill_io()?
            .map(|m| Readers::new(Some(m)))
            .transpose()?;
        #[cfg(not(target_os = "linux"))]
        let prefill_io = None;
        let sidecar = match plan {
            Some(plan) => PackCache::configured(plan, s, &io.readers)?,
            None => None,
        };
        let stride = s.latent * s.hidden / 32 * 34;
        // With a sidecar, individual mappings move between the arena and
        // asynchronous readers. Never reserve a second full-size arena.
        let (arena, base) = if sidecar.is_some() {
            (None, 0)
        } else {
            let align = 2 << 20;
            let bytes = capacity
                .checked_mul(stride)
                .and_then(|n| n.checked_add(align))
                .ok_or("expert arena overflow")?;
            let arena = MmapMut::map_anon(bytes).map_err(|e| e.to_string())?;
            let base = arena.as_ptr().align_offset(align);
            #[cfg(target_os = "linux")]
            let _ = arena.advise(memmap2::Advice::HugePage);
            (Some(arena), base)
        };
        let n = s.experts * 41;
        Ok(Self {
            io,
            prefill_io,
            staging: Vec::new(),
            #[cfg(target_os = "linux")]
            stream_qd: std::env::var("OXE_NEMO_PREFILL_IO_QD")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(32)
                .min(64),
            hint: None,
            prefetch: std::env::var("OXE_NEMO_PREFILL_PREFETCH").as_deref() == Ok("1"),
            arena,
            images: (0..capacity).map(|_| None).collect(),
            sidecar,
            base,
            stride,
            capacity,
            retired: vec![],
            policy,
            slots: Default::default(),
            count: vec![0; n],
            age: vec![0; n],
            tick: [0; 2],
            free: (0..capacity).rev().collect(),
            s,
        })
    }
    // The arena owner switches only between completed forwards.
    pub fn swap_readers(&mut self) {
        if let Some(other) = &mut self.prefill_io {
            std::mem::swap(&mut self.io, other);
        }
    }
    pub fn limits(&self) -> [usize; 2] {
        self.policy.limits(self.capacity)
    }
    // An explicit zero-slot override allows resident-only drafts in the shared
    // arena. With drafting disabled, route MTP hints to the empty partition
    // so neither replay format can consume trunk slots.
    pub fn partition(&self, key: usize) -> usize {
        usize::from(
            key >= 40 * self.s.experts
                && (matches!(self.policy, MtpSlots::Disabled) || self.limits()[1] != 0),
        )
    }
    pub fn hint(&self) -> Vec<u8> {
        let mut ids: Vec<_> = self.slots.iter().flat_map(|m| m.keys().copied()).collect();
        ids.sort_by_key(|&k| std::cmp::Reverse((self.count[k], self.age[k])));
        ids.into_iter()
            .flat_map(|k| (k as u32).to_le_bytes())
            .collect()
    }
    pub fn profile(&self) -> Vec<u8> {
        // Fixed shape, little-endian counts followed by ranked resident IDs.
        let mut profile = b"NEMOLF02".to_vec();
        profile.extend(self.count.iter().flat_map(|n| n.to_le_bytes()));
        profile.extend(self.hint());
        profile
    }
    pub fn restore_counts(&mut self, counts: &[u32]) {
        let keys = if matches!(self.policy, MtpSlots::Disabled) {
            40 * self.s.experts
        } else {
            self.count.len()
        };
        for (dst, &n) in self.count[..keys].iter_mut().zip(&counts[..keys]) {
            *dst = n / 2;
        }
    }
    pub fn preload(&mut self, jobs: &[(usize, u32, Expert)]) -> Result<()> {
        use rayon::prelude::*;
        let s = self.s;
        // Preserve hint order on count ties, even across parallel read chunks.
        let mut age = self.tick;
        for &(k, _, _) in jobs {
            age[self.partition(k)] += 1;
        }
        self.tick = age;
        for chunk in jobs.chunks(16) {
            let loaded = self.io.readers.install(|| {
                chunk
                    .par_iter()
                    .map(|(k, _, e)| load_hint(*k, e, s, self.sidecar.as_deref()))
                    .collect::<Result<Vec<_>>>()
            })?;
            for ((k, count, _), bytes) in chunk.iter().zip(loaded) {
                self.admit_image(*k, bytes)?;
                self.count[*k] = *count;
                let part = self.partition(*k);
                self.age[*k] = age[part];
                age[part] -= 1;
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
        self.trim(target);
        while self.capacity > target {
            let slot = self.free.pop().unwrap();
            self.images[slot] = None;
            let offset = self.base + slot * self.stride;
            // Production slots are 51 x 64 KiB. Never advise a partial
            // page shared with another slot (e.g. tiny test fixtures).
            if let Some(arena) = self
                .arena
                .as_mut()
                .filter(|_| self.stride.is_multiple_of(65536))
            {
                // SAFETY: exclusive anonymous mapping, aligned whole slot,
                // no outstanding readers and removed from the index above.
                if let Err(e) = unsafe {
                    arena.unchecked_advise_range(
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
    fn trim(&mut self, target: usize) {
        for (slots, limit) in self.slots.iter_mut().zip(self.policy.limits(target)) {
            if slots.len() > limit {
                let mut cold: Vec<_> = slots.keys().copied().collect();
                cold.sort_unstable_by_key(|&k| (self.count[k], self.age[k], k));
                for k in cold.into_iter().take(slots.len() - limit) {
                    let slot = slots.remove(&k).unwrap();
                    self.images[slot] = None;
                    self.free.push(slot);
                }
            }
        }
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
        // Auto changes tiers at 512 slots.
        self.trim(self.capacity);
    }
    pub fn resident(&self, b: usize, id: usize) -> bool {
        let k = b * self.s.experts + id;
        self.slots[self.partition(k)].contains_key(&k)
    }
    // Borrow one idle stream slot across the mixer. A hint never admits to LFU.
    pub fn prefetch_hint(&mut self, b: usize, experts: &[Expert]) {
        if !self.prefetch || self.hint.is_some() || self.staging.is_empty() {
            return;
        }
        #[cfg(target_os = "linux")]
        if self.stream_qd == 0 {
            return;
        }
        let start = b * self.s.experts;
        let Some(id) = (0..experts.len())
            .filter(|&id| !self.resident(b, id))
            .max_by_key(|&id| (self.count[start + id], std::cmp::Reverse(id)))
        else {
            return;
        };
        let (tx, rx) = std::sync::mpsc::channel();
        let task = StreamTask {
            id,
            job: Job::new(start + id, &experts[id], self.sidecar.as_deref()),
            slot: self.staging.pop().unwrap(),
            shape: self.s,
            cache: self.sidecar.clone(),
            tx,
        };
        self.io.readers.spawn_fifo(move || task.finish(false));
        self.hint = Some(Prefetch {
            block: b,
            result: std::sync::Mutex::new(rx),
        });
    }
    // Each nonempty bin owns exactly one job or references one resident.
    // Slots travel with jobs, never enter LFU, and return in completion order.
    pub fn stream(
        &mut self,
        b: usize,
        experts: &[Expert],
        bins: &[Vec<usize>],
        stats: &mut crate::stats::Stats,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        mut evaluate: impl FnMut(usize, &[u8], &[u8]) -> usize,
    ) -> Result<()> {
        let (resident, cold): (Vec<_>, Vec<_>) = (0..bins.len())
            .filter(|&id| !bins[id].is_empty())
            .partition(|&id| self.resident(b, id));
        stats.routes += bins.iter().map(Vec::len).sum::<usize>() as u64;
        stats.hits += resident.iter().map(|&i| bins[i].len()).sum::<usize>() as u64;
        let s = self.s;
        let (tx, rx) = std::sync::mpsc::channel();
        let mut cold = cold;
        let mut hinted = 0;
        if let Some(Prefetch { block, result: rx }) = self.hint.take() {
            if let Ok((id, slot, result)) = rx.into_inner().unwrap().recv() {
                if block == b && result.is_ok() && cold.contains(&id) {
                    cold.retain(|&x| x != id);
                    tx.send((id, slot, result)).unwrap();
                    hinted = 1;
                } else {
                    self.staging.push(slot);
                }
            }
        }
        let bytes = self
            .stride
            .checked_add(8 * 4096)
            .ok_or("Nano staging overflow")?;
        let limit = stream_limit(bytes);
        if limit == 0 {
            return Err("Nano expert exceeds stream budget".into());
        }
        let mut active = cold.len().min(limit - hinted);
        while self.staging.len() < active {
            self.staging
                .push(MmapMut::map_anon(bytes).map_err(|e| e.to_string())?);
        }
        #[cfg(target_os = "linux")]
        let (mut available, mut stream) = (self.io.ring.take(), None);
        #[cfg(target_os = "linux")]
        let depth = self.stream_qd;
        let readers = &self.io.readers;
        let sidecar = &self.sidecar;
        let mut misses = hinted;
        let mut submit = |id: usize, slot: MmapMut| {
            misses += 1;
            let task = StreamTask {
                id,
                job: Job::new(b * s.experts + id, &experts[id], sidecar.as_deref()),
                slot,
                shape: s,
                cache: sidecar.clone(),
                tx: tx.clone(),
            };
            #[cfg(target_os = "linux")]
            if depth > 0 && ring::eligible(&task.job) {
                // Keep all three readers available on unaligned checkpoints.
                if let Some(ring) = available.take() {
                    stream = Some(ring::Stream::start(ring, depth, readers.clone()));
                }
                if let Some(stream) = &stream {
                    stream.send(task);
                    return;
                }
            }
            readers.spawn_fifo(move || task.finish(false));
        };
        let mut cold = cold.into_iter();
        for id in cold.by_ref().take(active) {
            submit(id, self.staging.pop().unwrap());
        }
        active += hinted;
        let start = Instant::now();
        let mut status = Ok(());
        for id in resident {
            status = crate::graph::check_cancel(cancel);
            if status.is_err() {
                break;
            }
            let (up, down) = self.weights(b, id);
            stats.zeros += evaluate(id, up, down) as u64;
        }
        stats.expert += start.elapsed();
        while active != 0 {
            let wait = Instant::now();
            let (id, slot, result) = rx.recv().map_err(|e| e.to_string())?;
            active -= 1;
            let now = Instant::now();
            stats.wait += now - wait;
            if status.is_ok() {
                status = crate::graph::check_cancel(cancel);
            }
            match result {
                Err(e) => status = Err(e),
                Ok(end) if status.is_ok() => {
                    let io = end.clamp(wait, now) - wait;
                    stats.nvme_io += io;
                    stats.expert_pack += now - wait - io;
                    let (up, down) = slot[..self.stride].split_at(self.stride / 2);
                    stats.zeros += evaluate(id, up, down) as u64;
                    stats.expert += now.elapsed();
                    if let Some(next) = cold.next() {
                        submit(next, slot);
                        active += 1;
                        continue;
                    }
                }
                _ => {}
            }
            // Drain outstanding jobs even when one read failed.
            self.staging.push(slot);
        }
        stats.distinct_cold_experts += misses as u64;
        stats.prefill_misses += misses as u64;
        stats.misses += misses as u64;
        #[cfg(target_os = "linux")]
        {
            self.io.ring = stream.map_or(available, ring::Stream::finish);
        }
        status
    }
    pub fn submit(
        &mut self,
        b: usize,
        experts: &[Expert],
        ids: &[usize],
        stats: &mut crate::stats::Stats,
    ) -> Result<Option<Pending>> {
        if ids.len() > 80 {
            return Err("Nano route batch exceeds eight rows".into());
        }
        let start = b * self.s.experts;
        let part = self.partition(start);
        let limit = self.limits()[part];
        let slots = &mut self.slots[part];
        self.tick[part] += 1;
        let tick = self.tick[part];
        if tick.is_multiple_of(8192) {
            let (trunk, mtp) = self.count.split_at_mut(40 * self.s.experts);
            for v in if part == 0 { trunk } else { mtp } {
                *v /= 2
            }
        }
        stats.routes += ids.len() as u64;
        let mut missing = vec![];
        let mut cold = 0u128;
        for (rank, &id) in ids.iter().enumerate() {
            let k = start + id;
            self.count[k] = self.count[k].saturating_add(1);
            self.age[k] = tick;
            if slots.contains_key(&k) {
                stats.hits += 1
            } else {
                cold |= 1 << rank;
                if !missing.contains(&k) {
                    missing.push(k)
                }
            }
        }
        if missing.is_empty() {
            return Ok(None);
        }
        let misses = missing.len() as u64;
        stats.misses += misses;
        if b == 40 {
            stats.mtp_misses += misses;
        } else if stats.prefilling {
            stats.prefill_misses += misses;
        } else {
            stats.decode_misses += misses;
        }
        let available = limit - slots.len();
        if missing.len() > available {
            let mut victims: Vec<_> = slots
                .keys()
                .copied()
                .filter(|&k| self.age[k] != tick)
                .collect();
            let need = missing.len() - available;
            if need < victims.len() {
                victims.select_nth_unstable_by_key(need, |&k| (self.count[k], self.age[k], k));
            }
            for k in victims.into_iter().take(need) {
                self.free.push(slots.remove(&k).unwrap())
            }
        }
        if limit - slots.len() < missing.len() {
            return Err("batch exceeds cache".into());
        }
        let s = self.s;
        let (tx, rx) = std::sync::mpsc::channel();
        let count = missing.len();
        let sidecar = self.sidecar.clone();
        let mut jobs: Vec<_> = missing
            .into_iter()
            .map(|k| Job::new(k, &experts[k - start], sidecar.as_deref()))
            .collect();
        // Free slots cannot be consumed by hints until finish drains the batch.
        for (job, &slot) in jobs.iter_mut().zip(self.free.iter().rev()) {
            job.slot = self.images[slot].take();
        }
        #[cfg(target_os = "linux")]
        if self.io.ring.is_some() {
            use rayon::prelude::*;
            let reads = jobs
                .iter_mut()
                .map(|j| match &j.packed {
                    Some(span) => ring::Reads::packed(span.clone(), j.slot.take()),
                    None => ring::Reads::new(&j.expert),
                })
                .collect::<Option<Vec<_>>>();
            if let Some(flight) = reads.and_then(|reads| {
                // io-wq may inherit the submitting task's affinity even
                // when the ring was created on a pinned reader.
                let submit = || ring::Flight::submit(&mut self.io.ring, reads);
                if self.io.pinned_io {
                    self.io.readers.install(submit)
                } else {
                    submit()
                }
            }) {
                let (back, ring) = std::sync::mpsc::channel();
                self.io.readers.spawn_fifo(move || {
                    let (ring, reads) = match flight.wait() {
                        Some((ring, data)) => (Some(ring), data),
                        None => (None, None),
                    };
                    let end = Instant::now();
                    let buffers = reads
                        .map(|v| v.into_iter().map(Some).collect())
                        .unwrap_or_else(|| (0..count).map(|_| None).collect::<Vec<_>>());
                    jobs.into_par_iter().zip(buffers).for_each(|(job, buf)| {
                        let result = match buf {
                            Some(data) => job.finish_ring(s, sidecar.as_deref(), end, data),
                            None => job.load(s, sidecar.as_deref()),
                        };
                        let _ = tx.send(result);
                    });
                    // finish waits for the ring (or disconnect) after the last
                    // completion. Release the batch's lock owner first.
                    drop(sidecar);
                    if let Some(ring) = ring {
                        let _ = back.send(ring);
                    }
                });
                return Ok(Some(Pending {
                    cold,
                    rx,
                    count,
                    ring: Some(ring),
                }));
            }
        }
        for job in jobs {
            let send = tx.clone();
            let cache = sidecar.clone();
            self.io.readers.spawn_fifo(move || {
                let result = job.load(s, cache.as_deref());
                // The last completion permits immediate sidecar reopen.
                drop(cache);
                let _ = send.send(result);
            });
        }
        Ok(Some(Pending {
            cold,
            rx,
            count,
            #[cfg(target_os = "linux")]
            ring: None,
        }))
    }
    pub fn finish(&mut self, pending: Pending, stats: &mut crate::stats::Stats) -> Result<()> {
        // Drain even on errors so retries cannot accumulate background work.
        let mut result = Ok(());
        for _ in 0..pending.count {
            let wait = Instant::now();
            let completion = match pending.rx.recv() {
                Ok(pair) => pair,
                Err(e) => {
                    result = Err(e.to_string());
                    break;
                }
            };
            let image = match completion.result {
                Ok(bytes) => bytes,
                Err(e) => {
                    result = Err(e);
                    continue;
                }
            };
            // Attribute only exposed wall time, never add overlapping worker times.
            let io = completion.read_end.clamp(wait, Instant::now()) - wait;
            stats.nvme_io += io;
            let direct = matches!(image, Image::Slot(_));
            if let Err(e) = self.admit_image(completion.key, image) {
                result = Err(e);
            }
            let tail = wait.elapsed() - io;
            if direct {
                stats.pack_verify += tail
            } else {
                stats.expert_pack += tail
            }
        }
        #[cfg(target_os = "linux")]
        if let Some(rx) = pending.ring {
            self.io.ring = rx.recv().ok()
        }
        result
    }
    pub fn admit_image(&mut self, k: usize, image: Image) -> Result<()> {
        let part = self.partition(k);
        if self.slots[part].len() >= self.limits()[part] || self.slots[part].contains_key(&k) {
            return Ok(());
        }
        let slot = *self.free.last().unwrap();
        match image {
            Image::Converted(bytes) if self.sidecar.is_none() => {
                let off = self.base + slot * self.stride;
                self.arena.as_mut().unwrap()[off..][..self.stride].copy_from_slice(&bytes);
            }
            Image::Slot(mapping) => self.images[slot] = Some(mapping),
            Image::Converted(bytes) => {
                let mut mapping = MmapMut::map_anon(self.stride).map_err(|e| e.to_string())?;
                mapping.copy_from_slice(&bytes);
                self.images[slot] = Some(mapping);
            }
        }
        self.free.pop();
        self.slots[part].insert(k, slot);
        Ok(())
    }
    #[cfg(test)]
    pub fn admit_hint(&mut self, k: usize, bytes: &[u8]) {
        self.admit_image(k, Image::Converted(bytes.to_vec()))
            .unwrap();
    }
    #[cfg(test)]
    pub fn eval(&self, b: usize, id: usize, inputs: &[&mxfp4::Input<'_>]) -> (crate::Batch, usize) {
        let (up, down) = self.weights(b, id);
        mxfp4::expert(up, down, inputs, self.s)
    }
    pub fn shape(&self) -> Shape {
        self.s
    }
    pub fn weights(&self, b: usize, id: usize) -> (&[u8], &[u8]) {
        let k = b * self.s.experts + id;
        let slot = self.slots[self.partition(k)][&k];
        let off = self.base + slot * self.stride;
        let data = self.images[slot]
            .as_deref()
            .unwrap_or_else(|| &self.arena.as_ref().unwrap()[off..][..self.stride]);
        data.split_at(self.stride / 2)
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
    assert_eq!(cache.slots[0].len(), 80);
    assert!(cache.slots[0].keys().all(|&k| k >= 2));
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
    cache.arena.as_mut().unwrap()[start] = 1;
    cache.arena.as_mut().unwrap()[end - 1] = 2;
    cache.arena.as_mut().unwrap()[end] = 3;
    cache.shrink(80).unwrap();
    assert_eq!(cache.arena.as_mut().unwrap()[start], 0);
    assert_eq!(cache.arena.as_mut().unwrap()[end - 1], 0);
    assert_eq!(cache.arena.as_mut().unwrap()[end], 3);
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
    let available = if let Some(r) = cache.io.ring.take() {
        tx.send(r).unwrap();
        true
    } else {
        false
    };
    #[cfg(target_os = "linux")]
    drop(tx);
    let rx = std::sync::mpsc::channel().1;
    assert!(cache
        .finish(
            Pending {
                cold: 1,
                rx,
                count: 1,
                #[cfg(target_os = "linux")]
                ring: Some(ring)
            },
            &mut Default::default()
        )
        .is_err());
    #[cfg(target_os = "linux")]
    assert_eq!(cache.io.ring.is_some(), available);
}

#[test]
fn mtp_budget_tracks_arena_growth() {
    assert_eq!(MtpSlots::Auto.limits(5241), [5049, 192]);
    assert_eq!(MtpSlots::Auto.limits(32), [24, 8]);
    assert_eq!(MtpSlots::Fixed(512).limits(5241), [4729, 512]);
    assert_eq!(MtpSlots::Fixed(512).limits(80), [40, 40]);
    let shape = Shape {
        latent: 32,
        hidden: 32,
        ..crate::NANO
    };
    let mut cache = Cache::init(shape, 512, None, MtpSlots::Auto).unwrap();
    let data = vec![0; cache.stride];
    for k in 0..512 {
        cache.admit_hint(k, &data);
        cache.admit_hint(40 * shape.experts + k, &data);
    }
    assert_eq!(cache.slots.each_ref().map(HashMap::len), [480, 32]);
    cache.shrink(511).unwrap();
    assert_eq!(cache.slots.each_ref().map(HashMap::len), [480, 16]);
    for k in 480..495 {
        cache.admit_hint(k, &data);
    }
    assert!(cache.free.is_empty());
    cache.restore_capacity(512);
    assert_eq!(cache.slots.each_ref().map(HashMap::len), [480, 16]);
    assert_eq!(cache.free.len(), 16);
}

#[test]
fn stream_recycles_slots_without_lfu_admission() {
    let shape = Shape {
        latent: 32,
        hidden: 32,
        experts: 41,
        ..crate::NANO
    };
    let mut cache = Cache::new(shape, 80).unwrap();
    let file = tempfile::NamedTempFile::new().unwrap();
    let stride = cache.stride;
    let half = stride / 2;
    for i in 0..shape.experts {
        file.as_file()
            .write_all_at(&vec![i as u8; stride], (i * stride) as u64)
            .unwrap();
    }
    let src = Source::open(file.path()).unwrap();
    let experts: Vec<_> = (0..shape.experts)
        .map(|i| {
            Expert(std::array::from_fn(|j| {
                (
                    Span::new(&src, (i * stride + j * half) as u64, half).unwrap(),
                    None,
                )
            }))
        })
        .collect();
    for id in 0..80 {
        let key = if id == 0 { 0 } else { shape.experts + id };
        cache.admit_hint(key, &vec![0; stride]);
        cache.count[key] = 17;
    }
    let before = cache.profile();
    let bins = vec![vec![0, 1, 2]; shape.experts];
    let mut stats = crate::stats::Stats::default();
    let mut seen = vec![0; shape.experts];
    cache
        .stream(0, &experts, &bins, &mut stats, None, |id, up, _| {
            assert_eq!(up[0], id as u8);
            seen[id] += 1;
            0
        })
        .unwrap();
    assert_eq!(seen, vec![1; shape.experts]);
    assert_eq!(stats.distinct_cold_experts, 40);
    assert_eq!((stats.hits, stats.routes), (3, 123));
    assert_eq!(cache.staging.len(), STREAM_SLOTS);
    assert_eq!(cache.profile(), before);
    let cancelled = std::sync::atomic::AtomicBool::new(false);
    let result = cache.stream(
        0,
        &experts,
        &bins,
        &mut stats,
        Some(&cancelled),
        |_, _, _| {
            cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
            0
        },
    );
    assert!(result.unwrap_err().starts_with("[cancelled]"));
    assert_eq!(cache.staging.len(), STREAM_SLOTS);
    assert_eq!(cache.profile(), before);
    file.as_file().set_len(0).unwrap();
    assert!(cache
        .stream(0, &experts, &bins, &mut stats, None, |_, _, _| 0)
        .is_err());
    assert_eq!(cache.staging.len(), STREAM_SLOTS);
    assert_eq!(cache.profile(), before);
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn phase_readers_reuse_pinned_workers() {
    use rustix::thread::{sched_getaffinity, CpuSet};
    let allowed = sched_getaffinity(None).unwrap();
    let cpu = (0..CpuSet::MAX_CPU).find(|&i| allowed.is_set(i)).unwrap();
    let mask = crate::affinity::Mask::parse(&cpu.to_string()).unwrap();
    let mut cache = Cache::new(crate::NANO, 16).unwrap();
    cache.prefill_io = Some(Readers::new(Some(mask)).unwrap());
    let decode = cache.io.readers.clone();
    let prefill = cache.prefill_io.as_ref().unwrap().readers.clone();
    assert!(!Arc::ptr_eq(&decode, &prefill));
    for _ in 0..2 {
        cache.swap_readers();
        assert!(Arc::ptr_eq(&cache.io.readers, &prefill));
        cache.io.readers.broadcast(|_| {
            let current = sched_getaffinity(None).unwrap();
            assert!(current.is_set(cpu) && current.count() == 1);
        });
        cache.swap_readers();
        assert!(Arc::ptr_eq(&cache.io.readers, &decode));
    }
    assert_eq!(sched_getaffinity(None).unwrap(), allowed);
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn stream_direct_pack_matches_blocking_and_drains() {
    use crate::{
        descriptor::{Block, Ffn, Mixer},
        weights::{DenseQuantMode, Plan, Weights},
    };
    use std::sync::atomic::{AtomicBool, Ordering};
    let dir = tempfile::tempdir().unwrap();
    // Two full chunks and a 32 KiB tail. The empty checkpoint cannot
    // accidentally satisfy a corrupt or missing sidecar read.
    let shape = Shape {
        latent: 256,
        hidden: 2048,
        experts: 37,
        ..crate::NANO
    };
    let mut cache = Cache::new(shape, 2).unwrap();
    let raw = tempfile::NamedTempFile::new().unwrap();
    let src = Source::open(raw.path()).unwrap();
    let empty = Span::new(&src, 0, 0).unwrap();
    let experts = vec![Expert([(empty.clone(), None), (empty, None)]); shape.experts];
    let plan = Plan {
        #[cfg(feature = "npu-prefill")]
        hmx: None,
        fleet: false,
        checkpoint_fingerprint: [0; 32],
        fingerprint: [0; 32],
        blocks: (0..2)
            .map(|_| {
                (
                    Block {
                        mixer: Mixer::Gdp,
                        ffn: Ffn::Moe,
                    },
                    Weights {
                        experts: experts.clone(),
                        ..Default::default()
                    },
                )
            })
            .collect(),
        root: Default::default(),
        bytes: 0,
        dense: DenseQuantMode::Bf16,
    };
    let pack = Arc::new(PackCache::open(&dir.path().join("test.pack"), &plan, shape).unwrap());
    let mut bytes: Vec<u8> = (0..cache.stride).map(|i| (i ^ (i >> 13)) as u8).collect();
    for id in 0..=shape.experts {
        bytes[0] = id as u8;
        pack.store(id, &bytes).unwrap();
    }
    cache.sidecar = Some(pack.clone());
    let bins = vec![vec![0]; shape.experts];
    let before = cache.profile();
    let run = |cache: &mut Cache, qd, n| {
        cache.stream_qd = qd;
        let mut stats = crate::stats::Stats::default();
        let mut out = vec![Vec::new(); n];
        cache
            .stream(0, &experts, &bins[..n], &mut stats, None, |id, up, down| {
                assert!(out[id].is_empty());
                out[id].extend_from_slice(up);
                out[id].extend_from_slice(down);
                0
            })
            .unwrap();
        assert_eq!(stats.prefill_misses, n as u64);
        assert_eq!(cache.profile(), before);
        out
    };
    let direct = cache.io.ring.is_some() && pack.span(0).unwrap().src.direct.is_some();
    let baseline = run(&mut cache, 0, shape.experts);
    let initial = ring::COMPLETED.load(Ordering::Relaxed);
    for qd in [1, 32, 64] {
        assert_eq!(run(&mut cache, qd, 1), baseline[..1]);
        assert_eq!(run(&mut cache, qd, shape.experts), baseline);
    }
    if direct {
        assert!(ring::COMPLETED.load(Ordering::Relaxed) - initial >= 3 * (shape.experts + 1));
    } else {
        eprintln!("io_uring or direct I/O unavailable, tested fallback only");
    }
    cache.prefetch = true;
    cache.prefetch_hint(1, &experts);
    assert_eq!(cache.staging.len(), STREAM_SLOTS - 1);
    cache
        .stream(
            1,
            &experts,
            &bins[..1],
            &mut Default::default(),
            None,
            |_, up, _| {
                assert_eq!(up[0], shape.experts as u8);
                0
            },
        )
        .unwrap();
    let cancel = AtomicBool::new(false);
    let mut calls = 0;
    let result = cache.stream(
        0,
        &experts,
        &bins,
        &mut Default::default(),
        Some(&cancel),
        |_, _, _| {
            calls += 1;
            cancel.store(true, Ordering::Relaxed);
            0
        },
    );
    assert!(result.unwrap_err().starts_with("[cancelled]"));
    assert_eq!(calls, 1);
    assert_eq!(run(&mut cache, 32, shape.experts), baseline);
    pack.span(0).unwrap().src.file.set_len(0).unwrap();
    assert!(cache
        .stream(
            0,
            &experts,
            &bins,
            &mut Default::default(),
            None,
            |_, _, _| panic!("short read")
        )
        .is_err());
    assert_eq!(cache.staging.len(), STREAM_SLOTS);
    assert_eq!(cache.profile(), before);
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn stream_raw_spans_and_unaligned_fallback() {
    for (latent, hidden, offset) in [(256, 512, 0), (256, 512, 37), (32, 32, 1)] {
        let shape = Shape {
            latent,
            hidden,
            experts: 1,
            ..crate::NANO
        };
        let mut cache = Cache::new(shape, 1).unwrap();
        let file = tempfile::NamedTempFile::new().unwrap();
        let bytes: Vec<_> = (0..cache.stride).map(|i| (i ^ (i >> 8)) as u8).collect();
        file.as_file().write_all_at(&bytes, offset).unwrap();
        let src = Source::open(file.path()).unwrap();
        let span = Span::new(&src, offset, bytes.len()).unwrap();
        let half = bytes.len() / 2;
        let experts = [Expert([
            (span.part(0, half), None),
            (span.part(half, half), None),
        ])];
        let job = Job::new(0, &experts[0], None);
        assert_eq!(ring::eligible(&job), offset == 0 && src.direct.is_some());
        let mut read = |depth| {
            cache.stream_qd = depth;
            let mut data = Vec::new();
            cache
                .stream(
                    0,
                    &experts,
                    &[vec![0]],
                    &mut Default::default(),
                    None,
                    |_, up, down| {
                        data.extend_from_slice(up);
                        data.extend_from_slice(down);
                        0
                    },
                )
                .unwrap();
            data
        };
        let baseline = read(0);
        assert_eq!(baseline.len(), bytes.len());
        assert_eq!(read(32), baseline);
    }
}
