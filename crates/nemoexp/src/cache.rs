//! Single-owner LFU or segmented LRU. Reserve a whole batch before parallel reads, publish
//! each slot only after both matrices have arrived. No reader can observe a recycled slot.
use super::{mxfp4, Result, Shape};
use crate::pack_cache::PackCache;
use memmap2::MmapMut;
use std::borrow::Cow;
use std::time::Instant;
#[cfg(target_os = "linux")]
mod ring;
#[cfg(all(feature = "npu-prefill", target_os = "linux"))]
pub(crate) use ring::slab::Stream as SlabStream;
#[cfg(all(target_os = "linux", feature = "npu-prefill"))]
pub(crate) const SLAB_PAIR_BYTES: usize = ring::SIZE;

use std::{collections::HashMap, fs::File, os::unix::fs::FileExt, path::Path, sync::Arc};
// Cache hints are best effort. Only issue whole-file hints at bulk load
// boundaries or teardown, never once per routed expert.
pub(crate) fn discard_file_cache(file: &File) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: the borrowed descriptor remains open for this pointer-free call.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) };
    }
    #[cfg(not(target_os = "linux"))]
    let _ = file;
}

#[cfg(target_os = "linux")]
pub(crate) fn discard_shards<'a>(spans: impl Iterator<Item = &'a Span>) {
    use std::os::fd::AsRawFd;
    let mut seen = std::collections::HashSet::new();
    for span in spans {
        let file = &span.src.file;
        if seen.insert(file.as_raw_fd()) {
            discard_file_cache(file);
        }
    }
}

pub struct Source {
    pub file: File,
    direct: Option<File>,
    size: u64,
}
impl Drop for Source {
    fn drop(&mut self) {
        discard_file_cache(&self.file);
    }
}

impl Source {
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        Self::from_file(path, file)
    }
    pub(crate) fn has_direct(&self) -> bool {
        self.direct.is_some()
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
        // Publish freshly written checkpoint data before bypassing the page
        // cache. If the filesystem cannot establish that boundary, keep the
        // buffered descriptor. Never flush on the per-expert read path.
        let direct = direct.filter(|_| file.sync_data().is_ok());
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
    // Reading a sub-page tensor through O_DIRECT fetches at least a full
    // page and can race writeback of adjacent tensors on a fresh shard.
    fn direct(&self) -> Option<&File> {
        self.src.direct.as_ref().filter(|_| self.len >= 4096)
    }
    pub fn read(&self, cold: bool) -> Result<Vec<u8>> {
        if let (true, Some(f)) = (cold, self.direct()) {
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
        self.pack(s, true, |span| span.read(true).map(Cow::Owned))
    }
    pub(crate) fn raw(&self) -> Result<Vec<u8>> {
        self.pack(crate::NANO, false, |span| span.read(true).map(Cow::Owned))
    }
    fn pack<'a>(
        &self,
        s: Shape,
        interleave: bool,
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
            if i == 0 || !interleave {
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
pub(crate) enum Slot {
    Plain(MmapMut),
    #[cfg(target_os = "linux")]
    Fixed(ring::Lease),
}
impl std::ops::Deref for Slot {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Plain(m) => m,
            #[cfg(target_os = "linux")]
            Self::Fixed(l) => l,
        }
    }
}
impl std::ops::DerefMut for Slot {
    fn deref_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Plain(m) => m,
            #[cfg(target_os = "linux")]
            Self::Fixed(l) => l,
        }
    }
}

// Ownership moves with the mapping. Neither the kernel nor a background
// worker ever borrows a range of the live cache.
pub(crate) enum Image {
    Converted(Vec<u8>),
    Slot(Slot),
}
struct Job {
    key: usize,
    expert: Expert,
    packed: Option<Span>,
    slot: Option<Slot>,
}
struct Completion {
    key: usize,
    read_end: Instant,
    result: Result<Image>,
}
fn slot_map(len: usize) -> std::io::Result<MmapMut> {
    let map = MmapMut::map_anon(len)?;
    #[cfg(target_os = "linux")]
    let _ = map.advise(memmap2::Advice::HugePage);
    Ok(map)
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
                .unwrap_or_else(|| slot_map(span.len).map(Slot::Plain));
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
        let data = self
            .expert
            .pack(s, true, |_| Ok(Cow::Owned(it.next().unwrap())));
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
            .pack(s, true, |span| reads.get(span).map(Cow::Borrowed));
        self.converted(cache, end, data)
    }
}
/// One batch of packed experts owned by the existing registered issuer.
/// The receiver never lends DMA memory to the kernel. Dropping it on cancel
/// leaves outstanding buffers with the issuer until their CQEs arrive.
#[cfg(all(feature = "npu-prefill", target_os = "linux"))]
pub(crate) struct PackedBatch {
    keys: Vec<(usize, usize)>,
    replies: std::sync::mpsc::Receiver<ring::Reply>,
}

#[cfg(all(feature = "npu-prefill", target_os = "linux"))]
impl Cache {
    pub(crate) fn start_packed(
        &self,
        layer: usize,
        ids: impl Iterator<Item = usize>,
    ) -> Option<PackedBatch> {
        let reader = self.io.registered.as_ref()?;
        let cache = self.sidecar.as_deref()?;
        let mut keys = Vec::new();
        let mut reads = Vec::new();
        for id in ids.take(STREAM_SLOTS) {
            let key = layer * self.s.experts + id;
            if let Some(span) = cache.span(key).filter(|s| s.direct().is_some()) {
                keys.push((id, key));
                reads.push(ring::Reads::packed(span, None)?);
            }
        }
        if reads.is_empty() {
            return None;
        }
        Some(PackedBatch {
            keys,
            replies: reader.stream(reads)?,
        })
    }
}

#[cfg(all(feature = "npu-prefill", target_os = "linux"))]
impl PackedBatch {
    pub(crate) fn finish(self, cache: &PackCache) -> std::collections::HashMap<usize, Image> {
        let mut images = std::collections::HashMap::new();
        for (i, data) in self.replies.iter().take(self.keys.len()) {
            if let Some(data) = data {
                let (id, key) = self.keys[i];
                let slot = data.into_slot();
                if cache.valid(key, &slot) {
                    images.insert(id, Image::Slot(slot));
                }
            }
        }
        images
    }
}

pub fn load_hint(k: usize, expert: &Expert, s: Shape, cache: Option<&PackCache>) -> Result<Image> {
    Job::new(k, expert, cache).load(s, cache).result
}
#[cfg(target_os = "linux")]
pub(crate) fn load_with_ring(
    k: usize,
    expert: &Expert,
    s: Shape,
    cache: Option<&PackCache>,
    ring: &mut Option<io_uring::IoUring>,
) -> Result<Image> {
    let job = Job::new(k, expert, cache);
    if ring.is_some() {
        let reads = match &job.packed {
            Some(span) => ring::Reads::packed(span.clone(), None),
            None => ring::Reads::new(&job.expert),
        };
        if let Some(flight) = reads.and_then(|r| ring::Flight::submit(ring, vec![r])) {
            if let Some((returned, data)) = flight.wait() {
                *ring = Some(returned);
                if let Some(mut v) = data {
                    let end = Instant::now();
                    return job.finish_ring(s, cache, end, v.pop().unwrap()).result;
                }
            } else {
                *ring = None;
            }
        }
    }
    job.load(s, cache).result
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
    fn stage(&self, s: Shape, cache: Option<&PackCache>, slot: &mut [u8]) -> Result<Instant> {
        let stride = s.latent * s.hidden / 32 * 34;
        if let (Some(span), Some(cache)) = (&self.packed, cache) {
            if span.read_into(slot).is_ok() {
                let end = Instant::now();
                if cache.valid(self.key, &slot[..stride]) {
                    return Ok(end);
                }
            }
        }
        let mut ranges = Vec::with_capacity(4);
        let mut offset = 0;
        for (codes, scale) in &self.expert.0 {
            for span in std::iter::once(codes).chain(scale) {
                let range = span.read_into(&mut slot[offset..])?;
                ranges.push(offset + range.start..offset + range.end);
                offset += range.end.next_multiple_of(4096);
            }
        }
        let end = Instant::now();
        let mut ranges = ranges.into_iter();
        let bytes = self.expert.pack(s, true, |_| {
            Ok(Cow::Borrowed(&slot[ranges.next().unwrap()]))
        })?;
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
    pub(crate) fn read_into(&self, dst: &mut [u8]) -> Result<std::ops::Range<usize>> {
        let skip = (self.off % 4096) as usize;
        let end = skip.checked_add(self.len).ok_or("Nano span overflow")?;
        let padded = end
            .checked_next_multiple_of(4096)
            .ok_or("Nano staging overflow")?;
        let dst = dst.get_mut(..padded).ok_or("Nano staging overflow")?;
        if !self.direct().is_some_and(|f| {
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

pub(crate) const STREAM_SLOTS: usize = 16;
// io-wq can retain the submitting thread's affinity. Keep the ring
// and its submitters together for the entire lifetime of each phase.
pub(crate) struct Readers {
    #[cfg(target_os = "linux")]
    ring: Option<io_uring::IoUring>,
    #[cfg(target_os = "linux")]
    registered: Option<ring::RegisteredReader>,
    #[cfg(target_os = "linux")]
    pinned_io: bool,
    pub readers: Arc<rayon::ThreadPool>,
}
impl Readers {
    fn new(#[cfg(target_os = "linux")] io_mask: Option<crate::affinity::Mask>) -> Result<Self> {
        let readers = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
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
            registered: None,
            #[cfg(target_os = "linux")]
            pinned_io: io_mask.is_some(),
            readers: Arc::new(readers),
        })
    }
}

// A server ring borrows budget from retired MXFP4 slots. Separate mappings
// also work with the packed MXFP4 reader, whose slots are not contiguous.
// Drop the store (including its Metal registration) before the mapped pages.
struct FastRing {
    store: crate::stq::Store,
    mapping: Option<MmapMut>,
}
// A registration belongs to one physical slot. It must drop before a
// standalone mapping, or before the enclosing arena for in-place images.
#[derive(Default)]
struct ResidentSlot {
    #[cfg(target_os = "macos")]
    registration: crate::metal::Registration,
    mapping: Option<Slot>,
}

impl ResidentSlot {
    fn take(&mut self) -> Option<Slot> {
        // In-place writes keep the same address and are serialized with GPU reads.
        self.mapping.as_ref()?;
        std::mem::take(self).mapping
    }
    fn replace(&mut self, mapping: Slot) {
        *self = Self {
            #[cfg(target_os = "macos")]
            registration: Default::default(),
            mapping: Some(mapping),
        };
    }
}

// Protect the most frequent quarter of eligible trunk entries. Select
// victims by recency in the remainder. The caller has already excluded
// current routes and any rows still needed by an overlapping verification.
fn select_victims(keys: &mut [usize], need: usize, counts: &[u32], ages: &[u64], quarter: bool) {
    if need >= keys.len() {
        return;
    }
    let frequency = |&k: &usize| (counts[k], ages[k], k);
    let protected = keys.len() / 4;
    if quarter && protected > 0 {
        let split = (keys.len() - protected).max(need);
        keys.select_nth_unstable_by_key(split, frequency);
        if need < split {
            keys[..split].select_nth_unstable_by_key(need, |&k| (ages[k], k));
        }
    } else {
        keys.select_nth_unstable_by_key(need, frequency);
    }
}

#[test]
fn frequent_quarter_survives_scan() {
    let counts = [12, 1, 5, 1, 1, 1, 1, 10];
    let ages = [1, 8, 3, 4, 5, 6, 7, 2];
    for (quarter, expected) in [(false, 3), (true, 2)] {
        let mut keys = [7, 0, 2, 3, 6, 4, 5, 1];
        select_victims(&mut keys, 1, &counts, &ages, quarter);
        assert_eq!(keys[0], expected);
        select_victims(&mut keys, 7, &counts, &ages, quarter);
        assert_eq!(keys[7], 0);
    }
}

#[derive(Default)]
struct OracleGate {
    submitted: u64,
    hits: u64,
    pause: u8,
}
impl OracleGate {
    fn begin(&mut self, submitted: u64, hits: u64) {
        self.pause = self.pause.saturating_sub(1);
        if submitted < self.submitted || hits < self.hits {
            *self = Self::default();
        }
        let window = submitted - self.submitted;
        if window >= 32 {
            self.pause = if hits - self.hits < window.div_ceil(2) {
                8
            } else {
                0
            };
            self.submitted = submitted;
            self.hits = hits;
        }
    }
}

#[test]
fn oracle_gate_recovers_after_a_bad_window() {
    let mut gate = OracleGate::default();
    gate.begin(32, 15);
    assert_eq!(gate.pause, 8);
    for _ in 0..8 {
        gate.begin(32, 15);
    }
    assert_eq!(gate.pause, 0);
    gate.begin(64, 31);
    assert_eq!(gate.pause, 0);
}

pub struct Cache {
    #[cfg(target_os = "macos")]
    metal_spectral: crate::metal::spectral::Spectral,
    oracle_gate: Option<OracleGate>,
    quarter: bool,
    #[cfg(test)]
    pub(crate) completion_order: Option<bool>,
    zip: crate::oxmx4z::Tier,
    pub(crate) sigma: f32,
    pub(crate) route_prefetch: bool,
    pub(crate) spectral: crate::spectral_w1::Spectral,
    slru: Option<crate::slru_pool::SlruExpertPool>,
    norms: HashMap<usize, Vec<f32>>,
    pub(crate) attn_prefetch: crate::engine::overlap::Mode,
    pub(crate) oracle: Option<Box<crate::oracle::OracleRuntime>>,
    pub(crate) trunk_experts: usize,
    fast_ring: Option<Box<FastRing>>,
    pub(crate) stq: Option<Box<crate::stq::Store>>,
    pub decode: crate::mxfp4::DecodeScratch,
    staging: std::sync::Mutex<Vec<MmapMut>>,
    pub io: Readers,
    prefill_io: Option<Readers>,
    // Field drop order joins the advisory worker before unmapping the arena.
    #[cfg(target_os = "linux")]
    collapse: Option<sched::thp::Worker>,
    images: Vec<ResidentSlot>,
    arena: Option<MmapMut>,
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
        #[cfg(feature = "npu-prefill")]
        let slab = plan
            .and_then(|p| p.hmx.as_ref())
            .and_then(|h| h.mxfp4_experts.as_ref());
        #[cfg(feature = "npu-prefill")]
        if std::env::var("OXE_NEMO_EARLY_SLAB_IO").as_deref() == Ok("1") {
            if slab.is_none() {
                eprintln!("OXE_NEMO_EARLY_SLAB_IO=1 unavailable: missing MXFP4 HMX pools");
            } else if sidecar.is_none() {
                eprintln!("OXE_NEMO_EARLY_SLAB_IO=1 unavailable: missing pack sidecar");
            }
        }
        let stride = s.latent * s.hidden / 32 * 34;
        #[cfg(target_os = "linux")]
        let (io, prefill_io) = {
            let mut io = io;
            let mut prefill_io = prefill_io;
            if stride == ring::SIZE
                && matches!(
                    std::env::var("OXE_NEMO_REGISTERED_IO").as_deref(),
                    Err(std::env::VarError::NotPresent) | Ok("auto" | "1")
                )
            {
                let mut budget = if crate::prefill_batch() > 8 {
                    STREAM_SLOTS / 2
                } else {
                    0
                };
                // The plan owns the slab ring before phase readers are created.
                // Share only the remaining quota across both phase issuers.
                #[cfg(feature = "npu-prefill")]
                if let Some(slab) = slab {
                    budget = budget.min(ring::memlock_slots().saturating_sub(slab.fixed_slots()));
                }
                let mut enable = |r: &mut Readers| {
                    // Inherit the phase reader's affinity, including explicit CPU masks.
                    if let Some(reader) = r.readers.install(|| ring::RegisteredReader::new(budget))
                    {
                        budget -= reader.slots;
                        r.registered = Some(reader);
                        r.ring = None;
                    }
                };
                enable(&mut io);
                if let Some(other) = &mut prefill_io {
                    enable(other)
                }
            }
            (io, prefill_io)
        };
        // With a sidecar, individual mappings move between the arena and
        // asynchronous readers. Never reserve a second full-size arena.
        let zip = plan.is_some() && std::env::var("OXE_NEMO_MXFP4_ZIP").as_deref() == Ok("1");
        let hot = zip.then(|| {
            std::env::var("OXE_NEMO_MXFP4_HOT_UNPACKED_SLOTS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1024)
        });
        let sigma = std::env::var("OXE_NEMO_W1_SIGMA_PRUNE")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| plan.is_some() && s.latent.is_multiple_of(64) && v.is_finite() && *v > 0.)
            .unwrap_or(0.);
        let (arena, base) = if sidecar.is_some() || zip {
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
            #[cfg(test)]
            completion_order: None,
            #[cfg(target_os = "macos")]
            metal_spectral: crate::metal::spectral::Spectral::load(plan, s),
            oracle_gate: (std::env::var("OXE_NEMO_ORACLE_GATE").as_deref() == Ok("1"))
                .then(OracleGate::default),
            quarter: std::env::var("OXE_NEMO_PROTECT_QUARTER").as_deref() == Ok("1"),
            zip: crate::oxmx4z::Tier {
                hot,
                ..Default::default()
            },
            sigma,
            route_prefetch: std::env::var("OXE_NEMO_ROUTE_PREFETCH").as_deref() == Ok("1"),
            spectral: crate::spectral_w1::Spectral::load(plan, s),
            slru: crate::slru_pool::SlruExpertPool::configured()?,
            norms: Default::default(),
            io,
            prefill_io,
            attn_prefetch: crate::engine::overlap::Mode::Off,
            oracle: None,
            trunk_experts: 0,
            fast_ring: None,
            stq: None,
            decode: crate::mxfp4::DecodeScratch::new(s),
            staging: Default::default(),
            #[cfg(target_os = "linux")]
            collapse: None,
            arena,
            images: (0..capacity).map(|_| ResidentSlot::default()).collect(),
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
    pub(crate) fn fast_ring_attached(&self) -> bool {
        self.fast_ring.is_some()
    }
    pub(crate) fn attach_stq(&mut self, store: crate::stq::Store) {
        self.fast_ring = Some(Box::new(FastRing {
            store,
            mapping: None,
        }));
    }
    fn ring_slots(&self) -> usize {
        self.fast_ring
            .as_ref()
            .and_then(|r| r.mapping.as_ref())
            .map_or(0, |m| m.len().div_ceil(crate::engine::SLOT as usize))
    }
    pub(crate) fn release_ring(&mut self) {
        let capacity = self.capacity();
        if let Some(ring) = &mut self.fast_ring {
            if ring.mapping.is_some() {
                ring.store.resize(0);
                ring.mapping = None;
                self.restore_capacity(capacity);
            }
        }
    }
    pub(crate) fn fast_stats(&self) -> Option<String> {
        let ring = self.fast_ring.as_ref()?;
        Some(
            ring.store
                .stats(ring.mapping.as_ref().map_or(0, |m| m.len())),
        )
    }
    fn fast_ring(&mut self) -> Result<(&mut crate::stq::Store, &mut [u8])> {
        let ring = self
            .fast_ring
            .as_ref()
            .ok_or("Nano STQ sidecar not attached")?;
        if ring.mapping.is_none() {
            // Keep the minimum MXFP4 working set for strict prompt prefill.
            let slot = crate::engine::SLOT as usize;
            let slots = self
                .capacity
                .saturating_sub(80)
                .min(ring.store.payload_bytes().div_ceil(slot));
            if slots == 0 {
                return Err("insufficient Nano STQ expert headroom".into());
            }
            let mapping = slot_map(slots.checked_mul(slot).ok_or("STQ arena overflow")?)
                .map_err(|e| e.to_string())?;
            #[cfg(target_os = "linux")]
            let _ = mapping.advise(memmap2::Advice::HugePage);
            self.shrink(self.capacity - slots)?;
            self.fast_ring.as_mut().unwrap().mapping = Some(mapping);
        }
        let ring = self.fast_ring.as_mut().unwrap();
        let arena = ring.mapping.as_deref_mut().unwrap();
        if ring.store.is_vq() {
            ring.store.preload_if_full(arena)?;
        }
        Ok((&mut ring.store, arena))
    }
    fn stq_exceeds_budget(&self) -> bool {
        if let Some(store) = &self.stq {
            store.payload_bytes() > self.capacity * self.stride
        } else {
            self.fast_ring.as_ref().is_some_and(|ring| {
                let bytes = ring.mapping.as_ref().map_or_else(
                    || self.capacity.saturating_sub(80) * crate::engine::SLOT as usize,
                    |m| m.len(),
                );
                ring.store.payload_bytes() > bytes
            })
        }
    }
    pub(crate) fn early_route(&self, stq: bool, streak: u8) -> bool {
        use crate::engine::overlap::Mode;
        if stq && !cfg!(target_os = "linux") {
            return false;
        }
        match self.attn_prefetch {
            Mode::Off => false,
            Mode::On => true,
            Mode::Auto if streak >= 16 => false,
            Mode::Auto if !stq => self.limits()[0] < self.trunk_experts,
            Mode::Auto => self.stq_exceeds_budget(),
        }
    }
    pub(crate) fn disable_oracle(&mut self) {
        self.oracle = None;
    }
    pub(crate) fn configure_oracle_with_ready(
        &mut self,
        mode: crate::engine::overlap::Mode,
        horizon: usize,
        blocks: &[(crate::descriptor::Block, crate::weights::Weights)],
        max_ready: usize,
    ) -> Result<()> {
        if mode == crate::engine::overlap::Mode::Off {
            self.oracle = None;
            return Ok(());
        }
        let moe_blocks: Vec<usize> = blocks
            .iter()
            .enumerate()
            .take(40)
            .filter(|(_, (_, w))| w.expert_count() != 0)
            .map(|(b, _)| b)
            .collect();
        let with_worker = self.stq.is_none() && max_ready > 0;
        #[cfg(target_os = "linux")]
        let io_mask = if with_worker {
            crate::affinity::Mask::io()?
        } else {
            None
        };
        let rt = crate::oracle::OracleRuntime::new(
            mode,
            horizon,
            self.s,
            &moe_blocks,
            self.sidecar.clone(),
            max_ready,
            with_worker,
            #[cfg(target_os = "linux")]
            io_mask,
        )?;
        self.oracle = Some(Box::new(rt));
        Ok(())
    }
    pub(crate) fn oracle_enabled(&self) -> bool {
        self.oracle.is_some()
    }
    pub(crate) fn oracle_peek_evicted(&self) -> u64 {
        self.oracle
            .as_ref()
            .and_then(|rt| rt.worker.as_ref())
            .map_or(0, |w| w.peek_evicted_unused())
    }
    pub(crate) fn oracle_sync_stats(&self, stats: &mut crate::stats::Stats) {
        if let Some(worker) = self.oracle.as_ref().and_then(|rt| rt.worker.as_ref()) {
            stats.oracle_evicted_unused += worker.take_evicted_unused();
        }
    }
    fn oracle_should_predict(
        mode: crate::engine::overlap::Mode,
        stq: bool,
        streak: u8,
        trunk_limit: usize,
        trunk_experts: usize,
        stq_exceeds: bool,
    ) -> bool {
        use crate::engine::overlap::Mode;
        if stq && !cfg!(target_os = "linux") {
            return false;
        }
        match mode {
            Mode::Off => false,
            Mode::On => true,
            Mode::Auto if streak >= crate::oracle::AUTO_PAUSE_STREAK => false,
            Mode::Auto if !stq => trunk_limit < trunk_experts,
            Mode::Auto => stq_exceeds,
        }
    }
    pub(crate) fn oracle_begin_step(
        &mut self,
        tokens: &[u32],
        blocks: &[(crate::descriptor::Block, crate::weights::Weights)],
        stats: &mut crate::stats::Stats,
    ) {
        if self.oracle.is_none() || stats.prefilling {
            return;
        }
        let stq = self.stq.is_some() || stats.fast_stq;
        let trunk_limit = self.limits()[0];
        let trunk_experts = self.trunk_experts;
        let stq_exceeds = stq && self.stq_exceeds_budget();
        let n_experts = self.s.experts;
        let Some(rt) = self.oracle.as_mut() else {
            return;
        };
        let predict = Self::oracle_should_predict(
            rt.mode,
            stq,
            stats.oracle_hit_streak,
            trunk_limit,
            trunk_experts,
            stq_exceeds,
        );
        if stq {
            let store = self
                .stq
                .as_deref()
                .or_else(|| self.fast_ring.as_ref().map(|r| &r.store));
            let Some(store) = store else { return };
            let n = if predict {
                rt.fill_predictions_begin(tokens, |b, id| store.is_resident(b, id))
            } else {
                rt.oracle.begin_step(tokens, |_, _| true, &mut []);
                0
            };
            for pred in &rt.preds[..n] {
                let b = pred.block as usize;
                let id = pred.expert as usize;
                if store.advise(b, &[id]) == 1 {
                    let (added, evicted) = rt.oracle.record_stq_advised(b, id);
                    if added {
                        stats.oracle_enqueued += 1;
                    }
                    stats.oracle_evicted_unused += evicted;
                }
            }
        } else {
            let slots = &self.slots[0];
            let zip_records = &self.zip.records;
            if let Some(gate) = self.oracle_gate.as_mut() {
                gate.begin(stats.oracle_enqueued, stats.oracle_hits);
            }
            // Gated operation learns from the token history but issues
            // reads only after seeing the actual upstream router.
            let n = if predict && self.oracle_gate.is_none() {
                rt.fill_predictions_begin(tokens, |b, id| {
                    let k = b * n_experts + id;
                    slots.contains_key(&k) || zip_records.contains_key(&k)
                })
            } else {
                rt.oracle.begin_step(tokens, |_, _| true, &mut []);
                0
            };
            if let Some(worker) = &rt.worker {
                let jobs = rt.preds[..n].iter().filter_map(|pred| {
                    let b = pred.block as usize;
                    let id = pred.expert as usize;
                    let expert = blocks.get(b)?.1.experts.get(id)?;
                    Some(crate::oracle::PrefetchJob {
                        key: b * n_experts + id,
                        expert: expert.clone(),
                    })
                });
                stats.oracle_enqueued += worker.enqueue(jobs);
                stats.oracle_evicted_unused += worker.take_evicted_unused();
            }
        }
    }
    pub(crate) fn oracle_after_route(
        &mut self,
        b: usize,
        ids: &[usize],
        blocks: &[(crate::descriptor::Block, crate::weights::Weights)],
        stats: &mut crate::stats::Stats,
    ) {
        if self.oracle.is_none() || b >= 40 || stats.prefilling {
            return;
        }
        let stq = self.stq.is_some() || stats.fast_stq;
        let trunk_limit = self.limits()[0];
        let trunk_experts = self.trunk_experts;
        let stq_exceeds = stq && self.stq_exceeds_budget();
        let n_experts = self.s.experts;
        let Some(rt) = self.oracle.as_mut() else {
            return;
        };
        let predict = Self::oracle_should_predict(
            rt.mode,
            stq,
            stats.oracle_hit_streak,
            trunk_limit,
            trunk_experts,
            stq_exceeds,
        );
        if stq {
            stats.oracle_hits += rt.oracle.claim_stq_hits(b, ids);
            let store = self
                .stq
                .as_deref()
                .or_else(|| self.fast_ring.as_ref().map(|r| &r.store));
            let Some(store) = store else { return };
            let n = if predict {
                rt.fill_predictions_after_route(b, ids, |lb, id| store.is_resident(lb, id))
            } else {
                rt.oracle.observe_and_predict(b, ids, |_, _| true, &mut []);
                0
            };
            for pred in &rt.preds[..n] {
                let lb = pred.block as usize;
                let id = pred.expert as usize;
                if store.advise(lb, &[id]) == 1 {
                    let (added, evicted) = rt.oracle.record_stq_advised(lb, id);
                    if added {
                        stats.oracle_enqueued += 1;
                    }
                    stats.oracle_evicted_unused += evicted;
                }
            }
        } else {
            let slots = &self.slots[0];
            let zip_records = &self.zip.records;
            let n = if predict && self.oracle_gate.as_ref().is_none_or(|g| g.pause == 0) {
                rt.fill_predictions_after_route(b, ids, |lb, id| {
                    let k = lb * n_experts + id;
                    slots.contains_key(&k) || zip_records.contains_key(&k)
                })
            } else {
                rt.oracle.observe_and_predict(b, ids, |_, _| true, &mut []);
                0
            };
            if let Some(worker) = &rt.worker {
                // Predictions are emitted in MoE order. Skip intervening
                // dense layers, never issue beyond the next router.
                let next = blocks
                    .iter()
                    .enumerate()
                    .skip(b + 1)
                    .find(|(_, (_, w))| !w.experts.is_empty())
                    .map(|(i, _)| i);
                let gated = self.oracle_gate.is_some();
                let jobs = rt.preds[..n]
                    .iter()
                    .filter(|pred| {
                        !gated || (Some(pred.block as usize) == next && pred.score >= 0.5)
                    })
                    .take(if gated { 2 } else { n })
                    .filter_map(|pred| {
                        let lb = pred.block as usize;
                        let id = pred.expert as usize;
                        let expert = blocks.get(lb)?.1.experts.get(id)?;
                        Some(crate::oracle::PrefetchJob {
                            key: lb * n_experts + id,
                            expert: expert.clone(),
                        })
                    });
                stats.oracle_enqueued += worker.enqueue(jobs);
                stats.oracle_evicted_unused += worker.take_evicted_unused();
            }
        }
    }

    pub(crate) fn advise_stq(&self, block: usize, ids: &[usize]) -> u64 {
        self.stq
            .as_deref()
            .or_else(|| self.fast_ring.as_ref().map(|r| &r.store))
            .map_or(0, |store| store.advise(block, ids))
    }

    #[cfg(all(test, target_os = "linux", feature = "testkit"))]
    pub(crate) fn stq_has_direct(&self) -> bool {
        self.stq
            .as_deref()
            .or_else(|| self.fast_ring.as_ref().map(|r| &r.store))
            .is_some_and(crate::stq::Store::has_direct)
    }

    pub(crate) fn stq_ring(&mut self) -> (&mut crate::stq::Store, &mut [u8]) {
        let arena = &mut self.arena.as_mut().unwrap()[self.base..][..self.capacity * self.stride];
        (self.stq.as_deref_mut().unwrap(), arena)
    }
    pub(crate) fn stq_resident(&self, fast: bool, b: usize, id: usize) -> bool {
        let store = if fast {
            self.fast_ring.as_ref().map(|r| &r.store)
        } else {
            self.stq.as_deref()
        };
        store.is_some_and(|s| s.is_resident(b, id))
    }

    // Match stq_sum's store selection without allocating or warming a ring.
    pub(crate) fn stq_draft_resident(&self, fast: bool, id: usize) -> bool {
        let store = if fast {
            self.fast_ring.as_ref().map(|r| &r.store)
        } else {
            self.stq.as_deref()
        };
        store.is_some_and(|s| s.draft_resident(id))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stq_sum(
        &mut self,
        b: usize,
        ids: &[usize],
        weights: &[f32],
        latent: &[crate::Row],
        reuse: bool,
        stats: &mut crate::stats::Stats,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<crate::Batch> {
        let mut sum = if reuse {
            self.decode.reset_sum(latent.len());
            std::mem::take(&mut self.decode.sum)
        } else {
            vec![vec![0.; self.s.latent]; latent.len()]
        };
        let start = Instant::now();
        let (store, arena) = if stats.fast_stq {
            self.fast_ring()?
        } else {
            self.stq_ring()
        };
        #[cfg(any(test, feature = "testkit"))]
        let padded;
        #[cfg(any(test, feature = "testkit"))]
        let latent = if latent.first().is_some_and(|x| x.len() < crate::NANO.latent) {
            // Miniature trunks use 32-wide latents. Exercise the unmodified
            // production kernels and retain their first 32 output channels.
            padded = latent
                .iter()
                .cloned()
                .map(|mut x| {
                    x.resize(crate::NANO.latent, 0.);
                    x
                })
                .collect::<Vec<_>>();
            padded.as_slice()
        } else {
            latent
        };
        if let Err(err) = store.run(arena, b, ids, weights, latent, &mut sum, stats, cancel) {
            if reuse {
                self.decode.sum = sum;
            }
            return Err(err);
        }
        stats.expert += start.elapsed();
        Ok(sum)
    }
    pub fn limits(&self) -> [usize; 2] {
        if let Some(store) = &self.stq {
            return [store.capacity(self.capacity * self.stride), 0];
        }
        self.raw_limits(self.capacity)
    }
    fn raw_limits(&self, total: usize) -> [usize; 2] {
        let [trunk, mtp] = self.policy.limits(total);
        // Reserve norm storage even if every raw trunk slot fills. Leave
        // enough staging space for a complete submit wave.
        let reserve = if self.sigma > 0. {
            (trunk * self.s.hidden * 4).div_ceil(self.stride)
        } else {
            (trunk * self.spectral.charge()).div_ceil(self.stride)
        };
        let raw = trunk
            .saturating_sub(reserve)
            .min(self.zip.hot.unwrap_or(usize::MAX).max(80));
        [raw.max(10.min(trunk)), mtp]
    }
    fn cold_budget(&self, total: usize) -> usize {
        if self.zip.hot.is_none() {
            return 0;
        }
        let [raw, mtp] = self.raw_limits(total);
        let norms = if self.sigma > 0. {
            raw * self.s.hidden * 4
        } else {
            raw * self.spectral.charge()
        };
        // Two slots cover the encoder scratch and one outgoing record.
        ((total - raw - mtp).saturating_sub(2) * self.stride).saturating_sub(norms)
    }
    pub(crate) fn tail_norms(&self, b: usize, id: usize) -> &[f32] {
        &self.norms[&(b * self.s.experts + id)]
    }
    pub(crate) fn zip_stats(&self) -> String {
        if self.zip.hot.is_none() {
            return String::new();
        }
        let n = self.zip.records.len();
        let raw = n * self.stride;
        let bytes = self.zip.records.values().map(|r| r.len()).sum::<usize>();
        let hits = self.zip.hits.load(std::sync::atomic::Ordering::Relaxed);
        format!(" oxmx4z_compressed_slots={n} oxmx4z_raw_bytes={raw} oxmx4z_compressed_bytes={bytes} oxmx4z_decode_hits={hits}")
    }
    pub(crate) fn hint_limits(&self) -> [usize; 2] {
        let [raw, mtp] = self.limits();
        // A two-bit minimum code bounds the number of candidate records.
        [raw + 2 * self.cold_budget(self.capacity) / self.stride, mtp]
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
        ids.extend(self.zip.records.keys().copied());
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
                self.count[*k] = *count;
                let part = self.partition(*k);
                self.age[*k] = age[part];
                age[part] -= 1;
                self.admit_image(*k, bytes)?;
            }
        }
        #[cfg(target_os = "linux")]
        {
            discard_shards(
                jobs.iter()
                    .flat_map(|(_, _, e)| e.0.iter())
                    .flat_map(|(data, scale)| std::iter::once(data).chain(scale)),
            );
            if let Some(pack) = &self.sidecar {
                pack.discard_cache();
            }
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub(crate) fn collapse_preloaded(&mut self) {
        let Some(arena) = &self.arena else { return };
        if self.collapse.is_some() || self.sidecar.is_some() || self.stq.is_some() {
            return;
        }
        // Admissions initially fill slots in order. Stop at the first hole
        // even if a prior resize left live slots beyond it.
        let slots = self
            .free
            .iter()
            .chain(&self.retired)
            .copied()
            .min()
            .unwrap_or(self.capacity);
        let len = slots * self.stride;
        if sched::thp::enabled(len) {
            let addr = arena.as_ptr().addr() + self.base;
            self.collapse = sched::thp::Worker::start("nemo", move |pass| {
                // SAFETY: the worker is joined before shrink or arena drop.
                unsafe { pass.collapse(addr as *mut u8, len) };
            });
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity + self.ring_slots()
    }
    /// Return the coldest pages to the OS before committing more KV.
    /// Called under the shared cache lock, between complete batches.
    pub fn shrink(&mut self, target: usize) -> Result<()> {
        if target < 80 {
            return Err("insufficient Nano expert headroom".into());
        }
        if target >= self.capacity() {
            return Ok(());
        }
        if let Some(worker) = self.oracle.as_ref().and_then(|rt| rt.worker.as_ref()) {
            worker.clear();
        }
        #[cfg(target_os = "linux")]
        drop(self.collapse.take());
        // KV/session growth takes priority. The next fast forward can
        // reborrow the smaller budget after admission.
        self.release_ring();
        if let Some(store) = &mut self.stq {
            // STQ owns a contiguous prefix, independent of the MXFP4 free
            // list. Discard the entire excluded suffix in one syscall.
            let arena = self.arena.as_mut().unwrap();
            let offset = self.base + target * self.stride;
            let len = (self.capacity - target) * self.stride;
            // SAFETY: the STQ arena is an exclusive anonymous mapping.
            // Nano slots are 51 x 64 KiB, aligned to whole pages. No
            // readers survive a batch and clear invalidates all offsets.
            unsafe {
                arena.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, offset, len)
            }
            .map_err(|e| e.to_string())?;
            store.resize(target * self.stride);
            // STQ never consumes slots. Keep both stacks ordered so that
            // restore_capacity always reactivates the next prefix slot.
            self.free.sort_unstable();
            self.retired.extend(self.free.drain(target..).rev());
            self.capacity = target;
            return Ok(());
        }
        self.trim(target);
        while self.capacity > target {
            let slot = self.free.pop().unwrap();
            self.images[slot] = ResidentSlot::default();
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
        self.zip
            .trim(self.cold_budget(target), &self.count, &self.age);
        let limits = self.raw_limits(target);
        if let Some(pool) = &mut self.slru {
            pool.resize(limits[0]);
        }
        for (part, (slots, limit)) in self.slots.iter_mut().zip(limits).enumerate() {
            if slots.len() > limit {
                let mut cold: Vec<_> = slots.keys().copied().collect();
                if let Some(pool) = self.slru.as_ref().filter(|_| part == 0) {
                    cold.sort_unstable_by_key(|&k| pool.rank(k, self.age[k]));
                } else {
                    cold.sort_unstable_by_key(|&k| (self.count[k], self.age[k], k));
                }
                for k in cold.into_iter().take(slots.len() - limit) {
                    let slot = slots.remove(&k).unwrap();
                    if let Some(pool) = &mut self.slru {
                        pool.remove(k);
                    }
                    self.spectral.remove(k);
                    #[cfg(target_os = "macos")]
                    self.metal_spectral
                        .remove((k / self.s.experts, k % self.s.experts));
                    self.norms.remove(&k);
                    self.images[slot] = ResidentSlot::default();
                    self.free.push(slot);
                }
            }
        }
    }
    // MemAvailable already excludes the written part of the anonymous
    // mapping, even when a resize invalidated every logical record.
    pub fn uncommitted_bytes(&self) -> u64 {
        match &self.stq {
            Some(store) => store.uncommitted(self.capacity * self.stride),
            None => {
                let future = self
                    .fast_ring
                    .as_ref()
                    .and_then(|r| r.mapping.as_ref().map(|m| r.store.uncommitted(m.len())))
                    .unwrap_or(0);
                (self.free.len() * self.stride - self.zip.bytes) as u64 + future
            }
        }
    }
    pub fn unused_bytes(&self) -> u64 {
        if let Some(store) = &self.stq {
            return store.unused(self.capacity * self.stride);
        }
        let unused = self
            .fast_ring
            .as_ref()
            .and_then(|r| r.mapping.as_ref().map(|m| r.store.unused(m.len())))
            .unwrap_or(0);
        (self.free.len() * self.stride - self.zip.bytes) as u64 + unused
    }
    pub fn restore_capacity(&mut self, target: usize) {
        let target = target.saturating_sub(self.ring_slots());
        // Ring offsets are modulo the live arena length.
        if self.capacity < target && !self.retired.is_empty() {
            if let Some(store) = &mut self.stq {
                store.resize(self.capacity * self.stride);
            }
        }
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
    #[cfg(test)]
    pub(crate) fn resident_count(&self) -> usize {
        self.slots[0].len() + self.slots[1].len()
    }
    #[cfg(test)]
    pub(crate) fn touched(&self, b: usize) -> bool {
        (b * self.s.experts..(b + 1) * self.s.experts).any(|k| {
            self.count[k] != 0 || self.age[k] != 0 || self.slots[self.partition(k)].contains_key(&k)
        })
    }
    pub fn resident(&self, b: usize, id: usize) -> bool {
        let k = b * self.s.experts + id;
        self.slots[self.partition(k)].contains_key(&k)
    }
    // Each nonempty bin owns exactly one job or references one resident.
    // Slots travel with jobs, never enter LFU, and return in completion order.
    fn stream_budget(&self) -> usize {
        let budget = STREAM_SLOTS;
        #[cfg(target_os = "linux")]
        let budget = budget.saturating_sub(
            std::iter::once(&self.io)
                .chain(&self.prefill_io)
                .filter_map(|r| r.registered.as_ref())
                .map(|r| r.slots)
                .sum::<usize>(),
        );
        budget
    }
    fn stage_route(
        &self,
        b: usize,
        id: usize,
        experts: &[Expert],
        mut slot: MmapMut,
        tx: std::sync::mpsc::SyncSender<crate::route_prefetch::Lease>,
    ) {
        let cache = self.sidecar.clone();
        let s = self.s;
        let job = Job::new(b * s.experts + id, &experts[id], cache.as_deref());
        self.io.readers.spawn_fifo(move || {
            let result = job.stage(s, cache.as_deref(), &mut slot);
            drop(cache);
            let _ = tx.send(crate::route_prefetch::Lease { id, slot, result });
        });
    }
    pub fn route_ahead(
        &self,
        b: usize,
        experts: &[Expert],
        ids: &[usize],
        queue: &mut crate::route_prefetch::Queue,
    ) -> Result<()> {
        let mut staging = self.staging.lock().map_err(|_| "Nano staging poisoned")?;
        queue.plan(
            ids,
            self.stream_budget(),
            |id| self.resident(b, id) || self.zip.records.contains_key(&(b * self.s.experts + id)),
            |id, tx| {
                let slot = match staging.pop() {
                    Some(slot) => slot,
                    None => MmapMut::map_anon(self.stride + 8 * 4096).map_err(|e| e.to_string())?,
                };
                self.stage_route(b, id, experts, slot, tx);
                Ok(())
            },
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn stream(
        &self,
        b: usize,
        experts: &[Expert],
        ends: &[u16],
        stats: &mut crate::stats::Stats,
        cancel: Option<&std::sync::atomic::AtomicBool>,
        mut queue: crate::route_prefetch::Queue,
        evaluate: impl Fn(usize, &[u8], &[u8]) -> usize + Sync,
    ) -> Result<()> {
        let (resident, mut cold): (Vec<_>, Vec<_>) = (0..ends.len() - 1)
            .filter(|&id| ends[id] != ends[id + 1])
            .partition(|&id| {
                self.resident(b, id) || self.zip.records.contains_key(&(b * self.s.experts + id))
            });
        stats.routes += u64::from(ends[ends.len() - 1]);
        stats.hits += resident
            .iter()
            .map(|&i| u64::from(ends[i + 1] - ends[i]))
            .sum::<u64>();

        use std::sync::Mutex;
        crate::graph::check_cancel(cancel)?;
        let budget = self.stream_budget();
        let tx = queue.tx.clone();
        let submit = |id, slot| self.stage_route(b, id, experts, slot, tx.clone());
        let zipped = resident.iter().any(|&id| !self.resident(b, id));
        let active = cold.len().min(budget - usize::from(zipped));
        let parallel = active > 1
            && rayon::current_num_threads() > 1
            && cold
                .iter()
                .all(|&id| usize::from(ends[id + 1] - ends[id]) <= mxfp4::GROUP);
        let mut staging = self.staging.lock().map_err(|_| "Nano staging poisoned")?;
        let total = cold.len();
        let issued = queue.pending();
        if issued > active || !queue.matches(&cold) {
            return Err("prefetch route mismatch".into());
        }
        while staging.len() + issued < active + usize::from(zipped) {
            staging.push(MmapMut::map_anon(self.stride + 8 * 4096).map_err(|e| e.to_string())?);
        }
        stats.route_prefetched += queue.start(&mut cold) as u64;
        let mut cold = cold.into_iter();
        for id in cold.by_ref().take(active - issued) {
            submit(id, staging.pop().unwrap());
        }
        let start = Instant::now();
        let mut status = Ok(());
        for id in resident {
            status = crate::graph::check_cancel(cancel);
            if status.is_err() {
                break;
            }
            let (up, down) = if let Some(rec) = self.zip.records.get(&(b * self.s.experts + id)) {
                let dst = &mut staging.last_mut().unwrap()[..self.stride];
                rec.decode(dst);
                self.zip
                    .hits
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                dst.split_at(self.stride / 2)
            } else {
                self.weights(b, id)
            };
            stats.zeros += evaluate(id, up, down) as u64;
        }
        stats.expert += start.elapsed();
        let stride = self.stride;
        let rx = Mutex::new(&mut queue.rx);
        let pending = Mutex::new((cold, status));
        // Each consumer retires exactly its share of the initial slots.
        // A refill keeps its credit live. Even inline Rayon execution can
        // always receive a completion, including during cancellation.
        let consume = |mut credits: usize| {
            let mut free = Vec::with_capacity(credits);
            let mut timing = crate::stats::Stats::default();
            let start = Instant::now();
            while credits != 0 {
                let wait = Instant::now();
                let crate::route_prefetch::Lease { id, slot, result } =
                    rx.lock().unwrap().recv().unwrap();
                let now = Instant::now();
                timing.wait += now - wait;
                let run = {
                    let mut state = pending.lock().unwrap();
                    if state.1.is_ok() {
                        state.1 = result.and_then(|end| {
                            let io = end.clamp(wait, now) - wait;
                            timing.nvme_io += io;
                            timing.expert_pack += now - wait - io;
                            crate::graph::check_cancel(cancel)
                        });
                    }
                    state.1.is_ok()
                };
                if run {
                    let (up, down) = slot[..stride].split_at(stride / 2);
                    timing.zeros += evaluate(id, up, down) as u64;
                    let mut state = pending.lock().unwrap();
                    if state.1.is_ok() {
                        state.1 = crate::graph::check_cancel(cancel);
                        if state.1.is_ok() {
                            if let Some(next) = state.0.next() {
                                submit(next, slot);
                                continue;
                            }
                        }
                    }
                }
                free.push(slot);
                credits -= 1;
            }
            timing.expert = start.elapsed() - timing.wait;
            (free, timing)
        };
        let start = Instant::now();
        let ((free, mut timing), (other, second)) = if parallel {
            rayon::join(|| consume(active - active / 2), || consume(active / 2))
        } else {
            (
                consume(active),
                (Vec::new(), crate::stats::Stats::default()),
            )
        };
        staging.extend(free);
        staging.extend(other);
        stats.zeros += timing.zeros + second.zeros;
        // Count wall time once, using the longer consumer for wait attribution.
        if second.expert + second.wait > timing.expert + timing.wait {
            timing = second;
        }
        stats.wait += timing.wait;
        stats.nvme_io += timing.nvme_io;
        stats.expert_pack += timing.expert_pack;
        stats.expert += start.elapsed() - timing.wait;
        let (cold, status) = pending.into_inner().unwrap();
        let submitted = (total - cold.len()) as u64;
        stats.distinct_cold_experts += submitted;
        stats.prefill_misses += submitted;
        stats.misses += submitted;
        status
    }
    fn next_tick(&mut self, part: usize) -> u64 {
        self.tick[part] += 1;
        let tick = self.tick[part];
        let period = if part == 0 && self.slru.is_some() {
            1024
        } else {
            8192
        };
        if tick.is_multiple_of(period) {
            let (trunk, mtp) = self.count.split_at_mut(40 * self.s.experts);
            for v in if part == 0 { trunk } else { mtp } {
                *v /= 2
            }
        }
        tick
    }

    // Wide verification pins these ranks during the first cold submission.
    // Account for these hits once. Only the remaining ranks go to submit.
    pub fn resident_ranks(
        &mut self,
        b: usize,
        ids: &[usize],
        stats: &mut crate::stats::Stats,
    ) -> Vec<usize> {
        let start = b * self.s.experts;
        let part = self.partition(start);
        let tick = self.next_tick(part);
        let limit = self.limits()[part];
        let mut order = Vec::with_capacity(ids.len());
        for (rank, &id) in ids.iter().enumerate() {
            let k = start + id;
            if self.slots[part].contains_key(&k) {
                self.count[k] = self.count[k].saturating_add(1);
                self.age[k] = tick;
                if let Some(pool) = self.slru.as_mut().filter(|_| part == 0) {
                    pool.hit(k, tick, limit);
                }
                order.push(rank);
            }
        }
        stats.routes += order.len() as u64;
        stats.hits += order.len() as u64;
        order
    }

    pub fn submit(
        &mut self,
        b: usize,
        experts: &[Expert],
        ids: &[usize],
        stats: &mut crate::stats::Stats,
    ) -> Result<Option<Pending>> {
        self.submit_protected(b, experts, ids, &[], stats)
    }

    pub fn repeat_route(
        &mut self,
        b: usize,
        id: usize,
        extra: usize,
        stats: &mut crate::stats::Stats,
    ) {
        let k = b * self.s.experts + id;
        self.count[k] = self.count[k].saturating_add(extra as u32);
        stats.routes += extra as u64;
        if self.resident(b, id) {
            stats.hits += extra as u64;
        }
    }

    pub fn submit_protected(
        &mut self,
        b: usize,
        experts: &[Expert],
        ids: &[usize],
        protected: &[usize],
        stats: &mut crate::stats::Stats,
    ) -> Result<Option<Pending>> {
        if ids.len() > 80 {
            return Err("Nano route batch exceeds eight rows".into());
        }
        let start = b * self.s.experts;
        let part = self.partition(start);
        let limit = self.limits()[part];
        let budget = if part == 0 {
            self.cold_budget(self.capacity)
        } else {
            0
        };
        let tick = self.next_tick(part);
        let slots = &mut self.slots[part];
        stats.routes += ids.len() as u64;
        let mut missing = vec![];
        let mut cold = 0u128;
        for (rank, &id) in ids.iter().enumerate() {
            let k = start + id;
            self.count[k] = self.count[k].saturating_add(1);
            self.age[k] = tick;
            if slots.contains_key(&k) {
                if let Some(pool) = self.slru.as_mut().filter(|_| part == 0) {
                    pool.hit(k, tick, limit);
                }
                stats.hits += 1
            } else {
                cold |= 1 << rank;
                if !missing.contains(&k) {
                    missing.push(k)
                }
            }
        }
        if missing.is_empty() {
            if part == 0 && !stats.prefilling {
                stats.oracle_hit_streak = stats.oracle_hit_streak.saturating_add(1);
            }
            return Ok(None);
        }
        if part == 0 && !stats.prefilling {
            stats.oracle_hit_streak = 0;
        }
        // Pin cold hits across victim selection. Promotions complete before
        // the overlap scheduler can evaluate the resident mask.
        let mut promoted = Vec::new();
        if budget > 0 {
            missing.retain(|&k| {
                if let Some(r) = self.zip.remove(k) {
                    promoted.push((k, r));
                    false
                } else {
                    true
                }
            });
        }
        let mut pinned = promoted.iter().map(|(_, r)| r.charge()).sum::<usize>();
        let needed = missing.len() + promoted.len();
        let mut decoded = Vec::with_capacity(promoted.len());
        let available = limit - slots.len();
        if needed > available {
            let mut victims: Vec<_> = slots
                .keys()
                .copied()
                .filter(|&k| {
                    self.age[k] != tick
                        && (k / self.s.experts != b || !protected.contains(&(k - start)))
                })
                .collect();
            let need = needed - available;
            if let Some(pool) = self.slru.as_ref().filter(|_| part == 0) {
                if need < victims.len() {
                    victims.select_nth_unstable_by_key(need, |&k| pool.rank(k, self.age[k]));
                }
            } else {
                select_victims(
                    &mut victims,
                    need,
                    &self.count,
                    &self.age,
                    self.quarter && part == 0 && !stats.prefilling,
                );
            }
            for k in victims.into_iter().take(need) {
                let slot = slots.remove(&k).unwrap();
                if let Some(pool) = &mut self.slru {
                    pool.remove(k);
                }
                self.spectral.remove(k);
                #[cfg(target_os = "macos")]
                self.metal_spectral
                    .remove((k / self.s.experts, k % self.s.experts));
                self.norms.remove(&k);
                self.free.push(slot);
                if budget > 0 {
                    let mut image = self.images[slot].take().unwrap();
                    // Exchange one pair at a time. Reuse the victim mapping
                    // and release its replacement's cold credit immediately.
                    let next = promoted.pop();
                    if let Some((_, record)) = &next {
                        pinned -= record.charge();
                    }
                    self.zip
                        .insert(k, &image, budget - pinned, &self.count, &self.age)?;
                    if let Some((key, record)) = next {
                        record.decode(&mut image);
                        decoded.push((key, image));
                    }
                }
            }
        }
        if limit - self.slots[part].len() < needed {
            return Err("batch exceeds cache".into());
        }
        if !promoted.is_empty() || !decoded.is_empty() {
            for (k, r) in promoted {
                let mut map = slot_map(self.stride).map_err(|e| e.to_string())?;
                r.decode(&mut map);
                decoded.push((k, Slot::Plain(map)));
            }
            for (k, image) in decoded {
                self.admit_image(k, Image::Slot(image))?;
                self.zip
                    .hits
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            for (i, &id) in ids.iter().enumerate() {
                if cold & (1 << i) != 0 && self.slots[part].contains_key(&(start + id)) {
                    cold &= !(1 << i);
                    stats.hits += 1;
                }
            }
            if missing.is_empty() {
                return Ok(None);
            }
        }
        if part == 0
            && !stats.prefilling
            && self.oracle.as_ref().is_some_and(|r| r.worker.is_some())
        {
            let mut remaining = Vec::with_capacity(missing.len());
            for k in missing {
                let held = self
                    .oracle
                    .as_ref()
                    .and_then(|r| r.worker.as_ref())
                    .and_then(|worker| worker.take_or_wait(k));
                if let Some(held) = held {
                    held.consume(|image| self.admit_image(k, image))?;
                    for (rank, &id) in ids.iter().enumerate() {
                        if start + id == k {
                            cold &= !(1u128 << rank);
                            stats.hits += 1;
                        }
                    }
                    stats.oracle_hits += 1;
                } else {
                    remaining.push(k);
                }
            }
            if let Some(worker) = self.oracle.as_ref().and_then(|r| r.worker.as_ref()) {
                stats.oracle_evicted_unused += worker.take_evicted_unused();
            }
            missing = remaining;
            if missing.is_empty() {
                return Ok(None);
            }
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
        if self.io.ring.is_some() || self.io.registered.is_some() {
            let reads = jobs
                .iter_mut()
                .map(|j| match &j.packed {
                    Some(span) => ring::Reads::packed(span.clone(), j.slot.take()),
                    None => ring::Reads::new(&j.expert),
                })
                .collect::<Option<Vec<_>>>();
            if let Some(flight) = reads.and_then(|reads| {
                if let Some(reader) = &self.io.registered {
                    return reader.stream(reads).map(ring::Batch::Registered);
                }
                // io-wq may inherit the submitting task's affinity even
                // when the ring was created on a pinned reader.
                let submit = || {
                    ring::Flight::submit(&mut self.io.ring, reads)
                        .map(Box::new)
                        .map(ring::Batch::Ordinary)
                };
                if self.io.pinned_io {
                    self.io.readers.install(submit)
                } else {
                    submit()
                }
            }) {
                let (back, ring) = std::sync::mpsc::channel();
                self.io.readers.spawn_fifo(move || {
                    let mut flight = flight;
                    let mut jobs: Vec<_> = jobs.into_iter().map(Some).collect();
                    rayon::scope_fifo(|scope| {
                        let dispatch = |job: Job, buf| {
                            let end = Instant::now();
                            let sidecar = sidecar.as_deref();
                            let tx = &tx;
                            let finish = move || {
                                let result = match buf {
                                    Some(data) => job.finish_ring(s, sidecar, end, data),
                                    None => job.load(s, sidecar),
                                };
                                let _ = tx.send(result);
                            };
                            if rayon::current_num_threads() == 1 {
                                finish();
                            } else {
                                scope.spawn_fifo(move |_| finish());
                            }
                        };
                        while let Some((i, data)) = flight.wait_one() {
                            dispatch(jobs[i].take().unwrap(), data);
                        }
                        // A failed issuer never hands back outstanding DMA buffers.
                        for job in jobs.into_iter().flatten() {
                            dispatch(job, None);
                        }
                    });
                    let ring = flight.release();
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
    #[cfg(test)]
    pub fn finish(&mut self, pending: Pending, stats: &mut crate::stats::Stats) -> Result<()> {
        self.finish_each(pending, stats, |_, _, _| {})
    }
    pub fn finish_each(
        &mut self,
        pending: Pending,
        stats: &mut crate::stats::Stats,
        mut ready: impl FnMut(&mut Self, usize, &mut crate::stats::Stats),
    ) -> Result<()> {
        #[cfg(test)]
        let pending = if let Some(reverse) = self.completion_order {
            let mut all: Vec<_> = pending.rx.iter().take(pending.count).collect();
            all.sort_by_key(|c| c.key);
            if reverse {
                all.reverse();
            }
            let (tx, rx) = std::sync::mpsc::channel();
            for done in all {
                tx.send(done).unwrap();
            }
            Pending { rx, ..pending }
        } else {
            pending
        };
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
            let elapsed = wait.elapsed();
            stats.wait += elapsed;
            let tail = elapsed - io;
            if direct {
                stats.pack_verify += tail
            } else {
                stats.expert_pack += tail
            }
            if result.is_ok() {
                ready(self, completion.key % self.s.experts, stats);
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
        if self.slots[part].contains_key(&k) {
            return Ok(());
        }
        if self.slots[part].len() >= self.limits()[part] {
            if part == 0 && self.zip.hot.is_some() {
                let bytes: &[u8] = match &image {
                    Image::Converted(v) => v,
                    Image::Slot(m) => m,
                };
                self.zip.insert(
                    k,
                    bytes,
                    self.cold_budget(self.capacity),
                    &self.count,
                    &self.age,
                )?;
            }
            return Ok(());
        }
        let slot = *self.free.last().unwrap();
        match image {
            Image::Converted(bytes) if self.arena.is_some() => {
                let off = self.base + slot * self.stride;
                self.arena.as_mut().unwrap()[off..][..self.stride].copy_from_slice(&bytes);
            }
            Image::Slot(mapping) => self.images[slot].replace(mapping),
            Image::Converted(bytes) => {
                let mut mapping = slot_map(self.stride).map_err(|e| e.to_string())?;
                mapping.copy_from_slice(&bytes);
                self.images[slot].replace(Slot::Plain(mapping));
            }
        }
        self.zip.remove(k);
        self.free.pop();
        if let Some(pool) = self.slru.as_mut() {
            pool.remove(k);
        }
        self.slots[part].insert(k, slot);
        self.spectral.admit(k);
        if self.sigma > 0. && part == 0 && k < 40 * self.s.experts {
            let up = self.weights(k / self.s.experts, k % self.s.experts).0;
            self.norms.insert(k, mxfp4::tail_norms(up, self.s.latent));
        }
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
    #[cfg(target_os = "macos")]
    pub(crate) fn metal_ready(&self, b: usize, ids: &[usize]) -> bool {
        ids.iter().all(|&id| {
            self.resident(b, id)
                || self
                    .zip
                    .records
                    .get(&(b * self.s.experts + id))
                    .is_some_and(|r| r.indexed().is_some())
        })
    }
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn metal_experts(
        &mut self,
        spectral: bool,
        b: usize,
        (ids, weights): (&[usize], &[f32]),
        latent: &[crate::Row],
        mut resident_stats: Option<&mut crate::stats::Stats>,
        overlap: Option<&mut dyn FnMut(&mut crate::stats::Stats)>,
        shared: Option<(&crate::metal::stage::Projection<'_>, &mut crate::Batch)>,
    ) -> Option<crate::Batch> {
        use crate::metal::Expert;
        let base = b * self.s.experts;
        let images = ids
            .iter()
            .map(|&id| {
                if self.resident(b, id) {
                    let key = base + id;
                    let slot = self.slots[self.partition(key)][&key];
                    Some(Expert::Resident(
                        self.image(b, id),
                        &self.images[slot].registration,
                    ))
                } else {
                    self.zip.records.get(&(base + id)).map(Expert::Zip)
                }
            })
            .collect::<Option<Vec<_>>>()?;
        let screen = if spectral && latent.len() == 1 {
            self.metal_spectral.prepare(b, ids, &images, &latent[0])
        } else {
            None
        };
        let layer = crate::metal::Layer {
            experts: &images,
            weights,
            x: latent,
            h: self.s.hidden,
        };
        let result = if let Some(work) = overlap {
            let stats = resident_stats.as_deref_mut()?;
            crate::metal::single(layer, Some(&mut || work(stats)), None, screen.as_ref())?
        } else {
            crate::metal::single(layer, None, shared, screen.as_ref())?
        };
        let Some(stats) = resident_stats else {
            return Some(result);
        };
        let part = self.partition(base);
        let tick = self.next_tick(part);
        let limit = self.limits()[part];
        for &id in ids {
            let k = base + id;
            self.count[k] = self.count[k].saturating_add(1);
            self.age[k] = tick;
            if part == 0 {
                if let Some(pool) = self.slru.as_mut() {
                    pool.hit(k, tick, limit);
                }
            }
        }
        stats.routes += ids.len() as u64;
        stats.hits += ids.len() as u64;
        Some(result)
    }

    pub fn weights(&self, b: usize, id: usize) -> (&[u8], &[u8]) {
        self.image(b, id).split_at(self.stride / 2)
    }
    fn image(&self, b: usize, id: usize) -> &[u8] {
        let k = b * self.s.experts + id;
        let slot = self.slots[self.partition(k)][&k];
        let off = self.base + slot * self.stride;
        self.images[slot]
            .mapping
            .as_deref()
            .unwrap_or_else(|| &self.arena.as_ref().unwrap()[off..][..self.stride])
    }
}

#[test]
fn slru_pool_scan_and_pinned_victim() {
    let shape = Shape {
        latent: 32,
        hidden: 32,
        ..crate::NANO
    };
    let mut cache = Cache::new(shape, 80).unwrap();
    cache.slru = Some(crate::slru_pool::SlruExpertPool::new(80));
    let image = vec![1; cache.stride];
    for k in 0..80 {
        cache.admit_hint(k, &image);
    }
    let mut stats = crate::stats::Stats::default();
    let hot: Vec<_> = (0..64).collect();
    assert!(cache.submit(0, &[], &hot, &mut stats).unwrap().is_none());
    stats.prefilling = true;
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().write_all_at(&image, 0).unwrap();
    let src = Source::open(file.path()).unwrap();
    let experts: Vec<_> = (0..shape.experts)
        .map(|_| {
            Expert(std::array::from_fn(|j| {
                (
                    Span::new(&src, (j * cache.stride / 2) as u64, cache.stride / 2).unwrap(),
                    None,
                )
            }))
        })
        .collect();
    // Pin the oldest probationary slot as if a consumer still owned it.
    for first in (80..230).step_by(15) {
        let scan: Vec<_> = (first..first + 15).collect();
        let reads = cache
            .submit_protected(0, &experts, &scan, &[64], &mut stats)
            .unwrap()
            .unwrap();
        assert!((0..65).all(|k| cache.resident(0, k)));
        cache.finish(reads, &mut stats).unwrap();
        assert_eq!(cache.slots[0].len(), 80);
        assert!(cache.free.is_empty());
        assert_eq!(
            cache.slots[0]
                .values()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            80
        );
    }
    cache.count[0] = 9;
    cache.tick[0] = 1023;
    cache.next_tick(0);
    assert_eq!(cache.count[0], 4);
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
fn collapse_only_after_admission_and_join_before_shrink() {
    let mut cache = Cache::new(crate::NANO, 81).unwrap();
    cache.collapse_preloaded();
    assert!(cache.collapse.is_none());
    cache
        .admit_image(0, Image::Converted(vec![42; cache.stride]))
        .unwrap();
    cache.collapse_preloaded();
    assert_eq!(cache.collapse.is_some(), sched::thp::enabled(cache.stride));
    cache.shrink(80).unwrap();
    assert!(cache.collapse.is_none());
    assert_eq!(cache.arena.as_ref().unwrap()[cache.base], 42);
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
        let mut bytes = vec![0; stride];
        for (row, block) in bytes.as_chunks_mut::<17>().0.iter_mut().enumerate() {
            block[0] = 118 + (i % 9) as u8;
            block[1..].fill(0x11 * (1 + (i + row) % 7) as u8);
        }
        file.as_file()
            .write_all_at(&bytes, (i * stride) as u64)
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
    let bins: Vec<_> = (0..=shape.experts).map(|i| 3 * i as u16).collect();
    let input = mxfp4::Input::new(&[0.5; 32], true);
    let bits = |up: &[u8], down: &[u8]| {
        mxfp4::expert(up, down, &[&input; 3], shape)
            .0
            .into_iter()
            .flatten()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    let expected: Vec<_> = experts
        .iter()
        .map(|expert| {
            let bytes = expert.load(shape).unwrap();
            bits(&bytes[..half], &bytes[half..])
        })
        .collect();
    let compare = |cache: &mut Cache| {
        let mut stats = crate::stats::Stats::default();
        let seen = std::sync::Mutex::new(vec![0; shape.experts]);
        let mut queue = Default::default();
        cache
            .route_ahead(0, &experts, &[0, 0, 1, 2, 3, 4, 5, 6, 7, 8], &mut queue)
            .unwrap();
        cache
            .stream(
                0,
                &experts,
                &bins,
                &mut stats,
                None,
                queue,
                |id, up, down| {
                    assert_eq!(bits(up, down), expected[id], "expert {id}");
                    seen.lock().unwrap()[id] += 1;
                    0
                },
            )
            .unwrap();
        assert_eq!(seen.into_inner().unwrap(), vec![1; shape.experts]);
        stats
    };
    assert_eq!(compare(&mut cache).distinct_cold_experts, 41);
    // Stall the first consumer until the second finishes a replacement
    // outside the initial window. A serial receiver would time out.
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| {
            use std::sync::atomic::{AtomicBool, Ordering};
            let first = AtomicBool::new(true);
            let (tx, rx) = std::sync::mpsc::channel();
            let rx = std::sync::Mutex::new(rx);
            cache
                .stream(
                    0,
                    &experts,
                    &bins,
                    &mut Default::default(),
                    None,
                    Default::default(),
                    |id, _, _| {
                        if first.swap(false, Ordering::Relaxed) {
                            rx.lock()
                                .unwrap()
                                .recv_timeout(std::time::Duration::from_secs(5))
                                .unwrap();
                        } else if id >= STREAM_SLOTS {
                            tx.send(()).unwrap();
                        }
                        0
                    },
                )
                .unwrap();
        });
    let image = experts[0].load(shape).unwrap();
    for id in 0..80 {
        let key = if id == 0 { 0 } else { shape.experts + id };
        cache.admit_hint(key, &image);
        cache.count[key] = 17;
    }
    let before = cache.profile();
    let mut stats = compare(&mut cache);
    assert_eq!(stats.distinct_cold_experts, 40);
    assert_eq!((stats.hits, stats.routes), (3, 123));
    assert_eq!(cache.staging.get_mut().unwrap().len(), STREAM_SLOTS);
    assert_eq!(cache.profile(), before);
    let cancelled = std::sync::atomic::AtomicBool::new(false);
    let result = cache.stream(
        0,
        &experts,
        &bins,
        &mut stats,
        Some(&cancelled),
        Default::default(),
        |id, _, _| {
            if id > STREAM_SLOTS {
                cancelled.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            0
        },
    );
    assert!(result.unwrap_err().starts_with("[cancelled]"));
    assert_eq!(cache.staging.get_mut().unwrap().len(), STREAM_SLOTS);
    assert_eq!(cache.profile(), before);
    file.as_file().set_len((stride * 24) as u64).unwrap();
    assert!(cache
        .stream(
            0,
            &experts,
            &bins,
            &mut stats,
            None,
            Default::default(),
            |_, _, _| 0
        )
        .is_err());
    assert_eq!(cache.staging.get_mut().unwrap().len(), STREAM_SLOTS);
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
fn stq_shrink_discards_only_the_ring_suffix() {
    let mut cache = Cache::new(crate::NANO, 100).unwrap();
    cache.stq = Some(Box::new(crate::stq::Store::test_ring()));
    let stride = cache.stride;
    let start = cache.base;
    let end = start + 100 * stride;
    for target in [100, 80, 93, 85, 100, 80] {
        let old = cache.capacity;
        if target < old {
            cache.shrink(target).unwrap();
            let arena = &cache.arena.as_ref().unwrap()[start..end];
            assert!(arena[..target * stride].iter().all(|&v| v == 1));
            assert!(arena[target * stride..].iter().all(|&v| v == 0));
        } else {
            cache.restore_capacity(target);
        }
        assert_eq!(cache.capacity, target);
        assert_eq!(cache.unused_bytes(), (target * stride) as u64);
        assert_eq!(cache.free.len(), target);
        let mut free = cache.free.clone();
        free.sort_unstable();
        assert!(free.into_iter().eq(0..target));
        assert!(cache.retired.iter().copied().eq((target..100).rev()));
        let (store, arena) = cache.stq_ring();
        assert_eq!(arena.len(), target * stride);
        store.fill_test_ring(arena);
        assert_eq!(cache.unused_bytes(), 0);
        let arena = &cache.arena.as_ref().unwrap()[start..end];
        assert!(arena[..target * stride].iter().all(|&v| v == 1));
        assert!(arena[target * stride..].iter().all(|&v| v == 0));
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn stq_resize_counts_only_unwritten_pages() {
    let mut cache = Cache::new(crate::NANO, 100).unwrap();
    cache.stq = Some(Box::new(crate::stq::Store::test_ring()));
    let stride = cache.stride as u64;
    assert_eq!(cache.uncommitted_bytes(), 100 * stride);
    let (store, arena) = cache.stq_ring();
    store.fill_test_ring(arena);
    for (capacity, unwritten) in [(80, 0), (93, 13), (85, 5), (100, 20), (80, 0)] {
        cache.shrink(capacity).unwrap();
        cache.restore_capacity(capacity);
        assert_eq!(cache.limits(), [capacity * 2, 0]);
        assert_eq!(cache.uncommitted_bytes(), unwritten * stride);
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn server_stq_budget_returns_to_mxfp4_on_growth_and_strict_switch() {
    let mut cache = Cache::new(crate::NANO, 86).unwrap();
    let stride = cache.stride as u64;
    cache.attach_stq(crate::stq::Store::test_ring_with_count(12));
    assert_eq!(cache.ring_slots(), 0);
    for capacity in [86, 83] {
        cache.shrink(capacity).unwrap();
        assert_eq!(cache.uncommitted_bytes(), capacity as u64 * stride);
        let (store, ring) = cache.fast_ring().unwrap();
        assert_eq!(ring.len(), (capacity - 80) * stride as usize);
        store.fill_test_ring(ring);
        assert_eq!(cache.capacity(), capacity);
        assert_eq!(cache.free.len(), 80);
        assert_eq!(cache.uncommitted_bytes(), 80 * stride);
    }
    cache.release_ring();
    assert_eq!(cache.free.len(), 83);
    assert_eq!(cache.uncommitted_bytes(), 83 * stride);
    cache.restore_capacity(86);
    assert_eq!(cache.free.len(), 86);
}

#[test]
fn zip_promotes_without_reads_and_releases_cold_pages() {
    let s = Shape {
        latent: 256,
        hidden: 1024,
        ..crate::NANO
    };
    let mut c = Cache::new(s, 120).unwrap();
    c.arena = None;
    c.zip.hot = Some(80);
    let bytes = vec![0x88; c.stride];
    for k in 0..150 {
        c.admit_hint(k, &bytes)
    }
    assert_eq!(c.slots[0].len(), 80);
    assert!(c.zip.records.len() > 40);
    assert!(c.zip.bytes <= c.cold_budget(120));
    let k = *c.zip.records.keys().next().unwrap();
    let mut stats = crate::stats::Stats::default();
    assert!(c.submit(0, &[], &[k, k, 1], &mut stats).unwrap().is_none());
    assert_eq!((stats.hits, stats.misses), (3, 0));
    assert!(c.resident(0, k) && c.resident(0, 1));
    assert!(!c.zip.records.contains_key(&k));
    assert_eq!(c.weights(0, k).0[0], 0x88);
    assert_eq!(c.weights(0, k).0[1], 0);
    assert_eq!(c.zip.hits.load(std::sync::atomic::Ordering::Relaxed), 1);
    c.shrink(80).unwrap();
    assert_eq!(c.zip.bytes, 0);
    assert!(c.zip.records.is_empty());
    assert_eq!(c.uncommitted_bytes(), 0);
    c.restore_capacity(120);
    assert_eq!(c.limits()[0], 80);
}

#[test]
fn sigma_cached_decode_switches_back_to_strict() {
    let reference = sigma_wave();
    #[cfg(target_os = "linux")]
    {
        let cpus = sched::online_allowed_cpus();
        if cpus.len() >= 2 {
            let spin = std::thread::spawn(move || {
                crate::dispatch::start(&cpus[..2]).unwrap();
                sigma_wave()
            })
            .join()
            .unwrap();
            assert_eq!(spin, reference);
        }
    }
    #[cfg(not(target_os = "linux"))]
    drop(reference);
}

#[cfg(test)]
fn sigma_wave() -> Vec<Vec<f32>> {
    let s = Shape {
        latent: 64,
        hidden: 64,
        ..crate::NANO
    };
    let mut cache = Cache::new(s, 80).unwrap();
    cache.sigma = 3.5;
    let mut data = vec![0x11; cache.stride];
    for (i, row) in data[..64 * 34]
        .as_chunks_mut::<34>()
        .0
        .iter_mut()
        .enumerate()
    {
        row[0] = 127;
        row[17] = 127;
        if i < 32 {
            row[1..17].fill(0x99);
            // Partial dot crosses the statistical threshold only.
            row[18..].fill(0x11);
            row[18..22].fill(0x22);
        }
    }
    data[64 * 34..][..128].fill(120);
    for id in 0..10 {
        cache.admit_hint(4 * s.experts + id, &data);
    }
    let mut scratch = mxfp4::DecodeScratch::new(s);
    let mut evaluate = |fast_sigma, prefilling| {
        let mut stats = crate::stats::Stats {
            fast_sigma,
            prefilling,
            ..Default::default()
        };
        scratch.run(
            &cache,
            4,
            &std::array::from_fn::<_, 10, _>(|i| i),
            &[vec![1.; 64]],
            false,
            1023,
            0,
            &mut stats,
        );
        (
            (0..10).map(|i| scratch.row(i).to_vec()).collect::<Vec<_>>(),
            stats.w1_sigma_rows_pruned,
            stats.w1_sigma_exact_cs_pruned,
        )
    };
    let strict = evaluate(false, false);
    let fast = evaluate(true, false);
    assert_eq!((fast.1, fast.2), (320, 0));
    assert_ne!(fast.0, strict.0);
    assert_eq!(strict.1, 0);
    assert_eq!(evaluate(true, true), strict);
    assert_eq!(evaluate(false, false), strict);
    fast.0
}
