//! Synchronous image projections. Linear handles never escape the
//! window. Streaming placements reuse only space above the pinned records.
use super::{pack_w8a8_rows_blob, DenseWFmt, NpuConfig, NpuCtx, WeightRows};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

// Fit the 1024 output patches and text prefix in a single projection,
// including the widest (13824-column) FP16 output.
const IO_BYTES: usize = 32 << 20;

/// A private, disposable cache for immutable local model files.
pub struct Cache(PathBuf);

impl Cache {
    #[cfg(unix)]
    pub fn open(model: &Path, variant: &str) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;
        let root = std::env::var_os("OXE_IDEOGRAM_CACHE").filter(|p| !p.is_empty())?;
        let mut files = vec![];
        if model.is_dir() {
            for entry in model.read_dir().ok()? {
                let file = entry.ok()?.path();
                if file.extension().is_some_and(|e| e == "safetensors") {
                    if files.len() >= 32 {
                        return None;
                    }
                    files.push(file);
                }
            }
            files.sort();
        } else {
            files.push(model.to_owned());
        }
        let mut id = Sha256::new();
        id.update(b"oxe-dense-w8a8-k128-v1");
        id.update(variant);
        for path in files {
            let m = path.metadata().ok()?;
            id.update(Sha256::digest(path.as_os_str().as_encoded_bytes()));
            for v in [
                m.dev(),
                m.ino(),
                m.len(),
                m.ctime() as u64,
                m.ctime_nsec() as u64,
                m.mtime() as u64,
                m.mtime_nsec() as u64,
            ] {
                id.update(v.to_le_bytes());
            }
        }
        let dir = PathBuf::from(root).join(format!("{:x}", id.finalize()));
        std::fs::create_dir_all(&dir).ok()?;
        Some(Self(dir))
    }

    #[cfg(not(unix))]
    pub fn open(_: &Path, _: &str) -> Option<Self> {
        None
    }

    fn record(
        &self,
        key: &str,
        shape: (usize, usize),
        tile: (usize, usize, usize),
        bytes: usize,
    ) -> PathBuf {
        let (o, k) = shape;
        let (kc, c, ot) = tile;
        self.0.join(format!(
            "{:x}-{o}-{k}-{kc}-{c}-{ot}-{bytes}",
            Sha256::digest(key)
        ))
    }

    fn load(
        path: &Path,
        dst: &mut [u8],
        verified: &mut HashMap<PathBuf, Stamp>,
    ) -> std::io::Result<bool> {
        let mut file = std::fs::File::open(path)?;
        if file.metadata()?.len() != dst.len() as u64 + 32 {
            return Ok(false);
        }
        let mut check = [0; 32];
        file.read_exact(&mut check)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::{FileExt, MetadataExt};
            let stamp = || -> std::io::Result<Stamp> {
                let m = file.metadata()?;
                Ok((m.dev(), m.ino(), m.ctime(), m.ctime_nsec(), m.len(), check))
            };
            let before = stamp()?;
            file.read_exact_at(dst, 32)?;
            if stamp()? != before {
                return Ok(false);
            }
            if verified.get(path) == Some(&before) {
                return Ok(true);
            }
            if check != Self::digest(path, dst) {
                return Ok(false);
            }
            if verified.len() < 512 {
                verified.insert(path.to_owned(), before);
            }
            Ok(true)
        }
        #[cfg(not(unix))]
        {
            let _ = verified;
            file.read_exact(dst)?;
            Ok(check == Self::digest(path, dst))
        }
    }
    // Hash disjoint ranges in parallel. Fixed partitioning makes the file
    // portable across different worker counts and CPU affinity masks.
    fn digest(path: &Path, data: &[u8]) -> [u8; 32] {
        let mut hash = Sha256::new().chain_update(path.as_os_str().as_encoded_bytes());
        let chunk = data.len().div_ceil(8).max(1 << 20);
        std::thread::scope(|scope| {
            let jobs: Vec<_> = data
                .chunks(chunk)
                .map(|block| scope.spawn(move || Sha256::digest(block)))
                .collect();
            for job in jobs {
                hash.update(job.join().expect("weight checksum"));
            }
        });
        hash.finalize().into()
    }
    fn save(path: &Path, data: &[u8]) -> std::io::Result<()> {
        let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
        tmp.write_all(&Self::digest(path, data))?;
        tmp.write_all(data)?;
        tmp.persist(path)?;
        Ok(())
    }
}

type Stamp = (u64, u64, i64, i64, u64, [u8; 32]);
pub fn ideogram_format() -> DenseWFmt {
    image_format(&std::env::var("OXE_IDEOGRAM_W8").unwrap_or_default())
}

fn image_format(option: &str) -> DenseWFmt {
    let (k_blk, fwht64, two_pass) = match option {
        "256" | "256-fwht" | "256-rne" => (256, true, false),
        "512" | "512-fwht" | "512-rne" => (512, true, false),
        "256-cert" => (256, true, true),
        "certified" | "512-cert" => (512, true, true),
        _ => (128, false, false),
    };
    DenseWFmt::W8A8 {
        k_blk,
        fwht64,
        two_pass,
    }
}

// A record contains one K block for 32 outputs. Bound each signed dot
// independently of the other records, including the positive rounding carry.
fn record_shift(weights: &[u8]) -> u8 {
    let mut l1 = [0u32; 32];
    for group in weights.as_chunks::<128>().0 {
        for (sum, lane) in l1.iter_mut().zip(group.as_chunks::<4>().0) {
            for &byte in lane {
                *sum += u32::from((byte as i8).unsigned_abs());
            }
        }
    }
    let bound = 127 * l1.into_iter().max().unwrap();
    (0..=8).find(|&s| bound <= 32767u32 << s).unwrap()
}

// Three-pass FWHT with explicit shift zero reserves the low nibble of
// the first scale for the record shift. Older skeletons retain full dots.
// Only the opt-in RNE window packs this layout, never the disk cache.
fn tag_records(dst: &mut [u8], block: u32) {
    let bytes = crate::w8a8_kblk_col_bytes(block);
    for rec in dst.chunks_exact_mut(bytes) {
        let (weights, tail) = rec.split_at_mut(bytes - 256);
        tail[0] = (tail[0] & 0xf0) | record_shift(weights);
    }
}

type Record = (String, usize, usize, usize, usize, usize, usize, bool, bool);

#[derive(Default)]
pub struct HostWeights {
    order: std::collections::VecDeque<Record>,
    data: HashMap<Record, (Vec<u8>, usize)>,
    used: u64,
}
impl HostWeights {
    pub fn resident_bytes(&self) -> u64 {
        self.used
    }
    /// Remaining host memory, limited by every visible cgroup v2 ancestor.
    pub fn available() -> u64 {
        let available = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|info| {
                info.lines()
                    .find_map(|l| l.strip_prefix("MemAvailable:"))?
                    .trim()
                    .strip_suffix("kB")?
                    .trim()
                    .parse::<u64>()
                    .ok()
            })
            .unwrap_or(0)
            .saturating_mul(1024);
        // MemAvailable is host-wide. A service can have a lower memory.max
        // at any ancestor of its cgroup v2 directory.
        let mut available = available;
        if let Ok(group) = std::fs::read_to_string("/proc/self/cgroup") {
            if let Some(path) = group.lines().find_map(|l| l.strip_prefix("0::/")) {
                for part in Path::new(path).ancestors() {
                    let dir = Path::new("/sys/fs/cgroup").join(part);
                    let read = |name: &str| {
                        std::fs::read_to_string(dir.join(name))
                            .ok()?
                            .trim()
                            .parse::<u64>()
                            .ok()
                    };
                    if let Some(cap) = read("memory.max") {
                        available = available
                            .min(cap.saturating_sub(read("memory.current").unwrap_or(cap)));
                    }
                }
            }
        }
        available
    }
    fn admit(&mut self, available: u64, bytes: usize) -> bool {
        if available < 6 << 30 {
            let mut deficit = (6u64 << 30) - available;
            while deficit > 0 {
                let Some(id) = self.order.pop_front() else {
                    break;
                };
                if let Some((old, _)) = self.data.remove(&id) {
                    self.used -= old.len() as u64;
                    deficit = deficit.saturating_sub(old.len() as u64);
                }
            }
            return false;
        }
        available >= (6 << 30) + bytes as u64
            && self.used + bytes as u64 <= 10 << 30
            && self.data.len() < 512
    }
}

// Hand out each disjoint band once. The lock only advances the iterator,
// and is released before any memory traffic or activation conversion.
pub fn image_bands<T: Send>(
    pool: Option<&sched::DetachedPool>,
    data: &mut [T],
    band: usize,
    work: impl Fn(usize, &mut [T]) -> bool + Sync,
) -> bool {
    use sched::Team;
    let mut parts = data.chunks_mut(band).enumerate();
    let Some(pool) = pool else {
        return parts.all(|(i, b)| work(i, b));
    };
    let parts = std::sync::Mutex::new(parts);
    let valid = AtomicBool::new(true);
    pool.run_job(&|_| loop {
        let next = parts.lock().unwrap().next();
        let Some((i, b)) = next else { break };
        if !work(i, b) {
            valid.store(false, Ordering::Relaxed);
            break;
        }
    });
    valid.load(Ordering::Relaxed)
}
fn copy_record(pool: Option<&sched::DetachedPool>, dst: &mut [u8], src: &[u8]) {
    let Some(pool) = pool.filter(|_| dst.len() >= 2 << 20) else {
        return dst.copy_from_slice(src);
    };
    let band = dst.len().div_ceil(pool.cpus().len()).next_multiple_of(4096);
    image_bands(Some(pool), dst, band, |i, part| {
        part.copy_from_slice(&src[i * band..][..part.len()]);
        true
    });
}

#[derive(Default)]
struct Residency {
    linears: HashMap<(String, usize, usize), super::NpuLinear>,
    // Slab zero is always available to stream a miss. Other slabs
    // retain the high-water marks of successful pinned placements.
    used: Vec<usize>,
    sealed: bool,
    paired: bool,
}

impl Residency {
    fn prepare(&mut self, ctx: &mut NpuCtx, blobs: &[usize], available: u64) -> bool {
        let pd = ctx.image_session.unwrap_or(0);
        let s = &mut ctx.sess[pd];
        for (i, b) in s.weights.iter_mut().enumerate() {
            b.used = self.used.get(i).copied().unwrap_or_default();
        }
        if self.sealed
            || available < (6 << 30) + 2 * ctx.image_slab_cap.unwrap_or(super::WEIGHT_BYTES) as u64
            || blobs.iter().any(|&bytes| bytes > super::WEIGHT_BYTES)
            || self.linears.len() >= 512
        {
            return false;
        }
        let scratch_count = if self.paired { 2 } else { 1 };
        // A previous low-headroom miss may have created only one
        // ordinary slab. It cannot become a two-buffer scratch prefix.
        if !s.weights.is_empty() && s.weights.len() < scratch_count {
            self.sealed = true;
            return false;
        }
        if s.weights.is_empty() {
            if !matches!(
                ctx.reserve_session_for_blobs(None, &[super::WEIGHT_BYTES; 2][..scratch_count]),
                Ok(Some(_))
            ) {
                self.sealed = true;
                return false;
            }
            if let Some(cap) = ctx.image_slab_cap {
                ctx.sess[pd].weight_slab_bytes = cap;
            }
        }
        for scratch in ctx.sess[pd].weights.iter_mut().take(scratch_count) {
            scratch.used = scratch.buf.len;
        }
        // The allocator enforces the hard slot limit even for paired
        // reservations. Failed reservations seal this ring for the job.
        if ctx.sess[pd].weights.len()
            <= if ctx.image_slab_cap.is_some() {
                ctx.weight_slot_limit
            } else {
                24
            }
            && matches!(ctx.reserve_session_for_blobs(None, blobs), Ok(Some(_)))
        {
            return true;
        }
        self.sealed = true;
        for scratch in ctx.sess[pd].weights.iter_mut().take(scratch_count) {
            scratch.used = 0;
        }
        false
    }
}

struct Pending {
    file: PathBuf,
    worker: std::thread::JoinHandle<Option<Vec<u8>>>,
}

#[derive(Default)]
struct Profile {
    shifts: [usize; 9],
    pack_copy_us: u128,
    hmx_us: u128,
    activation_us: u128,
    unpack_us: u128,
    calls: usize,
    fused: usize,
}

pub struct Window {
    profile: Option<Profile>,
    resident: Option<Residency>,
    inactive: Vec<Option<Residency>>,
    block: u32,
    mixed: bool,
    rotate: bool,
    certify: bool,
    rne: bool,
    outputs: Vec<Vec<f32>>,
    host: Option<HostWeights>,
    pool: Option<sched::DetachedPool>,
    stream: bool,
    verified: HashMap<PathBuf, Stamp>,
    next: Option<(PathBuf, usize)>,
    pending: Option<Pending>,
    ctx: NpuCtx,
    cache: Option<Cache>,
    fp16: bool,
    w4: Option<u32>,
    threads: usize,
}

impl Window {
    pub fn vae_context(&mut self) -> &mut NpuCtx {
        &mut self.ctx
    }

    fn report(&mut self) {
        if let Some(p) = self.profile.as_mut().map(std::mem::take) {
            if p.calls == 0 && p.pack_copy_us == 0 {
                return;
            }
            if p.shifts.iter().any(|&v| v > 0) {
                eprintln!("image shift_histogram_fallback_then_1_to_8={:?}", p.shifts);
            }
            let pinned = self
                .resident
                .iter()
                .chain(self.inactive.iter().flatten())
                .flat_map(|r| &r.used)
                .sum::<usize>();
            let slots = self.ctx.sess.iter().map(|s| s.weights.len()).sum::<usize>();
            let sessions = self.ctx.sessions();
            eprintln!(
                "image pack_copy_us={} activation_us={} hmx_us={} unpack_us={} calls={} fused={} pinned_bytes={pinned} weight_slots={slots} sessions={sessions}",
                p.pack_copy_us, p.activation_us, p.hmx_us, p.unpack_us, p.calls, p.fused
            );
        }
    }

    pub fn mapped_bytes(&self) -> u64 {
        self.ctx
            .sess
            .iter()
            .map(|s| {
                s.act
                    .iter()
                    .chain([&s.out])
                    .chain(s.weights.iter().map(|w| &w.buf))
                    .map(|b| b.len as u64)
                    .sum::<u64>()
            })
            .sum()
    }

    /// Keep only synchronous W8 windows. Incomplete rings retain their
    /// host backing for streaming misses. Never export prompt buffers.
    pub fn prepare_reuse(&mut self, budget: u64) -> bool {
        let pinned = self
            .resident
            .iter()
            .chain(self.inactive.iter().flatten())
            .map(|r| r.linears.len())
            .sum::<usize>();
        let complete = pinned == 34 * 4 && self.resident.as_ref().is_some_and(|r| r.paired);
        let host_bytes = if complete {
            0
        } else {
            self.host.as_ref().map_or(0, HostWeights::resident_bytes)
        };
        if self.mapped_bytes().saturating_add(host_bytes) > budget
            || self.ctx.sessions() < 3
            || pinned == 0
            || self.pending.is_some()
            || self.cache.is_some()
        {
            return false;
        }
        if self.ctx.release_resmode().is_err() {
            return false;
        }
        self.outputs.clear();
        if complete {
            self.host = None;
        }
        for s in &mut self.ctx.sess {
            for buf in s.act.iter_mut().chain([&mut s.out]) {
                // SAFETY: all synchronous projections and pool workers have
                // finished. Each live mapping is exclusively owned here.
                unsafe {
                    buf.ptr.write_bytes(0, buf.len);
                }
            }
        }
        self.report();
        true
    }
}
impl Drop for Window {
    fn drop(&mut self) {
        self.report();
        if let Some(job) = self.pending.take() {
            let _ = job.worker.join();
        }
    }
}

// A W8A8 record holds 32 output columns. Alternate whole records
// within each K block, directly in the normal packer.
struct Paired<R>(R, R);
impl<R: WeightRows> Paired<R> {
    fn row(&self, i: usize) -> (&R, usize) {
        (
            if i % 64 < 32 { &self.0 } else { &self.1 },
            i / 64 * 32 + i % 32,
        )
    }
}
impl<R: WeightRows> WeightRows for Paired<R> {
    fn shape(&self) -> (usize, usize) {
        let (o, k) = self.0.shape();
        (2 * o, k)
    }
    fn bf16_row(&self, i: usize) -> Option<&[u8]> {
        let (w, j) = self.row(i);
        w.bf16_row(j)
    }
    fn read_row(&self, i: usize, dst: &mut [f32]) -> Result<(), String> {
        let (w, j) = self.row(i);
        w.read_row(j, dst)
    }
}

impl Window {
    pub fn new(
        dev: Box<dyn crate::Backend>,
        fp16: bool,
        cache: Option<Cache>,
    ) -> Result<Self, String> {
        let sessions = dev.sessions();
        if !(1..=4).contains(&sessions) || (sessions > 1 && fp16) {
            return Err("invalid image session count".into());
        }
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let cfg = NpuConfig {
            budget_bytes: sessions * (256 << 20),
            kc_max: 0,
            ycol: true,
            pack_threads: threads,
            cpu_rows_pct: 0,
            weights: crate::wfmt::WFmt::Fp16,
            max_blob_bytes: 128 << 20,
            audit: false,
            act_bytes: IO_BYTES,
            out_bytes: IO_BYTES,
        };
        let mut ctx = NpuCtx::new(dev, cfg)?;
        let stream = std::env::var("OXE_IMAGE_STREAM").as_deref() == Ok("1");
        if stream {
            ctx.prefill_stream(true);
        }
        let mut cpus = sched::placement::cluster_strided_cpus(&sched::online_allowed_cpus());
        cpus.sort_by_key(|c| *c == 0);
        let limit = std::env::var("OXE_IMAGE_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or_else(|| cpus.iter().filter(|&&cpu| cpu != 0).count())
            .clamp(1, threads);
        cpus.truncate(limit);
        ctx.cfg.pack_threads = cpus.len().max(1);
        let pool = (cpus.len() > 1)
            .then(|| sched::DetachedPool::new(&cpus, std::time::Duration::ZERO).ok())
            .flatten();
        // Count retained slabs too. Reserve three I/O mappings and one batch command.
        ctx.weight_slot_limit = crate::MAX_SLOTS - 1 - 3 - 1;
        if !fp16 && !ctx.supports_w8a8() {
            return Err("dense W8A8 unavailable".into());
        }
        Ok(Self {
            profile: (std::env::var("OXE_IMAGE_PROFILE").as_deref() == Ok("1"))
                .then(Profile::default),
            resident: None,
            inactive: (0..ctx.sessions()).map(|_| None).collect(),
            block: 128,
            mixed: false,
            rotate: false,
            certify: false,
            rne: false,
            outputs: Vec::new(),
            host: None,
            pool,
            stream,
            verified: HashMap::new(),
            next: None,
            pending: None,
            ctx,
            cache,
            fp16,
            w4: None,
            threads: limit,
        })
    }

    /// Negotiate packed dense weights before allocating any records.
    pub fn new_w4(
        mut dev: Box<dyn crate::Backend>,
        group: u32,
        mut cache: Option<Cache>,
    ) -> Result<Self, String> {
        if !matches!(group, 64 | 128) {
            return Err("unsupported W4 group".into());
        }
        let native = dev.supports_gemm_w4a8();
        if let Some(c) = &mut cache {
            c.0.push(if native {
                format!("dense-w4-v1-g{group}")
            } else {
                "fallback-w8".to_owned()
            });
            if std::fs::create_dir_all(&c.0).is_err() {
                cache = None;
            }
        }
        let mut w = Self::new(dev, false, cache)?;
        w.w4 = native.then_some(group);
        Ok(w)
    }

    /// Enable only for a single request with immutable, uniquely named weights.
    pub fn cache_image_weights(&mut self) {
        if self.fp16 || self.w4.is_some() {
            return;
        }
        if self.cache.is_none() {
            let option = std::env::var("OXE_IDEOGRAM_W8").unwrap_or_default();
            if let DenseWFmt::W8A8 {
                k_blk,
                fwht64,
                two_pass,
            } = image_format(&option)
            {
                self.block = k_blk;
                self.mixed = k_blk == 512 && super::mixed_image();
                self.rotate = fwht64;
                self.certify = two_pass;
                self.rne = matches!(option.as_str(), "256-rne" | "512-rne");
            }
        }
        // Automatic doorbell use is confined to W8 image projections.
        // Other consumers of Window retain their existing transport.
        if !self.stream
            && std::env::var_os("OXE_IMAGE_STREAM").is_none()
            && self.ctx.supports_stream()
        {
            self.ctx.prefill_stream(true);
            self.stream = true;
        }
        if std::env::var("OXE_IDEOGRAM_RAM_CACHE").as_deref() != Ok("0") {
            self.resident = Some(Residency {
                paired: std::env::var("OXE_IDEOGRAM_SWIGLU").as_deref() != Ok("0")
                    && self.cache.is_none()
                    && self.ctx.supports_w8a8_swiglu()
                    && self.ctx.supports_batch(),
                ..Default::default()
            });
        }
        if self.ctx.sessions() > 1 {
            self.ctx.image_session = Some(0);
            // Keep two 128 MiB scratch slabs. Twelve 247 MiB K512 layers
            // leave room for I/O, the stream ring and the command mapping.
            self.ctx.image_slab_cap = Some(
                match self.block {
                    512 => 247,
                    256 => 251,
                    _ if self.ctx.sessions() == 4 => 259,
                    _ => 256,
                } << 20,
            );
            if let Some(r) = &self.resident {
                for slot in self.inactive.iter_mut().skip(1) {
                    *slot = Some(Residency {
                        paired: r.paired,
                        ..Default::default()
                    });
                }
            }
        }
        let available = HostWeights::available();
        if self.cache.is_none() && self.resident.is_some() && available >= 12 << 30 {
            self.host = Some(HostWeights::default());
        }
        if self.ctx.sessions() == 1 && available >= 12 << 30 {
            self.ctx.image_slab_cap = match std::env::var("OXE_IDEOGRAM_LARGE_SLABS").as_deref() {
                Ok("256") => Some(256 << 20),
                Ok("1" | "512") => Some(512 << 20),
                _ => None,
            };
        }
    }

    fn select_layer(&mut self, layer: usize) -> usize {
        let Some(old) = self.ctx.image_session else {
            return 0;
        };
        let pd = if self.ctx.sessions() == 4 {
            usize::from(layer >= 9) + usize::from(layer >= 18) + usize::from(layer >= 26)
        } else {
            (layer / 12).min(self.ctx.sessions() - 1)
        };
        if old != pd {
            self.inactive[old] = self.resident.take();
            self.resident = self.inactive[pd].take();
            self.ctx.image_session = Some(pd);
        }
        pd
    }

    pub fn take_host(&mut self) -> Option<HostWeights> {
        self.host.take()
    }

    /// The caller must verify model identity and packing format before reuse.
    pub fn restore_host(&mut self, host: HostWeights) {
        if self.cache.is_none() && self.resident.is_some() && HostWeights::available() >= 4 << 30 {
            self.host = Some(host);
        }
    }

    /// At most two live FFN outputs, bounded to 64 MiB each. Larger
    /// resolutions fall back to ordinary owned results.
    pub fn recycle(&mut self, y: Vec<f32>) {
        if self.outputs.len() < 2 && y.capacity() <= (16 << 20) {
            self.outputs.push(y);
        }
    }

    /// Cap staging and packing parallelism. Zero retains the host default.
    pub fn limit_workers(&mut self, pack: usize, io: usize) {
        if pack > 0 {
            self.ctx.cfg.pack_threads = self.ctx.cfg.pack_threads.min(pack)
        }
        if io > 0 {
            self.threads = self.threads.min(io)
        }
    }

    /// W4 stages one validated record. W8 reads directly into the mapped slab.
    /// A change in execution order (e.g. a Taylor skip) discards that record.
    pub fn hint_next(&mut self, key: &str, k: usize, o: usize) {
        self.next = None;
        let Some(k_blk) = self.w4 else {
            return;
        };
        if !(128..=13824).contains(&k)
            || !(32..=13824).contains(&o)
            || !k.is_multiple_of(128)
            || !o.is_multiple_of(32)
        {
            return;
        }
        if let Some(cache) = &self.cache {
            let bytes = DenseWFmt::W4A8 { k_blk }.strip_bytes(k) * (o / 32);
            if bytes <= 128 << 20 {
                self.next = Some((cache.record(key, (o, k), (k, 0, 0), bytes), bytes));
            }
        }
    }

    fn prefetch(&mut self) {
        if let Some((file, len)) = self.next.take() {
            if self.cache.is_none() || !file.is_file() {
                return;
            }
            let src = file.clone();
            let worker = std::thread::Builder::new().spawn(move || {
                let mut data = vec![0; len];
                Cache::load(&src, &mut data, &mut HashMap::new())
                    .ok()?
                    .then_some(data)
            });
            if let Ok(worker) = worker {
                self.pending = Some(Pending { file, worker });
            }
        }
    }

    pub fn project<R: WeightRows>(
        &mut self,
        key: &str,
        x: &[f32],
        k: usize,
        o: usize,
        read: impl FnOnce() -> Result<R, String>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<f32>, String> {
        if !(32..=13824).contains(&k)
            || !(32..=13824).contains(&o)
            || !k.is_multiple_of(if self.fp16 { 32 } else { 128 })
            || !o.is_multiple_of(32)
            || !x.len().is_multiple_of(k)
            || x.len() / k > 2048 + 20480 + 65536
        {
            return Err("invalid image linear".into());
        }
        let check = || {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                Err("image job cancelled".to_string())
            } else {
                Ok(())
            }
        };
        check()?;
        let lin = self.projection(key, k, o, read)?;
        self.execute(&lin, x, o, None, check)
    }

    /// Noncausal FP16 head-major Q/K/V in activation 0, tiled attention in
    /// activation 1, then project into the session output in the same batch.
    pub fn attention_projection<R: WeightRows>(
        &mut self,
        key: &str,
        qkv: &[f32],
        read: impl FnOnce() -> Result<R, String>,
    ) -> Result<Option<Vec<f32>>, String> {
        const D: usize = 4608;
        let n = qkv.len() / (3 * D);
        if self.fp16
            || self.w4.is_some()
            || n == 0
            || n > 1152
            || qkv.len() != n * 3 * D
            || !self.ctx.supports_attn_v2()
            || !self.ctx.supports_batch()
        {
            return Ok(None);
        }
        let lin = self.projection(key, D, D, read)?;
        let start = std::time::Instant::now();
        let pd = lin.session;
        let buf = self.ctx.act_buf_info(pd, 0)?;
        let mid = self.ctx.act(pd, 1, n, D, D)?;
        if buf.len < 2 * qkv.len() || !buf.ptr.cast::<u16>().is_aligned() {
            return Err("short QKV mapping".into());
        }
        // SAFETY: exclusive synchronous window, checked FP16 alignment and
        // length. All workers join before the DSP reads this mapping.
        let data = unsafe { std::slice::from_raw_parts_mut(buf.ptr.cast::<u16>(), qkv.len()) };
        image_bands(self.pool.as_ref(), data, n * 256, |i, head| {
            for (t, dst) in head.as_chunks_mut::<256>().0.iter_mut().enumerate() {
                super::tiles::f32s_to_halfs(&qkv[t * 3 * D + i * 256..][..256], dst);
            }
            true
        });
        let plane = (2 * n * D) as u32;
        let params = crate::AttnParams {
            q_slot: buf.slot,
            kv_slot: buf.slot,
            k_off: plane,
            v_off: 2 * plane,
            o_slot: mid.slot,
            nq: n as u32,
            nkv: n as u32,
            hq: 18,
            hkv: 18,
            head_dim: 256,
            kv_head_stride_elems: (n * 256) as u32,
            flags: crate::AttnFlags::OUT_HMX_TILES
                | if std::env::var("OXE_IMAGE_HMX_FAST_EXP").as_deref() == Ok("0") {
                    crate::AttnFlags(0)
                } else {
                    crate::AttnFlags::FAST_EXP
                },
            ..Default::default()
        }
        .with_scale(1. / 16.);
        let launch = std::time::Instant::now();
        let out = self.ctx.run_attn_and_linear(&params, &lin, &mid)?;
        let unpack = std::time::Instant::now();
        let mut y = vec![0.; n * D];
        if !image_bands(self.pool.as_ref(), &mut y, 32 * D, |i, rows| {
            // SAFETY: completed projection, each group owns distinct rows.
            unsafe {
                if rows.len() == 32 * D {
                    out.tile_rows_checked(i, 0, D, rows)
                } else {
                    rows.as_chunks_mut::<D>()
                        .0
                        .iter_mut()
                        .enumerate()
                        .all(|(j, r)| out.row_checked(i * 32 + j, 0, r))
                }
            }
        }) {
            return Err("invalid attention output".into());
        }
        if let Some(p) = &mut self.profile {
            p.activation_us += (launch - start).as_micros();
            p.hmx_us += (unpack - launch).as_micros();
            p.unpack_us += unpack.elapsed().as_micros();
            p.calls += 1;
        }
        Ok(Some(y))
    }

    fn image_block(&self, key: &str) -> u32 {
        if self.mixed && !super::wide_image_projection(key) {
            128
        } else {
            self.block
        }
    }

    fn projection<R: WeightRows>(
        &mut self,
        key: &str,
        k: usize,
        o: usize,
        read: impl FnOnce() -> Result<R, String>,
    ) -> Result<super::NpuLinear, String> {
        let layer = key
            .strip_prefix("layers.")
            .and_then(|v| v.split('.').next()?.parse::<usize>().ok())
            .unwrap_or(0);
        let pd = self.select_layer(layer);
        self.ctx.sess[pd].weight_bytes = 0;
        let pack = std::time::Instant::now();
        let mut pin = None;
        let block = self.image_block(key);
        if let Some(ring) = &mut self.resident {
            let id = (key.len() <= 512).then(|| (key.to_owned(), k, o));
            if let Some(lin) = id.as_ref().and_then(|key| ring.linears.get(key)).cloned() {
                return Ok(lin);
            }
            let bytes = DenseWFmt::W8A8 {
                k_blk: block,
                fwht64: false,
                two_pass: false,
            }
            .strip_bytes(k)
                * (o / 32);
            let available = if ring.sealed || id.is_none() {
                0
            } else {
                HostWeights::available()
            };
            if ring.prepare(&mut self.ctx, &[bytes], available) {
                pin = id;
            }
        } else {
            for b in &mut self.ctx.sess[pd].weights {
                b.used = 0;
            }
        }
        let lin = self.place(key, k, o, read)?;
        if let (Some(id), Some(ring)) = (pin, &mut self.resident) {
            ring.used = self.ctx.sess[pd].weights.iter().map(|b| b.used).collect();
            ring.used[0] = 0;
            if ring.paired && ring.used.len() > 1 {
                ring.used[1] = 0;
            }
            ring.linears.insert(id, lin.clone());
        }
        if let Some(p) = &mut self.profile {
            p.pack_copy_us += pack.elapsed().as_micros();
        }
        self.prefetch();
        Ok(lin)
    }

    fn place<R: WeightRows>(
        &mut self,
        key: &str,
        k: usize,
        o: usize,
        read: impl FnOnce() -> Result<R, String>,
    ) -> Result<super::NpuLinear, String> {
        let block = self.image_block(key);
        let rotate = self.rotate && block == self.block;
        let rne = self.rne && rotate;
        let certify = self.certify && rotate;
        let read = || -> Result<R, String> {
            let rows = read()?;
            if rows.shape() != (o, k) {
                return Err("invalid image weights".into());
            }
            Ok(rows)
        };
        let peak = std::sync::atomic::AtomicUsize::new(0);
        let mut lin = if self.fp16 {
            self.ctx
                .add_linear_rows_w8_on_session(key, &read()?, None)?
        } else {
            let mut read = Some(read);
            let mut rows = None;
            let fmt = if let Some(k_blk) = self.w4 {
                DenseWFmt::W4A8 { k_blk }
            } else {
                DenseWFmt::W8A8 {
                    k_blk: block,
                    fwht64: rotate,
                    two_pass: false,
                }
            };
            // When the full model fits, avoid a second 8+ GiB host copy.
            // A sealed ring still needs host backing for its streaming misses.
            let device_only = (self.ctx.sessions() == 4
                || (self.ctx.sessions() == 3 && self.block == 512))
                && self
                    .resident
                    .as_ref()
                    .is_some_and(|r| r.paired && !r.sealed);
            self.ctx.place_linear_fmt(
                key,
                o,
                k,
                fmt,
                None,
                1,
                |dst, kc, c, ot, threads, cpus| {
                    let mut insert = None;
                    if let Some(host) = self.host.as_mut().filter(|_| key.len() <= 512) {
                        let id = (key.to_owned(), o, k, kc, c, ot, dst.len(), rotate, rne);

                        if let Some((data, l1)) = host.data.get(&id) {
                            peak.fetch_max(*l1, Ordering::Relaxed);
                            copy_record(self.pool.as_ref(), dst, data);
                            return Ok(0);
                        }
                        if !device_only && host.admit(HostWeights::available(), dst.len()) {
                            insert = Some(id);
                        }
                    }
                    let file = self
                        .cache
                        .as_ref()
                        .map(|cache| cache.record(key, (o, k), (kc, c, ot), dst.len()));
                    if let Some(job) = self.pending.take() {
                        let data = job.worker.join().ok().flatten();
                        if let Some(data) = data
                            .filter(|d| file.as_ref() == Some(&job.file) && d.len() == dst.len())
                        {
                            dst.copy_from_slice(&data);
                            return Ok(0);
                        }
                    }
                    if file
                        .as_ref()
                        .is_some_and(|p| Cache::load(p, dst, &mut self.verified).unwrap_or(false))
                    {
                        return Ok(0);
                    }
                    if let Some(load) = read.take() {
                        rows = Some(load()?);
                    }
                    let workers = pack_w8a8_rows_blob(
                        dst,
                        rows.as_ref().unwrap(),
                        k,
                        kc,
                        self.w4.unwrap_or(block) as usize,
                        self.w4.is_some(),
                        rotate,
                        c,
                        ot,
                        threads,
                        cpus,
                        certify.then_some(&peak),
                        self.pool.as_ref(),
                    )?;
                    if rne {
                        tag_records(dst, block);
                    }
                    if let (Some(id), Some(host)) = (insert, &mut self.host) {
                        let mut data = Vec::new();
                        if data.try_reserve_exact(dst.len()).is_ok() {
                            data.extend_from_slice(dst);
                            host.used += dst.len() as u64;
                            host.order.push_back(id.clone());
                            host.data.insert(id, (data, peak.load(Ordering::Relaxed)));
                        }
                    }
                    if let Some(file) = file {
                        if let Err(e) = Cache::save(&file, dst) {
                            eprintln!("Disabling packed weight cache after write failure ({e})");
                            self.cache = None;
                        }
                    }
                    Ok(workers)
                },
            )?
        }
        .ok_or_else(|| format!("HMX placement failed for {key}"))?;
        if rne {
            lin.certified_shift = Some(0);
        }
        if certify {
            lin.certify_image(peak.into_inner());
            if let Some(p) = &mut self.profile {
                p.shifts[lin.certified_shift().unwrap_or(0) as usize] += 1;
            }
        }
        Ok(lin)
    }

    /// Keep both linears pinned together, or stream into two reserved scratch slots.
    pub fn paired_w8<R: WeightRows>(
        &mut self,
        layer: usize,
        x: &[f32],
        read: impl Fn(&str, usize, usize) -> Result<R, String>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<Vec<f32>>, String> {
        self.paired_w8_inner(layer, x, read, cancel, 4608, 12288)
    }

    fn paired_w8_inner<R: WeightRows>(
        &mut self,
        layer: usize,
        x: &[f32],
        read: impl Fn(&str, usize, usize) -> Result<R, String>,
        cancel: Option<&AtomicBool>,
        k: usize,
        o: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        if layer >= 34
            || x.is_empty()
            || !x.len().is_multiple_of(k)
            || x.len() / k > 1152
            || !self.resident.as_ref().is_some_and(|r| r.paired)
        {
            return Ok(None);
        }
        let check = || {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                Err("image job cancelled".to_string())
            } else {
                Ok(())
            }
        };
        check()?;
        let id = |w: &str| format!("layers.{layer}.feed_forward.{w}.weight");
        let a = (id("gate_up"), k, 2 * o);
        let b = (id("w2"), o, k);
        let pd = self.select_layer(layer);
        let gate_block = self.image_block(&a.0);
        let down_block = self.image_block(&b.0);
        let ring = self.resident.as_mut().unwrap();
        let (pair, down) = if let (Some(g), Some(d)) = (ring.linears.get(&a), ring.linears.get(&b))
        {
            (g.clone(), d.clone())
        } else {
            let start = std::time::Instant::now();
            let len = crate::w8a8_weight_bytes(o as u32, k as u32, gate_block);
            let down_len = crate::w8a8_weight_bytes(k as u32, o as u32, down_block);
            self.ctx.sess[pd].weight_bytes = 0;
            let available = if ring.sealed {
                0
            } else {
                HostWeights::available()
            };
            let pin = ring.prepare(&mut self.ctx, &[2 * len, down_len], available);
            let pair = self.place(&a.0, k, 2 * o, || {
                let gate = read(&id("w1"), k, o)?;
                check()?;
                let up = read(&id("w3"), k, o)?;
                if gate.shape() != (o, k) || up.shape() != (o, k) {
                    return Err("invalid gate/up shape".into());
                }
                Ok(Paired(gate, up))
            })?;
            check()?;
            let down = self.place(&b.0, o, k, || read(&b.0, o, k))?;
            if pin {
                let ring = self.resident.as_mut().unwrap();
                ring.used = self.ctx.sess[pd].weights.iter().map(|w| w.used).collect();
                ring.used[..2].fill(0);
                ring.linears.insert(a, pair.clone());
                ring.linears.insert(b, down.clone());
            }
            if let Some(p) = &mut self.profile {
                p.pack_copy_us += start.elapsed().as_micros();
            }
            (pair, down)
        };
        self.execute(&pair, x, k, Some(&down), check).map(Some)
    }

    pub fn cached_ffn(
        &mut self,
        layer: usize,
        x: &[f32],
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<Vec<f32>>, String> {
        self.cached_ffn_inner(layer, x, cancel, 4608, 12288)
    }

    fn cached_ffn_inner(
        &mut self,
        layer: usize,
        x: &[f32],
        cancel: Option<&AtomicBool>,
        k: usize,
        o: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        if self.w4 != Some(128)
            || layer >= 34
            || !self.ctx.supports_w8a8_swiglu()
            || !self.ctx.supports_batch()
            || x.is_empty()
            || !x.len().is_multiple_of(k)
            || x.len() / k > 1152
        {
            return Ok(None);
        }
        let Some(cache) = &self.cache else {
            return Ok(None);
        };
        let check = || {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                Err("image job cancelled".to_string())
            } else {
                Ok(())
            }
        };
        check()?;
        let fmt = DenseWFmt::W4A8 { k_blk: 128 };
        let len = fmt.strip_bytes(k) * (o / 32);
        // Records are K-block major. Interleave adjacent columns within each block.
        let strip = crate::w4a8_kblk_col_bytes(128);
        let mut load = |w, k, o| {
            let key = format!("layers.{layer}.feed_forward.w{w}.weight");
            let file = cache.record(&key, (o, k), (k, 0, 0), len);
            if let Some(job) = self.pending.take() {
                let data = job.worker.join().ok().flatten();
                if job.file == file {
                    return data.filter(|v| v.len() == len);
                }
            }
            let mut data = vec![0; len];
            Cache::load(&file, &mut data, &mut self.verified)
                .ok()?
                .then_some(data)
        };
        let Some(gate) = load(1, k, o) else {
            return Ok(None);
        };
        let Some(up) = load(3, k, o) else {
            return Ok(None);
        };
        let Some(down) = load(2, o, k) else {
            return Ok(None);
        };
        let s = &mut self.ctx.sess[0];
        for b in &mut s.weights {
            b.used = 0;
        }
        s.weight_bytes = 0;
        let lin = self
            .ctx
            .place_linear_fmt("paired", 2 * o, k, fmt, None, 2, |dst, kc, c, ot, _, _| {
                if kc != k || c != 0 || ot != 0 || dst.len() != 2 * len {
                    return Err("split SwiGLU weights".into());
                }
                for ((pair, g), u) in dst
                    .chunks_exact_mut(2 * strip)
                    .zip(gate.chunks_exact(strip))
                    .zip(up.chunks_exact(strip))
                {
                    pair[..strip].copy_from_slice(g);
                    pair[strip..].copy_from_slice(u);
                }
                Ok(0)
            })?
            .ok_or("paired projection placement failed")?;
        drop((gate, up));
        let output = self
            .ctx
            .place_linear_fmt("down", k, o, fmt, None, 1, |dst, kc, c, ot, _, _| {
                if kc != o || c != 0 || ot != 0 || dst.len() != down.len() {
                    return Err("split down weights".into());
                }
                dst.copy_from_slice(&down);
                Ok(0)
            })?
            .ok_or("down projection placement failed")?;
        drop(down);
        if layer < 33 {
            self.hint_next(
                &format!("layers.{}.attention.qkv.weight", layer + 1),
                k,
                3 * k,
            );
        }
        self.prefetch();
        self.execute(&lin, x, k, Some(&output), check).map(Some)
    }

    fn execute(
        &mut self,
        lin: &super::NpuLinear,
        x: &[f32],
        o: usize,
        down: Option<&super::NpuLinear>,
        check: impl Fn() -> Result<(), String>,
    ) -> Result<Vec<f32>, String> {
        let k = lin.k;
        let mut y = self.outputs.pop().unwrap_or_default();
        let len = x.len() / k * o;
        if y.capacity() < len {
            y.try_reserve_exact(len - y.len())
                .map_err(|_| "image output allocation")?;
        }
        y.truncate(len);
        // Balance the final panel to avoid re-streaming a matrix for a few rows.
        let n = x.len() / k;
        let capacity = (IO_BYTES / (2 * k.max(o)) / 32 * 32).min(1152);
        let panel = n
            .div_ceil(n.div_ceil(capacity).max(1))
            .max(1)
            .next_multiple_of(32);
        for (i, a) in x.chunks(panel * k).enumerate() {
            check()?;
            let count = a.len() / k;
            // Each full tile and each remaining row below writes all k
            // columns. Failed validation returns before dispatch.
            let activation = std::time::Instant::now();
            let act = self.ctx.act_zero_pad(lin.session, 0, count, k, lin.kc)?;
            let group = count.div_ceil(self.threads).next_multiple_of(32).max(128);
            let convert = |j: usize| {
                let start = j * group * k;
                let block = &a[start..a.len().min(start + group * k)];
                for (i, r) in block.chunks(32 * k).enumerate() {
                    let row = j * group + i * 32;
                    if r.len() == 32 * k {
                        // SAFETY: groups start on disjoint tile boundaries, and
                        // all 32 full-width rows are in the checked activation.
                        if !unsafe { act.put_tile_rows_checked(row / 32, 0, k, r) } {
                            return false;
                        }
                    } else {
                        for (t, tail) in r.chunks_exact(k).enumerate() {
                            // SAFETY: disjoint tail rows, exclusively staged before run.
                            if !unsafe { act.put_checked(row + t, 0, tail) } {
                                return false;
                            }
                        }
                    }
                }
                true
            };
            let groups = count.div_ceil(group);
            let valid = if let Some(pool) = &self.pool {
                use sched::Team;
                let valid = AtomicBool::new(true);
                pool.run_job(&|ctx| {
                    for j in (ctx.tid..groups).step_by(pool.nthreads()) {
                        if !convert(j) {
                            valid.store(false, Ordering::Relaxed);
                            break;
                        }
                    }
                });
                valid.load(Ordering::Relaxed)
            } else {
                (0..groups).all(convert)
            };
            if !valid {
                return Err("invalid activation".into());
            }
            if let Some(p) = &mut self.profile {
                p.activation_us += activation.elapsed().as_micros();
            }
            let gemm = std::time::Instant::now();
            let mut init = || y.resize(len, 0.);
            let prepare = (self.stream && i == 0).then_some(&mut init as &mut dyn FnMut());
            let out = if let Some(down) = down {
                let mid = self.ctx.act(lin.session, 1, count, down.k, down.kc)?;
                self.ctx
                    .swiglu_down_inner(lin, down, &act, &mid, None, prepare)?
            } else {
                self.ctx.run_inner(lin, &act, prepare)?
            };
            if let Some(p) = &mut self.profile {
                p.calls += 1;
                p.fused += usize::from(down.is_some());
                p.hmx_us += gemm.elapsed().as_micros();
            }
            let unpack = std::time::Instant::now();
            y.resize(len, 0.);
            let b = &mut y[i * panel * o..][..count * o];
            let valid = image_bands(self.pool.as_ref(), b, group * o, |j, block| {
                for (i, r) in block.chunks_mut(32 * o).enumerate() {
                    let row = j * group + i * 32;
                    // SAFETY: completed run, whole tiles within count, disjoint output slices.
                    if r.len() == 32 * o {
                        if !unsafe { out.tile_rows_checked(row / 32, 0, o, r) } {
                            return false;
                        }
                    } else {
                        for (t, tail) in r.chunks_exact_mut(o).enumerate() {
                            // SAFETY: exact remaining rows of the same completed run.
                            if !unsafe { out.row_checked(row + t, 0, tail) } {
                                return false;
                            }
                        }
                    }
                }
                true
            });
            if !valid {
                return Err("invalid HMX output".into());
            }
            if let Some(p) = &mut self.profile {
                p.unpack_us += unpack.elapsed().as_micros();
            }
        }
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn image_rotation_independent_of_readout() {
        for k_blk in [256, 512] {
            for suffix in ["", "-fwht", "-rne", "-cert"] {
                assert_eq!(
                    image_format(&format!("{k_blk}{suffix}")),
                    DenseWFmt::W8A8 {
                        k_blk,
                        fwht64: true,
                        two_pass: suffix == "-cert"
                    }
                );
            }
        }
        let bytes = crate::w8a8_kblk_col_bytes(512);
        let mut records = vec![0; bytes * 2];
        records[0] = 127;
        records[bytes..bytes * 2 - 256].fill(127);
        tag_records(&mut records, 512);
        assert_eq!((records[bytes - 256], records[bytes * 2 - 256]), (0, 8));
    }

    #[cfg(feature = "device")]
    #[test]
    #[ignore = "requires isolated Hexagon v73"]
    fn image_readout_differential() -> Result<(), String> {
        const K: usize = 4608;
        const O: usize = 4608;
        const M: usize = 128;
        fn sample(i: usize) -> f32 {
            let x = (i as u32).wrapping_mul(0x9e3779b9);
            let h = (x ^ (x >> 16)).wrapping_mul(0x85ebca6b);
            (h as i16) as f32 / 32768. * if i % 512 == 7 { 32. } else { 1. }
        }
        struct Probe;
        impl WeightRows for Probe {
            fn shape(&self) -> (usize, usize) {
                (O, K)
            }
            fn read_row(&self, r: usize, row: &mut [f32]) -> Result<(), String> {
                for (i, v) in row.iter_mut().enumerate() {
                    *v = sample(r * K + i);
                }
                Ok(())
            }
        }
        let x: Vec<_> = (0..M * K).map(|i| sample(i + 12345678)).collect();
        let mut device = Window::new(Box::new(crate::device::Device::open(1)?), false, None)?;
        let mut emu = Window::new(
            Box::new(crate::emu::Emu::with_moe_caps(8 << 20, 1, crate::CAPS_ALL)),
            false,
            None,
        )?;
        for option in [
            "128", "old256", "256", "256-cert", "256-rne", "old512", "512", "512-cert", "512-rne",
        ] {
            let run = |w: &mut Window, reps: usize| -> Result<(Vec<f32>, f64), String> {
                let DenseWFmt::W8A8 {
                    k_blk,
                    fwht64,
                    two_pass,
                } = image_format(option.trim_start_matches("old"))
                else {
                    unreachable!()
                };
                w.block = k_blk;
                w.rotate = fwht64 && !option.starts_with("old");
                w.certify = two_pass;
                w.rne = option.ends_with("-rne");
                let lin = w.projection(option, K, O, || Ok(Probe))?;
                assert_eq!(lin.certified_shift().is_some(), two_pass || w.rne);
                let mut y = Vec::new();
                if reps > 1 {
                    w.execute(&lin, &x, O, None, || Ok(()))?;
                }
                let start = w.ctx.stats().gemm_s;
                for _ in 0..reps {
                    y = w.execute(&lin, &x, O, None, || Ok(()))?;
                }
                Ok((y, (w.ctx.stats().gemm_s - start) * 1000. / reps as f64))
            };
            let (y, ms) = run(&mut device, 12)?;
            let (reference, _) = run(&mut emu, 1)?;
            let delta = (y
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / reference.iter().map(|v| v * v).sum::<f32>())
            .sqrt();
            let mut err = 0.;
            let mut norm = 0.;
            let mut peak = 0f32;
            for i in 0..2048 {
                let m = i * 197 % M;
                let n = i * 997 % O;
                let expected = (0..K)
                    .map(|j| sample(n * K + j) * x[m * K + j])
                    .sum::<f32>();
                peak = peak.max(expected.abs());
                norm += expected * expected;
                err += (expected - y[m * O + n]).powi(2);
            }
            eprintln!(
                "{option} {ms:.4}ms {:.2} GOP/s SNR {:.2} PSNR {:.2} emu_rel={delta:.5}",
                2. * (M * K * O) as f64 / (ms * 1e6),
                10. * (norm / err).log10(),
                10. * (peak * peak * 2048. / err).log10()
            );
            // Unrotated K128 and K256 use a half-precision device kernel.
            if device.rotate || device.block == 512 {
                assert!(delta < 0.05);
            }
        }
        Ok(())
    }
    #[test]
    fn host_cache_respects_headroom_and_drops_under_pressure() {
        let mut host = HostWeights::default();
        assert!(host.admit(12 << 30, 128 << 20));
        assert!(!host.admit(6 << 30, 1));
        host.used = 10 << 30;
        assert!(!host.admit(20 << 30, 1));
        host.used = 2;
        for name in ["old", "new"] {
            let id = (name.to_owned(), 32, 128, 128, 0, 0, 1, false, false);
            host.order.push_back(id.clone());
            host.data.insert(id, (vec![1], 0));
        }
        assert!(!host.admit((6 << 30) - 1, 1));
        assert_eq!(host.used, 1);
        assert_eq!(host.order[0].0, "new");
        assert!(!host.admit(0, 1));
        assert!(host.data.is_empty());
        assert_eq!(host.used, 0);
    }

    struct Constant(f32);
    impl WeightRows for Constant {
        fn shape(&self) -> (usize, usize) {
            (32, 128)
        }
        fn read_row(&self, _: usize, row: &mut [f32]) -> Result<(), String> {
            row.fill(self.0);
            Ok(())
        }
    }
    fn emulated_window() -> Window {
        Window::new(
            Box::new(crate::emu::Emu::with_moe_caps(
                8 << 20,
                1,
                crate::CAP_GEMM_W8A8,
            )),
            false,
            None,
        )
        .unwrap()
    }

    #[test]
    fn four_sessions_balance_layers() {
        let mut w = Window::new(
            Box::new(crate::emu::Emu::with_moe_caps(
                8 << 20,
                4,
                crate::CAP_GEMM_W8A8,
            )),
            false,
            None,
        )
        .unwrap();
        w.ctx.image_session = Some(0);
        let mut groups = [0; 4];
        for l in 0..34 {
            groups[w.select_layer(l)] += 1;
        }
        assert_eq!(groups, [9, 9, 8, 8]);
    }

    #[test]
    fn image_window_uses_tail_headroom() {
        let mut w = emulated_window();
        w.ctx.image_slab_cap = Some(256 << 20);
        let s = &mut w.ctx.sess[0];
        let old = s.out.len;
        s.out.len += s.weight_headroom() - (288 << 20);
        let mut ring = Residency::default();
        assert!(ring.prepare(&mut w.ctx, &[96 << 20], 20 << 30));
        w.ctx.sess[0].out.len = old;
        assert_eq!(w.ctx.sess[0].weights[1].buf.len, 128 << 20);
    }

    #[test]
    fn separate_image_sessions_keep_independent_pinned_rows() {
        let mut w = Window::new(
            Box::new(crate::emu::Emu::with_moe_caps(
                8 << 20,
                3,
                crate::CAP_GEMM_W8A8,
            )),
            false,
            None,
        )
        .unwrap();
        w.ctx.image_session = Some(0);
        w.resident = Some(Residency::default());
        for r in w.inactive.iter_mut().skip(1) {
            *r = Some(Residency::default())
        }
        for (layer, pd) in [(0, 0), (12, 1), (24, 2), (33, 2), (11, 0), (23, 1)] {
            assert_eq!(w.select_layer(layer), pd);
            let r = w.resident.as_mut().unwrap();
            if r.used.is_empty() {
                r.used.push(layer);
            }
            assert_eq!(r.used[0], pd * 12);
        }
    }

    #[test]
    fn image_window_limit_seals_without_losing_scratch() {
        let mut w = emulated_window();
        let mut ring = Residency::default();
        // Force the next slab over the aggregate limit without mapping it.
        w.ctx.image_slab_cap = Some(256 << 20);
        let spare = w.ctx.sess[0].weight_headroom() - (128 << 20);
        let old = w.ctx.sess[0].out.len;
        w.ctx.sess[0].out.len += spare;
        assert!(!ring.prepare(&mut w.ctx, &[4096], 20 << 30));
        w.ctx.sess[0].out.len = old;
        assert!(ring.sealed);
        assert_eq!(w.ctx.sess[0].weights.len(), 1);
        assert_eq!(w.ctx.sess[0].weights[0].used, 0);
    }

    #[test]
    fn pinned_projection_survives_streaming_misses() {
        let mut w = emulated_window();
        assert_eq!(w.ctx.weight_slot_limit, 27);
        let mut ring = Residency::default();
        assert!(!ring.prepare(&mut w.ctx, &[4096], 6 << 30));
        assert!(ring.prepare(&mut w.ctx, &[4096], 12 << 30));
        // Exercise the same placement and high-water marks without depending
        // on the test runner's actual memory budget.
        let fmt = DenseWFmt::W8A8 {
            k_blk: 128,
            fwht64: false,
            two_pass: false,
        };
        let lin = w
            .ctx
            .place_linear_fmt(
                "pinned",
                32,
                128,
                fmt,
                None,
                1,
                |dst, kc, c, ot, threads, cpus| {
                    pack_w8a8_rows_blob(
                        dst,
                        &Constant(0.125),
                        128,
                        kc,
                        128,
                        false,
                        false,
                        c,
                        ot,
                        threads,
                        cpus,
                        None,
                        None,
                    )
                },
            )
            .unwrap()
            .unwrap();
        ring.used = w.ctx.sess[0].weights.iter().map(|b| b.used).collect();
        ring.used[0] = 0;
        ring.linears.insert(("pinned".into(), 128, 32), lin);
        ring.sealed = true;
        w.resident = Some(ring);
        let x = vec![1.; 33 * 128];
        for _ in 0..2 {
            let y = w
                .project("miss", &x, 128, 32, || Ok(Constant(-0.125)), None)
                .unwrap();
            assert!(y.iter().all(|&v| v < -15.));
            let ptr = y.as_ptr();
            w.recycle(y);
            let y = w
                .project::<Constant>("pinned", &x, 128, 32, || panic!("unexpected pack"), None)
                .unwrap();
            assert_eq!(ptr, y.as_ptr());
            assert!(y.iter().all(|&v| v > 15.));
        }
        assert_eq!(w.ctx.sess[0].weights.len(), 2);
    }

    #[test]
    fn partial_tile_overwrites_live_rows_and_clears_padding() {
        let mut w = emulated_window();
        for count in [64, 33, 32, 1] {
            let x = vec![count as f32; count * 128];
            w.project("test", &x, 128, 32, || Ok(Constant(0.125)), None)
                .unwrap();
            let act = w
                .ctx
                .act_zero_pad(0, 0, count.next_multiple_of(32), 128, 128)
                .unwrap();
            let mut rows = vec![0.; act.lay.t_pad * 128];
            // SAFETY: synchronous projection completed and no other users exist.
            unsafe {
                act.unpack_to_f32(act.lay.t_pad, &mut rows);
            }
            assert_eq!(&rows[..x.len()], x);
            assert!(rows[x.len()..].iter().all(|&v| v == 0.));
        }
        assert!(w
            .project(
                "bad",
                &[f32::NAN; 128],
                128,
                32,
                || Ok(Constant(0.125)),
                None
            )
            .is_err());
    }

    #[test]
    fn parallel_copy_covers_uneven_tail() {
        let cpus = sched::online_allowed_cpus();
        let pool = sched::DetachedPool::new(&cpus[..cpus.len().min(3)], std::time::Duration::ZERO)
            .unwrap();
        let src: Vec<_> = (0..(3 << 20) + 17).map(|i| (i % 251) as u8).collect();
        let mut dst = vec![0; src.len()];
        copy_record(Some(&pool), &mut dst, &src);
        assert_eq!(dst, src);
    }

    #[test]
    fn dense_w4_signed_groups_and_legacy_fallback() {
        struct Pattern;
        impl WeightRows for Pattern {
            fn shape(&self) -> (usize, usize) {
                (64, 256)
            }
            fn read_row(&self, n: usize, row: &mut [f32]) -> Result<(), String> {
                for (k, x) in row.iter_mut().enumerate() {
                    *x = (((k * 7 + n * 5) % 15) as f32 - 7.) * if k < 128 { 0.25 } else { 0.5 };
                }
                Ok(())
            }
        }
        let dir = tempfile::tempdir().unwrap();
        for (group, native) in [(64, true), (128, true), (128, false)] {
            let caps = crate::CAP_GEMM_W8A8 | if native { crate::CAP_GEMM_W4A8 } else { 0 };
            let dev = Box::new(crate::emu::Emu::with_moe_caps(8 << 20, 1, caps));
            let mut w = Window::new_w4(dev, group, Some(Cache(dir.path().to_owned()))).unwrap();
            assert_eq!(w.w4, native.then_some(group));
            let mut x = vec![0.; 33 * 256];
            for t in 0..33 {
                x[t * 256 + (t * 83) % 256] = 1.;
            }
            let y = w
                .project("pattern", &x, 256, 64, || Ok(Pattern), None)
                .unwrap();
            let mut row = [0.; 256];
            for n in 0..64 {
                Pattern.read_row(n, &mut row).unwrap();
                for t in 0..33 {
                    let expected = row[(t * 83) % 256];
                    if native {
                        let scale = if (t * 83) % 256 < 128 { 0.25 } else { 0.5 };
                        let shift = if group == 64 { 1 } else { 2 };
                        // Tiled unit input rounds to 127 with a dequant scale of 1/126.9.
                        let dot = 127 * (expected / scale) as i32;
                        let rounded = ((dot >> shift) << shift) as f32 * (scale / 126.9);
                        assert_eq!(
                            y[t * 64 + n],
                            crate::tiles::half_to_f32(crate::tiles::f32_to_half(rounded))
                        );
                    } else {
                        assert!((y[t * 64 + n] - expected).abs() < 0.016);
                    }
                }
            }
            let bytes = if native {
                256 / group * crate::w4a8_kblk_col_bytes(group) as u32
            } else {
                8704
            };
            assert_eq!(w.ctx.sess[0].weight_bytes, bytes as usize * 2);
        }
    }
    #[test]
    fn paired_w4_and_w8_batches_match_staged_emu() {
        struct Rows(usize, usize, usize);
        impl WeightRows for Rows {
            fn shape(&self) -> (usize, usize) {
                (self.0, self.1)
            }
            fn read_row(&self, i: usize, row: &mut [f32]) -> Result<(), String> {
                for (j, x) in row.iter_mut().enumerate() {
                    *x = (((i * 19 + j * 23 + i * j + self.2) % 29) as f32 - 14.) / 128.;
                }
                Ok(())
            }
        }
        let caps =
            crate::CAP_GEMM_W8A8 | crate::CAP_GEMM_W4A8 | crate::CAP_BATCH | crate::CAP_W8A8_SWIGLU;
        let dev = Box::new(crate::emu::Emu::with_moe_caps(8 << 20, 1, caps));
        let mut w8 = Window::new(
            Box::new(crate::emu::Emu::with_moe_caps(8 << 20, 1, caps)),
            false,
            None,
        )
        .unwrap();
        w8.resident = Some(Residency {
            paired: true,
            ..Default::default()
        });
        let dir = tempfile::tempdir().unwrap();
        let mut w = Window::new_w4(dev, 128, Some(Cache(dir.path().to_owned()))).unwrap();
        let (k, o) = (256, 128);
        let x: Vec<_> = (0..33 * k).map(|i| ((i % 17) as f32 - 8.) / 16.).collect();
        assert!(w.cached_ffn_inner(0, &x, None, k, o).unwrap().is_none());
        let mut project = |i, x: &[f32], k, o| {
            w.project(
                &format!("layers.0.feed_forward.w{i}.weight"),
                x,
                k,
                o,
                || Ok(Rows(o, k, i)),
                None,
            )
            .unwrap()
        };
        let mut g8 = w8
            .project("gate", &x, k, o, || Ok(Rows(o, k, 1)), None)
            .unwrap();
        let u8 = w8
            .project("up", &x, k, o, || Ok(Rows(o, k, 3)), None)
            .unwrap();
        for (a, b) in g8.iter_mut().zip(u8) {
            *a = *a * (1. / (1. + (-*a).exp())) * b;
        }
        let staged8 = w8
            .project("down", &g8, o, k, || Ok(Rows(k, o, 2)), None)
            .unwrap();
        for _ in 0..2 {
            let fused = w8
                .paired_w8_inner(
                    0,
                    &x,
                    |key, k, o| {
                        Ok(Rows(
                            o,
                            k,
                            if key.contains("w1.") {
                                1
                            } else if key.contains("w3.") {
                                3
                            } else {
                                2
                            },
                        ))
                    },
                    None,
                    k,
                    o,
                )
                .unwrap()
                .unwrap();
            assert_eq!(staged8, fused);
        }
        let mut g = project(1, &x, k, o);
        let u = project(3, &x, k, o);
        for (a, b) in g.iter_mut().zip(u) {
            *a = *a * (1. / (1. + (-*a).exp())) * b;
        }
        let staged = project(2, &g, o, k);
        let batch = w.cached_ffn_inner(0, &x, None, k, o).unwrap().unwrap();
        assert_eq!(batch, staged);
        assert!(batch.iter().any(|v| v.abs() > 0.001));
        let cancel = AtomicBool::new(true);
        assert!(w.cached_ffn_inner(0, &x, Some(&cancel), k, o).is_err());
        // A stale up record must fall back before either command is submitted.
        let len = DenseWFmt::W4A8 { k_blk: 128 }.strip_bytes(k) * (o / 32);
        let path = w.cache.as_ref().unwrap().record(
            "layers.0.feed_forward.w3.weight",
            (o, k),
            (k, 0, 0),
            len,
        );
        std::fs::write(path, vec![0; len + 32]).unwrap();
        assert!(w.cached_ffn_inner(0, &x, None, k, o).unwrap().is_none());
    }
    #[cfg(feature = "device")]
    #[test]
    #[ignore = "requires an attended W8A8 device and 6 GiB of headroom"]
    fn image_record_round_trip() -> Result<(), String> {
        const K: usize = 4608;
        struct Rows(Vec<u8>);
        impl WeightRows for Rows {
            fn shape(&self) -> (usize, usize) {
                (K, K)
            }
            fn bf16_row(&self, r: usize) -> Option<&[u8]> {
                self.0
                    .as_chunks::<{ 2 * K }>()
                    .0
                    .get(r)
                    .map(|row| row.as_slice())
            }
            fn read_row(&self, r: usize, out: &mut [f32]) -> Result<(), String> {
                for (d, v) in out
                    .iter_mut()
                    .zip(self.bf16_row(r).unwrap().as_chunks::<2>().0)
                {
                    *d = f32::from_bits((u16::from_le_bytes(*v) as u32) << 16);
                }
                Ok(())
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let x: Vec<_> = (0..33 * K).map(|i| (i % 19) as f32 / 19. - 0.5).collect();
        let mut expected = None;
        for disk in [false, true] {
            let cache = disk.then(|| Cache(dir.path().to_owned()));
            let mut w = Window::new(Box::new(crate::device::Device::open(1)?), false, cache)?;
            w.cache_image_weights();
            let mut rows = Some(Rows(
                (0..K * K)
                    .flat_map(|i| {
                        let v = (i % 257) as f32 / 4096. - 0.03;
                        ((v.to_bits() >> 16) as u16).to_le_bytes()
                    })
                    .collect(),
            ));
            for i in 0..3 {
                // Compare the original pack, direct CMA reuse, then a
                // streamed host or disk hit on the same physical device.
                if i == 2 {
                    w.resident = None;
                }
                let start = std::time::Instant::now();
                let y = w.project(
                    "matrix",
                    &x,
                    K,
                    K,
                    || rows.take().ok_or("unexpected repack".into()),
                    None,
                )?;
                eprintln!("disk={disk} pass={i} elapsed={:?}", start.elapsed());
                assert_eq!(&y, expected.get_or_insert_with(|| y.clone()));
            }
        }
        Ok(())
    }

    #[test]
    fn reuse_validates_cache_and_replaces_stale_cma() {
        let dir = tempfile::tempdir().unwrap();
        let open = || {
            Window::new(
                Box::new(crate::emu::Emu::with_moe_caps(
                    8 << 20,
                    1,
                    crate::CAP_GEMM_W8A8,
                )),
                false,
                Some(Cache(dir.path().to_owned())),
            )
            .unwrap()
        };
        let x = vec![1.; 33 * 128];
        let mut w = open();
        let first = w
            .project("one", &x, 128, 32, || Ok(Constant(0.125)), None)
            .unwrap();
        let slot = w.ctx.sess[0].weights[0].buf.slot;
        let path = dir
            .path()
            .read_dir()
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let second = w
            .project("two", &x, 128, 32, || Ok(Constant(-0.125)), None)
            .unwrap();
        assert_eq!(w.ctx.sess[0].weights.len(), 1);
        assert_eq!(w.ctx.sess[0].weights[0].buf.slot, slot);
        assert!(first.iter().zip(second).all(|(&a, b)| a > 15. && b < -15.));
        let hit = |w: &mut Window| {
            w.project::<Constant>(
                "one",
                &x,
                128,
                32,
                || panic!("unnecessary tensor read"),
                None,
            )
            .unwrap()
        };
        w.hint_next("one", 128, 32);
        assert_eq!(first, hit(&mut w));
        assert!(w.pending.is_none());
        assert_eq!(first, hit(&mut w));
        assert!(w.pending.is_none());
        drop(w);
        let mut w = open();
        assert_eq!(first, hit(&mut w));
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[40] ^= 1;
        for invalid in [&bytes[..], &bytes[..32]] {
            std::fs::write(&path, invalid).unwrap();
            assert_eq!(
                first,
                w.project("one", &x, 128, 32, || Ok(Constant(0.125)), None)
                    .unwrap()
            );
            assert_eq!(first, hit(&mut w));
        }
        let mut bad = x;
        bad[0] = f32::NAN;
        assert!(w
            .project("one", &bad, 128, 32, || Ok(Constant(0.125)), None)
            .is_err());
    }
}

#[cfg(all(test, feature = "device"))]
#[path = "stream_bench.rs"]
mod stream_bench;
