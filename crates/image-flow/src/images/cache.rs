use super::*;
use oxe_core::memory::{
    BackingId, EvictionPriority, LeaseId, MemoryBroker, MemoryDomain, PoolKind, Request,
};
use std::{collections::VecDeque, os::unix::fs::MetadataExt, sync::Mutex, time::Instant};

// Reserve independently of the cold peak (which assumes disjoint stages).
// Klein's validated 5+20 blocks pack ~4B int8 weights plus scales and
// float embedders. Decoder reserve includes lazy convolution packs.
// A full Ideogram caption occupies 2048 * 208 KiB before key overhead.
// Reserve the ceiling in the broker before accepting any retained entries.
const TEXT: u64 = 512 << 20;
fn text_limit(budget: u64) -> u64 {
    // Preserve the smaller tier for memory-constrained workers.
    if budget >= TEXT {
        TEXT
    } else {
        256 << 20
    }
}

const VAE: u64 = 2 << 30;
const DIT: u64 = 6 << 30;

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Stamp(PathBuf, u64, u64, u64, i64, i64);
impl Stamp {
    pub(super) fn read(path: &Path) -> Result<Self> {
        let m = path.metadata().map_err(|e| e.to_string())?;
        Ok(Self(
            path.into(),
            m.dev(),
            m.ino(),
            m.len(),
            m.ctime(),
            m.ctime_nsec(),
        ))
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct TextKey {
    pub file: Option<Stamp>,
    pub prompt: String,
    pub mode: String,
    pub arithmetic: String,
    pub threads: usize,
    pub klein: bool,
    pub edit: bool,
    pub w4: bool,
}
#[derive(Clone)]
pub(super) struct Conditioning {
    pub ctx: Vec<f32>,
    pub n: usize,
    pub ctx_dim: usize,
}

pub(super) enum Transformer {
    Universal(Stamp, image_spec::Variant, bool, universal::Engine),
    Packed(Stamp, usize, Box<image_dit::fast_model::PackedKlein>),
    NpuPacked(
        Stamp,
        usize,
        u32,
        bool,
        Box<image_dit::fast_model::PackedKlein>,
    ),
    Reference(Stamp, usize, Box<crate::RefModel>),
    Streamed(Vec<Stamp>, Box<Shards>),
}

pub(super) fn shard_key(path: &Path) -> Result<Vec<Stamp>> {
    let mut stamps = vec![Stamp::read(path)?];
    if path.is_dir() {
        for entry in std::fs::read_dir(path).map_err(|e| e.to_string())? {
            let file = entry.map_err(|e| e.to_string())?.path();
            if file.extension().is_some_and(|e| e == "safetensors") {
                if stamps.len() > 32 {
                    return Err("too many shards".into());
                }
                stamps.push(Stamp::read(&file)?);
            }
        }
        stamps[1..].sort_by(|a, b| a.0.cmp(&b.0));
    }
    Ok(stamps)
}

pub(super) struct WarmIdeogram {
    pub stamp: Vec<Stamp>,
    pub format: oxn::wfmt::DenseWFmt,
    pub session: Option<image_npu::hybrid::IdeogramSession>,
    pub host: oxn::linear::stream::HostWeights,
    pub tensors: image_npu::hybrid::IdeogramTensors,
}

const REFERENCE_LIMIT: u64 = 64 << 20;

#[derive(PartialEq, Eq)]
pub(super) struct ReferenceKey {
    content: [u8; 32],
    vae: Stamp,
    stats: [u8; 32],
    size: (u32, u32),
    preprocessing_version: u8,
    arithmetic: (String, usize),
}

impl ReferenceKey {
    pub fn new(
        bytes: &[u8],
        vae: &Stamp,
        stats: &Stats,
        size: (u32, u32),
        mode: &str,
        threads: usize,
    ) -> Self {
        use sha2::{Digest, Sha256};
        let mut digest = Sha256::new();
        for v in stats.shift.iter().chain(&stats.scale) {
            digest.update(v.to_le_bytes());
        }
        Self {
            content: Sha256::digest(bytes).into(),
            vae: vae.clone(),
            stats: digest.finalize().into(),
            size,
            preprocessing_version: 1,
            arithmetic: (mode.to_owned(), threads),
        }
    }
}

#[derive(Default)]
pub(super) struct References {
    entries: VecDeque<(ReferenceKey, Box<[f32]>)>,
    limit: u64,
}

impl References {
    fn cost(key: &ReferenceKey, values: &[f32]) -> u64 {
        (std::mem::size_of_val(values)
            + key.vae.0.capacity()
            + key.arithmetic.0.capacity()
            + std::mem::size_of::<(ReferenceKey, Box<[f32]>)>()) as u64
    }
    fn bytes(&self) -> u64 {
        self.entries.iter().map(|(k, v)| Self::cost(k, v)).sum()
    }
    fn trim(&mut self, limit: u64) {
        while self.bytes() > limit {
            self.entries.pop_back();
        }
    }
    // Cache only normalized rows. Sampling prepares position-dependent
    // conditioning from the current request's grid order on every run.
    pub fn append(
        &mut self,
        key: ReferenceKey,
        out: &mut Vec<f32>,
        encode: impl FnOnce(&mut Vec<f32>) -> Result<()>,
    ) -> Result<bool> {
        if let Some(i) = self.entries.iter().position(|(k, _)| k == &key) {
            let entry = self.entries.remove(i).unwrap();
            out.extend_from_slice(&entry.1);
            self.entries.push_front(entry);
            return Ok(true);
        }
        let offset = out.len();
        encode(out)?;
        let values = &out[offset..];
        let cost = Self::cost(&key, values);
        if cost <= self.limit {
            self.trim(self.limit - cost);
            self.entries.push_front((key, values.into()));
        }
        Ok(false)
    }
}

type DecoderKey = (Stamp, &'static str, bool);

// Keep a checked-out decoder through sampling even when admission does not
// permit retaining it between requests. Non-streaming jobs still load late.
pub(super) struct RequestDecoder<F> {
    key: DecoderKey,
    load: F,
    decoder: std::cell::OnceCell<image_vae::VaeDecoder>,
}

impl<F: Fn() -> Result<image_vae::VaeDecoder>> RequestDecoder<F> {
    pub fn new(key: DecoderKey, load: F) -> Self {
        Self {
            key,
            load,
            decoder: Default::default(),
        }
    }

    pub fn preview(
        &self,
        stages: &mut Stages,
        cancel: &std::sync::Arc<AtomicBool>,
    ) -> Result<&image_vae::VaeDecoder> {
        if let Some(dec) = self.decoder.get() {
            return Ok(dec);
        }
        // Only cache successful checkouts so a transient preview load error
        // (e.g. while the DiT is still resident) can retry on finish().
        let dec = stages
            .decoder(self.key.clone(), &self.load)?
            .with_cancel(cancel.clone());
        Ok(self.decoder.get_or_init(|| dec))
    }

    pub fn finish(self, stages: &mut Stages) -> Result<image_vae::VaeDecoder> {
        self.decoder
            .into_inner()
            .map(Ok)
            .unwrap_or_else(|| stages.decoder(self.key, self.load))
    }
}

// Backing IDs are local to one serialized cache generation. The owning
// view and the checkout view share a physical allocation until completion.
struct Ledger {
    broker: MemoryBroker,
    views: Vec<LeaseId>,
}
impl Ledger {
    fn new(ceiling: u64) -> Self {
        Self {
            broker: MemoryBroker::new(ceiling, 32),
            views: Vec::new(),
        }
    }
    fn admit(&mut self, id: u64, bytes: u64, domain: MemoryDomain) -> bool {
        if bytes == 0 {
            return true;
        }
        let request = Request {
            backing: BackingId(id),
            bytes,
            domain,
            pool: PoolKind::Stages,
            priority: Some(EvictionPriority::WarmStageCacheLru),
        };
        let Ok(ids) = self.broker.admit(&[request]) else {
            return false;
        };
        self.views.extend(ids);
        true
    }
    fn checkout(&mut self) -> bool {
        let batch: Vec<_> = self
            .views
            .iter()
            .filter(|&&id| self.broker.view(id).unwrap().priority.is_some())
            .map(|&id| Request {
                priority: None,
                ..*self.broker.view(id).unwrap()
            })
            .collect();
        if batch.is_empty() {
            return true;
        }
        let Ok(ids) = self.broker.admit(&batch) else {
            return false;
        };
        self.views.extend(ids);
        true
    }
    fn retire(&mut self) {
        for id in self.views.drain(..) {
            self.broker.retire_fence(id).expect("owned stage lease");
        }
        debug_assert_eq!(self.broker.charged(), 0);
    }
}
impl Drop for Ledger {
    fn drop(&mut self) {
        self.retire()
    }
}

// Reserve only the unoccupied part of each envelope. The request and
// every retained owner must fit together, including larger W8 sessions.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
enum Tier {
    #[default]
    None,
    Text,
    Decoder,
    Transformer,
    Split,
}

impl Ledger {
    fn reserve(&self, budget: u64) -> (Self, Tier) {
        let mut active = Self::new(budget);
        let mut admitted = Tier::None;
        for (tier, reserve, range) in [
            (Tier::Text, text_limit(budget), 0..1),
            (Tier::Decoder, VAE, 1..2),
            (Tier::Transformer, DIT, 2..6),
            (Tier::Split, SPLIT_RESERVE, 6..6),
        ] {
            let mut batch = Vec::new();
            let mut remaining = reserve;
            for &id in &self.views {
                let r = *self.broker.view(id).unwrap();
                if range.contains(&r.backing.0) {
                    remaining = remaining.saturating_sub(r.bytes);
                    batch.push(r);
                }
            }
            if remaining > 0 {
                batch.push(Request {
                    backing: BackingId(10 + tier as u64),
                    bytes: remaining,
                    domain: MemoryDomain::HostRam,
                    pool: PoolKind::Stages,
                    priority: None,
                });
            }
            let Ok(ids) = active.broker.admit(&batch) else {
                break;
            };
            active.views.extend(ids);
            admitted = tier;
        }
        (active, admitted)
    }
}

#[derive(Default)]
pub(super) struct Stages {
    pub references: References,
    pub reference_png: Option<Vec<u8>>,
    text: VecDeque<(TextKey, Conditioning)>,
    decoder: Option<(DecoderKey, Box<image_vae::VaeDecoder>)>,
    // W8A8 only. Complete sessions have all activation and output mappings cleared.
    pub ideogram_w8: Option<WarmIdeogram>,
    pub pool: Option<sched::DetachedPool>,
    pub transformer: Option<Transformer>,
    budget: u64,
    admitted: Tier,
    require_prompt_hit: bool,
    pub events: Vec<Value>,
    // Declared last so device owners drain before their leases retire.
    ledger: Option<Ledger>,
}

impl Stages {
    fn snapshot(&self) -> Option<Ledger> {
        let text = self
            .text
            .iter()
            .map(|(k, v)| {
                (v.ctx.capacity() * 4
                    + k.prompt.capacity()
                    + k.mode.capacity()
                    + k.arithmetic.capacity()
                    + k.file.as_ref().map_or(0, |f| f.0.capacity())) as u64
            })
            .sum::<u64>();
        let mapped = match &self.transformer {
            Some(Transformer::NpuPacked(_, _, _, _, model)) => model.mapped_bytes(),
            _ => 0,
        };
        let mut ledger = Ledger::new(u64::MAX);
        let (mut host, mut device, mut tensors) = (0, 0, 0);
        if let Some(w) = &self.ideogram_w8 {
            host = w.host.resident_bytes();
            device = w.session.as_ref().map_or(0, |s| s.mapped_bytes());
            tensors = w
                .tensors
                .iter()
                .map(|(k, (s, v))| {
                    (k.capacity() + s.capacity() * std::mem::size_of::<usize>() + v.capacity() * 4)
                        as u64
                })
                .sum();
        }
        use MemoryDomain::{DmaBuf, HostRam};
        let decoder = self
            .decoder
            .as_ref()
            .map_or(0, |(_, v)| v.resident_bytes() as u64);
        // Credit only measurable storage. File sizes and reservations
        // cannot establish physical residency of CPU packs.
        for (id, (bytes, domain)) in [
            (text, HostRam),
            (decoder, HostRam),
            (mapped, DmaBuf),
            (host, HostRam),
            (device, DmaBuf),
            (tensors, HostRam),
            (self.references.bytes(), HostRam),
        ]
        .into_iter()
        .enumerate()
        {
            if !ledger.admit(id as u64, bytes, domain) {
                return None;
            }
        }
        Some(ledger)
    }
    #[cfg(test)]
    fn resident_bytes(&self) -> u64 {
        self.snapshot().unwrap().broker.charged()
    }
    /// Only the W8A8 Ideogram transformer uses this slot. A new cache
    /// needs room for its weights. An existing one is already charged.
    pub fn take_ideogram(
        &mut self,
        manifest: &Manifest,
        mode: &str,
        enabled: bool,
        available: u64,
    ) -> Result<(bool, Option<WarmIdeogram>)> {
        let cached = self.ideogram_w8.take();
        let Manifest::Ideogram {
            transformer,
            hmx: Some(Hmx::W8A8),
            ..
        } = manifest
        else {
            return Ok((false, None));
        };
        if !enabled
            || !matches!(mode, "fast" | "turbo")
            || !self.can_keep_transformer()
            || available < 4 << 30
        {
            return Ok((false, None));
        }
        if let Some(warm) = cached {
            if warm.format == oxn::linear::stream::ideogram_format()
                && warm.stamp == shard_key(transformer)?
            {
                return Ok((true, Some(warm)));
            }
        }
        Ok((available >= 12 << 30, None))
    }

    pub fn forget_conditioning(&mut self, key: &TextKey) {
        self.text.retain(|(k, _)| k != key);
    }
    pub fn release_npu(&mut self) {
        if matches!(self.transformer, Some(Transformer::NpuPacked(..))) {
            self.transformer = None;
        }
    }
    pub fn record(&mut self, stage: &str, hit: bool, start: Instant) {
        if std::env::var("OXE_IMAGE_PROFILE").as_deref() == Ok("1") {
            eprintln!(
                "image stage_cache {stage}_us={} hit={hit}",
                start.elapsed().as_micros()
            );
        }
        self.events
            .push(json!({"stage":stage,"hit":hit,"ms":start.elapsed().as_secs_f64()*1000.}));
    }
    pub fn has_text(&self, key: &TextKey) -> bool {
        self.text.iter().any(|(k, _)| k == key)
    }
    pub fn conditioning(
        &mut self,
        key: TextKey,
        load: impl FnOnce() -> Result<Conditioning>,
    ) -> Result<Conditioning> {
        self.conditioning_inner(key, true, load)
    }

    // An encoder cache hit never needs a session. On a Klein miss keep the
    // transformer mapped and cache CPU output under its own arithmetic key.
    pub fn klein_conditioning(
        &mut self,
        mut key: TextKey,
        requested: bool,
        load: impl FnOnce(bool) -> Result<Conditioning>,
    ) -> Result<Conditioning> {
        let resident = matches!(self.transformer, Some(Transformer::NpuPacked(..)));
        let use_npu = requested && (!resident || self.has_text(&key));
        if requested && !use_npu {
            key.arithmetic = "klein-512-true-false".into();
        }
        self.conditioning_inner(key, use_npu, || load(use_npu))
    }

    pub fn cached_conditioning(&mut self, key: &TextKey) -> Option<Conditioning> {
        let start = Instant::now();
        let i = self.text.iter().position(|(k, _)| k == key)?;
        let entry = self.text.remove(i)?;
        let value = entry.1.clone();
        self.text.push_front(entry);
        self.record("encoder", true, start);
        Some(value)
    }

    fn conditioning_inner(
        &mut self,
        key: TextKey,
        may_open_session: bool,
        load: impl FnOnce() -> Result<Conditioning>,
    ) -> Result<Conditioning> {
        let start = Instant::now();
        if let Some(value) = self.cached_conditioning(&key) {
            return Ok(value);
        }
        // Check the complete key, including actual backend arithmetic,
        // before allowing any cold allocation after warm admission.
        if self.require_prompt_hit {
            return Err("image encoder changed during warm admission".into());
        }
        // FastRPC permits one live session. A new prompt may open the encoder.
        if may_open_session {
            self.release_npu();
        }
        let value = load()?;
        let backend = if key.arithmetic.starts_with("npu-") {
            "npu"
        } else {
            "cpu"
        };
        if self.admitted >= Tier::Text {
            self.retain_text(key, &value, text_limit(self.budget) as usize);
        }
        self.record("encoder", false, start);
        self.events.last_mut().unwrap()["backend"] = json!(backend);
        Ok(value)
    }
    fn retain_text(&mut self, key: TextKey, value: &Conditioning, limit: usize) {
        let size = |k: &TextKey, v: &Conditioning| {
            v.ctx.len() * 4
                + k.prompt.len()
                + k.file.as_ref().map_or(0, |f| f.0.as_os_str().len())
                + 1024
        };
        let bytes = size(&key, value);
        if bytes <= limit {
            while self.text.len() >= 8
                || self.text.iter().map(|(k, v)| size(k, v)).sum::<usize>() + bytes > limit
            {
                self.text.pop_back();
            }
            self.text.push_front((key, value.clone()));
        }
    }
    pub fn decoder(
        &mut self,
        key: DecoderKey,
        load: impl FnOnce() -> Result<image_vae::VaeDecoder>,
    ) -> Result<image_vae::VaeDecoder> {
        let start = Instant::now();
        let cached = self.decoder.take().filter(|(k, _)| *k == key);
        let hit = cached.is_some();
        let value = match cached {
            Some((_, v)) => *v,
            None => load()?,
        };
        self.record("vae", hit, start);
        // Klein can opportunistically dispatch Vulkan. Its decoder
        // API does not report the executed path.
        if key.1 == "ideogram" && key.2 {
            self.events.last_mut().unwrap()["backend"] = json!("cpu");
        }
        Ok(value)
    }
    pub fn record_vae_hmx(&mut self, start: Instant) {
        // Preserve the cache hit and load timing from decoder().
        if let Some(event) = self.events.iter_mut().rev().find(|e| e["stage"] == "vae") {
            event["backend"] = json!("cpu+hmx");
            event["decode_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
        } else {
            self.events.push(json!({"stage":"vae","backend":"cpu+hmx","decode_ms":start.elapsed().as_secs_f64()*1000.}));
        }
    }

    pub fn keep_decoder(&mut self, key: DecoderKey, value: image_vae::VaeDecoder) {
        if self.admitted >= Tier::Decoder {
            self.decoder = value
                .into_resident(VAE as usize)
                .map(|v| (key, Box::new(v)));
        }
    }
    pub fn ideogram_device_budget(&self) -> u64 {
        // Leave room for conditioning, the decoder and cached modulation tensors.
        self.budget.saturating_sub(TEXT + VAE + (64 << 20))
    }
    pub fn can_keep_split(&self) -> bool {
        self.admitted >= Tier::Split
    }
    pub fn can_keep_transformer(&self) -> bool {
        self.admitted >= Tier::Transformer
    }
}

/// One cache per image worker. Serialize admission, checkout and eviction.
/// Failed or cancelled runs drop their entire working set.
#[derive(Default)]
pub struct ImageStageCache(Mutex<Stages>);
impl TextKey {
    pub fn ideogram_w8(job: &Job, stamp: Stamp, threads: usize) -> Self {
        Self {
            file: Some(stamp),
            prompt: job.prompt.clone(),
            mode: "w8".into(),
            arithmetic: qwen3_te::ggml_arithmetic(oxn::wfmt::WFmt::W8, super::ENCODER_BUDGET),
            threads,
            klein: false,
            edit: !job.refs.is_empty(),
            w4: false,
        }
    }
}
impl ImageStageCache {
    pub fn has_w8_prompt(&self, job: &Job, manifest: &Manifest, mode: &str) -> bool {
        let Manifest::Ideogram {
            text_encoder,
            hmx: Some(Hmx::W8A8),
            ..
        } = manifest
        else {
            return false;
        };
        if !matches!(mode, "fast" | "turbo") {
            return false;
        }
        let Ok(stamp) = Stamp::read(text_encoder) else {
            return false;
        };
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(12));
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .has_text(&TextKey::ideogram_w8(job, stamp, threads))
    }

    pub fn http_surplus(&self, available: u64, required: u64) -> u64 {
        let mut stages = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if stages.ledger.is_none() {
            stages.ledger = stages.snapshot();
        }
        let Some(ledger) = &stages.ledger else {
            return 0;
        };
        let resident = ledger.broker.charged();
        // Headroom already excludes resident allocations. Reconstruct
        // the ceiling once. All idle views are evictable, so the broker
        // returns total retention room after reserving the working peak.
        let ceiling = available.saturating_add(resident);
        let surplus = if available >= 4 << 30 {
            let mut admission = Ledger::new(ceiling);
            for &id in &ledger.views {
                let r = ledger.broker.view(id).unwrap();
                if !admission.admit(r.backing.0, r.bytes, r.domain) {
                    return 0;
                }
            }
            u64::try_from(admission.broker.effective_surplus(required)).unwrap_or(0)
        } else {
            0
        };
        if std::env::var("OXE_IMAGE_PROFILE").as_deref() == Ok("1") {
            eprintln!(
                "image stage_cache available={available} resident={resident} surplus={surplus}"
            );
        }
        surplus
    }
    #[cfg(all(test, debug_assertions))]
    pub(super) fn retained(&self) -> u64 {
        self.0.lock().unwrap().resident_bytes()
    }
    pub fn evict_all(&self) {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Stages::default();
        qwen3_te::evict_caption_tokenizer();
        image_dit::ideogram46::evict_gpu();
    }
    pub fn run(
        &self,
        job: &Job,
        manifest: &Manifest,
        mode: &str,
        cancel: &std::sync::Arc<AtomicBool>,
        surplus: u64,
    ) -> Result<Value> {
        self.run_admitted(job, manifest, mode, cancel, surplus, false)
    }
    pub fn run_admitted(
        &self,
        job: &Job,
        manifest: &Manifest,
        mode: &str,
        cancel: &std::sync::Arc<AtomicBool>,
        surplus: u64,
        require_prompt_hit: bool,
    ) -> Result<Value> {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut stages = std::mem::take(&mut *guard);
        stages.require_prompt_hit = require_prompt_hit;
        let idle = match stages.ledger.take() {
            Some(ledger) => ledger,
            None => stages.snapshot().ok_or("image lease capacity")?,
        };
        let (mut active, admitted) = idle.reserve(surplus);
        // Existing tiers have priority. Only spend unreserved surplus on
        // references, and return the reservation when pressure rises.
        let room = surplus
            .saturating_sub(active.broker.charged())
            .min(REFERENCE_LIMIT);
        let limit = if admitted >= Tier::Text
            && (!job.refs.is_empty() || !stages.references.entries.is_empty())
            && active.admit(6, room, MemoryDomain::HostRam)
        {
            room
        } else {
            0
        };
        stages.references.limit = limit;
        stages.references.trim(limit);
        stages.budget = surplus - limit;
        stages.admitted = admitted;
        if admitted < Tier::Text {
            stages.pool = None;
            stages.text.clear();
        }
        if admitted < Tier::Decoder {
            stages.decoder = None;
        }
        if admitted < Tier::Transformer
            || (matches!(
                stages.transformer,
                Some(Transformer::NpuPacked(_, _, 1.., _, _))
            ) && admitted < Tier::Split)
        {
            stages.transformer = None;
        }
        if admitted < Tier::Transformer {
            stages.ideogram_w8 = None;
        }
        // Evicted owners are gone. Pin the surviving physical views
        // until synchronous execution and device cleanup have finished.
        if !active.checkout() {
            return Err("image lease capacity".into());
        }
        stages.ledger = Some(active);
        drop(idle);
        let result = job.run_stages(manifest, mode, cancel, &mut stages)?;
        if !cancel.load(Ordering::Relaxed) {
            stages.require_prompt_hit = false;
            stages.ledger = stages.snapshot();
            *guard = stages;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(debug_assertions)]
    fn packed_lru_reuses_rows_but_rebuilds_conditioning() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let stamp = Stamp::read(file.path()).unwrap();
        let stats = Stats {
            shift: vec![0.; 128],
            scale: vec![1.; 128],
        };
        let key = |id| ReferenceKey::new(&[id], &stamp, &stats, (32, 32), "strict", 1);
        let mut cache = References {
            limit: 2 * References::cost(&key(1), &[0.; 512]),
            ..Default::default()
        };
        let mut assemble = |ids: [u8; 2], hits: [bool; 2]| {
            let mut rows = vec![];
            for (id, hit) in ids.into_iter().zip(hits) {
                let found = cache
                    .append(key(id), &mut rows, |out| {
                        let mean: Vec<_> = (0..512)
                            .map(|i| ((i * usize::from(id)) % 17) as f32 / 16.)
                            .collect();
                        stats.pack(&mean, 1, 1, out);
                        Ok(())
                    })
                    .unwrap();
                assert_eq!(found, hit);
                assert!(cache.bytes() <= cache.limit);
            }
            rows
        };
        let cold = assemble([1, 2], [false, false]);
        let warm = assemble([1, 2], [true, true]);
        let reversed = assemble([2, 1], [true, true]);
        assert_eq!(cold[..512], reversed[512..]);
        assert_eq!(cold[512..], reversed[..512]);
        let sample = |rows: &[f32]| {
            Sampling {
                graph: miniature(2),
                weights: &Fixture,
                grid: (2, 2),
                steps: 2,
                threshold: 0.,
            }
            .run(vec![1.; 52], rows, &[(1, 1), (1, 1)], 7)
            .unwrap()
            .0
            .into_iter()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
        };
        assert_eq!(sample(&cold), sample(&warm));
        assert_ne!(sample(&cold), sample(&reversed));
        assemble([3, 1], [false, true]);
        assemble([2, 1], [false, true]);
        let other = tempfile::NamedTempFile::new().unwrap();
        let changed = Stats {
            shift: vec![1.; 128],
            scale: vec![1.; 128],
        };
        for k in [
            ReferenceKey::new(
                &[1],
                &Stamp::read(other.path()).unwrap(),
                &stats,
                (32, 32),
                "strict",
                1,
            ),
            ReferenceKey::new(&[1], &stamp, &changed, (32, 32), "strict", 1),
            ReferenceKey::new(&[1], &stamp, &stats, (32, 32), "fast", 1),
        ] {
            assert!(cache
                .append(k, &mut vec![], |_| Err("miss".into()))
                .is_err());
        }
        cache.trim(0);
        assert_eq!(cache.bytes(), 0);
    }

    #[test]
    fn hmx_decode_preserves_dit_backend_and_vae_hit() {
        let mut stages = Stages::default();
        stages.record("vae", true, Instant::now());
        stages.events.push(json!({"stage":"dit","backend":"npu"}));
        stages.record_vae_hmx(Instant::now());
        assert_eq!(stages.events.len(), 2);
        assert_eq!(stages.events[0]["hit"], true);
        assert_eq!(stages.events[0]["backend"], "cpu+hmx");
        assert_eq!(stages.events[1]["backend"], "npu");
    }

    #[test]
    fn warm_modes_share_backings_and_retire_all_fences() {
        let mut ledger = Ledger::new(4096);
        assert!(ledger.admit(1, 3072, MemoryDomain::DmaBuf));
        assert!(ledger.admit(2, 1024, MemoryDomain::HostRam));
        assert!(ledger.checkout());
        assert_eq!(ledger.broker.charged(), 4096);
        let leases = ledger.views.clone();
        ledger.retire();
        assert!(leases
            .into_iter()
            .all(|id| ledger.broker.view(id).is_none()));
        assert_eq!(ledger.broker.charged(), 0);
        let (active, tier) = ledger.reserve(TEXT + VAE + DIT - 1);
        assert!(tier == Tier::Decoder);
        assert_eq!(active.broker.charged(), TEXT + VAE);
    }

    #[test]
    fn warm_w8_shares_fast_turbo_but_requires_format_files_and_headroom() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model");
        std::fs::write(&path, b"first").unwrap();
        let manifest = |format| Manifest::Ideogram {
            text_encoder: path.clone(),
            transformer: path.clone(),
            vae: path.clone(),
            stats: Stats {
                shift: vec![0.; 128],
                scale: vec![1.; 128],
            },
            hmx: Some(format),
        };
        let cache = ImageStageCache::default();
        let mut s = cache.0.lock().unwrap();
        s.budget = 18 << 30;
        s.admitted = Tier::Split;
        let seed = |s: &mut Stages| {
            s.ideogram_w8 = Some(WarmIdeogram {
                stamp: shard_key(&path).unwrap(),
                format: oxn::linear::stream::ideogram_format(),
                session: None,
                host: Default::default(),
                tensors: Default::default(),
            })
        };
        let m = manifest(Hmx::W8A8);
        seed(&mut s);
        s.ideogram_w8
            .as_mut()
            .unwrap()
            .tensors
            .insert("fixture".into(), (vec![8], vec![1.; 8]));
        let bytes = s.resident_bytes();
        assert!(bytes > 0);
        for mode in ["turbo", "fast", "turbo"] {
            let (_, warm) = s.take_ideogram(&m, mode, true, 4 << 30).unwrap();
            assert!(warm.is_some());
            s.ideogram_w8 = warm;
            let idle = s.snapshot().unwrap();
            assert_eq!(idle.broker.charged(), bytes);
            let budget = TEXT + VAE + DIT;
            let (mut active, tier) = idle.reserve(budget);
            assert!(tier == Tier::Transformer);
            assert!(active.checkout());
            assert_eq!(active.broker.charged(), budget);
            active.retire();
            assert_eq!(active.broker.charged(), 0);
        }
        for (mode, enabled, free, hit) in [
            ("fast", true, 12, true),
            ("fast", false, 20, false),
            ("fast", true, 3, false),
            ("fast", true, 4, true),
            ("strict", true, 20, false),
            ("turbo", true, 20, true),
        ] {
            seed(&mut s);
            assert_eq!(
                s.take_ideogram(&m, mode, enabled, free << 30)
                    .unwrap()
                    .1
                    .is_some(),
                hit
            );
            assert!(s.ideogram_w8.is_none());
        }
        seed(&mut s);
        assert!(
            !s.take_ideogram(&manifest(Hmx::W4A8), "fast", true, 20 << 30)
                .unwrap()
                .0
        );
        seed(&mut s);
        std::fs::write(&path, b"second").unwrap();
        assert!(s
            .take_ideogram(&m, "fast", true, 20 << 30)
            .unwrap()
            .1
            .is_none());
        seed(&mut s);
        drop(s);
        cache.evict_all();
        assert!(cache.0.lock().unwrap().ideogram_w8.is_none());
    }

    #[test]
    fn previews_share_one_checkout_with_final_decode() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let key = (Stamp::read(file.path()).unwrap(), "ideogram", false);
        let mut stages = Stages::default();
        let request = RequestDecoder::new(key, || {
            std::fs::read(file.path()).unwrap();
            Ok(image_vae::decoder::synthetic_decoder(64).0)
        });
        request.preview(&mut stages, &Default::default()).unwrap();
        std::fs::remove_file(file.path()).unwrap();
        request.preview(&mut stages, &Default::default()).unwrap();
        request.finish(&mut stages).unwrap();
        assert_eq!(stages.events.len(), 1);
    }

    #[test]
    fn full_caption_fits_only_with_text_reservation() {
        let bytes = 2048 * (208u64 << 10) + 4096;
        let idle = Ledger::new(u64::MAX);
        let (active, tier) = idle.reserve(TEXT);
        assert!(tier == Tier::Text);
        assert!(active.broker.charged() >= bytes);
        assert!(idle.reserve((256 << 20) - 1).1 == Tier::None);

        // Scale the payload and both ceilings by 1024 to exercise real LRU
        // insertion and lookup without a pair of 416 MiB test allocations.
        let key = TextKey {
            file: None,
            prompt: "caption".into(),
            mode: "w8".into(),
            arithmetic: qwen3_te::ggml_arithmetic(oxn::wfmt::WFmt::W8, ENCODER_BUDGET),
            threads: 4,
            klein: false,
            edit: false,
            w4: false,
        };
        let value = Conditioning {
            ctx: vec![1.; 2048 * 52],
            n: 2048,
            ctx_dim: 52,
        };
        let mut stages = Stages::default();
        stages.retain_text(key.clone(), &value, (text_limit(256 << 20) >> 10) as usize);
        assert!(!stages.has_text(&key));
        stages.retain_text(key.clone(), &value, (text_limit(TEXT) >> 10) as usize);
        let hit = stages
            .conditioning(key, || panic!("unexpected reload"))
            .unwrap();
        assert_eq!(hit.ctx, value.ctx);
    }

    #[test]
    fn conditioning_is_bounded_promoted_and_isolated() {
        fn shared<T: Send + Sync>() {}
        shared::<ImageStageCache>();
        let cache = ImageStageCache::default();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("encoder");
        std::fs::write(&path, b"one").unwrap();
        let key = |i: usize| TextKey {
            file: Some(Stamp::read(&path).unwrap()),
            prompt: i.to_string(),
            mode: "strict".into(),
            arithmetic: "cpu-f32".into(),
            threads: 4,
            klein: true,
            edit: false,
            w4: false,
        };
        let value = || {
            Ok(Conditioning {
                ctx: vec![-0., 1.],
                n: 1,
                ctx_dim: 2,
            })
        };
        let mut stages = cache.0.lock().unwrap();
        stages.conditioning(key(0), value).unwrap();
        assert!(stages.text.is_empty());
        stages.budget = TEXT;
        stages.admitted = Tier::Text;
        for i in 0..8 {
            stages.conditioning(key(i), value).unwrap();
        }
        let resident = stages.resident_bytes();
        assert!(resident >= 8 * 2 * 4);
        drop(stages);
        assert_eq!(cache.http_surplus(10 << 30, 6 << 30), (4 << 30) + resident);
        assert_eq!(cache.http_surplus(3 << 30, 1 << 30), 0);
        let mut stages = cache.0.lock().unwrap();
        stages.require_prompt_hit = true;
        assert!(stages
            .conditioning(key(99), || panic!("unexpected cold encoder allocation"))
            .is_err());
        stages.require_prompt_hit = false;
        let mut hit = stages
            .conditioning(key(0), || panic!("unexpected miss"))
            .unwrap();
        assert_eq!(hit.ctx[0].to_bits(), (-0f32).to_bits());
        hit.ctx[0] = 42.;
        assert_eq!(stages.text[0].1.ctx[0].to_bits(), (-0f32).to_bits());
        stages.conditioning(key(8), value).unwrap();
        assert_eq!(stages.text.len(), 8);
        assert!(!stages.text.iter().any(|(k, _)| *k == key(1)));
        assert!(stages.text.iter().any(|(k, _)| *k == key(0)));
        for k in [
            TextKey {
                mode: "fast".into(),
                ..key(0)
            },
            TextKey {
                edit: true,
                ..key(0)
            },
            TextKey { w4: true, ..key(0) },
            TextKey {
                threads: 8,
                ..key(0)
            },
            TextKey {
                arithmetic: "cpu-auto".into(),
                ..key(0)
            },
        ] {
            stages.conditioning(k, value).unwrap();
            assert_eq!(stages.events.last().unwrap()["hit"], false);
        }
        let replacement = dir.path().join("other");
        std::fs::write(&replacement, b"two").unwrap();
        std::fs::rename(replacement, &path).unwrap();
        stages.conditioning(key(0), value).unwrap();
        assert_eq!(stages.events.last().unwrap()["hit"], false);
        drop(stages);
        cache.evict_all();
        assert!(cache.0.lock().unwrap().text.is_empty());
    }
}

#[cfg(all(test, debug_assertions))]
#[test]
fn pressure_and_cancellation_discard_warm_entries() {
    let job = parse(
        "application/json",
        br#"{"model":"art","prompt":"blue","size":"256x256","seed":17,"steps":1}"#,
        false,
    )
    .unwrap();
    let cache = ImageStageCache::default();
    let run = |surplus, cancel| {
        cache.run(
            &job,
            &Manifest::Test,
            "fast",
            &std::sync::Arc::new(AtomicBool::new(cancel)),
            surplus,
        )
    };
    let cold = run(TEXT, false).unwrap();
    let warm = run(TEXT, false).unwrap();
    assert_eq!(cold["data"], warm["data"]);
    assert_eq!(warm["oxe"]["stage_cache"][0]["hit"], true);
    assert!(run(TEXT, true).is_err());
    assert_eq!(
        run(TEXT, false).unwrap()["oxe"]["stage_cache"][0]["hit"],
        false
    );
    assert_eq!(
        run(0, false).unwrap()["oxe"]["stage_cache"][0]["hit"],
        false
    );
    assert!(cache.0.lock().unwrap().text.is_empty());
}

#[cfg(all(test, feature = "npu-device", target_arch = "aarch64"))]
#[test]
#[ignore = "run the test binary from a Klein model directory with manifest.json and live HMX"]
fn unique_klein_prompt_keeps_hmx() -> Result<()> {
    check_klein_reuse(false)
}

#[cfg(all(test, feature = "npu-device", target_arch = "aarch64"))]
#[test]
#[ignore = "requires full Klein HMX placement, matching VAE roof skeleton and model directory"]
fn klein_vae_roof_keeps_hmx() -> Result<()> {
    check_klein_reuse(true)
}

#[cfg(all(test, feature = "npu-device", target_arch = "aarch64"))]
fn check_klein_reuse(roof: bool) -> Result<()> {
    let mut reference = None;
    let manifest: Manifest =
        serde_json::from_slice(&std::fs::read("manifest.json").map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    assert!(matches!(
        manifest,
        Manifest::Klein {
            npu_encoder: true,
            npu_dit: true,
            ..
        }
    ));
    let cache = ImageStageCache::default();
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    for (i, prompt) in ["OPEN 24", "CLOSED 12", "CLOSED 12", "OPEN 24"]
        .iter()
        .enumerate()
    {
        let mut job = super::parse(
            "application/json",
            json!({"model":"art","prompt":prompt,"size":"512x512","seed":1729})
                .to_string()
                .as_bytes(),
            false,
        )?;
        job.steps = Some(1);
        let result = cache.run(&job, &manifest, "fast", &cancel, TEXT + VAE + DIT)?;
        let events = result["oxe"]["stage_cache"].as_array().unwrap();
        for (stage, hit) in [("encoder", i >= 2), ("dit", i != 0)] {
            assert_eq!(
                events.iter().find(|e| e["stage"] == stage).unwrap()["hit"],
                hit
            );
        }
        let mut guard = cache.0.lock().unwrap();
        if roof {
            eprintln!("{events:?}");
            if i == 0 {
                reference = Some(result["data"].clone());
                let Some(Transformer::NpuPacked(.., packed)) = guard.transformer.as_mut() else {
                    return Err("Klein weights missing".into());
                };
                let [us, workers, shift, errors] = packed.vae_roof()?;
                eprintln!("VAE roof {us} us, shift {shift} us, {workers} workers, {errors} errors");
                assert!(workers > 0 && us > 0 && errors == 0);
            } else if i == 3 {
                assert!(result["data"].is_array() && reference.as_ref() == Some(&result["data"]));
            }
        }
        assert!(matches!(
            guard.transformer,
            Some(Transformer::NpuPacked(..))
        ));
        if i == 1 {
            assert_eq!(
                guard.text.front().unwrap().0.arithmetic,
                "klein-512-true-false"
            );
        }
    }
    Ok(())
}
