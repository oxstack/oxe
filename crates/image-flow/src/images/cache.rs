use super::*;
use std::{collections::VecDeque, os::unix::fs::MetadataExt, sync::Mutex, time::Instant};

// Reserve independently of the cold peak (which assumes disjoint stages).
// Klein's validated 5+20 blocks pack ~4B int8 weights plus scales and
// float embedders. Decoder reserve includes lazy convolution packs.
const TEXT: u64 = 256 << 20;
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

type DecoderKey = (Stamp, &'static str, bool);

#[derive(Default)]
pub(super) struct Stages {
    text: VecDeque<(TextKey, Conditioning)>,
    decoder: Option<(DecoderKey, Box<image_vae::VaeDecoder>)>,
    // W8A8 only. Complete sessions have all activation and output mappings cleared.
    pub ideogram_w8: Option<WarmIdeogram>,
    pub pool: Option<sched::DetachedPool>,
    pub transformer: Option<Transformer>,
    pub budget: u64,
    require_prompt_hit: bool,
    pub events: Vec<Value>,
}

impl Stages {
    fn resident_bytes(&self) -> u64 {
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
        text + mapped
            + self
                .decoder
                .as_ref()
                .map_or(0, |(_, v)| v.resident_bytes() as u64)
            + self.ideogram_w8.as_ref().map_or(0, |w| {
                w.host.resident_bytes()
                    + w.session.as_ref().map_or(0, |s| s.mapped_bytes())
                    + w.tensors
                        .iter()
                        .map(|(k, (s, v))| {
                            (k.capacity()
                                + s.capacity() * std::mem::size_of::<usize>()
                                + v.capacity() * 4) as u64
                        })
                        .sum::<u64>()
            })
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
        let start = Instant::now();
        if let Some(i) = self.text.iter().position(|(k, _)| *k == key) {
            let entry = self.text.remove(i).unwrap();
            let value = entry.1.clone();
            self.text.push_front(entry);
            self.record("encoder", true, start);
            return Ok(value);
        }
        // Check the complete key, including actual backend arithmetic,
        // before allowing any cold allocation after warm admission.
        if self.require_prompt_hit {
            return Err("image encoder changed during warm admission".into());
        }
        // FastRPC permits one live session. A new prompt may open the encoder.
        self.release_npu();
        let value = load()?;
        let size = |k: &TextKey, v: &Conditioning| {
            v.ctx.len() * 4
                + k.prompt.len()
                + k.file.as_ref().map_or(0, |f| f.0.as_os_str().len())
                + 1024
        };
        let bytes = size(&key, &value);
        if self.budget >= TEXT && bytes <= TEXT as usize {
            while self.text.len() >= 8
                || self.text.iter().map(|(k, v)| size(k, v)).sum::<usize>() + bytes > TEXT as usize
            {
                self.text.pop_back();
            }
            self.text.push_front((key, value.clone()));
        }
        self.record("encoder", false, start);
        Ok(value)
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
        Ok(value)
    }
    pub fn keep_decoder(&mut self, key: DecoderKey, value: image_vae::VaeDecoder) {
        if self.budget >= TEXT + VAE {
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
        self.budget >= TEXT + VAE + DIT + SPLIT_RESERVE
    }
    pub fn can_keep_transformer(&self) -> bool {
        self.budget >= TEXT + VAE + DIT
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
        let resident = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resident_bytes();
        let surplus = if available >= 4 << 30 {
            available.saturating_add(resident).saturating_sub(required)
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
    pub fn evict_all(&self) {
        let mut guard = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Stages::default();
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
        stages.budget = surplus;
        if surplus < TEXT {
            stages.pool = None;
            stages.text.clear();
        }
        if surplus < TEXT + VAE {
            stages.decoder = None;
        }
        if !stages.can_keep_transformer()
            || (matches!(
                stages.transformer,
                Some(Transformer::NpuPacked(_, _, 1.., _, _))
            ) && !stages.can_keep_split())
        {
            stages.transformer = None;
        }
        let result = job.run_stages(manifest, mode, cancel, &mut stages)?;
        if !cancel.load(Ordering::Relaxed) {
            stages.require_prompt_hit = false;
            *guard = stages;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
