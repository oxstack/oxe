//! Advisory only. No candidate from this sidecar enters target acceptance.
use super::Core;
use oxe_speculator::oxs2::{Model, Taps, LIMIT, WIDTH};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};
// Two 32-bit counts per batch. Only aggregate accuracy crosses threads.
// No prompt, hidden state, or token ID survives in the background worker.
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
    Arc,
};
struct Online {
    batch: AtomicU64,
    allow: AtomicBool,
}
impl Online {
    fn record(&self, correct: bool) {
        let prev = self.batch.load(Relaxed);
        if prev as u32 != u32::MAX {
            // A concurrent drain can discard this sample. Never retry on decode.
            let _ = self.batch.compare_exchange(
                prev,
                prev + 1 + ((correct as u64) << 32),
                Relaxed,
                Relaxed,
            );
        }
    }
    fn drain(&self, history: &mut (f64, f64)) {
        let batch = self.batch.swap(0, Relaxed);
        if batch == 0 {
            return;
        }
        history.0 += (batch >> 32) as f64;
        history.1 += batch as u32 as f64;
        if history.1 >= 32. {
            self.allow.store(history.0 * 8. >= history.1, Relaxed);
            history.0 *= 0.5;
            history.1 *= 0.5;
        }
    }
    fn start() -> std::io::Result<Arc<Self>> {
        let state = Arc::new(Self {
            batch: AtomicU64::new(0),
            allow: AtomicBool::new(true),
        });
        let weak = Arc::downgrade(&state);
        std::thread::Builder::new()
            .name("oxs2-calibration".into())
            .stack_size(128 * 1024)
            .spawn(move || {
                let mut history = (0., 0.);
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                    let Some(s) = weak.upgrade() else { break };
                    s.drain(&mut history);
                }
            })?;
        Ok(state)
    }
}
#[test]
fn online_confidence_recovers() {
    let state = Online {
        batch: AtomicU64::new(0),
        allow: AtomicBool::new(true),
    };
    let mut history = (0., 0.);
    for _ in 0..32 {
        state.record(false)
    }
    state.drain(&mut history);
    assert!(!state.allow.load(Relaxed));
    for _ in 0..16 {
        state.record(true)
    }
    state.drain(&mut history);
    assert!(state.allow.load(Relaxed));
    assert_eq!(history, (8., 16.));
}

pub(super) struct Live {
    bytes: Vec<u8>,
    target: [u8; 32],
    taps: Taps,
    hot: Vec<u32>,
    pos: usize,
    online: Arc<Online>,
    turbo: bool,
    prediction: Option<u32>,
}
impl Live {
    pub fn open(path: &Path, eng: &mut Core) -> Result<Option<Box<Self>>, String> {
        if std::env::var("OXE_HYDRA_CALIBRATE").as_deref() == Ok("1") {
            eng.enable_calibration();
        }
        let Some(file) = std::env::var_os("OXE_OXS2_SPECULATOR") else {
            return Ok(None);
        };
        Self::load(path, eng, &file)
    }
    fn load(
        path: &Path,
        eng: &mut Core,
        file: &std::ffi::OsStr,
    ) -> Result<Option<Box<Self>>, String> {
        if eng.plan.desc.n_layer <= 10 || !eng.hidden_tap_layers().is_empty() {
            return Err("OXS2 needs exclusive L8/L10 taps".into());
        }
        let mut bytes = Vec::new();
        File::open(file)
            .and_then(|f| f.take((LIMIT + 1) as u64).read_to_end(&mut bytes))
            .map_err(|e| e.to_string())?;
        if bytes.len() > LIMIT {
            return Err("OXS2 exceeds budget".into());
        }
        let mut hash = Sha256::new();
        std::io::copy(&mut File::open(path).map_err(|e| e.to_string())?, &mut hash)
            .map_err(|e| e.to_string())?;
        let target = hash.finalize().into();
        Model::load(&bytes, &target)?;
        if u32::from_le_bytes(bytes[36..40].try_into().unwrap()) as usize != eng.plan.desc.n_vocab {
            return Err("OXS2 vocabulary mismatch".into());
        }
        let online = Online::start().map_err(|e| e.to_string())?;
        eng.set_hidden_tap(&[8, 10]);
        Ok(Some(Box::new(Self {
            bytes,
            target,
            taps: [[[0; WIDTH]; 2]; 4],
            hot: (0..eng.plan.desc.n_vocab.min(256) as u32).collect(),
            pos: 0,
            online,
            turbo: false,
            prediction: None,
        })))
    }
    pub fn calibrate(&mut self, turbo: bool) {
        if self.turbo != turbo {
            self.prediction = None;
        }
        self.turbo = turbo;
    }
    pub fn reset(&mut self) {
        self.prediction = None;
        self.taps.fill([[0; WIDTH]; 2]);
        self.hot.truncate(256);
        self.pos = 0;
    }
    pub fn commit(&mut self, eng: &Core, token: u32) {
        if self.pos.checked_add(1) != Some(eng.pos()) {
            self.reset();
        }
        if let Some(predicted) = self.prediction.take() {
            self.online.record(predicted == token);
        }
        self.pos = eng.pos();
        let rows = eng.tapped_lane(0);
        let (a, b) = rows.split_at(rows.len() / 2);
        self.taps.rotate_left(1);
        self.taps[3] = [project(a), project(b)];
        if self.hot.len() < 4096 && !self.hot.contains(&token) {
            self.hot.push(token)
        }
        if let Ok(y) =
            Model::load(&self.bytes, &self.target).and_then(|m| m.predict(&self.taps, &self.hot))
        {
            if self.turbo {
                self.prediction = Some(y.token);
                if !self.online.allow.load(Relaxed) {
                    return;
                }
            }
            for (i, ids) in y.experts.iter().enumerate() {
                eng.prefetch_forecast(i + 1, ids)
            }
        }
    }
}
fn project(x: &[f32]) -> [i8; WIDTH] {
    let mut row = [0f32; WIDTH];
    for (i, &v) in x.iter().enumerate() {
        row[i % WIDTH] += v;
    }
    let peak = row.iter().fold(f32::MIN_POSITIVE, |s, v| s.max(v.abs()));
    row.map(|v| (v / peak * 127.).round() as i8)
}
#[test]
fn projection() {
    assert_eq!(project(&[0.; 1024]), [0; WIDTH]);
    assert_eq!(project(&[1., -2.])[..2], [64, -127]);
}

#[test]
#[cfg_attr(not(target_arch = "aarch64"), ignore = "requires ARM target kernels")]
fn tapped_decode_replay() -> Result<(), Box<dyn std::error::Error>> {
    use super::{Engine, OxeEngine};
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("target.gguf");
    let cache = dir.path().join("cache");
    std::fs::create_dir(&cache)?;
    model::testkit::transformer_layers("llama", true, false, false, 12).write(&path);
    let side = dir.path().join("draft.oxs2");
    let digest = Sha256::digest(std::fs::read(&path)?).into();
    std::fs::write(&side, oxe_speculator::oxs2::initialize(digest, 64)?)?;
    let open = || OxeEngine::open_cache(&path, None, &[0], None, 8, 128, 0, Some(cache.clone()));
    let mut plain = open()?;
    let mut tapped = open()?;
    tapped.eng.enable_calibration();
    tapped.advisory = Live::load(&path, &mut tapped.eng, side.as_os_str())?;
    for _ in 0..2 {
        plain.reset();
        tapped.reset();
        let prompt = [2, 4, 8, 16];
        plain.prefill(&prompt)?;
        tapped.prefill(&prompt)?;
        for i in 10..16 {
            let gold = plain.decode(i)?;
            let got = tapped.decode(i)?;
            assert!(gold
                .iter()
                .map(|v| v.to_bits())
                .eq(got.iter().map(|v| v.to_bits())));
        }
        assert!(tapped
            .advisory
            .as_ref()
            .unwrap()
            .taps
            .iter()
            .flatten()
            .flatten()
            .any(|v| *v != 0));
    }
    assert!(tapped
        .eng
        .layer_costs()
        .unwrap()
        .iter()
        .all(|c| c.samples() >= 12));
    Ok(())
}
