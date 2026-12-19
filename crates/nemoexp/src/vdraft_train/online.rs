//! Bounded, arena-local personalization. The worker never owns target state.
use super::{Edge, Trainer, H, K};
use crate::Result;
use oxn::vdraft::OxvdPack;
use std::{
    io::Write,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*},
        mpsc::{sync_channel, Receiver, SyncSender},
        Arc, Mutex,
    },
    thread,
    time::Duration,
};

const CAPACITY: usize = 256;
const REPLAY: usize = 64;

struct Sample {
    h: [f32; H],
    edge: Edge,
}

// Stable lower-id tie break, no full-vocabulary scratch.
pub fn capture(edge: &mut Edge, seed: u32, row: &[f32]) {
    edge.seed = seed;
    edge.top.fill((u32::MAX, f32::NEG_INFINITY));
    for (id, &x) in row.iter().enumerate() {
        if x <= edge.top[K - 1].1 || !x.is_finite() {
            continue;
        }
        let i = edge.top.partition_point(|v| v.1 >= x);
        edge.top.copy_within(i..K - 1, i + 1);
        edge.top[i] = (id as u32, x);
    }
}

// The worker scores only live committed examples on the currently published
// quantized pack. Replay never votes. One bit per observation, oldest first out.
#[derive(Default)]
struct Agreement {
    hits: u64,
    count: u8,
    live: bool,
}
impl Agreement {
    fn observe(&mut self, hit: bool) -> bool {
        self.hits = (self.hits << 1) | u64::from(hit);
        self.count = (self.count + 1).min(64);
        self.live = self.count == 64 && self.hits.count_ones() >= if self.live { 10 } else { 16 };
        self.live
    }
}

#[derive(Default)]
struct State {
    live: AtomicBool,
    active: AtomicUsize,
    activity: AtomicU64,
    stop: AtomicBool,
    steps: AtomicU64,
    dropped: AtomicU64,
    rejected: AtomicU64,
    ema: AtomicU64,
    generation: AtomicU64,
    swaps: AtomicU64,
    pack: Mutex<Option<Arc<OxvdPack>>>,
}
pub(crate) struct Online {
    state: Arc<State>,
    tx: SyncSender<Sample>,
    worker: Option<thread::JoinHandle<()>>,
}
pub struct Active<'a>(&'a State);
impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.activity.fetch_add(1, Release);
        self.0.active.fetch_sub(1, Release);
    }
}

impl Online {
    pub(crate) fn live(&self) -> bool {
        self.state.live.load(Acquire)
    }
    #[cfg(all(test, feature = "npu-prefill"))]
    pub(crate) fn simulate_agreement(&self, hits: &[bool]) {
        let mut gate = Agreement::default();
        for &hit in hits {
            gate.observe(hit);
        }
        self.state.live.store(gate.live, Release);
    }
    pub(crate) fn configured(
        pack: &OxvdPack,
        interval: &str,
        save: Option<std::ffi::OsString>,
    ) -> Result<Self> {
        let interval = if interval.is_empty() {
            256
        } else {
            interval
                .parse::<usize>()
                .ok()
                .filter(|n| (1..=65536).contains(n))
                .ok_or("invalid online interval")?
        };
        let save = save.filter(|p| !p.is_empty()).map(PathBuf::from);
        if let Some(path) = &save {
            if !path.is_absolute() {
                return Err("expected absolute online save path".into());
            }
            if path.try_exists().map_err(|e| e.to_string())? {
                if !path.symlink_metadata().is_ok_and(|m| m.is_file()) {
                    return Err("expected regular online pack".into());
                }
                let saved = OxvdPack::from_file(path)?;
                if saved.vocab_map != pack.vocab_map {
                    return Err("online shortlist mismatch".into());
                }
                let online = Self::start(saved.to_bytes(), interval, save)?;
                *online.state.pack.lock().unwrap() = Some(Arc::new(saved));
                online.state.generation.store(1, Release);
                return Ok(online);
            }
        }
        Self::start(pack.to_bytes(), interval, save)
    }
    fn start(bytes: Vec<u8>, interval: usize, save: Option<PathBuf>) -> Result<Self> {
        let state = Arc::new(State::default());
        let (tx, rx) = sync_channel(CAPACITY);
        // All nested SIMD trainer parallel iterators stay on this single worker.
        let mut worker = None;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .panic_handler(|_| eprintln!("VTCM online training stopped after worker failure"))
            .spawn_handler(|builder| {
                worker = Some(
                    thread::Builder::new()
                        .name("vdraft-distill".into())
                        .stack_size(4 << 20)
                        .spawn(move || {
                            #[cfg(target_os = "linux")]
                            let _ = rustix::process::nice(19);
                            builder.run()
                        })?,
                );
                Ok(())
            })
            .build()
            .map_err(|e| e.to_string())?;
        let s = state.clone();
        pool.spawn(move || {
            // Unpack and allocate Adam state at worker priority, off the first decode.
            if !s.idle() {
                return;
            }
            match resume(&bytes) {
                Ok(model) => run(&s, rx, model, bytes, interval, save),
                Err(e) => eprintln!("VTCM online training unavailable: {e}"),
            }
        });
        Ok(Self { state, tx, worker })
    }
    pub(crate) fn enter(&self) -> Active<'_> {
        self.state.active.fetch_add(1, AcqRel);
        Active(&self.state)
    }
    pub(crate) fn send(&self, h: &[f32], edge: &Edge) {
        if h.is_empty() || h.len() > H {
            return;
        }
        let mut sample = Sample {
            h: [0.; H],
            edge: edge.clone(),
        };
        sample.h[..h.len()].copy_from_slice(h);
        if self.tx.try_send(sample).is_err() {
            self.state.dropped.fetch_add(1, Relaxed);
        }
    }
    pub(crate) fn latest(&self, loaded: u64) -> Option<(u64, Arc<OxvdPack>)> {
        let s = &self.state;
        if s.generation.load(Acquire) == loaded {
            return None;
        }
        let slot = s.pack.try_lock().ok()?;
        Some((s.generation.load(Acquire), slot.as_ref()?.clone()))
    }
    pub(crate) fn swapped(&self) {
        self.state.swaps.fetch_add(1, Relaxed);
    }
    pub(crate) fn stats(&self) -> String {
        let s = &self.state;
        format!(
            " online_steps={} online_swaps={} online_dropped={} online_rejected_updates={} \
             online_ema_loss={:.5} online_generation={} online_live={}",
            s.steps.load(Relaxed),
            s.swaps.load(Relaxed),
            s.dropped.load(Relaxed),
            s.rejected.load(Relaxed),
            f64::from_bits(s.ema.load(Relaxed)),
            s.generation.load(Acquire),
            self.live()
        )
    }
}
impl Drop for Online {
    fn drop(&mut self) {
        self.state.stop.store(true, Release);
        if let Some(worker) = self.worker.take() {
            worker.thread().unpark();
            let _ = worker.join();
        }
    }
}

fn resume(bytes: &[u8]) -> Result<Trainer> {
    let mut model = Trainer::load(bytes)?;
    for a in &mut model.layers {
        a.param.m.resize(a.param.w.len(), 0.);
        a.param.v.resize(a.param.w.len(), 0.);
        a.fake.resize(a.param.w.len(), 0.);
    }
    Ok(model)
}

fn persist(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    tmp.write_all(bytes)?;
    tmp.as_file().sync_all()?;
    tmp.persist(path)?;
    Ok(())
}

fn stable(ema: Option<f64>, loss: f64) -> Result<f64> {
    if !loss.is_finite() || loss < 0. || ema.is_some_and(|m| loss > 4. * m + 8.) {
        return Err("unstable online loss".into());
    }
    Ok(ema.map_or(loss, |m| 0.95 * m + 0.05 * loss))
}

impl State {
    fn idle(&self) -> bool {
        loop {
            if self.stop.load(Acquire) {
                return false;
            }
            let before = self.activity.load(Acquire);
            thread::park_timeout(Duration::from_millis(10));
            if self.active.load(Acquire) == 0 && before == self.activity.load(Acquire) {
                return !self.stop.load(Acquire);
            }
        }
    }
    fn pause(&self) -> Result<()> {
        if self.stop.load(Acquire) || (self.active.load(Acquire) != 0 && !self.idle()) {
            return Err("online shutdown".into());
        }
        Ok(())
    }

    fn update(&self, model: &mut Trainer, item: &Sample, ema: &mut Option<f64>) -> Result<bool> {
        // Effectively constant LR following the normal Adam warmup.
        let Some(loss) = model.train_cooperatively(
            &item.h,
            std::slice::from_ref(&item.edge),
            usize::MAX,
            0.0001,
            || self.pause(),
        )?
        else {
            return Ok(false);
        };
        *ema = Some(stable(*ema, loss)?);
        self.steps.fetch_add(1, Relaxed);
        Ok(true)
    }
    fn publish(&self, bytes: &[u8], save: Option<&Path>) -> Result<()> {
        let pack = Arc::new(OxvdPack::from_bytes(bytes)?);
        if let Some(path) = save {
            if persist(path, bytes).is_err() {
                eprintln!("VTCM online drafter save failed");
            }
        }
        let mut slot = self.pack.lock().map_err(|_| "online slot poisoned")?;
        *slot = Some(pack);
        self.generation.fetch_add(1, Release);
        Ok(())
    }
}

fn run(
    s: &State,
    rx: Receiver<Sample>,
    mut model: Trainer,
    mut good: Vec<u8>,
    interval: usize,
    save: Option<PathBuf>,
) {
    let mut replay = Vec::with_capacity(REPLAY);
    let mut cursor = 0usize;
    let mut pending = 0;
    let mut ema = None;
    let mut checkpoint = None;
    let mut rng = 17u64;
    let mut agreement = Agreement::default();
    let mut published = None;
    while s.idle() {
        let Ok(sample) = rx.try_recv() else { continue };
        if sample.h.iter().all(|x| x.is_finite()) && sample.edge.top[0].1.is_finite() {
            if published.is_none() {
                let Ok(eval) = Trainer::load(&good) else {
                    return;
                };
                published = Some(eval);
            }
            let hit = published
                .as_mut()
                .unwrap()
                .accepted(&sample.h, std::slice::from_ref(&sample.edge))
                == Ok(1);
            s.live.store(agreement.observe(hit), Release);
        }
        if model.index(sample.edge.seed) == super::V
            || model.index(sample.edge.top[0].0) == super::V
        {
            continue;
        }
        // Every fourth update interleaves an older trace, without recursively
        // training on draft predictions or counting replay toward the interval.
        let repeat = cursor % 4 == 3 && !replay.is_empty();
        let result = (|| -> Result<()> {
            if sample.h.iter().any(|x| !x.is_finite()) || !sample.edge.top[0].1.is_finite() {
                return Err("invalid online trace".into());
            }
            if !s.update(&mut model, &sample, &mut ema)? {
                return Ok(());
            }
            pending += 1;
            if repeat {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let old = &replay[(rng >> 32) as usize % replay.len()];
                s.update(&mut model, old, &mut ema)?;
            }
            if pending >= interval && s.idle() {
                let bytes = model.export()?;
                s.pause()?;
                drop(published.take());
                let mut eval = Trainer::load(&bytes)?;
                let loss = eval.score(&sample.h, std::slice::from_ref(&sample.edge))?;
                // Reuse this evaluator only after the snapshot passes all guards.
                stable(ema, loss)?;
                if checkpoint.is_some_and(|m: f64| ema.unwrap() > m * 2. + 2.) {
                    return Err("divergent online EMA".into());
                }
                if !s.idle() {
                    return Ok(());
                }
                s.publish(&bytes, save.as_deref())?;
                checkpoint = ema;
                published = Some(eval);
                good = bytes;
                pending = 0;
            }
            Ok(())
        })();
        if s.stop.load(Acquire) {
            break;
        }
        if result.is_err() {
            s.rejected.fetch_add(1, Relaxed);
            drop(model);
            let Ok(restored) = resume(&good) else { return };
            model = restored;
            ema = checkpoint;
            pending = 0;
        } else {
            if replay.len() < REPLAY {
                replay.push(sample)
            } else {
                replay[cursor % REPLAY] = sample
            }
            cursor = cursor.wrapping_add(1);
        }
        s.ema.store(ema.unwrap_or_default().to_bits(), Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn shadow_warmup_and_hysteresis() {
        let mut gate = Agreement::default();
        for _ in 0..63 {
            assert!(!gate.observe(true));
        }
        assert!(gate.observe(true));
        for _ in 0..54 {
            assert!(gate.observe(false));
        }
        assert!(!gate.observe(false));
        for _ in 0..15 {
            assert!(!gate.observe(true));
        }
        assert!(gate.observe(true));
    }
    #[test]
    fn bounded_while_paused() {
        let (tx, _rx) = sync_channel(CAPACITY);
        let online = Online {
            state: Default::default(),
            tx,
            worker: None,
        };
        let _guard = online.enter();
        for _ in 0..CAPACITY + 9 {
            online.send(&[1.], &Edge::default());
        }
        assert_eq!(online.state.dropped.load(Relaxed), 9);
    }

    #[test]
    fn learns_repeated_edge_persists_and_rejects_bad_updates() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("personal.oxvd01");
        let mut bytes = Trainer::new((0..8192).collect()).unwrap().export().unwrap();
        let h = [0.01; H];
        let mut edge = Edge::default();
        capture(&mut edge, 42, &[0., 0., 0., 16.]);
        let score = |data: &[u8]| {
            Trainer::load(data)
                .unwrap()
                .score(&h, std::slice::from_ref(&edge))
                .unwrap()
        };
        let before = score(&bytes);
        persist(&path, &bytes).unwrap();
        let online = Online::start(bytes.clone(), 8, Some(path.clone())).unwrap();
        let state = online.state.clone();
        let guard = online.enter();
        for _ in 0..8 {
            online.send(&h, &edge)
        }
        thread::sleep(Duration::from_millis(40));
        assert_eq!(state.steps.load(Relaxed), 0);
        drop(guard);
        let wait = |done: &dyn Fn() -> bool| {
            let deadline = Instant::now() + Duration::from_secs(120);
            while !done() {
                assert!(Instant::now() < deadline, "{}", online.stats());
                thread::sleep(Duration::from_millis(20));
            }
        };
        wait(&|| online.latest(0).is_some());
        let (generation, pack) = online.latest(0).unwrap();
        assert_eq!(generation, 1);
        assert_eq!(state.steps.load(Relaxed), 10);
        let after = score(&pack.to_bytes());
        eprintln!(
            "repeated edge loss {before:.6} -> {after:.6} {}",
            online.stats()
        );
        assert!(after < before);
        bytes[40000] ^= 1;
        assert!(state.publish(&bytes, Some(&path)).is_err());
        assert!(stable(Some(1.), 100.).is_err());
        online.send(&[f32::NAN; H], &edge);
        wait(&|| state.rejected.load(Relaxed) > 0);
        assert!(online.latest(1).is_none());
        drop(online);
        assert_eq!(Arc::strong_count(&state), 1);
        let restored = OxvdPack::from_file(&path).unwrap();
        assert_eq!(restored.to_bytes(), pack.to_bytes());
        assert!(resume(&restored.to_bytes()).is_ok());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(path.metadata().unwrap().permissions().mode() & 0o077, 0);
        }
    }
}
