//! Per-file transfer state. A fresh file or a restarted range resets the speed sample.
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Phase {
    Starting,
    Downloading,
    Checking,
    Verifying,
    Registering,
    Reloading,
    Paused,
    Failed,
    NeedsReload,
    Ready,
    Inspected,
}

pub struct ActivePull {
    pub spec: String,
    pub title: String,
    pub dry: bool,
    pub phase: Phase,
    pub filename: String,
    pub file: Option<(usize, usize)>,
    pub downloaded: u64,
    pub total: Option<u64>,
    speed: Option<f64>,
    sample: Option<(Instant, u64)>,
    pub cancel: Arc<AtomicBool>,
    pub route: String,
    pub message: String,
    exact: bool,
}

impl Drop for ActivePull {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Release);
    }
}

impl ActivePull {
    pub fn new(spec: String, dry: bool) -> Self {
        let title = oxe_control::catalog::cartridge(&spec)
            .map(|c| c.name)
            .unwrap_or_else(|| spec.trim_start_matches("hf:"))
            .to_owned();
        Self {
            route: spec.clone(),
            spec,
            title,
            dry,
            phase: Phase::Starting,
            filename: String::new(),
            file: None,
            downloaded: 0,
            total: None,
            speed: None,
            sample: None,
            cancel: Arc::default(),
            message: String::new(),
            exact: false,
        }
    }
    pub fn active(&self) -> bool {
        !matches!(
            self.phase,
            Phase::Paused | Phase::Failed | Phase::NeedsReload | Phase::Ready | Phase::Inspected
        )
    }
    pub fn cancellable(&self) -> bool {
        self.active() && !matches!(self.phase, Phase::Registering | Phase::Reloading)
    }
    pub fn cancelling(&self) -> bool {
        self.cancel.load(Ordering::Acquire) && self.cancellable()
    }
    pub fn label(&self) -> &'static str {
        if self.cancelling() {
            return "Cancelling…";
        }
        match self.phase {
            Phase::Starting if self.dry => "Inspecting…",
            Phase::Starting => "Starting…",
            Phase::Downloading => "Downloading",
            Phase::Checking => "Checking file…",
            Phase::Verifying => "Verifying SHA-256",
            Phase::Registering => "Registering…",
            Phase::Reloading => "Reloading catalog…",
            Phase::Paused if self.dry => "Inspection cancelled",
            Phase::Paused => "Paused · Choose Pull again to resume",
            Phase::Failed if self.dry => "Inspection failed",
            Phase::Failed => "Pull failed",
            Phase::NeedsReload => "Installed locally",
            Phase::Ready => "Ready",
            Phase::Inspected => "Inspection complete",
        }
    }
    pub fn catalog_loaded(&mut self, models: &[super::Json]) {
        if !matches!(
            self.phase,
            Phase::Reloading | Phase::NeedsReload | Phase::Ready
        ) {
            return;
        }
        let mode = if oxe_control::catalog::cartridge(&self.spec).is_some_and(|c| c.kind == "image")
        {
            super::Mode::Create
        } else {
            super::Mode::Chat
        };
        if super::choices(models).any(|(id, m)| id == self.route && m == mode) {
            self.phase = Phase::Ready;
            self.message.clear();
        } else {
            self.phase = Phase::NeedsReload;
            self.message = "Reload the local catalog to open this model.".into();
        }
    }
    pub fn progress(&self) -> Option<f32> {
        self.total
            .map(|n| (self.downloaded as f64 / n as f64).min(1.) as f32)
    }
    pub fn file_label(&self) -> String {
        match self.file {
            Some((i, n)) => format!("File {i}/{n} · {}", self.filename),
            None => self.filename.clone(),
        }
    }
    pub fn stats(&self) -> String {
        if self.dry {
            return "Reading the file list…".into();
        }
        if self.phase == Phase::Starting {
            return "Connecting to Hugging Face…".into();
        }
        let gib = |n: u64| n as f64 / 1073741824.;
        let mut s = match self.total {
            Some(n) => format!("{:.2} / {:.2} GiB", gib(self.downloaded), gib(n)),
            None if self.downloaded > 0 => format!("{:.2} GiB", gib(self.downloaded)),
            None => String::new(),
        };
        if self.phase == Phase::Downloading
            && let Some(speed) = self.speed
        {
            s.push_str(&format!(" · {:.1} MB/s", speed / 1e6));
            if let Some(n) = self.total
                && n > self.downloaded
            {
                let t = ((n - self.downloaded) as f64 / speed).ceil() as u64;
                s.push_str(&format!(" · ~{}m {:02}s left", t / 60, t % 60));
            }
        }
        s
    }
    fn reset(&mut self, name: &str) {
        self.filename = name.into();
        self.downloaded = 0;
        self.total = None;
        self.speed = None;
        self.sample = None;
        self.exact = false;
    }
    pub fn update(&mut self, line: &str, now: Instant) {
        let line = line.trim();
        if let Some((pair, name)) = line.strip_prefix("File ").and_then(|s| s.split_once(" · "))
            && let Some((i, n)) = pair.split_once('/')
            && let (Ok(i), Ok(n)) = (i.parse(), n.parse())
            && i > 0
            && i <= n
        {
            self.reset(name);
            self.file = Some((i, n));
            self.phase = Phase::Starting;
        } else if let Some(name) = line.strip_prefix("Checking ") {
            self.phase = Phase::Checking;
            self.filename = name.into();
        } else if let Some((name, _)) = line
            .strip_prefix("Downloading ")
            .and_then(|s| s.rsplit_once(" ("))
        {
            if name != self.filename {
                self.reset(name);
                self.file = None;
            }
            self.phase = Phase::Starting;
            self.sample = None;
            self.speed = None;
        } else if line.starts_with("Verifying SHA-256 ") {
            self.phase = Phase::Verifying;
        } else if let Some(id) = line.strip_prefix("Registering ") {
            self.route = id.into();
            self.phase = Phase::Registering;
        } else if let Some((id, _)) = line
            .strip_prefix("Registered ")
            .and_then(|s| s.split_once(" in "))
        {
            self.route = id.into();
        } else if let Some((bytes, total, exact)) = parse_pull_progress(line) {
            if self.exact && !exact {
                return;
            }
            self.exact = exact;
            self.phase = Phase::Downloading;
            if let Some((last, prev)) = self.sample {
                let elapsed = now.duration_since(last).as_secs_f64();
                if bytes < prev {
                    self.speed = None;
                } else if elapsed >= 0.1 && bytes > prev {
                    let rate = (bytes - prev) as f64 / elapsed;
                    self.speed = Some(self.speed.map_or(rate, |old| old * 0.7 + rate * 0.3));
                }
            }
            self.sample = Some((now, bytes));
            self.downloaded = bytes;
            self.total = total;
        }
    }
}

fn parse_pull_progress(line: &str) -> Option<(u64, Option<u64>, bool)> {
    let (body, scale, exact) = if let Some(s) = line.strip_suffix(" bytes") {
        (s, 1, true)
    } else {
        (line.strip_suffix(" MiB")?, 1 << 20, false)
    };
    let number = |s: &str| s.parse::<u64>().ok()?.checked_mul(scale);
    let (done, total) = match body.split_once(if exact { " / " } else { " MiB / " }) {
        Some((a, b)) => (a, Some(number(b).filter(|n| *n > 0)?)),
        None => (body, None),
    };
    Some((number(done)?, total, exact))
}

#[test]
fn transfer_samples_resume_restart_and_file_boundaries() {
    use std::time::Duration;
    let mut p = ActivePull::new("flux2-klein".into(), false);
    let t = Instant::now();
    p.update("File 2/3 · encoder.gguf", t);
    p.update("Downloading encoder.gguf (12 MiB already saved)", t);
    assert_eq!(p.file_label(), "File 2/3 · encoder.gguf");
    assert_eq!(p.progress(), None);
    p.update("  12000000 / 24000000 bytes", t);
    assert_eq!(p.speed, None);
    p.update("14000000 / 24000000 bytes", t + Duration::from_secs(1));
    p.update("13 MiB / 22 MiB", t + Duration::from_secs(1));
    assert_eq!(p.downloaded, 14000000);
    assert!(p.stats().contains("2.0 MB/s · ~0m 05s"));
    p.update("18000000 / 24000000 bytes", t + Duration::from_secs(2));
    assert_eq!(p.speed, Some(2600000.));
    p.update("0 / 24000000 bytes", t + Duration::from_secs(3));
    assert_eq!(p.speed, None);
    p.update("File 3/3 · vae", t);
    assert_eq!(p.progress(), None);
    p.update("Checking vae", t);
    assert_eq!(p.phase, Phase::Checking);
    p.update("Verifying SHA-256 vae", t);
    assert_eq!(p.phase, Phase::Verifying);
    p.update("Registering flux2-klein", t);
    assert!(!p.cancellable());
}

#[test]
fn legacy_unknown_and_invalid_progress() {
    let mut p = ActivePull::new("hf:a/b".into(), false);
    let t = Instant::now();
    p.update("  2 MiB / 8 MiB", t);
    assert_eq!(p.progress(), Some(0.25));
    p.update("9 MiB / 8 MiB", t);
    assert_eq!(p.progress(), Some(1.));
    p.update("400 bytes", t);
    assert_eq!((p.downloaded, p.progress()), (400, None));
    for line in [
        "1 / 0 bytes",
        "-1 / 4 bytes",
        "18446744073709551615 MiB",
        "abc",
        "Ready x (3 bytes)",
    ] {
        assert_eq!(parse_pull_progress(line), None);
    }
}

#[test]
fn completion_requires_the_installed_route_and_modality() {
    use serde_json::json;
    let mut t = ActivePull::new("flux2-klein".into(), false);
    t.phase = Phase::Reloading;
    t.catalog_loaded(&[json!({"id":"flux2-klein","kind":"text","mode":"strict"})]);
    assert_eq!(t.phase, Phase::NeedsReload);
    t.catalog_loaded(&[
        json!({"id":"flux2-klein:fast","base_id":"flux2-klein","kind":"image","mode":"fast"}),
    ]);
    assert_eq!(t.phase, Phase::Ready);
    assert!(!t.active());
    let mut custom = ActivePull::new("hf:acme/test".into(), false);
    custom.update("Registering acme--test", Instant::now());
    custom.phase = Phase::Reloading;
    custom.catalog_loaded(&[json!({"id":"acme--test","kind":"text","mode":"strict"})]);
    assert_eq!(custom.phase, Phase::Ready);
}
