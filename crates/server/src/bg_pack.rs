//! One low-priority worker. Foreground admission never waits for storage.
use oxw::{oxf3::*, packer};
use std::{
    fs::File,
    io,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering::SeqCst},
        Arc,
    },
    thread,
    time::Duration,
};
static STATE: AtomicU8 = AtomicU8::new(0);
pub fn state() -> &'static str {
    ["idle", "packing", "paused", "ready", "failed", "cancelled"][STATE.load(SeqCst) as usize]
}
struct Gate {
    active: Arc<AtomicUsize>,
    stop: AtomicBool,
    state: AtomicU8,
}
impl Gate {
    fn check(&self) -> io::Result<()> {
        loop {
            if self.stop.load(SeqCst) {
                return Err(io::ErrorKind::Interrupted.into());
            }
            if self.active.load(SeqCst) == 0 && crate::http::admissions() == 0 {
                self.set(1);
                return Ok(());
            }
            self.set(2);
            thread::park_timeout(Duration::from_millis(10));
        }
    }
    fn set(&self, s: u8) {
        self.state.store(s, SeqCst);
        STATE.store(s, SeqCst);
    }
}
pub struct BgOxfPacker {
    gate: Arc<Gate>,
    worker: thread::JoinHandle<()>,
}
impl BgOxfPacker {
    pub fn start(model: String, active: Arc<AtomicUsize>) -> io::Result<Self> {
        let gate = Arc::new(Gate {
            active,
            stop: false.into(),
            state: 0.into(),
        });
        let g = gate.clone();
        let worker = thread::Builder::new().name("oxf3".into()).spawn(move || {
            #[cfg(target_os = "linux")]
            let _ = rustix::process::nice(15);
            let dir = oxe_control::settings::config().with_file_name("oxf3");
            let result = run(&g, Path::new(&model), &dir);
            g.set(if g.stop.load(SeqCst) {
                5
            } else {
                result.unwrap_or(4)
            });
        })?;
        Ok(Self { gate, worker })
    }
    pub fn cancel(&self) {
        self.gate.stop.store(true, SeqCst);
        self.worker.thread().unpark();
    }
    pub fn shutdown(self) {
        self.cancel();
        let _ = self.worker.join();
    }
}
fn run(g: &Gate, model: &Path, dir: &Path) -> oxw::Result<u8> {
    g.check()?;
    if dir.is_dir() {
        packer::recover(dir)?;
    }
    let Some(route) = crate::routing::current() else {
        return Ok(0);
    };
    let Some(t) = route.panel.clone() else {
        return Ok(0);
    };
    let Some((layout, cost)) = eligible(crate::routing::policy(), route.forecast) else {
        return Ok(0);
    };
    pack_tiles(g, model, dir, t, layout, cost)
}

/// A validated plan must select an accelerator layout and recover the
/// packing cost before the worker spends any I/O hashing source weights.
pub fn eligible(
    policy: Option<oxe_ir::router::AutoRoutePolicy>,
    forecast: Option<oxe_core::calibrate::PackForecast>,
) -> Option<(Layout, packer::Forecast)> {
    let layout = match policy?.prefill {
        oxe_ir::plan::BackendKind::Gpu => Layout::GpuVec4Aligned,
        oxe_ir::plan::BackendKind::Npu => Layout::HmxV73Tile,
        _ => return None,
    };
    let f = forecast?;
    let cost = packer::Forecast {
        expected_reuse: f.expected_reuse,
        saved_ms_per_run: f.saved_ms_per_run,
        pack_ms: f.pack_ms,
    };
    profitable(cost).then_some((layout, cost))
}

fn profitable(cost: packer::Forecast) -> bool {
    packer::should_pack(
        cost.expected_reuse,
        cost.saved_ms_per_run,
        cost.pack_ms,
        0,
        0,
    )
}

fn pack_tiles(
    g: &Gate,
    model: &Path,
    dir: &Path,
    t: Tensor,
    layout: Layout,
    cost: packer::Forecast,
) -> oxw::Result<u8> {
    // Only spend an entire source hash when calibration forecasts a win.
    if !profitable(cost) {
        return Ok(0);
    }
    g.check()?;
    std::fs::create_dir_all(dir)?;
    let file = File::open(model)?;
    let len = file.metadata()?.len();
    let mut source = Source::bind_idle(file, || g.check())?;
    let digest = source.digest();
    let mut root = Oxf3Root {
        magic: MAGIC,
        version: VERSION,
        endian: ENDIAN,
        source: SourceKind::Gguf,
        source_digest: digest,
        source_bytes: len,
        graph_id: digest,
        tokenizer_id: digest,
        tensors: vec![t],
        companions: vec![],
        variant: Oxf3Variant {
            layout,
            isa_flags: 0,
            kernel_abi: 1,
            provenance: Provenance::Reversible,
            working_set_bytes: 256 << 10,
        },
        extent: Oxf3Extent::rows(0, 0, 0, 32, 4096),
    };
    // Bounded independent tiles. Keep the directory and temporary memory small.
    for i in 0..(root.tensors[0].shape[1] / 32).min(64) {
        root.extent.first_row = i * 32;
        if packer::publish_idle(dir, &mut source, root.clone(), cost, 64 << 20, || g.check())?
            .is_none()
        {
            return Ok(0);
        }
    }
    Ok(3)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preempt_resume_cancel() {
        let g = Arc::new(Gate {
            active: Arc::new(0.into()),
            stop: false.into(),
            state: 0.into(),
        });
        g.check().unwrap();
        for cancel in [false, true] {
            g.active.store(1, SeqCst);
            let b = g.clone();
            let w = thread::spawn(move || b.check());
            let start = std::time::Instant::now();
            while g.state.load(SeqCst) != 2 {
                assert!(start.elapsed() < Duration::from_secs(3));
                thread::yield_now()
            }
            assert!(!w.is_finished());
            if cancel {
                g.stop.store(true, SeqCst)
            } else {
                g.active.store(0, SeqCst)
            }
            w.thread().unpark();
            assert_eq!(w.join().unwrap().is_err(), cancel);
        }
    }
    #[test]
    fn idle_tiles_survive_restart() {
        let base = tempfile::tempdir().unwrap();
        let dir = base.path().join("panels");
        let model = base.path().join("source");
        std::fs::write(&model, vec![1; 144 * 64]).unwrap();
        let gate = Gate {
            active: Arc::new(0.into()),
            stop: false.into(),
            state: 0.into(),
        };
        let t = Tensor {
            name: "gate".into(),
            offset: 0,
            bytes: 144 * 64,
            shape: [1, 64, 256],
            dtype: Dtype::Q4K,
        };
        let cost = packer::Forecast {
            expected_reuse: 5,
            saved_ms_per_run: 1.,
            pack_ms: 2.,
        };
        for _ in 0..2 {
            assert_eq!(
                pack_tiles(&gate, &model, &dir, t.clone(), Layout::HmxV73Tile, cost).unwrap(),
                3
            );
            let digest = Source::bind(File::open(&model).unwrap()).unwrap().digest();
            let mut rows = Vec::new();
            for file in std::fs::read_dir(&dir).unwrap() {
                let path = file.unwrap().path();
                assert_eq!(path.extension().unwrap(), "oxf3");
                let root = packer::verify(&mut File::open(path).unwrap(), digest)
                    .unwrap()
                    .0;
                assert!(root.extent.crc32.is_some());
                rows.push(root.extent.first_row);
            }
            rows.sort();
            assert_eq!(rows, [0, 32]);
        }
    }
    #[test]
    fn shutdown_while_busy() {
        BgOxfPacker::start(String::new(), Arc::new(1.into()))
            .unwrap()
            .shutdown();
    }
}
