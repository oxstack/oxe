use std::process::Command;

#[test]
fn native_train_checkpoint_eval() {
    probe();
    let dir = tempfile::tempdir().unwrap();
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_nemo_distill"))
            .current_dir(dir.path())
            .env("RAYON_NUM_THREADS", "2")
            .arg("--synthetic-test")
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    let train = run(&[
        "--qat",
        "--eval-warm-kv",
        "--steps",
        "20",
        "--checkpoint-every",
        "10",
        "--out",
        "student",
    ]);
    assert_eq!(train.matches("verified 6926464 bytes").count(), 2);
    assert!(train.contains("top1=0.00000"));
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
    let eval = run(&["--eval", "student"]);
    assert!(eval.contains("prefix3=1.00000"), "{eval}");
}

// One test in this binary so unrelated tests cannot enter the measurement.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static HEAP: Counting = Counting;
// SAFETY: every request is forwarded unchanged to the same system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: caller supplies the GlobalAlloc layout.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        // SAFETY: p was allocated by System with this layout.
        unsafe { System.dealloc(p, layout) }
    }
}

fn probe() {
    use nemoexp::vdraft_train::{Edge, Trainer, H, V};
    let mut m = Trainer::new((0..V as u32).collect()).unwrap();
    let edges = std::array::from_fn::<_, 3, _>(|i| Edge {
        seed: i as u32,
        top: std::array::from_fn(|j| ((i + j + 1) as u32, -(j as f32))),
    });
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| {
            for qat in [false, true] {
                if qat {
                    m.enable_qat().unwrap()
                }
                let mut step = || m.train(&[0.01; H], &edges, 6, 0.0001).unwrap().unwrap();
                step();
                step();
                let start = ALLOCS.load(Ordering::Relaxed);
                let loss = step();
                let count = ALLOCS.load(Ordering::Relaxed) - start;
                eprintln!("qat={qat} loss={loss} allocations={count}");
                assert_eq!(count, 0);
            }
        });
}
