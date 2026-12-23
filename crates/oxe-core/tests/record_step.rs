//! Standalone test process so unrelated tests cannot skew the counter.
use oxe_core::{receipt::StepPhases, telemetry::TelemetryRing};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};
struct Count;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOC: Count = Count;
// SAFETY: every operation delegates unchanged to the same system allocator.
unsafe impl GlobalAlloc for Count {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[test]
fn record_step() {
    let ring = TelemetryRing::new();
    let p = StepPhases {
        attn: 100,
        ..Default::default()
    };
    let n = 500_000;
    let start = Instant::now();
    let before = ALLOCS.load(Relaxed);
    for i in 1..=n {
        ring.record_step(i, 1000, std::hint::black_box(p));
    }
    let allocations = ALLOCS.load(Relaxed) - before;
    let ns = start.elapsed().as_nanos() as f64 / n as f64;
    eprintln!("record_step: {ns:.2} ns/token, {allocations} allocations");
    assert_eq!(allocations, 0);
    if !cfg!(debug_assertions) {
        assert!(ns < 1000.);
    }
}
