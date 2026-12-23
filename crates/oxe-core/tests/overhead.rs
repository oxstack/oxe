//! Run with --release --test overhead -- --nocapture.
use oxe_core::{receipt::KernelId, tape::*};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    hint::black_box,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    time::Instant,
};
struct Counting;
static ARMED: AtomicBool = AtomicBool::new(false);
static COUNT: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOC: Counting = Counting;
// SAFETY: transparent forwarding to System, using lock-free atomics (no TLS
// initialization inside GlobalAlloc) to count allocations during replay.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if ARMED.load(Ordering::Relaxed) {
            COUNT.fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: unchanged GlobalAlloc layout.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: unchanged allocation and matching layout.
        unsafe { System.dealloc(p, l) }
    }
}
#[inline(never)]
fn work(s: &TapeStep, a: &mut [u8]) -> Result<(), Error> {
    for x in &mut a[..s.operands.len as usize] {
        *x = x.wrapping_add(1);
    }
    Ok(())
}
fn sample(mut run: impl FnMut(), n: usize) -> f64 {
    let start = Instant::now();
    for _ in 0..n {
        run();
    }
    start.elapsed().as_secs_f64() * 1e9 / (n * 32) as f64
}
fn median(xs: &mut [f64]) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}
#[test]
fn replay() {
    for (len, n) in [(1, 20000), (16384, 512)] {
        let operands = Span { offset: 0, len };
        let bounds = [operands];
        let mut b = TapeBuilder::new(&bounds, 32);
        let steps = [TapeStep {
            run: work,
            kernel: KernelId(1.try_into().unwrap()),
            operands,
            scratch: Span::default(),
            wait: 0,
            signal: 0,
            bounds_id: 0,
            receipt_id: 0,
        }; 32];
        for &s in &steps {
            b.push(s).unwrap();
        }
        let tape = black_box(b.build().unwrap());
        let mut a = vec![0; len as usize];
        let mut d = a.clone();
        tape.execute(&mut a).unwrap();
        let before = COUNT.load(Ordering::Relaxed);
        ARMED.store(true, Ordering::Release);
        for _ in 0..1000 {
            tape.execute(&mut a).unwrap();
        }
        ARMED.store(false, Ordering::Release);
        let allocations = COUNT.load(Ordering::Relaxed) - before;
        assert_eq!(allocations, 0);
        a.fill(0);
        let mut direct = [0.; 31];
        let mut replay = direct;
        let mut delta = direct;
        let mut relative = direct;
        for i in 0..direct.len() {
            let mut baseline = || {
                sample(
                    || {
                        for s in black_box(&steps) {
                            work(s, &mut d).unwrap()
                        }
                    },
                    n,
                )
            };
            let mut dispatch = || sample(|| tape.execute(&mut a).unwrap(), n);
            if i % 2 == 0 {
                direct[i] = baseline();
                replay[i] = dispatch()
            } else {
                replay[i] = dispatch();
                direct[i] = baseline()
            }
            delta[i] = replay[i] - direct[i];
            relative[i] = 100. * delta[i] / direct[i];
        }
        assert_eq!(black_box(a), black_box(d));
        let baseline = median(&mut direct);
        let dispatch = median(&mut replay);
        let diff = median(&mut delta);
        // Order statistics 10 and 22 bound the median of 31 paired observations.
        let percent = median(&mut relative);
        println!("{len} bytes, 31 pairs, {allocations} allocations in 32000 steps, medians ns/step direct {baseline:.4} tape {dispatch:.4} paired delta {diff:.4} ({:.3}%), median CI [{:.3}%, {:.3}%]",percent,relative[9],relative[21]);
    }
}
