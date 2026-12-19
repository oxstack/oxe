//! Process-wide MTP probes include Rayon workers. STQ checks only the calling thread.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
};
struct Probe;
pub(crate) static ACTIVE: AtomicBool = AtomicBool::new(false);
pub(crate) static COUNT: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static PROBE: Probe = Probe;
// SAFETY: forward unchanged allocation requests and matching frees to System.
unsafe impl GlobalAlloc for Probe {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        LOCAL.with(|n| n.set(n.get().wrapping_add(1)));
        if ACTIVE.load(Relaxed) {
            COUNT.fetch_add(1, Relaxed);
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
thread_local! {static LOCAL: Cell<usize> = const { Cell::new(0) };}
pub(crate) fn local_count() -> usize {
    LOCAL.with(Cell::get)
}
