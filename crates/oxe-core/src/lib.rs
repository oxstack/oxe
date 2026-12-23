//! Backend-independent planning, admission and replay primitives.
#![forbid(unsafe_code)]
pub mod calibrate;
pub mod config;
pub mod layer_stream;
pub mod lazy_multimodal;
pub mod leviathan;
pub mod memory;
pub mod plan;
pub mod receipt;
pub mod spec_policy;
pub mod state;
pub mod tape;
pub mod telemetry;
pub mod token_heal;
pub mod verify_forest;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Mode {
    #[default]
    Strict,
    Fast,
    Turbo,
}

/// Reserve process-unique handles so a late fence or worker response cannot
/// accidentally resolve against a replacement owner. No ID reuse on overflow.
fn reserve_ids(count: u64) -> Option<u64> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut start = NEXT.load(Relaxed);
    loop {
        let end = start.checked_add(count)?;
        match NEXT.compare_exchange_weak(start, end, Relaxed, Relaxed) {
            Ok(_) => return Some(start),
            Err(next) => start = next,
        }
    }
}

pub mod concurrency;
pub mod hot_checkpoint;
pub mod prefill_batch;
pub mod prefix_hash;
