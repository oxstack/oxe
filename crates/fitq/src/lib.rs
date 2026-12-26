// SPDX-License-Identifier: MIT
//! FITQ containers and native ARM64 A8 projections. Mapped files must remain immutable.
pub mod activation;
pub mod code;
pub mod container_v1;
pub mod container_v2;
pub mod cpu;
pub mod descriptor;
pub mod dflash;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod metal;
pub mod mmap_vq;
pub mod pack;
pub mod rco;
pub mod reference;
pub mod rotation;
pub mod state;
mod validate;
pub mod counters {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SCALAR_FALLBACKS: AtomicU64 = AtomicU64::new(0);
    pub fn record_fallback() {
        SCALAR_FALLBACKS.fetch_add(1, Ordering::Relaxed);
        sched::forbid_fallback("FITQ projection");
    }
    pub fn scalar_fallbacks() -> u64 {
        SCALAR_FALLBACKS.load(Ordering::Relaxed)
    }
}
pub type Result<T> = std::io::Result<T>;
fn invalid() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "invalid or unsupported FITQ data",
    )
}
fn check(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid())
    }
}
#[cfg(test)]
mod container_tests;
#[cfg(test)]
mod tests;
