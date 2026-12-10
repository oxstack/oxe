//! Thread-zero host timing inside prefill callbacks. No clock reads when disabled.
use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OXE_PHASE_PROF").as_deref() == Some("1".as_ref()))
}

pub(crate) fn blocked(barrier: bool, elapsed: Duration) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        extern "C" {
            fn fg_phase_blocked(barrier: bool, ns: u64);
        }
        fg_phase_blocked(barrier, elapsed.as_nanos() as u64);
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (barrier, elapsed);
}

#[inline]
pub(crate) fn measure<T>(leader: bool, barrier: bool, f: impl FnOnce() -> T) -> T {
    if leader && enabled() {
        let start = Instant::now();
        let result = f();
        blocked(barrier, start.elapsed());
        result
    } else {
        f()
    }
}
