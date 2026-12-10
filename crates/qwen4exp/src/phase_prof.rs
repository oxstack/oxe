//! Thread-zero host timing inside prefill callbacks. No clock reads when disabled.
use std::sync::OnceLock;
use std::time::{Duration, Instant};

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OXE_PHASE_PROF").as_deref() == Some("1".as_ref()))
}

#[cfg(target_os = "linux")]
fn cpu_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

#[cfg(not(target_os = "linux"))]
fn cpu_ns() -> u64 {
    0
}

fn blocked(barrier: bool, elapsed: Duration, cpu: u64) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        extern "C" {
            fn fg_phase_blocked(barrier: bool, ns: u64, cpu_ns: u64);
        }
        fg_phase_blocked(barrier, elapsed.as_nanos() as u64, cpu);
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (barrier, elapsed, cpu);
}

#[inline]
pub(crate) fn measure<T>(leader: bool, barrier: bool, f: impl FnOnce() -> T) -> T {
    if leader && enabled() {
        let start = Instant::now();
        let cpu = cpu_ns();
        let result = f();
        blocked(barrier, start.elapsed(), cpu_ns() - cpu);
        result
    } else {
        f()
    }
}
