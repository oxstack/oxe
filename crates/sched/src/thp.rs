//! Best-effort recovery for populated anonymous expert mappings on Linux.
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

const HUGE: usize = 2 << 20;
const WINDOW: usize = 32 << 20;
const MADV_COLLAPSE: libc::c_int = 25; // Linux 6.1+
const BUDGET: Duration = Duration::from_millis(3000);

pub fn enabled(bytes: usize) -> bool {
    eligible(bytes, std::env::var("OXE_THP_COLLAPSE").ok().as_deref())
}

fn eligible(bytes: usize, mode: Option<&str>) -> bool {
    match mode.map(str::trim) {
        Some(v) if v.eq_ignore_ascii_case("off") => false,
        Some(v) if v.eq_ignore_ascii_case("on") => bytes >= HUGE,
        _ => bytes >= 64 << 20,
    }
}

#[derive(Default, Debug)]
pub struct Stats {
    pub attempted_bytes: usize,
    /// Successful chunks include pages already backed by THPs.
    pub collapsed_bytes: usize,
    /// Individual PMDs that returned ENOMEM, excluding bulk retries.
    pub oom_bytes: usize,
    pub elapsed_ms: u128,
    pub unsupported: bool,
}

pub struct Pass<'a> {
    start: Instant,
    budget: Duration,
    cancel: &'a AtomicBool,
    stats: Stats,
}

impl<'a> Pass<'a> {
    fn new(budget: Duration, cancel: &'a AtomicBool) -> Self {
        Self {
            start: Instant::now(),
            budget,
            cancel,
            stats: Stats::default(),
        }
    }

    pub fn stopped(&self) -> bool {
        self.stats.unsupported
            || self.cancel.load(Ordering::Relaxed)
            || self.start.elapsed() >= self.budget
    }

    /// # Safety
    /// The populated anonymous range must remain mapped throughout this call.
    pub unsafe fn collapse(&mut self, ptr: *mut u8, len: usize) {
        self.scan(ptr.addr(), len, |pos, n| {
            // SAFETY: aligned interior of the caller's live mapping. Advice preserves contents.
            if unsafe { libc::madvise(ptr.with_addr(pos).cast(), n, MADV_COLLAPSE) } == 0 {
                Ok(())
            } else {
                Err(std::io::Error::last_os_error()
                    .raw_os_error()
                    .unwrap_or_default())
            }
        });
    }

    fn scan(
        &mut self,
        start: usize,
        len: usize,
        mut advise: impl FnMut(usize, usize) -> Result<(), i32>,
    ) {
        let Some(mut pos) = start.checked_next_multiple_of(HUGE) else {
            return;
        };
        let Some(limit) = start.checked_add(len) else {
            return;
        };
        let end = limit / HUGE * HUGE;
        while pos < end && !self.stopped() {
            let n = (end - pos).min(WINDOW);
            self.stats.attempted_bytes += n;
            match advise(pos, n) {
                // Bulk advice can partially succeed. Recheck each PMD once
                // without charging the same window twice.
                Err(libc::ENOMEM | libc::EAGAIN | libc::EBUSY) if n > HUGE => {
                    for page in (pos..pos + n).step_by(HUGE) {
                        if self.stopped() {
                            return;
                        }
                        self.record(HUGE, advise(page, HUGE));
                    }
                }
                result => self.record(n, result),
            }
            pos += n;
        }
    }

    fn record(&mut self, bytes: usize, result: Result<(), i32>) {
        match result {
            Ok(()) => self.stats.collapsed_bytes += bytes,
            Err(libc::EINVAL | libc::ENOSYS | libc::EPERM) => self.stats.unsupported = true,
            Err(libc::ENOMEM) => self.stats.oom_bytes += bytes,
            Err(_) => {}
        }
    }

    fn finish(mut self) -> Stats {
        self.stats.elapsed_ms = self.start.elapsed().as_millis();
        self.stats
    }
}

/// # Safety
/// The populated anonymous range must remain mapped throughout this call.
pub unsafe fn collapse_hugepages_bounded(ptr: *mut u8, len: usize, budget: Duration) -> Stats {
    let cancel = AtomicBool::new(false);
    let mut pass = Pass::new(budget, &cancel);
    // SAFETY: same mapping contract as the caller.
    unsafe { pass.collapse(ptr, len) };
    pass.finish()
}

/// A single syscall can exceed the deadline. Keep it off the startup thread
/// and join before discarding pages, closing source descriptors or unmapping.
pub struct Worker {
    cancel: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Worker {
    pub fn start(
        name: &'static str,
        run: impl FnOnce(&mut Pass<'_>) + Send + 'static,
    ) -> Option<Self> {
        let cancel = Arc::new(AtomicBool::new(false));
        let flag = cancel.clone();
        let handle = std::thread::Builder::new()
            .name(format!("{name}-thp"))
            .spawn(move || {
                let mut pass = Pass::new(BUDGET, &flag);
                run(&mut pass);
                let s = pass.finish();
                let oom = if s.oom_bytes == 0 {
                    String::new()
                } else {
                    format!(" (oom {})", s.oom_bytes / HUGE)
                };
                eprintln!(
                    "{name}-thp: collapsed {}/{} MiB in {} ms{oom}{}",
                    s.collapsed_bytes >> 20,
                    s.attempted_bytes >> 20,
                    s.elapsed_ms,
                    if s.unsupported { " (unsupported)" } else { "" }
                );
            })
            .ok()?;
        Some(Self {
            cancel,
            handle: Some(handle),
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[test]
fn collapse_policy() {
    assert!(!eligible(64 << 20, Some(" OFF ")));
    assert!(eligible(HUGE, Some("on")));
    assert!(!eligible(HUGE, Some("auto")));
    assert!(eligible(64 << 20, None));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_window_uses_one_call() {
        let cancel = AtomicBool::new(false);
        let mut pass = Pass::new(Duration::MAX, &cancel);
        let mut calls = Vec::new();
        pass.scan(1, WINDOW + 2 * HUGE - 2, |pos, n| {
            calls.push((pos, n));
            Ok(())
        });
        assert_eq!(calls, [(HUGE, WINDOW)]);
        assert_eq!(pass.stats.attempted_bytes, WINDOW);
        assert_eq!(pass.stats.collapsed_bytes, WINDOW);
        assert_eq!(pass.stats.oom_bytes, 0);
    }

    #[test]
    fn fragmented_windows_resume_bulk_scan() {
        let cancel = AtomicBool::new(false);
        let mut pass = Pass::new(Duration::MAX, &cancel);
        let mut pages = Vec::new();
        let mut windows = Vec::new();
        pass.scan(0, 3 * WINDOW, |pos, n| {
            if n == WINDOW {
                windows.push(pos);
                if pos == 2 * WINDOW {
                    return Ok(());
                }
            } else {
                assert_eq!(n, HUGE);
                pages.push(pos);
                // One failed PMD in the first window, then a whole
                // window of consecutive ENOMEMs before a healthy one.
                if pos < WINDOW && pos != 5 * HUGE {
                    return Ok(());
                }
            }
            Err(libc::ENOMEM)
        });
        assert_eq!(windows, [0, WINDOW, 2 * WINDOW]);
        assert!(pages.into_iter().eq((0..2 * WINDOW).step_by(HUGE)));
        assert_eq!(pass.stats.attempted_bytes, 3 * WINDOW);
        assert_eq!(pass.stats.collapsed_bytes, 15 * HUGE + WINDOW);
        assert_eq!(pass.stats.oom_bytes, HUGE + WINDOW);
        assert!(!pass.stopped());
    }

    #[test]
    fn transient_errors_split_short_tail_once() {
        for error in [libc::ENOMEM, libc::EAGAIN, libc::EBUSY] {
            let cancel = AtomicBool::new(false);
            let mut pass = Pass::new(Duration::MAX, &cancel);
            let mut calls = Vec::new();
            pass.scan(0, 2 * HUGE, |pos, n| {
                calls.push((pos, n));
                if n > HUGE {
                    Err(error)
                } else {
                    Ok(())
                }
            });
            assert_eq!(calls, [(0, 2 * HUGE), (0, HUGE), (HUGE, HUGE)]);
            assert_eq!(pass.stats.attempted_bytes, 2 * HUGE);
            assert_eq!(pass.stats.collapsed_bytes, 2 * HUGE);
            assert_eq!(pass.stats.oom_bytes, 0);
        }
    }

    #[test]
    fn unsupported_stops_bulk_and_fallback() {
        for error in [libc::EINVAL, libc::ENOSYS, libc::EPERM] {
            for fallback in [false, true] {
                let cancel = AtomicBool::new(false);
                let mut pass = Pass::new(Duration::MAX, &cancel);
                let mut calls = 0;
                pass.scan(0, 2 * WINDOW, |_, n| {
                    calls += 1;
                    if fallback && n > HUGE {
                        Err(libc::EBUSY)
                    } else {
                        Err(error)
                    }
                });
                assert!(pass.stats.unsupported);
                assert_eq!(calls, if fallback { 2 } else { 1 });
                assert_eq!(pass.stats.attempted_bytes, WINDOW);
            }
        }
    }

    #[test]
    fn cancel_between_pages_and_expired_budget_stop_advice() {
        let cancel = AtomicBool::new(false);
        let mut pass = Pass::new(Duration::ZERO, &cancel);
        pass.scan(0, WINDOW, |_, _| panic!("expired"));
        assert_eq!(pass.stats.attempted_bytes, 0);

        let mut pass = Pass::new(Duration::MAX, &cancel);
        pass.scan(0, 2 * WINDOW, |pos, n| {
            assert_eq!(pos, 0);
            if n > HUGE {
                return Err(libc::ENOMEM);
            }
            cancel.store(true, Ordering::Relaxed);
            Ok(())
        });
        assert_eq!(pass.stats.attempted_bytes, WINDOW);
        assert_eq!(pass.stats.collapsed_bytes, HUGE);
    }
}
