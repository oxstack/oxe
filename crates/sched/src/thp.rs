//! Best-effort recovery for populated anonymous expert mappings on Linux.
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::{Duration, Instant};

const HUGE: usize = 2 << 20;
const MADV_COLLAPSE: libc::c_int = 25; // Linux 6.1+
const BUDGET: Duration = Duration::from_millis(1500);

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
    pub elapsed_ms: u128,
    pub unsupported: bool,
}

pub struct Pass<'a> {
    start: Instant,
    budget: Duration,
    cancel: &'a AtomicBool,
    oom: u8,
    stats: Stats,
}

impl<'a> Pass<'a> {
    fn new(budget: Duration, cancel: &'a AtomicBool) -> Self {
        Self {
            start: Instant::now(),
            budget,
            cancel,
            oom: 0,
            stats: Stats::default(),
        }
    }

    pub fn stopped(&self) -> bool {
        self.stats.unsupported
            || self.oom >= 3
            || self.cancel.load(Ordering::Relaxed)
            || self.start.elapsed() >= self.budget
    }

    /// # Safety
    /// The populated anonymous range must remain mapped throughout this call.
    pub unsafe fn collapse(&mut self, ptr: *mut u8, len: usize) {
        let Some(mut pos) = ptr.addr().checked_next_multiple_of(HUGE) else {
            return;
        };
        let Some(limit) = ptr.addr().checked_add(len) else {
            return;
        };
        let end = limit / HUGE * HUGE;
        while pos < end && !self.stopped() {
            let n = (end - pos).min(32 << 20);
            self.stats.attempted_bytes += n;
            // SAFETY: aligned interior of the caller's live mapping. Advice preserves contents.
            if unsafe { libc::madvise(ptr.with_addr(pos).cast(), n, MADV_COLLAPSE) } == 0 {
                self.stats.collapsed_bytes += n;
                self.oom = 0;
            } else {
                match std::io::Error::last_os_error().raw_os_error() {
                    Some(libc::EINVAL | libc::ENOSYS | libc::EPERM) => {
                        self.stats.unsupported = true
                    }
                    Some(libc::ENOMEM) => self.oom += 1,
                    _ => self.oom = 0, // EBUSY, EAGAIN, etc. Skip without retrying.
                }
            }
            pos += n;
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
                eprintln!(
                    "{name}-thp: collapsed {}/{} MiB in {} ms{}",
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
