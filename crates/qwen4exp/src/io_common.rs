use std::{io, ptr};
#[cfg(target_os = "linux")]
pub const DIRECT_FLAG: i32 = libc::O_DIRECT;
#[cfg(target_os = "macos")]
pub const DIRECT_FLAG: i32 = 0;
/// Default `SQPOLL` kernel poll thread idle timeout (ms): stays hot across all 40 layers of an
/// active decode/verify step (inter-layer gap < 3 ms) and sleeps to 0% CPU within ~20 ms of idle.
pub const ROCKET_SQPOLL_IDLE_MS: u32 = 20;

/// Parse `OXE_URING_SQPOLL` (`0`/`false`/`off`/`no` disables; `1`/`auto`/unset enables auto-probe).
pub(crate) fn parse_sqpoll_env(val: Option<&str>) -> bool {
    match val {
        Some(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        None => true,
    }
}

/// Whether `OXE_URING_SQPOLL` allows auto-probing `IORING_SETUP_SQPOLL` (`0` disables; `1`/`auto`/unset enables).
pub fn sqpoll_env_enabled() -> bool {
    let val = std::env::var("OXE_URING_SQPOLL").ok();
    parse_sqpoll_env(val.as_deref())
}

/// Query the current process soft `RLIMIT_MEMLOCK` limit in bytes.
/// Returns `u64::MAX` when unlimited (`RLIM_INFINITY`), or `0` if `getrlimit` fails.
pub fn probe_memlock_limit() -> u64 {
    let mut rl = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: valid pointer to a plain `libc::rlimit` struct.
    if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) } != 0 {
        return 0;
    }
    if rl.rlim_cur == libc::RLIM_INFINITY {
        u64::MAX
    } else {
        rl.rlim_cur
    }
}

/// Optional ring setup (all off = the engine's historical ring).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingOpts {
    /// IORING_SETUP_SQPOLL: a kernel thread submits; `Some(cpu)` also pins it (SQ_AFF)
    pub sqpoll: bool,
    pub sqpoll_cpu: Option<u32>,
    /// SQPOLL thread idle time before it sleeps, ms (0 = kernel default 1000)
    pub sqpoll_idle_ms: u32,
    /// COOP_TASKRUN | SINGLE_ISSUER | DEFER_TASKRUN (completions are posted inside io_uring_enter(GETEVENTS));
    /// ignored with SQPOLL (the kernel refuses the combination)
    pub defer_taskrun: bool,
}

pub struct Arena {
    pub ptr: *mut u8,
    pub len: usize,
}
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    pub fn new(len: usize, prefault: bool) -> io::Result<Arena> {
        const HUGE: usize = 2 << 20;
        let len = len
            .max(4096)
            .checked_next_multiple_of(HUGE)
            .filter(|&n| n <= isize::MAX as usize - HUGE)
            .ok_or(io::ErrorKind::InvalidInput)?;
        // FD-5: map len + 2 MB and trim both ends so the arena starts on a 2 MB boundary: every 2 MB of it can be a
        // transparent huge page (mmap only guarantees 4 KiB alignment, which left the first/last partial 2 MB as 4 KiB pages)
        // SAFETY: anonymous private mapping.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len + HUGE,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        // 2 MiB-aligned arena by default so MADV_HUGEPAGE backs 1.8 MiB expert slots with real 2 MiB THPs
        // (eliminating dTLB thrash on 12-16 GiB expert arenas); FLASH_ARENA_ALIGN2M=0 disables alignment.
        let align = std::env::var("FLASH_ARENA_ALIGN2M")
            .map(|v| v != "0")
            .unwrap_or(true);
        let start = if align {
            (raw as usize).div_ceil(HUGE) * HUGE
        } else {
            raw as usize
        };
        let head = start - raw as usize;
        let tail = HUGE - head;
        // SAFETY: trimming the unused ends of our own mapping.
        unsafe {
            if head > 0 {
                libc::munmap(raw, head);
            }
            if tail > 0 {
                libc::munmap((start + len) as *mut libc::c_void, tail);
            }
        }
        let p = start as *mut libc::c_void;
        // SAFETY: advisory on our mapping.
        #[cfg(target_os = "linux")]
        unsafe {
            libc::madvise(p, len, libc::MADV_HUGEPAGE)
        };
        let a = Arena {
            ptr: p as *mut u8,
            len,
        };
        if prefault {
            // touch every 4 KiB page so the timing loop never page-faults
            for off in (0..len).step_by(4096) {
                // SAFETY: inside the mapping.
                unsafe { ptr::write_volatile(a.ptr.add(off), 0) };
            }
        }
        Ok(a)
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // SAFETY: our mapping.
        unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
    }
}

pub fn open_direct(path: &std::path::Path) -> io::Result<i32> {
    use std::os::fd::IntoRawFd;
    open_direct_file(path).map(IntoRawFd::into_raw_fd)
}

pub fn open_direct_file(path: &std::path::Path) -> io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(DIRECT_FLAG)
        .open(path)
}

// Shared with Nemo's anonymous expert cache.
#[cfg(target_os = "linux")]
pub use sched::thp::collapse_hugepages_bounded;

#[cfg(all(test, target_os = "linux"))]
#[test]
fn bounded_collapse_preserves_arena() {
    use std::time::Duration;
    let a = Arena::new(6 << 20, true).unwrap();
    let p = a.ptr.wrapping_add(a.ptr.align_offset(2 << 20));
    let len = 4 << 20;
    // SAFETY: even with alignment disabled, four aligned MiB fit in this live mapping.
    unsafe {
        p.write(42);
        assert_eq!(
            collapse_hugepages_bounded(p, len, Duration::ZERO).attempted_bytes,
            0
        );
        assert_eq!(
            collapse_hugepages_bounded(p.add(1), len - 2, Duration::from_secs(1)).attempted_bytes,
            0
        );
        let stats = collapse_hugepages_bounded(p, len, Duration::from_millis(1500));
        assert_eq!(stats.attempted_bytes, len);
        assert!(stats.collapsed_bytes == 0 || stats.collapsed_bytes == len);
        assert!(!stats.unsupported || stats.collapsed_bytes == 0);
        assert_eq!(p.read(), 42);
    }
}
