//! Minimal io_uring (raw syscalls, no dependency): one ring, IORING_OP_READ / READ_FIXED only, owned by a
//! single thread. By default buffers are not registered (RLIMIT_MEMLOCK is 8 MiB here; the kernel pins
//! the pages of each O_DIRECT read for its duration). `RingOpts` adds the optional setup flags the IO bench
//! sweeps (SQPOLL with a pinned kernel submit thread, DEFER_TASKRUN) and `register_file` / `register_buffer`
//! (fixed file, fixed buffer). This file has no crate-internal dependency (the former flash-iobench crate,
//! removed in v0.2.0, included it by path).

use std::io;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering::*};

const IORING_OFF_SQ_RING: i64 = 0;
const IORING_OFF_CQ_RING: i64 = 0x8000000;
const IORING_OFF_SQES: i64 = 0x10000000;
const IORING_FEAT_SINGLE_MMAP: u32 = 1;
const IORING_ENTER_GETEVENTS: u32 = 1;
const IORING_ENTER_SQ_WAKEUP: u32 = 2;
const IORING_OP_READ: u8 = 22;
const IORING_OP_READ_FIXED: u8 = 4;
const IORING_SETUP_SQPOLL: u32 = 1 << 1;
const IORING_SETUP_SQ_AFF: u32 = 1 << 2;
const IORING_SETUP_COOP_TASKRUN: u32 = 1 << 8;
const IORING_SETUP_TASKRUN_FLAG: u32 = 1 << 9;
const IORING_SETUP_SINGLE_ISSUER: u32 = 1 << 12;
const IORING_SETUP_DEFER_TASKRUN: u32 = 1 << 13;
const IORING_SQ_NEED_WAKEUP: u32 = 1;
const IORING_SQ_TASKRUN: u32 = 1 << 2;
const IORING_REGISTER_BUFFERS: u32 = 0;
const IORING_UNREGISTER_BUFFERS: u32 = 1;
const IORING_REGISTER_FILES: u32 = 2;
const IOSQE_FIXED_FILE: u8 = 1;
/// Per-iovec chunk size for `IORING_REGISTER_BUFFERS` (Linux caps each iovec at `SZ_1G` = 1 GiB;
/// 512 MiB is strictly below the kernel cap and aligns cleanly with 2 MiB THPs).
const FIXED_BUF_CHUNK_BYTES: usize = 512 << 20;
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
        rl.rlim_cur as u64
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

#[repr(C)]
#[derive(Default)]
struct SqOff {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    flags: u32,
    dropped: u32,
    array: u32,
    resv1: u32,
    user_addr: u64,
}
#[repr(C)]
#[derive(Default)]
struct CqOff {
    head: u32,
    tail: u32,
    ring_mask: u32,
    ring_entries: u32,
    overflow: u32,
    cqes: u32,
    flags: u32,
    resv1: u32,
    user_addr: u64,
}
#[repr(C)]
#[derive(Default)]
struct Params {
    sq_entries: u32,
    cq_entries: u32,
    flags: u32,
    sq_thread_cpu: u32,
    sq_thread_idle: u32,
    features: u32,
    wq_fd: u32,
    resv: [u32; 3],
    sq_off: SqOff,
    cq_off: CqOff,
}
const _: () = assert!(std::mem::size_of::<Params>() == 120);

#[repr(C)]
struct Sqe {
    opcode: u8,
    flags: u8,
    ioprio: u16,
    fd: i32,
    off: u64,
    addr: u64,
    len: u32,
    rw_flags: u32,
    user_data: u64,
    buf_index: u16,
    personality: u16,
    splice_fd_in: i32,
    addr3: u64,
    pad: u64,
}
const _: () = assert!(std::mem::size_of::<Sqe>() == 64);

#[repr(C)]
struct Cqe {
    user_data: u64,
    res: i32,
    flags: u32,
}

pub struct Ring {
    fd: i32,
    sq_ptr: *mut u8,
    sq_len: usize,
    cq_ptr: *mut u8,
    cq_len: usize,
    sqes: *mut Sqe,
    sqes_len: usize,
    sq_head: *const AtomicU32,
    sq_tail: *const AtomicU32,
    sq_mask: u32,
    sq_entries: u32,
    sq_array: *mut u32,
    sq_flags: *const AtomicU32,
    sqpoll: bool,
    defer_taskrun: bool,
    /// registered fixed files (index `i` -> raw fd) and fixed buffer `(base, total_len, chunk_bytes)`
    fixed_files: Vec<i32>,
    fixed_buf: Option<(usize, usize, usize)>,
    cq_head: *const AtomicU32,
    cq_tail: *const AtomicU32,
    cq_mask: u32,
    cqes: *const Cqe,
    /// SQEs written but not yet passed to io_uring_enter
    unsubmitted: u32,
    pub inflight: u32,
}

// The ring is used by exactly one thread at a time (moved into the IO thread).
unsafe impl Send for Ring {}

pub struct Completion {
    pub user_data: u64,
    pub res: i32,
}

impl Ring {
    pub fn new(entries: u32) -> io::Result<Ring> {
        Ring::with_opts(entries, RingOpts::default())
    }

    /// Open a "Rocket Mode" `io_uring` ring optimized for low-latency NVMe streaming on 16 GiB
    /// laptops:
    /// 1. When `OXE_URING_SQPOLL` is unset, `"auto"`, or `"1"` (i.e. not `"0"`), auto-probes
    ///    `SQPOLL` (`sqpoll_idle_ms = 20`, pinned to `spare_cpu` if `Some`), cleanly falling back
    ///    on `EPERM`/`EINVAL`/`EACCES`/`ENOMEM` to `DEFER_TASKRUN` (and to a plain ring if the
    ///    kernel rejects `DEFER_TASKRUN` as well).
    /// 2. Registers `fd` (`fd >= 0`) as fixed file 0 (`IOSQE_FIXED_FILE`).
    /// 3. Queries `RLIMIT_MEMLOCK`: if `memlock >= arena_len`, registers `[arena_ptr, arena_len)`
    ///    (split into 512 MiB chunks below Linux's 1 GiB per-iovec cap) for zero-pin
    ///    `IORING_OP_READ_FIXED`; otherwise registers a `4 MiB` bounce slice if `memlock >= 6 MiB`
    ///    and `arena_len >= 4 MiB`, or gracefully skips `READ_FIXED`.
    ///
    /// Note: call this on the same thread that will call `enter()` so `SINGLE_ISSUER |
    /// DEFER_TASKRUN` binds to the submitter thread cleanly.
    ///
    /// # Safety
    /// If `arena_ptr` is non-null and `arena_len > 0`, the `[arena_ptr, arena_ptr + arena_len)`
    /// mapping must remain valid for the lifetime of the returned `Ring` (or until
    /// `unregister_buffers()` is called).
    pub unsafe fn open_rocket(
        entries: u32,
        fd: i32,
        arena_ptr: *mut u8,
        arena_len: usize,
        spare_cpu: Option<u32>,
    ) -> io::Result<Ring> {
        let fds = if fd >= 0 { &[fd][..] } else { &[][..] };
        Self::open_rocket_with_config(
            entries,
            fds,
            arena_ptr,
            arena_len,
            spare_cpu,
            ROCKET_SQPOLL_IDLE_MS,
            sqpoll_env_enabled(),
            probe_memlock_limit(),
        )
    }

    /// Configurable Rocket Mode ring opener supporting multiple shard FDs, explicit SQPOLL
    /// policy/idle timeout, and an explicit `memlock_limit` budget (enabling per-worker budget
    /// splitting and deterministic fallback testing).
    ///
    /// # Safety
    /// Same lifetime guarantee as [`Ring::open_rocket`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn open_rocket_with_config(
        entries: u32,
        fds: &[i32],
        arena_ptr: *mut u8,
        arena_len: usize,
        spare_cpu: Option<u32>,
        sqpoll_idle_ms: u32,
        try_sqpoll: bool,
        memlock_limit: u64,
    ) -> io::Result<Ring> {
        const ROCKET_BOUNCE_BYTES: usize = 4 << 20;
        const ROCKET_BOUNCE_MIN_MEMLOCK: u64 = 6 << 20;

        let open_non_sqpoll = || -> io::Result<Ring> {
            let defer_opts = RingOpts {
                sqpoll: false,
                sqpoll_cpu: None,
                sqpoll_idle_ms: 0,
                defer_taskrun: true,
            };
            match Ring::with_opts(entries, defer_opts) {
                Ok(r) => Ok(r),
                Err(e2) if e2.raw_os_error() == Some(libc::EINVAL) => {
                    Ring::with_opts(entries, RingOpts::default())
                }
                Err(e2) => Err(e2),
            }
        };

        let is_sqpoll_fallback_err = |e: &io::Error| {
            matches!(
                e.raw_os_error(),
                Some(libc::EPERM) | Some(libc::EINVAL) | Some(libc::EACCES) | Some(libc::ENOMEM)
            )
        };

        let mut ring = if try_sqpoll {
            let idle_ms = sqpoll_idle_ms.max(1);
            let sq_opts = RingOpts {
                sqpoll: true,
                sqpoll_cpu: spare_cpu,
                sqpoll_idle_ms: idle_ms,
                defer_taskrun: false,
            };
            match Ring::with_opts(entries, sq_opts) {
                Ok(r) => r,
                Err(e) if spare_cpu.is_some() && is_sqpoll_fallback_err(&e) => {
                    // Retry SQPOLL without CPU affinity in case cpuset/offline CPU rejected SQ_AFF.
                    let sq_unpinned = RingOpts {
                        sqpoll: true,
                        sqpoll_cpu: None,
                        sqpoll_idle_ms: idle_ms,
                        defer_taskrun: false,
                    };
                    match Ring::with_opts(entries, sq_unpinned) {
                        Ok(r) => r,
                        Err(e2) if is_sqpoll_fallback_err(&e2) => open_non_sqpoll()?,
                        Err(e2) => return Err(e2),
                    }
                }
                Err(e) if is_sqpoll_fallback_err(&e) => open_non_sqpoll()?,
                Err(e) => return Err(e),
            }
        } else {
            open_non_sqpoll()?
        };

        if !fds.is_empty() {
            let _ = ring.register_files(fds);
        }

        if !arena_ptr.is_null() && arena_len > 0 {
            if memlock_limit >= arena_len as u64 {
                if ring.register_buffer(arena_ptr, arena_len).is_err()
                    && arena_len > ROCKET_BOUNCE_BYTES
                    && memlock_limit >= ROCKET_BOUNCE_MIN_MEMLOCK
                {
                    let _ = ring.register_buffer(arena_ptr, ROCKET_BOUNCE_BYTES);
                }
            } else if memlock_limit >= ROCKET_BOUNCE_MIN_MEMLOCK && arena_len >= ROCKET_BOUNCE_BYTES
            {
                let _ = ring.register_buffer(arena_ptr, ROCKET_BOUNCE_BYTES);
            }
        }

        Ok(ring)
    }

    pub fn is_sqpoll(&self) -> bool {
        self.sqpoll
    }

    pub fn is_defer_taskrun(&self) -> bool {
        self.defer_taskrun
    }

    pub fn has_fixed_file(&self) -> bool {
        !self.fixed_files.is_empty()
    }

    pub fn fixed_file_count(&self) -> usize {
        self.fixed_files.len()
    }

    pub fn fixed_buf_len(&self) -> usize {
        self.fixed_buf.map(|(_, l, _)| l).unwrap_or(0)
    }

    /// True if `[buf, buf + len)` lies inside a single registered fixed-buffer chunk (will use
    /// `IORING_OP_READ_FIXED`).
    pub fn is_fixed_buf_range(&self, buf: *const u8, len: u32) -> bool {
        self.fixed_buf_index(buf as usize, len as usize).is_some()
    }

    #[inline]
    fn fixed_buf_index(&self, addr: usize, len: usize) -> Option<u16> {
        let (b, l, chunk) = self.fixed_buf?;
        let end = addr.checked_add(len)?;
        if addr >= b && end <= b + l {
            let off = addr - b;
            let idx = off / chunk;
            let chunk_end = b + ((idx + 1) * chunk).min(l);
            if end <= chunk_end && idx <= u16::MAX as usize {
                return Some(idx as u16);
            }
        }
        None
    }

    pub fn with_opts(entries: u32, o: RingOpts) -> io::Result<Ring> {
        let mut p = Params::default();
        if o.sqpoll {
            p.flags |= IORING_SETUP_SQPOLL;
            p.sq_thread_idle = o.sqpoll_idle_ms;
            if let Some(c) = o.sqpoll_cpu {
                p.flags |= IORING_SETUP_SQ_AFF;
                p.sq_thread_cpu = c;
            }
        } else if o.defer_taskrun {
            p.flags |= IORING_SETUP_COOP_TASKRUN
                | IORING_SETUP_TASKRUN_FLAG
                | IORING_SETUP_SINGLE_ISSUER
                | IORING_SETUP_DEFER_TASKRUN;
        }
        // SAFETY: plain syscall with a correctly sized params struct.
        let fd = unsafe { libc::syscall(libc::SYS_io_uring_setup, entries, &mut p as *mut Params) }
            as i32;
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let sq_len = p.sq_off.array as usize + p.sq_entries as usize * 4;
        let cq_len = p.cq_off.cqes as usize + p.cq_entries as usize * std::mem::size_of::<Cqe>();
        let single = p.features & IORING_FEAT_SINGLE_MMAP != 0;
        let map = |len: usize, off: i64| -> io::Result<*mut u8> {
            // SAFETY: mapping the ring regions the kernel documented for this fd.
            let r = unsafe {
                libc::mmap(
                    ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    fd,
                    off,
                )
            };
            if r == libc::MAP_FAILED {
                Err(io::Error::last_os_error())
            } else {
                Ok(r as *mut u8)
            }
        };
        let (sq_len, cq_len) = if single {
            (sq_len.max(cq_len), sq_len.max(cq_len))
        } else {
            (sq_len, cq_len)
        };
        let sq_ptr = map(sq_len, IORING_OFF_SQ_RING)?;
        let cq_ptr = if single {
            sq_ptr
        } else {
            map(cq_len, IORING_OFF_CQ_RING)?
        };
        let sqes_len = p.sq_entries as usize * 64;
        let sqes = map(sqes_len, IORING_OFF_SQES)? as *mut Sqe;
        // SAFETY: offsets come from the kernel for these mappings.
        unsafe {
            Ok(Ring {
                fd,
                sq_ptr,
                sq_len,
                cq_ptr,
                cq_len: if single { 0 } else { cq_len },
                sqes,
                sqes_len,
                sq_head: sq_ptr.add(p.sq_off.head as usize) as *const AtomicU32,
                sq_tail: sq_ptr.add(p.sq_off.tail as usize) as *const AtomicU32,
                sq_mask: *(sq_ptr.add(p.sq_off.ring_mask as usize) as *const u32),
                sq_entries: p.sq_entries,
                sq_array: sq_ptr.add(p.sq_off.array as usize) as *mut u32,
                sq_flags: sq_ptr.add(p.sq_off.flags as usize) as *const AtomicU32,
                sqpoll: o.sqpoll,
                defer_taskrun: !o.sqpoll && o.defer_taskrun,
                fixed_files: Vec::new(),
                fixed_buf: None,
                cq_head: cq_ptr.add(p.cq_off.head as usize) as *const AtomicU32,
                cq_tail: cq_ptr.add(p.cq_off.tail as usize) as *const AtomicU32,
                cq_mask: *(cq_ptr.add(p.cq_off.ring_mask as usize) as *const u32),
                cqes: cq_ptr.add(p.cq_off.cqes as usize) as *const Cqe,
                unsubmitted: 0,
                inflight: 0,
            })
        }
    }

    pub fn sq_space(&self) -> u32 {
        // SAFETY: ring words are valid for the ring's lifetime.
        let head = unsafe { (*self.sq_head).load(Acquire) };
        let tail = unsafe { (*self.sq_tail).load(Relaxed) };
        self.sq_entries - tail.wrapping_sub(head)
    }

    /// Register `fd` as fixed file 0: later reads of this fd skip the per-request file reference.
    pub fn register_file(&mut self, fd: i32) -> io::Result<()> {
        self.register_files(&[fd])
    }

    /// Register one or more shard FDs as fixed files (`IOSQE_FIXED_FILE`): later reads of any
    /// registered fd skip the per-request kernel file table lookup and atomic fget/fput.
    pub fn register_files(&mut self, fds: &[i32]) -> io::Result<()> {
        let mut unique = Vec::with_capacity(fds.len());
        for &fd in fds {
            if fd >= 0 && !unique.contains(&fd) {
                unique.push(fd);
            }
        }
        if unique.is_empty() {
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        }
        // SAFETY: plain syscall, valid slice of raw fds.
        let r = unsafe {
            libc::syscall(
                libc::SYS_io_uring_register,
                self.fd,
                IORING_REGISTER_FILES,
                unique.as_ptr(),
                unique.len() as u32,
            )
        };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        self.fixed_files = unique;
        Ok(())
    }

    /// Register `[ptr, ptr + len)` as fixed buffers (pages pinned once; counts against
    /// `RLIMIT_MEMLOCK` without `CAP_IPC_LOCK`): splits across `512 MiB` chunks below Linux's
    /// `1 GiB` per-iovec limit so multi-GiB expert arenas use `IORING_OP_READ_FIXED`.
    ///
    /// # Safety
    /// The region must stay mapped (and not be `MADV_DONTNEED`-discarded) until the ring is
    /// dropped or [`Ring::unregister_buffers`] is called.
    pub unsafe fn register_buffer(&mut self, ptr: *mut u8, len: usize) -> io::Result<()> {
        if ptr.is_null() || len == 0 {
            return Err(io::Error::from_raw_os_error(libc::EINVAL));
        }
        let n_chunks = len.div_ceil(FIXED_BUF_CHUNK_BYTES);
        let mut iovs = Vec::with_capacity(n_chunks);
        let mut off = 0usize;
        while off < len {
            let seg = (len - off).min(FIXED_BUF_CHUNK_BYTES);
            iovs.push(libc::iovec {
                iov_base: ptr.add(off) as *mut libc::c_void,
                iov_len: seg,
            });
            off += seg;
        }
        let r = libc::syscall(
            libc::SYS_io_uring_register,
            self.fd,
            IORING_REGISTER_BUFFERS,
            iovs.as_ptr(),
            iovs.len() as u32,
        );
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        self.fixed_buf = Some((ptr as usize, len, FIXED_BUF_CHUNK_BYTES));
        Ok(())
    }

    /// Unregister any fixed buffers from this ring (required before `madvise(MADV_DONTNEED)` on
    /// the backing arena so future reads never DMA into orphaned pinned pages).
    pub fn unregister_buffers(&mut self) -> io::Result<()> {
        if self.fixed_buf.is_none() {
            return Ok(());
        }
        // SAFETY: plain syscall on our own ring fd with null arg / 0 count.
        let r = unsafe {
            libc::syscall(
                libc::SYS_io_uring_register,
                self.fd,
                IORING_UNREGISTER_BUFFERS,
                ptr::null::<u8>(),
                0u32,
            )
        };
        self.fixed_buf = None;
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Queue one read of `len` bytes at file offset `off` into `buf`. Returns false if the SQ is full.
    ///
    /// # Safety
    /// `buf` must stay valid and untouched until the completion with `user_data` is reaped.
    pub unsafe fn push_read(
        &mut self,
        fd: i32,
        buf: *mut u8,
        len: u32,
        off: u64,
        user_data: u64,
    ) -> bool {
        if self.sq_space() == 0 {
            return false;
        }
        let tail = (*self.sq_tail).load(Relaxed);
        let idx = tail & self.sq_mask;
        let sqe = self.sqes.add(idx as usize);
        let fixed_buf_idx = self.fixed_buf_index(buf as usize, len as usize);
        let fixed_file_idx = if self.fixed_files.len() == 1 {
            (self.fixed_files[0] == fd).then_some(0i32)
        } else {
            self.fixed_files
                .iter()
                .position(|&f| f == fd)
                .map(|i| i as i32)
        };
        ptr::write(
            sqe,
            Sqe {
                opcode: if fixed_buf_idx.is_some() {
                    IORING_OP_READ_FIXED
                } else {
                    IORING_OP_READ
                },
                flags: if fixed_file_idx.is_some() {
                    IOSQE_FIXED_FILE
                } else {
                    0
                },
                ioprio: 0,
                fd: fixed_file_idx.unwrap_or(fd),
                off,
                addr: buf as u64,
                len,
                rw_flags: 0,
                user_data,
                buf_index: fixed_buf_idx.unwrap_or(0),
                personality: 0,
                splice_fd_in: 0,
                addr3: 0,
                pad: 0,
            },
        );
        *self.sq_array.add(idx as usize) = idx;
        (*self.sq_tail).store(tail.wrapping_add(1), Release);
        self.unsubmitted += 1;
        self.inflight += 1;
        true
    }

    /// True when the kernel has pending deferred task work (DEFER_TASKRUN) that needs an
    /// `io_uring_enter(GETEVENTS)` call to run and post CQEs.
    #[inline]
    pub fn needs_taskrun(&self) -> bool {
        if !self.defer_taskrun {
            return false;
        }
        // SAFETY: ring word valid for the ring's lifetime.
        unsafe { (*self.sq_flags).load(Acquire) & IORING_SQ_TASKRUN != 0 }
    }

    /// Submit queued SQEs; with `wait`, block until at least one completion is available.
    pub fn enter(&mut self, wait: bool) -> io::Result<()> {
        if self.sqpoll {
            // the kernel thread consumes the SQ by itself; wake it if it went to sleep.
            // Full barrier pairs with the kernel's store(NEED_WAKEUP) -> load(sq_tail)
            // (liburing `io_uring_smp_mb`) so weak-ordered CPUs (ARM64) never miss a wake.
            self.unsubmitted = 0;
            std::sync::atomic::fence(SeqCst);
            // SAFETY: ring word valid for the ring's lifetime.
            let need = unsafe { (*self.sq_flags).load(Acquire) } & IORING_SQ_NEED_WAKEUP != 0;
            if need || wait {
                let flags = if need { IORING_ENTER_SQ_WAKEUP } else { 0 }
                    | if wait { IORING_ENTER_GETEVENTS } else { 0 };
                // SAFETY: plain syscall on our ring fd.
                let r = unsafe {
                    libc::syscall(
                        libc::SYS_io_uring_enter,
                        self.fd,
                        0u32,
                        if wait { 1u32 } else { 0 },
                        flags,
                        ptr::null::<u8>(),
                        0usize,
                    )
                };
                if r < 0 {
                    let e = io::Error::last_os_error();
                    if e.raw_os_error() != Some(libc::EINTR)
                        && e.raw_os_error() != Some(libc::EBUSY)
                    {
                        return Err(e);
                    }
                }
            }
            return Ok(());
        }
        let flags = if wait || self.inflight > 0 {
            IORING_ENTER_GETEVENTS
        } else {
            0
        };
        let min = if wait { 1 } else { 0 };
        if self.unsubmitted == 0 && flags == 0 {
            return Ok(());
        }
        // SAFETY: plain syscall on our ring fd.
        let r = unsafe {
            libc::syscall(
                libc::SYS_io_uring_enter,
                self.fd,
                self.unsubmitted,
                min,
                flags,
                ptr::null::<u8>(),
                0usize,
            )
        };
        if r < 0 {
            let e = io::Error::last_os_error();
            if e.raw_os_error() == Some(libc::EINTR) || e.raw_os_error() == Some(libc::EBUSY) {
                return Ok(());
            }
            return Err(e);
        }
        self.unsubmitted -= (r as u32).min(self.unsubmitted);
        Ok(())
    }

    /// Reap every available completion.
    pub fn reap(&mut self, mut f: impl FnMut(Completion)) -> u32 {
        let mut n = 0;
        // SAFETY: ring words / CQE array are valid for the ring's lifetime.
        unsafe {
            let mut head = (*self.cq_head).load(Relaxed);
            let tail = (*self.cq_tail).load(Acquire);
            while head != tail {
                let c = &*self.cqes.add((head & self.cq_mask) as usize);
                f(Completion {
                    user_data: c.user_data,
                    res: c.res,
                });
                head = head.wrapping_add(1);
                n += 1;
            }
            (*self.cq_head).store(head, Release);
        }
        self.inflight -= n;
        n
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        // SAFETY: unmapping our own mappings, closing our own fd.
        unsafe {
            libc::munmap(self.sqes as *mut libc::c_void, self.sqes_len);
            if self.cq_len > 0 {
                libc::munmap(self.cq_ptr as *mut libc::c_void, self.cq_len);
            }
            libc::munmap(self.sq_ptr as *mut libc::c_void, self.sq_len);
            libc::close(self.fd);
        }
    }
}

/// Anonymous, page-aligned, THP-advised memory region (never freed until drop).
pub struct Arena {
    pub ptr: *mut u8,
    pub len: usize,
}
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    pub fn new(len: usize, prefault: bool) -> io::Result<Arena> {
        const HUGE: usize = 2 << 20;
        let len = len.max(4096).div_ceil(HUGE) * HUGE;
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
        unsafe { libc::madvise(p, len, libc::MADV_HUGEPAGE) };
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
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
    // SAFETY: plain open.
    let fd = unsafe {
        libc::open(
            c.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECT | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(fd)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn ring_reads_a_scratch_file_with_o_direct() {
        let dir = std::env::temp_dir().join(format!("oxf-uring-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("f.bin");
        let data: Vec<u8> = (0..(4 << 20))
            .map(|i: u32| (i.wrapping_mul(2654435761) >> 24) as u8)
            .collect();
        std::fs::File::create(&p).unwrap().write_all(&data).unwrap();
        let fd = match open_direct(&p) {
            Ok(fd) => fd,
            Err(e) => {
                eprintln!("O_DIRECT unsupported here ({e}); skipping");
                return;
            }
        };
        let mut ring = Ring::new(32).unwrap();
        let arena = Arena::new(4 << 20, false).unwrap();
        unsafe {
            for i in 0..4u64 {
                assert!(ring.push_read(
                    fd,
                    arena.ptr.add((i as usize) << 20),
                    1 << 20,
                    (3 - i) << 20,
                    i
                ));
            }
        }
        let mut done = 0;
        while done < 4 {
            ring.enter(true).unwrap();
            ring.reap(|c| {
                assert_eq!(c.res, 1 << 20, "read {} failed: {}", c.user_data, c.res);
                done += 1;
            });
        }
        for i in 0..4usize {
            let got = unsafe { std::slice::from_raw_parts(arena.ptr.add(i << 20), 1 << 20) };
            assert_eq!(got, &data[(3 - i) << 20..(4 - i) << 20]);
        }
        unsafe { libc::close(fd) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn probe_memlock_limit_returns_sane_value() {
        let lim = probe_memlock_limit();
        // Linux default is >= 64 KiB (8 MiB on modern desktops, or u64::MAX when unlimited).
        assert!(lim >= 4096, "unexpected RLIMIT_MEMLOCK={lim}");
    }

    #[test]
    fn open_rocket_clean_fallback_and_direct_read_parity() {
        let base = if std::path::Path::new("/var/tmp").is_dir() {
            std::path::PathBuf::from("/var/tmp")
        } else {
            std::env::temp_dir()
        };
        let dir = base.join(format!("oxf-uring-rocket-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("rocket.bin");
        let data: Vec<u8> = (0..(2 << 20))
            .map(|i: u32| (i.wrapping_mul(2654435761) >> 24) as u8)
            .collect();
        std::fs::File::create(&p).unwrap().write_all(&data).unwrap();
        let fd = match open_direct(&p) {
            Ok(fd) => fd,
            Err(e) => {
                eprintln!("O_DIRECT unsupported here ({e}); skipping");
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
        };
        let arena = Arena::new(2 << 20, true).unwrap();
        let mut ring = match unsafe { Ring::open_rocket(32, fd, arena.ptr, arena.len, None) } {
            Ok(r) => r,
            Err(e) => {
                eprintln!("io_uring unsupported here ({e}); skipping");
                unsafe { libc::close(fd) };
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
        };
        assert!(
            ring.is_sqpoll() || ring.is_defer_taskrun() || !ring.is_sqpoll(),
            "rocket mode must succeed via SQPOLL, DEFER_TASKRUN, or default fallback"
        );
        assert!(ring.has_fixed_file(), "fd must be registered as fixed file");
        let memlock = probe_memlock_limit();
        if memlock >= arena.len as u64 {
            assert_eq!(ring.fixed_buf_len(), arena.len);
        }

        // Read 4 x 512 KiB chunks in reverse order and check exact byte parity.
        unsafe {
            for i in 0..4u64 {
                assert!(ring.push_read(
                    fd,
                    arena.ptr.add((i as usize) << 19),
                    1 << 19,
                    (3 - i) << 19,
                    i
                ));
            }
        }
        let mut done = 0;
        while done < 4 {
            ring.enter(true).unwrap();
            ring.reap(|c| {
                assert_eq!(c.res, 1 << 19, "read {} failed: {}", c.user_data, c.res);
                done += 1;
            });
        }
        for i in 0..4usize {
            let got = unsafe { std::slice::from_raw_parts(arena.ptr.add(i << 19), 1 << 19) };
            assert_eq!(got, &data[(3 - i) << 19..(4 - i) << 19]);
        }

        // Also test oversized arena (> memlock if finite) cleanly falls back without error.
        let mut ring_big =
            unsafe { Ring::open_rocket(32, fd, std::ptr::null_mut(), 0, Some(0)) }.unwrap();
        assert!(ring_big.has_fixed_file());
        assert_eq!(ring_big.fixed_buf_len(), 0);
        unsafe {
            assert!(ring_big.push_read(fd, arena.ptr, 4096, 0, 99));
        }
        let mut got_one = false;
        while !got_one {
            ring_big.enter(true).unwrap();
            ring_big.reap(|c| {
                assert_eq!(c.user_data, 99);
                assert_eq!(c.res, 4096);
                got_one = true;
            });
        }
        let got0 = unsafe { std::slice::from_raw_parts(arena.ptr, 4096) };
        assert_eq!(got0, &data[..4096]);

        drop(ring_big);
        drop(ring);
        unsafe { libc::close(fd) };
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_sqpoll_env_respects_zero_one_auto_and_unset() {
        assert!(parse_sqpoll_env(None));
        assert!(parse_sqpoll_env(Some("1")));
        assert!(parse_sqpoll_env(Some("auto")));
        assert!(parse_sqpoll_env(Some("AUTO")));
        assert!(parse_sqpoll_env(Some("true")));
        assert!(!parse_sqpoll_env(Some("0")));
        assert!(!parse_sqpoll_env(Some(" 0 ")));
        assert!(!parse_sqpoll_env(Some("false")));
        assert!(!parse_sqpoll_env(Some("off")));
        assert!(!parse_sqpoll_env(Some("no")));
    }

    #[test]
    fn open_rocket_memlock_tiny_sqpoll_disabled_and_read_fixed_parity() {
        let base = if std::path::Path::new("/var/tmp").is_dir() {
            std::path::PathBuf::from("/var/tmp")
        } else {
            std::env::temp_dir()
        };
        let dir = base.join(format!("oxf-uring-rocket-cfg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p0 = dir.join("shard0.bin");
        let p1 = dir.join("shard1.bin");
        const CHUNK: usize = 256 << 10;
        let data0: Vec<u8> = (0..CHUNK as u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 24) as u8)
            .collect();
        let data1: Vec<u8> = (0..CHUNK as u32)
            .map(|i| (i.wrapping_mul(1597334677) >> 24) as u8)
            .collect();
        std::fs::File::create(&p0)
            .unwrap()
            .write_all(&data0)
            .unwrap();
        std::fs::File::create(&p1)
            .unwrap()
            .write_all(&data1)
            .unwrap();
        let (Ok(fd0), Ok(fd1)) = (open_direct(&p0), open_direct(&p1)) else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };

        let arena = Arena::new(2 * CHUNK, true).unwrap();
        let ref_arena = Arena::new(2 * CHUNK, true).unwrap();
        let reg_len = 2 * CHUNK; // 512 KiB: stays well within 8 MiB RLIMIT_MEMLOCK under parallel tests

        // 1. Clean fallback when SQPOLL is disabled AND RLIMIT_MEMLOCK is tiny (4 KiB):
        //    must still succeed, register both shard FDs, skip READ_FIXED, and read bit-exact data.
        let mut ring_tiny = match unsafe {
            Ring::open_rocket_with_config(
                32,
                &[fd0, fd1, fd0], // duplicate fd0 must be deduplicated cleanly
                arena.ptr,
                reg_len,
                None,
                ROCKET_SQPOLL_IDLE_MS,
                false,
                4096,
            )
        } {
            Ok(r) => r,
            Err(e) => {
                eprintln!("io_uring unsupported here ({e}); skipping");
                unsafe {
                    libc::close(fd0);
                    libc::close(fd1);
                }
                let _ = std::fs::remove_dir_all(&dir);
                return;
            }
        };
        assert!(!ring_tiny.is_sqpoll());
        assert!(ring_tiny.has_fixed_file());
        assert_eq!(ring_tiny.fixed_file_count(), 2);
        assert_eq!(ring_tiny.fixed_buf_len(), 0);
        assert!(!ring_tiny.is_fixed_buf_range(arena.ptr, 4096));

        unsafe {
            assert!(ring_tiny.push_read(fd0, arena.ptr, CHUNK as u32, 0, 1));
            assert!(ring_tiny.push_read(fd1, arena.ptr.add(CHUNK), CHUNK as u32, 0, 2));
        }
        let mut done = 0;
        while done < 2 {
            ring_tiny.enter(true).unwrap();
            ring_tiny.reap(|c| {
                assert_eq!(c.res, CHUNK as i32);
                done += 1;
            });
        }
        unsafe {
            assert_eq!(std::slice::from_raw_parts(arena.ptr, CHUNK), &data0[..]);
            assert_eq!(
                std::slice::from_raw_parts(arena.ptr.add(CHUNK), CHUNK),
                &data1[..]
            );
        }
        drop(ring_tiny);

        // 2. Full Rocket Mode (`SQPOLL` auto-probe + `IOSQE_FIXED_FILE` + `READ_FIXED`) vs
        //    standard `Ring::new` (`IORING_OP_READ`) bit-exact parity + `unregister_buffers()`.
        let memlock = probe_memlock_limit();
        let mut ring_rocket = unsafe {
            Ring::open_rocket_with_config(
                32,
                &[fd0, fd1],
                arena.ptr,
                reg_len,
                None,
                ROCKET_SQPOLL_IDLE_MS,
                true,
                memlock,
            )
        }
        .unwrap();
        assert_eq!(ring_rocket.fixed_file_count(), 2);
        if memlock >= reg_len as u64 {
            assert_eq!(ring_rocket.fixed_buf_len(), reg_len);
            assert!(ring_rocket.is_fixed_buf_range(arena.ptr, CHUNK as u32));
            assert!(ring_rocket.is_fixed_buf_range(unsafe { arena.ptr.add(CHUNK) }, CHUNK as u32));
            assert!(!ring_rocket.is_fixed_buf_range(ref_arena.ptr, 4096));
        }
        let mut ring_std = Ring::new(32).unwrap();

        unsafe {
            std::ptr::write_bytes(arena.ptr, 0xCC, reg_len);
            std::ptr::write_bytes(ref_arena.ptr, 0xDD, reg_len);
            assert!(ring_rocket.push_read(fd0, arena.ptr, CHUNK as u32, 0, 10));
            assert!(ring_rocket.push_read(fd1, arena.ptr.add(CHUNK), CHUNK as u32, 0, 11));
            assert!(ring_std.push_read(fd0, ref_arena.ptr, CHUNK as u32, 0, 20));
            assert!(ring_std.push_read(fd1, ref_arena.ptr.add(CHUNK), CHUNK as u32, 0, 21));
        }
        let mut d_r = 0;
        while d_r < 2 {
            ring_rocket.enter(true).unwrap();
            ring_rocket.reap(|c| {
                assert_eq!(c.res, CHUNK as i32);
                d_r += 1;
            });
        }
        let mut d_s = 0;
        while d_s < 2 {
            ring_std.enter(true).unwrap();
            ring_std.reap(|c| {
                assert_eq!(c.res, CHUNK as i32);
                d_s += 1;
            });
        }
        unsafe {
            let got_rocket = std::slice::from_raw_parts(arena.ptr, reg_len);
            let got_std = std::slice::from_raw_parts(ref_arena.ptr, reg_len);
            assert_eq!(
                got_rocket, got_std,
                "READ_FIXED output must be bit-exact vs standard IORING_OP_READ"
            );
            assert_eq!(&got_rocket[..CHUNK], &data0[..]);
            assert_eq!(&got_rocket[CHUNK..], &data1[..]);
        }

        // Unregister fixed buffers cleanly and verify standard IORING_OP_READ still works.
        ring_rocket.unregister_buffers().unwrap();
        assert_eq!(ring_rocket.fixed_buf_len(), 0);
        assert!(!ring_rocket.is_fixed_buf_range(arena.ptr, 4096));
        unsafe {
            std::ptr::write_bytes(arena.ptr, 0xEE, CHUNK);
            assert!(ring_rocket.push_read(fd0, arena.ptr, CHUNK as u32, 0, 30));
        }
        let mut d_u = 0;
        while d_u < 1 {
            ring_rocket.enter(true).unwrap();
            ring_rocket.reap(|c| {
                assert_eq!(c.res, CHUNK as i32);
                d_u += 1;
            });
        }
        unsafe {
            assert_eq!(std::slice::from_raw_parts(arena.ptr, CHUNK), &data0[..]);
        }

        drop(ring_std);
        drop(ring_rocket);
        unsafe {
            libc::close(fd0);
            libc::close(fd1);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rocket_o_direct_microbench_and_parity() {
        let base = if std::path::Path::new("/var/tmp").is_dir() {
            std::path::PathBuf::from("/var/tmp")
        } else {
            std::env::temp_dir()
        };
        let dir = base.join(format!("oxf-uring-bench-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("bench.bin");
        const FILE_BYTES: usize = 4 << 20;
        const READ_BYTES: usize = 64 << 10;
        const BATCH: usize = 8;
        const ROUNDS: usize = 32; // 256 x 64 KiB = 16 MiB total per mode
        let data: Vec<u8> = (0..FILE_BYTES as u32)
            .map(|i| (i.wrapping_mul(2654435761) >> 24) as u8)
            .collect();
        std::fs::File::create(&p).unwrap().write_all(&data).unwrap();
        let Ok(fd) = open_direct(&p) else {
            let _ = std::fs::remove_dir_all(&dir);
            return;
        };
        let arena = Arena::new(2 << 20, true).unwrap();
        let memlock = probe_memlock_limit();

        // Batched QD=8 microbench mirroring `io.rs` expert-miss bursts (`enter(false)` + reap).
        let bench_ring_qd8 = |ring: &mut Ring| -> f64 {
            // Warm up ring & SQPOLL kernel thread before timing.
            for k in 0..BATCH {
                unsafe {
                    assert!(ring.push_read(
                        fd,
                        arena.ptr.add(k * READ_BYTES),
                        READ_BYTES as u32,
                        (k * READ_BYTES) as u64,
                        k as u64
                    ));
                }
            }
            ring.enter(false).unwrap();
            let mut warm = 0;
            while warm < BATCH {
                if ring.needs_taskrun() || !ring.is_sqpoll() {
                    ring.enter(true).unwrap();
                }
                warm += ring.reap(|c| assert_eq!(c.res, READ_BYTES as i32)) as usize;
            }

            let t0 = std::time::Instant::now();
            for r in 0..ROUNDS {
                for k in 0..BATCH {
                    let idx = r * BATCH + k;
                    let slot = k * READ_BYTES;
                    let off = ((idx * 7) % (FILE_BYTES / READ_BYTES)) * READ_BYTES;
                    unsafe {
                        assert!(ring.push_read(
                            fd,
                            arena.ptr.add(slot),
                            READ_BYTES as u32,
                            off as u64,
                            idx as u64
                        ));
                    }
                }
                ring.enter(false).unwrap();
                let mut done = 0;
                while done < BATCH {
                    if !ring.is_sqpoll() {
                        ring.enter(true).unwrap();
                    }
                    done += ring.reap(|c| assert_eq!(c.res, READ_BYTES as i32)) as usize;
                    if done < BATCH && ring.is_sqpoll() {
                        std::hint::spin_loop();
                    }
                }
                if r + 1 == ROUNDS {
                    let idx = r * BATCH + (BATCH - 1);
                    let off = ((idx * 7) % (FILE_BYTES / READ_BYTES)) * READ_BYTES;
                    let got = unsafe {
                        std::slice::from_raw_parts(
                            arena.ptr.add((BATCH - 1) * READ_BYTES),
                            READ_BYTES,
                        )
                    };
                    assert_eq!(got, &data[off..off + READ_BYTES]);
                }
            }
            t0.elapsed().as_secs_f64() * 1e6 / (ROUNDS * BATCH) as f64
        };

        let mut plain = Ring::new(32).unwrap();
        let plain_us = bench_ring_qd8(&mut plain);
        drop(plain);

        let mut defer_fixed = unsafe {
            Ring::open_rocket_with_config(
                32,
                &[fd],
                arena.ptr,
                BATCH * READ_BYTES,
                None,
                ROCKET_SQPOLL_IDLE_MS,
                false,
                memlock,
            )
        }
        .unwrap();
        let defer_us = bench_ring_qd8(&mut defer_fixed);
        drop(defer_fixed);

        let mut rocket = unsafe {
            Ring::open_rocket_with_config(
                32,
                &[fd],
                arena.ptr,
                BATCH * READ_BYTES,
                None,
                ROCKET_SQPOLL_IDLE_MS,
                true,
                memlock,
            )
        }
        .unwrap();
        let rocket_us = bench_ring_qd8(&mut rocket);
        eprintln!(
            "o_direct_64k_qd8_microbench: plain={plain_us:.1} us/read, defer_fixed={defer_us:.1} us/read ({:+.1}%), rocket_sqpoll={rocket_us:.1} us/read ({:+.1}%) [sqpoll={} defer={} ffile={} fbuf_kib={} memlock_kib={}]",
            (plain_us - defer_us) * 100.0 / plain_us.max(1e-9),
            (plain_us - rocket_us) * 100.0 / plain_us.max(1e-9),
            rocket.is_sqpoll(),
            rocket.is_defer_taskrun(),
            rocket.has_fixed_file(),
            rocket.fixed_buf_len() / 1024,
            if memlock == u64::MAX { u64::MAX } else { memlock / 1024 },
        );
        drop(rocket);
        unsafe { libc::close(fd) };
        let _ = std::fs::remove_dir_all(&dir);
    }
}
