//! The IO workers: one io_uring each, pinned to their own cores outside the compute team, spinning while there is
//! work and parked on a condition variable when idle (woken by work, buffer unregistration or shutdown).
//! Requests arrive through small mutex-protected queues per worker and priority class (demand before
//! N-gram before prefetch; prefetches capped so a demand read never queues behind many of
//! them). A completion flips the request's state word to READY with a release store. A short or failed read is
//! retried once; a second failure marks the slot FAILED and records the error (`IoQueue::take_error`) instead of
//! aborting the process: the engine fails the request, not the server.
//!
//! F-IO (2026-11-10, `IoTuning`, default = the old single thread, whole reads):
//! * WHY: the sidecar is on dm-crypt opened with `no_read_workqueue`, so every 256 KiB bio of a read is decrypted
//!   inline in the completion softirq of the CPU that SUBMITTED it. One IO thread = one core decrypting: a 2 MiB
//!   expert record costs ~1.8 ms of serial AES-XTS on the critical path (measured by the former flash-iobench crate, removed in v0.2.0;
//!   archived docs/lab-notes/M3-FLASH-IO.md).
//! * `cpus=a,b,c`: several workers, one ring each, one core each. `split=N`: a read is striped into up to N parts
//!   (>= `min` bytes each, boundaries on `align`), one part per worker, so the parts decrypt in parallel; the
//!   state word flips READY when the last part lands (`Join`). Unsplit reads go round-robin over the workers.
//! * ONE READ PER SLOT, ALWAYS (not an option): a demand lookup that finds its slot still PENDING from a prefetch
//!   moves the still-queued parts to the demand class (`IoQueue::promote`) and otherwise just waits for the parts in
//!   flight. The old code read the record a second time into the same slot; the first completion flipped READY and
//!   the second read then rewrote the buffer under the kernels (through dm-crypt + O_DIRECT the buffer holds
//!   ciphertext until it is decrypted in place): wrong outputs after `Stream::warm` (prefill lane's evidence test,
//!   now the regression test `stream::tests::warm_then_batched_op_single_read`). Workers pop from the shared queues
//!   only what fits their ring, so queued parts stay promotable. (`promote=` is still accepted in the text form.)
//! * `sqpoll=cpu,..`, `defer=1`, `ffile=1`, fixed buffer: ring variants for the bench.
//!   This file depends only on `crate::cache::{FAILED, READY}`, `crate::uring` and the `sched` crate (the former
//!   flash-iobench crate, removed in v0.2.0, included it by path to bench it without the model).

use crate::cache::{FAILED, READY};
use crate::uring::{Ring, RingOpts};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

pub const MAX_WORKERS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReqClass {
    Demand = 0,
    Ngram = 1,
    Prefetch = 2,
}

pub struct Req {
    pub class: ReqClass,
    pub fd: i32,
    pub buf: *mut u8,
    pub len: u32,
    pub off: u64,
    pub state: *const AtomicU8,
}
unsafe impl Send for Req {}

/// One logical read (a `Req`), possibly striped into parts: READY / FAILED is stored when the last part lands.
struct Join {
    state: *const AtomicU8,
    left: AtomicU32,
    failed: AtomicBool,
    t0: Instant,
    /// FD-1 trace: push time and the time the first part entered a ring (0 = not yet), ns since `epoch`
    push_ns: u64,
    submit_ns: AtomicU64,
    len: u32,
    class: ReqClass,
}
unsafe impl Send for Join {}
unsafe impl Sync for Join {}

/// Single-part completion records recycled only after all queue and ring
/// references have gone away. Allocated once by the decode planner.
pub(crate) struct HintPool(Vec<Arc<Join>>);

impl Default for HintPool {
    fn default() -> Self {
        Self(
            (0..64)
                .map(|_| {
                    Arc::new(Join {
                        state: std::ptr::null(),
                        left: AtomicU32::new(1),
                        failed: AtomicBool::new(false),
                        t0: Instant::now(),
                        push_ns: 0,
                        submit_ns: AtomicU64::new(0),
                        len: 0,
                        class: ReqClass::Prefetch,
                    })
                })
                .collect(),
        )
    }
}

struct Part {
    /// queue class (a promoted prefetch part is Demand here; `Join::class` keeps the original for the counters)
    class: ReqClass,
    fd: i32,
    buf: *mut u8,
    len: u32,
    off: u64,
    retried: bool,
    /// When a read targets a `VM_PFNMAP` dma-buf (`-EFAULT` on `O_DIRECT`), we bounce asynchronously
    /// through an anonymous 4 KiB-aligned `io_uring` bounce slot and copy into `bounce_dst` on CQE.
    bounce_dst: Option<*mut u8>,
    bounce_slot: Option<usize>,
    join: Arc<Join>,
}
unsafe impl Send for Part {}

#[derive(Default)]
pub struct IoCounters {
    pub completed: [AtomicU64; 3],
    pub bytes: [AtomicU64; 3],
    /// sum of push->ready latency of whole requests, ns (before F-IO: SQE submit->complete)
    pub lat_ns: [AtomicU64; 3],
    pub lat_max_ns: [AtomicU64; 3],
    pub max_inflight: AtomicU64,
    pub busy_ns: AtomicU64,
    /// reads that failed twice (slot marked FAILED) / retries issued
    pub failed: AtomicU64,
    pub retried: AtomicU64,
    /// times an IO worker parked on the condition variable
    pub parks: AtomicU64,
    /// parts submitted (= requests when nothing is striped) / queued prefetch parts moved to demand
    pub parts: AtomicU64,
    pub promoted: AtomicU64,
    /// Rocket Mode ring capabilities activated across workers (for telemetry & tests)
    pub sqpoll_workers: AtomicU64,
    pub defer_workers: AtomicU64,
    pub fixed_file_workers: AtomicU64,
    pub fixed_buf_bytes: AtomicU64,
}

/// FD-1 per-read trace record: class, push -> submit (first part in a ring) -> completion (last part landed), ns
/// since the process's first trace
#[derive(Clone, Copy, Debug)]
pub struct ReadStamp {
    pub class: u8,
    pub push_ns: u64,
    pub submit_ns: u64,
    pub done_ns: u64,
}

fn epoch() -> Instant {
    static E: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *E.get_or_init(Instant::now)
}
fn now_ns() -> u64 {
    epoch().elapsed().as_nanos() as u64
}

#[derive(Default)]
struct WorkerQ {
    pushed: AtomicU64,
    sleeping: AtomicBool,
    alive: AtomicBool,
    fixed_buf_ack: AtomicU64,
    fixed_buf_failed: AtomicU64,
    cv: Condvar,
    #[cfg(test)]
    pthread: AtomicUsize,
}

/// What `IoQueue::promote` did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Promote {
    /// queued parts were moved to the demand class
    Moved,
    /// nothing queued: every part is already in flight (or done); just wait
    InFlight,
}

pub struct IoQueue {
    /// [worker][class]
    q: Mutex<Vec<[VecDeque<Part>; 3]>>,
    w: [WorkerQ; MAX_WORKERS],
    trace_on: AtomicBool,
    stamps: Mutex<Vec<ReadStamp>>,
    workers: AtomicUsize,
    split: AtomicU32,
    split_min: AtomicU32,
    split_align: AtomicU32,
    split_prefetch: AtomicBool,
    rr: AtomicUsize,
    fixed_buf_gen: AtomicU64,
    stop: AtomicBool,
    error: Mutex<Option<String>>,
    pub counters: IoCounters,
}

impl IoQueue {
    pub fn new() -> IoQueue {
        let queue = IoQueue {
            q: Mutex::new(
                (0..MAX_WORKERS)
                    .map(|_| {
                        [
                            VecDeque::with_capacity(64),
                            VecDeque::new(),
                            VecDeque::with_capacity(64),
                        ]
                    })
                    .collect(),
            ),
            w: Default::default(),
            trace_on: AtomicBool::new(false),
            stamps: Mutex::new(Vec::new()),
            workers: AtomicUsize::new(1),
            split: AtomicU32::new(1),
            split_min: AtomicU32::new(256 << 10),
            split_align: AtomicU32::new(4096),
            split_prefetch: AtomicBool::new(false),
            rr: AtomicUsize::new(0),
            fixed_buf_gen: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            error: Mutex::new(None),
            counters: IoCounters::default(),
        };
        // Pre-warm lazy OS mutex/condvar boxes (macOS) so hot-path try_hints allocates zero times.
        drop(queue.q.lock());
        for w in &queue.w {
            w.cv.notify_one();
        }
        queue
    }

    /// Set by `spawn_tuned` before the workers start.
    fn configure(&self, t: &IoTuning) {
        self.workers.store(t.workers(), SeqCst);
        self.split.store(t.split.max(1), SeqCst);
        self.split_min.store(t.split_min.max(4096), SeqCst);
        self.split_align
            .store(t.split_align.max(4096).next_multiple_of(4096), SeqCst);
        self.split_prefetch.store(t.split_prefetch, SeqCst);
    }

    /// The parts of a read of `len` bytes: (offset in the read, bytes) with boundaries on `align`.
    fn stripe(len: u32, parts: u32, align: u32) -> impl Iterator<Item = (u32, u32)> {
        let per = len
            .div_ceil(parts.max(1))
            .next_multiple_of(align)
            .max(align);
        (0..len.div_ceil(per)).map(move |i| (i * per, per.min(len - i * per)))
    }

    pub fn push(&self, r: Req) {
        let n = self.workers.load(Relaxed).max(1);
        let mut parts = 1u32;
        if n > 1 && (r.class == ReqClass::Demand || self.split_prefetch.load(Relaxed)) {
            parts = (r.len / self.split_min.load(Relaxed))
                .clamp(1, self.split.load(Relaxed).min(n as u32));
        }
        let align = self.split_align.load(Relaxed);
        let np = Self::stripe(r.len, parts, align).count() as u32;
        let push_ns = if self.trace_on.load(Relaxed) {
            now_ns().max(1)
        } else {
            0
        };
        let join = Arc::new(Join {
            state: r.state,
            left: AtomicU32::new(np),
            failed: AtomicBool::new(false),
            t0: Instant::now(),
            push_ns,
            submit_ns: AtomicU64::new(0),
            len: r.len,
            class: r.class,
        });
        let start = self.rr.fetch_add(1, Relaxed);
        {
            let mut g = self.q.lock().unwrap();
            for (i, (o, l)) in Self::stripe(r.len, parts, align).enumerate() {
                g[(start + i) % n][r.class as usize].push_back(Part {
                    class: r.class,
                    fd: r.fd,
                    // SAFETY: inside the caller's buffer of r.len bytes.
                    buf: unsafe { r.buf.add(o as usize) },
                    len: l,
                    off: r.off + o as u64,
                    retried: false,
                    bounce_dst: None,
                    bounce_slot: None,
                    join: join.clone(),
                });
            }
        }
        self.counters.parts.fetch_add(np as u64, Relaxed);
        for i in 0..(np as usize).min(n) {
            let wi = (start + i) % n;
            // SeqCst pair with the worker's (sleeping = true; read pushed): one of the two sees the other
            self.w[wi].pushed.fetch_add(1, SeqCst);
            self.wake(wi);
        }
    }

    /// Opportunistic single-part reads. Reserve queue space and an exclusive
    /// completion record BEFORE the planner can mark a slot PENDING. No
    /// waiting, allocation, or fallible operation between reservation and push.
    pub(crate) fn try_hints(
        &self,
        pool: &mut HintPool,
        count: usize,
        mut plan: impl FnMut(usize) -> Option<Req>,
    ) {
        let Ok(mut queues) = self.q.try_lock() else {
            return;
        };
        if self.stop.load(Acquire) {
            return;
        }
        let n = self.workers.load(Relaxed).max(1);
        let mut free = pool.0.iter_mut().filter(|a| Arc::strong_count(a) == 1);
        let mut touched = [false; MAX_WORKERS];
        let mut issued = 0;
        for i in 0..count {
            let wi = self.rr.load(Relaxed) % n;
            let q = &mut queues[wi][ReqClass::Prefetch as usize];
            if q.len() == q.capacity() {
                break;
            }
            let Some(join) = free.next() else { break };
            let Some(j) = Arc::get_mut(join) else {
                continue;
            };
            let Some(r) = plan(i) else { continue };
            j.state = r.state;
            j.len = r.len;
            j.t0 = Instant::now();
            j.push_ns = if self.trace_on.load(Relaxed) {
                now_ns().max(1)
            } else {
                0
            };
            *j.left.get_mut() = 1;
            *j.failed.get_mut() = false;
            *j.submit_ns.get_mut() = 0;
            q.push_back(Part {
                class: ReqClass::Prefetch,
                fd: r.fd,
                buf: r.buf,
                len: r.len,
                off: r.off,
                retried: false,
                bounce_dst: None,
                bounce_slot: None,
                join: Arc::clone(join),
            });
            self.rr.fetch_add(1, Relaxed);
            touched[wi] = true;
            issued += 1;
        }
        self.counters.parts.fetch_add(issued, Relaxed);
        for (i, hit) in touched.iter().enumerate().take(n) {
            if *hit {
                self.w[i].pushed.fetch_add(1, SeqCst);
                self.w[i].cv.notify_one();
            }
        }
    }

    /// Push a batch of requests under a single mutex lock and at most one wake per worker.
    /// Ideal for cold-start / post-idle layer refills where up to 256 experts miss together.
    pub fn push_batch(&self, reqs: &mut Vec<Req>) {
        if reqs.is_empty() {
            return;
        }
        if reqs.len() == 1 {
            self.push(reqs.pop().unwrap());
            return;
        }
        let n = self.workers.load(Relaxed).max(1);
        let split_max = self.split.load(Relaxed).min(n as u32);
        let split_min = self.split_min.load(Relaxed);
        let align = self.split_align.load(Relaxed);
        let split_pf = self.split_prefetch.load(Relaxed);
        let trace_on = self.trace_on.load(Relaxed);
        let push_ns = if trace_on { now_ns().max(1) } else { 0 };
        let t0 = Instant::now();
        let mut touched = [false; MAX_WORKERS];
        let mut total_parts = 0u64;
        {
            let mut g = self.q.lock().unwrap();
            for r in reqs.drain(..) {
                let mut parts = 1u32;
                if n > 1 && (r.class == ReqClass::Demand || split_pf) {
                    parts = (r.len / split_min).clamp(1, split_max);
                }
                let np = Self::stripe(r.len, parts, align).count() as u32;
                let join = Arc::new(Join {
                    state: r.state,
                    left: AtomicU32::new(np),
                    failed: AtomicBool::new(false),
                    t0,
                    push_ns,
                    submit_ns: AtomicU64::new(0),
                    len: r.len,
                    class: r.class,
                });
                let start = self.rr.fetch_add(1, Relaxed);
                for (i, (o, l)) in Self::stripe(r.len, parts, align).enumerate() {
                    let wi = (start + i) % n;
                    touched[wi] = true;
                    g[wi][r.class as usize].push_back(Part {
                        class: r.class,
                        fd: r.fd,
                        // SAFETY: inside the caller's buffer of r.len bytes.
                        buf: unsafe { r.buf.add(o as usize) },
                        len: l,
                        off: r.off + o as u64,
                        retried: false,
                        bounce_dst: None,
                        bounce_slot: None,
                        join: join.clone(),
                    });
                }
                total_parts += np as u64;
            }
        }
        self.counters.parts.fetch_add(total_parts, Relaxed);
        for (wi, &hit) in touched.iter().enumerate().take(n) {
            if hit {
                self.w[wi].pushed.fetch_add(1, SeqCst);
                self.wake(wi);
            }
        }
    }

    /// A demand lookup found the slot behind `state` still PENDING from a prefetch: move its queued parts to the
    /// demand class. Parts already in a ring are left alone (they complete at device speed).
    pub fn promote(&self, state: *const AtomicU8) -> Promote {
        let n = self.workers.load(Relaxed).max(1);
        let mut touched = [false; MAX_WORKERS];
        let mut moved = 0u64;
        {
            let mut g = self.q.lock().unwrap();
            for wi in 0..n {
                for class in 1..3 {
                    let mut i = 0;
                    while i < g[wi][class].len() {
                        if g[wi][class][i].join.state == state {
                            let mut p = g[wi][class].remove(i).unwrap();
                            p.class = ReqClass::Demand;
                            g[wi][0].push_back(p);
                            touched[wi] = true;
                            moved += 1;
                        } else {
                            i += 1;
                        }
                    }
                }
            }
        }
        if moved == 0 {
            return Promote::InFlight;
        }
        self.counters.promoted.fetch_add(moved, Relaxed);
        for wi in 0..n {
            if touched[wi] {
                self.w[wi].pushed.fetch_add(1, SeqCst);
                self.wake(wi);
            }
        }
        Promote::Moved
    }

    pub fn stop(&self) {
        self.stop.store(true, SeqCst);
        for wi in 0..MAX_WORKERS {
            self.wake(wi);
        }
    }

    /// Synchronously unregister fixed buffers on every live IO worker before the arena owner
    /// calls `madvise(MADV_DONTNEED)` (preventing `IORING_OP_READ_FIXED` from writing into
    /// orphaned pinned pages after PTEs are discarded).
    #[must_use]
    pub fn unregister_fixed_buffers(&self) -> bool {
        // A zero byte count may mean registration is still in progress.
        let n = self.workers.load(Acquire).min(MAX_WORKERS);
        let target = self.fixed_buf_gen.fetch_add(1, SeqCst) + 1;
        for wi in 0..n {
            self.w[wi].pushed.fetch_add(1, SeqCst);
            self.wake(wi);
        }
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while Instant::now() < deadline {
            if self.stop.load(Acquire)
                || self.w[..n]
                    .iter()
                    .any(|w| !w.alive.load(Acquire) || w.fixed_buf_failed.load(Acquire) >= target)
            {
                return false;
            }
            if self.w[..n]
                .iter()
                .all(|w| w.fixed_buf_ack.load(Acquire) >= target)
            {
                self.counters.fixed_buf_bytes.store(0, Release);
                return true;
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        false
    }
    fn wake(&self, wi: usize) {
        if self.w[wi].sleeping.load(SeqCst) {
            let _g = self.q.lock().unwrap();
            self.w[wi].cv.notify_one();
        }
    }
    /// FD-1: start / stop recording one ReadStamp per completed read (push, submit, completion times).
    pub fn set_trace(&self, on: bool) {
        if on {
            self.stamps.lock().unwrap().clear();
        }
        self.trace_on.store(on, SeqCst);
    }
    /// The recorded stamps (and clears them).
    pub fn take_stamps(&self) -> Vec<ReadStamp> {
        std::mem::take(&mut *self.stamps.lock().unwrap())
    }

    /// The first read error since the last call (a slot was marked FAILED), if any.
    pub fn take_error(&self) -> Option<String> {
        self.error.lock().unwrap().take()
    }
}

impl Default for IoQueue {
    fn default() -> Self {
        IoQueue::new()
    }
}

pub struct IoConfig {
    /// ring depth per worker
    pub qd: u32,
    pub prefetch_qd: u32,
    pub cpu: Option<usize>,
}

/// F-IO options (module docs). `IoTuning::default()` = the pre-F-IO behaviour. Text form (env `OXF_IO`, bench
/// `--io`): `key=value` pairs separated by `;` or whitespace, e.g. `cpus=8,9,10,11;split=4;promote=1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IoTuning {
    /// one worker per entry, pinned there (empty = one worker on `IoConfig::cpu`); at most MAX_WORKERS
    pub cpus: Vec<usize>,
    /// stripe a demand read into up to this many parts, one per worker (1 = whole reads)
    pub split: u32,
    /// smallest part, bytes
    pub split_min: u32,
    /// part boundary alignment, bytes (a multiple of 4096)
    pub split_align: u32,
    /// also stripe N-gram / prefetch reads
    pub split_prefetch: bool,
    /// accepted and ignored: promotion is always on (one read per slot); kept so `promote=1` strings still parse
    pub promote: bool,
    /// spins of an idle worker before it parks
    pub idle_spins: u32,
    /// SQPOLL rings; `sqpoll_cpus[i]` pins worker i's kernel submit thread
    pub sqpoll: bool,
    pub sqpoll_cpus: Vec<usize>,
    /// SQPOLL kernel poll thread idle timeout in ms before sleeping to 0% CPU
    pub sqpoll_idle_ms: u32,
    pub defer_taskrun: bool,
    pub fixed_file: bool,
    /// Open each worker ring via `Ring::open_rocket_with_config` (auto-probe SQPOLL respecting
    /// `OXE_URING_SQPOLL=0|1|auto` with clean fallback to `DEFER_TASKRUN` / plain ring, upfront
    /// `IOSQE_FIXED_FILE` registration, and `RLIMIT_MEMLOCK`-bounded `IORING_OP_READ_FIXED`).
    pub rocket: bool,
    /// Optional shard FDs registered upfront via `IOSQE_FIXED_FILE` in Rocket Mode.
    pub fixed_fds: Vec<i32>,
    /// register this region (address, bytes) as a fixed buffer in every ring; set by the owner of the arena
    pub fixed_buf: Option<(usize, usize)>,
}

impl Default for IoTuning {
    fn default() -> Self {
        IoTuning {
            cpus: Vec::new(),
            split: 1,
            split_min: 256 << 10,
            split_align: 4096,
            split_prefetch: false,
            promote: true,
            idle_spins: IDLE_SPINS,
            sqpoll: false,
            sqpoll_cpus: Vec::new(),
            sqpoll_idle_ms: crate::uring::ROCKET_SQPOLL_IDLE_MS,
            defer_taskrun: false,
            fixed_file: false,
            rocket: false,
            fixed_fds: Vec::new(),
            fixed_buf: None,
        }
    }
}

impl IoTuning {
    pub fn workers(&self) -> usize {
        self.cpus.len().clamp(1, MAX_WORKERS)
    }

    pub fn parse(s: &str) -> Result<IoTuning, String> {
        let mut t = IoTuning::default();
        let list = |v: &str| {
            v.split(',')
                .filter(|x| !x.is_empty())
                .map(|x| x.parse::<usize>().map_err(|e| format!("{x}: {e}")))
                .collect::<Result<Vec<_>, _>>()
        };
        let num = |v: &str| v.parse::<u32>().map_err(|e| format!("{v}: {e}"));
        for kv in s
            .split(|c: char| c == ';' || c.is_whitespace())
            .filter(|x| !x.is_empty())
        {
            let (k, v) = kv
                .split_once('=')
                .ok_or_else(|| format!("io option {kv}: want key=value"))?;
            match k {
                "cpus" => t.cpus = list(v)?,
                "split" => t.split = num(v)?,
                "min" => t.split_min = num(v)?,
                "align" => t.split_align = num(v)?,
                "splitpf" => t.split_prefetch = num(v)? != 0,
                "promote" => {
                    num(v)?; // always on
                }
                "spins" => t.idle_spins = num(v)?,
                "sqpoll" => {
                    t.sqpoll = true;
                    t.sqpoll_cpus = list(v)?;
                }
                "defer" => t.defer_taskrun = num(v)? != 0,
                "ffile" => t.fixed_file = num(v)? != 0,
                "rocket" => {
                    let on = num(v)? != 0;
                    t.rocket = on;
                    if on {
                        t.sqpoll = crate::uring::sqpoll_env_enabled();
                        t.fixed_file = true;
                        t.defer_taskrun = true;
                    }
                }
                _ => return Err(format!("io option {k}: unknown (cpus, split, min, align, splitpf, promote, spins, sqpoll, defer, ffile, rocket)")),
            }
        }
        if t.cpus.len() > MAX_WORKERS {
            return Err(format!("io cpus: at most {MAX_WORKERS} workers"));
        }
        if t.split == 0 || t.split_min < 4096 || t.split_align % 4096 != 0 || t.split_align == 0 {
            return Err("io split >= 1, min >= 4096, align a multiple of 4096".into());
        }
        Ok(t)
    }

    /// The Flash engine's IO default (F-IO wave 3: one IO thread that spins ~1 s before parking, so it never parks
    /// between the layers of a token; -18.5 ms/token predicted with the plain sidecar). Used when OXF_IO is unset;
    /// `OXF_IO=default` restores `IoTuning::default()` (parks after 20k idle spins).
    pub const FLASH_DEFAULT: &'static str = "spins=1000000";

    /// The Flash engine's tuning: OXF_IO when set (`default` = `IoTuning::default()`), else `FLASH_DEFAULT`.
    pub fn flash_from_env() -> Result<IoTuning, String> {
        match std::env::var("OXF_IO") {
            Ok(s) if s.trim() == "default" => Ok(IoTuning::default()),
            Ok(s) => IoTuning::parse(&s).map_err(|e| format!("OXF_IO: {e}")),
            Err(_) => IoTuning::parse(Self::FLASH_DEFAULT),
        }
    }

    /// `OXF_IO` (unset or empty = default).
    pub fn from_env() -> Result<IoTuning, String> {
        match std::env::var("OXF_IO") {
            Ok(s) => IoTuning::parse(&s).map_err(|e| format!("OXF_IO: {e}")),
            Err(_) => Ok(IoTuning::default()),
        }
    }

    /// One line for receipts.
    pub fn describe(&self, cfg: &IoConfig) -> String {
        format!(
            "workers={} cpus={:?} qd={} split={} min={} align={} splitpf={} promote={} spins={} rocket={} sqpoll={}{:?} defer={} ffile={} fbuf={}",
            self.workers(),
            if self.cpus.is_empty() { cfg.cpu.into_iter().collect::<Vec<_>>() } else { self.cpus.clone() },
            cfg.qd,
            self.split,
            self.split_min,
            self.split_align,
            self.split_prefetch as u8,
            self.promote as u8,
            self.idle_spins,
            self.rocket as u8,
            self.sqpoll as u8,
            self.sqpoll_cpus,
            self.defer_taskrun as u8,
            self.fixed_file as u8,
            self.fixed_buf.is_some() as u8
        )
    }
}

/// Spawn the IO thread (default tuning). It runs until `IoQueue::stop` and every request has completed.
pub fn spawn(q: Arc<IoQueue>, cfg: IoConfig) -> std::thread::JoinHandle<()> {
    spawn_tuned(q, cfg, IoTuning::default())
}

/// Spawn the IO workers; the returned handle is worker 0, which starts and joins the others.
#[expect(clippy::needless_range_loop)]
pub fn spawn_tuned(q: Arc<IoQueue>, cfg: IoConfig, t: IoTuning) -> std::thread::JoinHandle<()> {
    q.configure(&t);
    for wi in 0..t.workers() {
        q.w[wi].alive.store(true, Release);
    }
    std::thread::Builder::new()
        .name("oxf-io".into())
        .spawn(move || {
            let (cfg, t) = (Arc::new(cfg), Arc::new(t));
            let others: Vec<_> = (1..t.workers())
                .map(|wi| {
                    let (q, cfg, t) = (q.clone(), cfg.clone(), t.clone());
                    std::thread::Builder::new()
                        .name(format!("oxf-io{wi}"))
                        .spawn(move || worker(&q, wi, &cfg, &t))
                        .unwrap()
                })
                .collect();
            worker(&q, 0, &cfg, &t);
            for h in others {
                h.join().ok();
            }
        })
        .unwrap()
}

fn worker(q: &IoQueue, wi: usize, cfg: &IoConfig, t: &IoTuning) {
    let cpu = if t.cpus.is_empty() {
        cfg.cpu
    } else {
        Some(t.cpus[wi])
    };
    // usize::MAX = leave this worker unpinned (tests)
    if let Some(c) = cpu.filter(|&c| c != usize::MAX) {
        if let Err(e) = sched::pin_current_thread(c) {
            eprintln!("oxf-io{wi}: pin to cpu {c} failed: {e}");
        }
    }
    io_loop(q, wi, cfg, t)
}

struct Flight {
    part: Part,
}

#[expect(clippy::manual_is_multiple_of, clippy::needless_range_loop)]
fn io_loop(q: &IoQueue, wi: usize, cfg: &IoConfig, t: &IoTuning) {
    struct AliveGuard<'a>(&'a WorkerQ);
    impl Drop for AliveGuard<'_> {
        fn drop(&mut self) {
            self.0.alive.store(false, Release);
        }
    }
    let me = &q.w[wi];
    me.alive.store(true, Release);
    let _alive = AliveGuard(me);

    let entries = 64.max(cfg.qd.next_power_of_two());
    let idle_ms = t.sqpoll_idle_ms.max(1);
    let mut ring = if t.rocket {
        let (arena_ptr, arena_len) = t
            .fixed_buf
            .map(|(p, l)| (p as *mut u8, l))
            .unwrap_or((std::ptr::null_mut(), 0));
        let spare_cpu = t.sqpoll_cpus.get(wi).map(|&c| c as u32);
        let try_sqpoll = t.sqpoll && crate::uring::sqpoll_env_enabled();
        let memlock = crate::uring::probe_memlock_limit();
        let n_workers = t.workers().max(1) as u64;
        // Split finite RLIMIT_MEMLOCK across workers (leaving 2 MiB headroom for ring mmaps and
        // `ple_io`'s 2 MiB DMA arena) so multi-worker startup never starves PLE or fails.
        let per_worker_memlock = if memlock == u64::MAX {
            u64::MAX
        } else if arena_len > 0 && memlock >= (arena_len as u64).saturating_mul(n_workers) {
            arena_len as u64
        } else if n_workers == 1 {
            memlock
        } else {
            memlock.saturating_sub(2 << 20) / n_workers
        };
        // SAFETY: `t.fixed_buf` owner keeps the arena mapped until workers join (or calls
        // `IoQueue::unregister_fixed_buffers()` before `MADV_DONTNEED`).
        match unsafe {
            Ring::open_rocket_with_config(
                entries,
                &t.fixed_fds,
                arena_ptr,
                arena_len,
                spare_cpu,
                idle_ms,
                try_sqpoll,
                per_worker_memlock,
            )
        } {
            Ok(r) => r,
            Err(e) => {
                eprintln!("oxf-io{wi}: Rocket io_uring_setup failed ({e}); using the plain ring");
                Ring::new(entries).expect("io_uring_setup")
            }
        }
    } else {
        let opts = RingOpts {
            sqpoll: t.sqpoll,
            sqpoll_cpu: t.sqpoll_cpus.get(wi).map(|&c| c as u32),
            sqpoll_idle_ms: idle_ms,
            defer_taskrun: t.defer_taskrun,
        };
        let mut r = match Ring::with_opts(entries, opts) {
            Ok(r) => r,
            Err(e) => {
                eprintln!(
                    "oxf-io{wi}: io_uring_setup with {opts:?} failed ({e}); using the plain ring"
                );
                Ring::new(entries).expect("io_uring_setup")
            }
        };
        if !t.fixed_fds.is_empty() {
            let _ = r.register_files(&t.fixed_fds);
        }
        if let Some((p, l)) = t.fixed_buf {
            // SAFETY: the owner of the tuning keeps the region mapped while the IO threads run.
            if let Err(e) = unsafe { r.register_buffer(p as *mut u8, l) } {
                eprintln!(
                    "oxf-io{wi}: fixed buffer of {l} bytes not registered ({e}); plain reads"
                );
            }
        }
        r
    };
    let c = &q.counters;
    if ring.is_sqpoll() {
        c.sqpoll_workers.fetch_add(1, Relaxed);
    } else if ring.is_defer_taskrun() {
        c.defer_workers.fetch_add(1, Relaxed);
    }
    if ring.has_fixed_file() {
        c.fixed_file_workers.fetch_add(1, Relaxed);
    }
    let fbl = ring.fixed_buf_len() as u64;
    if fbl > 0 {
        c.fixed_buf_bytes.fetch_max(fbl, Release);
    }
    let mut file_registered = ring.has_fixed_file();
    // Registration may have raced any generation since queue creation.
    // Process the latest request before allowing the first submission.
    let mut unreg_gen = 0;
    #[cfg(test)]
    // SAFETY: `pthread_self()` is always safe to call on the running thread.
    me.pthread
        .store(unsafe { libc::pthread_self() as usize }, Release);
    let mut seen = 0u64;
    let mut backlog = false;
    let mut cap_changed = false;
    let mut batch: VecDeque<Part> = VecDeque::with_capacity(ring_cap(cfg));
    let mut flights: Vec<Option<Flight>> = (0..ring_cap(cfg)).map(|_| None).collect();
    let mut free: Vec<usize> = (0..flights.len()).rev().collect();
    let mut pf_inflight = 0u32;
    let mut idle = 0u32;
    let mut retry_q: Vec<Part> = Vec::new();
    // Lazy async io_uring bounce pool for VM_PFNMAP dma-buf mappings (FastRPC rpcmem hot slabs)
    // that return -EFAULT on direct O_DIRECT reads. Allocated only on first -EFAULT (0 B otherwise).
    struct BouncePool {
        arena: crate::uring::Arena,
        slot_bytes: usize,
        n_slots: usize,
        free: Vec<usize>,
    }
    impl BouncePool {
        fn new(slot_bytes: usize, n_slots: usize) -> Option<Self> {
            let sb = slot_bytes.next_multiple_of(4096).max(4096);
            let arena = crate::uring::Arena::new(sb.checked_mul(n_slots)?, false).ok()?;
            Some(Self {
                arena,
                slot_bytes: sb,
                n_slots,
                free: (0..n_slots).rev().collect(),
            })
        }
        #[inline]
        fn slot_ptr(&self, idx: usize) -> *mut u8 {
            // SAFETY: idx < n_slots and n_slots * slot_bytes == arena.len.
            unsafe { self.arena.ptr.add(idx * self.slot_bytes) }
        }
    }
    let bounce_slots = if t.workers() > 1 { 4usize } else { 8usize };
    let mut bounce_pool: Option<BouncePool> = None;
    let mut bounce_wait: VecDeque<Part> = VecDeque::new();
    let mut efault_bounce: Option<crate::uring::Arena> = None;
    loop {
        let want_unreg_gen = q.fixed_buf_gen.load(Acquire);
        if want_unreg_gen > unreg_gen && ring.inflight == 0 {
            unreg_gen = want_unreg_gen;
            match ring.unregister_buffers() {
                Ok(()) => me.fixed_buf_ack.store(unreg_gen, Release),
                Err(e) => {
                    eprintln!("oxf-io{wi}: unregister fixed buffers: {e}");
                    me.fixed_buf_failed.store(unreg_gen, Release);
                }
            }
        }
        let p = me.pushed.load(Acquire);
        let busy0 = if p != seen
            || ring.inflight > 0
            || !batch.is_empty()
            || !bounce_wait.is_empty()
            || (backlog && cap_changed)
        {
            Some(Instant::now())
        } else {
            None
        };
        // Promote any waiting async bounce parts into free bounce slots ahead of new reads.
        while let Some(front) = bounce_wait.front() {
            let need = front.len as usize;
            let need_grow = match bounce_pool {
                Some(ref bp) => need > bp.slot_bytes,
                None => true,
            };
            if need_grow {
                let all_idle = bounce_pool
                    .as_ref()
                    .map(|bp| bp.free.len() == bp.n_slots)
                    .unwrap_or(true);
                if !all_idle {
                    break;
                }
                if let Some(bp) = BouncePool::new(need, bounce_slots) {
                    bounce_pool = Some(bp);
                } else {
                    break;
                }
            }
            let Some(ref mut bp) = bounce_pool else {
                break;
            };
            let Some(bslot) = bp.free.pop() else {
                break;
            };
            let mut part = bounce_wait.pop_front().unwrap();
            part.buf = bp.slot_ptr(bslot);
            part.bounce_slot = Some(bslot);
            batch.push_front(part);
        }
        // take from the shared queues only what fits the ring now: demand, then N-gram, then prefetch (capped);
        // what stays queued stays promotable
        if batch.is_empty() && (p != seen || (backlog && cap_changed)) {
            cap_changed = false;
            let mut room = cfg.qd.saturating_sub(ring.inflight).min(free.len() as u32);
            if room == 0 {
                backlog = true;
            } else {
                seen = p;
                let mut g = q.q.lock().unwrap();
                let qs = &mut g[wi];
                for class in 0..3 {
                    while room > 0 && !(class == 2 && pf_inflight >= cfg.prefetch_qd) {
                        let Some(part) = qs[class].pop_front() else {
                            break;
                        };
                        if part.class == ReqClass::Prefetch {
                            pf_inflight += 1;
                        }
                        batch.push_back(part);
                        room -= 1;
                    }
                }
                backlog = qs.iter().any(|d| !d.is_empty());
            }
        }
        let mut queued = false;
        while q.fixed_buf_gen.load(Acquire) == unreg_gen {
            let Some(part) = batch.front() else { break };
            let Some(id) = free.pop() else { break };
            if t.fixed_file && !file_registered {
                file_registered = true;
                match ring.register_file(part.fd) {
                    Ok(()) => {
                        c.fixed_file_workers.fetch_add(1, Relaxed);
                    }
                    Err(e) => {
                        eprintln!("oxf-io{wi}: fixed file not registered ({e})");
                    }
                }
            }
            // SAFETY: the buffer is a cache/page slot reserved (PENDING) for this read.
            if !unsafe { ring.push_read(part.fd, part.buf, part.len, part.off, id as u64) } {
                free.push(id);
                break;
            }
            let part = batch.pop_front().unwrap();
            if part.join.push_ns != 0 {
                let _ = part
                    .join
                    .submit_ns
                    .compare_exchange(0, now_ns(), AcqRel, Relaxed);
            }
            flights[id] = Some(Flight { part });
            queued = true;
        }
        if queued || ring.needs_taskrun() {
            ring.enter(false).expect("io_uring_enter");
            c.max_inflight.fetch_max(ring.inflight as u64, Relaxed);
        }
        let n = ring.reap(|cq| {
            let id = cq.user_data as usize;
            let mut f = flights[id].take().expect("known completion").part;
            free.push(id);
            if let Some(bslot) = f.bounce_slot.take() {
                let dst = f.bounce_dst.take().expect("bounce_dst set with bounce_slot");
                let ok_bounce = cq.res == f.len as i32;
                if ok_bounce {
                    // SAFETY: `f.buf` is the completed bounce slot and `dst` is the reserved PENDING slot.
                    unsafe {
                        std::ptr::copy_nonoverlapping(f.buf, dst, f.len as usize);
                        #[cfg(feature = "npu-prefill")]
                        crate::qwen4_experts::Qwen4Experts::clean_moe_bank(dst, f.len as usize);
                    }
                }
                if let Some(ref mut bp) = bounce_pool {
                    bp.free.push(bslot);
                }
                f.buf = dst;
                if !ok_bounce {
                    if !f.retried {
                        c.retried.fetch_add(1, Relaxed);
                        f.retried = true;
                        retry_q.push(f);
                        return;
                    }
                    c.failed.fetch_add(1, Relaxed);
                    let mut e = q.error.lock().unwrap();
                    if e.is_none() {
                        *e = Some(format!(
                            "expert/N-gram bounce read failed twice: res {} (wanted {} bytes) at offset {}",
                            cq.res, f.len, f.off
                        ));
                    }
                    f.join.failed.store(true, Release);
                }
            } else if cq.res != f.len as i32 {
                // `O_DIRECT` `get_user_pages` returns `-EFAULT` on `VM_PFNMAP` `dma-buf` mappings
                // (e.g. FastRPC `rpcmem` system-heap hot-expert slabs). Queue onto the async
                // `io_uring` bounce pool so multiple dma-buf reads stay in flight at full QD
                // without blocking the worker in synchronous `pread`.
                if cq.res == -libc::EFAULT && (f.len as usize) % 4096 == 0 && f.bounce_dst.is_none()
                {
                    let can_async = bounce_pool.is_some()
                        || BouncePool::new(f.len as usize, bounce_slots)
                            .map(|bp| {
                                bounce_pool = Some(bp);
                                true
                            })
                            .unwrap_or(false);
                    if can_async {
                        f.bounce_dst = Some(f.buf);
                        bounce_wait.push_back(f);
                        return;
                    }
                }
                // Last-resort synchronous fallback if BouncePool allocation failed under memory pressure.
                let mut bounced_ok = false;
                if cq.res == -libc::EFAULT && (f.len as usize) % 4096 == 0 {
                    let need = f.len as usize;
                    let need_alloc = match efault_bounce {
                        Some(ref b) => b.len < need,
                        None => true,
                    };
                    if need_alloc {
                        if let Ok(a) = crate::uring::Arena::new(need, false) {
                            efault_bounce = Some(a);
                        }
                    }
                    if let Some(ref b) = efault_bounce {
                        let mut done = 0usize;
                        let mut ok = true;
                        while done < need {
                            // SAFETY: `b.ptr + done` is 4 KiB-aligned anonymous RAM within `b.len`.
                            let rd = unsafe {
                                libc::pread(
                                    f.fd,
                                    b.ptr.add(done) as *mut libc::c_void,
                                    need - done,
                                    (f.off + done as u64) as libc::off_t,
                                )
                            };
                            if rd > 0 {
                                done += rd as usize;
                            } else if rd < 0
                                && std::io::Error::last_os_error().raw_os_error()
                                    == Some(libc::EINTR)
                            {
                                continue;
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok && done == need {
                            // SAFETY: `f.buf` is the caller-reserved PENDING slot of `need` bytes.
                            unsafe {
                                std::ptr::copy_nonoverlapping(b.ptr, f.buf, need);
                                #[cfg(feature = "npu-prefill")]
                                crate::qwen4_experts::Qwen4Experts::clean_moe_bank(f.buf, need);
                            }
                            bounced_ok = true;
                        }
                    }
                }
                if !bounced_ok {
                    if !f.retried {
                        // retry once, ahead of everything else this worker holds
                        c.retried.fetch_add(1, Relaxed);
                        f.retried = true;
                        retry_q.push(f);
                        return;
                    }
                    c.failed.fetch_add(1, Relaxed);
                    let mut e = q.error.lock().unwrap();
                    if e.is_none() {
                        *e = Some(format!(
                            "expert/N-gram read failed twice: res {} (wanted {} bytes) at offset {}",
                            cq.res, f.len, f.off
                        ));
                    }
                    f.join.failed.store(true, Release);
                }
            }
            if f.class == ReqClass::Prefetch {
                pf_inflight -= 1;
            }
            let j = &f.join;
            if j.left.fetch_sub(1, AcqRel) == 1 {
                // last part of the request
                if j.failed.load(Acquire) {
                    // SAFETY: as below.
                    unsafe { (*j.state).store(FAILED, Release) };
                    return;
                }
                let k = j.class as usize;
                let ns = j.t0.elapsed().as_nanos() as u64;
                if j.push_ns != 0 && q.trace_on.load(Relaxed) {
                    let done = now_ns();
                    q.stamps.lock().unwrap().push(ReadStamp {
                        class: j.class as u8,
                        push_ns: j.push_ns,
                        submit_ns: j.submit_ns.load(Acquire).max(j.push_ns),
                        done_ns: done,
                    });
                }
                c.completed[k].fetch_add(1, Relaxed);
                c.bytes[k].fetch_add(j.len as u64, Relaxed);
                c.lat_ns[k].fetch_add(ns, Relaxed);
                c.lat_max_ns[k].fetch_max(ns, Relaxed);
                // SAFETY: the state word lives in the cache / page table, which outlives the IO threads.
                unsafe { (*j.state).store(READY, Release) };
            }
        });
        for f in retry_q.drain(..) {
            batch.push_front(f);
        }
        if n > 0 {
            cap_changed = true;
        }
        if let Some(t0) = busy0.filter(|_| queued || n > 0) {
            c.busy_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
        }
        if ring.inflight == 0 && batch.is_empty() && backlog {
            cap_changed = true; // nothing in flight can free capacity later: look at the queue again
        }
        let idle_now = ring.inflight == 0
            && batch.is_empty()
            && bounce_wait.is_empty()
            && !backlog
            && q.fixed_buf_gen.load(Acquire) == unreg_gen
            && me.pushed.load(SeqCst) == seen;
        if q.stop.load(Acquire) && idle_now {
            return;
        }
        // Spin briefly between reads, then park without a periodic timer. Push, promotion
        // and buffer unregistration increment pushed before wake(). Stop sets its flag
        // before wake(). With SeqCst either we see that change below or wake() observes
        // sleeping and takes the queue lock before notifying, after wait releases it.
        if idle_now && !queued && n == 0 {
            idle += 1;
            if idle > t.idle_spins {
                let g = q.q.lock().unwrap();
                c.parks.fetch_add(1, Relaxed);
                me.sleeping.store(true, SeqCst);
                let g = me
                    .cv
                    .wait_while(g, |_| {
                        me.pushed.load(SeqCst) == seen && !q.stop.load(SeqCst)
                    })
                    .unwrap();
                me.sleeping.store(false, SeqCst);
                drop(g);
                idle = 0;
                continue;
            }
        } else {
            idle = 0;
        }
        std::hint::spin_loop();
    }
}

pub const IDLE_SPINS: u32 = 20_000;

fn ring_cap(cfg: &IoConfig) -> usize {
    cfg.qd as usize + 8
}

#[cfg(test)]
mod tests {
    #[test]
    fn busy_or_stopped_queue_never_reserves_a_hint_slot() {
        let queue = IoQueue::new();
        let mut pool = HintPool::default();
        let lock = queue.q.lock().unwrap();
        queue.try_hints(&mut pool, 8, |_| panic!("busy"));
        drop(lock);
        queue.stop();
        queue.try_hints(&mut pool, 8, |_| panic!("stopped"));
    }

    #[test]
    fn eviction_requires_every_worker_even_during_startup() {
        let q = IoQueue::new();
        q.workers.store(2, Release);
        for w in &q.w[..2] {
            w.alive.store(true, Release);
        }
        std::thread::scope(|scope| {
            let request = scope.spawn(|| q.unregister_fixed_buffers());
            while q.fixed_buf_gen.load(Acquire) == 0 {
                std::thread::yield_now();
            }
            q.counters.fixed_buf_bytes.store(4096, Release);
            q.w[0].fixed_buf_ack.store(1, Release);
            q.w[1].fixed_buf_failed.store(1, Release);
            assert!(!request.join().unwrap());
        });
        assert_eq!(q.counters.fixed_buf_bytes.load(Acquire), 4096);
        for w in &q.w[..2] {
            w.fixed_buf_ack.store(2, Release);
        }
        assert!(q.unregister_fixed_buffers());
    }

    use super::*;
    use crate::cache::{FAILED, PENDING, READY};
    use crate::uring::{open_direct, Arena};
    use std::io::Write;

    struct Scratch(std::path::PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
            let _ = std::fs::remove_dir(self.0.parent().unwrap());
        }
    }

    fn scratch(name: &str, bytes: usize) -> Scratch {
        let dir = std::env::temp_dir().join(format!("oxf-io-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = Scratch(dir.join("f.bin"));
        let data: Vec<u8> = (0..bytes)
            .map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[3])
            .collect();
        std::fs::File::create(&p.0)
            .unwrap()
            .write_all(&data)
            .unwrap();
        p
    }

    fn wait_state(s: &AtomicU8, want: u8, ms: u64) -> bool {
        let t = Instant::now();
        while t.elapsed().as_millis() < ms as u128 {
            if s.load(Acquire) == want {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        false
    }

    /// audit item: a short read is retried once, then the slot is FAILED and the error recorded; no abort
    #[test]
    fn short_read_fails_the_slot_not_the_process() {
        let p = scratch("short", 64 << 10);
        let Ok(fd) = open_direct(&p.0) else { return };
        let q = Arc::new(IoQueue::new());
        let h = spawn(
            q.clone(),
            IoConfig {
                qd: 8,
                prefetch_qd: 4,
                cpu: None,
            },
        );
        let arena = Arena::new(1 << 20, false).unwrap();
        let st = AtomicU8::new(PENDING);
        // 1 MiB from a 64 KiB file: short read
        q.push(Req {
            class: ReqClass::Demand,
            fd,
            buf: arena.ptr,
            len: 1 << 20,
            off: 0,
            state: &st,
        });
        assert!(wait_state(&st, FAILED, 5000), "slot not FAILED");
        assert_eq!(q.counters.retried.load(Relaxed), 1);
        assert_eq!(q.counters.failed.load(Relaxed), 1);
        assert!(q.take_error().unwrap().contains("failed twice"));
        // the thread still serves good reads afterwards
        let ok = AtomicU8::new(PENDING);
        q.push(Req {
            class: ReqClass::Demand,
            fd,
            buf: arena.ptr,
            len: 64 << 10,
            off: 0,
            state: &ok,
        });
        assert!(wait_state(&ok, READY, 5000), "good read after a failure");
        q.stop();
        h.join().unwrap();
        unsafe { libc_close(fd) };
    }

    /// FD-1: with tracing on every completed read leaves one stamp, push <= submit <= done; off records nothing
    /// (F-IO: also when the read is striped over several workers: still ONE stamp per read)
    #[test]
    fn trace_stamps_each_completed_read() {
        let p = scratch("stamps", 4 << 20);
        let Ok(fd) = open_direct(&p.0) else { return };
        for workers in [1usize, 3] {
            let q = Arc::new(IoQueue::new());
            let t = IoTuning {
                cpus: vec![usize::MAX; workers],
                split: workers as u32,
                ..IoTuning::default()
            };
            let h = spawn_tuned(
                q.clone(),
                IoConfig {
                    qd: 8,
                    prefetch_qd: 4,
                    cpu: None,
                },
                t,
            );
            let arena = Arena::new(4 << 20, false).unwrap();
            let a = AtomicU8::new(PENDING);
            q.push(Req {
                class: ReqClass::Demand,
                fd,
                buf: arena.ptr,
                len: 1 << 20,
                off: 0,
                state: &a,
            });
            assert!(wait_state(&a, READY, 5000));
            assert!(
                q.take_stamps().is_empty(),
                "stamps recorded while tracing is off"
            );
            q.set_trace(true);
            let sts: Vec<AtomicU8> = (0..3).map(|_| AtomicU8::new(PENDING)).collect();
            for (i, st) in sts.iter().enumerate() {
                let buf = unsafe { arena.ptr.add(i << 20) };
                q.push(Req {
                    class: ReqClass::Demand,
                    fd,
                    buf,
                    len: 1 << 20,
                    off: (i as u64) << 20,
                    state: st,
                });
            }
            for st in &sts {
                assert!(wait_state(st, READY, 5000));
            }
            let v = q.take_stamps();
            assert_eq!(v.len(), 3, "{workers} workers");
            for s in &v {
                assert!(
                    s.push_ns <= s.submit_ns && s.submit_ns <= s.done_ns,
                    "{s:?}"
                );
                assert_eq!(s.class, ReqClass::Demand as u8);
            }
            q.stop();
            h.join().unwrap();
        }
        unsafe { libc_close(fd) };
    }

    /// audit item: an idle IO thread parks (few wake-ups) and still answers a request promptly
    #[test]
    fn idle_thread_parks_and_wakes_on_push() {
        check_park_and_wake(IoTuning::default());
    }

    #[test]
    fn zero_spin_worker_parks_and_wakes_on_push() {
        check_park_and_wake(IoTuning {
            idle_spins: 0,
            ..IoTuning::default()
        });
    }

    fn check_park_and_wake(tuning: IoTuning) {
        let p = scratch(&format!("park-{}", tuning.idle_spins), 64 << 10);
        let Ok(fd) = open_direct(&p.0) else { return };
        let q = Arc::new(IoQueue::new());
        let h = spawn_tuned(
            q.clone(),
            IoConfig {
                qd: 8,
                prefetch_qd: 4,
                cpu: None,
            },
            tuning,
        );
        std::thread::sleep(std::time::Duration::from_millis(350));
        let parks = q.counters.parks.load(Relaxed);
        assert_eq!(parks, 1, "one uninterrupted idle period");
        let arena = Arena::new(64 << 10, false).unwrap();
        // a push must wake the parked thread at once. The median of
        // three idle -> push trials keeps this robust on a loaded machine (one sample at nice 19 / load 9 took > 50 ms)
        let mut ms = Vec::new();
        for _ in 0..3 {
            std::thread::sleep(std::time::Duration::from_millis(150)); // parked again
            let st = AtomicU8::new(PENDING);
            let t = Instant::now();
            q.push(Req {
                class: ReqClass::Demand,
                fd,
                buf: arena.ptr,
                len: 64 << 10,
                off: 0,
                state: &st,
            });
            assert!(wait_state(&st, READY, 2000));
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(
            ms[1] < 80.0,
            "median wake + read {:.1} ms (samples {ms:?})",
            ms[1]
        );
        q.stop();
        h.join().unwrap();
        unsafe { libc_close(fd) };
    }

    fn pattern(off: usize, len: usize) -> Vec<u8> {
        (off..off + len)
            .map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[3])
            .collect()
    }

    #[test]
    fn tuning_text_form() {
        assert_eq!(IoTuning::parse("").unwrap(), IoTuning::default());
        let t = IoTuning::parse("cpus=8,9,10;split=3;min=131072 align=65536;promote=1;spins=5")
            .unwrap();
        assert_eq!(
            (
                t.cpus.clone(),
                t.split,
                t.split_min,
                t.split_align,
                t.idle_spins
            ),
            (vec![8, 9, 10], 3, 131072, 65536, 5)
        );
        assert_eq!(
            IoTuning::parse("promote=0").unwrap(),
            IoTuning::default(),
            "promotion cannot be switched off"
        );
        let tr = IoTuning::parse("rocket=1").unwrap();
        assert!(tr.rocket && tr.fixed_file && tr.defer_taskrun);
        assert_eq!(t.workers(), 3);
        assert!(IoTuning::parse("cpus=1,2,3,4,5").is_err());
        assert!(IoTuning::parse("align=1000").is_err());
        assert!(IoTuning::parse("nope=1").is_err());
        assert!(IoTuning::parse("split").is_err());
    }

    #[test]
    fn stripes_cover_the_read_exactly() {
        for &(len, parts, align) in &[
            (1974272u32, 4u32, 4096u32),
            (2179072, 3, 65536),
            (2662400, 4, 262144),
            (1511424, 2, 4096),
            (4096, 4, 4096),
            (8192, 3, 4096),
        ] {
            let v: Vec<(u32, u32)> = IoQueue::stripe(len, parts, align).collect();
            assert!(v.len() as u32 <= parts && !v.is_empty());
            let mut at = 0;
            for &(o, l) in &v {
                assert_eq!(o, at);
                assert!(
                    l > 0 && o % align == 0 && l % 4096 == 0,
                    "{len} {parts} {align}: {v:?}"
                );
                at += l;
            }
            assert_eq!(at, len, "{len} {parts} {align}: {v:?}");
        }
    }

    /// F-IO: a read striped over 3 workers lands the same bytes as the file holds (all four slot sizes of the
    /// sidecar, at an unaligned-to-stripe offset), and counts as ONE completed request
    #[test]
    fn striped_read_is_byte_identical() {
        let p = scratch("stripe", 8 << 20);
        let Ok(fd) = open_direct(&p.0) else { return };
        for tuning in [
            "cpus=0,0,0;split=3;min=65536",
            "cpus=0,0,0,0;split=4;align=262144",
            "cpus=0,0;split=1",
            "cpus=0,0,0;split=3;sqpoll=;ffile=1",
            "cpus=0,0;split=2;defer=1",
        ] {
            let q = Arc::new(IoQueue::new());
            let mut t = IoTuning::parse(tuning).unwrap();
            t.cpus = vec![usize::MAX; t.cpus.len()]; // unpinned workers in the test
            let h = spawn_tuned_unpinned(
                q.clone(),
                IoConfig {
                    qd: 8,
                    prefetch_qd: 4,
                    cpu: None,
                },
                t,
            );
            let arena = Arena::new(4 << 20, false).unwrap();
            let mut done = 0;
            for &len in &[1974272usize, 2179072, 1511424, 2662400, 4096] {
                let off = 4096 * 37;
                let st = AtomicU8::new(PENDING);
                unsafe { std::ptr::write_bytes(arena.ptr, 0xEE, len + 4096) };
                q.push(Req {
                    class: ReqClass::Demand,
                    fd,
                    buf: arena.ptr,
                    len: len as u32,
                    off: off as u64,
                    state: &st,
                });
                assert!(
                    wait_state(&st, READY, 5000),
                    "{tuning}: read of {len} not READY"
                );
                let got = unsafe { std::slice::from_raw_parts(arena.ptr, len + 4096) };
                assert!(
                    got[..len] == pattern(off, len)[..],
                    "{tuning}: bytes differ for len {len}"
                );
                assert!(
                    got[len..].iter().all(|&b| b == 0xEE),
                    "{tuning}: wrote past the read"
                );
                done += 1;
                assert_eq!(q.counters.completed[0].load(Relaxed), done);
            }
            assert!(q.counters.parts.load(Relaxed) >= done);
            q.stop();
            h.join().unwrap();
        }
        unsafe { libc_close(fd) };
    }

    /// F-IO: one failing part fails the whole request exactly once (FAILED, one error), the other parts' bytes
    /// do not flip it READY
    #[test]
    fn striped_short_read_fails_the_slot() {
        let p = scratch("stripeshort", 1 << 20);
        let Ok(fd) = open_direct(&p.0) else { return };
        let q = Arc::new(IoQueue::new());
        let t = IoTuning {
            cpus: vec![usize::MAX; 4],
            split: 4,
            ..IoTuning::default()
        };
        let h = spawn_tuned_unpinned(
            q.clone(),
            IoConfig {
                qd: 8,
                prefetch_qd: 4,
                cpu: None,
            },
            t,
        );
        let arena = Arena::new(2 << 20, false).unwrap();
        let st = AtomicU8::new(PENDING);
        // 2 MiB from a 1 MiB file: parts 0-1 succeed, parts 2-3 read 0 bytes
        q.push(Req {
            class: ReqClass::Demand,
            fd,
            buf: arena.ptr,
            len: 2 << 20,
            off: 0,
            state: &st,
        });
        assert!(wait_state(&st, FAILED, 5000), "slot not FAILED");
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert_eq!(st.load(Acquire), FAILED);
        assert_eq!(q.counters.completed[0].load(Relaxed), 0);
        assert_eq!(q.counters.retried.load(Relaxed), 2);
        assert_eq!(q.counters.failed.load(Relaxed), 2);
        assert!(q.take_error().unwrap().contains("failed twice"));
        q.stop();
        h.join().unwrap();
        unsafe { libc_close(fd) };
    }

    /// F-IO: a queued prefetch is promoted to demand and overtakes the prefetch backlog (default tuning too)
    #[test]
    #[expect(clippy::needless_range_loop)]
    fn queued_prefetch_is_promoted() {
        let p = scratch("promote", 4 << 20);
        let Ok(fd) = open_direct(&p.0) else { return };
        let q0 = IoQueue::new();
        let dummy = AtomicU8::new(PENDING);
        assert_eq!(
            q0.promote(&dummy),
            Promote::InFlight,
            "nothing queued for this slot"
        );
        let q = Arc::new(IoQueue::new());
        let t = IoTuning {
            cpus: vec![usize::MAX; 2],
            split: 2,
            ..IoTuning::default()
        };
        const N: usize = 200;
        let arena = Arena::new(N << 20, false).unwrap();
        let st: Vec<AtomicU8> = (0..N).map(|_| AtomicU8::new(PENDING)).collect();
        // queue the backlog BEFORE the workers start (push only needs the configured queue), one prefetch in flight at a time
        q.configure(&t);
        for i in 0..N {
            q.push(Req {
                class: ReqClass::Prefetch,
                fd,
                buf: unsafe { arena.ptr.add(i << 20) },
                len: 1 << 20,
                off: ((i % 4) << 20) as u64,
                state: &st[i],
            });
        }
        assert_eq!(q.promote(&st[N - 1]), Promote::Moved);
        assert_eq!(
            q.promote(&st[N - 1]),
            Promote::InFlight,
            "already in the demand class: nothing left to move"
        );
        let h = spawn_tuned_unpinned(
            q.clone(),
            IoConfig {
                qd: 8,
                prefetch_qd: 1,
                cpu: None,
            },
            t,
        );
        assert!(wait_state(&st[N - 1], READY, 10000));
        let before = q.counters.completed[2].load(Relaxed);
        assert!(
            before < (N / 2) as u64,
            "the promoted read finished after {before} of {N} queued prefetches"
        );
        assert_eq!(
            q.counters.promoted.load(Relaxed),
            1,
            "an unsplit prefetch is one part"
        );
        let got = unsafe { std::slice::from_raw_parts(arena.ptr.add((N - 1) << 20), 1 << 20) };
        assert!(got == &pattern(((N - 1) % 4) << 20, 1 << 20)[..]);
        for s in &st {
            assert!(wait_state(s, READY, 20000));
        }
        assert_eq!(q.counters.completed[2].load(Relaxed), N as u64);
        q.stop();
        h.join().unwrap();
        unsafe { libc_close(fd) };
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn push_batch_multi_worker_reads_exact() {
        let p = scratch("batch", 2 << 20);
        let Ok(fd) = open_direct(&p.0) else { return };
        let q = Arc::new(IoQueue::new());
        let t = IoTuning {
            cpus: vec![usize::MAX; 4],
            fixed_file: true,
            defer_taskrun: true,
            ..IoTuning::default()
        };
        let h = spawn_tuned_unpinned(
            q.clone(),
            IoConfig {
                qd: 64,
                prefetch_qd: 32,
                cpu: None,
            },
            t,
        );
        const N: usize = 32;
        const BLK: usize = 64 << 10;
        let arena = Arena::new(N * BLK, false).unwrap();
        let st: Vec<AtomicU8> = (0..N).map(|_| AtomicU8::new(PENDING)).collect();
        let mut reqs = Vec::with_capacity(N);
        for i in 0..N {
            reqs.push(Req {
                class: ReqClass::Demand,
                fd,
                buf: unsafe { arena.ptr.add(i * BLK) },
                len: BLK as u32,
                off: (i * BLK) as u64,
                state: &st[i],
            });
        }
        q.push_batch(&mut reqs);
        assert!(reqs.is_empty());
        for s in &st {
            assert!(wait_state(s, READY, 10000), "batched read timed out");
        }
        let want: Vec<u8> = (0..(N * BLK))
            .map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[3])
            .collect();
        let got = unsafe { std::slice::from_raw_parts(arena.ptr, N * BLK) };
        assert_eq!(got, &want[..]);
        assert_eq!(q.counters.completed[0].load(Relaxed), N as u64);
        q.stop();
        h.join().unwrap();
        unsafe { libc_close(fd) };
    }

    #[cfg(target_os = "linux")]
    fn thread_cpu_ns(pt: libc::pthread_t) -> u64 {
        let mut cid: libc::clockid_t = 0;
        // SAFETY: `pt` is a live worker thread owned by the test until `h.join()`.
        let rc = unsafe { libc::pthread_getcpuclockid(pt, &mut cid) };
        assert_eq!(rc, 0, "pthread_getcpuclockid failed: {rc}");
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        let rc = unsafe { libc::clock_gettime(cid, &mut ts) };
        assert_eq!(rc, 0, "clock_gettime failed: {rc}");
        (ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64)
    }

    /// Idle quiescence: 4 parked IO workers stay parked without periodic wakeups,
    /// burning near-zero CPU (< 5 ms over 300 ms wall) and still waking cleanly on push.
    #[test]
    #[cfg(target_os = "linux")]
    fn idle_four_workers_consume_near_zero_cpu_and_wake_on_push() {
        let p = scratch("idle4", 1 << 20);
        let Ok(fd) = open_direct(&p.0) else { return };
        let q = Arc::new(IoQueue::new());
        let t = IoTuning {
            cpus: vec![usize::MAX; 4],
            split: 4,
            ..IoTuning::default()
        };
        let h = spawn_tuned_unpinned(
            q.clone(),
            IoConfig {
                qd: 8,
                prefetch_qd: 4,
                cpu: None,
            },
            t,
        );
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while !q.w[..4]
            .iter()
            .all(|w| w.sleeping.load(SeqCst) && w.pthread.load(Acquire) != 0)
        {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for 4 IO workers to park"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let pthreads: Vec<libc::pthread_t> = q.w[..4]
            .iter()
            .map(|w| w.pthread.load(Acquire) as libc::pthread_t)
            .collect();
        let cpu0: u64 = pthreads.iter().map(|&pt| thread_cpu_ns(pt)).sum();
        let parks0 = q.counters.parks.load(Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(300));
        let cpu1: u64 = pthreads.iter().map(|&pt| thread_cpu_ns(pt)).sum();
        let parks1 = q.counters.parks.load(Relaxed);
        let cpu_ms = cpu1.saturating_sub(cpu0) as f64 / 1e6;
        assert!(
            cpu_ms < 5.0,
            "4 idle IO workers burned {cpu_ms:.2} ms CPU over 300 ms wall (parks {parks0} -> {parks1})"
        );
        assert_eq!(parks1, parks0, "workers must stay parked until notified");
        // Verify a striped demand read wakes all 4 parked workers cleanly and promptly.
        let arena = Arena::new(1 << 20, false).unwrap();
        let st = AtomicU8::new(PENDING);
        let t0 = Instant::now();
        q.push(Req {
            class: ReqClass::Demand,
            fd,
            buf: arena.ptr,
            len: 1 << 20,
            off: 0,
            state: &st,
        });
        assert!(wait_state(&st, READY, 2000), "woken read did not complete");
        let wake_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(wake_ms < 500.0, "wake + striped read took {wake_ms:.1} ms");
        let got = unsafe { std::slice::from_raw_parts(arena.ptr, 1 << 20) };
        assert_eq!(got, &pattern(0, 1 << 20)[..]);
        q.stop();
        h.join().unwrap();
        unsafe { libc_close(fd) };
    }

    /// as `spawn_tuned`, with cpu ids of usize::MAX meaning "do not pin" (tests run on whatever cores are free)
    fn spawn_tuned_unpinned(
        q: Arc<IoQueue>,
        cfg: IoConfig,
        t: IoTuning,
    ) -> std::thread::JoinHandle<()> {
        spawn_tuned(q, cfg, t)
    }

    /// Rocket Mode (`SQPOLL` auto-probe + `IOSQE_FIXED_FILE` + `IORING_OP_READ_FIXED`) in `io.rs`:
    /// verifies multi-worker bit-exact parity vs standard read, upfront fixed-FD & fixed-buffer
    /// registration, and safe `unregister_fixed_buffers()` before `madvise(MADV_DONTNEED)`.
    #[test]
    fn rocket_multi_worker_fixed_buf_and_madv_dontneed_parity() {
        let p = scratch("rocket-fbuf", 4 << 20);
        let Ok(fd) = open_direct(&p.0) else { return };
        let arena = Arena::new(2 << 20, true).unwrap();
        let reg_len = 512 << 10; // 512 KiB x 2 workers = 1 MiB (fits 8 MiB RLIMIT_MEMLOCK under parallel tests)
        let q = Arc::new(IoQueue::new());
        let t = IoTuning {
            cpus: vec![usize::MAX; 2],
            split: 2,
            rocket: true,
            sqpoll: true,
            sqpoll_idle_ms: crate::uring::ROCKET_SQPOLL_IDLE_MS,
            fixed_file: true,
            fixed_fds: vec![fd],
            defer_taskrun: true,
            fixed_buf: Some((arena.ptr as usize, reg_len)),
            ..IoTuning::default()
        };
        let h = spawn_tuned_unpinned(
            q.clone(),
            IoConfig {
                qd: 16,
                prefetch_qd: 8,
                cpu: None,
            },
            t,
        );

        let st = AtomicU8::new(PENDING);
        unsafe { std::ptr::write_bytes(arena.ptr, 0xAA, reg_len) };
        q.push(Req {
            class: ReqClass::Demand,
            fd,
            buf: arena.ptr,
            len: reg_len as u32,
            off: 1 << 20,
            state: &st,
        });
        assert!(wait_state(&st, READY, 5000), "rocket read did not complete");
        let got = unsafe { std::slice::from_raw_parts(arena.ptr, reg_len) };
        assert_eq!(got, &pattern(1 << 20, reg_len)[..]);
        #[cfg(target_os = "macos")]
        assert_eq!(q.counters.fixed_file_workers.load(Relaxed), 0);
        #[cfg(target_os = "linux")]
        {
            assert!(
                q.counters.fixed_file_workers.load(Relaxed) >= 2,
                "expected upfront fixed_file registration on both Rocket workers"
            );
            assert!(
                q.counters.sqpoll_workers.load(Relaxed) + q.counters.defer_workers.load(Relaxed)
                    >= 2,
                "expected Rocket workers to activate SQPOLL or DEFER_TASKRUN"
            );
            if crate::uring::probe_memlock_limit() >= (4 << 20) {
                assert!(
                    q.counters.fixed_buf_bytes.load(Relaxed) >= reg_len as u64,
                    "expected READ_FIXED buffer registration within RLIMIT_MEMLOCK"
                );
            }
        }
        // Unregister fixed buffers synchronously BEFORE `MADV_DONTNEED`, then verify a subsequent
        // read populates the freshly faulted anonymous pages bit-exact (no stale pinned pages!).
        assert!(q.unregister_fixed_buffers());
        assert_eq!(q.counters.fixed_buf_bytes.load(Acquire), 0);
        unsafe {
            libc::madvise(
                arena.ptr as *mut libc::c_void,
                arena.len,
                libc::MADV_DONTNEED,
            );
        }
        let st2 = AtomicU8::new(PENDING);
        q.push(Req {
            class: ReqClass::Demand,
            fd,
            buf: arena.ptr,
            len: 1 << 20,
            off: 2 << 20,
            state: &st2,
        });
        assert!(
            wait_state(&st2, READY, 5000),
            "post-unregister read did not complete"
        );
        let got2 = unsafe { std::slice::from_raw_parts(arena.ptr, 1 << 20) };
        assert_eq!(
            got2,
            &pattern(2 << 20, 1 << 20)[..],
            "post-MADV_DONTNEED read must not DMA into stale pinned pages"
        );

        q.stop();
        h.join().unwrap();
        unsafe { libc_close(fd) };
    }

    /// Idle quiescence with 4 Rocket Mode (`SQPOLL` `sq_thread_idle = 20 ms`) IO workers:
    /// after a warmup read, both the 4 `oxf-io*` userspace threads AND the kernel SQPOLL poll
    /// threads sleep cleanly, burning near-zero CPU (< 5 ms over 300 ms wall) and waking promptly
    /// on the next demand read.
    #[test]
    #[cfg(target_os = "linux")]
    fn rocket_idle_four_workers_consume_near_zero_cpu_and_wake_on_push() {
        let p = scratch("rocket-idle4", 1 << 20);
        let Ok(fd) = open_direct(&p.0) else { return };
        let q = Arc::new(IoQueue::new());
        let t = IoTuning {
            cpus: vec![usize::MAX; 4],
            split: 4,
            rocket: true,
            sqpoll: true,
            sqpoll_idle_ms: crate::uring::ROCKET_SQPOLL_IDLE_MS,
            fixed_file: true,
            fixed_fds: vec![fd],
            defer_taskrun: true,
            ..IoTuning::default()
        };
        let h = spawn_tuned_unpinned(
            q.clone(),
            IoConfig {
                qd: 8,
                prefetch_qd: 4,
                cpu: None,
            },
            t,
        );
        // Run one warmup striped read so all 4 rings & SQPOLL kernel threads spin up first.
        let arena = Arena::new(1 << 20, false).unwrap();
        let st_warm = AtomicU8::new(PENDING);
        q.push(Req {
            class: ReqClass::Demand,
            fd,
            buf: arena.ptr,
            len: 1 << 20,
            off: 0,
            state: &st_warm,
        });
        assert!(wait_state(&st_warm, READY, 5000), "warmup read timed out");

        // Wait for all 4 userspace workers to park AND for SQPOLL `sq_thread_idle` (20 ms) to elapse.
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        while !q.w[..4]
            .iter()
            .all(|w| w.sleeping.load(SeqCst) && w.pthread.load(Acquire) != 0)
        {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for 4 Rocket IO workers to park"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        std::thread::sleep(std::time::Duration::from_millis(60));

        let pthreads: Vec<libc::pthread_t> = q.w[..4]
            .iter()
            .map(|w| w.pthread.load(Acquire) as libc::pthread_t)
            .collect();
        let cpu0: u64 = pthreads.iter().map(|&pt| thread_cpu_ns(pt)).sum();
        let parks0 = q.counters.parks.load(Relaxed);
        std::thread::sleep(std::time::Duration::from_millis(300));
        let cpu1: u64 = pthreads.iter().map(|&pt| thread_cpu_ns(pt)).sum();
        let parks1 = q.counters.parks.load(Relaxed);
        let cpu_ms = cpu1.saturating_sub(cpu0) as f64 / 1e6;
        assert!(
            cpu_ms < 5.0,
            "4 idle Rocket IO workers burned {cpu_ms:.2} ms CPU over 300 ms wall (parks {parks0} -> {parks1})"
        );
        assert_eq!(parks1, parks0, "workers must stay parked until notified");

        // Verify a striped demand read wakes all 4 parked Rocket workers (and sleeping SQPOLL threads!).
        let st = AtomicU8::new(PENDING);
        unsafe { std::ptr::write_bytes(arena.ptr, 0x55, 1 << 20) };
        let t0 = Instant::now();
        q.push(Req {
            class: ReqClass::Demand,
            fd,
            buf: arena.ptr,
            len: 1 << 20,
            off: 0,
            state: &st,
        });
        assert!(
            wait_state(&st, READY, 2000),
            "woken Rocket read did not complete"
        );
        let wake_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(
            wake_ms < 500.0,
            "Rocket wake + striped read took {wake_ms:.1} ms"
        );
        let got = unsafe { std::slice::from_raw_parts(arena.ptr, 1 << 20) };
        assert_eq!(got, &pattern(0, 1 << 20)[..]);

        q.stop();
        h.join().unwrap();
        unsafe { libc_close(fd) };
    }

    extern "C" {
        #[link_name = "close"]
        fn libc_close(fd: i32) -> i32;
    }
}
