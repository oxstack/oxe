//! Persistent pinned worker pool with a sense-reversing spin barrier.
//!
//! - `Pool::new(cpus)` creates `cpus.len() - 1` worker threads once, each pinned to one
//!   core with `sched_setaffinity`; the calling thread becomes worker 0 and is pinned to
//!   `cpus[0]`. No thread is created per op or per token. Dropping the pool gives the
//!   calling thread its original CPU mask back (threads it spawns later inherit that mask:
//!   without the restore, a later 12-thread stage ran all its threads on one core).
//! - `Pool::run(job)` publishes `job` through a "go" epoch, runs it on every worker
//!   (including the caller) and ends with one full barrier (the join), which is counted.
//! - Idle workers spin on the epoch for `idle_spin` and then sleep on a futex, so an idle
//!   server costs nothing; long barrier waits also yield and park.
//! - `Barrier` is a sense-reversing barrier on cache-line-padded atomics. The
//!   last arriver bumps an episode counter, so barriers/token is measured, not assumed.

#[cfg(target_os = "linux")]
pub type Affinity = libc::cpu_set_t;
#[cfg(target_os = "macos")]
mod darwin;
#[cfg(target_os = "macos")]
pub use darwin::*;
#[cfg(target_os = "macos")]
use darwin::{futex_wait, futex_wake_all, in_mask};
pub mod cli;
pub mod decode_team;
pub mod hetero;
pub mod placement;
pub mod thermal;
mod worker_barrier;
pub use worker_barrier::WorkerBarrier;
#[cfg(target_os = "linux")]
pub mod thp;

use std::cell::UnsafeCell;
use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::*};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Two cache lines: Oryon has 64-byte lines but adjacent-line prefetch pairs them.
#[repr(align(128))]
#[derive(Default)]
pub struct Padded<T>(pub T);

impl<T> std::ops::Deref for Padded<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

#[derive(Default)]
struct Arrival {
    arrived: AtomicU32,
    episodes: AtomicU64,
}

/// Sense-reversing spin barrier for a fixed team size.
pub struct Barrier {
    n: u32,
    cluster_quorum: u8,
    cluster_map: [(u8, u8); 12],
    arrival: Padded<Arrival>,
    clusters: [Padded<AtomicU32>; 3],
    sense: Padded<AtomicU32>,
}

// Bit zero is the sense. A waiter sets bit one before sleeping on that same word.
const PARKED: u32 = 2;

// A monitor notification covers publication, but an idle worker also needs
// periodic events to reach the futex timeout check without any publisher.
const ACTIVE_SPINS: u32 = 32;
// Bound active polling on heterogeneous Apple cores before address waits.
// On Linux Oryon, short decode phases (e.g. attention/FFN) have 50-200 us
// inter-thread skew; spinning ~250 us before monitored waits avoids premature
// futex sleeps across hundreds of barriers per token.
const SHORT_PHASE_SPINS: u32 = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
    2048
} else {
    16_384
};
// On homogeneous Qualcomm Oryon Linux CPUs, short decode phases have 50-200 us
// inter-thread skew; spinning ~250 us before monitored waits avoids premature
// futex sleeps across hundreds of barriers per token without affecting
// heterogeneous Linux AArch64 hosts (such as Apple Silicon Linux).
const ORYON_SHORT_PHASE_SPINS: u32 = 262_144;

#[inline]
fn has_events() -> bool {
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    {
        static HAVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // SAFETY: getauxval reads the process auxiliary vector without pointers.
        *HAVE.get_or_init(|| unsafe { libc::getauxval(libc::AT_HWCAP) & libc::HWCAP_EVTSTRM != 0 })
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
    false
}

#[inline]
fn event_wait(_word: &AtomicU32, _old: u32) {
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    // SAFETY: the aligned atomic stays live. Drain the local event before
    // arming the monitor. A racing store either changes the LDAXR result
    // or signals the monitor, even between CMP and WFE. Clear the monitor
    // on both exits. Callers recheck with Acquire after any spurious wake.
    unsafe {
        std::arch::asm!(
            "sevl",
            "wfe",
            "ldaxr {tmp:w}, [{ptr}]",
            "cmp {tmp:w}, {old:w}",
            "b.ne 2f",
            "wfe",
            "2:",
            "clrex",
            tmp = out(reg) _, ptr = in(reg) _word.as_ptr(), old = in(reg) _old,
            options(nostack)
        );
    }
}

impl Barrier {
    pub fn new(n: usize) -> Barrier {
        assert!(n >= 1);
        let mut cluster_map = [(0u8, 0u8); 12];
        let cluster_quorum = if (6..=12).contains(&n) {
            for (tid, slot) in cluster_map.iter_mut().enumerate().take(n) {
                let idx = tid / 4;
                let size = (n - 4 * idx).min(4);
                *slot = (idx as u8, size as u8);
            }
            (n as u32).div_ceil(4) as u8
        } else {
            0
        };
        Barrier {
            n: n as u32,
            cluster_quorum,
            cluster_map,
            arrival: Padded::default(),
            clusters: Default::default(),
            sense: Padded::default(),
        }
    }

    /// Build a barrier whose hierarchical arrival groups match actual L2 cache
    /// clusters when `cpus` spans 2..=3 clusters (e.g. cluster-strided 3x4 Oryon).
    pub fn new_for_cpus(cpus: &[usize]) -> Barrier {
        #[cfg(target_os = "linux")]
        {
            Self::new_for_cpus_from(std::path::Path::new("/sys/devices/system/cpu"), cpus)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Barrier::new(cpus.len())
        }
    }

    #[cfg(any(test, target_os = "linux"))]
    pub(crate) fn new_for_cpus_from(sysfs_cpu_root: &std::path::Path, cpus: &[usize]) -> Barrier {
        let mut b = Barrier::new(cpus.len());
        if (6..=12).contains(&cpus.len()) {
            let mut raw = [0usize; 12];
            let mut distinct = [0usize; 4];
            let mut ndistinct = 0usize;
            let mut ok = true;
            for (i, &cpu) in cpus.iter().enumerate() {
                let Some(cid) = placement::read_l2_cluster_from_sysfs(sysfs_cpu_root, cpu) else {
                    ok = false;
                    break;
                };
                raw[i] = cid;
                if !distinct[..ndistinct].contains(&cid) {
                    if ndistinct == 3 {
                        ok = false;
                        break;
                    }
                    distinct[ndistinct] = cid;
                    ndistinct += 1;
                }
            }
            if ok && (2..=3).contains(&ndistinct) {
                let mut counts = [0u8; 3];
                let mut mapped = [0u8; 12];
                for i in 0..cpus.len() {
                    let idx = distinct[..ndistinct]
                        .iter()
                        .position(|&c| c == raw[i])
                        .unwrap();
                    mapped[i] = idx as u8;
                    counts[idx] += 1;
                }
                for i in 0..cpus.len() {
                    let idx = mapped[i] as usize;
                    b.cluster_map[i] = (mapped[i], counts[idx]);
                }
                b.cluster_quorum = ndistinct as u8;
            }
        }
        b
    }

    pub fn team_size(&self) -> usize {
        self.n as usize
    }

    /// Wait until all `n` threads have arrived. `local_sense` is per-thread state that
    /// starts at 0 and must only be used with this barrier.
    #[inline]
    pub fn wait(&self, local_sense: &mut u32) {
        self.wait_with_spins(local_sense, ACTIVE_SPINS, 1024, true, None);
    }

    // Pool phases have fixed worker indices. Public wait and the pool join
    // have no cluster membership and continue to use the full quorum.
    fn cluster(&self, tid: usize) -> Option<(&AtomicU32, u32)> {
        if self.cluster_quorum == 0 || tid >= self.cluster_map.len() {
            return None;
        }
        let (index, size) = self.cluster_map[tid];
        if size == 0 {
            return None;
        }
        Some((&self.clusters[index as usize], size as u32))
    }

    #[inline]
    fn wait_with_spins(
        &self,
        local_sense: &mut u32,
        spins: u32,
        polling: u32,
        yield_first: bool,
        cluster: Option<(&AtomicU32, u32)>,
    ) {
        let s = *local_sense ^ 1;
        *local_sense = s;
        if self.n == 1 {
            self.arrival.episodes.fetch_add(1, Relaxed);
            return;
        }
        // AcqRel: release this thread's writes before the barrier; the last arriver
        // acquires everyone's and republishes them with the sense swap below.
        // The last local arrival carries the group's writes to the global
        // counter. Reset before publishing so the next phase cannot race it.
        let (leader, quorum) = if let Some((local, size)) = cluster {
            let last = local.fetch_add(1, AcqRel) + 1 == size;
            if last {
                local.store(0, Relaxed);
            }
            (last, self.cluster_quorum as u32)
        } else {
            (true, self.n)
        };
        if leader && self.arrival.arrived.fetch_add(1, AcqRel) + 1 == quorum {
            self.arrival.arrived.store(0, Relaxed);
            self.arrival.episodes.fetch_add(1, Relaxed);
            if self.sense.swap(s, Release) & PARKED != 0 {
                futex_wake_all(&self.sense);
            }
        } else {
            let events = has_events();
            let attempts = if events {
                spins + 2
            } else if cfg!(all(
                target_arch = "aarch64",
                any(target_os = "linux", target_os = "macos")
            )) {
                polling
            } else {
                1024
            };
            for i in 0..attempts {
                if self.sense.load(Acquire) & 1 == s {
                    return;
                }
                if events && i >= spins {
                    event_wait(&self.sense, s ^ 1);
                } else {
                    spin_loop();
                }
            }
            if self.sense.load(Acquire) & 1 != s {
                self.park(s, yield_first);
            }
        }
    }

    #[cold]
    fn park(&self, target: u32, yield_first: bool) {
        if yield_first {
            std::thread::yield_now();
        }
        let old = target ^ 1;
        let parked = old | PARKED;
        // Registration and release race on one word. If release wins, the CAS
        // fails and the futex value check prevents a missed wake. The next
        // generation cannot finish until this participant has returned.
        let _ = self.sense.compare_exchange(old, parked, Relaxed, Relaxed);
        while self.sense.load(Acquire) == parked {
            futex_wait(&self.sense, parked);
        }
    }

    /// Number of completed barrier episodes so far.
    pub fn episodes(&self) -> u64 {
        self.arrival.episodes.load(Relaxed)
    }
}

/// Per-thread handle passed to jobs.
pub struct Ctx<'a> {
    pub tid: usize,
    pub nthreads: usize,
    barrier: &'a Barrier,
    cluster: Option<(&'a AtomicU32, u32)>,
    sense: &'a mut u32,
    short_phases: bool,
}

#[inline]
fn short_phase_spins() -> u32 {
    static CAP: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("OXE_SPIN_CAP")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&v| v <= 1_000_000)
            .unwrap_or_else(|| {
                if is_snapdragon() {
                    ORYON_SHORT_PHASE_SPINS
                } else {
                    SHORT_PHASE_SPINS
                }
            })
    })
}

impl Ctx<'_> {
    #[inline]
    pub fn barrier(&mut self) {
        if self.short_phases {
            self.short_phase_barrier();
        } else {
            self.barrier
                .wait_with_spins(self.sense, ACTIVE_SPINS, 1024, true, self.cluster);
        }
    }

    /// Use the short-phase wait for subsequent barriers inside this job.
    /// Call on every participant before entering the first phase.
    pub fn use_short_phase_barriers(&mut self) {
        self.short_phases = true;
    }

    /// For short, repeated phases on a pinned team. Allow more active polling
    /// before monitored waits on Linux AArch64. Delayed participants still park.
    #[inline]
    pub fn short_phase_barrier(&mut self) {
        let spins = short_phase_spins();
        self.barrier
            .wait_with_spins(self.sense, spins, spins, false, self.cluster);
    }
}

type JobPtr = *const (dyn Fn(&mut Ctx) + Sync);

struct Shared {
    n: usize,
    epoch: Padded<AtomicU32>,
    sleepers: Padded<AtomicU32>,
    shutdown: Padded<AtomicBool>,
    /// a `run` is in progress (REVIEW-v0.1.1 S6: `run(&self)` is reachable from two threads
    /// through `&Pool`; the second one must not touch `job` / `senses[0]`)
    busy: Padded<AtomicBool>,
    idle_spin: Duration,
    job: UnsafeCell<Option<JobPtr>>,
    barrier: Barrier,
    // Partial teams reuse their quorum and terminal sense across dispatches.
    prefixes: Vec<Barrier>,
    /// Per-thread barrier sense (each slot touched only by its owner).
    senses: Vec<Padded<UnsafeCell<u32>>>,
}

// SAFETY: `job` is written only by the owner thread while every worker is parked between
// epochs (after the join barrier of the previous run), and read by workers only after
// they observe the new epoch (Acquire), which orders the write before the read. Each
// `senses[i]` is accessed only by thread i.
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Pool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    cpus: Vec<usize>,
    tids: Arc<Vec<AtomicU32>>,
    /// The creating thread's CPU mask before `new` pinned it (restored on drop), if readable.
    caller_mask: Option<Affinity>,
}

#[cfg(any(test, target_os = "linux"))]
fn apple_cpuinfo(info: &str) -> bool {
    let mut ids = info
        .lines()
        .filter_map(|line| {
            let (key, value) = line.split_once(':')?;
            (key.trim() == "CPU implementer").then(|| value.trim())
        })
        .peekable();
    ids.peek().is_some() && ids.all(|id| id == "0x61")
}

/// Linux exposes the MIDR implementer without a privileged register read.
/// Unknown and mixed-vendor hosts keep the existing placement policy.
#[cfg(target_os = "linux")]
pub fn is_apple_silicon() -> bool {
    static APPLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *APPLE.get_or_init(|| {
        cfg!(all(target_os = "linux", target_arch = "aarch64"))
            && std::fs::read_to_string("/proc/cpuinfo").is_ok_and(|info| apple_cpuinfo(&info))
    })
}

fn m2_compatible(dt: &[u8]) -> bool {
    dt.split(|&b| b == 0).any(|id| id == b"apple,t8112")
}

// FITQ dispatch can be the first caller. Keep both probes off the heap.
fn read_device_tree_compatible(buf: &mut [u8; 512]) -> Option<&[u8]> {
    use std::io::Read;
    for path in [
        "/proc/device-tree/compatible",
        "/sys/firmware/devicetree/base/compatible",
    ] {
        let Ok(mut file) = std::fs::File::open(path) else {
            continue;
        };
        let mut used = 0;
        while used < buf.len() {
            match file.read(&mut buf[used..]) {
                Ok(0) => return Some(&buf[..used]),
                Ok(n) => used += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        // Never match a truncated ID at the buffer boundary.
        if used == buf.len() {
            return buf.iter().rposition(|&b| b == 0).map(|i| &buf[..i]);
        }
    }
    None
}

/// Match the base Apple M2 on Linux by its exact device-tree compatible ID.
pub fn is_linux_m2() -> bool {
    static M2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(all(target_os = "linux", target_arch = "aarch64"))
        && *M2.get_or_init(|| read_device_tree_compatible(&mut [0; 512]).is_some_and(m2_compatible))
}

#[test]
fn m2_requires_exact_device() {
    assert!(m2_compatible(b"board\0apple,t8112\0apple,arm-platform"));
    assert!(!m2_compatible(b"apple,t81120\0apple,t8103"));
}

/// Compute masks of live server engines, including teams still starting up.
#[cfg(target_os = "linux")]
static COMPUTE: std::sync::Mutex<Vec<Arc<[usize]>>> = std::sync::Mutex::new(Vec::new());

#[cfg(target_os = "linux")]
pub struct ComputeReservation(Arc<[usize]>);

#[cfg(target_os = "linux")]
impl ComputeReservation {
    pub fn new(cpus: &[usize]) -> Self {
        let team = Arc::<[usize]>::from(cpus);
        COMPUTE.lock().unwrap().push(team.clone());
        Self(team)
    }
}

#[cfg(target_os = "linux")]
impl Drop for ComputeReservation {
    fn drop(&mut self) {
        COMPUTE.lock().unwrap().retain(|t| !Arc::ptr_eq(t, &self.0));
    }
}

#[cfg(target_os = "linux")]
fn helper_cpu(allowed: &[usize], teams: &[Arc<[usize]>], index: usize) -> Option<usize> {
    if teams.is_empty() {
        return None;
    }
    let mut spare: Vec<_> = allowed
        .iter()
        .rev()
        .copied()
        .filter(|cpu| !teams.iter().any(|team| team.contains(cpu)))
        .collect();
    // Leave CPU zero for service work whenever another spare exists.
    if spare.len() > 1 && spare.last() == Some(&0) {
        spare.pop();
    }
    if spare.is_empty() {
        None
    } else {
        Some(spare[index % spare.len()])
    }
}

/// Share spare lanes when necessary. With no spare, leave placement to Linux.
#[cfg(target_os = "linux")]
pub fn pin_helper(index: usize) {
    if let Some(cpu) = helper_cpu(&online_allowed_cpus(), &COMPUTE.lock().unwrap(), index) {
        let _ = pin_current_thread(cpu);
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn helper_respects_compute_and_inherited_masks() {
    let all: Vec<_> = (0..12).collect();
    for i in 0..3 {
        assert_eq!(helper_cpu(&all, &[Arc::from(&all[..11])], i), Some(11));
        assert_eq!(helper_cpu(&all, &[Arc::from(all.as_slice())], i), None);
        assert_eq!(helper_cpu(&[0, 4, 8], &[Arc::from([4])], i), Some(8));
        assert_eq!(helper_cpu(&[4], &[Arc::from([4])], i), None);
    }
}

/// Preserve sparse affinity masks (e.g. taskset -c 4-7).
#[cfg(target_os = "linux")]
pub fn online_allowed_cpus() -> Vec<usize> {
    match thread_affinity(0) {
        Ok(set) => (0..libc::CPU_SETSIZE as usize)
            .filter(|&cpu| in_mask(cpu, &set))
            .collect(),
        Err(_) => (0..std::thread::available_parallelism().map_or(1, usize::from)).collect(),
    }
}

#[cfg(target_os = "linux")]
fn in_mask(cpu: usize, set: &libc::cpu_set_t) -> bool {
    // SAFETY: the index is checked against the capacity of the CPU set.
    cpu < libc::CPU_SETSIZE as usize && unsafe { libc::CPU_ISSET(cpu, set) }
}

/// Pin the calling thread to one CPU.
#[cfg(target_os = "linux")]
pub fn pin_current_thread(cpu: usize) -> std::io::Result<()> {
    // SAFETY: cpu_set_t is plain data; CPU_SET writes within it; pid 0 = calling thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

/// CPU mask of thread `tid` (0 = the calling thread).
#[cfg(target_os = "linux")]
pub fn thread_affinity(tid: u32) -> std::io::Result<libc::cpu_set_t> {
    // SAFETY: cpu_set_t is plain data; the kernel writes at most its size.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(
            tid as libc::pid_t,
            std::mem::size_of::<libc::cpu_set_t>(),
            &mut set,
        ) != 0
        {
            return Err(std::io::Error::last_os_error());
        }
        Ok(set)
    }
}

/// Sets the CPU mask of thread `tid` (0 = the calling thread).
#[cfg(target_os = "linux")]
pub fn set_thread_affinity(tid: u32, set: &libc::cpu_set_t) -> std::io::Result<()> {
    // SAFETY: plain syscall on a valid cpu_set_t.
    unsafe {
        if libc::sched_setaffinity(
            tid as libc::pid_t,
            std::mem::size_of::<libc::cpu_set_t>(),
            set,
        ) != 0
        {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Number of CPUs the calling thread may run on.
#[cfg(target_os = "linux")]
pub fn allowed_cpus() -> usize {
    match thread_affinity(0) {
        // SAFETY: CPU_COUNT reads the set only.
        Ok(set) => unsafe { libc::CPU_COUNT(&set) as usize },
        Err(_) => 0,
    }
}

/// `cpus` without the CPUs this process may not run on (offline, or outside its affinity mask), in the
/// given order, and the dropped ones. A pool pinned to a missing CPU leaves that worker unpinned and
/// oversubscribes the cores the others spin on: a 12-thread prefill pool on an 8-CPU host made an
/// 18-token prefill 5-8x slower (4.5-6.4 s against 0.5-0.9 s with 8). The caller decides what to do
/// with an empty result (nothing usable is an error).
pub fn clamp_to_allowed(cpus: &[usize]) -> (Vec<usize>, Vec<usize>) {
    match thread_affinity(0) {
        Ok(set) => clamp_to_set(cpus, |c| in_mask(c, &set)),
        Err(_) => (cpus.to_vec(), Vec::new()), // unknown mask: keep the list as given
    }
}

/// [`clamp_to_allowed`] against any membership test (unit-testable without a real mask).
pub fn clamp_to_set(cpus: &[usize], allowed: impl Fn(usize) -> bool) -> (Vec<usize>, Vec<usize>) {
    cpus.iter().copied().partition(|&c| allowed(c))
}

#[cfg(target_os = "linux")]
pub fn gettid() -> u32 {
    // SAFETY: trivial syscall.
    unsafe { libc::syscall(libc::SYS_gettid) as u32 }
}

#[cfg(target_os = "linux")]
fn futex_wait(addr: &AtomicU32, expected: u32) {
    // SAFETY: FUTEX_WAIT on a valid aligned u32; returns immediately if the value changed.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            addr.as_ptr(),
            libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
            expected,
            std::ptr::null::<libc::timespec>(),
        );
    }
}

#[cfg(target_os = "linux")]
fn futex_wake_all(addr: &AtomicU32) {
    // SAFETY: FUTEX_WAKE on a valid aligned u32.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            addr.as_ptr(),
            libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
            i32::MAX,
        );
    }
}

/// Parse "0-7", "0,1,4,5", "0-3,8-11" into a CPU list.
pub fn parse_cpu_list(s: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        if let Some((a, b)) = part.split_once('-') {
            let (a, b): (usize, usize) = (
                a.parse().map_err(|_| format!("bad cpu {a}"))?,
                b.parse().map_err(|_| format!("bad cpu {b}"))?,
            );
            if b < a {
                return Err(format!("bad range {part}"));
            }
            out.extend(a..=b);
        } else {
            out.push(part.parse().map_err(|_| format!("bad cpu {part}"))?);
        }
    }
    if out.is_empty() {
        return Err("empty cpu list".into());
    }
    let mut seen = out.clone();
    seen.sort_unstable();
    seen.dedup();
    if seen.len() != out.len() {
        return Err("duplicate cpu in list".into());
    }
    Ok(out)
}

impl Pool {
    /// `cpus[i]` is the core of worker i; `None` entries are not supported (always pinned).
    pub fn new(cpus: &[usize], idle_spin: Duration) -> std::io::Result<Pool> {
        Self::start(cpus, idle_spin, |_| {})
    }

    fn start(cpus: &[usize], idle_spin: Duration, ready: fn(&Shared)) -> std::io::Result<Pool> {
        let n = cpus.len();
        assert!(n >= 1);
        let shared = Arc::new(Shared {
            n,
            epoch: Padded::default(),
            sleepers: Padded::default(),
            shutdown: Padded::default(),
            busy: Padded::default(),
            idle_spin,
            job: UnsafeCell::new(None),
            barrier: Barrier::new_for_cpus(cpus),
            prefixes: (1..n)
                .map(|width| Barrier::new_for_cpus(&cpus[..width]))
                .collect(),
            senses: (0..n).map(|_| Padded(UnsafeCell::new(0))).collect(),
        });
        let tids: Arc<Vec<AtomicU32>> = Arc::new((0..n).map(|_| AtomicU32::new(0)).collect());
        let caller_mask = thread_affinity(0).ok();
        pin_current_thread(cpus[0])?;
        tids[0].store(gettid(), Relaxed);
        let mut handles = Vec::new();
        for (i, &cpu) in cpus.iter().enumerate().skip(1) {
            let sh = shared.clone();
            let tids2 = tids.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("oxe-w{i}"))
                .spawn(move || {
                    if let Err(e) = pin_current_thread(cpu) {
                        eprintln!("oxe-w{i}: pin to cpu {cpu} failed: {e}");
                    }
                    // Readiness lets the leader publish epoch one immediately.
                    let seen = sh.epoch.load(Acquire);
                    tids2[i].store(gettid(), Release);
                    ready(&sh);
                    worker_loop(&sh, i, seen);
                });
            match spawned {
                Ok(h) => handles.push(h),
                Err(e) => {
                    // N9 (REVIEW-v0.1.1): stop and join the workers already started (they would spin / sleep for
                    // the life of the process) and give the caller its mask back
                    shutdown_workers(&shared, &mut handles);
                    if let Some(m) = &caller_mask {
                        let _ = set_thread_affinity(0, m);
                    }
                    return Err(e);
                }
            }
        }
        // wait until every worker has pinned itself
        while tids.iter().any(|t| t.load(Acquire) == 0) {
            std::thread::yield_now();
        }
        Ok(Pool {
            shared,
            handles,
            cpus: cpus.to_vec(),
            tids,
            caller_mask,
        })
    }

    /// Choose a CPU for a child of the pinned leader using its pre-pool mask.
    /// Prefer a spare outside all compute teams. If every CPU is busy, share
    /// a non-leader lane instead of inheriting worker zero's singleton mask.
    #[cfg(target_os = "linux")]
    pub fn helper_cpu(&self, index: usize) -> Option<usize> {
        let mask = self.caller_mask.as_ref()?;
        let allowed: Vec<_> = (0..libc::CPU_SETSIZE as usize)
            .filter(|&cpu| cpu != self.cpus[0] && in_mask(cpu, mask))
            .collect();
        let mut teams = COMPUTE.lock().unwrap().clone();
        teams.push(Arc::from(self.cpus.as_slice()));
        helper_cpu(&allowed, &teams, index).or_else(|| allowed.last().copied())
    }

    /// F-VAE1: run `f` on the creating thread with that thread's mask from before [`Pool::new`] (all its CPUs),
    /// then pin it back to `cpus[0]`. Threads that `f` spawns (scoped loaders: weight copy / verify, an MTP head
    /// load) inherit the full mask instead of the one-CPU mask of worker 0. Call from the thread that created the
    /// pool, between jobs; without a saved mask `f` runs pinned as before.
    pub fn unpinned<R>(&self, f: impl FnOnce() -> R) -> R {
        assert_eq!(
            gettid(),
            self.tids[0].load(Relaxed),
            "Pool::unpinned: not the pool's creating thread"
        );
        let restored = self
            .caller_mask
            .as_ref()
            .is_some_and(|m| set_thread_affinity(0, m).is_ok());
        let r = f();
        if restored {
            if let Err(e) = pin_current_thread(self.cpus[0]) {
                eprintln!("oxe-w0: re-pin to cpu {} failed: {e}", self.cpus[0]);
            }
        }
        r
    }

    pub fn nthreads(&self) -> usize {
        self.shared.n
    }
    pub fn cpus(&self) -> &[usize] {
        &self.cpus
    }
    /// Kernel thread ids of the workers (index = worker id).
    pub fn thread_ids(&self) -> Vec<u32> {
        self.tids.iter().map(|t| t.load(Relaxed)).collect()
    }
    /// Run on the first active lanes. Only these lanes participate in job
    /// barriers. The outer pool join still covers the whole persistent team.
    pub fn run_active<F: Fn(&mut Ctx) + Sync>(&self, active: usize, job: F) {
        assert!((1..=self.nthreads()).contains(&active));
        if active == self.nthreads() {
            return self.run(job);
        }
        let barrier = &self.shared.prefixes[active - 1];
        self.run(|ctx| {
            if ctx.tid < active {
                // The outer join orders consecutive jobs. No lane can finish
                // the first phase until all lanes have sampled this sense.
                let mut sense = barrier.sense.load(Acquire) & 1;
                job(&mut Ctx {
                    tid: ctx.tid,
                    nthreads: active,
                    barrier,
                    cluster: barrier.cluster(ctx.tid),
                    sense: &mut sense,
                    short_phases: ctx.short_phases,
                });
            }
        });
    }

    /// Barrier episodes completed so far (including the join barrier of every run).
    pub fn barrier_episodes(&self) -> u64 {
        self.shared.barrier.episodes()
    }

    /// Run `job` on all workers; returns after the join barrier.
    ///
    /// Panics (before touching any shared state) if another `run` on this pool is in progress
    /// (another thread, or a job calling `run` re-entrantly). A panic inside a job aborts the
    /// process (see [`AbortOnUnwind`]): workers may still be calling the job, so unwinding past
    /// this frame would free it under them (F15).
    pub fn run<F: Fn(&mut Ctx) + Sync>(&self, job: F) {
        let sh = &*self.shared;
        if sh
            .busy
            .compare_exchange(false, true, Acquire, Relaxed)
            .is_err()
        {
            panic!("sched::Pool::run called while another run is in progress (concurrent or re-entrant use of one pool)");
        }
        let ptr: *const (dyn Fn(&mut Ctx) + Sync + '_) = &job;
        // SAFETY: the job outlives this call and every worker finishes with it before the
        // join barrier below returns, so erasing the lifetime is sound.
        let ptr: JobPtr = unsafe { std::mem::transmute(ptr) };
        // SAFETY: workers are parked (previous run ended with the join barrier).
        unsafe { *sh.job.get() = Some(ptr) };
        let e = sh.epoch.fetch_add(1, SeqCst).wrapping_add(1);
        if sh.sleepers.load(SeqCst) > 0 {
            futex_wake_all(&sh.epoch);
        }
        let _ = e;
        // SAFETY: slot 0 belongs to the thread that holds `busy` (this one).
        run_job(sh, 0, unsafe { &mut *sh.senses[0].get() });
        sh.busy.store(false, Release);
    }
}

/// Aborts the process if dropped during unwinding. Armed around a job and its join barrier:
/// a panic there would otherwise free the job's closure while other workers still call it
/// (caller side, F15) or leave the team one short at the barrier for ever (worker side). With
/// `panic = "abort"` (release) this changes nothing; in unwinding builds (tests, downstream
/// crates) it makes F15 unreachable.
pub struct AbortOnUnwind;

impl Drop for AbortOnUnwind {
    fn drop(&mut self) {
        eprintln!(
            "sched: a job panicked inside Pool::run; aborting (workers may still use the job)"
        );
        std::process::abort();
    }
}

fn run_job(sh: &Shared, tid: usize, sense: &mut u32) {
    let guard = AbortOnUnwind;
    // SAFETY: published before the epoch bump that this thread observed (or by itself).
    let job = unsafe { (*sh.job.get()).expect("job published") };
    let mut ctx = Ctx {
        tid,
        nthreads: sh.n,
        barrier: &sh.barrier,
        cluster: sh.barrier.cluster(tid),
        sense,
        short_phases: false,
    };
    // SAFETY: the job pointer is valid until the join barrier completes (see Pool::run).
    unsafe { (*job)(&mut ctx) };
    if ctx.short_phases && is_snapdragon() {
        let spins = short_phase_spins();
        sh.barrier
            .wait_with_spins(ctx.sense, spins, spins, false, None);
    } else {
        sh.barrier.wait(ctx.sense); // join
    }
    std::mem::forget(guard); // normal return: disarm
}

fn worker_loop(sh: &Shared, tid: usize, mut seen: u32) {
    let events = !sh.idle_spin.is_zero() && has_events();
    // SAFETY: slot tid belongs to this thread only.
    let sense = unsafe { &mut *sh.senses[tid].get() };
    loop {
        // spin, then sleep
        let start = Instant::now();
        let mut spins = 0u32;
        loop {
            let e = sh.epoch.load(Acquire);
            if e != seen {
                seen = e;
                break;
            }
            if sh.shutdown.load(Relaxed) {
                return;
            }
            let event = events && spins >= ACTIVE_SPINS;
            if event {
                event_wait(&sh.epoch, seen);
                if sh.epoch.load(Relaxed) != seen {
                    continue;
                }
            } else {
                spin_loop();
            }
            spins = spins.wrapping_add(1);
            if (event || spins.is_multiple_of(1024)) && start.elapsed() >= sh.idle_spin {
                std::thread::yield_now();
                sh.sleepers.fetch_add(1, SeqCst);
                if sh.epoch.load(SeqCst) == seen && !sh.shutdown.load(SeqCst) {
                    futex_wait(&sh.epoch, seen);
                }
                sh.sleepers.fetch_sub(1, SeqCst);
            }
        }
        if sh.shutdown.load(Acquire) {
            return;
        }
        run_job(sh, tid, sense);
    }
}

/// Wake every worker with the shutdown flag set and join them.
fn shutdown_workers(shared: &Shared, handles: &mut Vec<JoinHandle<()>>) {
    shared.shutdown.store(true, SeqCst);
    shared.epoch.fetch_add(1, SeqCst);
    futex_wake_all(&shared.epoch);
    for h in handles.drain(..) {
        let _ = h.join();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        shutdown_workers(&self.shared, &mut self.handles);
        // Give the creating thread (worker 0) its original mask back. By tid, so this is right
        // whichever thread drops the pool; a thread that has exited makes it a harmless ESRCH.
        if let Some(mask) = &self.caller_mask {
            let _ = set_thread_affinity(self.tids[0].load(Relaxed), mask);
        }
    }
}

/// What the engine needs from a thread team: run one job on every worker (with a join).
pub trait Team {
    /// Pinned CPU IDs in worker order, when known.
    fn pinned_cpus(&self) -> &[usize] {
        &[]
    }
    fn nthreads(&self) -> usize;
    fn run_job(&self, job: &(dyn Fn(&mut Ctx) + Sync));
    fn barrier_episodes(&self) -> u64;
}

impl Team for Pool {
    fn pinned_cpus(&self) -> &[usize] {
        self.cpus()
    }
    fn nthreads(&self) -> usize {
        Pool::nthreads(self)
    }
    fn run_job(&self, job: &(dyn Fn(&mut Ctx) + Sync)) {
        self.run(|c| job(c))
    }
    fn barrier_episodes(&self) -> u64 {
        Pool::barrier_episodes(self)
    }
}

/// A pool whose worker 0 is a dedicated leader thread (pinned to `cpus[0]`), so jobs can be
/// submitted from ANY thread (e.g. a server's blocking-task pool) without pinning or
/// borrowing the caller. The caller hands over a job pointer and blocks (bounded spin, then
/// a condvar) until the leader has run it on the whole team.
pub struct DetachedPool {
    inner: Arc<Detached>,
    leader: Option<JoinHandle<()>>,
    n: usize,
    cpus: Vec<usize>,
}

struct Detached {
    /// 0 idle, 1 job posted, 2 done, 3 shutdown
    state: Padded<AtomicU32>,
    /// number of threads preparing to sleep or sleeping on `cv` (leader and/or submitter)
    sleepers: Padded<AtomicU32>,
    job: UnsafeCell<Option<JobPtr>>,
    episodes: AtomicU64,
    lock: std::sync::Mutex<()>,
    cv: std::sync::Condvar,
    spin: Duration,
    /// serialises submitters
    submit: std::sync::Mutex<()>,
}

// SAFETY: `job` is written by the submitting thread only while state == 0 and read by the
// leader only after it observes state == 1 (Acquire), and the submitter waits for state == 2
// before returning, so the pointee outlives every use.
unsafe impl Sync for Detached {}
unsafe impl Send for Detached {}

impl DetachedPool {
    pub fn new(cpus: &[usize], idle_spin: Duration) -> std::io::Result<DetachedPool> {
        let d = Arc::new(Detached {
            state: Padded(AtomicU32::new(0)),
            sleepers: Padded(AtomicU32::new(0)),
            job: UnsafeCell::new(None),
            episodes: AtomicU64::new(0),
            lock: std::sync::Mutex::new(()),
            cv: std::sync::Condvar::new(),
            spin: idle_spin,
            submit: std::sync::Mutex::new(()),
        });
        let (tx, rx) = std::sync::mpsc::channel::<std::io::Result<()>>();
        let dd = d.clone();
        let cs = cpus.to_vec();
        let leader = std::thread::Builder::new()
            .name("oxe-leader".into())
            .spawn(move || {
                let pool = match Pool::new(&cs, dd.spin) {
                    Ok(p) => {
                        let _ = tx.send(Ok(()));
                        p
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e));
                        return;
                    }
                };
                loop {
                    // wait for a job: spin, then sleep on the condvar
                    let mut s = dd.state.load(Acquire);
                    if s != 1 && s != 3 {
                        let start = Instant::now();
                        let mut spins = 0u32;
                        loop {
                            s = dd.state.load(Acquire);
                            if s == 1 || s == 3 {
                                break;
                            }
                            spin_loop();
                            spins = spins.wrapping_add(1);
                            if spins.is_multiple_of(1024) && start.elapsed() >= dd.spin {
                                std::thread::yield_now();
                                let mut g = dd.lock.lock().unwrap();
                                dd.sleepers.fetch_add(1, SeqCst);
                                s = dd.state.load(SeqCst);
                                while s != 1 && s != 3 {
                                    g = dd.cv.wait(g).unwrap();
                                    s = dd.state.load(SeqCst);
                                }
                                dd.sleepers.fetch_sub(1, SeqCst);
                                drop(g);
                                break;
                            }
                        }
                    }
                    if s == 3 {
                        return;
                    }
                    // SAFETY: published before state = 1 (see Detached).
                    let job = unsafe { (*dd.job.get()).expect("job") };
                    struct J(JobPtr);
                    // SAFETY: the pointee is Sync (dyn Fn + Sync) and outlives the run.
                    unsafe impl Sync for J {}
                    impl J {
                        fn call(&self, c: &mut Ctx) {
                            // SAFETY: the submitter keeps the job alive until state == 2.
                            unsafe { (*self.0)(c) }
                        }
                    }
                    let j = J(job);
                    pool.run(|c| j.call(c));
                    dd.episodes.store(pool.barrier_episodes(), Relaxed);
                    dd.state.store(2, SeqCst);
                    if dd.sleepers.load(SeqCst) > 0 {
                        let _g = dd.lock.lock().unwrap();
                        dd.cv.notify_all();
                    }
                }
            })?;
        rx.recv()
            .map_err(|_| std::io::Error::other("leader thread died"))??;
        Ok(DetachedPool {
            inner: d,
            leader: Some(leader),
            n: cpus.len(),
            cpus: cpus.to_vec(),
        })
    }
    pub fn cpus(&self) -> &[usize] {
        &self.cpus
    }
}

impl Team for DetachedPool {
    fn pinned_cpus(&self) -> &[usize] {
        self.cpus()
    }
    fn nthreads(&self) -> usize {
        self.n
    }
    fn run_job(&self, job: &(dyn Fn(&mut Ctx) + Sync)) {
        let d = &*self.inner;
        let ptr: *const (dyn Fn(&mut Ctx) + Sync + '_) = job;
        // SAFETY: we block below until the leader reports completion (state 2), so the job
        // outlives every use; erasing the lifetime is sound.
        let ptr: JobPtr = unsafe { std::mem::transmute(ptr) };
        let _turn = d.submit.lock().unwrap();
        // SAFETY: state == 0: the leader does not read `job` now.
        unsafe { *d.job.get() = Some(ptr) };
        d.state.store(1, SeqCst);
        if d.sleepers.load(SeqCst) > 0 {
            let _g = d.lock.lock().unwrap();
            d.cv.notify_all();
        }
        if d.state.load(Acquire) != 2 {
            let start = Instant::now();
            let mut spins = 0u32;
            while d.state.load(Acquire) != 2 {
                spin_loop();
                spins = spins.wrapping_add(1);
                if spins.is_multiple_of(1024) && start.elapsed() >= d.spin {
                    std::thread::yield_now();
                    let mut g = d.lock.lock().unwrap();
                    d.sleepers.fetch_add(1, SeqCst);
                    while d.state.load(SeqCst) != 2 {
                        g = d.cv.wait(g).unwrap();
                    }
                    d.sleepers.fetch_sub(1, SeqCst);
                    drop(g);
                    break;
                }
            }
        }
        d.state.store(0, Release);
    }
    fn barrier_episodes(&self) -> u64 {
        self.inner.episodes.load(Relaxed)
    }
}

impl Drop for DetachedPool {
    fn drop(&mut self) {
        self.inner.state.store(3, SeqCst);
        {
            let _g = self.inner.lock.lock().unwrap();
            self.inner.cv.notify_all();
        }
        if let Some(h) = self.leader.take() {
            let _ = h.join();
        }
    }
}

/// Longest-processing-time-first assignment of `costs` to `bins` bins.
/// Returns, per item, its bin; deterministic (ties broken by index).
pub fn lpt_assign(costs: &[u64], bins: usize, out: &mut [u8], loads: &mut [u64]) {
    debug_assert!(bins <= loads.len() && costs.len() <= out.len() && bins <= 255);
    let mut order: [u16; 64] = [0; 64];
    let n = costs.len();
    assert!(n <= 64);
    for (i, o) in order.iter_mut().enumerate().take(n) {
        *o = i as u16;
    }
    // insertion sort, descending cost (n <= 64, allocation-free)
    for i in 1..n {
        let mut j = i;
        while j > 0 && costs[order[j - 1] as usize] < costs[order[j] as usize] {
            order.swap(j - 1, j);
            j -= 1;
        }
    }
    loads[..bins].iter_mut().for_each(|l| *l = 0);
    for &i in &order[..n] {
        let i = i as usize;
        let mut best = 0;
        for b in 1..bins {
            if loads[b] < loads[best] {
                best = b;
            }
        }
        out[i] = best as u8;
        loads[best] += costs[i];
    }
}

/// Optional Linux PM QoS RAII guard for `/dev/cpu_dma_latency`.
///
/// Opening `/dev/cpu_dma_latency` and writing a microsecond budget (e.g. `10i32`) asks the kernel
/// not to enter deep CPU sleep states (`cpu-sleep-0`, ~500 us wake stall) while the descriptor
/// stays open. Dropping the guard closes the descriptor and releases the constraint immediately.
///
/// Silently becomes a no-op if `/dev/cpu_dma_latency` does not exist or is not writable by the
/// current user (never fails, panics, or spams logs).
pub struct CpuDmaLatencyGuard {
    _fd: Option<std::fs::File>,
}

impl CpuDmaLatencyGuard {
    /// Default QoS budget in microseconds (10 us: avoids ~500 us deep sleep wake stalls).
    pub const DEFAULT_US: i32 = 10;

    /// Acquire `/dev/cpu_dma_latency` with `max_latency_us` (or no-op if unavailable/unwritable).
    pub fn acquire(max_latency_us: i32) -> Self {
        Self::acquire_path(std::path::Path::new("/dev/cpu_dma_latency"), max_latency_us)
    }

    /// Acquire a custom QoS path (for tests); writes `max_latency_us.to_le_bytes()` and holds the fd.
    pub fn acquire_path(path: &std::path::Path, max_latency_us: i32) -> Self {
        use std::io::Write;
        let fd = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .ok()
            .and_then(|mut f| f.write_all(&max_latency_us.to_le_bytes()).ok().map(|()| f));
        Self { _fd: fd }
    }

    /// Whether the PM QoS descriptor was successfully opened and written.
    pub fn is_active(&self) -> bool {
        self._fd.is_some()
    }
}

#[cfg(test)]
mod tests;
#[cfg(all(test, target_os = "linux"))]
mod tests_affinity;
#[cfg(test)]
mod tests_cli;
#[cfg(test)]
mod tests_decode_team;
#[cfg(test)]
mod tests_placement;

#[cfg(all(test, target_os = "linux"))]
mod tests_detached_idle {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    fn thread_cpu_ns(pt: libc::pthread_t) -> u64 {
        let mut cid: libc::clockid_t = 0;
        // SAFETY: `pt` is a live thread of `DetachedPool` until `pool` drops.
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

    #[test]
    fn detached_pool_idle_consumes_near_zero_cpu_and_dispatches_promptly() {
        let avail = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1);
        let n = 3usize.min(avail).max(1);
        let cpus: Vec<usize> = (0..n).map(|i| i % avail).collect();
        let pool = DetachedPool::new(&cpus, Duration::from_micros(50)).unwrap();

        let pthreads: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
        pool.run_job(&|c: &mut Ctx| {
            // SAFETY: `pthread_self()` is always safe to call on the running thread.
            pthreads[c.tid].store(unsafe { libc::pthread_self() as usize }, Relaxed);
        });
        let pthreads: Vec<libc::pthread_t> = pthreads
            .iter()
            .map(|p| p.load(Relaxed) as libc::pthread_t)
            .collect();

        // Wait until the leader has parked on its condvar and workers have settled on their futex.
        let deadline = Instant::now() + Duration::from_secs(2);
        while pool.inner.sleepers.load(SeqCst) == 0 {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for DetachedPool leader to park"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        std::thread::sleep(Duration::from_millis(20));

        let cpu0: u64 = pthreads.iter().map(|&pt| thread_cpu_ns(pt)).sum();
        std::thread::sleep(Duration::from_millis(300));
        let cpu1: u64 = pthreads.iter().map(|&pt| thread_cpu_ns(pt)).sum();
        let cpu_ms = cpu1.saturating_sub(cpu0) as f64 / 1e6;
        assert!(
            cpu_ms < 5.0,
            "idle DetachedPool ({n} threads) burned {cpu_ms:.2} ms CPU over 300 ms wall"
        );

        // Verify immediate dispatch from parked state across three idle -> dispatch trials.
        let mut ms = Vec::new();
        for _ in 0..3 {
            std::thread::sleep(Duration::from_millis(80));
            let hits = AtomicUsize::new(0);
            let t0 = Instant::now();
            pool.run_job(&|_: &mut Ctx| {
                hits.fetch_add(1, Relaxed);
            });
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(hits.load(Relaxed), n);
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(
            ms[1] < 40.0,
            "median parked dispatch took {:.2} ms (samples {ms:?})",
            ms[1]
        );
    }
}

/// Call at a failed backend dispatch, before starting the substitute path.
#[cold]
#[track_caller]
pub fn forbid_fallback(site: &str) {
    static FORBID: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    assert!(
        !*FORBID
            .get_or_init(|| std::env::var("OXE_FORBID_FALLBACK").is_ok_and(|v| v.trim() == "1")),
        "OXE_FORBID_FALLBACK=1: {site}"
    );
}

fn snapdragon_cpuinfo(mut reader: impl std::io::Read) -> bool {
    let mut buf = [0; 4096];
    let mut used = 0;
    let mut found = false;
    loop {
        let n = match reader.read(&mut buf[used..]) {
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return false,
        };
        used += n;
        let start = if n == 0 {
            used
        } else {
            buf[..used]
                .iter()
                .rposition(|&b| b == b'\n')
                .map_or(0, |i| i + 1)
        };
        let Ok(lines) = std::str::from_utf8(&buf[..start]) else {
            return false;
        };
        for (key, value) in lines.lines().filter_map(|line| line.split_once(':')) {
            if key.trim() == "CPU implementer" {
                if value.trim() != "0x51" {
                    return false;
                }
                found = true;
            }
        }
        if n == 0 {
            return found;
        }
        if start == 0 && used == buf.len() {
            return false;
        }
        buf.copy_within(start..used, 0);
        used -= start;
    }
}

#[test]
fn fitq_cpuinfo_checks_all_implementers_across_reads() {
    let mut info = "\n".repeat(4090);
    info.push_str("CPU implementer\t: 0x51");
    assert!(snapdragon_cpuinfo(info.as_bytes()));
    info.push_str("\nCPU implementer: 0x41\n");
    assert!(!snapdragon_cpuinfo(info.as_bytes()));
    assert!(!snapdragon_cpuinfo("processor: 0".as_bytes()));
}

/// Detect homogeneous Qualcomm Linux CPUs once, independently of worker affinity.
pub fn is_snapdragon() -> bool {
    static MATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MATCH.get_or_init(|| {
        cfg!(all(target_arch = "aarch64", target_os = "linux"))
            && std::fs::File::open("/proc/cpuinfo").is_ok_and(snapdragon_cpuinfo)
    })
}

fn elite_compatible(dt: &[u8]) -> bool {
    dt.split(|&b| b == 0).any(|id| id == b"qcom,x1e80100")
}

/// Detect Snapdragon X Elite independently of the process affinity mask.
pub fn x1_elite() -> bool {
    static ELITE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ELITE.get_or_init(|| read_device_tree_compatible(&mut [0; 512]).is_some_and(elite_compatible))
}

#[test]
fn elite_requires_exact_device_id() {
    assert!(elite_compatible(b"board\0qcom,x1e80100\0"));
    assert!(!elite_compatible(b"qcom,x1p42100\0qcom,x1e801001"));
}

/// Detect the calibrated Snapdragon X Plus platform from its exact device-tree ID.
pub fn calibrated_x_plus() -> bool {
    static MATCH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MATCH.get_or_init(|| {
        cfg!(all(target_arch = "aarch64", target_os = "linux"))
            && read_device_tree_compatible(&mut [0; 512])
                .is_some_and(|dt| dt.split(|&byte| byte == 0).any(|id| id == b"qcom,x1p42100"))
    })
}

/// Prefer an allowed CPU outside the actual executor reservation for FastRPC.
pub fn rpc_cpu(allowed: &[usize], compute: &[usize]) -> Option<usize> {
    rpc_cpu_for(allowed, compute, calibrated_x_plus())
}

fn rpc_cpu_for(allowed: &[usize], compute: &[usize], x_plus: bool) -> Option<usize> {
    let prefer_quiet = !x_plus && allowed.len() >= 12;
    allowed
        .iter()
        .find(|&&cpu| prefer_quiet && cpu != 0 && !compute.contains(&cpu))
        .or_else(|| allowed.iter().find(|cpu| !compute.contains(cpu)))
        .or_else(|| allowed.first())
        .copied()
}
