//! Scoped compute dispatch. Only the caller publishes jobs. I/O pools are independent.
use rayon::prelude::*;
use std::{
    cell::Cell,
    hint::spin_loop,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::*},
        Arc, Condvar, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

thread_local! {
 static ACTIVE_SPIN_POOL: Cell<*const SpinPool> = const {Cell::new(std::ptr::null())};
 static IN_PARALLEL: Cell<bool> = const {Cell::new(false)};
}

pub(crate) fn budget() -> crate::Result<u64> {
    match std::env::var("OXE_NEMO_SPIN_US") {
        Ok(v) => v
            .parse::<u64>()
            .map(|v| v.min(50_000))
            .map_err(|_| "expected unsigned OXE_NEMO_SPIN_US".into()),
        Err(std::env::VarError::NotPresent) => Ok(if cfg!(target_os = "linux") { 1000 } else { 0 }),
        Err(_) => Err("invalid OXE_NEMO_SPIN_US".into()),
    }
}

pub(crate) enum Pool {
    Rayon(rayon::ThreadPool),
    Spin(SpinPool, Option<rayon::ThreadPool>),
}
impl Pool {
    pub(crate) fn new(rayon: rayon::ThreadPool, cpus: &[usize], us: u64) -> crate::Result<Self> {
        if us == 0 {
            return Ok(Self::Rayon(rayon));
        }
        let n = rayon.current_num_threads();
        drop(rayon);
        // With explicit placement, keep worker zero on its own pinned thread
        // so a request never changes the affinity of a server thread.
        let caller = if cpus.is_empty() {
            None
        } else {
            let p = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .thread_name(|_| "nano-spin-0".into())
                .build()
                .map_err(|e| e.to_string())?;
            p.install(|| sched::pin_current_thread(cpus[0]))
                .map_err(|e| e.to_string())?;
            Some(p)
        };
        let ids = cpus.to_vec();
        Ok(Self::Spin(
            SpinPool::new(n, us, move |i| {
                if ids.is_empty() {
                    Ok(())
                } else {
                    sched::pin_current_thread(ids[i])
                }
            })
            .map_err(|e| e.to_string())?,
            caller,
        ))
    }
    pub(crate) fn install<T: Send>(&self, f: impl FnOnce() -> T + Send) -> T {
        match self {
            Self::Rayon(p) => p.install(f),
            Self::Spin(p, None) => p.install(f),
            Self::Spin(p, Some(c)) => c.install(|| p.install(f)),
        }
    }
}

pub(crate) struct SpinPool {
    state: Arc<State>,
    threads: Vec<JoinHandle<()>>,
}
#[derive(Default)]
struct State {
    generation: AtomicU64,
    cursor: AtomicUsize,
    done: AtomicUsize,
    job: AtomicPtr<()>,
    busy: AtomicBool,
    failed: AtomicBool,
    stop: AtomicBool,
    sleepers: AtomicUsize,
    idle: Mutex<()>,
    wake: Condvar,
}
struct Job<'a> {
    len: usize,
    run: &'a (dyn Fn(usize) + Sync),
}
impl State {
    fn signal(&self) {
        // Sequential consistency pairs with registration + recheck below.
        // Either we see the sleeper, or it sees the new generation.
        self.generation.fetch_add(1, SeqCst);
        if self.sleepers.load(SeqCst) != 0 {
            let _guard = self.idle.lock().unwrap();
            self.wake.notify_all();
        }
    }
    fn work(&self, job: &Job<'_>) {
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| loop {
            let i = self.cursor.fetch_add(1, Relaxed);
            if i >= job.len {
                break;
            }
            (job.run)(i);
        })) {
            self.failed.store(true, Relaxed);
            // A custom panic payload can itself panic on drop. Never strand the barrier.
            if catch_unwind(AssertUnwindSafe(|| drop(payload))).is_err() {
                std::process::abort()
            }
        }
    }
    fn worker(&self, budget: Duration) {
        IN_PARALLEL.set(true);
        let mut seen = 0;
        loop {
            let start = Instant::now();
            while self.generation.load(Acquire) == seen {
                if start.elapsed() >= budget {
                    self.sleepers.fetch_add(1, SeqCst);
                    let mut guard = self.idle.lock().unwrap();
                    while self.generation.load(SeqCst) == seen {
                        guard = self.wake.wait(guard).unwrap()
                    }
                    self.sleepers.fetch_sub(1, SeqCst);
                    break;
                }
                for _ in 0..256 {
                    if self.generation.load(Acquire) != seen {
                        break;
                    }
                    spin_loop()
                }
            }
            seen = self.generation.load(Acquire);
            if self.stop.load(Relaxed) {
                return;
            }
            // SAFETY: generation publishes the stack job. The caller keeps it
            // alive until every worker releases done, even if a chunk panics.
            self.work(unsafe { &*self.job.load(Relaxed).cast::<Job<'_>>() });
            self.done.fetch_add(1, Release);
        }
    }
}
impl SpinPool {
    fn new(
        n: usize,
        us: u64,
        init: impl Fn(usize) -> std::io::Result<()> + Send + Sync + 'static,
    ) -> std::io::Result<Self> {
        let mut pool = Self {
            state: Arc::default(),
            threads: Vec::new(),
        };
        let init = Arc::new(init);
        for i in 1..n {
            let state = pool.state.clone();
            let init = init.clone();
            let (tx, rx) = std::sync::mpsc::channel();
            pool.threads.push(
                thread::Builder::new()
                    .name(format!("nano-spin-{i}"))
                    .spawn(move || {
                        let ready = init(i);
                        let ok = ready.is_ok();
                        if tx.send(ready).is_ok() && ok {
                            state.worker(Duration::from_micros(us))
                        }
                    })?,
            );
            rx.recv().map_err(std::io::Error::other)??;
        }
        Ok(pool)
    }
    fn install<T>(&self, f: impl FnOnce() -> T) -> T {
        struct Restore(*const SpinPool);
        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE_SPIN_POOL.set(self.0)
            }
        }
        let _restore = Restore(ACTIVE_SPIN_POOL.replace(self));
        f()
    }
    fn dispatch(&self, job: Job<'_>) {
        let s = &self.state;
        if s.busy.swap(true, Acquire) {
            for i in 0..job.len {
                (job.run)(i)
            }
            return;
        }
        s.cursor.store(0, Relaxed);
        s.done.store(0, Relaxed);
        s.job
            .store(std::ptr::from_ref(&job).cast_mut().cast(), Relaxed);
        s.signal();
        s.work(&job);
        while s.done.load(Acquire) != self.threads.len() {
            spin_loop()
        }
        s.job.store(std::ptr::null_mut(), Relaxed);
        let failed = s.failed.swap(false, Relaxed);
        s.busy.store(false, Release);
        assert!(!failed, "Nano compute job panicked");
    }
}
impl Drop for SpinPool {
    fn drop(&mut self) {
        self.state.stop.store(true, Relaxed);
        self.state.signal();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

pub(crate) fn join<A: Send, B: Send>(
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
    if ACTIVE_SPIN_POOL.get().is_null() && !IN_PARALLEL.get() {
        rayon::join(a, b)
    } else {
        let y = b();
        (a(), y)
    }
}

// SAFETY: par_for assigns each disjoint chunk exactly once, and joins
// before returning the exclusive borrow to the caller.
struct Base<T>(*mut T);
unsafe impl<T: Send> Sync for Base<T> {}
impl<T> Base<T> {
    fn ptr(&self) -> *mut T {
        self.0
    }
}

pub(crate) fn par_for<T: Send>(
    data: &mut [T],
    width: usize,
    min: usize,
    f: impl Fn(usize, &mut [T]) + Send + Sync,
) {
    let ptr = ACTIVE_SPIN_POOL.get();
    if IN_PARALLEL.get() || data.len() <= width.saturating_mul(min) {
        for (i, row) in data.chunks_mut(width).enumerate() {
            f(i, row)
        }
    } else if ptr.is_null() {
        data.par_chunks_mut(width)
            .with_min_len(min)
            .enumerate()
            .for_each(|(i, row)| f(i, row))
    } else {
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                IN_PARALLEL.set(false)
            }
        }
        IN_PARALLEL.set(true);
        let _reset = Reset;
        let base = Base(data.as_mut_ptr());
        let len = data.len();
        let chunk = width * min;
        let run = |i| {
            let start = i * chunk;
            // SAFETY: i < ceil(len/chunk), last chunk truncated to the slice.
            let part = unsafe {
                std::slice::from_raw_parts_mut(base.ptr().add(start), chunk.min(len - start))
            };
            for (j, row) in part.chunks_mut(width).enumerate() {
                f(i * min + j, row)
            }
        };
        // SAFETY: install restores TLS on both normal return and unwind.
        unsafe { &*ptr }.dispatch(Job {
            len: len.div_ceil(chunk),
            run: &run,
        });
    }
}

#[cfg(test)]
pub(crate) fn test_pool(us: u64) -> Pool {
    Pool::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap(),
        &[],
        us,
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scope_sleep_panic_and_shutdown() {
        let p = SpinPool::new(4, 10, |_| Ok(())).unwrap();
        let weak = Arc::downgrade(&p.state);
        let deadline = Instant::now() + Duration::from_secs(5);
        while p.state.sleepers.load(SeqCst) != 3 {
            assert!(Instant::now() < deadline);
            thread::yield_now()
        }
        let caller = thread::current().id();
        let barrier = std::sync::Barrier::new(4);
        assert!(catch_unwind(AssertUnwindSafe(|| p.install(|| {
            par_for(&mut [0; 4], 1, 1, |_, _| {
                barrier.wait();
                assert_eq!(thread::current().id(), caller, "worker panic");
            });
        })))
        .is_err());
        assert!(ACTIVE_SPIN_POOL.get().is_null());
        thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| {
                    p.install(|| {
                        for _ in 0..1000 {
                            let mut v = [0; 37];
                            par_for(&mut v, 5, 2, |_, row| par_for(row, 1, 1, |_, a| a[0] += 1));
                            assert_eq!(v, [1; 37]);
                        }
                    })
                });
            }
        });
        drop(p);
        assert!(weak.upgrade().is_none());
    }
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "Linux scheduler diagnostic"]
    fn voluntary_switches() {
        fn switches() -> u64 {
            std::fs::read_dir("/proc/self/task")
                .unwrap()
                .flatten()
                .filter_map(|e| {
                    let status = std::fs::read_to_string(e.path().join("status")).ok()?;
                    status.lines().find_map(|l| {
                        l.strip_prefix("voluntary_ctxt_switches:")?
                            .trim()
                            .parse::<u64>()
                            .ok()
                    })
                })
                .sum()
        }
        for us in [0, 1000, 3000] {
            let pool = Pool::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(8)
                    .build()
                    .unwrap(),
                &[],
                us,
            )
            .unwrap();
            let mut v = [0u32; 4096];
            pool.install(|| {
                let before = switches();
                for _ in 0..2000 {
                    par_for(&mut v, 32, 1, |_, row| {
                        for a in row {
                            *a += 1
                        }
                    });
                    let start = Instant::now();
                    while start.elapsed() < Duration::from_micros(30) {
                        spin_loop()
                    }
                }
                println!(
                    "spin_us={us} voluntary_ctxt_switches={}",
                    switches() - before
                );
            });
            assert_eq!(v, [2000; 4096]);
        }
    }
}
