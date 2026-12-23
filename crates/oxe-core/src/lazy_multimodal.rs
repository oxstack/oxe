//! Construct one pool per companion (Pixtral vision or ASR). Only a
//! multimodal turn calls acquire. A cold pool holds no model or timer.
use std::{
    ops::Deref,
    sync::{Arc, Condvar, Mutex, OnceLock},
    time::{Duration, Instant},
};

#[derive(Debug, PartialEq, Eq)]
pub enum State {
    Unloaded,
    Loading,
    Resident,
    Evicting,
}
type Flight<T, E> = Arc<OnceLock<Result<T, E>>>;
struct Slot<T, E> {
    flight: Option<Flight<T, E>>,
    users: usize,
    pressure: bool,
    evicting: bool,
    idle: Option<Instant>,
    timer: bool,
}
struct Inner<T, E> {
    slot: Mutex<Slot<T, E>>,
    changed: Condvar,
    ttl: Duration,
}
pub struct LazyCompanionPool<T: Send + Sync + 'static, E: Send + Sync + 'static>(Arc<Inner<T, E>>);
pub struct Lease<T: Send + Sync + 'static, E: Send + Sync + 'static> {
    pool: Arc<Inner<T, E>>,
    flight: Option<Flight<T, E>>,
}
impl<T: Send + Sync, E: Send + Sync> Deref for Lease<T, E> {
    type Target = T;
    fn deref(&self) -> &T {
        self.flight
            .as_ref()
            .unwrap()
            .get()
            .unwrap()
            .as_ref()
            .ok()
            .unwrap()
    }
}

impl<T: Send + Sync, E: Send + Sync> LazyCompanionPool<T, E> {
    pub fn new(ttl: Duration) -> Self {
        Self(Arc::new(Inner {
            slot: Mutex::new(Slot {
                flight: None,
                users: 0,
                pressure: false,
                evicting: false,
                idle: None,
                timer: false,
            }),
            changed: Condvar::new(),
            ttl,
        }))
    }
    pub fn state(&self) -> State {
        let s = self.0.slot.lock().unwrap_or_else(|e| e.into_inner());
        match &s.flight {
            None if s.evicting => State::Evicting,
            None => State::Unloaded,
            Some(f) => match f.get() {
                Some(Ok(_)) => State::Resident,
                Some(Err(_)) => State::Unloaded,
                None => State::Loading,
            },
        }
    }
    /// The loader runs outside the pool lock. All participants reserve a
    /// lease before waiting, including those that receive a shared error.
    pub fn acquire(&self, load: impl FnOnce() -> Result<T, E>) -> Result<Lease<T, E>, E>
    where
        E: Clone,
    {
        let mut s = self
            .0
            .changed
            .wait_while(self.0.slot.lock().unwrap_or_else(|e| e.into_inner()), |s| {
                s.evicting
            })
            .unwrap_or_else(|e| e.into_inner());
        s.users += 1;
        s.idle = None;
        let lease = Lease {
            pool: self.0.clone(),
            flight: Some(s.flight.get_or_insert_with(Default::default).clone()),
        };
        drop(s);
        if let Err(e) = lease.flight.as_ref().unwrap().get_or_init(load) {
            return Err(e.clone());
        }
        Ok(lease)
    }
    /// Immediate for idle weights, sticky through the final active lease otherwise.
    pub fn pressure(&self) {
        let mut s = self.0.slot.lock().unwrap_or_else(|e| e.into_inner());
        if s.flight.is_some() {
            s.pressure = true;
            if s.users == 0 {
                self.0.unload(s)
            }
        }
    }
}
impl<T: Send + Sync, E: Send + Sync> Drop for LazyCompanionPool<T, E> {
    fn drop(&mut self) {
        self.pressure()
    }
}
struct EvictGuard<'a, T: Send + Sync, E: Send + Sync>(&'a Inner<T, E>);
impl<T: Send + Sync, E: Send + Sync> Drop for EvictGuard<'_, T, E> {
    fn drop(&mut self) {
        self.0
            .slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .evicting = false;
        self.0.changed.notify_all();
    }
}
impl<T: Send + Sync, E: Send + Sync> Inner<T, E> {
    fn unload(&self, mut s: std::sync::MutexGuard<'_, Slot<T, E>>) {
        let flight = s.flight.take();
        s.evicting = true;
        s.idle = None;
        s.pressure = false;
        drop(s);
        self.changed.notify_all();
        // Keep admission closed until the old allocation is actually gone,
        // and always release admission even if T::drop or E::drop panics.
        let _guard = EvictGuard(self);
        drop(flight);
    }
    fn expire(&self) {
        let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        while let Some(start) = s.idle {
            let remaining = self.ttl.saturating_sub(start.elapsed());
            if remaining.is_zero() {
                s.timer = false;
                self.unload(s);
                return;
            }
            s = self
                .changed
                .wait_timeout(s, remaining)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        s.timer = false;
    }
}
impl<T: Send + Sync, E: Send + Sync> Drop for Lease<T, E> {
    fn drop(&mut self) {
        let pool = &self.pool;
        drop(self.flight.take());
        let mut s = pool.slot.lock().unwrap_or_else(|e| e.into_inner());
        s.users -= 1;
        if s.users != 0 {
            return;
        }
        if s.pressure
            || pool.ttl.is_zero()
            || !matches!(s.flight.as_ref().unwrap().get(), Some(Ok(_)))
        {
            pool.unload(s);
            return;
        }
        s.idle = Some(Instant::now());
        if !s.timer {
            s.timer = true;
            let inner = pool.clone();
            if std::thread::Builder::new()
                .spawn(move || inner.expire())
                .is_err()
            {
                s.timer = false;
                pool.unload(s)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering::SeqCst},
        Barrier,
    };
    #[test]
    fn single_flight_and_pressure() {
        let pool = LazyCompanionPool::<_, ()>::new(Duration::from_secs(60));
        assert_eq!(pool.state(), State::Unloaded);
        let calls = AtomicUsize::new(0);
        let barrier = Barrier::new(9);
        let model = Arc::new(7);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    let lease = pool
                        .acquire(|| {
                            calls.fetch_add(1, SeqCst);
                            assert_eq!(pool.state(), State::Loading);
                            pool.pressure();
                            Ok(model.clone())
                        })
                        .unwrap();
                    barrier.wait();
                    assert_eq!(**lease, 7);
                    barrier.wait();
                });
            }
            barrier.wait();
            assert_eq!(calls.load(SeqCst), 1);
            assert_eq!(pool.state(), State::Resident);
            barrier.wait();
        });
        assert_eq!(pool.state(), State::Unloaded);
        assert_eq!(Arc::strong_count(&model), 1);
    }
    #[test]
    fn admission_waits_for_destruction() {
        struct SlowDrop(Option<Arc<Barrier>>);
        impl Drop for SlowDrop {
            fn drop(&mut self) {
                if let Some(b) = &self.0 {
                    b.wait();
                    b.wait();
                }
            }
        }
        let gate = Arc::new(Barrier::new(2));
        let pool = LazyCompanionPool::<_, ()>::new(Duration::ZERO);
        let first = pool.acquire(|| Ok(SlowDrop(Some(gate.clone())))).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(move || drop(first));
            gate.wait();
            assert_eq!(pool.state(), State::Evicting);
            let next = scope.spawn(|| pool.acquire(|| Ok(SlowDrop(None))).unwrap());
            gate.wait();
            let second = next.join().unwrap();
            assert_eq!(pool.state(), State::Resident);
            drop(second);
        });
        assert_eq!(pool.state(), State::Unloaded);
    }
    #[test]
    fn pool_drop_defers_to_lease() {
        let pool = LazyCompanionPool::<_, ()>::new(Duration::from_secs(60));
        let model = Arc::new(42);
        let lease = pool.acquire(|| Ok(model.clone())).unwrap();
        drop(pool);
        assert_eq!(**lease, 42);
        drop(lease);
        assert_eq!(Arc::strong_count(&model), 1);
    }
    #[test]
    fn retry_and_idle() {
        let pool = LazyCompanionPool::new(Duration::from_millis(20));
        assert!(pool.acquire(|| Err(())).is_err());
        let lease = pool.acquire(|| Ok(9)).unwrap();
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(*pool.acquire(|| panic!()).unwrap(), 9);
        drop(lease);
        let start = Instant::now();
        while pool.state() != State::Unloaded {
            assert!(start.elapsed() < Duration::from_secs(3));
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    #[test]
    fn immediate_eviction() {
        for ttl in [Duration::ZERO, Duration::from_secs(60)] {
            let p = LazyCompanionPool::<_, ()>::new(ttl);
            drop(p.acquire(|| Ok(1)).unwrap());
            if !ttl.is_zero() {
                assert_eq!(p.state(), State::Resident);
                p.pressure()
            }
            assert_eq!(p.state(), State::Unloaded);
        }
    }
    #[test]
    fn drop_panic_does_not_deadlock() {
        struct PanicDrop(bool);
        impl Drop for PanicDrop {
            fn drop(&mut self) {
                if self.0 {
                    panic!("simulated destructor panic");
                }
            }
        }
        let pool = LazyCompanionPool::<PanicDrop, ()>::new(Duration::ZERO);
        let first = pool.acquire(|| Ok(PanicDrop(true))).unwrap();
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(first))).is_err());
        assert_eq!(pool.state(), State::Unloaded);
        let second = pool.acquire(|| Ok(PanicDrop(false))).unwrap();
        assert_eq!(pool.state(), State::Resident);
        drop(second);
        assert_eq!(pool.state(), State::Unloaded);
    }
}
