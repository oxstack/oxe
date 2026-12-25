//! Process-local rendezvous for variable-sized Vulkan worker teams.
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

/// A sleeping rendezvous for workers that may wait on device fences.
/// All participants in a round must supply the same team size. Change
/// the size only after every participant has left the previous round.
#[derive(Default)]
pub struct WorkerBarrier {
    arrived: super::Padded<AtomicUsize>,
    generation: super::Padded<AtomicU32>,
}

impl WorkerBarrier {
    pub fn wait(&self, nth: usize) {
        if nth <= 1 {
            return;
        }
        let before = self.generation.load(Ordering::Acquire);
        let last = self.arrived.fetch_add(1, Ordering::AcqRel) + 1 == nth;
        if last {
            self.arrived.store(0, Ordering::Relaxed);
            self.generation.fetch_add(1, Ordering::Release);
            super::futex_wake_all(&self.generation);
        } else {
            // A waiter is required in the next round, so the generation
            // cannot wrap while it sleeps. The kernel checks before parking.
            while self.generation.load(Ordering::Acquire) == before {
                super::futex_wait(&self.generation, before);
            }
        }
    }
}

#[test]
fn reuse_across_teams() {
    let barrier = WorkerBarrier::default();
    for n in [1, 8, 3] {
        let count = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..n {
                scope.spawn(|| {
                    for round in 1..=128 {
                        count.fetch_add(1, Ordering::Relaxed);
                        barrier.wait(n);
                        assert_eq!(count.load(Ordering::Relaxed), n * round);
                        barrier.wait(n);
                    }
                });
            }
        });
    }
}
