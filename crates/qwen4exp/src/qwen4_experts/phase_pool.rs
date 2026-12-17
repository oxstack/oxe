//! Optional, per-layer decode arena. The owner serializes transitions and
//! submissions. Only read tickets travel to the I/O completion thread.
//! Permanent CPU and rpcmem mappings never enter this address space.

use super::{Arena, EMPTY, EXPERTS, PENDING, READY};
use std::io;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

/// Fresh post-trim measurements in bytes, net of reserves. No swap credit.
pub struct Headroom {
    pub physical: usize,
    pub available: usize,
    pub cgroup: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Prefill,
    Decode,
    Draining,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mapping {
    pool: u64,
    slot: usize,
    generation: u64,
    expert: usize,
}

struct Slot {
    mapping: Mapping,
    state: Arc<AtomicU8>,
}

/// Hold through the final completion, even when cancellation was requested.
/// Dropping a failed or never-submitted read discards the mapping.
#[must_use]
pub struct ReadTicket {
    arena: Arc<Arena>,
    state: Arc<AtomicU8>,
    offset: usize,
    completed: bool,
    mapping: Mapping,
}

impl ReadTicket {
    pub fn destination(&self) -> *mut u8 {
        self.arena.ptr.wrapping_add(self.offset)
    }

    /// Publish only after a successful full-length read.
    pub fn complete(mut self) -> Mapping {
        self.completed = true;
        self.state.store(READY, Ordering::Release);
        self.mapping
    }
}

impl Drop for ReadTicket {
    fn drop(&mut self) {
        if !self.completed {
            self.state.store(EMPTY, Ordering::Release);
        }
    }
}

pub struct PhaseExpertPool {
    id: u64,
    phase: Phase,
    generation: u64,
    stride: usize,
    arena: Option<Arc<Arena>>,
    slots: Vec<Slot>,
    frequency: [u64; EXPERTS],
}

impl PhaseExpertPool {
    pub fn new(slot_bytes: usize) -> io::Result<Self> {
        let stride = slot_bytes
            .checked_next_multiple_of(4096)
            .filter(|&n| n != 0)
            .ok_or(io::ErrorKind::InvalidInput)?;
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let mut id = NEXT.load(Ordering::Relaxed);
        loop {
            let next = id
                .checked_add(1)
                .ok_or_else(|| io::Error::other("phase pool IDs exhausted"))?;
            match NEXT.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(current) => id = current,
            }
        }
        Ok(Self {
            id,
            phase: Phase::Prefill,
            generation: 0,
            stride,
            arena: None,
            slots: Vec::new(),
            frequency: [0; EXPERTS],
        })
    }

    /// Size the entire supplementary mapping once. Arena::new rounds to
    /// 2 MiB, so check the rounded cost before allocating.
    pub fn begin_decode(&mut self, budget: Headroom) -> io::Result<usize> {
        if self.phase != Phase::Prefill {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        let bytes = budget.physical.min(budget.available).min(budget.cgroup);
        // Reserve one page per slot for the map, completion state and Arc
        // headers, including the arena header. Bound the rounded mapping too.
        let count = (1..=EXPERTS)
            .rev()
            .find(|&n| {
                self.stride
                    .checked_mul(n)
                    .and_then(|size| size.checked_next_multiple_of(2 << 20))
                    .and_then(|size| size.checked_add(n * 4096))
                    .is_some_and(|size| size <= bytes)
            })
            .unwrap_or(0);
        if count == 0 {
            return Ok(0);
        }
        let arena = Arena::new(count * self.stride, false)?;
        self.slots = (0..count)
            .map(|slot| Slot {
                mapping: Mapping {
                    pool: self.id,
                    slot,
                    generation: self.generation,
                    expert: EXPERTS,
                },
                state: Arc::new(AtomicU8::new(EMPTY)),
            })
            .collect();
        self.arena = Some(Arc::new(arena));
        self.phase = Phase::Decode;
        Ok(count)
    }

    pub fn record_demand(&mut self, expert: usize) {
        if let Some(n) = self.frequency.get_mut(expert) {
            *n = n.saturating_add(1);
        }
    }

    pub fn frequency(&self, expert: usize) -> Option<u64> {
        self.frequency.get(expert).copied()
    }

    /// Replacement invalidates just this slot. Never overwrite a pending read.
    pub fn submit(&mut self, slot: usize, expert: usize) -> Option<ReadTicket> {
        if self.phase != Phase::Decode || expert >= EXPERTS {
            return None;
        }
        let s = self.slots.get_mut(slot)?;
        if s.state.load(Ordering::Acquire) == PENDING {
            return None;
        }
        self.generation = self.generation.checked_add(1)?;
        s.mapping = Mapping {
            pool: self.id,
            slot,
            generation: self.generation,
            expert,
        };
        s.state.store(PENDING, Ordering::Release);
        Some(ReadTicket {
            arena: Arc::clone(self.arena.as_ref().unwrap()),
            state: Arc::clone(&s.state),
            completed: false,
            offset: slot * self.stride,
            mapping: s.mapping,
        })
    }

    /// Resolve only in this pool, for synchronous use before the next
    /// mutable operation. Stale tickets cannot resurrect an evicted slot.
    pub fn resolve(&self, mapping: Mapping) -> Option<*const u8> {
        let s = self.slots.get(mapping.slot)?;
        if self.phase != Phase::Decode
            || s.mapping != mapping
            || s.state.load(Ordering::Acquire) != READY
        {
            return None;
        }
        Some(
            self.arena
                .as_ref()?
                .ptr
                .wrapping_add(mapping.slot * self.stride),
        )
    }

    /// Close admission immediately. On false, service outstanding completions
    /// and retry before starting prefill. Cancellation may leave the pool
    /// draining indefinitely, but cannot reopen it or free a live destination.
    #[must_use]
    pub fn try_begin_prefill(&mut self) -> bool {
        if self.phase == Phase::Prefill {
            return true;
        }
        self.phase = Phase::Draining;
        if Arc::strong_count(self.arena.as_ref().unwrap()) != 1 {
            return false;
        }
        self.slots = Vec::new();
        self.arena = None;
        // Exhaustion permanently disables submit instead of wrapping.
        self.generation = self.generation.saturating_add(1);
        self.phase = Phase::Prefill;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;
    fn budget() -> Headroom {
        Headroom {
            physical: 8 * MIB,
            available: 6 * MIB,
            cgroup: 3 * MIB,
        }
    }

    #[test]
    fn phase_reclaim_waits_for_cancel_and_late_completion() {
        let mut pool = PhaseExpertPool::new(MIB - 1).unwrap();
        for _ in 0..3 {
            assert_eq!(pool.begin_decode(budget()).unwrap(), 2);
            let a = pool.submit(0, 3).unwrap();
            let b = pool.submit(1, 4).unwrap();
            assert_eq!(a.destination() as usize % 4096, 0);
            assert_eq!(b.destination() as usize - a.destination() as usize, MIB);
            assert!(pool.submit(0, 5).is_none());
            assert!(!pool.try_begin_prefill());
            assert!(pool.submit(1, 5).is_none());
            drop(a);
            assert!(!pool.try_begin_prefill());
            assert!(pool.begin_decode(budget()).is_err());
            let stale = b.complete();
            assert!(pool.resolve(stale).is_none());
            assert!(pool.try_begin_prefill());
            assert!(pool.try_begin_prefill());
            assert!(pool.arena.is_none());
            assert!(pool.generation > stale.generation);
        }
    }

    #[test]
    fn phase_replacement_and_reclaim_preserve_history_only() {
        let mut pool = PhaseExpertPool::new(MIB).unwrap();
        pool.begin_decode(budget()).unwrap();
        pool.record_demand(7);
        let first = pool.submit(0, 7).unwrap().complete();
        let other = pool.submit(1, 9).unwrap().complete();
        assert!(pool.resolve(first).is_some());
        let next = pool.submit(0, 7).unwrap().complete();
        assert!(pool.resolve(first).is_none());
        assert!(pool.resolve(other).is_some());
        assert!(pool.try_begin_prefill());
        pool.begin_decode(budget()).unwrap();
        let fresh = pool.submit(0, 7).unwrap().complete();
        assert!(pool.resolve(fresh).is_some());
        assert!(pool.resolve(next).is_none());
        assert_eq!(pool.frequency(7), Some(1));
        assert_eq!(pool.frequency(9), Some(0));
    }

    #[test]
    fn phase_mapping_cannot_cross_layers_or_survive_failed_reads() {
        let mut left = PhaseExpertPool::new(MIB).unwrap();
        let mut right = PhaseExpertPool::new(MIB).unwrap();
        left.begin_decode(budget()).unwrap();
        right.begin_decode(budget()).unwrap();
        let mapping = left.submit(0, 1).unwrap().complete();
        let peer = right.submit(0, 1).unwrap().complete();
        assert!(left.resolve(peer).is_none());
        assert!(right.resolve(mapping).is_none());
        drop(left.submit(0, 2).unwrap());
        assert!(left.resolve(mapping).is_none());
        assert!(left.submit(0, 2).is_some());
        left.generation = u64::MAX;
        assert!(left.submit(0, 2).is_none());
        assert!(left.try_begin_prefill());
    }

    #[test]
    fn phase_budget_rounds_down_and_never_credits_reclaim() {
        assert!(PhaseExpertPool::new(usize::MAX).is_err());
        assert!(PhaseExpertPool::new(0).is_err());
        let mut pool = PhaseExpertPool::new(MIB).unwrap();
        for cap in [
            Headroom {
                physical: MIB,
                ..budget()
            },
            Headroom {
                available: MIB,
                ..budget()
            },
            Headroom {
                cgroup: 0,
                ..budget()
            },
        ] {
            assert_eq!(pool.begin_decode(cap).unwrap(), 0);
            assert!(pool.arena.is_none());
        }
    }
}
