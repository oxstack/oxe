//! Bounded rollback over immutable KV + recurrent snapshots. The handle
//! must contain only state through its declared boundary, never a later ring.
use crate::{
    prefix_hash::{Digest, Digests, BLOCK},
    Mode,
};
use std::{collections::VecDeque, sync::Arc};
pub const MAX_CHECKPOINTS: usize = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IdentityKey {
    pub model: Digest,
    pub backend: Digest,
    pub quant: Digest,
    pub kv_layout: Digest,
    pub mode: Mode,
}

/// A server may instead use a scope key in a pool owned exclusively
/// by one immutable model, backend, quantization and KV layout.
pub trait CheckpointIdentity: Eq {
    fn strict(&self) -> bool;
}
impl CheckpointIdentity for IdentityKey {
    fn strict(&self) -> bool {
        self.mode == Mode::Strict
    }
}

struct Entry<T, I> {
    pos: usize,
    key: Digest,
    identity: I,
    fast_taint_pos: Option<usize>,
    bytes: usize,
    state: Arc<T>,
}
impl<T, I: CheckpointIdentity> Entry<T, I> {
    fn clean(&self) -> bool {
        if self.identity.strict() {
            self.fast_taint_pos.is_none_or(|p| self.pos <= p)
        } else {
            self.fast_taint_pos.is_some_and(|p| self.pos <= p)
        }
    }
}
pub struct HotCheckpointPool<T, I = IdentityKey> {
    entries: VecDeque<Entry<T, I>>,
    max_bytes: usize,
    used: usize,
}
impl<T, I: CheckpointIdentity> HotCheckpointPool<T, I> {
    pub fn new(max_bytes: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            max_bytes,
            used: 0,
        }
    }
    pub fn bytes(&self) -> usize {
        self.used
    }
    /// Drop all boundaries backed by an image when its last private view goes away.
    pub fn invalidate(&mut self, state: &Arc<T>) {
        self.entries.retain(|e| {
            if Arc::ptr_eq(&e.state, state) {
                self.used -= e.bytes;
                false
            } else {
                true
            }
        });
    }
    /// Charge the full retained allocation including shared backing. External
    /// leases are part of the caller's active slot reservation after eviction.
    pub fn insert(
        &mut self,
        identity: I,
        digests: &Digests,
        pos: usize,
        fast_taint_pos: Option<usize>,
        bytes: usize,
        state: Arc<T>,
    ) -> bool {
        let Some(key) = digests.at(pos) else {
            return false;
        };
        if !pos.is_multiple_of(BLOCK) || bytes == 0 || bytes > self.max_bytes {
            return false;
        }
        if let Some(i) = self
            .entries
            .iter()
            .position(|e| e.identity == identity && e.pos == pos && e.key == key)
        {
            self.used -= self.entries.remove(i).unwrap().bytes;
        }
        while self.entries.len() >= MAX_CHECKPOINTS || self.used > self.max_bytes - bytes {
            self.used -= self.entries.pop_front().unwrap().bytes;
        }
        self.entries.push_back(Entry {
            identity,
            key,
            pos,
            fast_taint_pos,
            bytes,
            state,
        });
        self.used += bytes;
        true
    }
    /// At most 64 constant-time probes, independent of prompt or history
    /// length. Restore swaps a handle, never copies or truncates recurrent KV.
    pub fn restore_to_prefix(
        &mut self,
        identity: I,
        digests: &Digests,
        strict: bool,
    ) -> Option<(usize, Arc<T>)> {
        let i = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.identity == identity
                    && (!(strict || identity.strict()) || e.clean())
                    && digests.at(e.pos) == Some(e.key)
            })
            .max_by_key(|(_, e)| e.pos)?
            .0;
        let entry = self.entries.remove(i)?;
        let hit = (entry.pos, entry.state.clone());
        self.entries.push_back(entry);
        Some(hit)
    }
    pub fn persistable(&self, identity: I) -> impl Iterator<Item = (usize, Digest, &T)> {
        self.entries
            .iter()
            .filter(move |e| e.identity == identity && e.clean())
            .map(|e| (e.pos, e.key, e.state.as_ref()))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const ID: IdentityKey = IdentityKey {
        model: [1; 32],
        backend: [2; 32],
        quant: [3; 32],
        kv_layout: [4; 32],
        mode: Mode::Fast,
    };
    #[test]
    fn isolation() {
        let mut pool = HotCheckpointPool::new(128);
        let d = Digests::compute(&[1; 256]);
        for p in [64, 128, 192, 256] {
            assert!(pool.insert(ID, &d, p, Some(128), 8, Arc::new(p)));
        }
        assert_eq!(pool.restore_to_prefix(ID, &d, false).unwrap().0, 256);
        assert_eq!(pool.restore_to_prefix(ID, &d, true).unwrap().0, 128);
        assert_eq!(pool.persistable(ID).count(), 2);
        for id in [
            IdentityKey {
                mode: Mode::Strict,
                ..ID
            },
            IdentityKey {
                quant: [0; 32],
                ..ID
            },
            IdentityKey {
                backend: [0; 32],
                ..ID
            },
            IdentityKey {
                kv_layout: [0; 32],
                ..ID
            },
            IdentityKey {
                model: [0; 32],
                ..ID
            },
        ] {
            assert!(pool.restore_to_prefix(id, &d, true).is_none());
        }
    }
    const STRICT_ID: IdentityKey = IdentityKey {
        mode: Mode::Strict,
        ..ID
    };
    #[test]
    fn untagged_fast_rejected_for_strict() {
        let d = Digests::compute(&[1; 128]);
        let mut p = HotCheckpointPool::new(64);
        assert!(p.insert(ID, &d, 64, None, 8, Arc::new(1)));
        assert!(p.restore_to_prefix(ID, &d, true).is_none());
        assert_eq!(p.persistable(ID).count(), 0);
        assert_eq!(p.restore_to_prefix(ID, &d, false).unwrap().0, 64);
    }
    #[test]
    fn lru() {
        let d = Digests::compute(&[1; 192]);
        let mut p = HotCheckpointPool::new(16);
        let victim = Arc::new(2);
        let weak = Arc::downgrade(&victim);
        p.insert(STRICT_ID, &d, 64, None, 8, Arc::new(1));
        p.insert(STRICT_ID, &d, 128, None, 8, victim);
        p.restore_to_prefix(STRICT_ID, &Digests::compute(&[1; 64]), true)
            .unwrap();
        assert!(!p.insert(STRICT_ID, &d, 192, None, 17, Arc::new(3)));
        p.insert(STRICT_ID, &d, 192, None, 8, Arc::new(3));
        assert_eq!(p.bytes(), 16);
        assert!(weak.upgrade().is_none());
    }
    #[test]
    fn bounded_history() {
        let mut tokens = vec![7; 6400];
        let d = Digests::compute(&tokens);
        let mut pool = HotCheckpointPool::new(4096);
        for i in 1..=100 {
            pool.insert(STRICT_ID, &d, i * 64, None, 8, Arc::new(i));
        }
        assert_eq!(pool.bytes(), 64 * 8);
        tokens[6000] = 8;
        let hit = pool
            .restore_to_prefix(STRICT_ID, &Digests::compute(&tokens), true)
            .unwrap();
        assert_eq!(*hit.1, 93);
    }
}
