//! One writer publishes immutable root sets. Share the owner behind a mutex
//! when coordinating workers. Transactions can be held outside that lock.
//! Root handles refer to immutable, externally owned backing objects.
use crate::{plan::PrefillIdentity, Mode};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Root {
    pub handle: u64,
    pub position: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub kv_root: Root,
    pub recurrent_root: Root,
    pub auxiliary_root: Root,
    pub rng_cursor: u64,
}
impl Snapshot {
    fn valid(self) -> bool {
        self.kv_root.position == self.recurrent_root.position
            && self.kv_root.position == self.auxiliary_root.position
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateVersion {
    pub id: u64,
    pub parent: Option<u64>,
    pub position: u64,
    pub kv_root: Root,
    pub recurrent_root: Root,
    pub auxiliary_root: Root,
    pub rng_cursor: u64,
    pub dirty_from: Option<u64>,
}
impl StateVersion {
    fn new(id: u64, parent: Option<u64>, s: Snapshot, dirty_from: Option<u64>) -> Self {
        Self {
            id,
            parent,
            position: s.kv_root.position,
            kv_root: s.kv_root,
            recurrent_root: s.recurrent_root,
            auxiliary_root: s.auxiliary_root,
            rng_cursor: s.rng_cursor,
            dirty_from,
        }
    }
    pub fn snapshot(self) -> Snapshot {
        Snapshot {
            kv_root: self.kv_root,
            recurrent_root: self.recurrent_root,
            auxiliary_root: self.auxiliary_root,
            rng_cursor: self.rng_cursor,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Stale,
    Boundary,
    Full,
    Torn,
    Incompatible,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateTransaction(u64);

#[derive(Clone, Copy, Default, Debug)]
pub struct PrefixLimits {
    pub common_prefix: u64,
    pub fast_taint_pos: Option<u64>,
    pub prefill_taint_pos: Option<u64>,
    pub first_incompatible_boundary: Option<u64>,
}
impl PrefixLimits {
    pub fn clean_end(self, head: StateVersion) -> u64 {
        [
            head.dirty_from,
            self.fast_taint_pos,
            self.prefill_taint_pos,
            self.first_incompatible_boundary,
        ]
        .into_iter()
        .flatten()
        .fold(self.common_prefix.min(head.position), u64::min)
    }
}
/// All three handles are valid only in this owner's current speculative epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Caches {
    pub repair: Option<u64>,
    pub planner: Option<u64>,
    pub draft_kv: Option<u64>,
}

pub struct StateStore {
    identity: PrefillIdentity,
    mode: Mode,
    limit: usize,
    committed: Vec<StateVersion>,
    drafts: Vec<StateVersion>,
    caches: Caches,
}
impl StateStore {
    /// Limit includes the initial checkpoint. Start a fresh store from a
    /// persisted checkpoint when compacting long histories.
    pub fn new(identity: PrefillIdentity, initial: Snapshot, limit: usize) -> Result<Self, Error> {
        if initial.kv_root.position != 0 {
            return Err(Error::Boundary);
        }
        Self::init(identity, initial, limit)
    }
    fn init(identity: PrefillIdentity, s: Snapshot, limit: usize) -> Result<Self, Error> {
        if !s.valid() {
            return Err(Error::Boundary);
        }
        if limit == 0 {
            return Err(Error::Full);
        }
        Ok(Self {
            identity,
            mode: Mode::Strict,
            limit,
            committed: vec![StateVersion::new(
                crate::reserve_ids(1).ok_or(Error::Full)?,
                None,
                s,
                None,
            )],
            drafts: vec![],
            caches: Caches::default(),
        })
    }
    pub fn head(&self) -> StateVersion {
        *self.committed.last().unwrap()
    }
    pub fn caches(&mut self) -> &mut Caches {
        &mut self.caches
    }
    fn invalidate(&mut self) {
        self.drafts.clear();
        self.caches = Caches::default()
    }
    fn branch(&self, t: StateTransaction) -> Result<StateVersion, Error> {
        self.drafts
            .binary_search_by_key(&t.0, |v| v.id)
            .map(|i| self.drafts[i])
            .map_err(|_| Error::Stale)
    }
    /// Publish an entire decode turn, including the RNG cursor, or discard
    /// every staged step on an abort, invalid snapshot or capacity error.
    pub fn commit_decode_turn(
        &mut self,
        steps: impl IntoIterator<Item = Result<Snapshot, Error>>,
    ) -> Result<StateVersion, Error> {
        struct Turn<'a> {
            store: &'a mut StateStore,
            root: Option<StateTransaction>,
        }
        impl Drop for Turn<'_> {
            fn drop(&mut self) {
                if let Some(root) = self.root {
                    // Exclusive ownership keeps this branch live until commit.
                    let _ = self.store.rollback(root);
                }
            }
        }

        let mut steps = steps.into_iter();
        let initial = steps.next().ok_or(Error::Boundary)??;
        let first = self.stage_decode(None, initial)?;
        let mut turn = Turn {
            store: self,
            root: Some(first),
        };
        let mut last = first;
        for step in steps {
            last = turn.store.stage_decode(Some(last), step?)?;
        }
        let published = turn.store.commit(last)?;
        turn.root = None;
        Ok(published)
    }

    /// Conservative decode path. Relaxed execution taints the full step.
    pub fn stage_decode(
        &mut self,
        parent: Option<StateTransaction>,
        s: Snapshot,
    ) -> Result<StateTransaction, Error> {
        let start = match parent {
            Some(t) => self.branch(t)?,
            None => self.head(),
        }
        .position;
        self.stage(parent, s, (self.mode != Mode::Strict).then_some(start))
    }
    /// None for parent selects the committed head. Supply the first actual
    /// approximate write, or None for a verified clean step (e.g. strict
    /// prefill on a fast request). Prefer stage_decode for ordinary decode.
    pub fn stage(
        &mut self,
        parent: Option<StateTransaction>,
        s: Snapshot,
        step_taint: Option<u64>,
    ) -> Result<StateTransaction, Error> {
        let p = match parent {
            Some(t) => self.branch(t)?,
            None => self.head(),
        };
        let end = s.kv_root.position;
        if !s.valid()
            || end <= p.position
            || step_taint.is_some_and(|x| x < p.position || x >= end)
            || (self.mode == Mode::Strict && step_taint.is_some())
        {
            return Err(Error::Boundary);
        }
        if self.drafts.len() >= self.limit - self.committed.len() {
            return Err(Error::Full);
        }
        let dirty = p.dirty_from.into_iter().chain(step_taint).min();
        self.drafts.try_reserve(1).map_err(|_| Error::Full)?;
        let id = crate::reserve_ids(1).ok_or(Error::Full)?;
        self.drafts
            .push(StateVersion::new(id, Some(p.id), s, dirty));
        Ok(StateTransaction(id))
    }
    /// Publish the winning path in one exclusive operation. Losing tokens expire.
    pub fn commit(&mut self, winner: StateTransaction) -> Result<StateVersion, Error> {
        let v = self.branch(winner)?;
        let start = self.committed.len();
        self.committed
            .try_reserve(self.drafts.len())
            .map_err(|_| Error::Full)?;
        let mut wanted = Some(v.id);
        for node in self.drafts.iter().rev() {
            if wanted == Some(node.id) {
                self.committed.push(*node);
                wanted = node.parent;
            }
        }
        debug_assert_eq!(wanted, Some(self.committed[start - 1].id));
        self.committed[start..].reverse();
        self.invalidate();
        Ok(v)
    }
    /// Parent IDs precede children. Discard the entire subtree, preserving siblings.
    pub fn rollback(&mut self, t: StateTransaction) -> Result<(), Error> {
        self.branch(t)?;
        let head = self.head().id;
        let mut kept = 0;
        for i in 0..self.drafts.len() {
            let v = self.drafts[i];
            let parent = v.parent.unwrap();
            if v.id != t.0
                && (parent == head
                    || self.drafts[..kept]
                        .binary_search_by_key(&parent, |n| n.id)
                        .is_ok())
            {
                self.drafts[kept] = v;
                kept += 1;
            }
        }
        self.drafts.truncate(kept);
        self.caches = Caches::default();
        Ok(())
    }
    pub fn resolve(&self, identity: PrefillIdentity, limits: PrefixLimits) -> Option<StateVersion> {
        if identity != self.identity {
            return None;
        }
        let end = limits.clean_end(self.head());
        let i = self.committed.partition_point(|v| v.position <= end);
        self.committed[..i].last().copied()
    }
    /// A switch conservatively drops all tainted history even between relaxed modes.
    pub fn rewind(&mut self, mode: Mode, limits: PrefixLimits) -> Result<StateVersion, Error> {
        let v = self
            .resolve(self.identity, limits)
            .ok_or(Error::Incompatible)?;
        self.committed
            .truncate(self.committed.partition_point(|n| n.position <= v.position));
        self.mode = mode;
        self.invalidate();
        Ok(v)
    }
    /// Fixed versioned record covering all root boundaries, identity and cursor.
    /// The checksum detects torn writes. Backing object durability is the adapter's job.
    pub fn persist(&self, limits: PrefixLimits) -> Result<[u8; 124], Error> {
        let v = self
            .resolve(self.identity, limits)
            .ok_or(Error::Incompatible)?;
        let mut b = [0; 124];
        b[..4].copy_from_slice(b"OXS1");
        b[4..36].copy_from_slice(&self.identity.0);
        for (slot, x) in b[36..92].as_chunks_mut::<8>().0.iter_mut().zip([
            v.kv_root.handle,
            v.kv_root.position,
            v.recurrent_root.handle,
            v.recurrent_root.position,
            v.auxiliary_root.handle,
            v.auxiliary_root.position,
            v.rng_cursor,
        ]) {
            slot.copy_from_slice(&x.to_le_bytes());
        }
        let hash = blake3::hash(&b[..92]);
        b[92..].copy_from_slice(hash.as_bytes());
        Ok(b)
    }
    pub fn restore(identity: PrefillIdentity, b: &[u8], limit: usize) -> Result<Self, Error> {
        if b.len() != 124 || &b[..4] != b"OXS1" || b[92..] != *blake3::hash(&b[..92]).as_bytes() {
            return Err(Error::Torn);
        }
        if b[4..36] != identity.0 {
            return Err(Error::Incompatible);
        }
        let get = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        let root = |i| Root {
            handle: get(i),
            position: get(i + 8),
        };
        Self::init(
            identity,
            Snapshot {
                kv_root: root(36),
                recurrent_root: root(52),
                auxiliary_root: root(68),
                rng_cursor: get(84),
            },
            limit,
        )
    }
}
