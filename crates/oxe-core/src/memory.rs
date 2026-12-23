//! Service-wide physical accounting. Adapters assign one stable backing ID
//! per allocation and a fresh ID for every copy, including transient staging.
use std::collections::BTreeMap;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryDomain {
    HostRam,
    DmaBuf,
    GpuVram,
    FileCache,
    ScratchIo,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolKind {
    Weights,
    Kv,
    Recurrent,
    Stages,
    Scratch,
    Commands,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum EvictionPriority {
    IdleStaleCache,
    SpeculativePrefetch,
    WarmStageCacheLru,
    KvHotRewind,
    ShrinkableLfuSlab,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct BackingId(pub u64);
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct LeaseId(u64);
#[derive(Debug, Clone, Copy)]
pub struct Request {
    pub backing: BackingId,
    /// Full physical size even for a partial mapping.
    pub bytes: u64,
    pub domain: MemoryDomain,
    pub pool: PoolKind,
    /// None pins the entire backing.
    pub priority: Option<EvictionPriority>,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Invalid,
    Capacity,
    UnknownLease,
}
#[derive(Default)]
struct Allocation {
    bytes: u64,
    views: BTreeMap<LeaseId, Request>,
    last_use: u64,
    hits: u64,
}
impl Allocation {
    fn priority(&self) -> Option<EvictionPriority> {
        self.views
            .values()
            .map(|v| v.priority)
            .try_fold(EvictionPriority::IdleStaleCache, |a, b| Some(a.max(b?)))
    }
}
pub struct MemoryBroker {
    ceiling: u64,
    used: u64,
    max_views: usize,
    clock: u64,
    physical: BTreeMap<BackingId, Allocation>,
    leases: BTreeMap<LeaseId, BackingId>,
}
impl MemoryBroker {
    pub fn new(ceiling: u64, max_views: usize) -> Self {
        Self {
            ceiling,
            max_views,
            used: 0,
            clock: 0,
            physical: BTreeMap::new(),
            leases: BTreeMap::new(),
        }
    }
    pub fn charged(&self) -> u64 {
        self.used
    }
    pub fn view(&self, id: LeaseId) -> Option<&Request> {
        self.physical.get(self.leases.get(&id)?)?.views.get(&id)
    }
    /// Remaining headroom for additional peak bytes after evicting all caches.
    pub fn effective_surplus(&self, additional_peak_overlap: u64) -> i128 {
        let pinned: u64 = self
            .physical
            .values()
            .filter(|a| a.priority().is_none())
            .map(|a| a.bytes)
            .sum();
        i128::from(self.ceiling - pinned) - i128::from(additional_peak_overlap)
    }
    fn peak(&self, batch: &[Request]) -> Result<(u64, BTreeMap<BackingId, u64>), Error> {
        if batch.is_empty() || batch.len() > self.max_views {
            return Err(Error::Invalid);
        }
        let mut sizes = BTreeMap::new();
        let mut extra = 0u64;
        for r in batch {
            if r.bytes == 0 {
                return Err(Error::Invalid);
            }
            let previous = sizes
                .insert(r.backing, r.bytes)
                .or_else(|| self.physical.get(&r.backing).map(|a| a.bytes));
            match previous {
                Some(n) if n != r.bytes => return Err(Error::Invalid),
                None => extra = extra.checked_add(r.bytes).ok_or(Error::Capacity)?,
                _ => {}
            }
        }
        Ok((extra, sizes))
    }
    /// Plan only. Drain every returned view and retire its fence before retrying.
    /// Never evict a backing that the incoming request itself needs.
    pub fn eviction_plan(&self, batch: &[Request]) -> Result<Vec<LeaseId>, Error> {
        let (extra, sizes) = self.peak(batch)?;
        let mut free = self.ceiling - self.used;
        let mut slots = self.max_views - self.leases.len();
        let mut candidates: Vec<_> = self
            .physical
            .iter()
            .filter(|(id, _)| !sizes.contains_key(id))
            .filter_map(|(_, a)| {
                let p = a.priority()?;
                let frequency = if p == EvictionPriority::ShrinkableLfuSlab {
                    a.hits
                } else {
                    0
                };
                Some(((p, frequency, a.last_use), a))
            })
            .collect();
        candidates.sort_unstable_by_key(|x| x.0);
        let mut plan = vec![];
        for (_, a) in candidates {
            if free >= extra && slots >= batch.len() {
                break;
            }
            plan.extend(a.views.keys().copied());
            free += a.bytes;
            slots += a.views.len();
        }
        if free < extra || slots < batch.len() {
            return Err(Error::Capacity);
        }
        Ok(plan)
    }
    /// Reserve the complete overlapping set atomically, including scratch.
    pub fn admit(&mut self, batch: &[Request]) -> Result<Vec<LeaseId>, Error> {
        let (extra, sizes) = self.peak(batch)?;
        if extra > self.ceiling - self.used
            || batch.len() > self.max_views - self.leases.len()
            || self.clock.checked_add(batch.len() as u64).is_none()
        {
            return Err(Error::Capacity);
        }
        let start = crate::reserve_ids(batch.len() as u64).ok_or(Error::Capacity)?;
        let mut ids = Vec::with_capacity(batch.len());
        for r in batch {
            self.clock += 1;
            let id = LeaseId(start + ids.len() as u64);
            let a = self.physical.entry(r.backing).or_default();
            a.bytes = r.bytes;
            a.last_use = self.clock;
            a.views.insert(id, *r);
            self.leases.insert(id, r.backing);
            ids.push(id);
        }
        for backing in sizes.keys() {
            if let Some(a) = self.physical.get_mut(backing) {
                a.hits += 1;
            }
        }
        self.used += extra;
        Ok(ids)
    }
    pub fn touch(&mut self, id: LeaseId) -> Result<(), Error> {
        let key = self.leases.get(&id).ok_or(Error::UnknownLease)?;
        self.clock = self.clock.checked_add(1).ok_or(Error::Capacity)?;
        let a = self.physical.get_mut(key).unwrap();
        a.last_use = self.clock;
        a.hits += 1;
        Ok(())
    }
    /// Caller certifies all device work for this view has completed.
    pub fn retire_fence(&mut self, id: LeaseId) -> Result<(), Error> {
        let key = self.leases.remove(&id).ok_or(Error::UnknownLease)?;
        let a = self.physical.get_mut(&key).unwrap();
        a.views.remove(&id);
        if a.views.is_empty() {
            self.used -= a.bytes;
            self.physical.remove(&key);
        }
        Ok(())
    }
}
