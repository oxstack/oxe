// SPDX-License-Identifier: MIT
//! Single-owner replacement metadata for fixed CPU or device-visible slabs.
//! The caller excludes occupied DMA and command-buffer slots via the predicate.
pub struct Slru {
    protected: Vec<bool>,
    last: Vec<u64>,
    tick: u64,
}
impl Slru {
    pub fn new(slots: usize) -> Self {
        Self {
            protected: vec![false; slots],
            last: vec![0; slots],
            tick: 0,
        }
    }
    pub fn victim(&self, mut eligible: impl FnMut(usize) -> bool) -> Option<usize> {
        (0..self.last.len())
            .filter(|&i| eligible(i))
            .min_by_key(|&i| self.rank(i))
    }
    pub(crate) fn rank(&self, i: usize) -> (u32, u64, usize) {
        (self.protected[i] as u32, self.last[i], i)
    }
    /// A fill enters probation. Only a subsequent demand can promote it.
    pub fn access(&mut self, slot: usize, hit: bool) {
        self.tick = self.tick.saturating_add(1);
        self.last[slot] = self.tick;
        self.protected[slot] = hit;
        if hit && self.protected.iter().filter(|&&b| b).count() > self.last.len() * 3 / 4 {
            if let Some(i) = self.victim(|i| self.protected[i]) {
                self.protected[i] = false;
                self.last[i] = self.tick;
            }
        }
    }
}

/// Single-producer route queue. Stable order and a fixed upper bound prevent
/// speculative reads from consuming demand headroom.
pub struct Routes<const N: usize> {
    ids: [usize; N],
    len: usize,
}
impl<const N: usize> Routes<N> {
    pub fn collect(ids: impl Iterator<Item = usize>, experts: usize, budget: usize) -> Self {
        let mut q = Self {
            ids: [0; N],
            len: 0,
        };
        for id in ids {
            if q.len >= N.min(budget) {
                break;
            }
            if id < experts && !q.as_slice().contains(&id) {
                q.ids[q.len] = id;
                q.len += 1;
            }
        }
        q
    }
    pub fn as_slice(&self) -> &[usize] {
        &self.ids[..self.len]
    }
}
#[test]
fn slru_churn() {
    let mut pool = Slabs::allocate(4096, 65536).unwrap().unwrap();
    let mut misses = 0;
    let addr = pool.data.as_ptr();
    for i in 0..100_000usize {
        let key = if i % 5 == 0 { 8 + (i / 5) % 248 } else { i % 8 };
        let slab = pool
            .read(key, 4096, |dst| {
                misses += 1;
                dst.fill(key as u8);
                Ok(())
            })
            .unwrap();
        assert!(slab.iter().all(|&v| v == key as u8));
        assert_eq!(pool.data.as_ptr(), addr);
    }
    let hits = 100000 - misses;
    eprintln!("hits={hits}/100000 bytes={}", pool.data.len());
    assert_eq!(hits, 79992);
    assert!(pool.order.victim(|_| false).is_none());
    assert_eq!(
        Routes::<3>::collect([1, 2, 1, 999, 5, 6].into_iter(), 256, 3).as_slice(),
        [1, 2, 5]
    );
}

/// Fixed-stride byte storage. A returned slice borrows the whole allocator
/// until the consumer retires its read, including synchronous device uploads.
pub struct Slabs {
    order: Slru,
    data: Vec<u8>,
    stride: usize,
    owners: Vec<Option<(usize, usize)>>,
}
impl Slabs {
    /// Drop payload pages under pressure. Keep the original dimensions
    /// so recovery cannot exceed the launch allowance. Empty banks bypass
    /// the cache until a later admission has room for a complete bank.
    pub(crate) fn resize_payload(&mut self, allowance: &mut usize, trim: bool) -> usize {
        if trim {
            self.data = Vec::new();
            self.owners.fill(None);
        } else if self.data.is_empty() {
            let bytes = self.stride * self.owners.len();
            if bytes <= *allowance && self.data.try_reserve_exact(bytes).is_ok() {
                self.data.resize(bytes, 0);
                self.order = Slru::new(self.owners.len());
                *allowance -= bytes;
            }
        }
        self.resident()
    }
    pub(crate) fn resident(&self) -> usize {
        self.data.capacity()
    }
    pub fn allocate(stride: usize, budget: usize) -> std::io::Result<Option<Self>> {
        let slots = budget
            .checked_div(stride)
            .ok_or(std::io::ErrorKind::InvalidInput)?
            .min(4096);
        if slots == 0 {
            return Ok(None);
        }
        let mut data = Vec::new();
        data.try_reserve_exact(slots * stride)
            .map_err(std::io::Error::other)?;
        data.resize(slots * stride, 0);
        Ok(Some(Self {
            order: Slru::new(slots),
            data,
            stride,
            owners: vec![None; slots],
        }))
    }
    pub fn read(
        &mut self,
        key: usize,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> std::io::Result<()>,
    ) -> std::io::Result<&[u8]> {
        if self.data.is_empty() {
            return Err(std::io::ErrorKind::WouldBlock.into());
        }
        if len == 0 || len > self.stride {
            return Err(std::io::ErrorKind::InvalidInput.into());
        }
        let hit = self.owners.iter().position(|k| *k == Some((key, len)));
        let slot = hit
            .or_else(|| self.order.victim(|_| true))
            .ok_or(std::io::ErrorKind::WouldBlock)?;
        let bytes = &mut self.data[slot * self.stride..][..len];
        if hit.is_none() {
            self.owners[slot] = None;
            fill(bytes)?;
            self.owners[slot] = Some((key, len));
        }
        self.order.access(slot, hit.is_some());
        Ok(bytes)
    }
}
#[test]
fn slru_failed_fill_is_cold() {
    let mut pool = Slabs::allocate(1024, 2049).unwrap().unwrap();
    assert_eq!(pool.data.len(), 2048);
    assert!(pool.read(0, 1025, |_| panic!()).is_err());
    assert!(pool
        .read(1, 1024, |dst| {
            dst[0] = 1;
            Err(std::io::ErrorKind::UnexpectedEof.into())
        })
        .is_err());
    assert_eq!(
        pool.read(1, 1024, |dst| {
            dst.fill(9);
            Ok(())
        })
        .unwrap(),
        [9; 1024]
    );
    assert_eq!(pool.read(1, 1024, |_| panic!()).unwrap(), [9; 1024]);
}

#[test]
fn memory_governor_slab_recovery() {
    let mut bank = Slabs::allocate(512, 2048).unwrap().unwrap();
    bank.read(1, 512, |buf| {
        buf.fill(42);
        Ok(())
    })
    .unwrap();
    assert_eq!(bank.resize_payload(&mut 0, true), 0);
    assert!(bank.read(1, 512, |_| panic!()).is_err());
    assert_eq!(bank.resize_payload(&mut 2047, false), 0);
    let mut remaining = 2049;
    assert_eq!(bank.resize_payload(&mut remaining, false), 2048);
    assert_eq!(remaining, 1);
    assert_eq!(
        bank.read(1, 512, |buf| {
            buf.fill(9);
            Ok(())
        })
        .unwrap(),
        [9; 512]
    );
}
