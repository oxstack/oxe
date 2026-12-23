//! Replacement metadata for the existing single-owner slab arena. Unprotected
//! residents form probation. Age and physical slots stay in Cache so pending
//! reads, KV shrink and MTP share one allocator and one byte budget.
use std::collections::{BTreeSet, HashMap};

pub(crate) const ENGINE_BYTES: u64 = if cfg!(target_os = "macos") {
    33 << 30
} else {
    26 << 30
};
pub(crate) const SLAB_BYTES: u64 = if cfg!(target_os = "macos") {
    28 << 30
} else {
    26 << 30
};

pub(crate) fn capacity(remaining: u64, stride: u64) -> usize {
    (remaining.min(SLAB_BYTES) / stride).min(29 * 512) as usize
}

pub(crate) struct SlruExpertPool {
    percent: usize,
    hot: HashMap<usize, u64>,
    order: BTreeSet<(u64, usize)>,
}
impl SlruExpertPool {
    pub fn configured() -> crate::Result<Option<Self>> {
        match std::env::var("OXE_NEMO_SLRU") {
            Err(std::env::VarError::NotPresent) => Ok(None),
            Ok(s) if s == "0" => Ok(None),
            Ok(s) if s.parse::<usize>().is_ok_and(|n| (1..100).contains(&n)) => {
                Ok(Some(Self::new(s.parse().unwrap())))
            }
            _ => Err("expected protected percentage 1..99 or 0".into()),
        }
    }
    pub(crate) fn new(percent: usize) -> Self {
        Self {
            percent,
            hot: HashMap::new(),
            order: BTreeSet::new(),
        }
    }
    pub fn remove(&mut self, k: usize) {
        if let Some(t) = self.hot.remove(&k) {
            self.order.remove(&(t, k));
        }
    }
    pub fn hit(&mut self, k: usize, t: u64, limit: usize) {
        self.remove(k);
        self.hot.insert(k, t);
        self.order.insert((t, k));
        self.resize(limit);
    }
    pub fn resize(&mut self, limit: usize) {
        while self.hot.len() > limit * self.percent / 100 {
            let (_, k) = self.order.pop_first().unwrap();
            self.hot.remove(&k);
        }
    }
    pub fn rank(&self, k: usize, t: u64) -> (bool, u64, usize) {
        (self.hot.contains_key(&k), t, k)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scan_and_shrink() {
        let mut p = SlruExpertPool::new(80);
        for i in 0..5 {
            p.hit(i, i as u64, 5);
        }
        assert!(!p.rank(0, 10).0);
        assert!(p.rank(6, 100) < p.rank(1, 1));
        p.resize(2);
        assert_eq!(p.hot.len(), 1);
        assert_eq!(
            capacity(u64::MAX, 1 << 30),
            if cfg!(target_os = "macos") { 28 } else { 26 }
        );
    }
    #[test]
    fn replay() {
        const N: usize = 512;
        const CAP: usize = 128;
        let mut seed = 42u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize
        };
        let mut trace = Vec::new();
        for t in 0..8192 {
            let mut row = Vec::new();
            while row.len() < 10 {
                let id = if t % 512 < 48 {
                    next() % N
                } else {
                    (((next() as f64 / 4294967296.) * 513f64.ln()).exp() as usize - 1
                        + (t / 2048) * 31)
                        % N
                };
                if !row.contains(&id) {
                    row.push(id);
                }
            }
            trace.push(row);
        }
        for policy in ["SLRU", "LFU", "CLOCK"] {
            let mut pool = SlruExpertPool::new(80);
            let mut slots: Vec<usize> = Vec::new();
            let mut present = [false; N];
            let mut freq = [0u32; N];
            let mut age = [0u64; N];
            let mut bits = [false; N];
            let (mut hand, mut hits) = (0, 0);
            let stride = crate::engine::SLOT;
            let budget = CAP as u64 * stride;
            for (t, &k) in trace.iter().flatten().enumerate() {
                freq[k] += 1;
                bits[k] = true;
                age[k] = t as u64;
                if present[k] {
                    hits += 1;
                    if policy == "SLRU" {
                        pool.hit(k, t as u64, CAP);
                    }
                    continue;
                }
                if slots.len() == capacity(budget, stride) {
                    let i = match policy {
                        "CLOCK" => {
                            while bits[slots[hand]] {
                                bits[slots[hand]] = false;
                                hand = (hand + 1) % CAP;
                            }
                            let i = hand;
                            hand = (hand + 1) % CAP;
                            i
                        }
                        "LFU" => (0..CAP)
                            .min_by_key(|&i| {
                                let v = slots[i];
                                (freq[v], age[v], v)
                            })
                            .unwrap(),
                        _ => (0..CAP)
                            .min_by_key(|&i| pool.rank(slots[i], age[slots[i]]))
                            .unwrap(),
                    };
                    let v = std::mem::replace(&mut slots[i], k);
                    pool.remove(v);
                    present[v] = false;
                } else {
                    slots.push(k);
                }
                present[k] = true;
                assert!(slots.len() as u64 * stride <= budget);
            }
            for v in slots.drain(..) {
                assert!(std::mem::take(&mut present[v]));
                pool.remove(v);
            }
            assert!(!present.contains(&true) && pool.order.is_empty() && pool.hot.is_empty());
            println!(
                "{policy} hits={hits}/81920 cold_B_per_token={}",
                (81920 - hits) * stride / 8192
            );
        }
    }
}
