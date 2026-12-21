//! Map actual pinned worker order (including strided pools) to dense L2 IDs.
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

#[repr(align(64))]
#[derive(Default)]
pub(super) struct ClusterQueue {
    pub next: AtomicUsize,
}

pub(super) struct Placement {
    cpus: Vec<usize>,
    l2_cluster_of_tid: [u8; 64],
    pub n_l2_clusters: usize,
}

impl Placement {
    #[cfg(test)]
    pub fn fixture(cpus: &[usize], n_l2_clusters: usize) -> Self {
        assert!((1..=4).contains(&n_l2_clusters) && n_l2_clusters <= cpus.len());
        Self {
            cpus: cpus.to_vec(),
            l2_cluster_of_tid: std::array::from_fn(|tid| (tid % n_l2_clusters) as u8),
            n_l2_clusters,
        }
    }

    pub fn probe(cpus: &[usize]) -> Self {
        let mut placement = Self {
            cpus: Vec::new(),
            l2_cluster_of_tid: [0; 64],
            n_l2_clusters: 1,
        };
        if cpus.len() > 64 {
            return placement;
        }
        let mut ids = Vec::new();
        for (tid, &cpu) in cpus.iter().enumerate() {
            let Some(id) = sched::placement::read_l2_cluster_from_sysfs(
                std::path::Path::new("/sys/devices/system/cpu"),
                cpu,
            ) else {
                return placement;
            };
            let idx = ids.iter().position(|&c| c == id).unwrap_or_else(|| {
                ids.push(id);
                ids.len() - 1
            });
            if idx >= 4 {
                return placement;
            }
            placement.l2_cluster_of_tid[tid] = idx as u8;
        }
        placement.cpus.extend_from_slice(cpus);
        placement.n_l2_clusters = ids.len().max(1);
        placement
    }
    pub fn matches(&self, cpus: &[usize]) -> bool {
        self.n_l2_clusters > 1 && self.cpus == cpus
    }
    // Keep adjacent panel ranges on workers sharing an L2, even for strided pools.
    pub fn rank(&self, tid: usize) -> usize {
        let c = self.cid(tid);
        (0..self.cpus.len())
            .filter(|&i| self.cid(i) < c || (self.cid(i) == c && i < tid))
            .count()
    }

    fn quotas(&self, tasks: usize) -> [usize; 4] {
        let mut scaled = [0; 4];
        for tid in 0..self.cpus.len() {
            scaled[self.cid(tid)] += tasks;
        }
        let n = self.cpus.len();
        let mut quota = scaled.map(|v| v / n);
        let mut remainder = scaled.map(|v| v % n);
        for _ in quota.iter().sum::<usize>()..tasks {
            let c = (0..self.n_l2_clusters)
                .max_by_key(|&i| (remainder[i], scaled[i], std::cmp::Reverse(i)))
                .unwrap();
            quota[c] += 1;
            remainder[c] = 0;
        }
        quota
    }

    pub fn cid(&self, tid: usize) -> usize {
        self.l2_cluster_of_tid[tid] as usize
    }
}

/// One ticket per distinct expert. A steal transfers both halves together.
/// Only constructed for the 160-expert model. Every worker builds the same
/// index from its private, descending fan-out list before claiming tickets.
pub(super) struct Tickets {
    indices: [u16; 160],
    len: usize,
    ranges: [std::ops::Range<usize>; 4],
}
impl Tickets {
    pub fn new(tasks: &[(u32, u8)], placement: &Placement) -> Self {
        let mut t = Self {
            indices: [0; 160],
            len: 0,
            ranges: Default::default(),
        };
        for (i, &(_, half)) in tasks.iter().enumerate() {
            if half != 2 {
                t.indices[t.len] = u16::try_from(i).expect("at most 320 split tasks");
                t.len += 1;
            }
        }
        // Stripe descending fan-out work until each cluster fills its quota.
        let mut quota = placement.quotas(t.len);
        let mut next = 0;
        let mut cursor = quota.map(|count| {
            let start = next;
            next += count;
            start
        });
        t.ranges = std::array::from_fn(|i| cursor[i]..cursor[i] + quota[i]);
        let ordered = t.indices;
        let mut c = 0;
        for &task in &ordered[..t.len] {
            while quota[c] == 0 {
                c = (c + 1) % placement.n_l2_clusters;
            }
            t.indices[cursor[c]] = task;
            cursor[c] += 1;
            quota[c] -= 1;
            c = (c + 1) % placement.n_l2_clusters;
        }
        t
    }
    pub fn drain(
        &self,
        queues: &[ClusterQueue],
        cid: usize,
        steal: bool,
        mut work: impl FnMut(usize),
    ) {
        let n = queues.len();
        for step in 0..if steal { n } else { 1 } {
            let c = (cid + step) % n;
            loop {
                let idx = self.ranges[c].start + queues[c].next.fetch_add(1, Relaxed);
                if idx >= self.ranges[c].end {
                    break;
                }
                work(usize::from(self.indices[idx]));
            }
        }
    }
}

#[test]
fn cluster_round_robin_and_slot_parity() {
    for n in 1..=4 {
        for lanes in 1..=16 {
            let mut tasks = Vec::new();
            for e in 0..16 {
                if lanes > 1 && e % 3 == 0 {
                    tasks.extend([(e, 1), (e, 2)]);
                } else {
                    tasks.push((e, 0));
                }
            }
            for steal in [false, true] {
                let q: [ClusterQueue; 4] = Default::default();
                let mut owners = [None; 16];
                let mut slots = vec![vec![f32::NAN; 16]; lanes];
                let value = |l: usize, e: usize| ((l * 17 + e) as f32).sin();
                for cid in 0..n {
                    Tickets::new(&tasks, &Placement::fixture(&[0, 1, 2, 3][..n], n)).drain(
                        &q[..n],
                        cid,
                        steal,
                        |i| {
                            let (e, h) = tasks[i];
                            let e = e as usize;
                            assert!(owners[e].replace(cid).is_none());
                            if !steal {
                                assert_eq!(e % n, cid);
                            }
                            for part in 0..if h == 1 { 2 } else { 1 } {
                                assert_eq!(tasks[i + part].0 as usize, e);
                                let range = match tasks[i + part].1 {
                                    1 => 0..lanes / 2,
                                    2 => lanes / 2..lanes,
                                    _ => 0..lanes,
                                };
                                for l in range {
                                    slots[l][e] = value(l, e);
                                }
                            }
                        },
                    );
                }
                for (l, row) in slots.iter().enumerate() {
                    assert_eq!(
                        row.iter().sum::<f32>().to_bits(),
                        (0..16).map(|e| value(l, e)).sum::<f32>().to_bits()
                    );
                }
            }
        }
    }
}

#[test]
fn asymmetric_quotas() {
    let p = Placement::fixture(&[0; 11], 3);
    assert_eq!(p.quotas(16), [6, 6, 4, 0]);
    let mut ranks: Vec<_> = (0..11).map(|i| p.rank(i)).collect();
    ranks.sort();
    assert_eq!(ranks, (0..11).collect::<Vec<_>>());
}
