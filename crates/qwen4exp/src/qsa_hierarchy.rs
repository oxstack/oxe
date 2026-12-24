//! Second level for immutable exact pool directories. The parent contains
//! every child rectangle, so Envelope::upper's monotonicity proof applies
//! unchanged. Invalid children disable pruning at the parent.
use super::*;

pub(super) const FANOUT: usize = 8;

impl<'a> ExactPrefix<'a> {
    pub(in crate::qsa_shared_scan) fn plain(rows: std::borrow::Cow<'a, [PoolKey]>) -> Self {
        let blocks: Vec<_> = rows.chunks(BLOCK).map(Envelope::build).collect();
        let parents = if blocks.len() < 2 * FANOUT {
            vec![]
        } else {
            blocks
                .chunks(FANOUT)
                .map(|children| {
                    let mut parent = Envelope {
                        lo: children[0].lo,
                        hi: children[0].hi,
                        state: children[0].state,
                    };
                    for child in &children[1..] {
                        if child.state != 1 {
                            parent.state = 2;
                        }
                        for i in 0..D {
                            parent.lo[i] = parent.lo[i].min(child.lo[i]);
                            parent.hi[i] = parent.hi[i].max(child.hi[i]);
                        }
                    }
                    parent
                })
                .collect()
        };
        Self {
            keys: Keys::Plain(rows),
            blocks,
            parents,
        }
    }

    /// Allocation charge before building an immutable plain prefix.
    pub fn directory_charge(pools: usize) -> Option<usize> {
        if pools > BLOCK * MAX_BLOCKS {
            return None;
        }
        let blocks = pools.div_ceil(BLOCK);
        let parents = if blocks < 2 * FANOUT {
            0
        } else {
            blocks.div_ceil(FANOUT)
        };
        (blocks + parents).checked_mul(std::mem::size_of::<Envelope>())
    }

    /// Resident envelope payload, excluding pooled keys and allocator overhead.
    pub fn directory_bytes(&self) -> usize {
        (self.blocks.len() + self.parents.len()) * std::mem::size_of::<Envelope>()
    }
}

#[test]
fn qsa_hierarchy_window() {
    let mut seed = 47u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 16) as u16
    };
    for (tokens, ties, cluster) in [
        (65536, true, false),
        (131072, false, false),
        (262144, false, true),
    ] {
        let keys: Vec<PoolKey> = (0..tokens / 4)
            .map(|i| {
                std::array::from_fn(|_| {
                    if ties {
                        0x3c00
                    } else if cluster && i < 1024 {
                        0x4400 | (next() & 1023)
                    } else {
                        0x3000 | (next() & 0x8fff)
                    }
                })
            })
            .collect();
        let q: [Heads; 4] = std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                std::array::from_fn(|_| next() as f32 / 65536. - if cluster { 0. } else { 0.5 })
            })
        });
        let branches = q.each_ref().map(|row| Branch {
            query: Query::F32(row),
            suffix: &[],
            top_k: 512,
        });
        let index = ExactPrefix::new(&keys).unwrap();
        assert_eq!(
            Some(index.directory_bytes()),
            ExactPrefix::directory_charge(keys.len())
        );
        let mut scan = QsaSharedIndexScan::default();
        let traffic = index.scan(&mut scan, &branches).unwrap();
        let mut oracle = QsaSharedIndexScan::default();
        for (b, branch) in branches.iter().enumerate() {
            oracle.scan(&keys, std::slice::from_ref(branch)).unwrap();
            let bits = |s: &QsaSharedIndexScan, i| {
                s.selected(i)
                    .unwrap()
                    .iter()
                    .map(|p| (p.id, p.score.to_bits()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&scan, b), bits(&oracle, 0));
            if ties {
                assert_eq!(scan.selected(b).unwrap()[511].id, 511);
            }
        }
        let full = std::mem::size_of_val(keys.as_slice());
        let read = traffic.shared_bytes as usize + index.directory_bytes();
        eprintln!("tokens={tokens} independent={} window={read}", 4 * full);
        assert!(read * 2 <= 4 * full);
        if cluster {
            assert!(read * 2 < full);
        }
    }
}
