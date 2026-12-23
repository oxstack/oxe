//! A bounded, parent-before-child table. Row indices are local to one pass.
const SLOTS: usize = 16;
pub const MAX_ROWS: usize = 1024;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftSource {
    Sam,
    Series,
    Mtp,
    DFlash2,
    Eagle3,
}

#[derive(Debug, Clone, Copy)]
pub struct VerifyRow {
    pub slot_id: usize,
    pub slot_generation: u64,
    pub parent_row: Option<usize>,
    pub token_id: u32,
    /// Roots have depth zero.
    pub depth: usize,
    pub proposal_prob: f32,
    pub source: DraftSource,
    /// Scratch row within this slot, unique while the pass is live.
    pub state_destination: usize,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Reuse {
    pub residuals: u64,
    pub sibling_hits: u64,
}

pub struct VerifyForest {
    generations: [u64; SLOTS],
    slots: usize,
    rows: Vec<VerifyRow>,
    reuse: Reuse,
}
impl VerifyForest {
    /// Index generations by compact slot ID.
    pub fn new(generations: &[u64]) -> Option<Self> {
        if !(1..=SLOTS).contains(&generations.len()) {
            return None;
        }
        let mut ids = [0; SLOTS];
        ids[..generations.len()].copy_from_slice(generations);
        Some(Self {
            generations: ids,
            slots: generations.len(),
            rows: Vec::new(),
            reuse: Reuse::default(),
        })
    }
    pub fn rows(&self) -> &[VerifyRow] {
        &self.rows
    }
    pub fn reuse(&self) -> &Reuse {
        &self.reuse
    }
    /// Check the live generation again before publishing any state.
    pub fn resolve(&self, index: usize, slot: usize, generation: u64) -> Option<&VerifyRow> {
        self.rows
            .get(index)
            .filter(|r| r.slot_id == slot && r.slot_generation == generation)
    }
    pub fn push(&mut self, row: VerifyRow) -> Option<usize> {
        let i = self.rows.len();
        if i == MAX_ROWS
            || row.slot_id >= self.slots
            || self.generations[row.slot_id] != row.slot_generation
            || !(row.proposal_prob > 0.0 && row.proposal_prob <= 1.0)
            || self
                .rows
                .iter()
                .any(|r| r.slot_id == row.slot_id && r.state_destination == row.state_destination)
        {
            return None;
        }
        let depth = match row.parent_row {
            None => 0,
            Some(p) => self.resolve(p, row.slot_id, row.slot_generation)?.depth + 1,
        };
        if row.depth != depth {
            return None;
        }
        self.rows.push(row);
        Some(i)
    }
    /// Includes self. Bit j%64 of word j/64 permits attention to row j.
    pub fn ancestor_mask(&self, index: usize) -> Option<[u64; MAX_ROWS / 64]> {
        let mut mask = [0; MAX_ROWS / 64];
        let mut cursor = Some(index);
        while let Some(i) = cursor {
            cursor = self.rows.get(i)?.parent_row;
            mask[i / 64] |= 1 << (i % 64);
        }
        Some(mask)
    }
    /// Only reuse state *after* the verifier has independently sampled the residual.
    pub fn residual_sibling(
        &mut self,
        rejected: usize,
        slot: usize,
        generation: u64,
        verified_token: u32,
    ) -> Option<usize> {
        let row = self.resolve(rejected, slot, generation)?;
        if verified_token == row.token_id {
            return None;
        }
        let parent = row.parent_row;
        self.reuse.residuals = self.reuse.residuals.saturating_add(1);
        let hit = self.rows.iter().position(|r| {
            r.slot_id == slot && r.parent_row == parent && r.token_id == verified_token
        })?;
        self.reuse.sibling_hits = self.reuse.sibling_hits.saturating_add(1);
        Some(hit)
    }
}

#[derive(Clone, Copy)]
pub struct SlotHistogram<'a> {
    pub rows: usize,
    pub counts: &'a [u32],
}
/// Returns slot IDs grouped by pass. Greedily maximize summed pairwise
/// histogram intersection with already packed slots, breaking ties by ID.
pub fn group_cohorts(
    slots: &[SlotHistogram<'_>],
    max_batch_rows: usize,
) -> Option<Vec<Vec<usize>>> {
    if !(1..=SLOTS).contains(&slots.len())
        || slots.iter().any(|s| {
            s.counts.len() != slots[0].counts.len()
                || !(1..=max_batch_rows.min(MAX_ROWS)).contains(&s.rows)
        })
    {
        return None;
    }
    let mut pending: Vec<_> = (0..slots.len()).collect();
    let mut passes = Vec::new();
    while !pending.is_empty() {
        let mut pass: Vec<usize> = Vec::new();
        let mut left = max_batch_rows.min(MAX_ROWS);
        while let Some((at, _)) = pending
            .iter()
            .enumerate()
            .filter(|(_, i)| slots[**i].rows <= left)
            .max_by_key(|(_, i)| {
                let score: u128 = pass
                    .iter()
                    .map(|&j| {
                        slots[j]
                            .counts
                            .iter()
                            .zip(slots[**i].counts)
                            .map(|(a, b)| u128::from(*a.min(b)))
                            .sum::<u128>()
                    })
                    .sum();
                (score, std::cmp::Reverse(**i))
            })
        {
            let i = pending.remove(at);
            left -= slots[i].rows;
            pass.push(i);
        }
        passes.push(pass);
    }
    Some(passes)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(i: usize, slot: usize, parent_row: Option<usize>, depth: usize) -> VerifyRow {
        VerifyRow {
            slot_id: slot,
            slot_generation: 7,
            parent_row,
            depth,
            token_id: i as u32,
            proposal_prob: 0.5,
            source: if slot == 0 {
                DraftSource::Sam
            } else {
                DraftSource::Eagle3
            },
            state_destination: i,
        }
    }
    #[test]
    fn mixed() {
        let mut f = VerifyForest::new(&[7, 7]).unwrap();
        for (i, (slot, p, d, bits)) in [
            (0, None, 0, 1),
            (1, None, 0, 2),
            (0, Some(0), 1, 5),
            (0, Some(0), 1, 9),
            (1, Some(1), 1, 18),
            (0, Some(2), 2, 37),
            (0, Some(2), 2, 69),
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(f.push(row(i, slot, p, d)), Some(i));
            assert_eq!(f.ancestor_mask(i).unwrap()[0], bits);
        }
        assert_eq!(f.residual_sibling(2, 0, 7, 3), Some(3));
        assert_eq!(f.residual_sibling(2, 0, 7, 4), None);
        assert_eq!(
            f.reuse(),
            &Reuse {
                residuals: 2,
                sibling_hits: 1
            }
        );
        assert!(f.resolve(0, 0, 8).is_none());
        assert!(f
            .push(VerifyRow {
                slot_generation: 8,
                ..row(7, 0, None, 0)
            })
            .is_none());
        assert!(f.push(row(7, 0, Some(1), 1)).is_none());
        assert!(f.push(row(7, 0, Some(7), 1)).is_none());
    }
    #[test]
    fn chain() {
        let mut f = VerifyForest::new(&[7]).unwrap();
        for i in 0..MAX_ROWS {
            assert_eq!(f.push(row(i, 0, i.checked_sub(1), i)), Some(i));
        }
        assert_eq!(f.ancestor_mask(MAX_ROWS - 1), Some([u64::MAX; 16]));
        assert!(f.push(row(MAX_ROWS, 0, None, 0)).is_none());
    }
    #[test]
    fn slot_destination_and_probability_bounds() {
        assert!(VerifyForest::new(&[]).is_none());
        assert!(VerifyForest::new(&[7; SLOTS + 1]).is_none());
        let mut f = VerifyForest::new(&[7; SLOTS]).unwrap();
        assert!(f.push(row(0, SLOTS, None, 0)).is_none());
        for proposal_prob in [
            -1.0,
            -0.0,
            0.0,
            1.1,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ] {
            assert!(f
                .push(VerifyRow {
                    proposal_prob,
                    ..row(0, 0, None, 0)
                })
                .is_none());
        }
        assert_eq!(
            f.push(VerifyRow {
                proposal_prob: 1.0,
                ..row(0, 0, None, 0)
            }),
            Some(0)
        );
        assert!(f
            .push(VerifyRow {
                state_destination: 0,
                ..row(1, 0, Some(0), 1)
            })
            .is_none());
        assert_eq!(
            f.push(VerifyRow {
                state_destination: 0,
                ..row(1, SLOTS - 1, None, 0)
            }),
            Some(1)
        );
    }

    #[test]
    fn residual_cannot_use_rejected_token_or_cross_slots() {
        let mut f = VerifyForest::new(&[7, 7]).unwrap();
        assert_eq!(f.push(row(0, 0, None, 0)), Some(0));
        assert_eq!(f.push(row(1, 1, None, 0)), Some(1));
        assert_eq!(
            f.push(VerifyRow {
                token_id: 0,
                ..row(2, 0, None, 0)
            }),
            Some(2)
        );
        assert_eq!(f.residual_sibling(0, 0, 7, 0), None);
        assert_eq!(f.residual_sibling(0, 1, 7, 1), None);
        assert_eq!(f.reuse(), &Reuse::default());
        assert_eq!(f.residual_sibling(0, 0, 7, 1), None);
        assert_eq!(
            f.reuse(),
            &Reuse {
                residuals: 1,
                sibling_hits: 0
            }
        );
    }
    #[test]
    fn masks_match_inherited_visibility_for_every_batch_size() {
        let mut seed = 12345usize;
        for slots in 1..=SLOTS {
            let mut forest = VerifyForest::new(&[7; SLOTS][..slots]).unwrap();
            let mut masks = Vec::new();
            for i in 0..256 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let slot = i % slots;
                let parent = (i >= slots).then(|| (seed % (i / slots)) * slots + slot);
                let depth = parent.map_or(0, |p| forest.rows()[p].depth + 1);
                let mut expected = parent.map_or([0u64; MAX_ROWS / 64], |p| masks[p]);
                expected[i / 64] |= 1 << (i % 64);
                masks.push(expected);
                assert_eq!(forest.push(row(i, slot, parent, depth)), Some(i));
                assert_eq!(forest.ancestor_mask(i), Some(expected));
            }
        }
    }

    #[test]
    fn overlap() {
        let h = [[9, 0], [0, 8], [8, 0], [0, 7]];
        let slots = h.each_ref().map(|counts| SlotHistogram { rows: 2, counts });
        let grouped = group_cohorts(&slots, 4).unwrap();
        let shared = |passes: &[Vec<usize>]| {
            passes
                .iter()
                .map(|pass| {
                    h[pass[0]]
                        .iter()
                        .zip(h[pass[1]])
                        .map(|(&a, b)| a.min(b))
                        .sum::<u32>()
                })
                .sum::<u32>()
        };
        assert_eq!(shared(&[vec![0, 1], vec![2, 3]]), 0);
        assert_eq!(shared(&grouped), 15);
        assert!(group_cohorts(&slots, 1).is_none());
    }

    #[test]
    fn cohort_bounds() {
        let one = SlotHistogram {
            rows: 1,
            counts: &[0],
        };
        assert!(group_cohorts(&[], 1).is_none());
        assert!(group_cohorts(&[one; SLOTS + 1], 1).is_none());
        assert!(group_cohorts(&[one], 0).is_none());
        assert!(group_cohorts(&[SlotHistogram { rows: 0, ..one }], 1).is_none());
        assert!(group_cohorts(
            &[
                one,
                SlotHistogram {
                    counts: &[0, 1],
                    ..one
                }
            ],
            2
        )
        .is_none());
        let full = SlotHistogram {
            rows: MAX_ROWS,
            ..one
        };
        assert_eq!(
            group_cohorts(&[full, one], usize::MAX),
            Some(vec![vec![0], vec![1]])
        );
        assert!(group_cohorts(
            &[SlotHistogram {
                rows: MAX_ROWS + 1,
                ..one
            }],
            usize::MAX
        )
        .is_none());
    }
}
