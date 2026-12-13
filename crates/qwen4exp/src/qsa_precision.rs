//! Opt-in, whole-prefix binary16 refinement. No stripe-local thresholds,
//! persistent scores, page handles or extra resident copy of the plain keys.
use super::*;
use qsa_exact_prune::{Envelope, ExactPrefix, BLOCK, MAX_BLOCKS};
use std::sync::{Arc, Weak};

pub(super) enum Keys<'a> {
    Plain(std::borrow::Cow<'a, [PoolKey]>),
    Split(Arc<Vec<SplitKey>>),
}

impl Keys<'_> {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Plain(rows) => rows.len(),
            Self::Split(rows) => rows.len(),
        }
    }
}

// Each plane occupies two disjoint 64-byte lines, including row zero.
#[repr(C, align(64))]
pub(super) struct SplitKey {
    high: [u8; D],
    low: [u8; D],
}

impl SplitKey {
    fn new(row: &PoolKey) -> Self {
        Self {
            high: row.map(|x| (x >> 8) as u8),
            low: row.map(|x| x as u8),
        }
    }

    fn join(high: &[u8; D], low: &[u8; D]) -> PoolKey {
        std::array::from_fn(|i| u16::from_be_bytes([high[i], low[i]]))
    }
}

impl ExactPrefix<'static> {
    /// Stream immutable, fully visible four-token pools into a new snapshot.
    /// Build again on rewrite, fork boundary or epoch change. Growing or
    /// partially visible pools belong in Branch::suffix. Only use when the
    /// original layout can be retired. Construction stages at most one block.
    pub fn from_completed(
        mut keys: impl ExactSizeIterator<Item = PoolKey>,
    ) -> Result<Self, ScanError> {
        if std::env::var("OXE_QSA_PROGRESSIVE").as_deref() == Ok("1") {
            return Self::progressive(keys);
        }
        let count = keys.len();
        if count > BLOCK * MAX_BLOCKS {
            return Err(ScanError::PoolCount);
        }
        let mut rows = Vec::new();
        rows.try_reserve_exact(count)
            .map_err(|_| ScanError::Allocation)?;
        for _ in 0..count {
            rows.push(keys.next().ok_or(ScanError::PoolCount)?);
        }
        if keys.next().is_some() {
            return Err(ScanError::PoolCount);
        }
        Ok(Self {
            blocks: rows.chunks(BLOCK).map(Envelope::build).collect(),
            keys: Keys::Plain(rows.into()),
        })
    }

    fn progressive(mut keys: impl ExactSizeIterator<Item = PoolKey>) -> Result<Self, ScanError> {
        let count = keys.len();
        if count > BLOCK * MAX_BLOCKS {
            return Err(ScanError::PoolCount);
        }
        let mut rows = Vec::new();
        rows.try_reserve_exact(count)
            .map_err(|_| ScanError::Allocation)?;
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(count.div_ceil(BLOCK))
            .map_err(|_| ScanError::Allocation)?;
        let mut tile = Vec::with_capacity(BLOCK);
        while rows.len() < count {
            tile.clear();
            for _ in 0..BLOCK.min(count - rows.len()) {
                let key = keys.next().ok_or(ScanError::PoolCount)?;
                if key.iter().any(|x| x & 0x7fff >= 0x7c00) {
                    return Err(ScanError::NonFiniteKey);
                }
                tile.push(key);
            }
            blocks.push(Envelope::build(&tile));
            rows.extend(tile.iter().map(SplitKey::new));
        }
        if keys.next().is_some() {
            return Err(ScanError::PoolCount);
        }
        Ok(Self {
            keys: Keys::Split(Arc::new(rows)),
            blocks,
        })
    }
}

/// Logical shared-prefix reads, excluding suffixes, queries and scratch.
/// Directory counts one pass over the envelope payload. Hardware cache
/// misses, prefetch and any compiler spills require separate measurement.
#[derive(Default, Clone, Copy, Debug)]
pub struct Reads {
    pub directory_bytes: u64,
    pub seeds: u64,
    pub high_rows: u64,
    pub low_rows: u64,
    pub probed: u64,
    pub survivors: u64,
    pub bypassed: u64,
}

#[derive(Default)]
pub(super) struct Refinement {
    snapshot: Weak<Vec<SplitKey>>,
    seeds: Vec<u32>,
    reads: Reads,
}

impl Refinement {
    // Invalidate before validation. Failed scans never publish a seed source.
    pub(super) fn reset(&mut self, keys: &Keys, previous: &[Lane]) {
        let last = std::mem::take(&mut self.snapshot);
        self.reads = Reads::default();
        self.seeds.clear();
        if let Keys::Split(rows) = keys {
            if !last.ptr_eq(&Arc::downgrade(rows)) {
                return;
            }
            // IDs are hints only. Re-score their union for every current
            // lane and skip each exactly once in the ordinary block walk.
            for lane in previous {
                self.seeds.extend(
                    lane.best
                        .iter()
                        .map(|p| p.id)
                        .filter(|&id| (id as usize) < rows.len()),
                );
            }
            self.seeds.sort_unstable();
            self.seeds.dedup();
        }
    }
    pub(super) fn finish(&mut self, keys: &Keys) {
        if let Keys::Split(rows) = keys {
            self.snapshot = Arc::downgrade(rows);
        }
    }
}

// Binary16 is sign-magnitude. A finite high byte has magnitude <= 0x7b,
// so appending 0xff cannot exceed 0x7bff. Maximize magnitude for matching
// signs, minimize otherwise. Signed zero queries permit either endpoint.
fn endpoints(high: &[u8; D], tile: &mut [Row]) {
    let lo = high.map(|h| u16::from_be_bytes([h, if h >= 128 { 255 } else { 0 }]));
    let hi = lo.map(|x| x ^ 255);
    widen(&[lo, hi], &mut tile[..2]);
}

fn upper(tile: &[Row], query: &Heads) -> f32 {
    // Use exactly the backend's rounded operations. Monotonicity applies
    // to each multiply/add or fused chain and to the final positive fold.
    let corners: Heads = std::array::from_fn(|h| {
        std::array::from_fn(|i| {
            if query[h][i] < 0. {
                tile[0][i]
            } else {
                tile[1][i]
            }
        })
    });
    score_heads(corners.each_ref(), query)
}

impl QsaSharedIndexScan {
    pub fn refinement_reads(&self) -> Reads {
        self.refinement.reads
    }

    pub(super) fn exhaustive(&mut self, keys: &Keys, traffic: &mut Traffic) {
        match keys {
            Keys::Plain(rows) => self.stream(rows, 0, 0..self.lanes.len(), traffic),
            Keys::Split(rows) => {
                self.refinement.reads.bypassed = rows.len() as u64;
                for (id, row) in rows.iter().enumerate() {
                    self.exact_row(id, &row.high, &row.low, traffic);
                }
            }
        }
    }

    fn exact_row(&mut self, id: usize, high: &[u8; D], low: &[u8; D], traffic: &mut Traffic) {
        self.refinement.reads.high_rows += 1;
        self.refinement.reads.low_rows += 1;
        self.stream(
            &[SplitKey::join(high, low)],
            id,
            0..self.lanes.len(),
            traffic,
        );
    }

    pub(super) fn seed(&mut self, rows: &[SplitKey], traffic: &mut Traffic, blocks: usize) {
        self.refinement.reads.directory_bytes = (blocks * size_of::<Envelope>()) as u64;
        self.refinement.reads.seeds = self.refinement.seeds.len() as u64;
        for i in 0..self.refinement.seeds.len() {
            let id = self.refinement.seeds[i] as usize;
            let row = &rows[id];
            self.exact_row(id, &row.high, &row.low, traffic);
        }
        for lane in &mut self.lanes {
            lane.reduce();
        }
    }

    pub(super) fn refine(&mut self, rows: &[SplitKey], base: usize, traffic: &mut Traffic) {
        let reads = self.refinement.reads;
        // Stop corner work after four blocks of evidence at >=60% union.
        // Keep the ordinary extrema gate and certification at block ends.
        let bypass = (reads.probed >= (4 * BLOCK) as u64
            && reads.survivors * 5 >= reads.probed * 3)
            || self.lanes.iter().any(|l| l.tau == f32::NEG_INFINITY);
        let mut next = self
            .refinement
            .seeds
            .partition_point(|&id| (id as usize) < base);
        for (offset, row) in rows.iter().enumerate() {
            let id = base + offset;
            if self.refinement.seeds.get(next).copied() == Some(id as u32) {
                next += 1;
                continue;
            }
            let high = row.high;
            if bypass {
                self.refinement.reads.bypassed += 1;
            } else {
                endpoints(&high, &mut self.tile);
                self.refinement.reads.probed += 1;
                if self
                    .lanes
                    .iter()
                    .all(|l| upper(&self.tile, &l.query) < l.tau)
                {
                    self.refinement.reads.high_rows += 1;
                    traffic.shared_bytes += D as u64;
                    traffic.independent_bytes += (D * self.lanes.len()) as u64;
                    continue;
                }
                self.refinement.reads.survivors += 1;
            }
            self.exact_row(id, &high, &row.low, traffic);
        }
        for lane in &mut self.lanes {
            lane.reduce();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_releases_and_epoch_changes() {
        let mut rows: Vec<PoolKey> = (0..2049)
            .map(|i| std::array::from_fn(|j| if (i + j) % 2 == 0 { 0x3c00 } else { 0xbc00 }))
            .collect();
        rows[2048] = [0x4400; D];
        let mut scan = QsaSharedIndexScan::default();
        let mut exhaustive = QsaSharedIndexScan::default();
        let mut control = QsaSharedIndexScan::default();
        for turn in 0..3 {
            // Rewriting one row or moving the fork must invalidate hints
            // even if the next allocation happens to reuse the same address.
            rows[turn] = [0x4200; D];
            let shared = &rows[..rows.len() - turn];
            let prefix = ExactPrefix::progressive(shared.iter().copied()).unwrap();
            let plain = ExactPrefix::new(shared).unwrap();
            let suffix = [rows[0], [0x4800; D]];
            for (step, x) in [1., -1., -0., 1., f32::INFINITY].into_iter().enumerate() {
                let query = [[x; D]; HEADS];
                let branches = [Branch {
                    query: Query::F32(&query),
                    suffix: &suffix,
                    top_k: 17,
                }; 3];
                exhaustive.scan(shared, &branches).unwrap();
                plain.scan(&mut control, &branches).unwrap();
                let mut published = 0;
                let traffic = prefix
                    .scan_releasing(&mut scan, &branches, &mut |b, winners| {
                        published += 1;
                        for winner in winners {
                            let expected = exhaustive
                                .selected(b)
                                .unwrap()
                                .iter()
                                .find(|p| p.id == winner.id)
                                .unwrap();
                            assert_eq!(expected.score.to_bits(), winner.score.to_bits());
                        }
                    })
                    .unwrap();
                let reads = scan.refinement_reads();
                assert_eq!(
                    traffic.shared_bytes,
                    (reads.high_rows + reads.low_rows) * 128 + 3 * 2 * 256
                );
                assert!(reads.high_rows <= shared.len() as u64);
                if step == 0 || step == 3 || !x.is_finite() {
                    assert_eq!(reads.seeds, 0);
                } else {
                    assert!(reads.seeds > 0);
                }
                if !x.is_finite() {
                    assert_eq!(published, 0);
                    assert_eq!(reads.bypassed, shared.len() as u64);
                } else {
                    assert!(published > 0);
                }
                if step == 2 {
                    assert!(reads.bypassed > 0 && reads.survivors == reads.probed);
                }
                for b in 0..3 {
                    let bits = |s: &QsaSharedIndexScan| {
                        s.selected(b)
                            .unwrap()
                            .iter()
                            .map(|p| (p.id, p.score.to_bits()))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(bits(&scan), bits(&exhaustive));
                    assert_eq!(bits(&scan), bits(&control));
                }
                if step == 2 {
                    assert_eq!(prefix.scan(&mut scan, &[]), Err(ScanError::BranchCount));
                }
            }
        }
    }

    #[test]
    fn every_encoding() {
        assert_eq!(size_of::<SplitKey>(), 256);
        assert_eq!(align_of::<SplitKey>(), 64);
        assert_eq!(std::mem::offset_of!(SplitKey, low), 128);
        for first in (0..65536).step_by(D) {
            let row = std::array::from_fn(|i| (first + i) as u16);
            let result = ExactPrefix::progressive([row].into_iter());
            // Every batch is wholly finite or wholly nonfinite.
            if row[0] & 0x7fff >= 0x7c00 {
                assert!(matches!(result, Err(ScanError::NonFiniteKey)));
                continue;
            }
            let Keys::Split(keys) = result.unwrap().keys else {
                unreachable!()
            };
            let split = &keys[0];
            assert_eq!(SplitKey::join(&split.high, &split.low), row);
            let mut ends = [[0.; D]; 2];
            endpoints(&split.high, &mut ends);
            let mut mid = [[0.; D]];
            widen(&[row], &mut mid);
            for i in 0..D {
                assert!(ends[0][i] <= mid[0][i] && mid[0][i] <= ends[1][i]);
                assert!(ends[0][i].is_finite() && ends[1][i].is_finite());
            }
            for sign in [-1., 1.] {
                let q: Heads = std::array::from_fn(|h| {
                    std::array::from_fn(|i| {
                        sign * [0., -0., 1., -1., f32::from_bits(227 << 23)][(h + i) % 5]
                    })
                });
                assert!(upper(&ends, &q) >= score_heads([&mid[0]; 4], &q));
            }
        }
        assert!(matches!(
            ExactPrefix::progressive(std::iter::repeat_n([0; D], BLOCK * MAX_BLOCKS + 1)),
            Err(ScanError::PoolCount)
        ));
    }
}
