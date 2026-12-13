//! Request-local corrections learned only from committed strict target rows.
//! One ledger per strict request, after prefill. No KV, RNG or target reads.
//! The T5-B selector prices the resulting History edges like any other arm.
use super::proposal_spans::{Binding, Source, Trie, MAX_ROWS};

pub type Routes = [[u8; 8]; 4];
type Suffix = [u32; 3];
const BUCKETS: usize = 64;
const WAYS: usize = 64;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Record {
    hash: u64,
    routes: Routes,
    tokens: [u32; MAX_ROWS],
    failed: u32,
    suffix: Suffix,
    end: u32,
    len: u8,
}
const _: () = assert!(std::mem::size_of::<Record>() == 128);

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Suffix,
    Routes,
    Both,
}

fn valid(routes: &Routes) -> bool {
    routes
        .iter()
        .all(|row| row.iter().enumerate().all(|(i, x)| !row[..i].contains(x)))
}

// Set overlap tolerates nearly tied experts changing rank. Give the first
// router the largest weight. Positional agreement breaks equal scores.
fn similarity(a: &Routes, b: &Routes) -> (usize, usize) {
    let mut score = 0;
    let mut ordered = 0;
    for (layer, (x, y)) in a.iter().zip(b).enumerate() {
        for (slot, id) in x.iter().enumerate() {
            score += (4 - layer) * usize::from(y.contains(id));
            ordered += usize::from(y[slot] == *id);
        }
    }
    (score, ordered)
}

pub struct Repair {
    binding: Binding,
    mode: Mode,
    records: Vec<Record>,
    next: [u8; BUCKETS],
    pending: Option<Record>,
    frontier: Option<Routes>,
    end: Option<u32>,
    pub hits: u64,
    pub probes: u64,
    pub learned: u64,
}

impl Repair {
    pub fn new(binding: Binding, mode: Mode, available: usize) -> Option<Self> {
        let count = BUCKETS * WAYS;
        if available < count * std::mem::size_of::<Record>() + std::mem::size_of::<Self>() {
            return None;
        }
        let mut records = Vec::new();
        records.try_reserve_exact(count).ok()?;
        records.resize(count, Record::default());
        Some(Self {
            binding,
            mode,
            records,
            next: [0; BUCKETS],
            pending: None,
            frontier: None,
            end: None,
            hits: 0,
            probes: 0,
            learned: 0,
        })
    }

    fn key(&self, suffix: Suffix, failed: u32) -> u64 {
        let mut hash = failed as u64;
        if self.mode != Mode::Routes {
            for id in suffix {
                hash = hash.wrapping_mul(0x9e3779b97f4a7c15) ^ u64::from(id);
            }
        }
        hash ^ (hash >> 32)
    }

    fn close(&mut self) {
        if let Some(record) = self.pending.take().filter(|r| r.len != 0) {
            let bucket = record.hash as usize % BUCKETS;
            let cursor = &mut self.next[bucket];
            self.records[bucket * WAYS + *cursor as usize] = record;
            *cursor = (*cursor + 1) % WAYS as u8;
            self.learned += 1;
        }
    }

    /// Called only for committed inputs, in path order. Delay even the first
    /// successor until it comes back as a committed input (a stop, override
    /// or cancellation may intervene). A new error closes the previous span.
    pub fn observe(
        &mut self,
        parent: Suffix,
        failed: Option<u32>,
        confirmed: u32,
        routes: Option<Routes>,
        generation: u64,
    ) {
        if self.binding.epoch != generation {
            return;
        }
        if let Some(r) = &mut self.pending {
            if r.len == 0 && r.tokens[0] != parent[2] {
                self.pending = None;
            } else {
                r.tokens[r.len as usize] = parent[2];
                r.len += 1;
                r.end = self.end.unwrap_or_default();
                if r.len as usize == MAX_ROWS {
                    self.close();
                }
            }
        }
        self.frontier = routes.filter(valid);
        let (Some(routes), Some(failed)) = (self.frontier, failed) else {
            return;
        };
        if failed == confirmed
            || failed as usize >= self.binding.vocab
            || confirmed as usize >= self.binding.vocab
        {
            return;
        }
        self.close();
        let mut r = Record {
            hash: self.key(parent, failed),
            suffix: parent,
            failed,
            routes,
            ..Record::default()
        };
        r.tokens[0] = confirmed;
        self.pending = Some(r);
    }

    pub fn propose(
        &self,
        binding: Binding,
        suffix: Suffix,
        candidate: u32,
    ) -> Option<(&[u32], f32)> {
        if self.binding != binding {
            return None;
        }
        let routes = self.frontier?;
        let hash = self.key(suffix, candidate);
        let bucket = hash as usize % BUCKETS;
        let start = bucket * WAYS;
        let mut best = None;
        let mut high = (0, 0);
        // The open span already has a committed prefix. Its speculative
        // bonus is excluded by len until it returns as an input.
        let closed = (1..=WAYS).map(|age| {
            let i = (self.next[bucket] as usize + WAYS - age) % WAYS;
            &self.records[start + i]
        });
        for r in self.pending.iter().chain(closed) {
            if r.len == 0
                || r.end > self.end.unwrap_or_default()
                || r.hash != hash
                || r.failed != candidate
                || (self.mode != Mode::Routes && suffix != r.suffix)
            {
                continue;
            }
            let score = if self.mode == Mode::Suffix {
                (80, 32)
            } else {
                similarity(&routes, &r.routes)
            };
            if score.0 >= 40 && score > high {
                best = Some((&r.tokens[..r.len as usize], score.0 as f32 / 81.0));
                high = score;
                if high == (80, 32) {
                    break;
                }
            }
        }
        best
    }

    /// Compare the signatures immediately preceding both anchors. Retain the
    /// original neural branch as an alternative if the match is ambiguous.
    pub fn augment(
        &mut self,
        c: &mut model::dflash::CandidateTree,
        history: &[u32],
        pos: usize,
        cap: usize,
    ) {
        if self.end.map(|e| e as usize) != Some(pos) || c.len < 2 || history.len() < 2 {
            return;
        }
        let suffix = [
            history[history.len() - 2],
            history[history.len() - 1],
            c.tokens[0],
        ];
        let Some((first, candidate, _)) = c.best_node_at_depth(1) else {
            return;
        };
        self.probes += 1;
        let Some((ids, confidence)) = self.propose(self.binding, suffix, candidate) else {
            return;
        };
        let mut parent = 0;
        let mut score = confidence;
        for &token in ids {
            let existing =
                (1..c.len).find(|&i| c.parents[i] == parent as i32 && c.tokens[i] == token);
            let Some(j) = existing.or_else(|| {
                if c.len < cap {
                    c.push(parent, token, score)
                } else {
                    None
                }
            }) else {
                break;
            };
            c.raw_survivals[j] = c.raw_survivals[j].max(score);
            parent = j;
            score *= 0.94;
        }
        if parent != 0 {
            self.hits += 1;
            if confidence >= 0.95 {
                // Attenuate the entire competing subtree to preserve monotonicity.
                let mut rejected = [false; model::dflash::TREE_DP_MAX_CAND];
                for i in first..c.len {
                    if i == first || rejected[c.parents[i] as usize] {
                        rejected[i] = true;
                        c.raw_survivals[i] *= 0.05;
                    }
                }
            }
        }
    }

    /// At the merge point the new root has no routes yet. Use the most
    /// recent committed parent, never an unverified sibling or second pass.
    pub fn graft(&mut self, trie: &mut Trie, candidate: u32, pos: usize, sampled: bool) {
        if sampled || trie.binding != self.binding || self.end.map(|e| e as usize) != Some(pos) {
            return;
        }
        self.probes += 1;
        if let Some((ids, confidence)) = self.propose(trie.binding, trie.nodes[0].suffix, candidate)
        {
            if trie.chain(trie.binding, Source::History, ids, confidence) > 0 {
                self.hits += 1;
            }
        }
    }

    /// Discard scratch for every unselected lane. The ledger dies with the
    /// extent request (including rewind). Position gaps invalidate all state.
    #[allow(clippy::too_many_arguments)]
    pub fn record_commit(
        &mut self,
        pos: usize,
        history: &[u32],
        tokens: &[i32],
        parents: &[i32],
        path: &[i32],
        chosen: &[u32],
        routes: &[Option<Routes>; MAX_ROWS],
    ) {
        let valid_path = !path.is_empty()
            && path.len() <= MAX_ROWS
            && path.len() == chosen.len()
            && tokens.len() == parents.len()
            && tokens.len() <= MAX_ROWS
            && pos
                .checked_add(path.len())
                .is_some_and(|n| u32::try_from(n).is_ok())
            && path.iter().enumerate().all(|(i, &lane)| {
                let j = lane as usize;
                j < tokens.len()
                    && (tokens[j] as usize) < self.binding.vocab
                    && (if i == 0 {
                        j == 0 && parents[j] == -1
                    } else {
                        lane > path[i - 1]
                            && parents[j] == path[i - 1]
                            && tokens[j] as u32 == chosen[i - 1]
                    })
            });
        if !valid_path || self.end.is_some_and(|n| n as usize != pos) {
            self.records.fill(Record::default());
            self.pending = None;
            self.frontier = None;
            self.end = None;
            if !valid_path {
                return;
            }
        }
        let mut suffix = [u32::MAX; 3];
        for &id in &history[history.len().saturating_sub(2)..] {
            suffix = [suffix[1], suffix[2], id];
        }
        for (i, (&lane, &winner)) in path.iter().zip(chosen).enumerate() {
            let index = lane as usize;
            suffix = [suffix[1], suffix[2], tokens[index] as u32];
            self.end = u32::try_from(pos + i + 1).ok();
            let first = parents
                .iter()
                .position(|&p| p == lane)
                .map(|j| tokens[j] as u32);
            // At draft time the anchor has not run yet. Learn against
            // the same predecessor that a future lookup can see.
            self.observe(suffix, first, winner, self.frontier, self.binding.epoch);
            self.frontier = routes[index].filter(valid);
        }
    }
}

#[cfg(test)]
#[path = "route_repair_tests.rs"]
mod tests;
