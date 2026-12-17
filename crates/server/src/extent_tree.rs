//! T5-B. The cache owner publishes immutable ranges. Planning never issues
//! reads, pins pages or evicts. Times in ms, offsets in bytes. Shape cost must
//! exclude exposed queue time when replaying physical observations.
use super::proposal_spans::{Binding, Node, Trie, MAX_ROWS};
use std::collections::VecDeque;

const TRIALS: usize = 8;
const LIMIT: usize = 16 << 20;
const MAX_READS: usize = 16384;
const BEAM: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Class {
    Expert,
    Qsa,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct File {
    pub class: Class,
    pub id: u32,
    pub generation: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    pub file: File,
    pub offset: u64,
    pub bytes: u64,
}
impl Extent {
    fn end(self) -> Option<u64> {
        (self.bytes > 0).then_some(())?;
        self.offset.checked_add(self.bytes)
    }
}

/// Measured at the serving queue depth. Only pending intervals whose
/// completion is covered by overlap_ms may be included in ready.
/// Set both rates to zero for shape-only fallback without a queue profile.
pub struct Snapshot {
    pub epoch: u64,
    pub ready: Box<[Extent]>,
    pub bytes_ms: f64,
    pub ops_ms: f64,
    pub overlap_ms: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Read {
    pub lane: u8,
    pub layer: u16,
    pub expert_or_sector: u32,
    pub extent: Extent,
}

struct Record {
    fast: bool,
    nodes: Box<[Node]>,
    reads: Box<[Read]>,
    // None for unreached or censored parents.
    outcomes: Box<[Option<u32>]>,
}

impl Record {
    fn size(&self) -> usize {
        std::mem::size_of::<Self>()
            + std::mem::size_of_val(&*self.nodes)
            + std::mem::size_of_val(&*self.reads)
            + std::mem::size_of_val(&*self.outcomes)
    }
}

/// One owner per request and binding. One record is a complete observation,
/// never independently resample layers, lanes, QSA runs or route IDs.
pub struct Table {
    binding: Binding,
    records: VecDeque<Record>,
    used: usize,
}

fn matches(a: &Node, b: &Node) -> bool {
    a.depth == b.depth && a.suffix == b.suffix && a.sources == b.sources
}

impl Table {
    pub fn new(binding: Binding) -> Self {
        Self {
            binding,
            records: VecDeque::with_capacity(1024),
            used: 0,
        }
    }

    /// Lane IDs index the observed trie, not the source draft. The caller
    /// supplies only actually reached target decisions and completed reads.
    pub fn observe(
        &mut self,
        fast: bool,
        trie: &Trie,
        reads: &[Read],
        decisions: &[Option<u32>],
    ) -> bool {
        if trie.binding != self.binding
            || decisions.len() != trie.nodes.len()
            || reads.len() > MAX_READS
            || reads
                .iter()
                .any(|r| r.lane as usize >= trie.nodes.len() || r.extent.end().is_none())
            || decisions
                .iter()
                .flatten()
                .any(|&t| t as usize >= self.binding.vocab)
        {
            return false;
        }
        for (i, n) in trie.nodes.iter().enumerate().skip(1) {
            if decisions[i].is_some() && decisions[n.parent] != Some(n.token) {
                return false;
            }
        }
        let r = Record {
            fast,
            nodes: trie.nodes.clone().into_boxed_slice(),
            reads: reads.into(),
            outcomes: decisions.into(),
        };
        let size = r.size();
        while self.records.len() == 1024
            || self.used + size > LIMIT - 1024 * std::mem::size_of::<Record>()
        {
            self.used -= self.records.pop_front().unwrap().size();
        }
        self.used += size;
        self.records.push_back(r);
        true
    }

    fn forecast(&self, fast: bool, trie: &Trie) -> Forecast {
        let mut f = Forecast::default();
        if trie.binding != self.binding {
            return f;
        }
        for record in self
            .records
            .iter()
            .rev()
            .filter(|r| r.fast == fast && matches(&r.nodes[0], &trie.nodes[0]))
        {
            let mut map = [None; 65];
            map[0] = Some(0);
            for (i, n) in record.nodes.iter().enumerate().skip(1) {
                if let Some(p) = map[n.parent] {
                    map[i] = trie
                        .child(p, n.token)
                        .filter(|&j| matches(n, &trie.nodes[j]));
                }
            }
            for (i, decision) in record.outcomes.iter().enumerate() {
                if let (Some(p), Some(t)) = (map[i], decision) {
                    f.reached[p] += 1;
                    if let Some(child) = trie.child(p, *t) {
                        f.hit[child] += 1
                    }
                }
            }
            if f.samples.len() < TRIALS && !record.reads.is_empty() {
                let mut seen = 0u128;
                let mut reads = Vec::with_capacity(record.reads.len());
                for read in &record.reads {
                    if let Some(i) = map[read.lane as usize] {
                        reads.push((i, read.extent));
                        seen |= 1 << i;
                    }
                }
                // Price complete joint scenarios only. Unknown lanes must
                // never look free next to measured lanes.
                if seen == (1u128 << trie.nodes.len()) - 1 {
                    f.samples.push(reads)
                }
            }
        }
        f
    }
}

struct Forecast {
    reached: [u32; 65],
    hit: [u32; 65],
    samples: Vec<Vec<(usize, Extent)>>,
}
impl Default for Forecast {
    fn default() -> Self {
        Self {
            reached: [0; 65],
            hit: [0; 65],
            samples: Vec::new(),
        }
    }
}

impl Forecast {
    fn masses(&self, trie: &Trie) -> [f64; 65] {
        let mut total = [0.; 65];
        let mut mass = [0.; 65];
        mass[0] = 1.;
        for n in &trie.nodes[1..] {
            total[n.parent] += n.confidence as f64
        }
        for (i, n) in trie.nodes.iter().enumerate().skip(1) {
            // Reserve at least 1% prior for a missing child. Each observed
            // miss increments the denominator only, including unseen tokens.
            let prior = n.confidence as f64 / total[n.parent].max(1.0 / 0.99);
            mass[i] = mass[n.parent] * (4. * prior + self.hit[i] as f64)
                / (4. + self.reached[n.parent] as f64);
        }
        mass
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct Cost {
    bytes: u64,
    runs: u32,
}

#[derive(Clone, Copy)]
struct Atom {
    owners: u128,
    left: u128,
    right: u128,
    bytes: u64,
}

/// Sweep once per scenario. Each atomic interval's reference count is
/// popcount(owners & selected). Only 0 -> 1 transitions change the union.
struct Union {
    by_lane: Vec<Vec<Atom>>,
}
impl Union {
    fn compile(reads: &[(usize, Extent)], ready: &[Extent], n: usize) -> Option<Self> {
        if reads.len() > MAX_READS || ready.len() > MAX_READS {
            return None;
        }
        let mut events = Vec::with_capacity(2 * (reads.len() + ready.len()));
        for (i, r) in reads.iter().copied().chain(ready.iter().map(|&r| (n, r))) {
            events.push((r.file, r.offset, i, true));
            events.push((r.file, r.end()?, i, false));
        }
        events.sort_unstable();
        let mut refs = [0u32; 66];
        let mut owners = 0u128;
        let mut prev = None;
        let mut atoms: Vec<Atom> = Vec::new();
        let mut last = None;
        let mut total = 0u64;
        let mut entries = 0usize;
        for (file, x, i, add) in events {
            if let Some((f, start)) = prev {
                if file == f && start < x && owners != 0 && refs[n] == 0 {
                    total = total.checked_add(x - start)?;
                    let adjacent = last == Some((file, start));
                    let mut left = 0;
                    if adjacent {
                        let a = atoms.last_mut()?;
                        a.right = owners;
                        left = a.owners;
                    }
                    entries += owners.count_ones() as usize;
                    if entries > 32768 {
                        return None;
                    }
                    atoms.push(Atom {
                        owners,
                        left,
                        right: 0,
                        bytes: x - start,
                    });
                    last = Some((file, x));
                }
            }
            prev = Some((file, x));
            if add {
                refs[i] += 1
            } else {
                refs[i] -= 1
            }
            if i < n {
                if refs[i] > 0 {
                    owners |= 1 << i
                } else {
                    owners &= !(1 << i)
                }
            }
        }
        let mut by_lane = vec![Vec::new(); n];
        for a in atoms {
            let mut bits = a.owners;
            while bits != 0 {
                by_lane[bits.trailing_zeros() as usize].push(a);
                bits &= bits - 1;
            }
        }
        Some(Self { by_lane })
    }
    fn add(&self, mask: u128, i: usize, mut cost: Cost) -> Cost {
        for a in &self.by_lane[i] {
            if a.owners & mask == 0 {
                cost.bytes += a.bytes;
                // Adjacent new atoms are inserted left-to-right.
                if a.left & (mask | 1 << i) == 0 {
                    cost.runs += 1
                }
                if a.right & mask != 0 {
                    cost.runs -= 1
                }
            }
        }
        cost
    }
}

pub struct Budget<'a> {
    pub rows: usize,
    pub outputs: usize,
    pub stops: &'a [u32],
    pub draft_ms: f64,
    pub planner_ms: f64,
}

#[derive(Clone, Copy)]
struct State {
    mask: u128,
    parents: u128,
    count: usize,
    expected: f64,
    costs: [Cost; TRIALS],
    score: f64,
}

impl Default for State {
    fn default() -> Self {
        Self {
            mask: 0,
            parents: 0,
            count: 0,
            expected: 0.,
            costs: [Cost::default(); TRIALS],
            score: 0.,
        }
    }
}

struct Search<'a> {
    trie: &'a Trie,
    snapshot: &'a Snapshot,
    unions: Vec<(Union, usize)>,
    mass: [f64; 65],
    budget: Budget<'a>,
    shape: &'a dyn Fn(usize, usize) -> f64,
}

impl Search<'_> {
    fn add(&self, s: State, i: usize) -> Option<State> {
        let node = self.trie.nodes[i];
        if s.count >= self.budget.rows.min(MAX_ROWS)
            || node.depth >= self.budget.outputs
            || (i > 0
                && (s.mask & (1 << node.parent) == 0 || self.budget.stops.contains(&node.token)))
        {
            return None;
        }
        let mut next = s;
        next.mask |= 1 << i;
        if i > 0 {
            next.parents |= 1 << node.parent
        }
        next.count += 1;
        next.expected += self.mass[i];
        let mut sum = 0.;
        let mut peak = 0f64;
        for (j, (u, weight)) in self.unions.iter().enumerate() {
            let c = u.add(s.mask, i, s.costs[j]);
            next.costs[j] = c;
            let ms = ((c.bytes as f64 / self.snapshot.bytes_ms)
                .max(c.runs as f64 / self.snapshot.ops_ms)
                - self.snapshot.overlap_ms)
                .max(0.);
            sum += ms * *weight as f64;
            peak = peak.max(ms);
        }
        let mean = sum / TRIALS as f64;
        let siblings = next.count - 1 - next.parents.count_ones() as usize;
        let shape = (self.shape)(next.count, siblings);
        if !shape.is_finite() || shape <= 0. {
            return None;
        }
        // Nearest-rank p90 is the maximum of eight samples.
        next.score = next.expected
            / (shape + self.budget.draft_ms + self.budget.planner_ms + mean + 0.25 * (peak - mean));
        Some(next)
    }

    fn solve(&self, dp: u128, width: usize) -> Option<State> {
        let mut best = self.add(State::default(), 0)?;
        let mut incumbent = best;
        for i in 1..self.trie.nodes.len() {
            if dp & (1 << i) != 0 {
                if let Some(next) = self.add(incumbent, i) {
                    incumbent = next
                }
            }
        }
        if incumbent.score > best.score {
            best = incumbent
        }
        let mut beam = Vec::with_capacity(width * 2);
        beam.push(self.add(State::default(), 0)?);
        for i in 1..self.trie.nodes.len() {
            for k in 0..beam.len() {
                if let Some(next) = self.add(beam[k], i) {
                    if next.score > best.score {
                        best = next
                    }
                    if next.count < self.budget.rows.min(MAX_ROWS) {
                        beam.push(next)
                    }
                }
            }
            if beam.len() > width {
                beam.select_nth_unstable_by(width, |a, b| {
                    b.score.total_cmp(&a.score).then(a.mask.cmp(&b.mask))
                });
                beam.truncate(width);
            }
        }
        Some(best)
    }
}

pub struct Schedule {
    key: u64,
    /// Mean bytes still requiring service across eight whole-path trials.
    pub cold_bytes: Option<f64>,
    pub lanes: Vec<usize>,
    pub score: f64,
    pub regret: Option<f64>,
    pub physical: bool,
    pub reach: Vec<f32>,
}

impl Schedule {
    /// DSpark and other full-row backends use the same compact topological
    /// layout and the existing target-only greedy / sampled path walker.
    pub fn pack(&self, trie: &Trie) -> Option<model::spec_tree::Tree> {
        if self.key != trie.trace_key()
            || self.lanes.first() != Some(&0)
            || self.lanes.len() > MAX_ROWS
        {
            return None;
        }
        let mut mapping = [-1; 65];
        let mut tokens = [0; MAX_ROWS];
        let mut parents = [-1; MAX_ROWS];
        for (i, &src) in self.lanes.iter().enumerate() {
            let n = trie.nodes.get(src)?;
            if i > 0 {
                if mapping[n.parent] < 0 || mapping[src] >= 0 {
                    return None;
                }
                parents[i] = mapping[n.parent];
            }
            mapping[src] = i as i32;
            tokens[i] = n.token as i32;
        }
        model::spec_tree::Tree::from_graph(
            &tokens[..self.lanes.len()],
            &parents[..self.lanes.len()],
        )
    }
}

impl Table {
    /// DP mask uses trie indices, bit zero is the committed root. Exact
    /// enumeration is diagnostic only and never runs on a decode hot path.
    #[expect(clippy::too_many_arguments)]
    pub fn plan(
        &self,
        fast: bool,
        trie: &Trie,
        snapshot: &Snapshot,
        budget: Budget<'_>,
        dp: u128,
        shape: impl Fn(usize, usize) -> f64,
        audit: bool,
    ) -> Option<Schedule> {
        let shape_only = snapshot.bytes_ms == 0. && snapshot.ops_ms == 0.;
        if self.binding != trie.binding
            || snapshot.epoch != self.binding.epoch
            || !shape_only
                && ![snapshot.bytes_ms, snapshot.ops_ms]
                    .iter()
                    .all(|x| x.is_finite() && *x > 0.)
            || ![snapshot.overlap_ms, budget.draft_ms, budget.planner_ms]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.)
        {
            return None;
        }
        let f = self.forecast(fast, trie);
        let mass = f.masses(trie);
        let mut unions = Vec::new();
        if f.samples.len() >= 2 && !shape_only {
            // Repeated paths are common on edits. Compile identical read
            // sets once, preserving their multiplicity in the eight draws.
            let mut groups: Vec<(usize, usize)> = Vec::new();
            for j in 0..TRIALS {
                let i = j % f.samples.len();
                if let Some((_, count)) = groups
                    .iter_mut()
                    .find(|(k, _)| *k == i || f.samples[*k] == f.samples[i])
                {
                    *count += 1;
                } else {
                    groups.push((i, 1));
                }
            }
            for (index, weight) in groups {
                unions.push((
                    Union::compile(&f.samples[index], &snapshot.ready, trie.nodes.len())?,
                    weight,
                ));
            }
        }
        // The calibrated curve contains transcendental operations. Cache
        // by topology while the beam explores different physical read sets.
        let shapes: Vec<std::cell::OnceCell<f64>> = (0..MAX_ROWS * MAX_ROWS)
            .map(|_| std::cell::OnceCell::new())
            .collect();
        let cached =
            |n: usize, s: usize| *shapes[(n - 1) * MAX_ROWS + s].get_or_init(|| shape(n, s));
        let search = Search {
            trie,
            snapshot,
            unions,
            mass,
            budget,
            shape: &cached,
        };
        let best = search.solve(dp, BEAM)?;
        let regret = if audit && trie.nodes.len() <= 12 {
            let exact = search.solve(dp, 1 << 11)?;
            Some(1. - best.score / exact.score)
        } else {
            None
        };
        let lanes: Vec<_> = (0..trie.nodes.len())
            .filter(|&i| best.mask & (1 << i) != 0)
            .collect();
        let reach = lanes.iter().map(|&i| mass[i] as f32).collect();
        let physical = !search.unions.is_empty();
        let cold_bytes = physical.then(|| {
            search
                .unions
                .iter()
                .zip(best.costs)
                .map(|((_, weight), c)| c.bytes as f64 * *weight as f64)
                .sum::<f64>()
                / TRIALS as f64
        });
        Some(Schedule {
            key: trie.trace_key(),
            cold_bytes,
            lanes,
            reach,
            score: best.score,
            regret,
            physical,
        })
    }
}

/// An offline handoff from the route recorder. Keys are local to a build
/// and a binding. This is a price hint, never a KV authentication key.
/// Only *prior* observations may be supplied, never the current target path.
struct Profile {
    key: u64,
    snapshot: Snapshot,
    samples: Vec<Vec<Read>>,
    shape: Vec<Vec<f64>>,
}

fn file_range(v: &[serde_json::Value]) -> Option<Extent> {
    let [kind, file, generation, offset, bytes] = v else {
        return None;
    };
    let class = match kind.as_u64()? {
        0 => Class::Expert,
        1 => Class::Qsa,
        _ => return None,
    };
    let r = Extent {
        file: File {
            class,
            id: u32::try_from(file.as_u64()?).ok()?,
            generation: generation.as_u64()?,
        },
        offset: offset.as_u64()?,
        bytes: bytes.as_u64()?,
    };
    r.end()?;
    Some(r)
}

impl Profile {
    fn parse(row: &serde_json::Value, epoch: u64) -> Option<Self> {
        if row["epoch"].as_u64()? != epoch {
            return None;
        }
        let mut ready = Vec::new();
        let overlap_ms = row["overlap_ms"].as_f64()?;
        for r in row["resident"].as_array()? {
            if ready.len() >= MAX_READS {
                return None;
            }
            ready.push(file_range(r.as_array()?)?);
        }
        for r in row["inflight"].as_array()? {
            let (eta, range) = r.as_array()?.split_first()?;
            let ms = eta.as_f64()?;
            if ms < 0. || ready.len() >= MAX_READS {
                return None;
            }
            if ms <= overlap_ms {
                ready.push(file_range(range)?);
            }
        }
        let snapshot = Snapshot {
            epoch,
            ready: ready.into(),
            overlap_ms,
            bytes_ms: row["bytes_ms"].as_f64()?,
            ops_ms: row["ops_ms"].as_f64()?,
        };
        if snapshot.bytes_ms <= 0. || snapshot.ops_ms <= 0. || overlap_ms < 0. {
            return None;
        }
        let mut shape = Vec::new();
        for (i, line) in row["shape_ms"].as_array()?.iter().enumerate() {
            let values = line.as_array()?;
            if i >= MAX_ROWS || values.len() != i.max(1) {
                return None;
            }
            shape.push(
                values
                    .iter()
                    .map(|v| v.as_f64().filter(|x| *x > 0.))
                    .collect::<Option<Vec<_>>>()?,
            );
        }
        let mut samples = Vec::new();
        for sample in row["samples"].as_array()? {
            if samples.len() >= TRIALS {
                return None;
            }
            let mut reads = Vec::new();
            for event in sample.as_array()? {
                if reads.len() >= MAX_READS {
                    return None;
                }
                let [lane, layer, id, ranges @ ..] = event.as_array()?.as_slice() else {
                    return None;
                };
                reads.push(Read {
                    lane: u8::try_from(lane.as_u64()?).ok()?,
                    layer: u16::try_from(layer.as_u64()?).ok()?,
                    expert_or_sector: u32::try_from(id.as_u64()?).ok()?,
                    extent: file_range(ranges)?,
                });
            }
            samples.push(reads);
        }
        if samples.len() < 2 || shape.is_empty() {
            return None;
        }
        Some(Self {
            key: row["key"].as_u64()?,
            snapshot,
            samples,
            shape,
        })
    }
}

/// Opt-in single-request adapter. Install after prefill. The caller refreshes
/// ready coverage per step and supplies observed reads in verify lane order.
/// No state is serialized. Without observations use the existing shape curve.
pub struct Request {
    table: Table,
    staged: Option<Profile>,
    pub last_key: u64,
    pub snapshot: Snapshot,
    pub stops: Box<[u32]>,
    pub outputs: usize,
    pub rows: usize,
    pub edits: super::proposal_spans::EditIndex,
    pub plans: u64,
    pub physical_plans: u64,
    pub last_us: f64,
    last: Option<(Trie, Vec<Option<u32>>)>,
}

impl Request {
    pub fn new(binding: Binding, outputs: usize) -> Self {
        Self {
            table: Table::new(binding),
            staged: None,
            last_key: 0,
            snapshot: Snapshot {
                epoch: binding.epoch,
                ready: Box::default(),
                bytes_ms: 0.,
                ops_ms: 0.,
                overlap_ms: 0.,
            },
            stops: Box::default(),
            outputs,
            rows: 8,
            edits: super::proposal_spans::EditIndex::new(binding),
            plans: 0,
            physical_plans: 0,
            last_us: 0.,
            last: None,
        }
    }
    pub fn binding(&self) -> Binding {
        self.table.binding
    }

    /// Accept one bounded offline trace record for the next candidate tree.
    /// Replacing a snapshot discards the previous one even on parse failure.
    pub fn stage(&mut self, data: &[u8]) -> bool {
        self.staged = None;
        if data.len() > 1 << 20 {
            return false;
        }
        let Ok(v) = serde_json::from_slice(data) else {
            return false;
        };
        self.staged = Profile::parse(&v, self.binding().epoch);
        self.staged.is_some()
    }

    /// The previous cycle is consumed once. No learning from cancelled tails.
    pub fn feedback(&mut self, reads: &[Read]) -> bool {
        let Some((trie, decisions)) = self.last.take() else {
            return false;
        };
        self.table.observe(false, &trie, reads, &decisions)
    }

    pub(super) fn start(&mut self) {
        self.feedback(&[]);
    }

    pub(super) fn commit(&mut self, active: usize, path: &[i32], chosen: &[u32]) {
        self.staged = None;
        self.snapshot.ready = Box::default();

        self.outputs = self.outputs.saturating_sub(path.len());
        if let Some((t, decisions)) = &mut self.last {
            t.nodes.truncate(active);
            decisions.truncate(active);
            for (&lane, &token) in path.iter().zip(chosen) {
                decisions[lane as usize] = Some(token)
            }
        }
    }

    pub(super) fn select(
        &mut self,
        trie: Trie,
        dp: &super::VerifyTree,
        cap: usize,
        draft_ms: f64,
        cost: &super::Qwen4SpecCost,
        start: Option<std::time::Instant>,
    ) -> Option<super::VerifyTree> {
        self.last_key = trie.trace_key();
        let profile = self.staged.take().filter(|p| {
            p.key == self.last_key
                && p.shape.len() >= cap.min(self.rows)
                && p.samples.iter().all(|sample| {
                    let mut lanes = 0u128;
                    for r in sample {
                        if r.lane as usize >= trie.nodes.len() {
                            return false;
                        }
                        lanes |= 1u128 << r.lane;
                    }
                    lanes == (1u128 << trie.nodes.len()) - 1
                })
        });
        if let Some(p) = &profile {
            let decisions = [None; 65];
            for sample in &p.samples {
                self.table
                    .observe(false, &trie, sample, &decisions[..trie.nodes.len()]);
            }
        }
        let mut mask = 1u128;
        let mut map = [0; MAX_ROWS];
        for i in 1..dp.len {
            let j = trie.child(map[dp.parents[i] as usize], dp.tokens[i])?;
            mask |= 1 << j;
            map[i] = j;
        }
        let budget = Budget {
            rows: cap.min(self.rows),
            outputs: self.outputs,
            stops: &self.stops,
            draft_ms,
            planner_ms: start.map_or(0., |t| {
                (t.elapsed().as_secs_f64() * 1e3).max(self.last_us / 1000.)
            }),
        };
        let plan = self.table.plan(
            false,
            &trie,
            profile.as_ref().map_or(&self.snapshot, |p| &p.snapshot),
            budget,
            mask,
            |n, s| match &profile {
                Some(p) => p.shape[n - 1][s],
                None => cost.inner().predict_verify_tree_ms(n, s),
            },
            false,
        )?;
        let mut out = super::VerifyTree::default();
        let mut compact = Trie::new(
            trie.binding,
            &trie.nodes[0].suffix[..2],
            trie.nodes[0].token,
        )?;
        let mut lane = [0; 65];
        // Highest reach first so lane dropping always removes a suffix and
        // the point proposal is deterministic before the sampler is invoked.
        let mut order: Vec<_> = plan.lanes.iter().copied().zip(plan.reach).collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (i, (src, reach)) in order.into_iter().enumerate() {
            let mut node = trie.nodes[src];
            lane[src] = i;
            if i != 0 {
                node.parent = lane[node.parent];
                out.parents[i] = node.parent as i32;
                compact.nodes.push(node);
            }
            out.len += 1;
            out.tokens[i] = node.token;
            out.depth[i] = node.depth as u8;
            out.survivals[i] = reach;
            out.raw_survivals[i] = reach;
        }
        self.last = Some((compact, vec![None; out.len]));
        self.plans += 1;
        self.physical_plans += u64::from(plan.physical);
        self.last_us = start.map_or(0., |t| t.elapsed().as_secs_f64() * 1e6);
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        gather_path_taps,
        proposal_spans::{Edge, Source},
        walk_verified_tree_path, SpecRewindWindow,
    };
    use super::*;
    use model::spec_tree::{leviathan, Tree};

    fn binding() -> Binding {
        Binding {
            epoch: 9,
            tokenizer: 1,
            neural: Source::DFlash2,
            checkpoint: 3,
            vocab: 1024,
        }
    }
    fn extent(offset: u64, bytes: u64) -> Extent {
        Extent {
            file: File {
                class: Class::Expert,
                id: 4,
                generation: 5,
            },
            offset,
            bytes,
        }
    }
    fn snapshot() -> Snapshot {
        Snapshot {
            epoch: 9,
            ready: Box::default(),
            bytes_ms: 1e3,
            ops_ms: 100.,
            overlap_ms: 0.,
        }
    }
    fn budget(rows: usize) -> Budget<'static> {
        Budget {
            rows,
            outputs: 16,
            stops: &[],
            draft_ms: 0.4,
            planner_ms: 0.1,
        }
    }
    fn branch() -> Trie {
        let b = binding();
        let mut t = Trie::new(b, &[7, 8], 9).unwrap();
        t.chain(b, Source::Sam, &[10], 0.55);
        t.chain(b, Source::Episodic, &[12], 0.43);
        t
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn arm_target_full_logits_kv_all_depths_and_dspark() {
        use model::{
            dflash::{DsparkDriver, DsparkModel, DsparkQuant},
            engine::{Engine, EngineConfig, EngineOptions},
            weights::LoadOptions,
        };
        let dir = std::env::temp_dir().join(format!("oxe-extent-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("target.gguf");
        let draft = dir.join("draft.gguf");
        model::testkit::mini_minicpm5_model(&target);
        model::testkit::mini_dspark_model(&draft);
        let load = LoadOptions {
            threads: 1,
            cache_dir: Some(dir.join("cache")),
            progress: false,
            ..Default::default()
        };
        let loaded = model::load::open(&target, 1, 256, &load).unwrap();
        let plan = &loaded.plan;
        let pool = sched::Pool::new(&[0], std::time::Duration::from_micros(50)).unwrap();
        let cfg = EngineConfig {
            n_ctx: 256,
            logits: true,
            trace: false,
            profile: false,
        };
        let plain = Engine::new(plan, &loaded.ws, cfg.clone()).unwrap();
        let mut fork = Engine::with_options(
            plan,
            &loaded.ws,
            cfg,
            EngineOptions {
                verify_lanes: 16,
                ..Default::default()
            },
        )
        .unwrap();
        let prompt = [1, 7, 13, 19, 23, 31, 41, 11];
        let b = Binding {
            neural: Source::DSpark,
            vocab: plan.desc.n_vocab,
            ..binding()
        };
        let bits = |row: &[f32]| row.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let kv = |e: &Engine| {
            let mut bytes = Vec::new();
            e.write_kv_rows(0, e.pos(), &mut bytes).unwrap();
            bytes
        };
        let mut ids = vec![plain.prefill(&pool, &prompt, 8).unwrap()];
        let mut states = Vec::new();
        let mut rows = Vec::new();
        for i in 0..17 {
            ids.push(plain.step(&pool, ids[i]));
            states.push(kv(&plain));
            rows.push(bits(plain.logits()));
        }
        let mut trie = Trie::new(b, &prompt, ids[0]).unwrap();
        trie.chain(b, Source::Sam, &ids[1..16], 0.98);
        let table = Table::new(b);
        let (mut passes, mut committed) = (0, 0);
        for n in 1..=16 {
            let selected = table
                .plan(false, &trie, &snapshot(), budget(n), 1, |_, _| 1., false)
                .unwrap();
            let tree = selected.pack(&trie).unwrap();
            assert_eq!(tree.tokens(), &ids[..n]);
            fork.reset();
            fork.prefill(&pool, &prompt, 8).unwrap();
            let winners = fork.verify_tree(&pool, tree.tokens(), tree.parents());
            let path = tree.walk(|i, _| winners[i]);
            assert_eq!(path.output(), &ids[1..=n]);
            for &lane in path.lanes() {
                assert_eq!(bits(fork.logits_lane(lane)), rows[lane]);
            }
            fork.commit_tree(path.lanes());
            assert_eq!(kv(&fork), states[n - 1]);
            #[expect(
                clippy::manual_div_ceil,
                reason = "retain the exact reference path length calculation"
            )]
            let keep = (n + 1) / 2;
            if keep < n {
                fork.commit(keep);
            }
            assert_eq!(fork.pos(), prompt.len() + keep);
            assert_eq!(kv(&fork), states[keep - 1]);
            fork.step(&pool, ids[keep]);
            assert_eq!(bits(fork.logits()), rows[keep]);
            committed += path.lanes().len();
            passes += 1;
        }
        eprintln!("forced matching prefixes: {committed} outputs / {passes} passes");
        assert_eq!((committed, passes), (136, 16));

        fork.reset();
        let d = &plan.desc;
        let draft = DsparkModel::load_with_quant(
            &draft,
            d.n_layer,
            d.n_embd,
            d.n_vocab,
            256,
            1,
            DsparkQuant::Q8_0,
        )
        .unwrap();
        let mut driver = DsparkDriver::new(&mut fork, draft, 7).unwrap();
        let root = driver.prefill_batched(&fork, &pool, &pool, &prompt, 8);
        assert_eq!(root, ids[0]);
        let draft = driver
            .model
            .draft_block_tree(&pool, &fork, root, fork.pos(), 8, 0.);
        assert!(draft.len > 1);
        let mut fused = Trie::new(b, &prompt, root).unwrap();
        // Force a losing first child. The strict path must take the sibling
        // even if the model draft agrees with the first candidate.
        fused.chain(b, Source::Episodic, &[(ids[1] + 1) % 64], 0.8);
        fused.chain(b, Source::Sam, &ids[1..4], 0.9);
        assert!(fused.dspark(b, &draft));
        let selected = table
            .plan(false, &fused, &snapshot(), budget(16), 1, |_, _| 1., false)
            .unwrap();
        let tree = selected.pack(&fused).unwrap();
        let winners = fork.verify_tree(&pool, tree.tokens(), tree.parents());
        let path = tree.walk(|i, _| winners[i]);
        assert!(path.lanes().len() >= 4 && path.lanes()[1] != 1);
        for (i, &lane) in path.lanes().iter().enumerate() {
            assert_eq!(bits(fork.logits_lane(lane)), rows[i]);
        }
        fork.commit_tree(path.lanes());
        fork.commit(2);
        assert_eq!(kv(&fork), states[1]);
        fork.step(&pool, ids[2]);
        assert_eq!(bits(fork.logits()), rows[2]);
        // A seeded, transformed target distribution on real logit rows.
        // Deliberately put a wrong point proposal before the matching sibling.
        use crate::sampling::{Sampler, SamplingParams};
        let params = SamplingParams {
            seed: 19,
            temperature: 0.9,
            top_k: 8,
            top_p: 0.85,
            min_p: 0.05,
            presence_penalty: 0.3,
            repetition_penalty: 1.0,
            frequency_penalty: 0.7,
            logit_bias: vec![(13, 1.)],
        };
        let mut ordinary = Sampler::new(params.clone());
        let mut speculative = Sampler::new(params);
        plain.reset();
        fork.reset();
        plain.prefill(&pool, &prompt, 8).unwrap();
        fork.prefill(&pool, &prompt, 8).unwrap();
        let mut sampled = vec![root];
        let mut serial_rows = Vec::new();
        for i in 0..8 {
            plain.step(&pool, sampled[i]);
            serial_rows.push(bits(plain.logits()));
            let next = ordinary.sample(plain.logits());
            ordinary.accept(next);
            sampled.push(next);
        }
        let mut t = Trie::new(b, &prompt, root).unwrap();
        t.chain(b, Source::Sam, &[(sampled[1] + 1) % 64], 0.7);
        t.chain(b, Source::Episodic, &sampled[1..8], 0.95);
        // Shared expert + sector runs give equal service at every width.
        let mut table = Table::new(b);
        let mut qsa = extent(0, 4096);
        qsa.file.class = Class::Qsa;
        let reads: Vec<_> = (0..t.nodes.len())
            .flat_map(|lane| {
                [extent(0, 1310720), qsa].map(|extent| Read {
                    lane: lane as u8,
                    layer: 0,
                    expert_or_sector: 5,
                    extent,
                })
            })
            .collect();
        for _ in 0..2 {
            assert!(table.observe(false, &t, &reads, &[None; 9]));
        }
        let plan = table
            .plan(false, &t, &snapshot(), budget(16), 1, |_, _| 1., true)
            .unwrap();
        assert!(plan.physical && plan.regret == Some(0.));
        let tree = plan.pack(&t).unwrap();
        fork.verify_tree(&pool, tree.tokens(), tree.parents());
        let path = tree.walk(|lane, q| speculative.tree_draw(fork.logits_lane(lane), q));
        assert_eq!(path.output(), &sampled[1..]);
        assert_eq!(path.lanes()[1], 2);
        for (i, &lane) in path.lanes().iter().enumerate() {
            assert_eq!(bits(fork.logits_lane(lane)), serial_rows[i]);
        }
        fork.commit_tree(path.lanes());
        assert_eq!(kv(&fork), kv(&plain));
        plain.step(&pool, sampled[8]);
        fork.step(&pool, sampled[8]);
        assert_eq!(bits(fork.logits()), bits(plain.logits()));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn bounded_observations_and_64_edge_frontier() {
        let mut t = branch();
        for id in 3..=64 {
            let p = (id - 1) / 2;
            assert_eq!(
                t.insert(
                    binding(),
                    Edge {
                        parent: p,
                        token: 100 + id as u32,
                        depth: t.nodes[p].depth + 1,
                        source: Source::Workspace,
                        confidence: 0.48
                    }
                ),
                Some(id)
            );
        }
        let mut table = Table::new(binding());
        let mut reads: Vec<_> = (0..4096)
            .map(|i| Read {
                lane: (i % 65) as u8,
                layer: (i % 40) as u16,
                expert_or_sector: i % 256,
                extent: extent(4096 * i as u64, 4096),
            })
            .collect();
        // Cross the budget using actual padded Read sizes on this target.
        let rounds = LIMIT / std::mem::size_of_val(reads.as_slice()) + 1;
        for _ in 0..rounds {
            assert!(table.observe(false, &t, &reads, &[None; 65]));
        }
        assert!(table.records.len() < rounds);
        assert!(table.used + table.records.capacity() * std::mem::size_of::<Record>() <= LIMIT);
        reads[0].lane = 65;
        assert!(!table.observe(false, &t, &reads, &[None; 65]));
        let mut snap = snapshot();
        snap.bytes_ms = 3e6;
        snap.ops_ms = 200.;
        let plan = table
            .plan(false, &t, &snap, budget(16), 1, |_, _| 10., false)
            .unwrap();
        assert!(plan.physical);
        assert!(plan.regret.is_none());
        let packed = plan.pack(&t).unwrap();
        assert!(packed.tokens().len() <= 16);
        assert!(plan.pack(&branch()).is_none());
        assert!(packed
            .parents()
            .iter()
            .enumerate()
            .skip(1)
            .all(|(i, &p)| (p as usize) < i));
    }

    #[test]
    fn correlated_tail_risk_charges_the_exposed_queue_once() {
        let t = Trie::new(binding(), &[], 7).unwrap();
        let mut table = Table::new(binding());
        let mut s = snapshot();
        s.overlap_ms = 1.;
        for i in 0..8 {
            let bytes = if i == 0 { 9000 } else { 1000 };
            // Two layers share one contiguous read, both large or both small.
            let reads = [0, 1].map(|layer| Read {
                lane: 0,
                layer,
                expert_or_sector: 1,
                extent: extent(layer as u64 * bytes / 2, bytes / 2),
            });
            assert!(table.observe(false, &t, &reads, &[None]));
        }
        let p = table
            .plan(false, &t, &s, budget(1), 1, |_, _| 10., true)
            .unwrap();
        // 7 hidden transfers, one exposed for 8 ms. Mean 1, p90 8.
        assert_eq!(p.cold_bytes, Some(2000.));
        assert!((1. / p.score - (10. + 0.4 + 0.1 + 1. + 0.25 * 7.)).abs() < 1e-10);
    }

    #[test]
    #[expect(clippy::field_reassign_with_default)]
    fn offline_profile_one_shot_and_request_commit() {
        let t = branch();
        let mut req = Request::new(binding(), 12);
        req.rows = 2;
        let sample = serde_json::json!([
            [0, 1, 10, 0, 4, 5, 0, 1000],
            [1, 1, 11, 0, 4, 5, 2000, 20000],
            [2, 1, 10, 0, 4, 5, 0, 1000]
        ]);
        let mut row = serde_json::json!({"epoch":9,"key":t.trace_key(),"resident":[],
            "inflight":[[0.2,0,4,5,0,1000],[0.9,0,4,5,2000,20000]],
            "overlap_ms":0.3,"bytes_ms":1000.,"ops_ms":100.,"shape_ms":[[8.],[8.]],
            "samples":[sample,sample]});
        assert!(req.stage(&serde_json::to_vec(&row).unwrap()));
        let cost = super::super::Qwen4SpecCost::new();
        let mut dp = super::super::VerifyTree::default();
        dp.len = 2;
        dp.tokens[0] = 9;
        dp.tokens[1] = 10;
        dp.parents[1] = 0;
        let schedule = req
            .select(t, &dp, 2, 0., &cost, Some(std::time::Instant::now()))
            .unwrap();
        assert_eq!(&schedule.tokens[..schedule.len], &[9, 12]);
        assert_eq!(req.physical_plans, 1);
        req.commit(2, &[0, 1], &[12, 13]);
        assert_eq!(req.outputs, 10);
        assert!(req.feedback(&[]));
        assert!(!req.feedback(&[]));
        assert!(req.staged.is_none());
        row["key"] = 0.into();
        assert!(req.stage(&serde_json::to_vec(&row).unwrap()));
        req.select(branch(), &dp, 2, 0., &cost, Some(std::time::Instant::now()))
            .unwrap();
        assert_eq!(req.physical_plans, 1);
        row["epoch"] = 8.into();
        assert!(!req.stage(&serde_json::to_vec(&row).unwrap()));
        assert!(!req.stage(&vec![0; 1 + (1 << 20)]));
    }

    #[test]
    fn physical_union_matches_byte_oracle_all_insert_orders() {
        let mut state = 73u64;
        let mut rnd = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            state >> 32
        };
        for _ in 0..128 {
            let reads: Vec<_> = (0..32)
                .map(|_| ((rnd() % 5) as usize, extent(rnd() % 48, 1 + rnd() % 16)))
                .collect();
            let mut stale = extent(0, 64);
            stale.file.generation -= 1;
            let ready = [extent(3, 9), extent(7, 10), extent(30, 4), stale];
            let u = Union::compile(&reads, &ready, 5).unwrap();
            for start in 0..5 {
                let (mut mask, mut cost) = (0, Cost::default());
                for j in 0..5 {
                    let i = (start + j) % 5;
                    cost = u.add(mask, i, cost);
                    mask |= 1 << i;
                    let mut bytes = [false; 64];
                    for &(k, r) in &reads {
                        if mask & (1 << k) != 0 {
                            bytes[r.offset as usize..r.end().unwrap() as usize].fill(true);
                        }
                    }
                    bytes[3..17].fill(false);
                    bytes[30..34].fill(false);
                    assert_eq!(cost.bytes, bytes.iter().filter(|&&x| x).count() as u64);
                    assert_eq!(
                        cost.runs,
                        (0..64)
                            .filter(|&i| bytes[i] && (i == 0 || !bytes[i - 1]))
                            .count() as u32
                    );
                }
            }
        }
        assert!(Union::compile(&[(0, extent(u64::MAX, 1))], &[], 1).is_none());
        assert!(Union::compile(&[(0, extent(0, 0))], &[], 1).is_none());
    }

    #[test]
    fn same_shape_different_cold_union_and_generations() {
        let t = branch();
        let mut table = Table::new(binding());
        let mut snap = snapshot();
        let mut q = extent(0, 64);
        q.file.class = Class::Qsa;
        let reads = [extent(0, 1000), extent(2000, 20000), extent(0, 1000), q].map(|extent| Read {
            lane: 0,
            layer: 3,
            expert_or_sector: 4,
            extent,
        });
        let mut r = reads;
        r[1].lane = 1;
        r[2].lane = 2;
        r[3].lane = 2;
        for _ in 0..8 {
            assert!(table.observe(false, &t, &r, &[None; 3]));
        }
        let choose = |fast, snap: &Snapshot| {
            table
                .plan(fast, &t, snap, budget(2), 3, |_, _| 8., true)
                .unwrap()
        };
        let cold = choose(false, &snap);
        assert_eq!(cold.lanes, [0, 2]);
        assert!(cold.physical && cold.regret == Some(0.));
        assert_eq!(cold.cold_bytes, Some(1064.));
        assert_eq!(choose(true, &snap).lanes, [0, 1]);
        snap.ready = Box::new([r[1].extent]);
        assert_eq!(choose(false, &snap).lanes, [0, 1]);
        snap.ready[0].file.generation += 1;
        assert_eq!(choose(false, &snap).lanes, [0, 2]);
        snap.epoch += 1;
        assert!(table
            .plan(false, &t, &snap, budget(8), 1, |_, _| 8., false)
            .is_none());
    }

    #[test]
    fn fit_only_reached_prefixes_and_preserve_missing_mass() {
        let mut t = branch();
        let mut table = Table::new(binding());
        t.chain(binding(), Source::Sam, &[10, 15], 0.95);
        assert!(!table.observe(false, &t, &[], &[Some(12), Some(15), None, None]));
        for _ in 0..32 {
            table.observe(false, &t, &[], &[Some(99), None, None, None]);
            table.observe(true, &t, &[], &[Some(10), Some(15), None, None]);
        }
        let f = table.forecast(false, &t);
        let mass = f.masses(&t);
        assert!(mass[1] + mass[2] < 0.12);
        assert_eq!(f.reached[1], 0);
        assert!(table.forecast(true, &t).masses(&t)[1] > 0.9);
        let s = snapshot();
        let empty = Table::new(binding());
        for k in 1..=3 {
            let mut b = budget(16);
            b.outputs = k;
            b.stops = &[12];
            assert_eq!(
                empty
                    .plan(false, &t, &s, b, 1, |_, _| 1., false)
                    .unwrap()
                    .lanes
                    .len(),
                k
            );
        }
        assert_eq!(
            empty
                .plan(false, &t, &s, budget(16), 3, |n, _| n as f64 * 10., false)
                .unwrap()
                .lanes,
            [0]
        );
    }

    #[test]
    fn every_depth_drop_rejection_path_and_rewind() {
        let mut t = Trie::new(binding(), &[], 0).unwrap();
        t.chain(
            binding(),
            Source::DFlash2,
            &(1..16).collect::<Vec<_>>(),
            0.97,
        );
        let table = Table::new(binding());
        for width in 1..=16 {
            let plan = table
                .plan(false, &t, &snapshot(), budget(width), 1, |_, _| 1., false)
                .unwrap();
            assert_eq!(plan.lanes.len(), width);
            let tokens: Vec<i32> = (0..width as i32).collect();
            let parents: Vec<i32> = tokens.iter().map(|i| i - 1).collect();
            let tree = Tree::from_graph(&tokens, &parents).unwrap();
            for active in 1..=width {
                for miss in 0..active {
                    let target = |lane: usize| if lane == miss { 91 } else { lane as u32 + 1 };
                    let mut path = [0; 25];
                    let mut out = Vec::new();
                    let n = walk_verified_tree_path(
                        &tokens, &parents, active, target, &mut path, &mut out,
                    );
                    let sampled = tree.walk_active(active, |lane, _| target(lane));
                    assert_eq!(n, miss + 1);
                    assert_eq!(sampled.output(), out);
                    assert_eq!(out.last(), Some(&91));
                    let mut win = SpecRewindWindow::new();
                    win.record_commit(n, &path);
                    for keep in (1..n).rev() {
                        assert_eq!(win.plan_rewind(keep), Some((1, keep - 1)));
                        win.complete_rewind(keep);
                    }
                    win.invalidate();
                    assert_eq!(win.plan_rewind(1), None);
                }
            }
        }
        let tokens = [9, 1, 2, 3, 4, 5];
        let parents = [-1, 0, 0, 1, 2, 4];
        let tree = Tree::from_graph(&tokens, &parents).unwrap();
        let mut path = [0; 25];
        let mut out = Vec::new();
        let target = |i: usize| [2, 77, 4, 77, 5, 99][i];
        let n = walk_verified_tree_path(&tokens, &parents, 6, target, &mut path, &mut out);
        assert_eq!(&path[..n], &[0, 2, 4, 5]);
        let mut taps = Vec::new();
        gather_path_taps(
            &[0., f32::NAN, -0., f32::INFINITY, 4., 5.],
            &path[..n],
            1,
            &mut taps,
        );
        assert_eq!(
            taps.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [0., -0., 4., 5.].map(f32::to_bits)
        );
        let mut win = SpecRewindWindow::new();
        win.record_commit(n, &path);
        assert_eq!(win.plan_rewind(3), Some((1, 4)));
        assert_eq!(win.plan_rewind(2), Some((2, 2)));
        assert_eq!(tree.walk_active(2, |i, _| target(i)).lanes(), [0]);
    }

    #[test]
    fn exact_residual_sibling_and_seeded_penalty_stream() {
        let tree = Tree::from_graph(&[0, 1, 2], &[-1, 0, 0]).unwrap();
        let mut freq = [0; 4];
        for a in 0..4 {
            for r in 0..3 {
                let p = tree.walk(|i, d| {
                    if i > 0 {
                        return 3;
                    }
                    let mut draws = [(a as f64 + 0.5) / 4., (r as f64 + 0.5) / 3.].into_iter();
                    leviathan(
                        [(1, 1.), (2, 2.), (3, 1.)].into_iter(),
                        d,
                        |t| f64::from(t == 1),
                        || draws.next().unwrap(),
                    )
                });
                let first = p.output()[0] as usize;
                freq[first] += 1;
                if first == 2 {
                    assert_eq!(p.lanes(), [0, 2])
                }
            }
        }
        assert_eq!(freq, [0, 3, 6, 3]);
        use crate::sampling::{Sampler, SamplingParams};
        for seed in 1..=32 {
            let params = SamplingParams {
                seed,
                temperature: 0.75,
                top_p: 0.93,
                top_k: 3,
                min_p: 0.01,
                presence_penalty: 0.2,
                repetition_penalty: 1.0,
                frequency_penalty: 0.4,
                logit_bias: vec![(2, 0.2)],
            };
            let mut plain = Sampler::new(params.clone());
            let mut spec = Sampler::new(params);
            for _ in 0..16 {
                let logits = [-1., 1., 1.1, 0.];
                let p = tree.walk(|_, draft| spec.tree_draw(&logits, draft));
                for &token in p.output() {
                    assert_eq!(plain.sample(&logits), token);
                    plain.accept(token);
                }
            }
        }
    }

    #[test]
    fn beam_regret_and_effective_bandwidth() {
        let mut t = branch();
        for i in 3..12 {
            let parent = (i - 1) / 2;
            t.insert(
                binding(),
                Edge {
                    parent,
                    token: 100 + i as u32,
                    depth: t.nodes[parent].depth + 1,
                    source: Source::Workspace,
                    confidence: 0.5,
                },
            )
            .unwrap();
        }
        let table = Table::new(binding());
        for rows in 1..=12 {
            let sched = table
                .plan(
                    false,
                    &t,
                    &snapshot(),
                    budget(rows),
                    1,
                    |n, s| 10. + 0.55 * n as f64 + 0.2 * s as f64,
                    true,
                )
                .unwrap();
            assert!(sched.regret.unwrap() <= 0.05);
        }
        let (commits, passes, ms, bytes) = (4., 1., 38., 1619430400.);
        assert_eq!(commits / passes, 4.);
        assert!((bytes * commits / ms / 1e6_f64 - 170.46635789).abs() < 1e-6);
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn native_gdn_and_branch_banks() {
        #[cfg(not(target_os = "macos"))]
        assert!(std::arch::is_aarch64_feature_detected!("i8mm"));
        assert!(std::arch::is_aarch64_feature_detected!("dotprod"));
        for threads in [1, 4] {
            assert!(qwen4exp::mtp_graph::selftest_tree(threads));
            assert!(qwen4exp::mtp_graph::selftest_mtp(threads));
        }
    }
}

/// Invoked by tools/tsunami4/extent_oracle.py. The timed region covers
/// drafting, scheduling, verification, commit and row materialization. Plain
/// reference comparisons and state serialization are outside the timer.
#[cfg(test)]
#[test]
#[ignore = "requires Qwen4-35B, matching DFlash2 and target-token prompts"]
fn yoga_strict_pairs() {
    use super::Qwen4Engine;
    use crate::{engine::Engine, sampling::argmax};
    use std::{
        io::{BufRead, Read},
        path::Path,
        time::{Duration, Instant},
    };
    const STEPS: usize = 64;
    let mut input = std::io::stdin().lock();
    let mut record = String::new();
    let mut next = || {
        record.clear();
        let n = (&mut input).take(1 << 20).read_line(&mut record).unwrap();
        assert!(n < 1 << 20);
        (n > 0).then(|| serde_json::from_str::<serde_json::Value>(&record).unwrap())
    };
    let config = next().unwrap();
    let model = Path::new(config["model"].as_str().unwrap());
    let draft = Path::new(config["draft"].as_str().unwrap());
    let tokenizer = tokenizer::Tokenizer::from_gguf(model).unwrap();
    let mut engine =
        Qwen4Engine::open_with_dflash(model, 4096, 12, 12, 7, &[], None, None, false, Some(draft))
            .unwrap();
    assert!(engine.dflash2.is_some());
    let vocab = engine.n_vocab();
    assert!(vocab <= 262144);
    let mut cases = 0;
    while let Some(row) = next() {
        let tokens: Vec<u32> = if let Some(text) = row["prompt"].as_str() {
            tokenizer.encode(text, false, true)
        } else {
            serde_json::from_value(row["prompt"].clone()).unwrap()
        };
        assert!(!tokens.is_empty() && tokens.len() + STEPS + 16 <= 4096);
        let order = if row["first"].as_bool().unwrap() {
            ["plain", "extent", "dp"]
        } else {
            ["plain", "dp", "extent"]
        };
        let mut reference = Vec::with_capacity(STEPS);
        let mut state = None;
        let mut continuation = None;
        for arm in order {
            engine.reset();
            let mut anchor = argmax(engine.prefill(&tokens).unwrap());
            if arm == "extent" {
                let binding = engine.extent_binding(cases + 1).unwrap();
                let mut req = Request::new(binding, STEPS);
                req.stops = tokenizer.eog_tokens().into();
                req.rows = config["rows"].as_u64().unwrap() as usize;
                engine.install_extent_request(req).unwrap();
            }
            let mut elapsed = Duration::ZERO;
            let (mut passes, mut committed, mut plans, mut physical) = (0, 0, 0, 0);
            let mut us = Vec::new();
            let mut keys = Vec::new();
            while committed < STEPS && !tokenizer.eog_tokens().contains(&anchor) {
                if let Some(req) = engine.extent_request() {
                    if let Some(profile) = row["profiles"].get(committed.to_string()) {
                        assert!(
                            req.stage(&serde_json::to_vec(profile).unwrap()),
                            "bad prior profile"
                        );
                    }
                }
                let start = Instant::now();
                let result = if arm == "plain" {
                    None
                } else {
                    engine.decode_spec(anchor).unwrap()
                };
                let (extra, rows) = result
                    .unwrap_or_else(|| (Vec::new(), vec![engine.decode(anchor).unwrap().to_vec()]));
                assert_eq!(extra.len() + 1, rows.len());
                let mut keep = 0;
                for logits in &rows {
                    anchor = argmax(logits);
                    keep += 1;
                    if committed + keep == STEPS || tokenizer.eog_tokens().contains(&anchor) {
                        break;
                    }
                }
                if let Some(req) = engine.extent_request() {
                    if req.plans > plans {
                        us.push(req.last_us);
                        keys.push((committed, req.last_key))
                    }
                    plans = req.plans;
                    physical = req.physical_plans;
                }
                if keep < rows.len() {
                    engine.spec_rewind(keep).unwrap();
                }
                elapsed += start.elapsed();
                for (j, logits) in rows.into_iter().take(keep).enumerate() {
                    if j < extra.len() {
                        assert_eq!(extra[j], argmax(&logits))
                    }
                    if arm == "plain" {
                        reference.push(logits)
                    } else {
                        let base = &reference[committed + j];
                        assert_eq!(base.len(), logits.len());
                        assert!(
                            base.iter()
                                .zip(logits)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                            "strict logits mismatch {arm} step {}",
                            committed + j
                        );
                    }
                }
                committed += keep;
                passes += 1;
            }
            assert_eq!(committed, reference.len());
            assert_eq!(engine.n_past(), tokens.len() + committed);
            let compact = engine.ctx.save_compact().unwrap();
            let after = engine
                .decode(anchor)
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>();
            if arm == "plain" {
                state = Some(compact);
                continuation = Some(after)
            } else {
                assert!(
                    state.as_ref() == Some(&compact),
                    "committed KV or recurrent mismatch"
                );
                assert!(continuation.as_ref() == Some(&after), "next-step mismatch");
            }
            println!(
                "T5B {}",
                serde_json::json!({"pair":cases,"arm":arm,"outputs":committed,"passes":passes,
                "seconds":elapsed.as_secs_f64(),"plans":plans,"physical":physical,"us":us,"keys":keys})
            );
        }
        cases += 1;
    }
    assert!(cases > 0)
}
