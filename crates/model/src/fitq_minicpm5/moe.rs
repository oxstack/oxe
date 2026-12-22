//! Expert-major gather and scatter. Work placement never determines sum order.
use super::*;
use load::{Expert, Router};
use std::sync::Mutex;

impl<'a> Groups<'a> {
    // Share a single prepared input across every expert with the same
    // signs. Partition K128 blocks in the same order used by prepare.
    fn parallel_get(
        &mut self,
        m: &Matrix<'a>,
        x: &[f32],
        parallel: &mut Parallel<'_>,
    ) -> Result<usize> {
        if let Some(i) = self.entries.iter().position(|s| *s == m.signs) {
            return Ok(i);
        }
        let k = m.plan.k;
        let groups = k / 128;
        let active = parallel.workers.len().min(groups);
        if active <= 1 || x.len() < 4096 {
            return self.get(m, x);
        }
        ensure(m.signs.is_empty() || m.signs.len() == k / 8)?;
        parallel.dispatch(active, |tid, w| {
            w.tile.clear();
            for b in groups * tid / active..groups * (tid + 1) / active {
                let signs =
                    (!m.signs.is_empty()).then(|| m.signs[b * 16..][..16].try_into().unwrap());
                for row in x.chunks_exact(k) {
                    w.tile.push(Activation128::prepare(
                        row[b * 128..][..128].try_into().unwrap(),
                        signs,
                    )?);
                }
            }
            Ok(())
        })?;
        let i = self.entries.len();
        if self.blocks.len() == i {
            self.blocks.push(Vec::new());
        }
        let dst = &mut self.blocks[i];
        dst.clear();
        dst.try_reserve(x.len() / 128).map_err(Error::other)?;
        for w in &mut parallel.workers[..active] {
            dst.append(&mut w.get_mut().unwrap().tile);
        }
        self.entries.push(m.signs);
        Ok(i)
    }
}

#[derive(Default)]
struct Worker {
    output: Vec<f32>,
    scores: Vec<f32>,
    tile: Vec<Activation128>,
    mlp: Mlp,
    error: Option<Error>,
}

pub(super) struct Parallel<'a> {
    pool: Option<&'a sched::Pool>,
    workers: Vec<Mutex<Worker>>,
}
impl Parallel<'_> {
    fn dispatch(
        &mut self,
        active: usize,
        f: impl Fn(usize, &mut Worker) -> Result<()> + Sync,
    ) -> Result<()> {
        let run = |tid: usize| {
            let mut w = self.workers[tid].lock().unwrap();
            w.error = f(tid, &mut w).err();
        };
        if active == 1 {
            run(0)
        } else if let Some(pool) = self.pool {
            pool.run_active(active, |ctx| run(ctx.tid));
        }
        for w in &mut self.workers[..active] {
            if let Some(e) = w.get_mut().unwrap().error.take() {
                return Err(e);
            }
        }
        Ok(())
    }
    // Each worker owns compact token-major rows. Merge only after the pool joins.
    pub(super) fn columns(
        &mut self,
        rows: usize,
        n: usize,
        tile: usize,
        out: &mut Vec<f32>,
        f: impl Fn(usize, usize, &mut Vec<f32>, &mut Vec<f32>, &mut Vec<Activation128>) -> Result<()>
            + Sync,
    ) -> Result<()> {
        ensure(tile > 0)?;
        let tiles = n / tile;
        ensure(tiles > 0 && n.is_multiple_of(tile))?;
        let active = tiles.min(self.workers.len());
        if active == 1 {
            let w = self.workers[0].get_mut().unwrap();
            return f(0, n, out, &mut w.scores, &mut w.tile);
        }
        let boundary = |i| tiles * i / active * tile;
        self.dispatch(active, |tid, w| {
            let start = boundary(tid);
            f(
                start,
                boundary(tid + 1) - start,
                &mut w.output,
                &mut w.scores,
                &mut w.tile,
            )
        })?;
        out.resize(rows * n, 0.);
        for (i, w) in self.workers[..active].iter_mut().enumerate() {
            let start = boundary(i);
            let len = boundary(i + 1) - start;
            for (row, src) in out
                .chunks_exact_mut(n)
                .zip(w.get_mut().unwrap().output.chunks_exact(len))
            {
                row[start..][..len].copy_from_slice(src);
            }
        }
        Ok(())
    }
    pub(super) fn project(
        &mut self,
        m: &Matrix<'_>,
        a: &[Activation128],
        out: &mut Vec<f32>,
    ) -> Result<()> {
        let tile = if m.out_signs.is_some() { 128 } else { 16 };
        self.columns(
            a.len() / (m.plan.k / 128),
            m.plan.n,
            tile,
            out,
            |start, len, y, _, tile| project_range(m, a, start, len, y, tile),
        )
    }
}

// Worker-owned storage grows only when a wider job first arrives.
fn project_range(
    m: &Matrix<'_>,
    a: &[Activation128],
    start: usize,
    len: usize,
    out: &mut Vec<f32>,
    tile: &mut Vec<Activation128>,
) -> Result<()> {
    let blocks = m.plan.k / 128;
    let rows = a.len() / blocks;
    out.resize(rows * len, 0.);
    if rows > CPU_TILE {
        tile.clear();
        tile.reserve(blocks * CPU_TILE);
    }
    m.project(a, start, len, out, tile)
}

#[derive(Default)]
struct Mlp {
    tile: Vec<Activation128>,
    blocks: Vec<Activation128>,
    gate: Vec<f32>,
    up: Vec<f32>,
}
impl Mlp {
    fn execute(
        &mut self,
        e: &Expert<'_>,
        job: &Job,
        inputs: &[Vec<Activation128>],
        batch: usize,
        mut parallel: Option<&mut Parallel<'_>>,
    ) -> Result<()> {
        let mut project =
            |m: &Matrix<'_>, a: &[Activation128], out: &mut Vec<f32>| match &mut parallel {
                Some(p) => p.project(m, a, out),
                None => project_range(m, a, 0, m.plan.n, out, &mut self.tile),
            };
        for (m, i, out) in [
            (&e.gate, job.gate, &mut self.gate),
            (&e.up, job.up, &mut self.up),
        ] {
            let input = &inputs[i];
            if job.rows.len() == batch {
                project(m, input, out)?;
            } else {
                self.blocks.clear();
                for group in input.chunks_exact(batch) {
                    self.blocks.extend(job.rows.iter().map(|&(t, _)| group[t]));
                }
                project(m, &self.blocks, out)?;
            }
        }
        for (a, b) in self.gate.iter_mut().zip(&self.up) {
            *a = *a * sigmoid(*a) * b;
        }
        prepare(&e.down, &self.gate, &mut self.blocks)?;
        project(&e.down, &self.blocks, &mut job.output.lock().unwrap())
    }
}

#[derive(Default)]
struct Job {
    rows: Vec<(usize, f32)>,
    gate: usize,
    up: usize,
    worker: usize,
    cost: u64,
    output: Mutex<Vec<f32>>,
}
pub(super) struct Team<'a> {
    pub(super) parallel: Parallel<'a>,
    domains: Vec<Vec<usize>>,
    groups: Groups<'a>,
    jobs: Vec<Job>,
    order: Vec<usize>,
    logits: Vec<f32>,
    ids: Vec<usize>,
    dense: Mlp,
}
fn cost(m: &Matrix<'_>) -> u64 {
    // Relative decoder work: raw bytes, coarse trellis, then fine bitplanes.
    let spec = m.plan.code.spec();
    let factor = if m.plan.code == CodeId::Plain8 {
        1
    } else {
        2 + spec.fine as u64
    };
    m.weights.len() as u64 * factor
}
impl<'a> Team<'a> {
    pub(super) fn new(pool: Option<&'a sched::Pool>) -> Result<Self> {
        let mut domains = std::collections::BTreeMap::<_, Vec<_>>::new();
        if let Some(p) = pool {
            ensure(p.nthreads() <= 64)?;
            for (tid, &cpu) in p.cpus().iter().enumerate() {
                let id = sched::placement::read_l2_cluster_from_sysfs(
                    Path::new("/sys/devices/system/cpu"),
                    cpu,
                );
                domains.entry(id).or_default().push(tid);
            }
        } else {
            domains.insert(None, vec![0]);
        }
        let count = pool.map_or(1, sched::Pool::nthreads);
        Ok(Self {
            parallel: Parallel {
                pool,
                workers: (0..count).map(|_| Mutex::default()).collect(),
            },
            domains: domains.into_values().collect(),
            groups: Groups::default(),
            jobs: Vec::new(),
            order: Vec::new(),
            logits: Vec::new(),
            ids: Vec::new(),
            dense: Mlp::default(),
        })
    }
    fn place(&mut self, experts: &[Expert<'_>]) {
        let mut loads = [0u64; 64];
        let mut total = [0u64; 64];
        self.order
            .sort_unstable_by_key(|&i| (std::cmp::Reverse(self.jobs[i].cost), i));
        for &i in &self.order {
            let (d, workers) = self
                .domains
                .iter()
                .enumerate()
                .min_by_key(|(d, w)| total[*d] / w.len() as u64)
                .unwrap();
            let worker = *workers.iter().min_by_key(|&&i| loads[i]).unwrap();
            let amount = self.jobs[i].cost;
            total[d] += amount;
            loads[worker] += amount;
            self.jobs[i].worker = worker;
        }
        self.order.sort_unstable_by_key(|&i| {
            let e = &experts[i];
            (
                e.gate.plan.code as u32,
                e.up.plan.code as u32,
                e.down.plan.code as u32,
                i,
            )
        });
    }
    pub(super) fn run(
        &mut self,
        g: Geometry,
        l: &Layer<'a>,
        experts: &[Expert<'a>],
        x: &[f32],
        residual: &mut [f32],
        #[cfg(any(test, feature = "npu-prefill"))] mut device: Option<(
            &mut Stage<'_>,
            &mut npu::Buffers,
        )>,
    ) -> Result<()> {
        let batch = x.len() / g.hidden;
        self.groups.entries.clear();
        let count = if l.router.is_some() { g.experts + 1 } else { 1 };
        if self.jobs.len() < count {
            self.jobs.resize_with(count, Job::default);
        }
        ensure(count <= MODEL.experts + 1 && batch <= 64)?;
        // Mark live experts once. Visit them in ascending index order both
        // for preparation and for the final strict reduction.
        let mut active = [0u64; (MODEL.experts + 1).div_ceil(64)];
        if let Some((router, bias)) = &l.router {
            match router {
                Router::Exact(w) => self.parallel.columns(
                    batch,
                    g.experts,
                    1,
                    &mut self.logits,
                    |start, len, out, _, _| {
                        out.clear();
                        for row in x.chunks_exact(g.hidden) {
                            for weights in w[start * g.hidden..].chunks_exact(g.hidden).take(len) {
                                out.push(dot(weights, row));
                            }
                        }
                        Ok(())
                    },
                )?,
                Router::Native(m) => {
                    let i = self.groups.get(m, x)?;
                    self.parallel
                        .project(m, &self.groups.blocks[i], &mut self.logits)?;
                }
            }
            ensure(self.logits.iter().all(|x| x.is_finite()))?;
            for (t, scores) in self.logits.chunks_exact_mut(g.experts).enumerate() {
                for s in &mut *scores {
                    *s = sigmoid(*s);
                }
                self.ids.clear();
                self.ids.extend(0..g.experts);
                let compare = |&a: &usize, &b: &usize| {
                    (scores[b] + bias[b])
                        .total_cmp(&(scores[a] + bias[a]))
                        .then(a.cmp(&b))
                };
                self.ids.select_nth_unstable_by(g.top - 1, compare);
                self.ids[..g.top].sort_unstable_by(compare);
                let top = &self.ids[..g.top];
                let sum = top.iter().map(|&id| scores[id]).sum::<f32>() + 1e-20;
                for &id in top {
                    let bit = 1u64 << (id % 64);
                    if active[id / 64] & bit == 0 {
                        self.jobs[id].rows.clear();
                        active[id / 64] |= bit;
                    }
                    self.jobs[id].rows.push((t, scores[id] / sum * 3.66));
                }
            }
        }
        let shared = count - 1;
        active[shared / 64] |= 1 << (shared % 64);
        self.jobs[shared].rows.clear();
        self.jobs[count - 1]
            .rows
            .extend((0..batch).map(|i| (i, 1.)));
        self.order.clear();
        self.order
            .reserve(active.iter().map(|w| w.count_ones() as usize).sum());
        for id in active_ids(&active) {
            let j = &mut self.jobs[id];
            let e = &experts[id];
            j.cost = (cost(&e.gate) + cost(&e.up) + cost(&e.down)) * j.rows.len() as u64;
            j.gate = self.groups.parallel_get(&e.gate, x, &mut self.parallel)?;
            j.up = self.groups.parallel_get(&e.up, x, &mut self.parallel)?;
            #[cfg(any(test, feature = "npu-prefill"))]
            if let Some((st, buf)) = &mut device {
                let output = j.output.get_mut().unwrap();
                if count == 1 {
                    buf.project(
                        st,
                        &mut self.dense.gate,
                        &e.gate,
                        &self.groups.blocks[j.gate],
                    )?;
                    buf.project(st, &mut self.dense.up, &e.up, &self.groups.blocks[j.up])?;
                    for (a, b) in self.dense.gate.iter_mut().zip(&self.dense.up) {
                        *a = *a * sigmoid(*a) * b;
                    }
                    prepare(&e.down, &self.dense.gate, &mut self.dense.blocks)?;
                    buf.project(st, output, &e.down, &self.dense.blocks)?;
                    continue;
                }
                if buf.hot(st, e, &j.rows, &self.groups.blocks[j.gate], output)? {
                    continue;
                }
            }
            self.order.push(id);
        }
        if count == 1 && !self.order.is_empty() {
            self.dense.execute(
                &experts[0],
                &self.jobs[0],
                &self.groups.blocks,
                batch,
                Some(&mut self.parallel),
            )?;
        } else if !self.order.is_empty() {
            self.place(experts);
            self.parallel
                .dispatch(self.parallel.workers.len(), |tid, w| {
                    for &i in &self.order {
                        let j = &self.jobs[i];
                        if j.worker == tid {
                            w.mlp
                                .execute(&experts[i], j, &self.groups.blocks, batch, None)?;
                        }
                    }
                    Ok(())
                })?;
        }
        // Always accumulate in expert index order, including the shared expert last.
        for id in active_ids(&active) {
            let j = &mut self.jobs[id];
            for (&(t, weight), row) in j
                .rows
                .iter()
                .zip(j.output.get_mut().unwrap().chunks_exact(g.hidden))
            {
                for (a, b) in residual[t * g.hidden..].iter_mut().zip(row) {
                    *a += weight * b;
                }
            }
        }
        Ok(())
    }
}

fn active_ids(bits: &[u64]) -> impl Iterator<Item = usize> + '_ {
    bits.iter().enumerate().flat_map(|(i, &mut_bits)| {
        let mut word = mut_bits;
        std::iter::from_fn(move || {
            if word == 0 {
                return None;
            }
            let id = i * 64 + word.trailing_zeros() as usize;
            word &= word - 1;
            Some(id)
        })
    })
}

#[test]
fn active_expert_order() {
    let bits = [1u64 << 63, 3, 1u64 << 32];
    assert_eq!(active_ids(&bits).collect::<Vec<_>>(), [63, 64, 65, 160]);
}
