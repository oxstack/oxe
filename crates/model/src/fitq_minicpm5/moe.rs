//! Expert-major gather and scatter. Work placement never determines sum order.
use super::*;
use load::{Expert, Router};
use std::sync::OnceLock;

pub(super) struct Team<'a> {
    pool: Option<&'a sched::Pool>,
    domains: Vec<Vec<usize>>,
}
struct Job<'a> {
    expert: &'a Expert<'a>,
    rows: Vec<(usize, f32)>,
    gate: usize,
    up: usize,
    worker: usize,
    result: OnceLock<Result<Vec<f32>>>,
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
impl Job<'_> {
    fn cost(&self) -> u64 {
        let e = self.expert;
        (cost(&e.gate) + cost(&e.up) + cost(&e.down)) * self.rows.len() as u64
    }
    fn execute(&self, inputs: &[&[Activation128]], batch: usize) -> Result<Vec<f32>> {
        let project = |m: &Matrix<'_>, i: usize| {
            if self.rows.len() == batch {
                return m.cpu(inputs[i]);
            }
            let mut blocks = Vec::with_capacity(self.rows.len() * m.plan.k / 128);
            for group in inputs[i].chunks_exact(batch) {
                blocks.extend(self.rows.iter().map(|&(t, _)| group[t]));
            }
            m.cpu(&blocks)
        };
        let mut y = project(&self.expert.gate, self.gate)?;
        let up = project(&self.expert.up, self.up)?;
        for (a, b) in y.iter_mut().zip(up) {
            *a = *a * sigmoid(*a) * b;
        }
        self.expert.down.apply(&y)
    }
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
        Ok(Self {
            pool,
            domains: domains.into_values().collect(),
        })
    }
    fn place(&self, jobs: &mut [Job<'_>]) {
        let mut loads = [0u64; 64];
        let mut total = [0u64; 64];
        for j in jobs.iter_mut() {
            let (d, workers) = self
                .domains
                .iter()
                .enumerate()
                .min_by_key(|(d, w)| total[*d] / w.len() as u64)
                .unwrap();
            j.worker = *workers.iter().min_by_key(|&&i| loads[i]).unwrap();
            let work = j.cost();
            total[d] += work;
            loads[j.worker] += work;
        }
    }
    pub(super) fn run(
        &self,
        g: Geometry,
        l: &Layer<'_>,
        experts: &[Expert<'_>],
        x: &[f32],
        residual: &mut [f32],
    ) -> Result<()> {
        let batch = x.len() / g.hidden;
        let mut groups = Groups::default();
        let mut routes = vec![Vec::new(); if l.router.is_some() { g.experts + 1 } else { 1 }];
        if let Some((router, bias)) = &l.router {
            let logits = match router {
                Router::Exact(w) => x
                    .chunks_exact(g.hidden)
                    .flat_map(|r| {
                        w.chunks_exact(g.hidden)
                            .map(move |weights| weights.iter().zip(r).map(|(a, b)| a * b).sum())
                    })
                    .collect(),
                Router::Native(m) => m.cpu(groups.get(m, x)?)?,
            };
            ensure(logits.iter().all(|v| v.is_finite()))?;
            for (t, row) in logits.chunks_exact(g.experts).enumerate() {
                let scores: Vec<_> = row.iter().copied().map(sigmoid).collect();
                let mut ids: Vec<_> = (0..g.experts).collect();
                ids.sort_by(|&a, &b| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])));
                let top = &ids[..g.top];
                let sum = top.iter().map(|&id| scores[id]).sum::<f32>() + 1e-20;
                for &id in top {
                    routes[id].push((t, scores[id] / sum * 3.66));
                }
            }
        }
        routes
            .last_mut()
            .unwrap()
            .extend((0..batch).map(|i| (i, 1.)));
        let mut jobs: Vec<_> = routes
            .into_iter()
            .zip(experts)
            .enumerate()
            .filter(|(_, (r, _))| !r.is_empty())
            .map(|(id, (rows, expert))| {
                let gate = groups.add(&expert.gate);
                let up = groups.add(&expert.up);
                (
                    id,
                    Job {
                        expert,
                        rows,
                        gate,
                        up,
                        worker: 0,
                        result: OnceLock::new(),
                    },
                )
            })
            .collect();
        let inputs = groups
            .entries
            .iter_mut()
            .enumerate()
            .map(|(i, (s, c))| {
                c.prepare(
                    ActivationKey {
                        activation_id: 0,
                        dim: g.hidden,
                        sign_group_id: i as u64,
                        rot: if s.is_empty() { 1 } else { 128 },
                        block_size: 128,
                    },
                    x,
                    s,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        // Keep original indices for the deterministic scatter after LPT placement.
        jobs.sort_by_key(|(_, j)| std::cmp::Reverse(j.cost()));
        let (ids, mut work): (Vec<_>, Vec<_>) = jobs.into_iter().unzip();
        self.place(&mut work);
        let mut order: Vec<_> = (0..work.len()).collect();
        order.sort_by_key(|&i| {
            let e = work[i].expert;
            (
                e.gate.plan.code as u32,
                e.up.plan.code as u32,
                e.down.plan.code as u32,
            )
        });
        let run = |tid| {
            for &i in &order {
                let job = &work[i];
                if job.worker == tid {
                    let _ = job.result.set(job.execute(&inputs, batch));
                }
            }
        };
        if let Some(pool) = self.pool {
            pool.run(|ctx| run(ctx.tid));
        } else {
            run(0);
        }
        order.sort_by_key(|&i| ids[i]);
        for i in order {
            let job = &mut work[i];
            let values = job.result.take().ok_or_else(invalid)??;
            for (&(t, weight), row) in job.rows.iter().zip(values.chunks_exact(g.hidden)) {
                for (a, b) in residual[t * g.hidden..].iter_mut().zip(row) {
                    *a += weight * b;
                }
            }
        }
        Ok(())
    }
}
