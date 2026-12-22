//! A dedicated coordinator owns worker zero so opening a model leaves the
//! caller's affinity intact. Parallel jobs only write disjoint output slices.
use super::*;
use crate::dispatch;
use fitq::{
    activation::Activation128,
    cpu::{Backend, Projection},
};
use std::sync::Mutex;

#[derive(Default)]
pub(super) struct Scratch {
    pub scales: Row,
    pub blocks: Vec<Activation128>,
    pub output: Row,
    pub groups: [Vec<Activation128>; 10],
    pub up: Row,
    pub columns: Row,
}
#[derive(Default)]
struct Expert {
    scales: Row,
    up: Row,
    down: Row,
    gathered: Batch,
    input: Vec<Activation128>,
    hidden: Vec<Activation128>,
    error: Option<Error>,
}
#[derive(Default)]
struct Work {
    jobs: Vec<Expert>,
    order: Vec<(usize, usize)>,
    positions: Vec<usize>,
}
pub(super) struct Team {
    pub(super) coordinator: rayon::ThreadPool,
    width: usize,
    pub scratch: Mutex<Scratch>,
    experts: Mutex<Work>,
}
pub struct Routes {
    pub ids: [usize; 10],
    pub weights: [f32; 10],
    pub z: Row,
}
impl Team {
    pub fn new() -> Result<Self> {
        let env_threads = std::env::var("OXE_NEMO_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| (1..=64).contains(&n));
        let cpus = match env_threads {
            Some(n) => {
                let mut list = sched::online_allowed_cpus();
                list.truncate(n);
                list
            }
            None => {
                let allowed = sched::online_allowed_cpus();
                let width = allowed.len().min(18);
                sched::placement::quiet_decode_team(width).unwrap_or_else(|| {
                    let mut list = allowed;
                    list.truncate(width);
                    list
                })
            }
        };
        if cpus.is_empty() {
            return Err(invalid());
        }
        let coordinator = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .map_err(Error::other)?;
        coordinator
            .install(|| dispatch::start(&cpus))
            .map_err(Error::other)?;
        Ok(Self {
            coordinator,
            width: cpus.len(),
            scratch: Mutex::default(),
            experts: Mutex::new(Work {
                jobs: (0..cpus.len()).map(|_| Expert::default()).collect(),
                ..Work::default()
            }),
        })
    }
    pub fn project(
        &self,
        p: &Projection<'_>,
        a: &[Activation128],
        out: &mut Row,
        columns: &mut Row,
    ) -> Result<()> {
        let rows = a.len() / (p.plan.k / 128);
        let n = p.plan.n;
        let tile = if p.out_signs.is_some() { 128 } else { 16 };
        out.resize(rows * n, 0.);
        let backend = Backend::Auto;
        if self.width == 1 || n <= tile || rows * n * p.plan.k < 262144 {
            return p.project_range(0, n, a, out, backend);
        }
        let width = (n / tile).div_ceil(self.width) * tile;
        columns.resize(rows * n, 0.);
        let error = Mutex::new(None);
        self.coordinator.install(|| {
            dispatch::chunks(columns, width * rows, 1, |i, dst| {
                if let Err(e) = p.project_range(i * width, dst.len() / rows, a, dst, backend) {
                    *error.lock().unwrap() = Some(e);
                }
            })
        });
        if let Some(e) = error.into_inner().unwrap() {
            return Err(e);
        }
        for (i, part) in columns.chunks(width * rows).enumerate() {
            let len = part.len() / rows;
            for (y, x) in out.chunks_exact_mut(n).zip(part.chunks_exact(len)) {
                y[i * width..][..len].copy_from_slice(x);
            }
        }
        Ok(())
    }
    pub fn attention(&self, kv: &Kv, s: Shape, q: &mut Batch, iq: &Batch, ip: &Batch) {
        if q.len() < 2 || kv.len(s) > 8192 {
            // The long-context index scan already parallelizes over keys.
            kv.decode_attention(s, q, iq, ip, &mut Default::default(), &[]);
            return;
        }
        let start = kv.len(s) - q.len();
        self.coordinator.install(|| {
            dispatch::chunks(q, 1, 1, |i, row| {
                kv.decode_attention_tq4::<true>(
                    s,
                    &mut row[0],
                    iq.get(i),
                    ip.get(i),
                    start + i + 1,
                    &mut Default::default(),
                );
            })
        });
    }

    // Sort by expert to share weight reads across up to 16 routed rows.
    // Restore top-10 order before adding any contributions.
    pub fn routed(&self, store: &Store, first: usize, routes: &[Routes]) -> Result<Batch> {
        let mut guard = self.experts.lock().unwrap();
        let Work {
            jobs,
            order,
            positions,
        } = &mut *guard;
        order.clear();
        positions.resize(routes.len() * 10, 0);
        for (t, r) in routes.iter().enumerate() {
            for (rank, &id) in r.ids.iter().enumerate() {
                if r.weights[rank] != 0. {
                    order.push((id, t * 10 + rank));
                }
            }
        }
        let count = order.len();
        order.sort_unstable();

        for (i, &(_, index)) in order.iter().enumerate() {
            positions[index] = i;
        }
        let per = count.div_ceil(self.width).max(1);
        let k = routes[0].z.len();
        self.coordinator.install(|| {
            dispatch::chunks(jobs, 1, 1, |tid, slot| {
                let j = &mut slot[0];
                let start = (tid * per).min(count);
                let tasks = &order[start..(start + per).min(count)];
                j.down.resize(tasks.len() * k, 0.);
                j.error = j.run(store, first, tasks, routes, k).err();
            })
        });
        for job in &mut *jobs {
            if let Some(e) = job.error.take() {
                return Err(e);
            }
        }
        let mut sums = Vec::with_capacity(routes.len());
        for (t, r) in routes.iter().enumerate() {
            let mut sum = vec![0.; k];
            for (rank, &weight) in r.weights.iter().enumerate() {
                if weight == 0. {
                    continue;
                }
                let i = positions[t * 10 + rank];
                for (dst, &v) in sum.iter_mut().zip(&jobs[i / per].down[i % per * k..]) {
                    *dst += v * weight;
                }
            }
            sums.push(finite(sum)?);
        }
        Ok(sums)
    }
}
impl Expert {
    fn run(
        &mut self,
        store: &Store,
        first: usize,
        tasks: &[(usize, usize)],
        routes: &[Routes],
        k: usize,
    ) -> Result<()> {
        let mut start = 0;
        while start < tasks.len() {
            let expert = tasks[start].0;
            let count = tasks[start..]
                .iter()
                .take(16)
                .take_while(|x| x.0 == expert)
                .count();
            let id = first + expert * 2;
            if self.gathered.len() < count {
                self.gathered.resize_with(count, Vec::new);
            }
            for (x, &(_, index)) in self.gathered.iter_mut().zip(&tasks[start..start + count]) {
                x.clone_from(&routes[index / 10].z);
            }
            let p = store.projection(id, &mut self.scales)?;
            prepare(
                &mut self.input,
                &self.gathered[..count],
                p.plan.k,
                store.signs(id)?,
            )?;
            self.up.resize(count * p.plan.n, 0.);
            p.project_range(0, p.plan.n, &self.input, &mut self.up, Backend::Auto)?;
            for x in &mut self.up {
                if !x.is_finite() {
                    return Err(invalid());
                }
                *x = crate::mxfp4::squared_relu(*x);
            }
            let p = store.projection(id + 1, &mut self.scales)?;
            self.hidden.clear();
            let signs = store.signs(id + 1)?.as_chunks::<16>().0;
            for b in 0..p.plan.k / 128 {
                for row in self.up.chunks_exact(p.plan.k) {
                    self.hidden.push(Activation128::prepare(
                        &row.as_chunks::<128>().0[b],
                        signs.get(b),
                    )?);
                }
            }
            p.project_range(
                0,
                p.plan.n,
                &self.hidden,
                &mut self.down[start * k..][..count * k],
                Backend::Auto,
            )?;
            start += count;
        }
        Ok(())
    }
}
pub fn prepare(dst: &mut Vec<Activation128>, rows: &[Row], k: usize, signs: &[u8]) -> Result<()> {
    if rows.iter().any(|x| x.len() != k) || (!signs.is_empty() && signs.len() != k / 8) {
        return Err(invalid());
    }
    dst.clear();
    for b in 0..k / 128 {
        let sign = signs.as_chunks::<16>().0.get(b);
        for row in rows {
            dst.push(Activation128::prepare(&row.as_chunks::<128>().0[b], sign)?);
        }
    }
    Ok(())
}
