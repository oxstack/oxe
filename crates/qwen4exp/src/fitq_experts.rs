//! Flat native FITQ execution. The packed streams never enter the GGUF Vault.
#[cfg(target_os = "linux")]
use crate::fitq_ple::{direct, Reader};
use crate::{
    fitq_admission::FitqExpertResidency,
    fitq_model::{invalid, Matrix, Views},
};
use fitq::{
    activation::{Activation128, ActivationCache, ActivationKey},
    code::CodeId,
    cpu::{Backend, Projection},
    descriptor::ExpertProjDesc,
};
use std::io::Result;

pub fn backend(code: CodeId, t: usize) -> Backend {
    #[cfg(target_arch = "aarch64")]
    if code == CodeId::Fq2p5 && t >= 8 && std::arch::is_aarch64_feature_detected!("i8mm") {
        return Backend::I8mm;
    }
    let _ = (code, t);
    Backend::Sdot
}
fn cost(m: &Matrix<'_>) -> u64 {
    m.weights.len() as u64
        * match m.plan.code {
            CodeId::Fq3p5 => 6079,
            CodeId::Fq6 => 7848,
            _ => 9490,
        }
}
pub(crate) fn prepare(m: &Matrix<'_>, x: &[f32]) -> Result<Vec<Activation128>> {
    let k = m.plan.k;
    let tokens = x.len() / k;
    if !(1..=2048).contains(&tokens) || tokens * k != x.len() {
        return Err(invalid());
    }
    let mut cache = ActivationCache::default();
    let mut chunks = Vec::new();
    for (id, rows) in x.chunks(16 * k).enumerate() {
        let key = ActivationKey {
            activation_id: id as u64,
            dim: k,
            sign_group_id: 0,
            rot: m.desc.rot_in as usize,
            block_size: 128,
        };
        chunks.push(cache.prepare(key, rows, m.signs)?.to_vec());
    }
    let mut out = Vec::with_capacity(x.len() / 128);
    for b in 0..k / 128 {
        for chunk in &chunks {
            let count = chunk.len() / (k / 128);
            out.extend_from_slice(&chunk[b * count..][..count]);
        }
    }
    Ok(out)
}
/// Persistent pinned team supplied by the caller. Sysfs is consulted once, not per layer.
pub struct CpuTeam<'a> {
    pub(super) pool: &'a sched::Pool,
    domains: Vec<Vec<usize>>,
}
pub fn quiet_pool(threads: usize) -> Result<sched::Pool> {
    if !(1..=64).contains(&threads) {
        return Err(invalid());
    }
    let cpus = sched::placement::quiet_decode_team(threads).unwrap_or_else(|| {
        sched::online_allowed_cpus()
            .into_iter()
            .filter(|&id| id != 0)
            .take(threads)
            .collect()
    });
    if cpus.len() != threads || cpus.contains(&0) {
        return Err(std::io::Error::other("insufficient quiet compute cores"));
    }
    sched::Pool::new(&cpus, std::time::Duration::from_micros(50))
}
impl<'a> CpuTeam<'a> {
    pub fn new(pool: &'a sched::Pool) -> Result<Self> {
        let mut groups = std::collections::BTreeMap::<_, Vec<_>>::new();
        for (slot, &cpu) in pool.cpus().iter().enumerate() {
            let id = sched::placement::read_l2_cluster_from_sysfs(
                std::path::Path::new("/sys/devices/system/cpu"),
                cpu,
            )
            .ok_or_else(invalid)?;
            groups.entry(id).or_default().push(slot);
        }
        Ok(Self {
            pool,
            domains: groups.into_values().collect(),
        })
    }
    fn shard(&self, order: &[usize], rows: &[[Matrix<'_>; 3]]) -> Vec<Vec<usize>> {
        let mut tasks = vec![vec![]; self.pool.nthreads()];
        let mut load = vec![0u64; tasks.len()];
        let mut total = vec![0u64; self.domains.len()];
        let mut sorted = order.to_vec();
        let weight = |e: usize| rows[e].iter().map(cost).sum::<u64>();
        sorted.sort_by_key(|&e| std::cmp::Reverse(weight(e)));
        for e in sorted {
            let (d, domain) = self
                .domains
                .iter()
                .enumerate()
                .min_by_key(|(i, cpus)| total[*i] / cpus.len() as u64)
                .unwrap();
            let &slot = domain.iter().min_by_key(|&&i| load[i]).unwrap();
            tasks[slot].push(e);
            load[slot] += weight(e);
            total[d] += weight(e);
        }
        for task in &mut tasks {
            task.sort_by_key(|&e| rows[e][0].plan.code as u32)
        }
        tasks
    }
}
/// CPU accepts up to 16 contiguous rows per input block; HMX accepts a full ubatch.
pub enum Executor<'s, 'b> {
    Cpu,
    CpuTeam(&'s CpuTeam<'b>),
    #[cfg(feature = "npu-prefill")]
    Hexagon(&'s mut oxn::fitq::Staging<'b>),
}
impl Executor<'_, '_> {
    fn run(
        &mut self,
        p: Projection<'_>,
        a: &[Activation128],
        tokens: usize,
        out: &mut [f32],
    ) -> Result<()> {
        // Preverified expert views are demand-paged. Retain the v2 scale
        // contract before dispatch, including the Hexagon path.
        if p.plan.order == fitq::descriptor::TileOrder::InputMajor
            && !p.scales.iter().all(|&s| s.is_normal() && s > 0.)
        {
            return Err(invalid());
        }
        #[cfg(feature = "npu-prefill")]
        if let Self::Hexagon(stage) = self {
            if tokens >= 16 || p.plan.code == CodeId::Fq6 {
                return crate::fitq_npu_prefill::project(stage, &p, tokens, a, out).map(|_| ());
            }
        }
        let mut batch = Vec::with_capacity(p.plan.k / 8);
        for (i, y) in out.chunks_mut(p.plan.n * 16).enumerate() {
            let t = y.len() / p.plan.n;
            let rows = if tokens <= 16 {
                a
            } else {
                batch.clear();
                for block in a.chunks_exact(tokens) {
                    batch.extend_from_slice(&block[i * 16..][..t]);
                }
                &batch
            };
            p.project(rows, y, backend(p.plan.code, t))?;
        }
        Ok(())
    }
    pub fn dense(&mut self, m: &Matrix<'_>, x: &[f32], out: &mut [f32]) -> Result<()> {
        let t = x.len() / m.plan.k;
        if t > 2048 || out.len() != t * m.plan.n {
            return Err(invalid());
        }
        self.run(m.projection(), &prepare(m, x)?, t, out)
    }
}
#[cfg(target_os = "linux")]
struct Pager {
    files: std::sync::Arc<Vec<Option<std::fs::File>>>,
    reader: Reader,
    hot: std::sync::Arc<Vec<Option<Box<[u8]>>>>,
    reads: u64,
}
#[cfg(target_os = "linux")]
impl Pager {
    fn read(&mut self, index: usize, d: ExpertProjDesc, len: usize) -> Result<&[u8]> {
        if let Some(data) = &self.hot[index] {
            return Ok(data);
        }
        let file = self.files[d.shard as usize].as_ref().ok_or_else(invalid)?;
        self.reads += 1;
        self.reader.read(file, d.weights, len)
    }
}
/// Each row is gate, up, down. Expert 256 (when present) is the shared expert.
pub struct Experts<'a> {
    stride: usize,
    descriptors: Vec<[ExpertProjDesc; 3]>,
    matrices: Vec<[Matrix<'a>; 3]>,
    #[cfg(target_os = "linux")]
    pager: Option<Pager>,
    #[cfg(target_os = "linux")]
    workers: Vec<std::sync::Mutex<Pager>>,
}
#[derive(Clone, Copy)]
pub struct Route {
    pub expert: usize,
    pub weight: f32,
}
impl<'a> Experts<'a> {
    pub fn open(
        views: &'a Views<'_>,
        mode: FitqExpertResidency,
        prior: Option<&[f64]>,
    ) -> Result<Self> {
        Self::build(views, mode, prior, 40, 256, 2048, 512)
    }
    pub(crate) fn build(
        views: &'a Views<'_>,
        mode: FitqExpertResidency,
        prior: Option<&[f64]>,
        layers: usize,
        experts: usize,
        k0: usize,
        n0: usize,
    ) -> Result<Self> {
        let mut rows = Vec::with_capacity(layers * (experts + 1));
        for l in 0..layers {
            for e in 0..=experts {
                let name = if e == experts {
                    "shared_expert".to_owned()
                } else {
                    format!("experts.{e}")
                };
                let load = |p: &str| {
                    views.matrix(&format!(
                        "model.language_model.layers.{l}.mlp.{name}.{p}_proj.weight"
                    ))
                };
                let row = [load("gate")?, load("up")?, load("down")?];
                for (m, (k, n)) in row.iter().zip([(k0, n0), (k0, n0), (n0, k0)]) {
                    if m.plan.k != k || m.plan.n != n {
                        return Err(invalid());
                    }
                }
                rows.push(row);
            }
        }
        Self::from_rows(views, rows, mode, prior, experts + 1)
    }
    pub(crate) fn from_rows(
        views: &Views<'_>,
        matrices: Vec<[Matrix<'a>; 3]>,
        mode: FitqExpertResidency,
        prior: Option<&[f64]>,
        stride: usize,
    ) -> Result<Self> {
        let descriptors = matrices
            .iter()
            .map(|r| r.each_ref().map(|m| m.desc))
            .collect();
        let result = Self {
            stride,
            descriptors,
            matrices,
            #[cfg(target_os = "linux")]
            pager: None,
            #[cfg(target_os = "linux")]
            workers: vec![],
        };
        let FitqExpertResidency::Streamed { mut hot_bytes } = mode else {
            return Ok(result);
        };
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (views, prior, &mut hot_bytes);
            Err(invalid())
        }
        #[cfg(target_os = "linux")]
        {
            let mut result = result;
            let count = views.shard_count()?;
            if count > 256 || hot_bytes > 6 << 30 || hot_bytes == 0 {
                return Err(invalid());
            }
            let mut files: Vec<_> = (0..count).map(|_| None).collect();
            let mut hot = vec![None; result.matrices.len() * 3];
            let mut order: Vec<_> = (0..result.matrices.len())
                .filter(|i| i % stride != stride - 1)
                .collect();
            if let Some(scores) = prior {
                if scores.len() != order.len() || !scores.iter().all(|x| x.is_finite() && *x >= 0.)
                {
                    return Err(invalid());
                }
                let score = |i: usize| scores[i - i / stride];
                order.sort_by(|a, b| score(*b).total_cmp(&score(*a)));
            }
            for i in order {
                let row = &result.matrices[i];
                let bytes = row.iter().map(|m| m.weights.len() as u64).sum::<u64>();
                for (j, m) in row.iter().enumerate() {
                    let slot = &mut files[m.desc.shard as usize];
                    if slot.is_none() {
                        *slot = Some(direct(&views.path(m.desc.shard)?)?)
                    }
                    if bytes <= hot_bytes {
                        hot[i * 3 + j] = Some(m.weights.into())
                    }
                }
                hot_bytes = hot_bytes.saturating_sub(bytes);
            }
            result.pager = Some(Pager {
                files: files.into(),
                hot: hot.into(),
                reader: Reader::new()?,
                reads: 0,
            });
            Ok(result)
        }
    }
    pub fn descriptors(&self) -> &[[ExpertProjDesc; 3]] {
        &self.descriptors
    }
    #[cfg(target_os = "linux")]
    pub fn cold_reads(&self) -> u64 {
        self.pager.as_ref().map_or(0, |p| p.reads)
            + self
                .workers
                .iter()
                .map(|p| p.lock().unwrap().reads)
                .sum::<u64>()
    }
    /// Expert-first execution and logical-order reduction. Route rows include
    /// the shared gate as a separate final contribution, not a top-k probability.
    pub fn forward(
        &mut self,
        exec: &mut Executor<'_, '_>,
        layer: usize,
        x: &[f32],
        routes: &[&[Route]],
        out: &mut [f32],
    ) -> Result<()> {
        if layer >= 40 || !(1..=2048).contains(&routes.len()) || out.len() != x.len() {
            return Err(invalid());
        }
        let start = layer * self.stride;
        let rows = self
            .matrices
            .get(start..)
            .filter(|v| !v.is_empty())
            .ok_or_else(invalid)?;
        let k = rows[0][0].plan.k;

        let t = routes.len();
        if x.len() != t * k {
            return Err(invalid());
        }
        let mut buckets = vec![Vec::new(); rows.len().min(self.stride)];
        let mut slots = 0;
        for (token, route) in routes.iter().enumerate() {
            if !(1..=9).contains(&route.len()) {
                return Err(invalid());
            }
            for r in *route {
                if !r.weight.is_finite() || r.weight < 0. {
                    return Err(invalid());
                }
                let bucket = buckets.get_mut(r.expert).ok_or_else(invalid)?;
                if bucket.last().is_some_and(|&(i, _)| i == token) {
                    return Err(invalid());
                }
                bucket.push((token, slots));
                slots += 1;
            }
        }
        let mut contributions = vec![0.; slots * k];
        let mut order: Vec<_> = (0..buckets.len())
            .filter(|&i| !buckets[i].is_empty())
            .collect();
        order.sort_by_key(|&i| {
            (
                rows[i][0].plan.code as u32,
                std::cmp::Reverse(rows[i].iter().map(cost).sum::<u64>()),
            )
        });
        let mut groups: Vec<(&[u8], Vec<Activation128>)> = Vec::new();
        for &e in &order {
            for m in &rows[e][..2] {
                if !groups.iter().any(|(s, _)| *s == m.signs) {
                    if groups.len() >= 2 {
                        return Err(invalid());
                    }
                    groups.push((m.signs, prepare(m, x)?));
                }
            }
        }
        let inputs = Inputs {
            groups: &groups,
            buckets: &buckets,
            t,
        };
        let mut scatter = |e: usize, y: &[f32]| {
            for (&(_, slot), v) in buckets[e].iter().zip(y.chunks_exact(k)) {
                contributions[slot * k..][..k].copy_from_slice(v);
            }
        };
        if let Executor::CpuTeam(team) = exec {
            #[cfg(target_os = "linux")]
            if let Some(pager) = &self.pager {
                // A private bounded DMA buffer/ring per worker; immutable hot
                // weights and file descriptors are shared across the team.
                if team.pool.nthreads() > 64 {
                    return Err(invalid());
                }
                while self.workers.len() < team.pool.nthreads() {
                    self.workers.push(std::sync::Mutex::new(Pager {
                        files: pager.files.clone(),
                        hot: pager.hot.clone(),
                        reader: Reader::new()?,
                        reads: 0,
                    }));
                }
            }
            #[cfg(target_os = "linux")]
            let workers = &self.workers;
            let tasks = team.shard(&order, rows);
            let results: Vec<_> = (0..buckets.len())
                .map(|_| std::sync::OnceLock::new())
                .collect();
            team.pool.run(|ctx| {
                #[cfg(target_os = "linux")]
                let mut pager = workers.get(ctx.tid).map(|p| p.lock().unwrap());
                for &e in &tasks[ctx.tid] {
                    let _ = results[e].set(
                        inputs.run(
                            &mut Executor::Cpu,
                            e,
                            &rows[e],
                            #[cfg(target_os = "linux")]
                            pager
                                .as_deref_mut()
                                .filter(|_| e + 1 != buckets.len())
                                .map(|p| (p, start + e)),
                        ),
                    );
                }
            });
            for (e, slot) in results.into_iter().enumerate() {
                if let Some(result) = slot.into_inner() {
                    scatter(e, &result?)
                }
            }
        } else {
            for e in order {
                #[cfg(target_os = "linux")]
                let cold = if e == self.stride - 1 {
                    None
                } else {
                    self.pager.as_mut().map(|p| (p, start + e))
                };
                let y = inputs.run(
                    exec,
                    e,
                    &rows[e],
                    #[cfg(target_os = "linux")]
                    cold,
                )?;
                scatter(e, &y);
            }
        }
        out.fill(0.);
        let mut values = contributions.chunks_exact(k);
        for (dst, route) in out.chunks_exact_mut(k).zip(routes) {
            for r in *route {
                let v = values.next().ok_or_else(invalid)?;
                if r.weight != 0. {
                    for (d, &z) in dst.iter_mut().zip(v) {
                        *d += r.weight * z;
                    }
                }
            }
        }
        Ok(())
    }
}

struct Inputs<'a> {
    groups: &'a [(&'a [u8], Vec<Activation128>)],
    buckets: &'a [Vec<(usize, usize)>],
    t: usize,
}
impl Inputs<'_> {
    fn run(
        &self,
        exec: &mut Executor<'_, '_>,
        e: usize,
        row: &[Matrix<'_>; 3],
        #[cfg(target_os = "linux")] mut cold: Option<(&mut Pager, usize)>,
    ) -> Result<Vec<f32>> {
        let ids = &self.buckets[e];
        let count = ids.len();
        let (k, n) = (row[0].plan.k, row[0].plan.n);
        let mut gate = vec![0f32; count * n];
        let mut up = vec![0.; count * n];
        let mut y = vec![0.; count * k];
        let mut a = Vec::with_capacity(count * k / 128);
        for (j, m) in row.iter().enumerate() {
            let p = m.projection();
            #[cfg(target_os = "linux")]
            let p = if let Some((pager, index)) = &mut cold {
                Projection {
                    weights: pager.read(*index * 3 + j, m.desc, m.weights.len())?,
                    ..p
                }
            } else {
                p
            };
            if j == 2 {
                for (g, u) in gate.iter_mut().zip(&up) {
                    *g = *g / (1. + (-*g).exp()) * u
                }
                exec.run(p, &prepare(m, &gate)?, count, &mut y)?;
                continue;
            }
            if j == 0 || m.signs != row[0].signs {
                a.clear();
                let (_, group) = self
                    .groups
                    .iter()
                    .find(|(s, _)| *s == m.signs)
                    .ok_or_else(invalid)?;
                for block in group.chunks_exact(self.t) {
                    a.extend(ids.iter().map(|&(token, _)| block[token]));
                }
            }
            exec.run(p, &a, count, if j == 0 { &mut gate } else { &mut up })?;
        }
        Ok(y)
    }
}
