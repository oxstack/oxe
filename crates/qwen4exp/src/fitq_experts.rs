//! Flat native FITQ execution. The packed streams never enter the GGUF Vault.
#[cfg(target_os = "linux")]
use crate::fitq_ple::{direct, Reader};
use crate::{
    fitq_admission::FitqExpertResidency,
    fitq_model::{invalid, Matrix, Views},
};
use fitq::{
    activation::Activation128,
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
#[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
pub(crate) fn prepare(m: &Matrix<'_>, x: &[f32]) -> Result<Vec<Activation128>> {
    let mut out = Vec::new();
    prepare_into(m, x, &mut out)?;
    Ok(out)
}
fn prepare_into(m: &Matrix<'_>, x: &[f32], out: &mut Vec<Activation128>) -> Result<()> {
    let k = m.plan.k;
    if k == 0
        || !k.is_multiple_of(128)
        || !x.len().is_multiple_of(k)
        || !(1..=2048).contains(&(x.len() / k))
        || !matches!(m.desc.rot_in, 1 | 128)
        || m.signs.len() != if m.desc.rot_in == 128 { k / 8 } else { 0 }
    {
        return Err(invalid());
    }
    out.clear();
    out.reserve(x.len() / 128);
    for b in 0..k / 128 {
        let signs = m.signs.as_chunks::<16>().0.get(b);
        for row in x.chunks_exact(k) {
            out.push(Activation128::prepare(
                row[128 * b..][..128].try_into().unwrap(),
                signs,
            )?);
        }
    }
    Ok(())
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
    fn shard(
        &self,
        sorted: &mut [usize],
        rows: &[[Matrix<'_>; 3]],
        buckets: &[Vec<(usize, usize)>],
        tasks: &mut Vec<Vec<usize>>,
    ) {
        tasks.resize_with(self.pool.nthreads(), Vec::new);
        for task in tasks.iter_mut() {
            task.clear();
        }
        let mut load = [0u64; 64];
        let mut total = [0u64; 64];
        let weight =
            |e: usize| rows[e].iter().map(cost).sum::<u64>() * buckets[e].len().div_ceil(4) as u64;
        sorted.sort_unstable_by_key(|&e| std::cmp::Reverse(weight(e)));
        for &e in sorted.iter() {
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
        for task in tasks {
            task.sort_unstable_by_key(|&e| rows[e][0].plan.code as u32)
        }
    }
}
/// Divide a mutable slice into disjoint whole groups, borrowing only until the pool joins.
pub(super) fn parallel<T: Send>(
    team: Option<&CpuTeam<'_>>,
    data: &mut [T],
    unit: usize,
    f: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    use std::sync::Mutex;
    let Some(team) = team.filter(|t| t.pool.nthreads() > 1 && data.len() > unit) else {
        return f(0, data);
    };
    let count = data.len().div_ceil(unit);
    let active = count.min(team.pool.nthreads()).min(64);
    type Partition<'a, T> = Mutex<Option<(usize, &'a mut [T])>>;
    let mut chunks: [Partition<'_, T>; 64] = std::array::from_fn(|_| Mutex::new(None));
    let mut rest = data;
    let mut off = 0;
    for (i, slot) in chunks[..active].iter_mut().enumerate() {
        let len = ((count / active + usize::from(i < count % active)) * unit).min(rest.len());
        let (part, tail) = rest.split_at_mut(len);
        *slot.get_mut().unwrap() = Some((off, part));
        off += len;
        rest = tail;
    }
    let error = Mutex::new(Ok(()));
    team.pool.run_active(active, |ctx| {
        let (start, part) = chunks[ctx.tid].lock().unwrap().take().unwrap();
        if let Err(e) = f(start, part) {
            *error.lock().unwrap() = Err(e);
        }
    });
    error.into_inner().unwrap()
}

thread_local! {
    static COLUMNS:std::cell::RefCell<Vec<f32>>=const {std::cell::RefCell::new(Vec::new())};
    static ACTIVATIONS:std::cell::RefCell<Vec<Activation128>>=const {std::cell::RefCell::new(Vec::new())};
}
/// Keep each worker's output compact for the full reduction. At T=1 the
/// partitions already match the destination layout and need no copy.
pub(super) fn columns(
    team: Option<&CpuTeam<'_>>,
    y: &mut [f32],
    unit: usize,
    t: usize,
    in_place: bool,
    f: impl Fn(usize, &mut [f32]) -> Result<()> + Sync,
) -> Result<()> {
    if t == 1 {
        return parallel(team, y, unit, f);
    }
    let n = y.len() / t;
    if team.is_none() || n <= unit {
        return f(0, y);
    }
    COLUMNS.with_borrow_mut(|tmp| {
        tmp.resize(y.len(), 0.);
        parallel(team, tmp, unit * t, |off, dst| {
            let start = off / t;
            // GDN reads its projected gates before replacing them. Ordinary
            // projections overwrite every lane and can skip this gather.
            if in_place {
                let width = dst.len() / t;
                for (src, row) in y.chunks_exact(n).zip(dst.chunks_exact_mut(width)) {
                    row.copy_from_slice(&src[start..][..width]);
                }
            }
            f(start, dst)
        })?;
        let count = n.div_ceil(unit);
        let active = count.min(team.unwrap().pool.nthreads()).min(64);
        let mut off = 0;
        for i in 0..active {
            let width = ((count / active + usize::from(i < count % active)) * unit).min(n - off);
            for (row, src) in y
                .chunks_exact_mut(n)
                .zip(tmp[off * t..].chunks_exact(width))
            {
                row[off..off + width].copy_from_slice(src);
            }
            off += width;
        }
        Ok(())
    })
}
/// CPU accepts up to 16 contiguous rows per input block; HMX accepts a full ubatch.
pub enum Executor<'s, 'b> {
    Cpu,
    CpuTeam(&'s CpuTeam<'b>),
    #[cfg(feature = "npu-prefill")]
    Hybrid(&'s CpuTeam<'b>, &'s mut oxn::fitq::Staging<'b>),
    #[cfg(feature = "npu-prefill")]
    Hexagon(&'s mut oxn::fitq::Staging<'b>),
}
impl Executor<'_, '_> {
    pub(super) fn team(&self) -> Option<&CpuTeam<'_>> {
        match self {
            Self::CpuTeam(t) => Some(t),
            #[cfg(feature = "npu-prefill")]
            Self::Hybrid(t, _) => Some(t),
            _ => None,
        }
    }
    fn run(
        &mut self,
        p: Projection<'_>,
        a: &[Activation128],
        tokens: usize,
        out: &mut [f32],
    ) -> Result<()> {
        // Preverified expert views are demand-paged. Retain the v2 scale
        // contract before dispatch, including the Hexagon path.
        let validate = |scales: &[f32]| {
            if p.plan.order == fitq::descriptor::TileOrder::InputMajor
                && !scales.iter().all(|&s| s.is_normal() && s > 0.)
            {
                return Err(invalid());
            }
            Ok(())
        };
        #[cfg(feature = "npu-prefill")]
        if let Self::Hexagon(stage) | Self::Hybrid(_, stage) = self {
            if tokens >= 16 {
                validate(p.scales)?;
                return crate::fitq_npu_prefill::project(stage, &p, tokens, a, out).map(|_| ());
            }
        }
        let mut batch = Vec::new();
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
            let be = backend(p.plan.code, t);
            if p.plan.n < 256 || self.team().is_none() {
                if i == 0 {
                    validate(p.scales)?;
                }
                p.project(rows, y, be)?;
                continue;
            }
            let unit = if p.out_signs.is_some() { 128 } else { 16 };
            columns(self.team(), y, unit, t, false, |start, dst| {
                if i == 0 {
                    validate(&p.scales[start..][..dst.len() / t])?;
                }
                p.project_range(start, dst.len() / t, rows, dst, be)
            })?;
        }
        Ok(())
    }
    pub fn dense(&mut self, m: &Matrix<'_>, x: &[f32], out: &mut [f32]) -> Result<()> {
        let t = x.len() / m.plan.k;
        if t > 2048 || out.len() != t * m.plan.n {
            return Err(invalid());
        }
        ACTIVATIONS.with_borrow_mut(|a| {
            prepare_into(m, x, a)?;
            self.run(m.projection(), a, t, out)
        })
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
    buckets: Vec<Vec<(usize, usize)>>,
    contributions: Vec<f32>,
    order: Vec<usize>,
    tasks: Vec<Vec<usize>>,
    groups: Vec<(&'a [u8], Vec<Activation128>)>,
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
            buckets: Vec::new(),
            contributions: Vec::new(),
            order: Vec::new(),
            tasks: Vec::new(),
            groups: Vec::new(),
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
        let buckets = &mut self.buckets;
        buckets.resize_with(rows.len().min(self.stride), Vec::new);
        for b in buckets.iter_mut() {
            b.clear();
        }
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
        let contributions = &mut self.contributions;
        contributions.resize(slots * k, 0.);
        let order = &mut self.order;
        order.clear();
        order.extend((0..buckets.len()).filter(|&i| !buckets[i].is_empty()));
        let groups = &mut self.groups;
        let mut used = 0;
        for &e in order.iter() {
            for m in &rows[e][..2] {
                if !groups[..used].iter().any(|(s, _)| *s == m.signs) {
                    if used == 2 {
                        return Err(invalid());
                    }
                    if groups.len() == used {
                        groups.push((m.signs, Vec::new()));
                    }
                    groups[used].0 = m.signs;
                    prepare_into(m, x, &mut groups[used].1)?;
                    used += 1;
                }
            }
        }
        let inputs = Inputs {
            groups: &groups[..used],
            buckets,
            t,
        };
        let mut scatter = |e: usize, y: &[f32]| {
            for (&(_, slot), v) in buckets[e].iter().zip(y.chunks_exact(k)) {
                contributions[slot * k..][..k].copy_from_slice(v);
            }
        };
        #[cfg(feature = "npu-prefill")]
        if let Executor::Hybrid(_, stage) = exec {
            #[cfg(target_os = "linux")]
            if self.pager.is_some() {
                return Err(invalid());
            }
            let hot: Vec<_> = order
                .iter()
                .copied()
                .filter(|&e| buckets[e].len() >= 16)
                .collect();
            order.retain(|&e| buckets[e].len() < 16);
            // Bound both padded input panels and concatenated output by staging capacity.
            let mut rest = &hot[..];
            while !rest.is_empty() {
                let mut count = 0;
                let mut padded = 0;
                for &e in rest.iter().take(32) {
                    padded += buckets[e].len().next_multiple_of(64);
                    if padded > 2048 {
                        break;
                    }
                    count += 1;
                }
                let batch = &rest[..count];
                let mut data = Vec::new();
                for &e in batch {
                    let m = &rows[e][0];
                    if m.signs != rows[e][1].signs {
                        return Err(invalid());
                    }
                    let (_, group) = inputs
                        .groups
                        .iter()
                        .find(|(s, _)| *s == m.signs)
                        .ok_or_else(invalid)?;
                    let mut act = Vec::with_capacity(k * buckets[e].len());
                    let mut alpha = Vec::with_capacity(act.capacity() / 128);
                    for &(token, _) in &buckets[e] {
                        for block in group.chunks_exact(t) {
                            act.extend_from_slice(&block[token].q);
                            alpha.push(block[token].scale);
                        }
                    }
                    data.push((act, alpha));
                }
                let experts = batch
                    .iter()
                    .zip(&data)
                    .map(|(&e, (act, alpha))| crate::fitq_npu_prefill::expert(&rows[e], act, alpha))
                    .collect::<Result<Vec<_>>>()?;
                let mut result = vec![0.; data.iter().map(|(a, _)| a.len()).sum()];
                stage
                    .moe(k, rows[0][0].plan.n, &experts, &mut result)
                    .map_err(std::io::Error::other)?;
                let mut off = 0;
                for &e in batch {
                    let len = buckets[e].len() * k;
                    scatter(e, &result[off..off + len]);
                    off += len;
                }
                rest = &rest[count..];
            }
        }
        if let Some(team) = exec.team() {
            if team.pool.nthreads() > 64 {
                return Err(invalid());
            }
            #[cfg(target_os = "linux")]
            if let Some(pager) = &self.pager {
                // A private bounded DMA buffer/ring per worker; immutable hot
                // weights and file descriptors are shared across the team.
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
            let tasks = &mut self.tasks;
            team.shard(order, rows, buckets, tasks);
            let output = std::sync::Mutex::new(scatter);
            let error = std::sync::Mutex::new(Ok(()));
            if !order.is_empty() {
                team.pool.run(|ctx| {
                    #[cfg(target_os = "linux")]
                    let mut pager = workers.get(ctx.tid).map(|p| p.lock().unwrap());
                    for &e in &tasks[ctx.tid] {
                        if let Err(err) = inputs.run(
                            &mut Executor::Cpu,
                            e,
                            &rows[e],
                            |y| output.lock().unwrap()(e, y),
                            #[cfg(target_os = "linux")]
                            pager
                                .as_deref_mut()
                                .filter(|_| e + 1 != buckets.len())
                                .map(|p| (p, start + e)),
                        ) {
                            *error.lock().unwrap() = Err(err);
                            break;
                        }
                    }
                });
                error.into_inner().unwrap()?;
            }
        } else {
            for &e in order.iter() {
                #[cfg(target_os = "linux")]
                let cold = if e == self.stride - 1 {
                    None
                } else {
                    self.pager.as_mut().map(|p| (p, start + e))
                };
                inputs.run(
                    exec,
                    e,
                    &rows[e],
                    |y| scatter(e, y),
                    #[cfg(target_os = "linux")]
                    cold,
                )?;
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
#[derive(Default)]
struct Scratch {
    gate: Vec<f32>,
    up: Vec<f32>,
    y: Vec<f32>,
    a: Vec<Activation128>,
}
thread_local! {static WORK:std::cell::RefCell<Scratch>=std::cell::RefCell::default();}
impl Inputs<'_> {
    fn run(
        &self,
        exec: &mut Executor<'_, '_>,
        e: usize,
        row: &[Matrix<'_>; 3],
        scatter: impl FnOnce(&[f32]),
        #[cfg(target_os = "linux")] mut cold: Option<(&mut Pager, usize)>,
    ) -> Result<()> {
        WORK.with_borrow_mut(|Scratch { gate, up, y, a }| {
            let ids = &self.buckets[e];
            let count = ids.len();
            let (k, n) = (row[0].plan.k, row[0].plan.n);
            gate.resize(count * n, 0.);
            up.resize(count * n, 0.);
            y.resize(count * k, 0.);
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
                    for (g, u) in gate.iter_mut().zip(up.iter()) {
                        *g = *g / (1. + (-*g).exp()) * u
                    }
                    prepare_into(m, gate, a)?;
                    exec.run(p, a, count, y)?;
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
                exec.run(p, a, count, if j == 0 { gate } else { up })?;
            }
            scatter(y);
            Ok(())
        })
    }
}
