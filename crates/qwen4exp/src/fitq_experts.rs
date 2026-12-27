//! Flat native FITQ execution. The packed streams never enter the GGUF Vault.
#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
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

pub fn backend(_code: CodeId, _t: usize) -> Backend {
    Backend::Auto
}
fn cost(m: &Matrix<'_>) -> u64 {
    m.weights.len() as u64
        * match m.plan.code {
            CodeId::T1p5 => 9490 * 5 / 3,
            CodeId::Fq3p5 => 6079,
            CodeId::Fq6 => 7848,
            _ => 9490,
        }
}
pub(super) fn prepare_into(m: &Matrix<'_>, x: &[f32], out: &mut Vec<Activation128>) -> Result<()> {
    prepare_team(None, m, x, out)
}
pub(super) fn prepare_team(
    team: Option<&CpuTeam<'_>>,
    m: &Matrix<'_>,
    x: &[f32],
    out: &mut Vec<Activation128>,
) -> Result<()> {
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
    let t = x.len() / k;
    out.resize(
        x.len() / 128,
        Activation128 {
            q: [0; 128],
            scale: 0.,
            sum: 0,
        },
    );
    parallel(team.filter(|_| t >= 8), out, t, |off, dst| {
        for (i, blocks) in dst.chunks_exact_mut(t).enumerate() {
            let b = off / t + i;
            let signs = m.signs.as_chunks::<16>().0.get(b);
            for (a, row) in blocks.iter_mut().zip(x.chunks_exact(k)) {
                *a = Activation128::prepare(row[128 * b..][..128].try_into().unwrap(), signs)?;
            }
        }
        Ok(())
    })
}
#[cfg(feature = "npu-prefill")]
#[derive(Default)]
struct MoeBuffers {
    act: Vec<i8>,
    alpha: Vec<f32>,
}
#[cfg(feature = "npu-prefill")]
thread_local! {
    static UPLOAD:std::cell::Cell<oxe_core::receipt::CriticalPathLedger>=Default::default();
    static FUSED:std::cell::Cell<[usize;3]>=const{std::cell::Cell::new([0;3])};
}
/// Upload time since the previous read, local to the engine owner.
#[cfg(feature = "npu-prefill")]
pub fn take_upload_ledger() -> oxe_core::receipt::CriticalPathLedger {
    UPLOAD.take()
}
/// Successful fused commands, expert instances and unpadded rows since last read.
#[cfg(feature = "npu-prefill")]
pub fn take_fused_counts() -> [usize; 3] {
    FUSED.take()
}

/// Slot zero is the calling thread. Keep the non-Send FastRPC borrow
/// there while the other slots consume CPU jobs. Neither side may re-enter
/// the team during this dispatch.
#[cfg(feature = "npu-prefill")]
pub(super) fn overlap(
    team: &CpuTeam<'_>,
    device: impl FnOnce() -> Result<()>,
    cpu: impl Fn(usize) -> Result<()> + Sync,
) -> Result<()> {
    use std::sync::{Mutex, OnceLock};
    use std::thread::{current, ThreadId};
    struct Caller<F>(ThreadId, Mutex<Option<F>>);
    // SAFETY: the only accessor checks thread identity before touching F.
    // The wrapper stays on the stack of the creating thread until join.
    unsafe impl<F> Sync for Caller<F> {}
    impl<F: FnOnce() -> Result<()>> Caller<F> {
        fn invoke(&self) -> Result<()> {
            if current().id() != self.0 {
                return Err(invalid());
            }
            self.1.lock().unwrap().take().ok_or_else(invalid)?()
        }
    }
    let caller = Caller(current().id(), Mutex::new(Some(device)));
    let error = OnceLock::new();
    team.pool.run(|ctx| {
        let result = if ctx.tid == 0 {
            caller.invoke().and_then(|_| cpu(ctx.tid))
        } else {
            cpu(ctx.tid)
        };
        if let Err(e) = result {
            let _ = error.set(e);
        }
    });
    error.into_inner().map_or(Ok(()), Err)
}
/// Persistent pinned team supplied by the caller. Sysfs is consulted once, not per layer.
pub struct CpuTeam<'a> {
    pub(super) pool: &'a sched::Pool,
    domains: Vec<Vec<usize>>,
    #[cfg(feature = "npu-prefill")]
    pub(super) hybrid_decode: bool,
}
pub fn quiet_pool(threads: usize) -> Result<sched::Pool> {
    quiet_pool_with_spin(threads, std::time::Duration::from_millis(2))
}
pub fn quiet_pool_with_spin(threads: usize, spin: std::time::Duration) -> Result<sched::Pool> {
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
    sched::Pool::new(&cpus, spin)
}
fn check_threads(n: usize) -> Result<()> {
    if !(1..=64).contains(&n) {
        return Err(invalid());
    }
    Ok(())
}

#[cfg(any(
    test,
    any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")),
    feature = "npu-prefill"
))]
fn reserve(space: &mut u64, bytes: u64) -> bool {
    if bytes > *space {
        return false;
    }
    *space -= bytes;
    true
}

#[cfg(feature = "npu-prefill")]
fn budget_routed(
    hot: &mut Vec<usize>,
    shared: usize,
    mut stripes: usize,
    count: impl Fn(usize) -> usize,
) {
    // A deterministic CPU/DSP split keeps placement independent of timing.
    hot.retain(|&e| {
        if e == shared {
            return true;
        }
        let needed = count(e).div_ceil(64);
        if needed > stripes {
            return false;
        }
        stripes -= needed;
        true
    });
}

#[cfg(feature = "npu-prefill")]
fn reserve_expert(
    space: &mut usize,
    w_space: &mut u64,
    tokens: usize,
    packed: usize,
    k: usize,
    ff: usize,
) -> bool {
    // Same three units, row scales, output signs and down input signs as oxn moe_sizes.
    let bytes = packed + 12 + (2 * ff + k) * 33 / 8 + ff / 8;
    let size = tokens.next_multiple_of(64);
    if size > *space || !reserve(w_space, bytes as u64) {
        return false;
    }
    *space -= size;
    true
}
impl<'a> CpuTeam<'a> {
    /// Bind this CPU-only decode pool to strict Hexagon-prefilled KV.
    /// The pool never borrows staging or submits work to Hexagon.
    #[cfg(feature = "npu-prefill")]
    pub fn for_hybrid_decode(mut self) -> Self {
        self.hybrid_decode = true;
        self
    }

    #[cfg(all(test, target_arch = "aarch64"))]
    pub(crate) fn for_test(pool: &'a sched::Pool) -> Self {
        Self {
            pool,
            domains: vec![(0..pool.nthreads()).collect()],
            #[cfg(feature = "npu-prefill")]
            hybrid_decode: false,
        }
    }

    #[cfg(target_os = "macos")]
    pub fn new(pool: &'a sched::Pool) -> Result<Self> {
        check_threads(pool.nthreads())?;
        // Darwin schedules the pool across clusters without CPU pinning.
        Ok(Self {
            pool,
            domains: vec![(0..pool.nthreads()).collect()],
            #[cfg(feature = "npu-prefill")]
            hybrid_decode: false,
        })
    }
    #[cfg(not(target_os = "macos"))]
    pub fn new(pool: &'a sched::Pool) -> Result<Self> {
        check_threads(pool.nthreads())?;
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
            #[cfg(feature = "npu-prefill")]
            hybrid_decode: false,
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
pub(super) struct Parts<T>(pub(super) *mut T);
// SAFETY: access only via the unique worker index below, until join.
unsafe impl<T: Send> Sync for Parts<T> {}
impl<T> Parts<T> {
    pub(super) fn ptr(&self) -> *mut T {
        self.0
    }
}

/// Divide a mutable slice into disjoint whole groups, borrowing only until the pool joins.
pub(super) fn parallel<T: Send>(
    team: Option<&CpuTeam<'_>>,
    data: &mut [T],
    unit: usize,
    f: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    use std::sync::OnceLock;
    let Some(team) = team.filter(|t| t.pool.nthreads() > 1 && data.len() > unit) else {
        return f(0, data);
    };
    let count = data.len().div_ceil(unit);
    let active = count.min(team.pool.nthreads()).min(64);
    let size = data.len();
    let parts = Parts(data.as_mut_ptr());
    let error = OnceLock::new();
    team.pool.run_active(active, |ctx| {
        let boundary = |i: usize| ((count / active * i + i.min(count % active)) * unit).min(size);
        let start = boundary(ctx.tid);
        let end = boundary(ctx.tid + 1);
        // SAFETY: run_active calls once for each distinct tid below active.
        // Boundaries partition data and the synchronous join ends all borrows.
        let dst = unsafe { std::slice::from_raw_parts_mut(parts.ptr().add(start), end - start) };
        if let Err(e) = f(start, dst) {
            let _ = error.set(e);
        }
    });
    error.into_inner().map_or(Ok(()), Err)
}

thread_local! {
    static COLUMNS:std::cell::RefCell<Vec<f32>>=const {std::cell::RefCell::new(Vec::new())};
    static BATCHES:std::cell::RefCell<Vec<Activation128>>=const {std::cell::RefCell::new(Vec::new())};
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
    column_window(team, y, unit, t, 0..y.len() / t, in_place, f)
}

fn project_wide(
    team: Option<&CpuTeam<'_>>,
    a: &[Activation128],
    tokens: usize,
    end: usize,
    unit: usize,
    out: &mut [f32],
    project: impl Fn(usize, &[Activation128], &mut [f32], usize) -> Result<()> + Sync,
) -> Result<()> {
    let n = out.len() / tokens;
    // Pack each 16-row input once. A worker finishes all batches in
    // its column range before moving to the next weight slab.
    BATCHES.with_borrow_mut(|packed| {
        packed.clear();
        for start in (0..tokens).step_by(16) {
            for block in a.chunks_exact(tokens) {
                packed.extend_from_slice(&block[start..tokens.min(start + 16)]);
            }
        }
        let blocks = a.len() / tokens;
        for base in (0..end).step_by(8192) {
            // Cap compact output scratch at 4 MiB even for long prompts.
            for (group, y) in out.chunks_mut(128 * n).enumerate() {
                let rows = y.len() / n;
                column_window(
                    team,
                    y,
                    unit,
                    rows,
                    base..end.min(base + 8192),
                    false,
                    |off, dst| {
                        let width = dst.len() / rows;
                        for (i, chunk) in dst.chunks_mut(16 * width).enumerate() {
                            let t = chunk.len() / width;
                            let start = (group * 128 + i * 16) * blocks;
                            project(base + off, &packed[start..start + t * blocks], chunk, t)?;
                        }
                        Ok(())
                    },
                )?;
            }
        }
        Ok(())
    })
}

fn column_window(
    team: Option<&CpuTeam<'_>>,
    y: &mut [f32],
    unit: usize,
    t: usize,
    window: std::ops::Range<usize>,
    in_place: bool,
    f: impl Fn(usize, &mut [f32]) -> Result<()> + Sync,
) -> Result<()> {
    let stride = y.len() / t;
    let n = window.len();
    if t == 1 {
        return parallel(team, &mut y[window], unit, f);
    }
    if n == stride && (team.is_none() || n <= unit) {
        return f(0, y);
    }
    COLUMNS.with_borrow_mut(|tmp| {
        tmp.resize(n * t, 0.);
        parallel(team, tmp, unit * t, |off, dst| {
            let start = off / t;
            // GDN reads its projected gates before replacing them. Ordinary
            // projections overwrite every lane and can skip this gather.
            if in_place {
                let width = dst.len() / t;
                for (src, row) in y.chunks_exact(stride).zip(dst.chunks_exact_mut(width)) {
                    row.copy_from_slice(&src[window.start + start..][..width]);
                }
            }
            f(start, dst)
        })?;
        let count = n.div_ceil(unit);
        let active = count.min(team.map_or(1, |t| t.pool.nthreads())).min(64);
        parallel(
            team.filter(|_| t >= 16 || n >= 4096),
            y,
            stride,
            |base, part| {
                let mut off = 0;
                for i in 0..active {
                    let width =
                        ((count / active + usize::from(i < count % active)) * unit).min(n - off);
                    let src = &tmp[off * t + base / stride * width..];
                    for (row, src) in part.chunks_exact_mut(stride).zip(src.chunks_exact(width)) {
                        row[window.start + off..][..width].copy_from_slice(src);
                    }
                    off += width;
                }
                Ok(())
            },
        )
    })
}
#[cfg(feature = "npu-prefill")]
fn wide_fq6(p: &Projection<'_>, qfloat: Option<usize>) -> bool {
    p.plan.code == CodeId::Fq6
        && p.plan.order == fitq::descriptor::TileOrder::InputMajor
        && p.plan.n.is_multiple_of(128)
        && p.out_signs.is_some()
        && (qfloat.unwrap_or(4096)..=8192).contains(&p.plan.n)
}

#[cfg(feature = "npu-prefill")]
fn host_fq6() -> bool {
    static HOST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    cfg!(all(target_arch = "aarch64", target_os = "linux"))
        && *HOST.get_or_init(|| std::env::var("OXE_FITQ_HOST_FQ6").as_deref() != Ok("0"))
}

#[cfg(feature = "npu-prefill")]
pub(super) fn hmx_wide(p: &Projection<'_>, qfloat: Option<usize>) -> bool {
    (qfloat.is_some() || !host_fq6()) && wide_fq6(p, qfloat)
}
/// CPU accepts up to 16 contiguous rows per input block; HMX accepts a full ubatch.
pub enum Executor<'s, 'b> {
    Cpu,
    CpuTeam(&'s CpuTeam<'b>),
    #[cfg(feature = "npu-prefill")]
    Hybrid(&'s CpuTeam<'b>, &'s mut oxn::fitq::Staging<'b>),
    #[cfg(feature = "npu-prefill")]
    /// FQ6 prefill at or above the specified output width, with fused hot MoE.
    HybridQFloat(&'s CpuTeam<'b>, &'s mut oxn::fitq::Staging<'b>, usize),
    #[cfg(feature = "npu-prefill")]
    Hexagon(&'s mut oxn::fitq::Staging<'b>),
}
impl<'s, 'b> Executor<'s, 'b> {
    #[cfg(feature = "npu-prefill")]
    pub(super) fn prefill_stream(&mut self, active: bool) {
        if let Self::Hybrid(_, stage) | Self::HybridQFloat(_, stage, _) = self {
            stage.prefill_stream(active);
        }
    }

    /// Strict host FQ6 uses Hexagon scaling order even for tiles in a
    /// shared CPU group. A shorter host range leaves a tail for the DSP.
    #[cfg(all(feature = "npu-prefill", target_arch = "aarch64"))]
    pub(super) fn ordered_host_columns(&self, p: &Projection<'_>, tokens: usize) -> Option<usize> {
        let Self::Hybrid(team, _) = self else {
            return None;
        };
        if tokens < 64 || !host_fq6() || !wide_fq6(p, None) {
            return None;
        }
        let n = p.plan.n;
        // On the eight-core X Plus, offload eight of 64 column tiles
        // so the remaining 56 partition evenly among Oryon workers.
        static SPLIT: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        let split = SPLIT.get_or_init(|| match std::env::var("OXE_FITQ_SPLIT_FQ6") {
            Ok(s) => Some(s == "1"),
            Err(_) => std::env::var_os("OXE_FITQ_HOST_FQ6").map(|_| false),
        });
        let end = match split {
            Some(true) => n - (n / 4 / 128) * 128,
            None if tokens == 2048
                && (p.plan.k, n) == (2048, 8192)
                && team.pool.nthreads() == 8 =>
            {
                n - n / 8
            }
            _ => n,
        };
        Some(end)
    }

    pub(super) fn team(&self) -> Option<&'s CpuTeam<'b>> {
        match self {
            Self::CpuTeam(t) => Some(t),
            #[cfg(feature = "npu-prefill")]
            Self::Hybrid(t, _) | Self::HybridQFloat(t, _, _) => Some(t),
            _ => None,
        }
    }
    fn run(
        &mut self,
        m: &Matrix<'_>,
        p: Projection<'_>,
        a: &[Activation128],
        tokens: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let checked = m.checked()?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(shard) = &m.metal {
            return shard
                .lock()
                .map_err(|_| invalid())?
                .project(&p, a, tokens, out);
        }
        #[cfg(feature = "npu-prefill")]
        if let Self::Hexagon(stage) = self {
            if tokens >= 16 {
                return crate::fitq_npu_prefill::project(stage, &p, tokens, a, out).map(|_| ());
            }
        }
        #[cfg(feature = "npu-prefill")]
        if let Some((team, stage, mode)) = match self {
            Self::Hybrid(team, stage) => Some((*team, stage, None)),
            Self::HybridQFloat(team, stage, min_n) => Some((*team, stage, Some(*min_n))),
            _ => None,
        } {
            if tokens >= 64 && hmx_wide(&p, mode) {
                crate::fitq_npu_prefill::submit(
                    stage,
                    Some(team),
                    &p,
                    tokens,
                    Some(a),
                    mode.is_some(),
                )?;
                return crate::fitq_npu_prefill::wait(stage, Some(team), tokens, out).map(|_| ());
            }
        }
        let unit = if p.out_signs.is_some() { 128 } else { 16 };
        let n = p.plan.n;
        let project = |start, rows: &[Activation128], dst: &mut [f32], t| {
            let be = backend(p.plan.code, t);
            if let Some(v) = checked {
                v.project_range(&p, start, rows, dst, be)
            } else {
                p.project_range(start, dst.len() / t, rows, dst, be)
            }
        };
        if tokens > 16 && n >= 4096 {
            #[cfg(all(feature = "npu-prefill", target_arch = "aarch64"))]
            if let Some(end) = self.ordered_host_columns(&p, tokens) {
                let Self::Hybrid(team, stage) = self else {
                    unreachable!()
                };
                let split = end < n;
                let team = Some(*team);
                if split {
                    crate::fitq_npu_prefill::submit_columns(
                        stage,
                        team,
                        &p,
                        tokens,
                        Some(a),
                        false,
                        end,
                    )?;
                }
                let host = project_wide(team, a, tokens, end, unit, out, |start, rows, dst, t| {
                    p.project_hexagon_order(
                        start,
                        dst.len() / t,
                        rows,
                        dst,
                        backend(p.plan.code, t),
                    )
                });
                if !split {
                    return host;
                }
                // Drain on CPU errors too, before releasing the staging borrow.
                let device = stage.wait_scaled_view().map_err(std::io::Error::other)?;
                host?;
                let width = n - end;
                if device.len() < tokens * width {
                    return Err(invalid());
                }
                return parallel(team, out, n, |off, dst| {
                    let src = &device[off / n * width..];
                    for (row, part) in dst.chunks_exact_mut(n).zip(src.chunks_exact(width)) {
                        row[end..].copy_from_slice(part);
                    }
                    Ok(())
                });
            }
            return project_wide(self.team(), a, tokens, n, unit, out, project);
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
            columns(
                self.team().filter(|_| n >= 256),
                y,
                unit,
                t,
                false,
                |start, dst| project(start, rows, dst, t),
            )?;
        }
        Ok(())
    }
    pub fn dense(&mut self, m: &Matrix<'_>, x: &[f32], out: &mut [f32]) -> Result<()> {
        let t = x.len() / m.plan.k;
        if t > 2048 || out.len() != t * m.plan.n {
            return Err(invalid());
        }
        ACTIVATIONS.with_borrow_mut(|a| {
            prepare_team(self.team(), m, x, a)?;
            self.run(m, m.projection(), a, t, out)
        })
    }
    pub(super) fn dense_prepared(
        &mut self,
        m: &Matrix<'_>,
        a: &[Activation128],
        tokens: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if tokens > 2048 || out.len() != tokens * m.plan.n {
            return Err(invalid());
        }
        self.run(m, m.projection(), a, tokens, out)
    }
}
#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
struct Pager {
    slabs: Option<crate::slru::Slabs>,
    worker_reserve: (usize, usize),
    files: std::sync::Arc<Vec<Option<std::fs::File>>>,
    reader: Reader,
    hot: std::sync::Arc<Vec<Option<Box<[u8]>>>>,
    reads: u64,
}
#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
impl Pager {
    fn ensure_workers(
        &self,
        workers: &mut Vec<std::sync::Mutex<Pager>>,
        count: usize,
    ) -> Result<()> {
        // A private bounded DMA buffer/ring per worker. Immutable hot
        // weights and file descriptors are shared across the team.
        while workers.len() < count {
            let (stride, budget) = self.worker_reserve;
            let suspended = self.slabs.as_ref().is_some_and(|s| s.resident() == 0);
            let slabs = if !suspended && workers.len() < 16 && budget != 0 {
                crate::slru::Slabs::allocate(stride, budget)?
            } else {
                None
            };
            workers.push(std::sync::Mutex::new(Pager {
                slabs,
                worker_reserve: (0, 0),
                files: self.files.clone(),
                hot: self.hot.clone(),
                reader: Reader::new()?,
                reads: 0,
            }));
        }
        Ok(())
    }

    // FITQ2 interleaves scales and streams. Fetch adjacent scales with
    // the first direct read to avoid faulting neighboring weights into RSS.
    fn load<'r>(reader: &'r mut Reader, file: &std::fs::File, m: &Matrix<'_>) -> Result<&'r [u8]> {
        let len = m.weights.len();
        let adjacent = m.plan.order == fitq::descriptor::TileOrder::InputMajor
            && m.desc.weights.checked_add(len as u64) == Some(m.desc.scales)
            && m.checked.get().is_none();
        let bytes = reader.read(
            file,
            m.desc.weights,
            if adjacent {
                len.checked_add(std::mem::size_of_val(m.scales.as_ref()))
                    .ok_or_else(invalid)?
            } else {
                len
            },
        )?;
        if adjacent {
            let values = bytes[len..]
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect();
            let _ = m
                .checked
                .set(Some(fitq::cpu::ValidatedScales::owned(values)?));
        }
        Ok(&bytes[..len])
    }

    fn read(&mut self, index: usize, m: &Matrix<'_>) -> Result<&[u8]> {
        if let Some(data) = &self.hot[index] {
            return Ok(data);
        }
        let file = self.files[m.desc.shard as usize]
            .as_ref()
            .ok_or_else(invalid)?;
        if let Some(slabs) = self.slabs.as_mut().filter(|s| s.resident() != 0) {
            return slabs.read(index, m.weights.len(), |dst| {
                self.reads += 1;
                dst.copy_from_slice(Self::load(&mut self.reader, file, m)?);
                Ok(())
            });
        }
        self.reads += 1;
        Self::load(&mut self.reader, file, m)
    }
}
#[cfg(all(
    feature = "npu-prefill",
    any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))
))]
struct StreamedBatch<'a, 'm> {
    pager: &'a mut Pager,
    batch: &'a [usize],
    rows: &'a [[Matrix<'m>; 3]],
    start: usize,
    stride: usize,
}

#[cfg(all(
    feature = "npu-prefill",
    any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))
))]
impl oxn::fitq::MoeSource for StreamedBatch<'_, '_> {
    fn load(&mut self, expert: usize, projection: usize) -> Result<(&[u8], &[f32])> {
        let e = self.batch[expert];
        let m = &self.rows[e][projection];
        let weights = if e + 1 == self.stride {
            m.weights
        } else {
            self.pager.read((self.start + e) * 3 + projection, m)?
        };
        let scales = m.checked()?.ok_or_else(invalid)?.values();
        Ok((weights, scales))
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
    pub(super) routed_stripes: Option<usize>,
    descriptors: Vec<[ExpertProjDesc; 3]>,
    matrices: Vec<[Matrix<'a>; 3]>,
    #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
    pager: Option<Pager>,
    #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
    workers: Vec<std::sync::Mutex<Pager>>,
}
#[derive(Clone, Copy)]
pub struct Route {
    pub expert: usize,
    pub weight: f32,
}

// Keep the shared expert (256) in a separate lane. Clear buckets lazily
// on first use. Inactive buckets are never visited by the scheduler.
pub(crate) fn scatter_routes(
    routes: &[&[Route]],
    buckets: &mut [Vec<(usize, usize)>],
    order: &mut Vec<usize>,
) -> Result<usize> {
    let mut active = [0u64; 5];
    let mut slots = 0;
    for (token, route) in routes.iter().enumerate() {
        if !(1..=9).contains(&route.len()) {
            return Err(invalid());
        }
        for r in *route {
            if !r.weight.is_finite() || r.weight < 0. || r.expert > 256 {
                return Err(invalid());
            }
            let bucket = buckets.get_mut(r.expert).ok_or_else(invalid)?;
            let lane = &mut active[r.expert / 64];
            let bit = 1u64 << (r.expert % 64);
            if *lane & bit == 0 {
                bucket.clear();
                *lane |= bit;
            } else if bucket.last().is_some_and(|&(i, _)| i == token) {
                return Err(invalid());
            }
            bucket.push((token, slots));
            slots += 1;
        }
    }
    order.clear();
    order.reserve(active.iter().map(|m| m.count_ones() as usize).sum());
    for (lane, mut mask) in active.into_iter().enumerate() {
        while mask != 0 {
            order.push(lane * 64 + mask.trailing_zeros() as usize);
            mask &= mask - 1;
        }
    }
    Ok(slots)
}

#[test]
fn bitmap_matches_naive_scatter() {
    let mut buckets = vec![vec![]; 257];
    let mut order = Vec::new();
    for n in [128, 1, 9, 17, 64] {
        let rows: Vec<[Route; 9]> = (0..n)
            .map(|t| {
                std::array::from_fn(|i| Route {
                    expert: if i == 8 { 256 } else { (t * 31 + i * 63) % 256 },
                    weight: 0.125,
                })
            })
            .collect();
        let routes: Vec<_> = rows.iter().map(|r| r.as_slice()).collect();
        let mut expected = vec![vec![]; 257];
        for (slot, r) in rows.iter().flatten().enumerate() {
            expected[r.expert].push((slot / 9, slot));
        }
        assert_eq!(
            scatter_routes(&routes, &mut buckets, &mut order).unwrap(),
            n * 9
        );
        assert_eq!(
            order,
            (0..257)
                .filter(|&e| !expected[e].is_empty())
                .collect::<Vec<_>>()
        );
        for &e in &order {
            assert_eq!(buckets[e], expected[e]);
        }
    }
    let r = Route {
        expert: 256,
        weight: 1.,
    };
    assert!(scatter_routes(&[&[r, r]], &mut buckets, &mut order).is_err());
}
impl<'a> Experts<'a> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn resident_matrices(&mut self) -> Result<impl Iterator<Item = &mut Matrix<'a>>> {
        if self.pager.is_some() {
            return Err(invalid());
        }
        Ok(self.matrices.iter_mut().flatten())
    }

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
            routed_stripes: None,
            descriptors,
            matrices,
            #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
            pager: None,
            #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
            workers: vec![],
        };
        let FitqExpertResidency::Streamed { mut hot_bytes } = mode else {
            return Ok(result);
        };
        #[cfg(not(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))))]
        {
            let _ = (views, prior, &mut hot_bytes);
            Err(invalid())
        }
        #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
        {
            let mut result = result;
            let count = views.shard_count()?;
            if count > 256 || hot_bytes > 6 << 30 || hot_bytes == 0 {
                return Err(invalid());
            }
            let mut files: Vec<_> = (0..count).map(|_| None).collect();
            let mut reader = Reader::new()?;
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
            // Repartition the existing hot-byte allowance. Never duplicate
            // the full allowance per CPU worker or allocate beyond admission.
            let dynamic = if std::env::var("OXE_EXPERT_SLRU").as_deref() == Ok("1") {
                hot_bytes as usize / 2
            } else {
                0
            };
            hot_bytes -= dynamic as u64;
            let stride_bytes = result
                .matrices
                .iter()
                .flatten()
                .map(|m| m.weights.len())
                .max()
                .ok_or_else(invalid)?;
            for i in order {
                let row = &result.matrices[i];
                let bytes = row.iter().map(|m| m.weights.len() as u64).sum::<u64>();
                let cache = reserve(&mut hot_bytes, bytes);
                for (j, m) in row.iter().enumerate() {
                    let slot = &mut files[m.desc.shard as usize];
                    if slot.is_none() {
                        *slot = Some(direct(&views.path(m.desc.shard)?)?)
                    }
                    if cache {
                        hot[i * 3 + j] = Some(
                            Pager::load(&mut reader, slot.as_ref().ok_or_else(invalid)?, m)?.into(),
                        )
                    }
                }
            }
            result.pager = Some(Pager {
                slabs: crate::slru::Slabs::allocate(stride_bytes, dynamic / 2)?,
                worker_reserve: (stride_bytes, dynamic / 32),
                files: files.into(),
                hot: hot.into(),
                reader,
                reads: 0,
            });
            Ok(result)
        }
    }
    pub fn descriptors(&self) -> &[[ExpertProjDesc; 3]] {
        &self.descriptors
    }
    /// Count guaranteed resident triples. The last lane in each layer is
    /// shared. Evictable per-worker projection slabs aren't reserved experts.
    pub(crate) fn expert_monitor(&self) -> fitq::counters::ExpertMonitor {
        let total = self.stride - 1;
        let layers = self.matrices.len() / self.stride;
        #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
        if let Some(pager) = &self.pager {
            let counts = pager.hot.chunks_exact(self.stride * 3).map(|layer| {
                layer
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .take(total)
                    .filter(|row| row.iter().all(Option::is_some))
                    .count()
            });
            return fitq::counters::ExpertMonitor::new(total, counts);
        }
        fitq::counters::ExpertMonitor::new(total, std::iter::repeat_n(total, layers))
    }
    #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
    pub(crate) fn elastic_slabs(&mut self, allowance: Option<usize>) -> usize {
        let Some(pager) = &mut self.pager else {
            return 0;
        };
        let trim = allowance == Some(0);
        let mut room = allowance.unwrap_or(0);
        let mut visit = |p: &mut Pager| {
            p.slabs
                .as_mut()
                .map_or(0, |s| s.resize_payload(&mut room, trim))
        };
        self.workers.iter_mut().fold(visit(pager), |sum, p| {
            sum.saturating_add(visit(p.get_mut().unwrap()))
        })
    }
    #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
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
        self.forward_with_shared(exec, layer, x, routes, out, None)
    }
    pub(super) fn forward_with_shared(
        &mut self,
        exec: &mut Executor<'_, '_>,
        layer: usize,
        x: &[f32],
        routes: &[&[Route]],
        out: &mut [f32],
        shared: Option<SharedWork<'_>>,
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
        let order = &mut self.order;
        let slots = scatter_routes(routes, buckets, order)?;
        let contributions = &mut self.contributions;
        contributions.resize(slots * k, 0.);
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if rows[0][0].on_metal() {
            return crate::fitq_engine::metal::experts(
                rows,
                order,
                buckets,
                x,
                contributions,
                routes,
                out,
            );
        }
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
                    prepare_team(exec.team(), m, x, &mut groups[used].1)?;
                    used += 1;
                }
            }
        }
        let inputs = Inputs {
            groups: &groups[..used],
            buckets,
            t,
        };
        #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
        let resident = self.pager.is_none();
        #[cfg(not(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))))]
        let resident = true;
        let shard = resident
            && !rows[0][0].on_metal()
            && t <= 8
            && k.is_multiple_of(128)
            && rows[0][0].plan.n.is_multiple_of(128);
        let mut scatter = |e: usize, y: &[f32]| {
            for (&(_, slot), v) in buckets[e].iter().zip(y.chunks_exact(k)) {
                contributions[slot * k..][..k].copy_from_slice(v);
            }
        };
        #[cfg(feature = "npu-prefill")]
        let limit = if t >= 64 && matches!(exec, Executor::Hybrid(..) | Executor::HybridQFloat(..))
        {
            self.routed_stripes
        } else {
            None
        };
        #[cfg(feature = "npu-prefill")]
        let turbo = matches!(exec, Executor::HybridQFloat(..));
        #[cfg(feature = "npu-prefill")]
        if let Executor::Hybrid(team, stage) | Executor::HybridQFloat(team, stage, _) = exec {
            // Overlap a bounded fused batch with the remaining CPU experts. Keep
            // partially occupied M64 stripes and small projections on CPU.
            let mut hot: Vec<_> = order
                .iter()
                .copied()
                .filter(|&e| k >= 1024 && buckets[e].len() >= 64)
                .collect();
            hot.sort_unstable_by_key(|&e| {
                (e + 1 != self.stride, std::cmp::Reverse(buckets[e].len()), e)
            });
            if let Some(limit) = limit {
                budget_routed(&mut hot, self.stride - 1, limit, |e| buckets[e].len());
            }
            // Each command has independent row and weight budgets. A full
            // shared expert occupies its own command at LIMIT.
            let mut batches = Vec::new();
            let mut batch_start = 0;
            while batch_start < hot.len() {
                let mut space = 2048;
                let mut w_space = 64 << 20;
                let mut end = batch_start;
                for &e in &hot[batch_start..] {
                    if !reserve_expert(
                        &mut space,
                        &mut w_space,
                        buckets[e].len(),
                        rows[e].iter().map(|m| m.weights.len()).sum(),
                        k,
                        rows[e][0].plan.n,
                    ) {
                        break;
                    }
                    end += 1;
                    // Keep the shared panel at a stable offset across requests.
                    if e + 1 == self.stride {
                        break;
                    }
                }
                if batch_start == end {
                    return Err(invalid());
                }
                batches.push(&hot[batch_start..end]);
                batch_start = end;
            }
            if !hot.is_empty() {
                order.retain(|e| !hot.contains(e));
                let output = std::sync::Mutex::new(&mut scatter);
                order.sort_unstable_by_key(|&e| {
                    std::cmp::Reverse(cost(&rows[e][0]) * buckets[e].len() as u64)
                });
                #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
                if let Some(pager) = &self.pager {
                    pager.ensure_workers(&mut self.workers, team.pool.nthreads())?;
                }
                #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
                let workers = &self.workers;
                let pending = std::sync::Mutex::new(order.iter());
                let cpu = |_tid: usize| {
                    #[cfg(any(
                        target_os = "linux",
                        all(target_os = "macos", target_arch = "aarch64")
                    ))]
                    let mut pager = workers.get(_tid).map(|p| p.lock().unwrap());
                    loop {
                        let next = pending.lock().unwrap().next();
                        let Some(&e) = next else {
                            return Ok(());
                        };
                        inputs.run(
                            &mut Executor::Cpu,
                            e,
                            &rows[e],
                            |y| output.lock().unwrap()(e, y),
                            #[cfg(any(
                                target_os = "linux",
                                all(target_os = "macos", target_arch = "aarch64")
                            ))]
                            pager
                                .as_deref_mut()
                                .filter(|_| e + 1 != buckets.len())
                                .map(|p| (p, start + e)),
                        )?;
                    }
                };
                let device = || {
                    use oxn::fitq::{MoeBank, MoeSource};
                    static PACK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let packed = *PACK
                        .get_or_init(|| std::env::var("OXE_FITQ_PACK_MOE").as_deref() != Ok("0"));
                    let (mut runner, mut first, second) =
                        stage.moe_banks(layer).map_err(std::io::Error::other)?;
                    let mut consume = |i: usize, bank: &MoeBank<'_>| -> Result<()> {
                        let result = runner.run(bank, turbo).map_err(std::io::Error::other)?;
                        let [calls, experts, count] = FUSED.get();
                        FUSED.set([
                            calls + 1,
                            experts + batches[i].len(),
                            count + result.len() / k,
                        ]);
                        let mut off = 0;
                        for &e in batches[i] {
                            let len = buckets[e].len() * k;
                            output.lock().unwrap()(e, &result[off..off + len]);
                            off += len;
                        }
                        Ok(())
                    };
                    // Only the loader owns this pager. Never hand the owner's
                    // FastRPC handle to a worker or re-enter the CPU team.
                    #[cfg(any(
                        target_os = "linux",
                        all(target_os = "macos", target_arch = "aarch64")
                    ))]
                    let pager = self.pager.as_mut();
                    thread_local! { static MOE: std::cell::RefCell<MoeBuffers> = Default::default(); }
                    let result = MOE.with_borrow_mut(|MoeBuffers { act, alpha }| {
                        #[cfg(any(
                            target_os = "linux",
                            all(target_os = "macos", target_arch = "aarch64")
                        ))]
                        let mut pager = pager;
                        let mut prepare = |i: usize, bank: &mut MoeBank<'_>| -> Result<()> {
                            let batch = batches[i];
                            act.clear();
                            alpha.clear();
                            let mut spans = Vec::with_capacity(batch.len());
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
                                let begin = act.len();
                                for &(token, _) in &buckets[e] {
                                    for block in group.chunks_exact(t) {
                                        act.extend_from_slice(&block[token].q);
                                        alpha.push(block[token].scale);
                                    }
                                }
                                spans.push(begin..act.len());
                            }
                            let experts = batch
                                .iter()
                                .zip(spans)
                                .map(|(&e, span)| {
                                    let scales = &alpha[span.start / 128..span.end / 128];
                                    if resident {
                                        crate::fitq_npu_prefill::expert(
                                            &rows[e], &act[span], scales,
                                        )
                                    } else {
                                        crate::fitq_npu_prefill::streamed_expert(
                                            &rows[e], &act[span], scales,
                                        )
                                    }
                                })
                                .collect::<Result<Vec<_>>>()?;
                            #[cfg(any(
                                target_os = "linux",
                                all(target_os = "macos", target_arch = "aarch64")
                            ))]
                            let mut source = pager.as_deref_mut().map(|pager| StreamedBatch {
                                pager,
                                batch,
                                rows,
                                start,
                                stride: self.stride,
                            });
                            #[cfg(not(any(
                                target_os = "linux",
                                all(target_os = "macos", target_arch = "aarch64")
                            )))]
                            let source: Option<&mut dyn MoeSource> = None;
                            #[cfg(any(
                                target_os = "linux",
                                all(target_os = "macos", target_arch = "aarch64")
                            ))]
                            let source = source.as_mut().map(|s| s as &mut dyn MoeSource);
                            bank.prepare(k, rows[0][0].plan.n, &experts, packed, source)
                        };
                        let mut ledger = UPLOAD.get();
                        let result = if let Some(second) = second {
                            oxe_core::layer_stream::LayerStreamer::from_banks([first, second]).run(
                                batches.len(),
                                &Default::default(),
                                &mut ledger,
                                prepare,
                                &mut consume,
                            )
                        } else {
                            // Compatibility for callers with four slots only.
                            (0..batches.len()).try_for_each(|i| {
                                let begin = std::time::Instant::now();
                                prepare(i, &mut first)?;
                                let ns = begin.elapsed().as_nanos().min(u64::MAX as _) as u64;
                                ledger.storage_only_ns = ledger.storage_only_ns.saturating_add(ns);
                                consume(i, &first)
                            })
                        };
                        UPLOAD.set(ledger);
                        result
                    });
                    let restored = runner.finish().map_err(std::io::Error::other);
                    result.and(restored)
                };
                overlap(team, device, cpu)?;
                order.clear();
            }
        }
        if let Some(team) = exec.team() {
            #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
            if let Some(pager) = &self.pager {
                pager.ensure_workers(&mut self.workers, team.pool.nthreads())?;
            }
            if shard && !order.is_empty() {
                // Start with the heaviest (usually shared) expert.
                order.sort_unstable_by_key(|&e| {
                    std::cmp::Reverse(cost(&rows[e][0]) * buckets[e].len() as u64)
                });
                inputs.sharded(team, order, rows, contributions, shared)?;
            } else if !order.is_empty() {
                use std::sync::atomic::{AtomicUsize, Ordering};
                let output = Parts(contributions.as_mut_ptr());
                let next = AtomicUsize::new(0);
                let tasks = &mut self.tasks;
                if t > 8 {
                    // Keep the prefill scheduler's L2 domain assignment.
                    team.shard(order, rows, buckets, tasks);
                }
                // A streamed projection must consume one full-width tile
                // before the next DMA can reuse that worker's read buffer.
                // Borrow each pager exclusively before entering the pool.
                #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
                let mut readers = {
                    let mut workers = self.workers.iter_mut();
                    std::array::from_fn::<_, 64, _>(|_| {
                        workers.next().map(|p| p.get_mut().unwrap())
                    })
                };
                #[cfg(not(any(
                    target_os = "linux",
                    all(target_os = "macos", target_arch = "aarch64")
                )))]
                let mut readers = [(); 64];
                let active = if t <= 8 {
                    team.pool.nthreads().min(order.len())
                } else {
                    team.pool.nthreads()
                };
                parallel(Some(team), &mut readers[..active], 1, |tid, _reader| {
                    let mut local = 0;
                    loop {
                        let job = if t <= 8 {
                            order.get(next.fetch_add(1, Ordering::Relaxed))
                        } else {
                            let e = tasks[tid].get(local);
                            local += 1;
                            e
                        };
                        let Some(&e) = job else {
                            return Ok(());
                        };
                        inputs.run(
                            &mut Executor::Cpu,
                            e,
                            &rows[e],
                            |y| {
                                // SAFETY: both queues assign each expert exactly
                                // once. scatter_routes assigned unique slots.
                                unsafe { inputs.scatter(&output, e, k, 0, y) };
                            },
                            #[cfg(any(
                                target_os = "linux",
                                all(target_os = "macos", target_arch = "aarch64")
                            ))]
                            _reader[0]
                                .as_deref_mut()
                                .filter(|_| e + 1 != buckets.len())
                                .map(|p| (p, start + e)),
                        )?;
                    }
                })?;
            }
        } else {
            for &e in order.iter() {
                #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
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
                    #[cfg(any(
                        target_os = "linux",
                        all(target_os = "macos", target_arch = "aarch64")
                    ))]
                    cold,
                )?;
            }
        }
        parallel(exec.team().filter(|_| t >= 16), out, k, |off, part| {
            part.fill(0.);
            let first = off / k;
            // The public API also permits fewer than nine routes per row.
            let slot: usize = routes[..first].iter().map(|r| r.len()).sum();
            let mut values = contributions[slot * k..].chunks_exact(k);
            for (dst, route) in part.chunks_exact_mut(k).zip(&routes[first..]) {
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
        })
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
#[cfg(target_arch = "aarch64")]
fn can_pair(gate: &Matrix<'_>, up: &Matrix<'_>, count: usize) -> bool {
    count <= 8
        && gate.plan.n.is_multiple_of(128)
        && gate.plan.k == up.plan.k
        && gate.plan.n == up.plan.n
        && gate.plan.order == up.plan.order
        && gate.desc.rot_in == up.desc.rot_in
        && gate.plan.code == up.plan.code
        && CodeId::RCO.contains(&gate.plan.code)
        && gate.signs == up.signs
        && !gate.on_metal()
        && !up.on_metal()
}

impl Inputs<'_> {
    fn run(
        &self,
        exec: &mut Executor<'_, '_>,
        e: usize,
        row: &[Matrix<'_>; 3],
        scatter: impl FnOnce(&[f32]),
        #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
        mut cold: Option<(&mut Pager, usize)>,
    ) -> Result<()> {
        WORK.with_borrow_mut(|Scratch { gate, up, y, a }| {
            let ids = &self.buckets[e];
            let count = ids.len();
            let (k, n) = (row[0].plan.k, row[0].plan.n);
            y.resize(count * k, 0.);
            #[cfg(all(target_arch = "aarch64", any(target_os = "linux", target_os = "macos")))]
            if cold.is_none() && matches!(exec, Executor::Cpu) && can_pair(&row[0], &row[1], count)
            {
                let [g, u, d] = row;
                g.checked()?;
                u.checked()?;
                if !matches!(d.desc.rot_in, 1 | 128)
                    || d.signs.len() != if d.desc.rot_in == 128 { n / 8 } else { 0 }
                {
                    return Err(invalid());
                }
                let (_, group) = self
                    .groups
                    .iter()
                    .find(|(s, _)| *s == g.signs)
                    .ok_or_else(invalid)?;
                let src = if count == self.t {
                    group.as_slice()
                } else {
                    a.clear();
                    for b in group.chunks_exact(self.t) {
                        a.extend(ids.iter().map(|&(i, _)| b[i]));
                    }
                    a.as_slice()
                };
                BATCHES.with_borrow_mut(|z| {
                    z.resize(count * n / 128, src[0]);
                    for (b, dst) in z.chunks_exact_mut(count).enumerate() {
                        g.projection().gate_up_blocks(
                            &u.projection(),
                            b * 128,
                            src,
                            d.signs.as_chunks::<16>().0.get(b).map(|s| s.as_slice()),
                            dst,
                            backend(g.plan.code, count),
                        )?;
                    }
                    d.tile(0, z, count, y)
                })?;
                scatter(y);
                return Ok(());
            }
            gate.resize(count * n, 0.);
            up.resize(count * n, 0.);
            for (j, m) in row.iter().enumerate() {
                let p = m.projection();
                #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
                let p = if let Some((pager, index)) = &mut cold {
                    Projection {
                        weights: pager.read(*index * 3 + j, m)?,
                        ..m.projection()
                    }
                } else {
                    p
                };
                if j == 2 {
                    for (g, u) in gate.iter_mut().zip(up.iter()) {
                        *g = *g / (1. + (-*g).exp()) * u
                    }
                    prepare_into(m, gate, a)?;
                    exec.run(m, p, a, count, y)?;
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
                exec.run(m, p, a, count, if j == 0 { gate } else { up })?;
            }
            scatter(y);
            Ok(())
        })
    }
}
/// Consume disjoint fixed-size jobs dynamically. The queue index also owns
/// the corresponding output slice until the synchronous pool join.
pub(super) fn steal<T: Send>(
    team: &CpuTeam<'_>,
    data: &mut [T],
    unit: usize,
    f: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    let parts = Parts(data.as_mut_ptr());
    let jobs = data.len() / unit;
    assert!(jobs > 0 && data.len().is_multiple_of(unit));
    steal_jobs(team, jobs, |i| {
        // SAFETY: each index owns one disjoint slice through the pool join.
        let dst = unsafe { std::slice::from_raw_parts_mut(parts.ptr().add(i * unit), unit) };
        f(i, dst)
    })
}

fn steal_jobs(
    team: &CpuTeam<'_>,
    jobs: usize,
    f: impl Fn(usize) -> Result<()> + Sync,
) -> Result<()> {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    };
    let next = AtomicUsize::new(0);
    let error = OnceLock::new();
    team.pool
        .run_active(jobs.min(team.pool.nthreads()), |_| loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= jobs {
                break;
            }
            if let Err(e) = f(i) {
                let _ = error.set(e);
                break;
            }
        });
    error.into_inner().map_or(Ok(()), Err)
}

impl Matrix<'_> {
    pub(super) fn tile(
        &self,
        start: usize,
        a: &[Activation128],
        t: usize,
        dst: &mut [f32],
    ) -> Result<()> {
        let be = backend(self.plan.code, t);
        let p = self.projection();
        if let Some(v) = self.checked()? {
            v.project_range(&p, start, a, dst, be)
        } else {
            p.project_range(start, dst.len() / t, a, dst, be)
        }
    }
}

/// Optional exact MTP work sharing the routed experts' two pool joins.
/// Each job owns 64 intermediate columns or 256 output columns.
pub(super) trait SharedProjection: Sync {
    fn gate_up(&self, start: usize, out: &mut [f32]);
    fn down(&self, x: &[f32], start: usize, out: &mut [f32]);
}
pub(super) struct SharedWork<'a> {
    pub projection: &'a dyn SharedProjection,
    pub hidden: &'a mut Vec<f32>,
    pub output: &'a mut Vec<f32>,
}

impl Inputs<'_> {
    /// # Safety
    /// The caller owns columns start..start+width of every slot in this
    /// bucket, inside an allocation of k floats per slot, until pool join.
    unsafe fn scatter(&self, output: &Parts<f32>, e: usize, k: usize, start: usize, y: &[f32]) {
        let ids = &self.buckets[e];
        let width = y.len() / ids.len();
        assert!(width > 0 && start + width <= k && width * ids.len() == y.len());
        for (&(_, slot), src) in ids.iter().zip(y.chunks_exact(width)) {
            // SAFETY: the slot and column interval are exclusively assigned
            // to this job. The source is separate worker-local scratch.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    output.ptr().add(slot * k + start),
                    width,
                )
            };
        }
    }

    /// One job owns one or two complete down rotations. The second dispatch splits
    /// each expert over disjoint output columns, preserving the original
    /// slot order for the final weighted sum.
    fn sharded(
        &self,
        team: &CpuTeam<'_>,
        order: &[usize],
        rows: &[[Matrix<'_>; 3]],
        contributions: &mut [f32],
        mut shared: Option<SharedWork<'_>>,
    ) -> Result<()> {
        let (k, n) = (rows[0][0].plan.k, rows[0][0].plan.n);
        let t = self.t;
        let blocks = n / 128;
        #[derive(Default)]
        struct Scratch {
            packed: Vec<Activation128>,
            offsets: Vec<([usize; 2], usize)>,
            hidden: Vec<Activation128>,
        }
        thread_local! {static SHARDS:std::cell::RefCell<Scratch>=Default::default();}
        SHARDS.with_borrow_mut(
            |Scratch {
                 packed,
                 offsets,
                 hidden,
             }| {
                packed.clear();
                offsets.clear();
                let mut size = 0;
                for &e in order {
                    let ids = &self.buckets[e];
                    let [gate, up, down] = &rows[e];
                    if !matches!(down.desc.rot_in, 1 | 128)
                        || down.signs.len() != if down.desc.rot_in == 128 { n / 8 } else { 0 }
                        || ids.is_empty()
                        || ids.len() > t
                        || ids.iter().any(|&(_, slot)| slot >= contributions.len() / k)
                    {
                        return Err(invalid());
                    }
                    let mut inputs = [packed.len(); 2];
                    for (i, m) in [gate, up].into_iter().enumerate() {
                        if i == 1 && gate.signs == up.signs {
                            inputs[1] = inputs[0];
                            break;
                        }
                        let group = self
                            .groups
                            .iter()
                            .position(|(s, _)| *s == m.signs)
                            .ok_or_else(invalid)?;
                        if ids.len() == t {
                            // Full buckets already have token order. Reuse the
                            // immutable rotation directly, especially at M1.
                            inputs[i] = group;
                        } else {
                            inputs[i] = packed.len();
                            for b in self.groups[group].1.chunks_exact(t) {
                                packed.extend(ids.iter().map(|&(token, _)| b[token]));
                            }
                        }
                    }
                    offsets.push((inputs, size));
                    size += ids.len() * blocks;
                }
                hidden.resize(size, self.groups[0].1[0]);
                enum GateJob<'a> {
                    Routed(usize, usize, &'a mut [Activation128]),
                    Shared(&'a mut [f32]),
                }
                let mut jobs = Vec::with_capacity(order.len() * blocks + 8);
                let mut rest = &mut hidden[..];
                for (i, &e) in order.iter().enumerate() {
                    let count = self.buckets[e].len();
                    let (head, tail) = rest.split_at_mut(count * blocks);
                    rest = tail;
                    // Amortize the second activation pass when two rotations
                    // fit in the paired strip and leave enough parallel work.
                    let step = if count <= 4
                        && blocks.is_multiple_of(2)
                        && order.len() * 2 >= team.pool.nthreads()
                    {
                        2
                    } else {
                        1
                    };
                    jobs.extend(
                        head.chunks_exact_mut(count * step)
                            .enumerate()
                            .map(|(j, dst)| GateJob::Routed(i, j * step, dst)),
                    );
                }
                let total = jobs.len();
                let gate = shared.as_ref().map(|w| w.projection);
                if let Some(w) = &mut shared {
                    if (t, k, n) != (1, 2048, 512) {
                        return Err(invalid());
                    }
                    if w.hidden.is_empty() {
                        w.hidden.resize(512, 0.);
                        jobs.extend(
                            w.hidden
                                .as_chunks_mut::<64>()
                                .0
                                .iter_mut()
                                .map(|row| GateJob::Shared(row)),
                        );
                    }
                }
                steal(team, &mut jobs, 1, |job, part| {
                    let (i, b, dst) = match &mut part[0] {
                        GateJob::Routed(i, b, dst) => (*i, *b, dst),
                        GateJob::Shared(dst) => {
                            gate.unwrap().gate_up((job - total) * 64, dst);
                            return Ok(());
                        }
                    };
                    let [gate, up, down] = &rows[order[i]];
                    let count = self.buckets[order[i]].len();
                    let width = dst.len() / count * 128;
                    let [g, u] = offsets[i].0;
                    let input = |off: usize| {
                        if count == t {
                            self.groups[off].1.as_slice()
                        } else {
                            &packed[off..][..count * k / 128]
                        }
                    };
                    let signs =
                        (!down.signs.is_empty()).then(|| &down.signs[b * 16..][..width / 8]);
                    #[cfg(target_arch = "aarch64")]
                    if can_pair(gate, up, count) {
                        gate.checked()?;
                        up.checked()?;
                        return gate.projection().gate_up_blocks(
                            &up.projection(),
                            b * 128,
                            input(g),
                            signs,
                            dst,
                            backend(gate.plan.code, count),
                        );
                    }
                    WORK.with_borrow_mut(|s| {
                        s.gate.resize(count * width, 0.);
                        s.up.resize(count * width, 0.);
                        gate.tile(b * 128, input(g), count, &mut s.gate)?;
                        up.tile(b * 128, input(u), count, &mut s.up)?;
                        for (g, u) in s.gate.iter_mut().zip(&s.up) {
                            *g = *g / (1. + (-*g).exp()) * u;
                        }
                        Activation128::prepare_rows(&s.gate, width, signs, dst)
                    })
                })?;
                let width = if k >= 1024 && order.len() >= team.pool.nthreads() {
                    1024
                } else {
                    512.min(k)
                };
                let tiles = k.div_ceil(width);
                let routed = order.len() * tiles;
                let output = Parts(contributions.as_mut_ptr());
                let shared = shared.map(|w| {
                    w.output.resize(2048, 0.);
                    (w.projection, &*w.hidden, Parts(w.output.as_mut_ptr()))
                });
                steal_jobs(team, routed + 8 * usize::from(shared.is_some()), |job| {
                    if job >= routed {
                        let (projection, hidden, shared_dst) = shared.as_ref().unwrap();
                        let start = (job - routed) * 256;
                        // SAFETY: eight unique job indices cover 2048 floats.
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(shared_dst.ptr().add(start), 256)
                        };
                        projection.down(hidden, start, dst);
                        return Ok(());
                    }
                    let i = job / tiles;
                    let e = order[i];
                    let count = self.buckets[e].len();
                    let a = &hidden[offsets[i].1..][..count * blocks];
                    let start = job % tiles * width;
                    WORK.with_borrow_mut(|s| {
                        s.y.resize(count * width.min(k - start), 0.);
                        rows[e][2].tile(start, a, count, &mut s.y)?;
                        // SAFETY: scatter_routes assigns one unique slot per
                        // route, checked above. Atomic fetch_add assigns each
                        // (expert, column tile) once, and the pool joins here.
                        unsafe { self.scatter(&output, e, k, start, &s.y) };
                        Ok(())
                    })
                })?;
                Ok(())
            },
        )
    }
}

#[cfg(all(test, target_arch = "aarch64", target_os = "linux"))]
pub(super) struct MatrixFixture {
    weights: Vec<u8>,
    signs: [u8; 1152],
    scales: Vec<f32>,
}
#[cfg(all(test, target_arch = "aarch64", target_os = "linux"))]
impl MatrixFixture {
    pub(super) fn new() -> Self {
        Self {
            weights: (0..2_097_152).map(|i| (i * 73 + i / 111) as u8).collect(),
            signs: [0x35; 1152],
            scales: vec![0.001; 9216],
        }
    }
    pub(super) fn matrix(&self, code: CodeId, k: usize, n: usize) -> Matrix<'_> {
        use fitq::descriptor::{MatrixPlan, TileOrder};
        let Self {
            weights,
            signs,
            scales,
        } = self;
        let order = TileOrder::InputMajor;
        let plan = MatrixPlan {
            code,
            k,
            n,
            order,
            unit: 1.,
        };
        Matrix {
            desc: ExpertProjDesc {
                weights: 0,
                scales: 0,
                out_signs: 0,
                n: n as u64,
                k: k as u64,
                code,
                order,
                unit: 1.,
                rot_in: 128,
                rot_out: 128,
                shard: 0,
            },
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            metal: None,
            checked: Default::default(),
            plan,
            weights: &weights[..plan.bytes().unwrap()],
            scales: std::borrow::Cow::Borrowed(&scales[..n]),
            signs: &signs[..k / 8],
            out_signs: Some(&signs[..n / 8]),
        }
    }
}

#[cfg(all(test, target_arch = "aarch64", target_os = "linux"))]
#[test]
fn paired_projections_require_matching_layout_and_rotation() {
    let fixture = MatrixFixture::new();
    let matrix = || fixture.matrix(CodeId::Fq2, 128, 128);
    let gate = matrix();
    let mut up = matrix();
    assert!(can_pair(&gate, &up, 1));
    up.desc.rot_in = 0;
    assert!(!can_pair(&gate, &up, 1));
    up = matrix();
    up.plan.order = fitq::descriptor::TileOrder::OutputMajor;
    assert!(!can_pair(&gate, &up, 1));
    up = matrix();
    up.plan.k *= 2;
    assert!(!can_pair(&gate, &up, 1));
    up = matrix();
    up.plan.n *= 2;
    assert!(!can_pair(&gate, &up, 1));
}

#[cfg(all(test, target_arch = "aarch64", target_os = "linux"))]
#[test]
fn wide_lm_head_matches_independent_batches() {
    let fixture = MatrixFixture::new();
    let head = fixture.matrix(CodeId::Fq6, 256, 8576);
    let cpus = sched::online_allowed_cpus();
    let pool = sched::Pool::new(&cpus[..cpus.len().min(3)], std::time::Duration::ZERO).unwrap();
    let team = CpuTeam::for_test(&pool);
    for t in [32, 64, 128, 145] {
        let x: Vec<_> = (0..t * 256)
            .map(|i| ((i * 71 % 137) as f32 - 68.) / 73.)
            .collect();
        let mut expected = vec![0.; t * head.plan.n];
        for (src, dst) in x
            .chunks(16 * 256)
            .zip(expected.chunks_mut(16 * head.plan.n))
        {
            Executor::Cpu.dense(&head, src, dst).unwrap();
        }
        for mut exec in [Executor::Cpu, Executor::CpuTeam(&team)] {
            let mut actual = vec![f32::NAN; expected.len()];
            exec.dense(&head, &x, &mut actual).unwrap();
            assert!(actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}

#[cfg(all(
    test,
    feature = "npu-prefill",
    target_arch = "aarch64",
    target_os = "linux"
))]
#[test]
fn exact_hybrid_wide_burst_uses_scaled_output() {
    use oxn::fitq::{Code, Shape, Staging};
    let fixture = MatrixFixture::new();
    let wide = fixture.matrix(CodeId::Fq6, 256, 4096);
    let cpus = sched::online_allowed_cpus();
    let pool = sched::Pool::new(&cpus[..cpus.len().min(3)], std::time::Duration::ZERO).unwrap();
    let team = CpuTeam::for_test(&pool);
    let x: Vec<_> = (0..64 * 256)
        .map(|i| ((i * 71 % 137) as f32 - 68.) / 73.)
        .collect();
    let mut emulator = oxn::emu::Emu::new(1 << 20, 1);
    let shape = Shape {
        m: 64,
        k: 256,
        n: 4096,
        code: Code::Fq6,
    };
    let mut actual = vec![0.; 64 * 4096];
    {
        // Only routes that submit to Hexagon require room in the stage.
        // The default ordered host projection is checked against the full
        // scaled device output below.
        let mut stage = Staging::new(&mut emulator, Shape { n: 128, ..shape }).unwrap();
        let mut hybrid = Executor::Hybrid(&team, &mut stage);
        hybrid
            .dense(&wide, &x[..63 * 256], &mut actual[..63 * 4096])
            .unwrap();
        let split = std::env::var("OXE_FITQ_SPLIT_FQ6").as_deref() == Ok("1");
        assert_eq!(
            hybrid.dense(&wide, &x, &mut actual).is_err(),
            !host_fq6() || split
        );
        // QFloat always submits this shape. A failed RPC must never retry on CPU.
        assert!(Executor::HybridQFloat(&team, &mut stage, 4096)
            .dense(&wide, &x, &mut actual)
            .is_err());
    }
    let mut stage = Staging::new(&mut emulator, shape).unwrap();
    Executor::Hybrid(&team, &mut stage)
        .dense(&wide, &x, &mut actual)
        .unwrap();
    let mut expected = vec![0.; actual.len()];
    let mut a = Vec::new();
    prepare_into(&wide, &x, &mut a).unwrap();
    crate::fitq_npu_prefill::project(&mut stage, &wide.projection(), 64, &a, &mut expected)
        .unwrap();
    assert!(actual
        .iter()
        .zip(&expected)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
}

#[cfg(all(test, target_arch = "aarch64", target_os = "linux"))]
#[test]
fn sharded_experts_preserve_sparse_slots() {
    let fixture = MatrixFixture::new();
    let matrix = |code, k, n| fixture.matrix(code, k, n);
    let mut rows: Vec<_> = [CodeId::Fq2p5, CodeId::Fq3p5, CodeId::Fq6]
        .map(|code| {
            [
                matrix(code, 2048, 512),
                matrix(code, 2048, 512),
                matrix(code, 512, 2048),
            ]
        })
        .into();
    let cpus = sched::online_allowed_cpus();
    let pool = sched::Pool::new(
        &cpus[..cpus.len().min(3)],
        std::time::Duration::from_micros(50),
    )
    .unwrap();
    let team = CpuTeam {
        pool: &pool,
        domains: vec![],
        #[cfg(feature = "npu-prefill")]
        hybrid_decode: false,
    };
    for t in [1, 2, 4, 5, 8, 9] {
        let x: Vec<_> = (0..t * 2048)
            .map(|i| ((i * 71 % 137) as f32 - 68.) / 73.)
            .collect();
        let mut a = Vec::new();
        prepare_into(&rows[0][0], &x, &mut a).unwrap();
        let groups = [(rows[0][0].signs, a)];
        let mut buckets = vec![vec![]; 3];
        let mut slots = 0;
        for token in 0..t {
            for (e, b) in buckets.iter_mut().enumerate() {
                if token == 0 || e == 2 || token % 2 == e {
                    b.push((token, slots));
                    slots += 1;
                }
            }
        }
        let inputs = Inputs {
            groups: &groups,
            buckets: &buckets,
            t,
        };
        let mut actual = vec![0.; slots * 2048];
        let signs = rows[2][2].signs;
        rows[2][2].signs = &signs[..48];
        assert!(inputs
            .sharded(&team, &[2, 0, 1], &rows, &mut actual, None)
            .is_err());
        rows[2][2].signs = signs;
        inputs
            .sharded(&team, &[2, 0, 1], &rows, &mut actual, None)
            .unwrap();
        for (e, row) in rows.iter().enumerate() {
            inputs
                .run(
                    &mut Executor::Cpu,
                    e,
                    row,
                    |y| {
                        for (&(_, slot), src) in buckets[e].iter().zip(y.as_chunks::<2048>().0) {
                            assert_eq!(src, &actual[slot * 2048..][..2048]);
                        }
                    },
                    None,
                )
                .unwrap();
        }
    }
}

#[test]
fn expert_budgets() {
    let mut remaining = 100;
    assert!(!reserve(&mut remaining, 101));
    assert!(reserve(&mut remaining, 100));
    assert_eq!(remaining, 0);
    assert!(check_threads(64).is_ok());
    assert!(check_threads(65).is_err());
}
#[cfg(feature = "npu-prefill")]
#[test]
fn hybrid_weight_limit() {
    let mut space = 2048;
    let mut bytes = 64 << 20;
    let packed = 3 * 2048 * 512 * 6 / 8;
    for _ in 0..28 {
        assert!(reserve_expert(
            &mut space, &mut bytes, 64, packed, 2048, 512
        ));
    }
    assert!(!reserve_expert(
        &mut space, &mut bytes, 64, packed, 2048, 512
    ));
    assert_eq!(space, 256);
    assert_eq!(bytes, (64 << 20) - 28 * (2359296 + 12 + 12672 + 64));
}

#[cfg(feature = "npu-prefill")]
#[test]
fn shared_does_not_spend_routed_stripes() {
    let mut hot = vec![256, 7, 12, 0, 255];
    budget_routed(&mut hot, 256, 6, |e| match e {
        256 => 2048,
        7 => 193,
        12 => 129,
        0 => 127,
        _ => 64,
    });
    assert_eq!(hot, [256, 7, 0]);
}

#[cfg(all(
    test,
    feature = "npu-prefill",
    target_arch = "aarch64",
    target_os = "linux"
))]
#[test]
fn streamed_hybrid_reads_the_requested_layer() {
    let fixture = MatrixFixture::new();
    let matrix = |k, n| fixture.matrix(CodeId::Fq2p5, k, n);
    let matrices: Vec<_> = (0..6)
        .map(|_| [matrix(1024, 128), matrix(1024, 128), matrix(128, 1024)])
        .collect();
    let hot = matrices
        .iter()
        .enumerate()
        .flat_map(|(index, row)| {
            row.iter().map(move |m| {
                if matches!(index, 3 | 4) {
                    Some(Box::<[u8]>::from(m.weights))
                } else {
                    None
                }
            })
        })
        .collect();
    let mut experts = Experts {
        buckets: vec![],
        contributions: vec![],
        order: vec![],
        tasks: vec![],
        groups: vec![],
        stride: 3,
        routed_stripes: None,
        descriptors: vec![],
        matrices,
        pager: None,
        workers: vec![],
    };
    let cpus = sched::online_allowed_cpus();
    let pool = sched::Pool::new(&cpus[..cpus.len().min(3)], std::time::Duration::ZERO).unwrap();
    let team = CpuTeam::for_test(&pool);
    let mut emulator = oxn::emu::Emu::new(8 << 20, 1);
    let mut stage =
        oxn::fitq::Staging::new_pipelined(&mut emulator, crate::fitq_npu_prefill::CAPACITY)
            .unwrap();
    let mut exec = Executor::Hybrid(&team, &mut stage);
    let x: Vec<_> = (0..64 * 1024)
        .map(|i| ((i * 71 % 137) as f32 - 68.) / 73.)
        .collect();
    // Two complete M64 experts, including the shared lane, use both
    // staging banks. A third, sparse route runs through a worker pager.
    let routes = [
        Route {
            expert: 2,
            weight: 0.125,
        },
        Route {
            expert: 0,
            weight: 0.5,
        },
        Route {
            expert: 1,
            weight: 0.375,
        },
    ];
    let buckets: [&[Route]; 64] =
        std::array::from_fn(|i| if i < 17 { &routes[..] } else { &routes[..2] });
    let mut run = |e: &mut Experts<'_>| {
        let mut out = vec![f32::NAN; x.len()];
        take_fused_counts();
        e.forward(&mut exec, 1, &x, &buckets, &mut out).unwrap();
        assert_eq!(take_fused_counts(), [2, 2, 128]);
        assert!(out.iter().all(|v| v.is_finite()));
        out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
    };
    let expected = run(&mut experts);
    experts.pager = Some(Pager {
        slabs: None,
        worker_reserve: (0, 0),
        files: vec![None].into(),
        hot: std::sync::Arc::new(hot),
        reads: 0,
        reader: Reader::new().unwrap(),
    });
    assert_eq!(run(&mut experts), expected);
    assert!(take_upload_ledger().storage_only_ns > 0);
}

#[cfg(all(test, target_arch = "aarch64", target_os = "linux"))]
pub(super) fn oryon_fixture(weights: &[u8]) -> (Experts<'_>, Vec<Matrix<'_>>) {
    use fitq::descriptor::{MatrixPlan, TileOrder};
    static SIGNS: [u8; 512] = [0x35; 512];
    static SCALES: [f32; 4096] = [0.01; 4096];
    let mut rest = weights;
    let mut matrix = |code: CodeId, k, n| {
        let order = TileOrder::InputMajor;
        let unit = code.spec().unit;
        let plan = MatrixPlan {
            code,
            k,
            n,
            order,
            unit,
        };
        let (data, tail) = rest.split_at(plan.bytes().unwrap());
        rest = tail;
        Matrix {
            desc: ExpertProjDesc {
                weights: 0,
                scales: 0,
                out_signs: 0,
                n: n as u64,
                k: k as u64,
                code,
                order,
                unit,
                rot_in: 128,
                rot_out: 128,
                shard: 0,
            },
            checked: Default::default(),
            plan,
            weights: data,
            scales: std::borrow::Cow::Borrowed(&SCALES[..n]),
            signs: &SIGNS[..k / 8],
            out_signs: Some(&SIGNS[..n / 8]),
        }
    };
    let stride = 17;
    let mut matrices = Vec::new();
    let mut trunk = Vec::new();
    for _ in 0..40 {
        trunk.push(matrix(CodeId::Fq6, 2048, 4096));
        for e in 0..stride {
            let c = if e == 16 {
                CodeId::Fq6
            } else if e % 2 == 0 {
                CodeId::Fq3p5
            } else {
                CodeId::Fq4
            };
            matrices.push([
                matrix(c, 2048, 512),
                matrix(c, 2048, 512),
                matrix(c, 512, 2048),
            ]);
        }
    }
    (
        Experts {
            buckets: vec![],
            contributions: vec![],
            order: vec![],
            tasks: vec![],
            groups: vec![],
            stride,
            routed_stripes: None,
            descriptors: vec![],
            matrices,
            pager: None,
            workers: vec![],
        },
        trunk,
    )
}

#[cfg(all(test, target_os = "linux", target_arch = "aarch64"))]
#[test]
fn fitq_stealing_keeps_route_order() -> Result<()> {
    let fixture = MatrixFixture::new();
    let cpus = sched::online_allowed_cpus();
    let pool = sched::Pool::new(
        &cpus[..cpus.len().min(3)],
        std::time::Duration::from_micros(50),
    )?;
    let team = CpuTeam::for_test(&pool);
    let stride = 17;
    let matrices = (0..stride)
        .map(|i| {
            let code = CodeId::RCO[i % 6];
            let g = fixture.matrix(code, 256, 128);
            let mut u = fixture.matrix(code, 256, 128);
            if i % 3 == 0 {
                u.signs = &[0x69; 32];
            }
            [g, u, fixture.matrix(code, 128, 256)]
        })
        .collect();
    let mut experts = Experts {
        buckets: Vec::new(),
        contributions: Vec::new(),
        order: Vec::new(),
        tasks: Vec::new(),
        groups: Vec::new(),
        stride,
        routed_stripes: None,
        descriptors: Vec::new(),
        matrices,
        pager: None,
        workers: Vec::new(),
    };
    for t in 1..=9 {
        let input: Vec<_> = (0..t * 256)
            .map(|i| ((i * 73 % 137) as f32 - 68.) / 79.)
            .collect();
        let routes: Vec<[Route; 9]> = (0..t)
            .map(|i| {
                std::array::from_fn(|j| Route {
                    expert: if j == 8 { 16 } else { (5 * j + 3 * i) % 16 },
                    weight: j as f32 / 37.,
                })
            })
            .collect();
        let slices: Vec<_> = routes.iter().map(|r| r.as_slice()).collect();
        let mut serial = vec![0.; input.len()];
        experts.forward(&mut Executor::Cpu, 0, &input, &slices, &mut serial)?;
        for _ in 0..3 {
            let mut y = vec![f32::NAN; input.len()];
            experts.forward(&mut Executor::CpuTeam(&team), 0, &input, &slices, &mut y)?;
            assert_eq!(
                bytemuck::cast_slice::<_, u32>(&serial),
                bytemuck::cast_slice::<_, u32>(&y)
            );
        }
    }
    Ok(())
}
