//! Native Qwen4 causal text graph. Bounded ubatches with independent session KV.
#[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
mod adreno;
pub mod batch;
mod context_copy;
mod exact;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) mod metal;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use metal::MetalProjection;
mod qsa;
mod schema;
mod state;
mod svd;
#[cfg(all(feature = "npu-prefill", target_arch = "aarch64"))]
mod wy;
use crate::fitq_experts::parallel;
use crate::{
    fitq_admission::FitqExpertResidency,
    fitq_draft::{greedy, PrefillIdentity},
    fitq_experts::{Executor, Experts, Route},
    fitq_model::{invalid, Matrix, Views},
    fitq_ple::FitqPle,
};
use qsa::Qsa;

// One set per calling thread, shared across layers. Each slab is bounded by
// LIMIT and the validated model shape. No recurrent or KV state lives here.
type Slabs<const N: usize> = std::cell::RefCell<[Vec<f32>; N]>;
thread_local! {
    static MIX: Slabs<5> = Default::default();
    static ATTENTION: Slabs<6> = Default::default();
    static FFN: Slabs<5> = Default::default();
}

use std::io::{Error, Result};
const ROOT: &str = "model.language_model";
thread_local! {
    static DRAFT_TIME:std::cell::Cell<u64>=const {std::cell::Cell::new(0)};
    static PROFILE:std::cell::Cell<[u64;7]>=const {std::cell::Cell::new([0;7])};
}
/// Exclusive wall time on the calling thread, including joined workers.
/// GDN, QSA, exact, packed, experts, PLE, vocabulary projection (nanoseconds).
pub fn take_profile() -> [u64; 7] {
    PROFILE.take()
}
/// Aggregate vocabulary projection and selection time for recursive drafts.
pub fn take_draft_ns() -> u64 {
    DRAFT_TIME.take()
}
struct Timer(usize, std::time::Instant, u64);
impl Timer {
    fn start(i: usize) -> Self {
        Self(i, std::time::Instant::now(), PROFILE.get().iter().sum())
    }
}
impl Drop for Timer {
    fn drop(&mut self) {
        let mut times = PROFILE.get();
        let nested = times.iter().sum::<u64>() - self.2;
        times[self.0] += (self.1.elapsed().as_nanos() as u64).saturating_sub(nested);
        PROFILE.set(times);
    }
}
const LIMIT: usize = 2048;
// Keep the executor, mix and router on the same schedule. Ordered BF16 on
// Hexagon v73 matched the CPU at M=9..16 but slowed verification at every
// width on Snapdragon X Plus (docs/lab-notes/X-PLUS-W5-5.md).
#[cfg(feature = "npu-prefill")]
const HYBRID_DECODE_MAX_ROWS: usize = 8;
#[derive(Clone, Copy)]
struct Shape {
    layers: usize,
    d: usize,
    ff: usize,
    experts: usize,
    active: usize,
    vocab: usize,
    heads: usize,
    kv: usize,
    keys: usize,
    values: usize,
    rank: usize,
}
const QWEN: Shape = Shape {
    layers: 40,
    d: 2048,
    ff: 512,
    experts: 256,
    active: 8,
    vocab: 248320,
    heads: 16,
    kv: 2,
    keys: 16,
    values: 32,
    rank: 256,
};
fn validate_config(c: &serde_json::Value) -> Result<()> {
    let expected: serde_json::Value =
        serde_json::from_str(include_str!("fitq_engine/text_35b.json"))?;
    for (name, value) in expected.as_object().ok_or_else(invalid)? {
        if c.get(name) != Some(value) {
            return Err(Error::other(format!("unsupported FITQ text_config.{name}")));
        }
    }
    Ok(())
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn rms(x: &mut [f32], w: &[f32]) {
    let scale = (dot(x, x) / x.len() as f32 + 1e-6).sqrt().recip();
    for (v, a) in x.iter_mut().zip(w) {
        *v *= scale * a
    }
}
// Keep each sum in dimension order. Four independent groups let LLVM
// overlap the add chains without reassociation.
fn grouped(x: &mut [f32], w: &[f32], d: usize) {
    if w.len() == 4 * d && x.len().is_multiple_of(4 * d) {
        for rows in x.chunks_exact_mut(4 * d) {
            let mut sums = [0f32; 4];
            for i in 0..d {
                for h in 0..4 {
                    let a = rows[h * d + i];
                    sums[h] += a * a;
                }
            }
            for ((r, weights), sum) in rows.chunks_exact_mut(d).zip(w.chunks_exact(d)).zip(sums) {
                let scale = (sum / d as f32 + 1e-6).sqrt().recip();
                for (a, b) in r.iter_mut().zip(weights) {
                    *a *= scale * b;
                }
            }
        }
        return;
    }
    for (i, row) in x.chunks_exact_mut(d).enumerate() {
        rms(row, &w[(i % (w.len() / d)) * d..])
    }
}

struct Exact<'a> {
    bytes: &'a [u8],
    dtype: &'a str,
    width: usize,
}
impl<'a> Exact<'a> {
    fn load(v: &'a Views<'_>, name: &str, shape: &[usize]) -> Result<Self> {
        let r = &v.model.manifest()["tensors"][name];
        if r["shape"] != serde_json::json!(shape) {
            return Err(invalid());
        }
        let dtype = r["dtype"].as_str().ok_or_else(invalid)?;
        let width = match dtype {
            "BF16" | "F16" => 2,
            "F32" => 4,
            _ => return Err(invalid()),
        };
        let bytes = v.part(name, "data")?;
        if bytes.len() != shape.iter().product::<usize>() * width {
            return Err(invalid());
        }
        Ok(Self {
            bytes,
            dtype,
            width,
        })
    }
    fn expand(&self, offset: usize, out: &mut [f32]) {
        let start = offset * self.width;
        for (x, b) in out
            .iter_mut()
            .zip(self.bytes[start..].chunks_exact(self.width))
        {
            *x = match self.dtype {
                "BF16" => half::bf16::from_le_bytes([b[0], b[1]]).to_f32(),
                "F16" => half::f16::from_le_bytes([b[0], b[1]]).to_f32(),
                _ => f32::from_le_bytes(b.try_into().unwrap()),
            }
        }
    }
}
fn vector(v: &Views<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let mut y = vec![0.; shape.iter().product()];
    Exact::load(v, name, shape)?.expand(0, &mut y);
    Ok(y)
}
// FITQ stores the original zero-centred RMSNorm deltas. Only the
// gated DeltaNet norm stores its multiplicative gamma directly.
fn gamma(v: &Views<'_>, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let mut w = vector(v, name, shape)?;
    for a in &mut w {
        *a += 1.;
    }
    Ok(w)
}
#[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
fn submit_hmx(
    team: &crate::fitq_experts::CpuTeam<'_>,
    stage: &mut oxn::fitq::Staging<'_>,
    i: usize,
    t: usize,
    x: &[f32],
) -> Result<()> {
    static PACK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !t.is_multiple_of(32)
        || !*PACK.get_or_init(|| std::env::var("OXE_FITQ_PACK_HMX").as_deref() == Ok("1"))
    {
        return stage
            .submit_bf16(i, t, x, oxn::bf16::Mode::Hmx)
            .map_err(Error::other);
    }
    stage
        .submit_packed_hmx(i, t, x, |dst, k| {
            let tile = 32 * k;
            let layout = oxn::tiles::ActLayout::new(32, k, k);
            parallel(Some(team), dst, tile, |off, part| {
                for (out, src) in part.chunks_exact_mut(tile).zip(x[off..].chunks_exact(tile)) {
                    // SAFETY: each worker owns complete disjoint 32-row tiles.
                    unsafe {
                        oxn::tiles::write_act_tile_rows(out.as_mut_ptr(), &layout, 0, 0, k, src)
                    }
                }
                Ok(())
            })
            .map_err(|e| e.to_string())
        })
        .map_err(Error::other)
}
#[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
fn finish_bf16(
    team: &crate::fitq_experts::CpuTeam<'_>,
    stage: &mut oxn::fitq::Staging<'_>,
    y: &mut [f32],
) -> Result<()> {
    stage
        .wait_bf16(y, |src, dst| {
            parallel(Some(team), dst, 16384, |i, part| {
                oxn::tiles::halfs_to_f32s(&src[i..i + part.len()], part);
                Ok(())
            })
            .map_err(|e| e.to_string())
        })
        .map_err(Error::other)?;
    Ok(())
}
enum Weight<'a> {
    Packed(Box<Matrix<'a>>),
    Exact(Exact<'a>),
    #[cfg(target_arch = "aarch64")]
    Panels(exact::Panels),
}
struct Linear<'a> {
    #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
    panel: Option<(String, Option<usize>)>,
    #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
    decode_panel: Option<usize>,
    weight: Weight<'a>,
    k: usize,
    n: usize,
}
impl<'a> Linear<'a> {
    fn load(v: &'a Views<'_>, name: &str, k: usize, n: usize) -> Result<Self> {
        let weight = if v.model.plan(name).is_some() {
            let m = v.matrix(name)?;
            if (m.plan.k, m.plan.n) != (k, n) {
                return Err(invalid());
            }
            Weight::Packed(Box::new(m))
        } else {
            let w = Exact::load(v, name, &[n, k])?;
            #[cfg(target_arch = "aarch64")]
            if w.dtype == "BF16" && n.is_multiple_of(8) && n >= 32 && k > 0 {
                let panels = exact::Panels::new(&w, k)?;
                v.release_pages(name)?;
                return Ok(Self {
                    #[cfg(all(
                        feature = "npu-prefill",
                        target_arch = "aarch64",
                        target_os = "linux"
                    ))]
                    panel: Some((name.into(), None)),
                    #[cfg(all(
                        feature = "npu-prefill",
                        target_arch = "aarch64",
                        target_os = "linux"
                    ))]
                    decode_panel: None,
                    weight: Weight::Panels(panels),
                    k,
                    n,
                });
            }
            Weight::Exact(w)
        };
        Ok(Self {
            #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
            panel: None,
            #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
            decode_panel: None,
            weight,
            k,
            n,
        })
    }
    fn run(&self, exec: &mut Executor<'_, '_>, x: &[f32]) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.run_into(exec, x, &mut out)?;
        Ok(out)
    }
    fn run_into(&self, exec: &mut Executor<'_, '_>, x: &[f32], y: &mut Vec<f32>) -> Result<()> {
        let t = x.len() / self.k;
        if t == 0 || t > LIMIT || t * self.k != x.len() {
            return Err(invalid());
        }
        let _timer = Timer::start(if self.n == QWEN.vocab {
            6
        } else if !matches!(self.weight, Weight::Packed(_)) {
            2
        } else {
            3
        });
        y.resize(t * self.n, 0.);
        #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
        if let (Some((_, Some(i))), Executor::HybridQFloat(team, stage, _)) =
            (&self.panel, &mut *exec)
        {
            if t >= 32 {
                submit_hmx(team, stage, *i, t, x)?;
                return finish_bf16(team, stage, y);
            }
        }
        match &self.weight {
            Weight::Packed(m) => exec.dense(m, x, y)?,
            #[cfg(target_arch = "aarch64")]
            Weight::Panels(p) => p.project(exec, x, self.k, self.n, y)?,
            Weight::Exact(w) => w.project(exec, x, self.k, self.n, y)?,
        }
        Ok(())
    }
}
#[cfg(feature = "npu-prefill")]
thread_local! {
    static GROUP: std::cell::RefCell<[Vec<fitq::activation::Activation128>; 2]> = Default::default();
}

// The lifetime of a group is the immutable input slice of this call.
// Compare the table contents too, since separate mapped shards may hold
// identical signs at different addresses. Never cache by a reused x pointer.
fn same_rotation(a: &Matrix<'_>, b: &Matrix<'_>) -> bool {
    a.plan.k == b.plan.k
        && a.desc.rot_in == b.desc.rot_in
        && (std::ptr::eq(a.signs, b.signs) || a.signs == b.signs)
}

fn project_pair(
    exec: &mut Executor<'_, '_>,
    x: &[f32],
    [left, right]: [&Linear<'_>; 2],
    [y, z]: [&mut Vec<f32>; 2],
) -> Result<()> {
    if let (Executor::Cpu | Executor::CpuTeam(_), Weight::Packed(a), Weight::Packed(b)) =
        (&*exec, &left.weight, &right.weight)
    {
        if !a.on_metal() && !b.on_metal() && same_rotation(a, b) {
            let _timer = Timer::start(3);
            thread_local! {
                static INPUT: std::cell::RefCell<Vec<fitq::activation::Activation128>> =
                    const { std::cell::RefCell::new(Vec::new()) };
            }
            return INPUT.with_borrow_mut(|input| {
                crate::fitq_experts::prepare_team(exec.team(), a, x, input)?;
                let t = x.len() / a.plan.k;
                y.resize(t * left.n, 0.);
                z.resize(t * right.n, 0.);
                exec.dense_prepared(a, input, t, y)?;
                exec.dense_prepared(b, input, t, z)
            });
        }
    }
    left.run_into(exec, x, y)?;
    right.run_into(exec, x, z)
}

#[cfg(target_arch = "aarch64")]
#[derive(Default)]
struct GroupScratch {
    jobs: Vec<(usize, usize)>,
    a: [Vec<fitq::activation::Activation128>; 4],
    tmp: Vec<f32>,
}
#[cfg(target_arch = "aarch64")]
thread_local! {
    static GROUP_JOBS: std::cell::RefCell<GroupScratch> = Default::default();
}

/// One activation per input block, one pool join for all four projections.
/// Charge the entire mixed GDN group (including both BF16 gates) to packed.
fn project_group(
    exec: &mut Executor<'_, '_>,
    x: &[f32],
    layers: [&Linear<'_>; 4],
    mut dst: [&mut Vec<f32>; 4],
) -> Result<()> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if layers
        .iter()
        .any(|l| matches!(&l.weight,Weight::Packed(m) if m.on_metal()))
    {
        return metal::group(exec, x, layers, dst);
    }
    #[cfg(feature = "npu-prefill")]
    if let Some((team, qfloat)) = match exec {
        Executor::Hybrid(team, _) => Some((*team, None)),
        Executor::HybridQFloat(team, _, min_n) => Some((*team, Some(*min_n))),
        _ => None,
    } {
        let tokens = x.len() / layers[0].k;
        if tokens >= 64 {
            // QSA has one wide projection and three narrow ones. GDN
            // has two wide projections followed by the two BF16 gates.
            let device = layers.map(|l| match &l.weight {
                Weight::Packed(m) => crate::fitq_experts::hmx_wide(&m.projection(), qfloat),
                _ => false,
            });
            let wide = device.iter().take_while(|&&on_device| on_device).count();
            if wide > 0 && layers[wide..].iter().all(|l| l.n < qfloat.unwrap_or(4096)) {
                let _timer = Timer::start(3);
                let (dense, narrow) = dst.split_at_mut(wide);
                let Weight::Packed(first) = &layers[0].weight else {
                    unreachable!()
                };
                // Share the activation only across identical rotations.
                return GROUP.with_borrow_mut(|[a, other]| {
                    crate::fitq_experts::prepare_team(Some(team), first, x, a)?;
                    for (i, (l, y)) in layers[..wide].iter().zip(dense).enumerate() {
                        let Weight::Packed(m) = &l.weight else {
                            unreachable!()
                        };
                        y.resize(l.n * tokens, 0.);
                        let input = if same_rotation(first, m) {
                            a.as_slice()
                        } else {
                            crate::fitq_experts::prepare_team(Some(team), m, x, other)?;
                            other.as_slice()
                        };
                        if i + 1 == wide && wide < 4 {
                            let (Executor::Hybrid(_, stage) | Executor::HybridQFloat(_, stage, _)) =
                                exec
                            else {
                                unreachable!()
                            };
                            crate::fitq_npu_prefill::submit(
                                stage,
                                Some(team),
                                &m.projection(),
                                tokens,
                                Some(input),
                                qfloat.is_some(),
                            )?;
                            let result =
                                layers[wide..].iter().zip(narrow).try_for_each(|(l, dst)| {
                                    l.run_into(&mut Executor::CpuTeam(team), x, dst)
                                });
                            crate::fitq_npu_prefill::wait(stage, Some(team), tokens, y)?;
                            return result;
                        }
                        exec.dense_prepared(m, input, tokens, y)?;
                    }
                    Ok(())
                });
            }
            // Keep mixed device groups on their individual dispatch paths.
            // An all-host strict group can share rotations and one job queue.
            if qfloat.is_some() || device.contains(&true) {
                for (l, y) in layers.iter().zip(dst.iter_mut()) {
                    l.run_into(exec, x, y)?;
                }
                return Ok(());
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let (Some(team), Weight::Packed(first)) = (exec.team(), &layers[0].weight) {
        let k = first.plan.k;
        let t = x.len() / k;
        if !first.on_metal()
            && t > 0
            && t <= LIMIT
            && x.len() == t * k
            && layers.iter().all(|l| {
                l.k == k
                    && match &l.weight {
                        Weight::Packed(m) => !m.on_metal() && m.plan.n.is_multiple_of(128),
                        Weight::Panels(_) => l.n <= 128,
                        _ => false,
                    }
            })
        {
            let _timer = Timer::start(3);
            // A narrow strip walks K with a multi-KiB stride. Keep
            // enough adjacent tiles in each job to stream complete lines.
            let tile = if t <= 8 { 640 } else { 256 };
            return GROUP_JOBS.with_borrow_mut(|GroupScratch { jobs, a, tmp }| {
                jobs.clear();
                let mut group = [None; 4];
                #[cfg(feature = "npu-prefill")]
                let mut ordered = [false; 4];
                for (i, l) in layers.iter().enumerate() {
                    if let Weight::Packed(m) = &l.weight {
                        #[cfg(feature = "npu-prefill")]
                        if let Some(end) = exec.ordered_host_columns(&m.projection(), t) {
                            if end < l.n {
                                // A split needs the full activation for its HMX tail.
                                // Batch the remaining projections as usual.
                                l.run_into(exec, x, dst[i])?;
                                continue;
                            }
                            ordered[i] = true;
                        }
                        let shared =
                            layers[..i].iter().enumerate().position(|(j, prev)| {
                                match &prev.weight {
                                    Weight::Packed(p) => group[j].is_some() && same_rotation(m, p),
                                    _ => false,
                                }
                            });
                        group[i] = Some(shared.unwrap_or(i));
                    }
                    dst[i].resize(l.n * t, 0.);
                    for start in (0..l.n).step_by(tile) {
                        jobs.push((i, start));
                    }
                }
                if jobs.is_empty() {
                    return Ok(());
                }
                for (batch, src) in x.chunks(16 * k).enumerate() {
                    let count = src.len() / k;
                    for (i, l) in layers.iter().enumerate() {
                        if let Weight::Packed(m) = &l.weight {
                            if group[i] == Some(i) {
                                crate::fitq_experts::prepare_into(m, src, &mut a[i])?;
                            }
                        }
                    }
                    tmp.resize(jobs.len() * count * tile, 0.);
                    crate::fitq_experts::steal(team, tmp, count * tile, |idx, out| {
                        let (i, start) = jobs[idx];
                        let l = layers[i];
                        match &l.weight {
                            Weight::Packed(m) => {
                                let width = tile.min(l.n - start);
                                let input = &a[group[i].unwrap()];
                                let dst = &mut out[..count * width];
                                #[cfg(feature = "npu-prefill")]
                                if ordered[i] {
                                    return m.projection().project_hexagon_order(
                                        start,
                                        width,
                                        input,
                                        dst,
                                        crate::fitq_experts::backend(m.plan.code, count),
                                    );
                                }
                                m.tile(start, input, count, dst)
                            }
                            Weight::Panels(p) => {
                                p.columns(src, k, 0, l.n, &mut out[..count * l.n]);
                                Ok(())
                            }
                            _ => Err(invalid()),
                        }
                    })?;
                    for (&(i, start), block) in jobs.iter().zip(tmp.chunks_exact(count * tile)) {
                        let n = layers[i].n;
                        let width = tile.min(n - start);
                        for (r, chunk) in block[..count * width].chunks_exact(width).enumerate() {
                            dst[i][(batch * 16 + r) * n + start..][..width].copy_from_slice(chunk);
                        }
                    }
                }
                Ok(())
            });
        }
    }
    for (l, y) in layers.iter().zip(dst.iter_mut()) {
        l.run_into(exec, x, y)?;
    }
    Ok(())
}
struct Mix<'a> {
    norm: Vec<f32>,
    down: Linear<'a>,
    up: Linear<'a>,
    inject: Option<Linear<'a>>,
}
impl<'a> Mix<'a> {
    fn load(v: &'a Views<'_>, p: &str, s: Shape, inject: bool) -> Result<Self> {
        let h = 4 * s.d;
        Ok(Self {
            norm: gamma(v, &format!("{p}.hc_norm.weight"), &[h])?,
            down: Linear::load(v, &format!("{p}.input_mix_weight_down.weight"), h, s.rank)?,
            up: Linear::load(v, &format!("{p}.input_mix_weight_up.weight"), s.rank, h)?,
            inject: if inject {
                Some(Linear::load(
                    v,
                    &format!("{p}.block_inject_weight.weight"),
                    h,
                    4,
                )?)
            } else {
                None
            },
        })
    }
    fn projections(
        &self,
        exec: &mut Executor<'_, '_>,
        x: &[f32],
        _buffers: (&mut Vec<f32>, &mut Vec<f32>),
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
        if let (Some(index), Some(inject), Executor::Hybrid(team, stage)) =
            (self.down.decode_panel, &self.inject, &mut *exec)
        {
            let t = x.len() / self.down.k;
            if (1..=HYBRID_DECODE_MAX_ROWS).contains(&t) {
                let _timer = Timer::start(2);
                let mut lo = std::mem::take(_buffers.1);
                lo.resize(t * self.down.n, 0.);
                let mut tmp = std::mem::take(_buffers.0);
                stage
                    .submit_bf16(index, t, x, oxn::bf16::Mode::Exact)
                    .map_err(Error::other)?;
                let host = inject.run_into(&mut Executor::CpuTeam(team), x, &mut tmp);
                finish_bf16(team, stage, &mut lo)?;
                host?;
                return Ok((lo, tmp));
            }
        }
        #[cfg(target_arch = "aarch64")]
        if let (
            Some(team),
            Weight::Panels(down),
            Some(Linear {
                weight: Weight::Exact(inject),
                k,
                n: 4,
                ..
            }),
        ) = (exec.team(), &self.down.weight, &self.inject)
        {
            let t = x.len() / self.down.k;
            if (1..=8).contains(&t) && *k == self.down.k && self.down.n == 256 && x.len() == t * k {
                let _timer = Timer::start(2);
                // Schedule the four inject outputs alongside the down panels.
                let mut tmp = std::mem::take(_buffers.0);
                tmp.resize(9 * 32 * t, 0.);
                crate::fitq_experts::steal(team, &mut tmp, 32 * t, |job, y| {
                    if job == 0 {
                        inject.columns(x, *k, 0, 4, &mut y[..4 * t]);
                    } else {
                        down.columns(x, *k, (job - 1) * 32, 32, y);
                    }
                    Ok(())
                })?;
                let mut lo = std::mem::take(_buffers.1);
                lo.resize(256 * t, 0.);
                for (j, part) in tmp[32 * t..].chunks_exact(32 * t).enumerate() {
                    for (dst, src) in lo
                        .as_chunks_mut::<256>()
                        .0
                        .iter_mut()
                        .zip(part.as_chunks::<32>().0)
                    {
                        dst[j * 32..][..32].copy_from_slice(src);
                    }
                }
                tmp.truncate(4 * t);
                return Ok((lo, tmp));
            }
        }
        #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
        if let (Some((_, Some(i))), Executor::HybridQFloat(team, stage, _)) =
            (&self.down.panel, &mut *exec)
        {
            let t = x.len() / self.down.k;
            if t >= 32 {
                let mut lo = std::mem::take(_buffers.1);
                lo.resize(t * self.down.n, 0.);
                submit_hmx(team, stage, *i, t, x)?;
                let inject = self
                    .inject
                    .as_ref()
                    .map(|w| w.run(&mut Executor::CpuTeam(team), x))
                    .transpose();
                finish_bf16(team, stage, &mut lo)?;
                return Ok((lo, inject?.unwrap_or_default()));
            }
        }
        let mut lo = std::mem::take(_buffers.1);
        self.down.run_into(exec, x, &mut lo)?;
        let inject = if let Some(w) = &self.inject {
            let mut inject = std::mem::take(_buffers.0);
            w.run_into(exec, x, &mut inject)?;
            inject
        } else {
            vec![]
        };
        Ok((lo, inject))
    }
    /// One dispatch for the CPU hyperconnection. The two dependencies are
    /// internal team barriers. Each up job consumes all four streams in
    /// order and immediately folds its sigmoid gates into a compact tile.
    #[cfg(target_arch = "aarch64")]
    fn mix_team(
        &self,
        team: &crate::fitq_experts::CpuTeam<'_>,
        x: &[f32],
    ) -> Option<(Vec<f32>, Vec<f32>)> {
        use crate::fitq_experts::Parts;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (Weight::Panels(down), Weight::Panels(up)) = (&self.down.weight, &self.up.weight)
        else {
            return None;
        };
        const D: usize = 2048;
        const H: usize = 4 * D;
        const R: usize = 256;
        let t = x.len() / H;
        if !(1..=8).contains(&t)
            || x.len() != t * H
            || self.norm.len() != H
            || (self.down.k, self.down.n, self.up.k, self.up.n) != (H, R, R, H)
        {
            return None;
        }
        let inject = match &self.inject {
            Some(Linear {
                weight: Weight::Exact(w),
                k: H,
                n: 4,
                ..
            }) => Some(w),
            None => None,
            _ => return None,
        };
        let _timer = Timer::start(2);
        thread_local! {
            static TILE: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        Some(MIX.with_borrow_mut(|[xn, _, out, tmp, low]| {
            xn.resize(H * t, 0.);
            low.resize(R * t, 0.);
            out.resize(D * t, 0.);
            tmp.resize(if inject.is_some() { 4 * t } else { 0 }, 0.);
            let norm = Parts(xn.as_mut_ptr());
            let rank = Parts(low.as_mut_ptr());
            let dst = Parts(out.as_mut_ptr());
            let inj = Parts(tmp.as_mut_ptr());
            let next = AtomicUsize::new(0);
            team.pool.run(|ctx| {
                for i in (ctx.tid..4 * t).step_by(ctx.nthreads) {
                    // SAFETY: each stream belongs to one tid through barrier 1.
                    let row = unsafe { std::slice::from_raw_parts_mut(norm.ptr().add(i * D), D) };
                    row.copy_from_slice(&x[i * D..][..D]);
                    rms(row, &self.norm[i % 4 * D..][..D]);
                }
                ctx.short_phase_barrier();
                // SAFETY: all H*t values were published at barrier 1 and
                // remain immutable until the pool joins.
                let normalized = unsafe { std::slice::from_raw_parts(norm.ptr(), H * t) };
                TILE.with_borrow_mut(|tile| {
                    let width = if t == 1 { 32 } else { 8 };
                    tile.resize(width * t, 0.);
                    loop {
                        let job = next.fetch_add(1, Ordering::Relaxed);
                        if job == 0 {
                            if let Some(w) = inject {
                                // SAFETY: only job zero writes these 4*t values.
                                let y = unsafe { std::slice::from_raw_parts_mut(inj.ptr(), 4 * t) };
                                w.columns(normalized, H, 0, 4, y);
                            }
                            continue;
                        }
                        let start = (job - 1) * width;
                        if start >= R {
                            break;
                        }
                        down.columns(normalized, H, start, width, tile);
                        for (r, src) in tile.chunks_exact(width).enumerate() {
                            // SAFETY: unique jobs tile the rank dimension of
                            // every row. All writes precede barrier 2.
                            let y = unsafe {
                                std::slice::from_raw_parts_mut(rank.ptr().add(r * R + start), width)
                            };
                            for (d, v) in y.iter_mut().zip(src) {
                                *d = silu(*v * 0.25);
                            }
                        }
                    }
                    ctx.short_phase_barrier();
                    // SAFETY: barrier 2 publishes the complete rank tensor.
                    let z = unsafe { std::slice::from_raw_parts(rank.ptr(), R * t) };
                    let boundary = |i| D / width * i / ctx.nthreads * width;
                    let start = boundary(ctx.tid);
                    let len = boundary(ctx.tid + 1) - start;
                    if len == 0 {
                        return;
                    }
                    tile.resize(len * t, 0.);
                    for stream in 0..4 {
                        up.columns(z, R, stream * D + start, len, tile);
                        for (r, g) in tile.chunks_exact(len).enumerate() {
                            // SAFETY: boundaries partition D at full panel
                            // multiples. No other worker touches this span.
                            let y = unsafe {
                                std::slice::from_raw_parts_mut(dst.ptr().add(r * D + start), len)
                            };
                            if stream == 0 {
                                y.fill(0.);
                            }
                            let a = &normalized[r * H + stream * D + start..][..len];
                            for ((v, &a), &b) in y.iter_mut().zip(a).zip(g) {
                                *v += a * sigmoid(b) * 0.25;
                            }
                        }
                    }
                });
            });
            (std::mem::take(out), std::mem::take(tmp))
        }))
    }
    fn mix(&self, exec: &mut Executor<'_, '_>, x: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        #[cfg(target_arch = "aarch64")]
        if let Executor::CpuTeam(team) = exec {
            if let Some(result) = self.mix_team(team, x) {
                return Ok(result);
            }
        }
        let d = self.norm.len() / 4;
        MIX.with_borrow_mut(|[xn, gate, out, tmp, low]| {
            xn.resize(x.len(), 0.);
            parallel(exec.team(), xn, 4 * d, |off, part| {
                part.copy_from_slice(&x[off..off + part.len()]);
                grouped(part, &self.norm, d);
                Ok(())
            })?;
            let (mut lo, inject) = self.projections(exec, xn, (tmp, low))?;
            parallel(exec.team(), &mut lo, 4096, |_, part| {
                for z in part {
                    *z = silu(*z * 0.25);
                }
                Ok(())
            })?;
            self.up.run_into(exec, &lo, gate)?;
            *low = lo;
            out.resize(x.len() / 4, 0.);
            parallel(exec.team(), out, d, |off, part| {
                part.fill(0.);
                for (r, dst) in part.chunks_exact_mut(d).enumerate() {
                    for stream in 0..4 {
                        let base = (off + r * d) * 4 + stream * d;
                        for ((y, a), &b) in dst.iter_mut().zip(&xn[base..]).zip(&gate[base..]) {
                            *y += a * sigmoid(b) * 0.25;
                        }
                    }
                }
                Ok(())
            })?;
            Ok((std::mem::take(out), inject))
        })
    }
}
fn combine(exec: &Executor<'_, '_>, x: &mut [f32], block: &[f32], inject: &[f32]) -> Result<()> {
    let d = x.len() / inject.len();
    parallel(exec.team(), x, 4 * d, |off, part| {
        for (r, row) in part.chunks_exact_mut(d).enumerate() {
            let i = off / d + r;
            let gate = 2. * sigmoid(inject[i] * 0.25);
            for (a, b) in row.iter_mut().zip(&block[i / 4 * d..]) {
                *a += gate * b
            }
        }
        Ok(())
    })
}
// The original pre-burst boundary remains available for a subsequent
// stop-sequence rewind. Intermediate slots are live only during verification.
struct Conv {
    checkpoints: Vec<Vec<f32>>,
    recording: bool,
    w: Vec<f32>,
    history: Vec<f32>,
    dilation: usize,
}
impl Conv {
    fn load(v: &Views<'_>, p: &str, n: usize, dilation: usize) -> Result<Self> {
        Ok(Self {
            w: vector(v, &format!("{p}.conv1d.weight"), &[n, 1, 4])?,
            checkpoints: Vec::new(),
            recording: false,
            history: vec![0.; 3 * n * dilation],
            dilation,
        })
    }
    fn step_batch(
        &mut self,
        exec: &Executor<'_, '_>,
        x: &mut Vec<f32>,
        scratch: &mut Vec<f32>,
    ) -> Result<()> {
        let n = self.w.len() / 4;
        if std::mem::take(&mut self.recording) {
            let rows = x.len() / n;
            for (i, row) in x.chunks_exact_mut(n).enumerate() {
                self.step(row);
                if i + 1 < rows {
                    self.checkpoints[i].copy_from_slice(&self.history);
                }
            }
            return Ok(());
        }
        // Decode and short recursive bursts use the single-row SIMD kernel.
        if !n.is_multiple_of(4) || x.len() < 8 * n {
            for row in x.chunks_exact_mut(n) {
                self.step(row)
            }
            return Ok(());
        }
        self.convolve(exec.team(), x, scratch)?;
        std::mem::swap(x, scratch);
        Ok(())
    }

    fn convolve(
        &mut self,
        team: Option<&crate::fitq_experts::CpuTeam<'_>>,
        x: &[f32],
        scratch: &mut Vec<f32>,
    ) -> Result<()> {
        let n = self.w.len() / 4;
        // Immutable source rows let workers evaluate independent time windows.
        // Commit just the final three dilated history rows after the join.
        scratch.resize(x.len(), 0.);
        let h = self.history.len();
        let stride = n * self.dilation;
        parallel(team, scratch, n, |base, part| {
            // Carry four channels across a short time tile. Each dilation
            // phase has its own three-vector window. Short tiles bound TLB use.
            for (tile, dst) in part.chunks_mut(16 * stride).enumerate() {
                for phase in (0..stride.min(dst.len())).step_by(n) {
                    let start = base + tile * 16 * stride + phase;
                    for i in (0..n).step_by(4) {
                        let row = |j: usize| -> [f32; 4] {
                            let off = start + j * stride + i;
                            let src = if off < h {
                                &self.history[off..]
                            } else {
                                &x[off - h..]
                            };
                            src[..4].try_into().unwrap()
                        };
                        let [mut a, mut b, mut c] = [0, 1, 2].map(row);
                        let weights = &self.w[4 * i..4 * i + 16];
                        for (r, y) in dst[phase..].chunks_mut(stride).enumerate() {
                            let z = row(r + 3);
                            for (lane, w) in weights.as_chunks::<4>().0.iter().enumerate() {
                                y[i + lane] = w[3] * z[lane]
                                    + w[0] * a[lane]
                                    + w[1] * b[lane]
                                    + w[2] * c[lane];
                            }
                            (a, b, c) = (b, c, z);
                        }
                    }
                }
            }
            Ok(())
        })?;
        let keep = h.saturating_sub(x.len());
        if keep > 0 {
            self.history.copy_within(x.len().., 0)
        }
        self.history[keep..].copy_from_slice(&x[x.len() - (h - keep)..]);
        Ok(())
    }
    fn step(&mut self, x: &mut [f32]) {
        let n = x.len();
        #[cfg(not(target_arch = "aarch64"))]
        let start = 0;
        #[cfg(target_arch = "aarch64")]
        let start = {
            use core::arch::aarch64::*;
            let stride = n * self.dilation;
            assert_eq!(self.w.len(), 4 * n);
            assert_eq!(self.history.len(), 3 * stride);
            for i in (0..n / 4 * 4).step_by(4) {
                // SAFETY: four lanes fit in each history row and input,
                // with four interleaved coefficients per input lane.
                unsafe {
                    let w = vld4q_f32(self.w.as_ptr().add(i * 4));
                    let h = self.history.as_mut_ptr().add(i);
                    let z = vld1q_f32(x.as_ptr().add(i));
                    let mut a = vmulq_f32(w.3, z);
                    for (j, c) in [w.0, w.1, w.2].into_iter().enumerate() {
                        a = vaddq_f32(a, vmulq_f32(c, vld1q_f32(h.add(j * stride))));
                    }
                    vst1q_f32(h, z);
                    vst1q_f32(x.as_mut_ptr().add(i), a);
                }
            }
            n / 4 * 4
        };
        for (i, z) in x.iter_mut().enumerate().skip(start) {
            let w = &self.w[4 * i..];
            let mut a = w[3] * *z;
            for (j, &c) in w[..3].iter().enumerate() {
                a += c * self.history[i + j * n * self.dilation]
            }
            self.history[i] = *z;
            *z = a
        }
        self.history.rotate_left(n);
    }
}

struct Gdn<'a> {
    checkpoints: Vec<Vec<f32>>,
    qkv: Linear<'a>,
    z: Linear<'a>,
    alpha: Linear<'a>,
    beta: Linear<'a>,
    out: Linear<'a>,
    conv: Conv,
    dt: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    state: Vec<f32>,
    s: Shape,
}
impl<'a> Gdn<'a> {
    fn load(v: &'a Views<'_>, p: &str, s: Shape) -> Result<Self> {
        let c = 128 * (2 * s.keys + s.values);
        let mat = |name: &str, n| Linear::load(v, &format!("{p}.in_proj_{name}.weight"), s.d, n);
        Ok(Self {
            qkv: mat("qkv", c)?,
            z: mat("z", 128 * s.values)?,
            alpha: mat("a", s.values)?,
            beta: mat("b", s.values)?,
            out: Linear::load(v, &format!("{p}.out_proj.weight"), 128 * s.values, s.d)?,
            conv: Conv::load(v, p, c, 1)?,
            dt: vector(v, &format!("{p}.dt_bias"), &[s.values])?,
            a: vector(v, &format!("{p}.A_log"), &[s.values])?,
            norm: vector(v, &format!("{p}.norm.weight"), &[128])?,
            state: vec![0.; 128 * 128 * s.values],
            checkpoints: Vec::new(),
            s,
        })
    }
    fn run(
        &mut self,
        exec: &mut Executor<'_, '_>,
        x: &[f32],
        [qkv, z, alpha, beta, delta, out]: &mut [Vec<f32>; 6],
        rollback: Option<&mut (Vec<f32>, Vec<f32>)>,
    ) -> Result<()> {
        let recording = self.conv.recording;
        let saved = rollback.map(|(state, conv)| {
            conv.clone_from(&self.conv.history);
            state.resize(self.state.len(), 0.);
            // Preserve the old state by ownership. Each head reads its
            // checkpoint directly for row zero and writes the alternate slab.
            std::mem::swap(state, &mut self.state);
            state
        });
        let _timer = Timer::start(0);
        let tokens = x.len() / self.s.d;
        #[cfg(feature = "npu-prefill")]
        let pending = if let (Weight::Packed(q), Weight::Packed(gate), Some(mode)) = (
            &self.qkv.weight,
            &self.z.weight,
            match exec {
                Executor::Hybrid(..) => Some(None),
                Executor::HybridQFloat(_, _, n) => Some(Some(*n)),
                _ => None,
            },
        ) {
            if tokens >= 64
                && crate::fitq_experts::hmx_wide(&q.projection(), mode)
                && crate::fitq_experts::hmx_wide(&gate.projection(), mode)
            {
                GROUP.with_borrow_mut(|[input, other]| -> Result<()> {
                    let _packed = Timer::start(3);
                    // Submit the wide projection first. Drain it even when a CPU gate fails.
                    if let Executor::Hybrid(team, stage) | Executor::HybridQFloat(team, stage, _) =
                        exec
                    {
                        crate::fitq_experts::prepare_team(Some(team), q, x, input)?;
                        qkv.resize(tokens * self.qkv.n, 0.);
                        crate::fitq_npu_prefill::submit(
                            stage,
                            Some(team),
                            &q.projection(),
                            tokens,
                            Some(input.as_slice()),
                            mode.is_some(),
                        )?;
                        let mut cpu = Executor::CpuTeam(team);
                        let gates = self
                            .alpha
                            .run_into(&mut cpu, x, alpha)
                            .and_then(|_| self.beta.run_into(&mut cpu, x, beta));
                        let raw = stage.wait_scaled_view().map_err(Error::other)?;
                        gates?;
                        // The next submission reuses the output slot. Consume the
                        // unpadded QKV rows before staging Z.
                        let _conv = Timer::start(0);
                        self.conv.convolve(
                            Some(team),
                            raw.get(..qkv.len()).ok_or_else(invalid)?,
                            qkv,
                        )?;
                    }
                    z.resize(tokens * self.z.n, 0.);
                    let input = if q.signs == gate.signs
                        && q.desc.rot_in == gate.desc.rot_in
                        && q.plan.k == gate.plan.k
                    {
                        None
                    } else {
                        crate::fitq_experts::prepare_team(exec.team(), gate, x, other)?;
                        Some(other.as_slice())
                    };
                    match exec {
                        Executor::Hybrid(team, stage) | Executor::HybridQFloat(team, stage, _) => {
                            crate::fitq_npu_prefill::submit(
                                stage,
                                Some(team),
                                &gate.projection(),
                                tokens,
                                input,
                                mode.is_some(),
                            )?
                        }
                        _ => unreachable!(),
                    }
                    Ok(())
                })?;
                true
            } else {
                false
            }
        } else {
            false
        };
        #[cfg(not(feature = "npu-prefill"))]
        let pending = false;
        if !pending {
            project_group(
                exec,
                x,
                [&self.qkv, &self.z, &self.alpha, &self.beta],
                [qkv, z, alpha, beta],
            )?;
        }
        let recurrent = (|| -> Result<()> {
            let nk = 128 * self.s.keys;
            let nv = 128 * self.s.values;
            if !pending {
                self.conv.step_batch(exec, qkv, delta)?;
            }
            parallel(exec.team(), qkv, 2 * nk + nv, |_, part| {
                for row in part.chunks_exact_mut(2 * nk + nv) {
                    for z in row.iter_mut() {
                        *z = silu(*z);
                    }
                    for v in row[..2 * nk].as_chunks_mut::<128>().0 {
                        let scale = (dot(v, v) + 1e-6).sqrt().recip();
                        for a in v {
                            *a *= scale
                        }
                    }
                }
                Ok(())
            })?;
            #[cfg(all(feature = "npu-prefill", target_arch = "aarch64"))]
            let chunked = pending
                && tokens.is_multiple_of(64)
                && matches!(exec, Executor::HybridQFloat(..))
                && wy::enabled();
            // The column scheduler gives each head one owner for the full batch.
            // Take each disjoint state slice once, outside the recurrence.
            let mut heads = self.state.as_chunks_mut::<16384>().0.iter_mut();
            let mut copies = saved.into_iter().flat_map(|v| v.as_chunks_mut::<16384>().0);
            // Split each intermediate slab by head once. The kernel writes
            // its output straight into the next slot, without a state copy.
            let mut slots = self
                .checkpoints
                .iter_mut()
                .take(if recording { tokens - 1 } else { 0 })
                .map(|v| v.as_chunks_mut::<16384>().0.iter_mut())
                .collect::<Vec<_>>();
            let states: [_; 32] = std::array::from_fn(|_| {
                std::sync::Mutex::new(heads.next().map(|head| {
                    (
                        head,
                        copies.next(),
                        slots
                            .iter_mut()
                            .filter_map(Iterator::next)
                            .collect::<Vec<_>>(),
                    )
                }))
            });
            let dst = if pending {
                delta.resize(tokens * nv, 0.);
                &mut *delta
            } else {
                &mut *z
            };
            crate::fitq_experts::columns(exec.team(), dst, 128, tokens, !pending, |base, part| {
                let width = part.len() / tokens;
                for local in 0..width / 128 {
                    let h = base / 128 + local;
                    let (state, copy, mut slots) =
                        states[h].lock().unwrap().take().ok_or_else(invalid)?;
                    #[cfg(not(target_arch = "aarch64"))]
                    if let Some(src) = copy.as_ref() {
                        state.copy_from_slice(&src[..]);
                    }
                    #[cfg(all(feature = "npu-prefill", target_arch = "aarch64"))]
                    if chunked {
                        if let Some(src) = copy.as_ref() {
                            state.copy_from_slice(&src[..]);
                        }
                        wy::head(
                            self.s,
                            h,
                            state,
                            (self.a[h], self.dt[h], &self.norm),
                            [qkv, alpha, beta],
                            &mut part[local * 128..],
                            width,
                        )?;
                        continue;
                    }
                    for (t, row) in qkv.chunks_exact(2 * nk + nv).enumerate() {
                        // Source V rows are grouped by key head, not tiled as in GGUF.
                        let off = h / (self.s.values / self.s.keys) * 128;
                        let q = &row[off..][..128];
                        let k = &row[nk + off..][..128];
                        let v = &row[2 * nk + 128 * h..];
                        let idx = t * self.s.values + h;
                        let a = alpha[idx] + self.dt[h];
                        let decay =
                            (-self.a[h].exp() * (a.max(0.) + (-a.abs()).exp().ln_1p())).exp();
                        let b = sigmoid(beta[idx]);
                        let mut y = [0.; 128];
                        #[cfg(target_arch = "aarch64")]
                        {
                            unsafe extern "C" {
                                fn fitq_delta_from(
                                    state: *mut f32,
                                    k: *const f32,
                                    q: *const f32,
                                    v: *const f32,
                                    y: *mut f32,
                                    prior: *const f32,
                                    decay: f32,
                                    b: f32,
                                );
                            }
                            let dst = if recording && t + 1 < tokens {
                                slots[t].as_mut_ptr()
                            } else {
                                state.as_mut_ptr()
                            };
                            let prior = if t == 0 {
                                copy.as_ref().map_or(dst.cast_const(), |v| v.as_ptr())
                            } else if recording {
                                slots[t - 1].as_ptr()
                            } else {
                                dst.cast_const()
                            };
                            // SAFETY: one exclusive 128x128 destination, a full
                            // disjoint checkpoint or the same in-place state,
                            // three complete inputs and a separate output row.
                            unsafe {
                                fitq_delta_from(
                                    dst,
                                    k.as_ptr(),
                                    q.as_ptr(),
                                    v[..128].as_ptr(),
                                    y.as_mut_ptr(),
                                    prior,
                                    decay,
                                    b,
                                );
                            }
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            // State is key-major. Independent value lanes vectorize without
                            // changing the reduction order or contracting multiply and add.
                            let mut delta = [0.; 128];
                            for (st, &key) in state.as_chunks::<128>().0.iter().zip(k) {
                                for j in 0..128 {
                                    delta[j] += st[j] * key;
                                }
                            }
                            for j in 0..128 {
                                delta[j] = b * (v[j] - decay * delta[j]);
                            }
                            for ((st, &key), &query) in
                                state.as_chunks_mut::<128>().0.iter_mut().zip(k).zip(q)
                            {
                                for j in 0..128 {
                                    st[j] = st[j] * decay + delta[j] * key;
                                    y[j] += st[j] * query;
                                }
                            }
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        if recording && t + 1 < tokens {
                            slots[t].copy_from_slice(state);
                        }
                        for a in &mut y {
                            *a /= 128f32.sqrt();
                        }
                        rms(&mut y, &self.norm);
                        for (g, value) in part[t * width + local * 128..].iter_mut().zip(y) {
                            *g = if pending { value } else { sigmoid(*g) * value }
                        }
                    }
                }
                Ok(())
            })?;
            Ok(())
        })();
        #[cfg(feature = "npu-prefill")]
        if pending {
            match exec {
                Executor::Hybrid(team, stage) | Executor::HybridQFloat(team, stage, _) => {
                    let gates = {
                        let _packed = Timer::start(3);
                        stage.wait_scaled_view().map_err(Error::other)?
                    };
                    recurrent?;
                    if gates.len() < z.len() {
                        return Err(invalid());
                    }
                    parallel(Some(team), z, 4096, |off, part| {
                        for ((g, &v), &raw) in part.iter_mut().zip(&delta[off..]).zip(&gates[off..])
                        {
                            *g = sigmoid(raw) * v
                        }
                        Ok(())
                    })?;
                    return self.out.run_into(exec, z, out);
                }
                _ => unreachable!(),
            }
        }
        recurrent?;
        self.out.run_into(exec, z, out)
    }
}
// Query and key heads at a position share the same rotation.
fn rope(x: &mut [f32], pos: usize) {
    static FREQ: std::sync::LazyLock<[f32; 32]> =
        std::sync::LazyLock::new(|| std::array::from_fn(|i| 10000000f32.powf(-(i as f32) / 32.)));
    thread_local! {
        static ROTATION: std::cell::RefCell<(Option<usize>,[f32;32],[f32;32])> =
            const {std::cell::RefCell::new((None,[0.;32],[0.;32]))};
    }
    ROTATION.with_borrow_mut(|(cached, s, c)| {
        if *cached != Some(pos) {
            for (i, &freq) in FREQ.iter().enumerate() {
                (s[i], c[i]) = (pos as f32 * freq).sin_cos();
            }
            *cached = Some(pos);
        }
        let (lo, hi) = x[..64].split_at_mut(32);
        for i in 0..32 {
            let (a, b) = (lo[i], hi[i]);
            lo[i] = a * c[i] - b * s[i];
            hi[i] = b * c[i] + a * s[i];
        }
    })
}

fn router_top(row: &[f32], ids: &mut [usize]) {
    // Inputs are finite. Only strict improvements displace an earlier
    // equal expert, with total_cmp preserving the signed-zero order.
    let k = ids.len();
    for (i, id) in ids.iter_mut().enumerate() {
        *id = i;
    }
    let order = |&i: &usize, &j: &usize| row[j].total_cmp(&row[i]).then(i.cmp(&j));
    ids.sort_unstable_by(order);
    for (chunk, values) in row[k..].chunks(8).enumerate() {
        let floor = row[ids[k - 1]];
        if values.len() == 8 && values.iter().fold(true, |less, &x| less & (x < floor)) {
            continue;
        }
        for (j, &value) in values.iter().enumerate() {
            if value.total_cmp(&row[ids[k - 1]]).is_gt() {
                let mut idx = k - 1;
                while idx > 0 && value.total_cmp(&row[ids[idx - 1]]).is_gt() {
                    ids[idx] = ids[idx - 1];
                    idx -= 1;
                }
                ids[idx] = k + 8 * chunk + j;
            }
        }
    }
}
struct Ple<'a> {
    io: FitqPle,
    scratch: [Vec<f32>; 4],
    scale: f32,
    key: Linear<'a>,
    value: Linear<'a>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    cn: Vec<f32>,
    conv: Conv,
    mult: [u64; 3],
    offset: [u64; 16],
    vocab: [u64; 16],
    eos: u32,
    prev: [u32; 2],
}
fn integers<const N: usize>(v: &Views<'_>, p: &str) -> Result<[u64; N]> {
    let r = &v.model.manifest()["tensors"][p];
    if r["dtype"] != "I64" || r["shape"] != serde_json::json!([N]) {
        return Err(invalid());
    }
    let b = v.part(p, "data")?.as_chunks::<8>().0;
    Ok(std::array::from_fn(|i| u64::from_le_bytes(b[i])))
}
impl<'a> Ple<'a> {
    fn load(v: &'a Views<'_>, s: Shape, budget: usize) -> Result<Self> {
        let p = format!("{ROOT}.layers.1.ple");
        let h = s.d * 4;
        let norm = |name: &str| gamma(v, &format!("{p}.norm_{name}.weight"), &[h]);
        let eos = v.model.config["text_config"]["eos_token_id"]
            .as_u64()
            .and_then(|x| x.try_into().ok())
            .ok_or_else(invalid)?;
        let vocab = integers(v, &format!("{p}.ple_embedding.ngram_heads_vocab_sizes"))?;
        let offset = integers(v, &format!("{p}.ple_embedding.ngram_heads_offsets"))?;
        let io = v.ple(budget)?;
        // The published FP8 shards share one scalar in the core file. There
        // are no per-row or per-shard scales.
        let scale_name = format!("{p}.ple_embedding.ngram_embedding.weight_scale");
        let scale =
            if v.fp8 == Some(true) && v.model.manifest()["tensors"].get(&scale_name).is_some() {
                let scale = vector(v, &scale_name, &[1])?[0];
                if !scale.is_normal() || scale < 0. {
                    return Err(invalid());
                }
                scale
            } else {
                1.
            };
        let mult = integers(v, &format!("{p}.ple_embedding.layer_multipliers"))?;
        if mult.contains(&0) {
            return Err(invalid());
        }
        let mut cursor = 0;
        for i in 0..16 {
            if offset[i] != cursor
                || vocab[i] == 0
                || offset[i]
                    .checked_add(vocab[i])
                    .is_none_or(|end| end > io.rows())
            {
                return Err(invalid());
            }
            cursor = offset[i] + vocab[i];
        }
        Ok(Self {
            io,
            scratch: Default::default(),
            scale,
            key: Linear::load(v, &format!("{p}.key_proj.weight"), 2048, h)?,
            value: Linear::load(v, &format!("{p}.value_proj.weight"), 2048, s.d)?,
            qn: norm("query")?,
            kn: norm("key")?,
            cn: norm("conv")?,
            conv: Conv::load(v, &p, h, 3)?,
            mult,
            vocab,
            offset,
            eos,
            prev: [eos; 2],
        })
    }
    fn indices(&mut self, tokens: &[u32]) -> Vec<[u64; 16]> {
        tokens
            .iter()
            .map(|&token| {
                let mix = (token as u64).wrapping_mul(self.mult[0])
                    ^ (self.prev[0] as u64).wrapping_mul(self.mult[1]);
                let long = mix ^ (self.prev[1] as u64).wrapping_mul(self.mult[2]);
                let ids = std::array::from_fn(|h| {
                    self.offset[h] + (if h < 8 { mix } else { long }) % self.vocab[h]
                });
                self.prev = [
                    token,
                    if token == self.eos {
                        self.eos
                    } else {
                        self.prev[0]
                    },
                ];
                ids
            })
            .collect()
    }
    fn run(&mut self, exec: &mut Executor<'_, '_>, hidden: &mut [f32]) -> Result<()> {
        let _timer = Timer::start(5);
        let d = self.cn.len() / 4;
        let [emb, key, val, query] = &mut self.scratch;
        project_pair(exec, emb, [&self.key, &self.value], [key, val])?;
        query.clear();
        query.extend_from_slice(hidden);
        grouped(key, &self.kn, d);
        grouped(query, &self.qn, d);
        for (i, (k, q)) in key
            .chunks_exact_mut(d)
            .zip(query.chunks_exact(d))
            .enumerate()
        {
            let score = dot(k, q) / (d as f32).sqrt();
            let g = sigmoid(if score == 0. {
                0.
            } else {
                score.signum() * score.abs().max(1e-6).sqrt()
            });
            for (a, b) in k.iter_mut().zip(&val[i / 4 * d..]) {
                *a = g * b
            }
        }
        for (dst, &g) in hidden.iter_mut().zip(key.iter()) {
            *dst += g
        }
        grouped(key, &self.cn, d);
        self.conv.step_batch(exec, key, query)?;
        for row in key.chunks_exact_mut(4 * d) {
            for a in row {
                *a = silu(*a);
            }
        }
        for (dst, &c) in hidden.iter_mut().zip(key.iter()) {
            *dst += c
        }
        Ok(())
    }
}
enum Attention<'a> {
    Qsa(Box<Qsa<'a>>),
    Gdn(Box<Gdn<'a>>),
}
struct Layer<'a> {
    attention: Attention<'a>,
    attn_mix: Mix<'a>,
    ffn_mix: Mix<'a>,
    router: Linear<'a>,
    routes: Vec<Route>,
    shared_gate: Linear<'a>,
    s: Shape,
}
#[cfg(target_arch = "aarch64")]
struct SharedPanels<'a> {
    x: &'a [f32],
    gate: &'a exact::Panels,
    up: &'a exact::Panels,
    down: &'a exact::Panels,
}
#[cfg(target_arch = "aarch64")]
impl crate::fitq_experts::SharedProjection for SharedPanels<'_> {
    fn gate_up(&self, start: usize, out: &mut [f32]) {
        let mut up = [0.; 64];
        self.gate.columns(self.x, 2048, start, 64, out);
        self.up.columns(self.x, 2048, start, 64, &mut up);
        for (g, u) in out.iter_mut().zip(up) {
            *g = silu(*g) * u;
        }
    }
    fn down(&self, x: &[f32], start: usize, out: &mut [f32]) {
        self.down.columns(x, 512, start, out.len(), out);
    }
}
impl<'a> Layer<'a> {
    fn load(v: &'a Views<'_>, p: &str, s: Shape, full: bool) -> Result<Self> {
        Ok(Self {
            attention: if full {
                Attention::Qsa(Box::new(Qsa::load(v, &format!("{p}.self_attn"), s)?))
            } else {
                Attention::Gdn(Box::new(Gdn::load(v, &format!("{p}.linear_attn"), s)?))
            },
            attn_mix: Mix::load(v, &format!("{p}.attn_hyper_connection"), s, true)?,
            ffn_mix: Mix::load(v, &format!("{p}.mlp_hyper_connection"), s, true)?,
            routes: Vec::new(),
            router: Linear::load(v, &format!("{p}.mlp.gate.weight"), s.d, s.experts)?,
            shared_gate: Linear::load(v, &format!("{p}.mlp.shared_expert_gate.weight"), s.d, 1)?,
            s,
        })
    }
    fn run(
        &mut self,
        exec: &mut Executor<'_, '_>,
        x: &mut [f32],
        experts: &mut Experts<'_>,
        l: usize,
        companion: Option<&mut fitq::dflash::DFlash2>,
        rollback: Option<&mut (Vec<f32>, Vec<f32>)>,
    ) -> Result<()> {
        self.mix_attention(exec, x, rollback)?;
        // mix_attention returns its normalized attention input to MIX[2].
        let d = self.attn_mix.norm.len() / 4;
        let rows = x.len() / (4 * d);
        if let Some(draft) = companion {
            MIX.with_borrow(|w| draft.capture(l, true, rows, |i, j| w[2][i * d + j]))?;
            self.feed_forward(exec, x, experts, l, None)?;
            draft.capture(l, false, rows, |i, j| {
                (0..4).map(|r| x[(4 * i + r) * d + j]).sum::<f32>() * 0.25
            })
        } else {
            self.feed_forward(exec, x, experts, l, None)
        }
    }
    fn mix_attention(
        &mut self,
        exec: &mut Executor<'_, '_>,
        x: &mut [f32],
        rollback: Option<&mut (Vec<f32>, Vec<f32>)>,
    ) -> Result<()> {
        let (a, inj) = self.attn_mix.mix(exec, x)?;
        ATTENTION.with_borrow_mut(|scratch| {
            match &mut self.attention {
                Attention::Qsa(m) => m.run(exec, &a, scratch)?,
                Attention::Gdn(m) => m.run(exec, &a, scratch, rollback)?,
            }
            combine(exec, x, &scratch[5], &inj)
        })?;
        MIX.with_borrow_mut(|w| {
            w[2] = a;
            w[3] = inj;
        });
        Ok(())
    }
    fn feed_forward(
        &mut self,
        exec: &mut Executor<'_, '_>,
        x: &mut [f32],
        experts: &mut Experts<'_>,
        l: usize,
        shared: Option<&[Linear<'_>; 3]>,
    ) -> Result<()> {
        let (f, inj) = self.ffn_mix.mix(exec, x)?;
        FFN.with_borrow_mut(|[logits, y, gates, shared_z, shared_out]| {
            shared_z.clear();
            shared_out.clear();
            #[cfg(target_arch = "aarch64")]
            let panels = shared.and_then(|[g, u, d]| match (&g.weight, &u.weight, &d.weight) {
                (Weight::Panels(gate), Weight::Panels(up), Weight::Panels(down))
                    if self.s.d == 2048 && self.s.ff == 512 && f.len() == 2048 =>
                {
                    Some(SharedPanels {
                        x: &f,
                        gate,
                        up,
                        down,
                    })
                }
                _ => None,
            });
            #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
            let overlapped = if let (Some(index), Executor::Hybrid(team, stage)) =
                (self.router.decode_panel, &mut *exec)
            {
                let t = f.len() / self.s.d;
                if t <= HYBRID_DECODE_MAX_ROWS {
                    logits.resize(t * self.s.experts, 0.);
                    stage
                        .submit_bf16(index, t, &f, oxn::bf16::Mode::Exact)
                        .map_err(Error::other)?;
                    let host = self
                        .shared_gate
                        .run_into(&mut Executor::CpuTeam(team), &f, gates);
                    let prep = if let Some(panels) = &panels {
                        use crate::fitq_experts::SharedProjection;
                        shared_z.resize(512, 0.);
                        parallel(Some(team), shared_z, 64, |start, dst| {
                            for (i, tile) in dst.as_chunks_mut::<64>().0.iter_mut().enumerate() {
                                panels.gate_up(start + 64 * i, tile);
                            }
                            Ok(())
                        })
                    } else {
                        Ok(())
                    };
                    finish_bf16(team, stage, logits)?;
                    prep?;
                    host?;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            #[cfg(not(all(
                feature = "npu-prefill",
                target_arch = "aarch64",
                target_os = "linux"
            )))]
            let overlapped = false;
            if !overlapped {
                project_pair(exec, &f, [&self.router, &self.shared_gate], [logits, gates])?;
            }
            let routes = &mut self.routes;
            routes.clear();
            for (row, &g) in logits.chunks_exact(self.s.experts).zip(gates.iter()) {
                if !row.iter().all(|a| a.is_finite()) || !g.is_finite() {
                    return Err(invalid());
                }
                let mut all = [0; 256];
                let ids = &mut all[..self.s.active];
                router_top(row, ids);
                let max = row[ids[0]];
                let start = routes.len();
                routes.extend(ids.iter().map(|&expert| Route {
                    expert,
                    weight: (row[expert] - max).exp(),
                }));
                let top = &mut routes[start..];
                let sum = top.iter().map(|r| r.weight).sum::<f32>();
                for r in top {
                    r.weight /= sum
                }
                if shared.is_none() {
                    routes.push(Route {
                        expert: self.s.experts,
                        weight: sigmoid(g),
                    })
                }
            }
            y.resize(f.len(), 0.);
            let timer = Timer::start(4);
            if gates.len() <= 16 {
                let len = self.s.active + usize::from(shared.is_none());
                let mut slices: [&[Route]; 16] = [&[]; 16];
                for (slot, row) in slices.iter_mut().zip(routes.chunks_exact(len)) {
                    *slot = row;
                }
                #[cfg(target_arch = "aarch64")]
                let work = panels
                    .as_ref()
                    .map(|projection| crate::fitq_experts::SharedWork {
                        projection,
                        hidden: shared_z,
                        output: shared_out,
                    });
                #[cfg(not(target_arch = "aarch64"))]
                let work = None;
                experts.forward_with_shared(exec, l, &f, &slices[..gates.len()], y, work)?;
            } else {
                let len = self.s.active + usize::from(shared.is_none());
                experts.forward(
                    exec,
                    l,
                    &f,
                    &routes.chunks_exact(len).collect::<Vec<_>>(),
                    y,
                )?;
            }
            drop(timer);
            if !shared_out.is_empty() {
                let scale = sigmoid(gates[0]);
                for (a, b) in y.iter_mut().zip(shared_out.iter()) {
                    *a += scale * b;
                }
            } else if let Some([gate, up, down]) = shared {
                project_pair(exec, &f, [gate, up], [shared_z, shared_out])?;
                for (a, b) in shared_z.iter_mut().zip(shared_out.iter()) {
                    *a = silu(*a) * b
                }
                down.run_into(exec, shared_z, shared_out)?;
                for (i, (a, b)) in y.iter_mut().zip(shared_out.iter()).enumerate() {
                    *a += sigmoid(gates[i / self.s.d]) * b
                }
            }
            combine(exec, x, y, &inj)?;
            MIX.with_borrow_mut(|w| {
                w[2] = f;
                w[3] = inj;
            });
            Ok(())
        })
    }
}
struct Mtp<'a> {
    layer: Layer<'a>,
    head: Mix<'a>,
    en: Vec<f32>,
    hn: Vec<f32>,
    e: Linear<'a>,
    h: Linear<'a>,
    experts: Experts<'a>,
    shared: [Linear<'a>; 3],
}
impl<'a> Mtp<'a> {
    fn load(v: &'a Views<'_>, s: Shape) -> Result<Self> {
        let p = "mtp.layers.0";
        let mut rows = Vec::new();
        for id in 0..s.experts {
            let m = |name: &str, k, n| {
                let m = v.matrix(&format!("{p}.mlp.experts.{id}.{name}_proj.weight"))?;
                if (m.plan.k, m.plan.n) != (k, n) {
                    return Err(invalid());
                }
                Ok(m)
            };
            rows.push([
                m("gate", s.d, s.ff)?,
                m("up", s.d, s.ff)?,
                m("down", s.ff, s.d)?,
            ]);
        }
        let shared = |name: &str, k, n| {
            Linear::load(
                v,
                &format!("{p}.mlp.shared_expert.{name}_proj.weight"),
                k,
                n,
            )
        };
        Ok(Self {
            layer: Layer::load(v, p, s, true)?,
            head: Mix::load(v, "mtp.hyper_connection_mixer", s, false)?,
            en: gamma(v, "mtp.pre_fc_norm_embedding.weight", &[s.d])?,
            hn: gamma(v, "mtp.pre_fc_norm_hidden.weight", &[4 * s.d])?,
            e: Linear::load(v, "mtp.fc_embedding.weight", s.d, s.d)?,
            h: Linear::load(v, "mtp.fc_hidden.weight", s.d, s.d)?,
            experts: Experts::from_rows(
                v,
                rows,
                FitqExpertResidency::Resident,
                None,
                s.experts + 1,
            )?,
            shared: [
                shared("gate", s.d, s.ff)?,
                shared("up", s.d, s.ff)?,
                shared("down", s.ff, s.d)?,
            ],
        })
    }
    fn project(
        &self,
        exec: &mut Executor<'_, '_>,
        embed: &mut [f32],
        hidden: &mut [f32],
    ) -> Result<Vec<f32>> {
        let d = self.en.len();
        grouped(embed, &self.en, d);
        grouped(hidden, &self.hn, d);
        let e = self.e.run(exec, embed)?;
        let mut h = self.h.run(exec, hidden)?;
        for (i, x) in h.iter_mut().enumerate() {
            *x += e[i / (4 * d) * d + i % d]
        }
        Ok(h)
    }
    fn prime(
        &mut self,
        exec: &mut Executor<'_, '_>,
        embed: &Exact<'_>,
        tokens: &[u32],
        prev: &[f32],
        states: &[f32],
    ) -> Result<()> {
        let d = self.en.len();
        let zero = vec![0.; 4 * d];
        for (chunk, ids) in tokens.chunks(LIMIT / 4).enumerate() {
            let mut e = vec![0.; ids.len() * d];
            let mut h = Vec::with_capacity(ids.len() * d * 4);
            for (i, &id) in ids.iter().enumerate() {
                embed.expand(id as usize * d, &mut e[i * d..][..d]);
                let pos = chunk * (LIMIT / 4) + i;
                h.extend_from_slice(if pos == 0 {
                    if prev.is_empty() {
                        &zero
                    } else {
                        prev
                    }
                } else {
                    &states[(pos - 1) * 4 * d..][..4 * d]
                });
            }
            let h = self.project(exec, &mut e, &mut h)?;
            let (x, _) = self.layer.attn_mix.mix(exec, &h)?;
            let Attention::Qsa(qsa) = &mut self.layer.attention else {
                return Err(invalid());
            };
            qsa.prime(exec, &x)?;
        }
        Ok(())
    }
    fn run(
        &mut self,
        exec: &mut Executor<'_, '_>,
        embed: &mut [f32],
        hidden: &mut [f32],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut h = self.project(exec, embed, hidden)?;
        self.layer.mix_attention(exec, &mut h, None)?;
        self.layer
            .feed_forward(exec, &mut h, &mut self.experts, 0, Some(&self.shared))?;
        Ok((self.head.mix(exec, &h)?.0, h))
    }
}
fn validate_forward(logits: &[f32], all: bool) -> Result<()> {
    // Burst verification validates only the rows reached before rejection.
    if !all {
        greedy(logits)?;
    }
    Ok(())
}

fn burst_winners(logits: &[f32], vocab: usize, ids: &[u32]) -> Result<Vec<u32>> {
    let mut emitted = Vec::with_capacity(ids.len());
    for (i, row) in logits.chunks_exact(vocab).enumerate() {
        let winner = greedy(row)? as u32;
        emitted.push(winner);
        if ids.get(i + 1) != Some(&winner) {
            break;
        }
    }
    Ok(emitted)
}

#[test]
fn speculative_nan_only_fails_when_reached() {
    let logits = [0., 1., f32::NAN, 0.];
    validate_forward(&logits, true).unwrap();
    assert_eq!(burst_winners(&logits, 2, &[1, 0]).unwrap(), [1]);
    assert!(burst_winners(&logits, 2, &[1, 1]).is_err());
    assert!(validate_forward(&logits[2..], false).is_err());
}

/// One strict causal session with an explicit materialized checkpoint format.
/// A failed execution poisons the session since some layers may have advanced.
pub struct FitqQwen4Engine<'a> {
    #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
    views: &'a Views<'a>,
    embed: Exact<'a>,
    layers: Vec<Layer<'a>>,
    experts: Experts<'a>,
    ple: Ple<'a>,
    head: Mix<'a>,
    output: Linear<'a>,
    head_digest: Option<String>,
    draft_head: Option<svd::Proposal>,
    draft_blocks: Option<usize>,
    draft_margin: Option<f32>,
    last_proposals: usize,
    #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
    gpu: Option<adreno::Head>,
    mtp: Option<Mtp<'a>>,
    copy: Option<context_copy::ContextCopy>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    metal_head: Option<metal::Head<'a>>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    metal_views: &'a Views<'a>,
    serial_head: bool,
    last_head_ns: u64,
    short_commit_ns: Option<u64>,
    scored_ids: Vec<u32>,
    checkpoint: Option<(usize, [u32; 2])>,
    sampled_probs: [Vec<f64>; 2],
    trunk_input: Vec<f32>,
    companion: Option<fitq::dflash::DFlash2>,
    rollback: Vec<(Vec<f32>, Vec<f32>)>,
    saved_history: Vec<f32>,
    saved_last: Vec<f32>,
    pending: Vec<[f32; 128]>,
    last: Vec<f32>,
    pos: usize,
    capacity: usize,
    owner: std::sync::Arc<()>,
    broken: bool,
    identity: Option<PrefillIdentity>,
    s: Shape,
}
impl<'a> FitqQwen4Engine<'a> {
    pub fn expert_monitor(&self) -> fitq::counters::ExpertMonitor {
        self.experts.expert_monitor()
    }

    /// Called between batches while the owner has exclusive access to all pagers.
    pub fn elastic_slabs(&mut self, allowance: Option<usize>) -> usize {
        self.experts.elastic_slabs(allowance)
    }

    pub fn new(
        v: &'a Views<'_>,
        mode: FitqExpertResidency,
        prior: Option<&[f64]>,
        mtp: bool,
    ) -> Result<Self> {
        let c = &v.model.config["text_config"];
        if v.model.manifest()["version"] == 2 {
            validate_config(c)?;
            if v.fp8 == Some(true) {
                schema::validate(&v.model.manifest()["tensors"], mtp)?;
            }
        } else {
            for (name, value) in [
                ("num_hidden_layers", 40),
                ("num_experts", 256),
                ("num_experts_per_tok", 8),
                ("moe_intermediate_size", 512),
                ("hidden_size", 2048),
                ("vocab_size", 248320),
                ("num_attention_heads", 16),
                ("num_key_value_heads", 2),
                ("head_dim", 256),
                ("full_attention_interval", 4),
                ("linear_num_key_heads", 16),
                ("linear_num_value_heads", 32),
                ("hc_count", 4),
                ("hc_lowrank", 256),
                ("indexer_budget", 2048),
            ] {
                if c[name] != value {
                    return Err(invalid());
                }
            }
        }
        let budget = match mode {
            FitqExpertResidency::Resident => 256 << 20,
            FitqExpertResidency::Streamed { .. } => 64 << 20,
        };
        Self::load(v, mode, prior, mtp, QWEN, budget)
    }
    fn load(
        v: &'a Views<'_>,
        mode: FitqExpertResidency,
        prior: Option<&[f64]>,
        mtp: bool,
        s: Shape,
        budget: usize,
    ) -> Result<Self> {
        let mut layers = Vec::new();
        for i in 0..s.layers {
            layers.push(Layer::load(
                v,
                &format!("{ROOT}.layers.{i}"),
                s,
                i % 4 == 3,
            )?)
        }
        Ok(Self {
            #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
            views: v,
            embed: Exact::load(v, &format!("{ROOT}.embed_tokens.weight"), &[s.vocab, s.d])?,
            layers,
            experts: Experts::build(v, mode, prior, s.layers, s.experts, s.d, s.ff)?,
            ple: Ple::load(v, s, budget)?,
            head: Mix::load(v, &format!("{ROOT}.hyper_connection_mixer"), s, false)?,
            #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
            gpu: None,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            metal_head: None,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            metal_views: v,
            output: Linear::load(v, "lm_head.weight", s.d, s.vocab)?,
            head_digest: v.model.manifest()["meta"]["tensor_sha256"]["lm_head.weight"]
                .as_str()
                .map(str::to_owned),
            draft_head: None,
            draft_blocks: None,
            draft_margin: None,
            last_proposals: 0,
            mtp: if mtp { Some(Mtp::load(v, s)?) } else { None },
            copy: None,
            serial_head: false,
            last_head_ns: 0,
            short_commit_ns: None,
            scored_ids: Vec::new(),
            checkpoint: None,
            sampled_probs: Default::default(),
            trunk_input: Vec::new(),
            companion: None,
            rollback: Vec::new(),
            saved_history: Vec::new(),
            saved_last: Vec::new(),
            pending: Vec::new(),
            last: Vec::new(),
            pos: 0,
            capacity: LIMIT,
            owner: std::sync::Arc::new(()),
            broken: false,
            identity: None,
            s,
        })
    }
    /// Increase the default 2048-token context only after checking the explicit
    /// KV budget. Native MTP owns one additional independent QSA cache.
    pub fn attach_dflash(&mut self, draft: fitq::dflash::DFlash2, depth: usize) -> Result<()> {
        if self.position() != 0 {
            return Err(invalid());
        }
        draft.bind(self.s.d, self.layers.len(), self.s.vocab, depth)?;
        self.companion = Some(draft);
        Ok(())
    }
    pub fn set_context(&mut self, tokens: usize, kv_budget: u64) -> Result<()> {
        if self.pos != 0 || !(1..=1 << 20).contains(&tokens) {
            return Err(invalid());
        }
        let stride = 8960 + if self.mtp.is_some() { 896 } else { 0 };
        if tokens.next_multiple_of(LIMIT) as u64 * stride > kv_budget {
            return Err(Error::other("FITQ KV budget exceeded"));
        }
        self.capacity = tokens;
        Ok(())
    }
    pub fn reset(&mut self) {
        self.pos = 0;
        if let Some(copy) = &mut self.copy {
            *copy = Default::default();
        }
        self.identity = None;
        self.checkpoint = None;
        self.scored_ids.clear();
        self.broken = false;
        self.last.clear();
        self.ple.prev = [self.ple.eos; 2];
        self.ple.conv.recording = false;
        self.ple.conv.history.fill(0.);
        for l in self
            .layers
            .iter_mut()
            .chain(self.mtp.iter_mut().map(|m| &mut m.layer))
        {
            match &mut l.attention {
                Attention::Qsa(q) => q.reset(),
                Attention::Gdn(g) => {
                    g.conv.recording = false;
                    g.state.fill(0.);
                    g.conv.history.fill(0.);
                }
            }
        }
    }
    #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
    pub fn stage_decode(&mut self, stage: &mut oxn::fitq::Staging<'_>) -> Result<()> {
        if self.pos != 0 {
            return Err(invalid());
        }
        // Only stage projections with independent host work. The largest
        // decode tile is eight rows, rounded to 32 by the device ABI.
        let mut layers = Vec::new();
        for layer in self
            .layers
            .iter_mut()
            .chain(self.mtp.iter_mut().map(|m| &mut m.layer))
        {
            layers.extend([
                &mut layer.attn_mix.down,
                &mut layer.ffn_mix.down,
                &mut layer.router,
            ]);
        }
        let shapes: Vec<_> = layers
            .iter()
            .map(|p| oxn::bf16::Shape {
                m: 32,
                k: p.k,
                n: p.n,
            })
            .collect();
        stage
            .install_bf16(&shapes, oxn::bf16::Mode::Exact)
            .map_err(Error::other)?;
        for (index, p) in layers.into_iter().enumerate() {
            let (name, _) = p.panel.as_ref().ok_or_else(invalid)?;
            stage
                .upload_bf16(index, self.views.part(name, "data")?)
                .map_err(Error::other)?;
            self.views.release_pages(name)?;
            p.decode_panel = Some(index);
        }
        Ok(())
    }
    #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
    pub fn stage_turbo(&mut self, stage: &mut oxn::fitq::Staging<'_>, ple: bool) -> Result<()> {
        if self.pos != 0 {
            return Err(invalid());
        }
        let views = self.views;
        let mut panels = vec![];
        let mut small = vec![&mut self.head.down, &mut self.head.up];
        for l in &mut self.layers {
            panels.extend([
                &mut l.attn_mix.down,
                &mut l.attn_mix.up,
                &mut l.ffn_mix.down,
                &mut l.ffn_mix.up,
            ]);
            small.push(&mut l.router);
            if let Attention::Gdn(g) = &mut l.attention {
                small.extend([&mut g.alpha, &mut g.beta]);
            }
        }
        panels.extend(small);
        // The MTP key matrix occupies 2 MiB of the last trunk bank.
        let mtp = self.mtp.is_some();
        if let Some(m) = &mut self.mtp {
            let Attention::Qsa(q) = &mut m.layer.attention else {
                return Err(invalid());
            };
            panels.push(&mut q.k);
        }
        if ple {
            panels.extend([&mut self.ple.key, &mut self.ple.value]);
        }
        let shapes: Vec<_> = panels
            .iter()
            .map(|p| oxn::bf16::Shape {
                m: 2048,
                k: p.k,
                n: p.n,
            })
            .collect();
        if panels.len() != 262 + usize::from(mtp) + 2 * usize::from(ple)
            || panels.iter().any(|p| p.panel.is_none())
        {
            return Err(invalid());
        }
        stage
            .install_bf16(&shapes, oxn::bf16::Mode::Hmx)
            .map_err(Error::other)?;
        for (i, p) in panels.iter().enumerate() {
            let name = &p.panel.as_ref().unwrap().0;
            stage
                .upload_bf16(i, views.part(name, "data")?)
                .map_err(Error::other)?;
            views.release_pages(name)?;
        }
        for (i, p) in panels.into_iter().enumerate() {
            p.panel.as_mut().unwrap().1 = Some(i);
        }
        Ok(())
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn enable_metal(&mut self) -> Result<()> {
        let Weight::Packed(m) = &self.output.weight else {
            return Err(invalid());
        };
        #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
        if self.gpu.is_some() {
            return Err(invalid());
        }
        if m.checked()?.is_none() {
            return Err(invalid());
        }
        if self.pos != 0 || self.metal_head.is_some() {
            return Err(invalid());
        }
        let head = metal::Head::new(
            self.metal_views
                .metal_mapping(m.desc.shard as usize)
                .ok_or_else(invalid)?,
            &m.projection(),
        )?;
        self.bind_metal_layers()?;
        self.metal_head = Some(head);
        Ok(())
    }
    pub fn enable_adreno(&mut self) -> Result<()> {
        self.enable_adreno_split(false)
    }
    /// Split only greedy verification batches of six through nine rows.
    pub fn enable_adreno_split(&mut self, _split: bool) -> Result<()> {
        #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
        {
            let Weight::Packed(m) = &self.output.weight else {
                return Err(invalid());
            };
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if self.metal_head.is_some() {
                return Err(invalid());
            }
            self.gpu = Some(adreno::load(m, _split)?);
            Ok(())
        }
        #[cfg(not(all(feature = "fitq-adreno", target_arch = "aarch64")))]
        Err(Error::other(
            "Adreno requires ARM64 and feature fitq-adreno",
        ))
    }
    fn recycle_logits(&mut self, logits: Vec<f32>) {
        #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
        if let Some(head) = &mut self.gpu {
            return head.recycle(logits);
        }
        drop(logits);
    }
    fn logits(&mut self, exec: &mut Executor<'_, '_>, x: &[f32]) -> Result<Vec<f32>> {
        #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
        if let Some(gpu) = &mut self.gpu {
            let Weight::Packed(m) = &self.output.weight else {
                return Err(invalid());
            };
            let _timer = Timer::start(6);
            return adreno::run(gpu, m, x, exec, |_| Ok(()));
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(head) = &mut self.metal_head {
            return metal::run(head, &self.output.weight, x, None);
        }
        self.output.run(exec, x)
    }
    /// Select one routed M64 stripe per 32 prompt rows for turbo. Keep
    /// this budget fixed until reset, including during speculative replay.
    pub fn configure_prompt_routing(&mut self, turbo: bool, rows: usize) -> Result<()> {
        if self.pos != 0 || !(1..=LIMIT).contains(&rows) {
            return Err(invalid());
        }
        self.experts.routed_stripes = turbo.then_some(rows.div_ceil(32));
        Ok(())
    }
    /// Optional Hybrid limit on routed M64 stripes per layer.
    /// The shared expert has independent space and is never charged here.
    pub fn set_routed_stripes(&mut self, stripes: usize) -> Result<()> {
        if self.pos != 0 || !(1..=256).contains(&stripes) {
            return Err(invalid());
        }
        self.experts.routed_stripes = Some(stripes);
        Ok(())
    }
    /// Persist scores only with the exact readout used to produce them.
    pub fn readout_id(&self) -> &'static str {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.metal_head.is_some() {
            return "metal-resident-v1";
        }
        #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
        if self.gpu.is_some() {
            return "adreno";
        }
        "cpu"
    }
    pub fn identity(&self) -> Option<PrefillIdentity> {
        self.identity
    }
    pub fn position(&self) -> usize {
        self.pos
    }
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.prefill(&mut Executor::Cpu, &[token])
    }
    /// Project the most recent prefill chunk into head inputs for offline
    /// covariance estimation. No KV or recurrent state is modified.
    pub fn calibration_rows(&self, exec: &mut Executor<'_, '_>) -> Result<Vec<f32>> {
        if self.broken || self.pos == 0 || self.trunk_input.is_empty() {
            return Err(invalid());
        }
        Ok(self.head.mix(exec, &self.trunk_input)?.0)
    }
    /// Return full logits for the final position. Decode always uses ARM64 A8.
    pub fn prefill(&mut self, exec: &mut Executor<'_, '_>, tokens: &[u32]) -> Result<Vec<f32>> {
        #[cfg(feature = "npu-prefill")]
        if tokens.len() >= 64 {
            exec.prefill_stream(true);
        }
        let logits = self.forward(exec, tokens, false);
        // Join the doorbell worker before decode, including on a failed layer.
        #[cfg(feature = "npu-prefill")]
        if tokens.len() >= 64 {
            exec.prefill_stream(false);
        }
        let logits = logits?;
        if let Some(copy) = &mut self.copy {
            copy.history.extend_from_slice(tokens);
        }
        Ok(logits)
    }
    fn backend(&self, exec: &Executor<'_, '_>) -> PrefillIdentity {
        match exec {
            // Verification, rewind and state transfer check the identity
            // of the prompt even when they run entirely on the decode pool.
            #[cfg(feature = "npu-prefill")]
            Executor::CpuTeam(team) if team.hybrid_decode => PrefillIdentity::HexagonA8_128,
            Executor::Cpu | Executor::CpuTeam(_) => PrefillIdentity::OryonA8_128,
            #[cfg(feature = "npu-prefill")]
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            Executor::HybridQFloat(_, _, n) if qsa::q8_prompt_enabled() || wy::enabled() => {
                PrefillIdentity::HexagonExperimental {
                    q8_attention: qsa::q8_prompt_enabled(),
                    wy: wy::enabled(),
                    min_n: *n,
                    packed: matches!(self.head.down.panel, Some((_, Some(_)))),
                    ple: matches!(self.ple.key.panel, Some((_, Some(_)))),
                    routed_stripes: self.experts.routed_stripes,
                }
            }
            #[cfg(all(feature = "npu-prefill", target_os = "linux", target_arch = "aarch64"))]
            Executor::HybridQFloat(_, _, n)
                if matches!(self.head.down.panel, Some((_, Some(_)))) =>
            {
                PrefillIdentity::HexagonTurboHmx {
                    min_n: *n,
                    ple: matches!(self.ple.key.panel, Some((_, Some(_)))),
                    routed_stripes: self.experts.routed_stripes,
                }
            }
            #[cfg(feature = "npu-prefill")]
            Executor::HybridQFloat(_, _, n) => match self.experts.routed_stripes {
                Some(routed_stripes) => PrefillIdentity::HexagonQFloatBudget {
                    min_n: *n,
                    routed_stripes,
                },
                None => PrefillIdentity::HexagonQFloat(*n),
            },
            #[cfg(feature = "npu-prefill")]
            Executor::Hexagon(_) | Executor::Hybrid(..) => PrefillIdentity::HexagonA8_128,
        }
    }
    fn forward(
        &mut self,
        exec: &mut Executor<'_, '_>,
        tokens: &[u32],
        all: bool,
    ) -> Result<Vec<f32>> {
        self.forward_with_draft(exec, tokens, all, None, None)
    }
    fn forward_with_draft(
        &mut self,
        exec: &mut Executor<'_, '_>,
        tokens: &[u32],
        all: bool,
        draft: Option<(&[f32], &mut Vec<f32>)>,
        _winners: Option<&mut Vec<Option<u32>>>,
    ) -> Result<Vec<f32>> {
        if self.broken
            || tokens.is_empty()
            || tokens.len() > LIMIT
            || tokens.len() > self.capacity - self.pos
            || tokens.iter().any(|&t| t as usize >= self.s.vocab)
        {
            return Err(Error::other("FITQ session invalid or capacity exceeded"));
        }
        let backend = self.backend(exec);
        if tokens.len() > 1 && self.identity.is_some_and(|id| id != backend) {
            return Err(invalid());
        }
        self.identity.get_or_insert(backend);
        self.scored_ids.clear();
        // Keep the prompt identity, but use the same A8 decode graph for
        // every verified row, even across the QFloat prefill threshold.
        #[cfg(feature = "npu-prefill")]
        let mut cpu;
        #[cfg(feature = "npu-prefill")]
        let exec = match exec {
            Executor::HybridQFloat(team, ..) if all || tokens.len() == 1 => {
                cpu = Executor::CpuTeam(team);
                &mut cpu
            }
            _ => exec,
        };
        self.broken = true;
        let d = self.s.d;
        let mut x = std::mem::take(&mut self.trunk_input);
        x.resize(tokens.len() * 4 * d, 0.);
        for (&tok, h) in tokens.iter().zip(x.chunks_exact_mut(4 * d)) {
            self.embed.expand(tok as usize * d, &mut h[..d]);
            for i in 1..4 {
                h.copy_within(..d, i * d)
            }
        }
        let save = self.checkpoint.is_some_and(|c| c.0 == self.pos);
        #[cfg(feature = "npu-prefill")]
        let keep_hybrid = cfg!(all(target_arch = "aarch64", target_os = "linux"))
            && tokens.len() <= HYBRID_DECODE_MAX_ROWS
            && {
                #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
                {
                    self.layers[0].router.decode_panel.is_some()
                }
                #[cfg(not(all(target_arch = "aarch64", target_os = "linux")))]
                {
                    false
                }
            };
        let mut run_layers = |exec: &mut Executor<'_, '_>| -> Result<()> {
            // A verify burst must use the single-token target arithmetic even
            // when a copy reaches the fused prefill threshold. The draft KV
            // catch-up below can still run its ordered BF16 key on Hexagon.
            #[cfg(feature = "npu-prefill")]
            let mut cpu;
            #[cfg(feature = "npu-prefill")]
            let trunk = match &mut *exec {
                Executor::Hybrid(team, _) if all && !keep_hybrid => {
                    cpu = Executor::CpuTeam(team);
                    &mut cpu
                }
                _ => &mut *exec,
            };
            #[cfg(not(feature = "npu-prefill"))]
            let trunk = &mut *exec;
            // Layer zero does not read the n-gram table. Join before PLE
            // injection, including on failure, so DMA never outlives the reader.
            let indices = self.ple.indices(tokens);
            self.ple.io.gather_during(
                trunk.team().map(|team| team.pool),
                &indices,
                self.ple.scale,
                &mut self.ple.scratch[0],
                || {
                    self.layers[0].run(
                        trunk,
                        &mut x,
                        &mut self.experts,
                        0,
                        self.companion.as_mut(),
                        save.then(|| &mut self.rollback[0]),
                    )
                },
            )?;
            self.ple.run(trunk, &mut x)?;
            for (i, layer) in self.layers.iter_mut().enumerate().skip(1) {
                layer.run(
                    trunk,
                    &mut x,
                    &mut self.experts,
                    i,
                    self.companion.as_mut(),
                    save.then(|| &mut self.rollback[i]),
                )?;
            }
            Ok(())
        };
        if let Some((h, row)) = draft {
            #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
            if let (Some(gpu), Weight::Packed(m)) = (&mut self.gpu, &self.output.weight) {
                *row = adreno::run(gpu, m, h, exec, run_layers)?;
            } else {
                return Err(invalid());
            }
            #[cfg(not(all(feature = "fitq-adreno", target_arch = "aarch64")))]
            {
                let _ = (h, row);
                return Err(invalid());
            }
        } else {
            run_layers(exec)?;
        }
        if let Some(draft) = &mut self.companion {
            draft.commit(self.pos, tokens.len())?;
        }
        let trunk = &mut *exec;
        let last = &x[x.len() - 4 * d..];
        let y = self.head.mix(trunk, if all { &x } else { last })?.0;
        let head_start = std::time::Instant::now();
        #[cfg(not(all(feature = "fitq-adreno", target_arch = "aarch64")))]
        let overlapped = None;
        #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
        let mut overlapped = None;
        #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
        let mut _winners = _winners;
        #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
        if !self.serial_head && (tokens.len() >= 2 || !all) {
            if let (Some(gpu), Weight::Packed(m)) = (&mut self.gpu, &self.output.weight) {
                let _timer = Timer::start(6);
                let prime = |exec: &mut Executor<'_, '_>| {
                    if let Some(mtp) = self.mtp.as_mut() {
                        mtp.prime(exec, &self.embed, tokens, &self.last, &x)?;
                    }
                    Ok(())
                };
                overlapped = Some(if let Some(winners) = _winners.take() {
                    *winners = adreno::run_greedy(gpu, m, &y, exec, prime)?;
                    Vec::new()
                } else {
                    adreno::run(gpu, m, &y, exec, prime)?
                });
            }
        }
        let logits = if let Some(row) = overlapped {
            row
        } else {
            if let Some(mtp) = self.mtp.as_mut() {
                mtp.prime(exec, &self.embed, tokens, &self.last, &x)?;
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if let Some(head) = &mut self.metal_head {
                metal::run(head, &self.output.weight, &y, _winners)?
            } else {
                self.logits(exec, &y)?
            }
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            self.logits(exec, &y)?
        };
        self.last.clear();
        self.last.extend_from_slice(last);
        self.trunk_input = x;
        self.last_head_ns = head_start.elapsed().as_nanos() as u64;
        validate_forward(&logits, all)?;
        self.pos += tokens.len();
        self.broken = false;
        Ok(logits)
    }
    /// Enable prompt and generated suffix lookup before the first prefill.
    pub fn set_context_copy(&mut self, enabled: bool) -> Result<()> {
        if self.pos != 0 || self.broken {
            return Err(invalid());
        }
        self.copy = enabled.then(Default::default);
        Ok(())
    }

    /// Attempts at each ladder level and total accepted copy proposals.
    pub fn context_copy_stats(&self) -> Option<([usize; 4], usize)> {
        self.copy.as_ref().map(|c| (c.bursts, c.accepted))
    }

    /// Accepted and proposed MTP tokens on context lookup misses only.
    pub fn context_copy_mtp_stats(&self) -> Option<(usize, usize)> {
        self.copy
            .as_ref()
            .map(|c| (c.mtp_accepted, c.mtp_proposals))
    }

    /// Consume a pending winner and return at most max_emit greedy IDs.
    /// On a lookup miss use native MTP when loaded, otherwise one plain step.
    /// As with speculative_step_with, the final returned ID is pending.
    pub fn context_copy_step_with(
        &mut self,
        exec: &mut Executor<'_, '_>,
        token: u32,
        max_emit: usize,
        draft_k: usize,
    ) -> Result<Vec<u32>> {
        self.greedy_step_with_sam(exec, token, max_emit, draft_k, &[])
    }

    /// A bounded, request-scoped SAM proposal may supply the first rung
    /// of the copy ladder. Only the target can advance the committed history.
    pub fn greedy_step_with_sam(
        &mut self,
        exec: &mut Executor<'_, '_>,
        token: u32,
        max_emit: usize,
        draft_k: usize,
        sam: &[u32],
    ) -> Result<Vec<u32>> {
        let limit = max_emit.min(self.capacity - self.pos);
        if self.broken
            || self.last.is_empty()
            || limit == 0
            || !(1..=8).contains(&draft_k)
            || token as usize >= self.s.vocab
            || self.identity != Some(self.backend(exec))
        {
            return Err(invalid());
        }
        let copy = self.copy.as_mut().ok_or_else(invalid)?;
        self.last_proposals = 0;
        if let Some(ids) = copy.propose(token, limit, sam) {
            let emitted = self.verify_linear(exec, &ids)?;
            self.copy.as_mut().unwrap().record(ids.len(), emitted.len());
            return Ok(emitted);
        }
        if limit > 1 {
            copy.miss();
        }
        if (self.mtp.is_some() || self.companion.is_some()) && limit > 1 {
            let k = draft_k.min(limit - 1);
            let emitted = self.speculative_step_with(exec, token, k)?;
            if self.companion.is_none() {
                let copy = self.copy.as_mut().unwrap();
                copy.mtp_proposals += self.last_proposals;
                copy.mtp_accepted += emitted.len() - 1;
            }
            return Ok(emitted);
        }
        Ok(vec![greedy(&self.prefill(exec, &[token])?)? as u32])
    }
    /// Optional proposal heuristics. The target always scores the full vocabulary.
    pub fn configure_greedy_draft(
        &mut self,
        blocks: Option<usize>,
        margin: Option<f32>,
    ) -> Result<()> {
        if blocks.is_some_and(|b| !matches!(b, 16 | 32) || self.draft_head.is_none())
            || margin.is_some_and(|v| {
                !v.is_finite() || v < 0. || (self.draft_head.is_some() && blocks.is_none())
            })
        {
            return Err(invalid());
        }
        self.draft_blocks = blocks;
        self.draft_margin = margin;
        Ok(())
    }
    pub fn last_proposals(&self) -> usize {
        self.last_proposals
    }
    fn greedy_proposal(
        &mut self,
        exec: &mut Executor<'_, '_>,
        h: &[f32],
        check: bool,
    ) -> Result<(usize, f32)> {
        if let Some(head) = &self.draft_head {
            return head.propose(exec, h, &self.output, self.draft_blocks);
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(head) = &mut self.metal_head {
            return metal::proposal(head, &self.output.weight, h, check);
        }
        // Single-row (M=1) greedy proposals are faster on Oryon CPU than Adreno
        // round-trip sync (6.98 ms vs 7.66 ms, avoiding +37 ms round contention).
        let logits = self.logits(exec, h)?;
        let id = greedy(&logits)?;
        let margin = if check {
            svd::margin(&logits, id)
        } else {
            f32::INFINITY
        };
        self.recycle_logits(logits);
        Ok((id, margin))
    }
    /// Verify K recursive proposals plus a bonus in one causal target pass.
    /// Returned IDs include the correction or bonus. The last ID is unconsumed.
    pub fn speculative_step_with(
        &mut self,
        exec: &mut Executor<'_, '_>,
        token: u32,
        k: usize,
    ) -> Result<Vec<u32>> {
        if self.broken
            || self.last.is_empty()
            || !(1..=8).contains(&k)
            || self.capacity - self.pos <= k
            || token as usize >= self.s.vocab
            || self.identity != Some(self.backend(exec))
        {
            return Err(invalid());
        }
        let draft = self.proposals(exec, token, k, true)?;
        self.verify_burst(exec, &draft)
    }
    fn proposals(
        &mut self,
        exec: &mut Executor<'_, '_>,
        token: u32,
        k: usize,
        greedy: bool,
    ) -> Result<Vec<u32>> {
        let draft = if let Some(draft) = &self.companion {
            let mut anchor = vec![0.; self.s.d];
            let mut mask = anchor.clone();
            self.embed.expand(token as usize * self.s.d, &mut anchor);
            self.embed
                .expand(draft.mask() as usize * self.s.d, &mut mask);
            let mut ids = vec![token];
            ids.extend(draft.propose(self.pos, token, k, &anchor, &mask, |x| {
                if let (true, Some(svd::Proposal::Legacy(head))) = (greedy, &self.draft_head) {
                    let mut scores = Vec::new();
                    head.project(exec, x, &mut scores)?;
                    return Ok(scores);
                }
                self.output.run(exec, x)
            })?);
            self.last_proposals = k;
            ids
        } else {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let k = if self.metal_head.is_some() {
                k.min(3)
            } else {
                k
            };
            self.draft_ids(exec, token, k)?
        };
        Ok(draft)
    }
    pub fn score_points(
        &mut self,
        exec: &mut Executor<'_, '_>,
        token: u32,
        k: usize,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
        if self.broken
            || self.last.is_empty()
            || !(1..=8).contains(&k)
            || self.capacity - self.pos <= k
            || token as usize >= self.s.vocab
            || self.identity != Some(self.backend(exec))
        {
            return Err(invalid());
        }
        let ids = self.proposals(exec, token, k, false)?;
        let inline = self.begin_verify(ids.len());
        let logits = self.forward(exec, &ids, true)?;
        if logits.len() != ids.len() * self.s.vocab || !logits.iter().all(|x| x.is_finite()) {
            return Err(invalid());
        }
        if inline {
            self.scored_ids.clone_from(&ids);
        }
        if let Some(copy) = &mut self.copy {
            copy.history.extend_from_slice(&ids);
        }
        Ok((
            ids,
            logits
                .chunks_exact(self.s.vocab)
                .map(<[f32]>::to_vec)
                .collect(),
        ))
    }
    /// After sampled rejection keep the original boundary armed for stops.
    pub fn trim_points(&mut self, exec: &mut Executor<'_, '_>, keep: &[u32]) -> Result<()> {
        if !keep.is_empty()
            && keep.len() < self.scored_ids.len()
            && self.scored_ids.starts_with(keep)
            && self.identity == Some(self.backend(exec))
        {
            self.commit_short_prefix(keep);
            self.scored_ids.clear();
            return Ok(());
        }
        self.restore_spec()?;
        self.mark_spec();
        self.replay_verified(exec, keep)
    }
    fn draft_ids(&mut self, exec: &mut Executor<'_, '_>, token: u32, k: usize) -> Result<Vec<u32>> {
        let pos = self.pos;
        let mut mtp = self.mtp.take().ok_or_else(invalid)?;
        self.broken = true;
        let draft = (|| -> Result<Vec<u32>> {
            let Attention::Qsa(q) = &mtp.layer.attention else {
                return Err(invalid());
            };
            let mark = q.mark();
            let mut ids = vec![token];
            let mut hidden = self.last.clone();
            let mut e = vec![0.; self.s.d];
            for i in 0..k {
                self.embed.expand(ids[i] as usize * self.s.d, &mut e);
                let (h, next) = mtp.run(exec, &mut e, &mut hidden)?;
                hidden = next;
                let start = std::time::Instant::now();
                let check = i + 1 >= 3 && i + 1 < k && self.draft_margin.is_some();
                let (id, margin) = self.greedy_proposal(exec, &h, check)?;
                DRAFT_TIME.set(
                    DRAFT_TIME
                        .get()
                        .saturating_add(start.elapsed().as_nanos() as u64),
                );
                ids.push(id as u32);
                if check && self.draft_margin.is_some_and(|min| margin < min) {
                    break;
                }
            }
            // Prime from verified hidden states, never recursive draft states.
            let Attention::Qsa(q) = &mut mtp.layer.attention else {
                return Err(invalid());
            };
            q.rewind(pos, mark);
            Ok(ids)
        })();
        self.mtp = Some(mtp);
        let draft = draft?;
        self.last_proposals = draft.len() - 1;
        Ok(draft)
    }
    /// Time the head and MTP catch-up on the same uncommitted prefix.
    /// Both schedules include preparation, fence waits and inverse rotation.
    pub fn profile_verify(
        &mut self,
        exec: &mut Executor<'_, '_>,
        ids: &[u32],
        serial: bool,
    ) -> Result<(u64, [u8; 32])> {
        if self.broken
            || self.mtp.is_none()
            || !(6..=128).contains(&ids.len())
            || self.identity != Some(self.backend(exec))
        {
            return Err(invalid());
        }
        self.mark_spec();
        self.serial_head = serial;
        let result = self.forward(exec, ids, true);
        self.serial_head = false;
        let logits = result?;
        self.restore_spec()?;
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
        let digest = blake3::hash(bytemuck::cast_slice(&logits));
        self.recycle_logits(logits);
        Ok((self.last_head_ns, *digest.as_bytes()))
    }
    fn mark_spec(&mut self) {
        let pos = self.pos;
        let prev = self.ple.prev;
        self.saved_history.clone_from(&self.ple.conv.history);
        self.saved_last.clone_from(&self.last);
        self.pending.clear();
        let layers = &self.layers;
        let mtp = self.mtp.as_ref().map(|m| &m.layer);
        self.rollback
            .resize_with(layers.len() + usize::from(mtp.is_some()), Default::default);
        for layer in layers.iter().chain(mtp) {
            if let Attention::Qsa(q) = &layer.attention {
                self.pending.push(q.mark());
            }
        }
        self.checkpoint = Some((pos, prev));
    }
    fn restore_spec(&mut self) -> Result<()> {
        self.scored_ids.clear();
        let (pos, prev) = self.checkpoint.take().ok_or_else(invalid)?;
        // Restore by swapping ownership, without copying the state back.
        let mut pending = self.pending.iter().copied();
        for (layer, (state, conv)) in self
            .layers
            .iter_mut()
            .chain(self.mtp.iter_mut().map(|m| &mut m.layer))
            .zip(&mut self.rollback)
        {
            match &mut layer.attention {
                Attention::Qsa(q) => q.rewind(pos, pending.next().unwrap()),
                Attention::Gdn(g) => {
                    std::mem::swap(&mut g.state, state);
                    std::mem::swap(&mut g.conv.history, conv);
                }
            }
        }
        self.ple.prev = prev;
        std::mem::swap(&mut self.ple.conv.history, &mut self.saved_history);
        std::mem::swap(&mut self.last, &mut self.saved_last);
        self.pos = pos;
        self.broken = false;
        if let Some(copy) = &mut self.copy {
            copy.history.truncate(pos);
        }
        Ok(())
    }
    /// Reserve K intermediate states for short verification. Callers
    /// include this separate allowance in admission before enabling the path.
    pub fn reserve_verify(&mut self, k: usize, budget: usize) -> Result<()> {
        if !(1..=8).contains(&k)
            || self.pos != 0
            || self.broken
            || !self.ple.conv.checkpoints.is_empty()
        {
            return Err(invalid());
        }
        let mut elements = self.ple.conv.history.len();
        let mut banks = 1;
        for layer in &self.layers {
            if let Attention::Gdn(g) = &layer.attention {
                banks += 2;
                elements = elements
                    .checked_add(g.state.len())
                    .and_then(|v| v.checked_add(g.conv.history.len()))
                    .ok_or_else(invalid)?;
            }
        }
        if crate::fitq_admission::checkpoint_bytes(elements, banks, k)? > budget {
            return Err(Error::other("FITQ verify checkpoint budget exceeded"));
        }
        let allocate = |n| (0..k).map(|_| vec![0.; n]).collect::<Vec<_>>();
        for layer in &mut self.layers {
            if let Attention::Gdn(g) = &mut layer.attention {
                g.checkpoints = allocate(g.state.len());
                g.conv.checkpoints = allocate(g.conv.history.len());
            }
        }
        self.ple.conv.checkpoints = allocate(self.ple.conv.history.len());
        Ok(())
    }

    /// Head plus overlapped MTP catch-up, and inline rollback if used.
    pub fn last_verify_times(&self) -> (u64, Option<u64>) {
        (self.last_head_ns, self.short_commit_ns)
    }

    fn commit_short_prefix(&mut self, ids: &[u32]) {
        let timer = std::time::Instant::now();
        let (start, prev) = self.checkpoint.unwrap();
        let index = ids.len() - 1;
        self.pos = start + ids.len();
        for layer in self
            .layers
            .iter_mut()
            .chain(self.mtp.iter_mut().map(|m| &mut m.layer))
        {
            match &mut layer.attention {
                Attention::Qsa(q) => q.truncate_recent(self.pos),
                Attention::Gdn(g) => {
                    std::mem::swap(&mut g.state, &mut g.checkpoints[index]);
                    std::mem::swap(&mut g.conv.history, &mut g.conv.checkpoints[index]);
                }
            }
        }
        std::mem::swap(
            &mut self.ple.conv.history,
            &mut self.ple.conv.checkpoints[index],
        );
        self.ple.prev = prev;
        for &id in ids {
            self.ple.prev = [
                id,
                if id == self.ple.eos {
                    id
                } else {
                    self.ple.prev[0]
                },
            ];
        }
        let width = self.s.d * 4;
        self.last
            .copy_from_slice(&self.trunk_input[index * width..ids.len() * width]);
        self.trunk_input.truncate(ids.len() * width);
        if let Some(copy) = &mut self.copy {
            copy.history.truncate(start);
            copy.history.extend_from_slice(ids);
        }
        self.short_commit_ns = Some(timer.elapsed().as_nanos() as u64);
    }

    /// Restore the last speculative boundary, replaying only kept inputs.
    pub fn rewind_to(
        &mut self,
        exec: &mut Executor<'_, '_>,
        start: usize,
        keep: &[u32],
    ) -> Result<()> {
        if self.broken
            || self.checkpoint.map(|v| v.0) != Some(start)
            || keep.len() > 128
            || start > self.pos
            || keep.len() > self.pos - start
            || self.identity != Some(self.backend(exec))
        {
            return Err(invalid());
        }
        self.restore_spec()?;
        self.replay_verified(exec, keep)
    }
    fn replay_verified(&mut self, exec: &mut Executor<'_, '_>, ids: &[u32]) -> Result<()> {
        // Keep exact replay below the fused prefill threshold as well.
        #[cfg(feature = "npu-prefill")]
        let width = if matches!(exec, Executor::HybridQFloat(..)) {
            1
        } else {
            32
        };
        #[cfg(not(feature = "npu-prefill"))]
        let width = 32;
        for chunk in ids.chunks(width) {
            let logits = self.prefill(exec, chunk)?;
            self.recycle_logits(logits);
        }
        Ok(())
    }
    /// Verify a target-selected anchor and external greedy proposals.
    /// Reject malformed candidates before arming the rollback journal.
    pub fn verify_linear(&mut self, exec: &mut Executor<'_, '_>, ids: &[u32]) -> Result<Vec<u32>> {
        if self.broken
            || self.last.is_empty()
            || self.identity != Some(self.backend(exec))
            || !(2..=128).contains(&ids.len())
            || ids.len() > self.capacity - self.pos
            || ids.iter().any(|&id| id as usize >= self.s.vocab)
        {
            return Err(invalid());
        }
        self.last_proposals = ids.len() - 1;
        self.verify_burst(exec, ids)
    }
    fn begin_verify(&mut self, width: usize) -> bool {
        self.mark_spec();
        self.short_commit_ns = None;
        let inline = width > 1 && width <= self.ple.conv.checkpoints.len() + 1;
        if inline {
            self.ple.conv.recording = true;
            for layer in &mut self.layers {
                if let Attention::Gdn(g) = &mut layer.attention {
                    g.conv.recording = true;
                }
            }
        }
        self.broken = false;
        inline
    }
    fn verify_burst(&mut self, exec: &mut Executor<'_, '_>, ids: &[u32]) -> Result<Vec<u32>> {
        if !(1..=128).contains(&ids.len()) {
            return Err(invalid());
        }
        let inline = self.begin_verify(ids.len());
        let mut winners = Vec::new();
        let logits = self.forward_with_draft(exec, ids, true, None, Some(&mut winners))?;
        self.broken = true;
        let emitted = if winners.is_empty() {
            burst_winners(&logits, self.s.vocab, ids)?
        } else {
            if winners.len() != ids.len() {
                return Err(invalid());
            }
            let mut emitted = Vec::with_capacity(ids.len());
            for (i, winner) in winners.into_iter().enumerate() {
                let id = winner.ok_or_else(invalid)?;
                emitted.push(id);
                if ids.get(i + 1) != Some(&id) {
                    break;
                }
            }
            emitted
        };
        self.recycle_logits(logits);
        if inline && emitted.len() < ids.len() {
            self.commit_short_prefix(&ids[..emitted.len()]);
        } else if emitted.len() < ids.len() {
            self.restore_spec()?;
            // A correction may itself contain a stop sequence.
            self.mark_spec();
            self.replay_verified(exec, &ids[..emitted.len()])?;
        } else if let Some(copy) = &mut self.copy {
            copy.history.extend_from_slice(ids);
        }
        self.broken = false;
        Ok(emitted)
    }
    /// Propose from a separate MTP KV, then verify against the target. Feed only
    /// the target winner into the next step, never an unverified proposal.
    pub fn verified_step(&mut self, token: u32) -> Result<(usize, bool)> {
        self.verified_step_with(&mut Executor::Cpu, token)
    }
    pub fn verified_step_with(
        &mut self,
        exec: &mut Executor<'_, '_>,
        token: u32,
    ) -> Result<(usize, bool)> {
        let (target, draft) = self.verify_logits(exec, token, false)?;
        let winner = greedy(&target)?;
        let matched = winner == greedy(&draft)?;
        self.recycle_logits(target);
        self.recycle_logits(draft);
        Ok((winner, matched))
    }
    /// Three independent uniforms for draft sampling, acceptance and residual sampling.
    pub fn sampled_step(&mut self, token: u32, temperature: f64, draws: [f64; 3]) -> Result<usize> {
        self.sampled_step_with(&mut Executor::Cpu, token, temperature, draws)
    }
    pub fn sampled_step_with(
        &mut self,
        exec: &mut Executor<'_, '_>,
        token: u32,
        temperature: f64,
        draws: [f64; 3],
    ) -> Result<usize> {
        self.sampled_step_outcome(exec, token, temperature, draws)
            .map(|(id, _)| id)
    }

    /// Return the exact target draw and whether the draft was accepted.
    pub fn sampled_step_outcome(
        &mut self,
        exec: &mut Executor<'_, '_>,
        token: u32,
        temperature: f64,
        draws: [f64; 3],
    ) -> Result<(usize, bool)> {
        if !temperature.is_finite()
            || temperature <= 0.
            || draws.iter().any(|u| !(0.0..1.).contains(u))
        {
            return Err(invalid());
        }
        let (target, draft) = self.verify_logits(exec, token, true)?;
        let mut totals = [0.; 2];
        for ((z, masses), total) in [&target, &draft]
            .into_iter()
            .zip(&mut self.sampled_probs)
            .zip(&mut totals)
        {
            // Fixed boundaries keep the reduction independent of worker count.
            const CHUNK: usize = 4096;
            let mut partial = vec![0.; z.len().div_ceil(CHUNK)];
            parallel(exec.team(), &mut partial, 1, |off, part| {
                for (dst, src) in part.iter_mut().zip(z[off * CHUNK..].chunks(CHUNK)) {
                    let mut max = f32::NEG_INFINITY;
                    for &v in src {
                        if !v.is_finite() {
                            return Err(invalid());
                        }
                        max = max.max(v);
                    }
                    *dst = f64::from(max);
                }
                Ok(())
            })?;
            let max = partial.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            masses.resize(z.len(), 0.);
            let mut jobs: Vec<_> = masses.chunks_mut(CHUNK).zip(&mut partial).collect();
            parallel(exec.team(), &mut jobs, 1, |off, part| {
                for ((dst, sum), src) in part.iter_mut().zip(z[off * CHUNK..].chunks(CHUNK)) {
                    **sum = 0.;
                    for (m, &v) in dst.iter_mut().zip(src) {
                        *m = ((f64::from(v) - max) / temperature).exp();
                        **sum += *m;
                    }
                }
                Ok(())
            })?;
            *total = partial.iter().sum::<f64>();
        }
        self.recycle_logits(target);
        self.recycle_logits(draft);
        let [p, q] = &self.sampled_probs;
        let mut r = draws[0] * totals[1];
        let mut candidate = None;
        for (i, &v) in q.iter().enumerate() {
            if v > 0. {
                candidate = Some(i);
                if r < v {
                    break;
                }
                r -= v
            }
        }
        let candidate = candidate.ok_or_else(invalid)?;
        let id = crate::fitq_draft::verify_masses(p, q, totals, candidate, draws[1], draws[2])?;
        // The normalized residual has zero mass at a rejected candidate.
        Ok((id, id == candidate))
    }
    fn verify_logits(
        &mut self,
        exec: &mut Executor<'_, '_>,
        token: u32,
        sampled: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if self.broken
            || self.last.is_empty()
            || self.pos >= self.capacity
            || token as usize >= self.s.vocab
        {
            return Err(invalid());
        }
        #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
        let overlap = sampled
            && self.gpu.is_some()
            && self
                .mtp
                .as_ref()
                .is_some_and(|m| matches!(m.layer.attention, Attention::Qsa(_)));
        #[cfg(not(all(feature = "fitq-adreno", target_arch = "aarch64")))]
        let overlap = false;
        if sampled {
            self.mark_spec()
        }
        let mut mtp = self.mtp.take().ok_or_else(invalid)?;
        self.broken = true;
        let result = (|| {
            let mut e = vec![0.; self.s.d];
            self.embed.expand(token as usize * self.s.d, &mut e);
            let (h, _) = mtp.run(exec, &mut e, &mut self.last.clone())?;
            if overlap {
                self.broken = false;
                let mut draft = Vec::new();
                let target =
                    self.forward_with_draft(exec, &[token], false, Some((&h, &mut draft)), None)?;
                if let Some(copy) = &mut self.copy {
                    copy.history.push(token);
                }
                return Ok((target, draft));
            }
            let draft = self.logits(exec, &h)?;
            self.broken = false;
            // The MTP row was already written by run; do not prime it a second time.
            Ok((self.prefill(exec, &[token])?, draft))
        })();
        self.mtp = Some(mtp);
        result
    }
}

#[cfg(any(all(test, target_arch = "aarch64"), feature = "fitq-testkit"))]
pub mod testkit;
#[cfg(all(test, target_arch = "aarch64"))]
mod tests;

#[cfg(all(test, target_arch = "aarch64", target_os = "linux"))]
fn oryon_bf16() -> Vec<u8> {
    (0..8192 * 256usize)
        .flat_map(|i| {
            half::bf16::from_f32(((i * 13 + i / 7) % 65) as f32 / 2048. - 0.015625).to_le_bytes()
        })
        .collect::<Vec<_>>()
}

#[cfg(all(test, target_arch = "aarch64", target_os = "linux"))]
fn oryon_mix(bf: &[u8]) -> Mix<'_> {
    let linear = |k, n| Linear {
        #[cfg(feature = "npu-prefill")]
        panel: None,
        #[cfg(feature = "npu-prefill")]
        decode_panel: None,
        k,
        n,
        weight: Weight::Panels(
            exact::Panels::new(
                &Exact {
                    bytes: bf,
                    dtype: "BF16",
                    width: 2,
                },
                k,
            )
            .unwrap(),
        ),
    };
    Mix {
        norm: vec![1.; 8192],
        down: linear(8192, 256),
        up: linear(256, 8192),
        inject: Some(Linear {
            #[cfg(feature = "npu-prefill")]
            panel: None,
            #[cfg(feature = "npu-prefill")]
            decode_panel: None,
            k: 8192,
            n: 4,
            weight: Weight::Exact(Exact {
                bytes: &bf[..4 * 8192 * 2],
                dtype: "BF16",
                width: 2,
            }),
        }),
    }
}

#[cfg(all(test, target_arch = "aarch64", target_os = "linux"))]
#[test]
fn fitq_mix_matches_serial() -> Result<()> {
    let ids = sched::online_allowed_cpus();
    let pool = sched::Pool::new(
        &ids[..ids.len().min(5)],
        std::time::Duration::from_micros(50),
    )?;
    let team = crate::fitq_experts::CpuTeam::for_test(&pool);
    let bf = oryon_bf16();
    let mix = oryon_mix(&bf);
    for t in 1..=8 {
        let x: Vec<_> = (0..8192 * t)
            .map(|i| ((i * 27 % 103) as f32 - 51.) / 61.)
            .collect();
        let expected = mix.mix(&mut Executor::Cpu, &x)?;
        let actual = mix.mix(&mut Executor::CpuTeam(&team), &x)?;
        assert_eq!(
            bytemuck::cast_slice::<_, u32>(&actual.0),
            bytemuck::cast_slice::<_, u32>(&expected.0)
        );
        assert_eq!(
            bytemuck::cast_slice::<_, u32>(&actual.1),
            bytemuck::cast_slice::<_, u32>(&expected.1)
        );
    }
    Ok(())
}

#[cfg(all(test, target_arch = "aarch64", target_os = "linux"))]
#[test]
#[ignore = "40-layer physical X Elite CPU microbench, release only, 2 GiB"]
fn fitq_oryon_trunk() -> Result<()> {
    use crate::fitq_experts::{oryon_fixture, CpuTeam};
    use sched::placement::{fitq_pools, read_cpu_tree};
    use std::time::{Duration, Instant};
    let data = read_cpu_tree(std::path::Path::new("/sys/devices/system/cpu"))?;
    let allowed = sched::online_allowed_cpus();
    let weights: Vec<u8> = (0..1344usize << 20)
        .map(|i| (73 * i + i / 111 + i / 8192) as u8)
        .collect();
    let (mut experts, trunk) = oryon_fixture(&weights);
    let bf = oryon_bf16();
    let mixes: Vec<_> = (0..40).map(|_| oryon_mix(&bf)).collect();
    for cores in [8, 10, 11, 12, 12, 11, 10, 8] {
        let (ids, _) = fitq_pools(&data, &allowed, Some(cores), None).unwrap();
        assert_eq!(ids.len(), cores);
        let pool = sched::Pool::new(&ids, Duration::from_millis(2))?;
        let team = CpuTeam::new(&pool)?;
        let mut exec = Executor::CpuTeam(&team);
        println!("cores {ids:?}");
        for t in [1, 4, 6, 8] {
            let routes: Vec<[Route; 9]> = (0..t)
                .map(|i| {
                    std::array::from_fn(|j| Route {
                        expert: if j == 8 { 16 } else { (i * 2 + j) % 16 },
                        weight: (j + 1) as f32 / 45.,
                    })
                })
                .collect();
            let slices: Vec<_> = routes.iter().map(|r| r.as_slice()).collect();
            let mut x = vec![0.; t * 8192];
            let mut h = vec![0.; t * 4096];
            let mut y = vec![0.; t * 2048];
            for rep in 0..4 {
                for (i, v) in x.iter_mut().enumerate() {
                    *v = ((i * 71 % 137) as f32 - 68.) / 73.;
                }
                let start = Instant::now();
                for (l, (mix, w)) in mixes.iter().zip(&trunk).enumerate() {
                    let (mut f, inject) = mix.mix(&mut exec, &x)?;
                    exec.dense(w, &f, &mut h)?;
                    for (a, b) in f
                        .as_chunks_mut::<2048>()
                        .0
                        .iter_mut()
                        .zip(h.as_chunks::<4096>().0.iter())
                    {
                        for (v, r) in a.iter_mut().zip(b) {
                            *v += r;
                        }
                    }
                    experts.forward(&mut exec, l, &f, &slices, &mut y)?;
                    combine(&exec, &mut x, &y, &inject)?;
                }
                let ns = start.elapsed().as_nanos();
                assert!(x.iter().all(|v| v.is_finite()));
                if rep != 0 {
                    println!(
                        "trunk {cores} {t} {ns} {:x}",
                        crc32fast::hash(bytemuck::cast_slice(&x))
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(all(test, target_arch = "aarch64", target_os = "linux"))]
#[test]
fn fitq_rotation_groups_match_independent_projections() -> Result<()> {
    use crate::fitq_experts::{CpuTeam, MatrixFixture};
    use fitq::code::CodeId;
    let cpus = sched::online_allowed_cpus();
    let pool = sched::Pool::new(
        &cpus[..cpus.len().min(3)],
        std::time::Duration::from_micros(50),
    )?;
    let team = CpuTeam::for_test(&pool);
    let mut exec = Executor::CpuTeam(&team);
    let fixture = MatrixFixture::new();
    let layers = [CodeId::Fq3p5, CodeId::Fq4, CodeId::Fq6, CodeId::Fq2];
    let layers: [_; 4] = std::array::from_fn(|i| {
        let mut m = fixture.matrix(layers[i], 256, 768);
        if i % 2 == 1 {
            m.signs = &[0xa6; 32];
        }
        Linear {
            #[cfg(feature = "npu-prefill")]
            panel: None,
            #[cfg(feature = "npu-prefill")]
            decode_panel: None,
            weight: Weight::Packed(Box::new(m)),
            k: 256,
            n: 768,
        }
    });
    let mut y: [Vec<f32>; 4] = Default::default();
    for t in [1, 8, 17] {
        let x: Vec<_> = (0..t * 256)
            .map(|i| ((i * 37 % 151) as f32 - 75.) / 59.)
            .collect();
        let expected = layers
            .each_ref()
            .map(|l| l.run(&mut Executor::Cpu, &x).unwrap());
        project_group(&mut exec, &x, layers.each_ref(), y.each_mut())?;
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (out, want) in y.iter().zip(&expected) {
            assert_eq!(bits(out), bits(want));
        }
        let [a, b, _, _] = &mut y;
        for i in [2, 1] {
            a.fill(f32::NAN);
            b.fill(f32::NAN);
            project_pair(&mut exec, &x, [&layers[0], &layers[i]], [a, b])?;
            assert_eq!(bits(a), bits(&expected[0]));
            assert_eq!(bits(b), bits(&expected[i]));
        }
    }
    Ok(())
}

#[cfg(all(
    test,
    feature = "npu-prefill",
    target_arch = "aarch64",
    target_os = "linux"
))]
#[test]
fn fitq_hybrid_host_group_shares_rotations_and_preserves_scaling() -> Result<()> {
    use crate::fitq_experts::{CpuTeam, MatrixFixture};
    use fitq::code::CodeId;
    use oxn::fitq::{Code, Shape, Staging};
    let cpus = sched::online_allowed_cpus();
    let pool = sched::Pool::new(&cpus[..cpus.len().min(3)], std::time::Duration::ZERO)?;
    let team = CpuTeam::for_test(&pool);
    let fixture = MatrixFixture::new();
    let layers = [4096, 768, 512, 128].map(|n| Linear {
        panel: None,
        decode_panel: None,
        weight: Weight::Packed(Box::new(fixture.matrix(CodeId::Fq6, 256, n))),
        k: 256,
        n,
    });
    let mut emu = oxn::emu::Emu::new(1 << 20, 1);
    let mut stage = Staging::new(
        &mut emu,
        Shape {
            m: 128,
            k: 256,
            n: 4096,
            code: Code::Fq6,
        },
    )
    .map_err(Error::other)?;
    let mut exec = Executor::Hybrid(&team, &mut stage);
    for t in [64, 65] {
        let x: Vec<_> = (0..t * 256)
            .map(|i| ((i * 71 % 137) as f32 - 68.) / 73.)
            .collect();
        let expected = layers.each_ref().map(|l| l.run(&mut exec, &x).unwrap());
        let mut dst: [Vec<f32>; 4] = Default::default();
        GROUP_JOBS.with_borrow_mut(|s| *s = GroupScratch::default());
        project_group(&mut exec, &x, layers.each_ref(), dst.each_mut())?;
        for (actual, want) in dst.iter().zip(expected) {
            assert_eq!(
                bytemuck::cast_slice::<_, u32>(actual),
                bytemuck::cast_slice::<_, u32>(&want)
            );
        }
        // Equality alone would also pass with four independent dispatches.
        if std::env::var("OXE_FITQ_HOST_FQ6").as_deref() != Ok("0") {
            GROUP_JOBS.with_borrow(|s| {
                assert!(!s.jobs.is_empty());
                assert_eq!(s.a.iter().filter(|a| !a.is_empty()).count(), 1);
            });
        }
    }
    Ok(())
}
