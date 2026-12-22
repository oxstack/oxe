//! Native Qwen4 causal text graph. Bounded ubatches with independent session KV.
#[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
mod adreno;
mod exact;
mod qsa;
mod schema;
mod svd;
use crate::{
    fitq_admission::FitqExpertResidency,
    fitq_draft::{greedy, PrefillIdentity},
    fitq_experts::{Executor, Experts, Route},
    fitq_model::{invalid, Matrix, Views},
    fitq_ple::FitqPle,
};
use qsa::Qsa;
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
fn grouped(x: &mut [f32], w: &[f32], d: usize) {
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
enum Weight<'a> {
    Packed(Box<Matrix<'a>>),
    Exact(Exact<'a>),
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    Panels(exact::Panels),
}
struct Linear<'a> {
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
            #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
            if w.dtype == "BF16" && n.is_multiple_of(8) && n >= 32 && k > 0 {
                let panels = exact::Panels::new(&w, k)?;
                v.release_pages(name)?;
                return Ok(Self {
                    weight: Weight::Panels(panels),
                    k,
                    n,
                });
            }
            Weight::Exact(w)
        };
        Ok(Self { weight, k, n })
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
        match &self.weight {
            Weight::Packed(m) => exec.dense(m, x, y)?,
            #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
            Weight::Panels(p) => p.project(exec, x, self.k, self.n, y)?,
            Weight::Exact(w) => w.project(exec, x, self.k, self.n, y)?,
        }
        Ok(())
    }
}
/// One activation per input block, one pool join for all four projections.
/// Charge the entire mixed GDN group (including both BF16 gates) to packed.
fn project_group(
    exec: &mut Executor<'_, '_>,
    x: &[f32],
    layers: [&Linear<'_>; 4],
    mut dst: [&mut Vec<f32>; 4],
) -> Result<()> {
    #[cfg(feature = "npu-prefill")]
    if let Executor::HybridQFloat(team, stage, min_n) = exec {
        let tokens = x.len() / layers[0].k;
        if tokens >= 64 {
            // QSA has one wide projection and three narrow ones. GDN
            // has two wide projections followed by the two BF16 gates.
            let wide = layers
                .iter()
                .take_while(|l| {
                    let Weight::Packed(m) = &l.weight else {
                        return false;
                    };
                    m.plan.code == fitq::code::CodeId::Fq6
                        && m.plan.order == fitq::descriptor::TileOrder::InputMajor
                        && l.n.is_multiple_of(128)
                        && m.out_signs.is_some()
                        && (*min_n..=8192).contains(&l.n)
                })
                .count();
            if (1..4).contains(&wide) && layers[wide..].iter().all(|l| l.n < *min_n) {
                let _timer = Timer::start(3);
                let (dense, narrow) = dst.split_at_mut(wide);
                let team = *team;
                return std::thread::scope(|scope| {
                    let cpu =
                        std::thread::Builder::new().spawn_scoped(scope, || -> Result<()> {
                            let mut cpu = Executor::CpuTeam(team);
                            if let Some(Weight::Packed(first)) =
                                layers[wide..].first().map(|l| &l.weight)
                            {
                                if layers[wide..].iter().all(|l| {
                                    matches!(&l.weight, Weight::Packed(m) if m.signs == first.signs)
                                }) {
                                    let mut a = Vec::new();
                                    crate::fitq_experts::prepare_into(first, x, &mut a)?;
                                    for (l, y) in layers[wide..].iter().zip(narrow) {
                                        let Weight::Packed(m) = &l.weight else {
                                            unreachable!();
                                        };
                                        y.resize(l.n * tokens, 0.);
                                        cpu.dense_prepared(m, &a, tokens, y)?;
                                    }
                                    return Ok(());
                                }
                            }
                            for (l, y) in layers[wide..].iter().zip(narrow) {
                                l.run_into(&mut cpu, x, y)?;
                            }
                            Ok(())
                        })?;
                    let mut npu = Executor::HybridQFloat(team, stage, *min_n);
                    for (l, y) in layers[..wide].iter().zip(dense) {
                        l.run_into(&mut npu, x, y)?;
                    }
                    cpu.join().map_err(|_| invalid())?
                });
            }
            for (l, y) in layers.iter().zip(dst.iter_mut()) {
                l.run_into(exec, x, y)?;
            }
            return Ok(());
        }
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    if let (Some(team), Weight::Packed(first)) = (exec.team(), &layers[0].weight) {
        let k = first.plan.k;
        let t = x.len() / k;
        if t > 0
            && t <= LIMIT
            && x.len() == t * k
            && layers.iter().all(|l| {
                l.k == k
                    && match &l.weight {
                        Weight::Packed(m) => m.signs == first.signs && m.plan.n.is_multiple_of(128),
                        Weight::Panels(_) => l.n <= 128,
                        _ => false,
                    }
            })
        {
            let _timer = Timer::start(3);
            // A narrow strip walks K with a multi-KiB stride. Keep
            // enough adjacent tiles in each job to stream complete lines.
            let tile = if t <= 8 { 640 } else { 256 };
            let mut jobs = Vec::new();
            for (i, l) in layers.iter().enumerate() {
                dst[i].resize(l.n * t, 0.);
                for start in (0..l.n).step_by(tile) {
                    jobs.push((i, start));
                }
            }
            let mut a = Vec::new();
            let mut tmp = Vec::new();
            for (batch, src) in x.chunks(16 * k).enumerate() {
                let count = src.len() / k;
                crate::fitq_experts::prepare_into(first, src, &mut a)?;
                tmp.resize(jobs.len() * count * tile, 0.);
                crate::fitq_experts::steal(team, &mut tmp, count * tile, |idx, out| {
                    let (i, start) = jobs[idx];
                    let l = layers[i];
                    match &l.weight {
                        Weight::Packed(m) => {
                            m.tile(start, &a, count, &mut out[..count * tile.min(l.n - start)])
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
            return Ok(());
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
    fn projections(&self, exec: &mut Executor<'_, '_>, x: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
        if let (
            Some(team),
            Weight::Panels(down),
            Some(Linear {
                weight: Weight::Exact(inject),
                k,
                n: 4,
            }),
        ) = (exec.team(), &self.down.weight, &self.inject)
        {
            let t = x.len() / self.down.k;
            if (1..=8).contains(&t) && *k == self.down.k && self.down.n == 256 && x.len() == t * k {
                let _timer = Timer::start(2);
                // Schedule the four inject outputs alongside the down panels.
                let mut tmp = vec![0.; 9 * 32 * t];
                crate::fitq_experts::steal(team, &mut tmp, 32 * t, |job, y| {
                    if job == 0 {
                        inject.columns(x, *k, 0, 4, &mut y[..4 * t]);
                    } else {
                        down.columns(x, *k, (job - 1) * 32, 32, y);
                    }
                    Ok(())
                })?;
                let mut lo = vec![0.; 256 * t];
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
        let lo = self.down.run(exec, x)?;
        let inject = if let Some(w) = &self.inject {
            w.run(exec, x)?
        } else {
            vec![]
        };
        Ok((lo, inject))
    }
    fn mix(&self, exec: &mut Executor<'_, '_>, x: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let d = self.norm.len() / 4;
        let mut xn = x.to_vec();
        grouped(&mut xn, &self.norm, d);
        let (mut lo, inject) = self.projections(exec, &xn)?;
        for z in &mut lo {
            *z = silu(*z * 0.25)
        }
        let gate = self.up.run(exec, &lo)?;
        let mut out = vec![0.; x.len() / 4];
        for (i, (a, b)) in xn.iter().zip(gate).enumerate() {
            out[i / (4 * d) * d + i % d] += a * sigmoid(b) * 0.25;
        }
        Ok((out, inject))
    }
}
fn combine(x: &mut [f32], block: &[f32], inject: &[f32]) {
    let d = x.len() / inject.len();
    for (i, row) in x.chunks_exact_mut(d).enumerate() {
        let gate = 2. * sigmoid(inject[i] * 0.25);
        for (a, b) in row.iter_mut().zip(&block[i / 4 * d..]) {
            *a += gate * b
        }
    }
}
struct Conv {
    w: Vec<f32>,
    history: Vec<f32>,
    dilation: usize,
}
impl Conv {
    fn load(v: &Views<'_>, p: &str, n: usize, dilation: usize) -> Result<Self> {
        Ok(Self {
            w: vector(v, &format!("{p}.conv1d.weight"), &[n, 1, 4])?,
            history: vec![0.; 3 * n * dilation],
            dilation,
        })
    }
    fn step(&mut self, x: &mut [f32]) {
        let n = x.len();
        for (i, z) in x.iter_mut().enumerate() {
            let w = &self.w[4 * i..];
            let mut a = w[3] * *z;
            for (j, &c) in w[..3].iter().enumerate() {
                a += c * self.history[i + j * n * self.dilation]
            }
            self.history[i] = *z;
            *z = silu(a)
        }
        self.history.rotate_left(n);
    }
}
struct Gdn<'a> {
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
            s,
        })
    }
    fn run(&mut self, exec: &mut Executor<'_, '_>, x: &[f32]) -> Result<Vec<f32>> {
        let _timer = Timer::start(0);
        let [mut qkv, mut z, mut alpha, mut beta] = Default::default();
        project_group(
            exec,
            x,
            [&self.qkv, &self.z, &self.alpha, &self.beta],
            [&mut qkv, &mut z, &mut alpha, &mut beta],
        )?;
        let nk = 128 * self.s.keys;
        let nv = 128 * self.s.values;
        for row in qkv.chunks_exact_mut(2 * nk + nv) {
            self.conv.step(row);
            for v in row[..2 * nk].as_chunks_mut::<128>().0 {
                let scale = (dot(v, v) + 1e-6).sqrt().recip();
                for a in v {
                    *a *= scale
                }
            }
        }
        // The column scheduler gives each head one owner for the full batch.
        // Take each disjoint state slice once, outside the recurrence.
        let mut heads = self.state.as_chunks_mut::<16384>().0.iter_mut();
        let states: [std::sync::Mutex<Option<&mut [f32; 16384]>>; 32] =
            std::array::from_fn(|_| std::sync::Mutex::new(heads.next()));
        let tokens = x.len() / self.s.d;
        crate::fitq_experts::columns(exec.team(), &mut z, 128, tokens, true, |base, part| {
            let width = part.len() / tokens;
            for local in 0..width / 128 {
                let h = base / 128 + local;
                let state = states[h].lock().unwrap().take().ok_or_else(invalid)?;
                for (t, row) in qkv.chunks_exact(2 * nk + nv).enumerate() {
                    // Source V rows are grouped by key head, not tiled as in GGUF.
                    let off = h / (self.s.values / self.s.keys) * 128;
                    let q = &row[off..][..128];
                    let k = &row[nk + off..][..128];
                    let v = &row[2 * nk + 128 * h..];
                    let idx = t * self.s.values + h;
                    let a = alpha[idx] + self.dt[h];
                    let decay = (-self.a[h].exp() * (a.max(0.) + (-a.abs()).exp().ln_1p())).exp();
                    let b = sigmoid(beta[idx]);
                    let mut y = [0.; 128];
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
                    for a in &mut y {
                        *a /= 128f32.sqrt();
                    }
                    rms(&mut y, &self.norm);
                    for (g, value) in part[t * width + local * 128..].iter_mut().zip(y) {
                        *g = sigmoid(*g) * value
                    }
                }
            }
            Ok(())
        })?;
        self.out.run(exec, &z)
    }
}
fn rope(x: &mut [f32], pos: usize) {
    for i in 0..32 {
        let (s, c) = (pos as f32 * 10000000f32.powf(-(i as f32) / 32.)).sin_cos();
        let a = x[i];
        let b = x[32 + i];
        x[i] = a * c - b * s;
        x[32 + i] = b * c + a * s;
    }
}
struct Ple<'a> {
    io: FitqPle,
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
    fn run(
        &mut self,
        exec: &mut Executor<'_, '_>,
        tokens: &[u32],
        hidden: &mut [f32],
    ) -> Result<()> {
        let _timer = Timer::start(5);
        let d = self.cn.len() / 4;
        let mut emb = vec![0.; tokens.len() * 2048];
        for (&token, out) in tokens.iter().zip(emb.as_chunks_mut::<2048>().0) {
            let mix = (token as u64).wrapping_mul(self.mult[0])
                ^ (self.prev[0] as u64).wrapping_mul(self.mult[1]);
            let long = mix ^ (self.prev[1] as u64).wrapping_mul(self.mult[2]);
            let ids = std::array::from_fn(|h| {
                self.offset[h] + (if h < 8 { mix } else { long }) % self.vocab[h]
            });
            self.io.gather(ids, out)?;
            if self.scale != 1. {
                for x in out {
                    *x *= self.scale;
                }
            }
            self.prev = [
                token,
                if token == self.eos {
                    self.eos
                } else {
                    self.prev[0]
                },
            ];
        }
        let mut key = self.key.run(exec, &emb)?;
        let val = self.value.run(exec, &emb)?;
        let mut query = hidden.to_vec();
        grouped(&mut key, &self.kn, d);
        grouped(&mut query, &self.qn, d);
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
        for (dst, &g) in hidden.iter_mut().zip(&key) {
            *dst += g
        }
        grouped(&mut key, &self.cn, d);
        for row in key.chunks_exact_mut(4 * d) {
            self.conv.step(row)
        }
        for (dst, c) in hidden.iter_mut().zip(key) {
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
        shared: Option<&[Linear<'_>; 3]>,
    ) -> Result<()> {
        let (a, inj) = self.attn_mix.mix(exec, x)?;
        match &mut self.attention {
            Attention::Qsa(m) => combine(x, m.run(exec, &a)?, &inj),
            Attention::Gdn(m) => combine(x, &m.run(exec, &a)?, &inj),
        }
        let (f, inj) = self.ffn_mix.mix(exec, x)?;
        let logits = self.router.run(exec, &f)?;
        let gates = self.shared_gate.run(exec, &f)?;
        let routes = &mut self.routes;
        routes.clear();
        for (row, &g) in logits.chunks_exact(self.s.experts).zip(&gates) {
            if !row.iter().all(|a| a.is_finite()) || !g.is_finite() {
                return Err(invalid());
            }
            let mut all: [usize; 256] = std::array::from_fn(|i| i);
            let ids = &mut all[..row.len()];
            ids.select_nth_unstable_by(self.s.active - 1, |&i, &j| {
                row[j].total_cmp(&row[i]).then(i.cmp(&j))
            });
            ids[..self.s.active]
                .sort_unstable_by(|&i, &j| row[j].total_cmp(&row[i]).then(i.cmp(&j)));
            let max = row[ids[0]];
            let start = routes.len();
            routes.extend(ids[..self.s.active].iter().map(|&expert| Route {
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
        let mut y = vec![0.; f.len()];
        let timer = Timer::start(4);
        if gates.len() == 1 {
            experts.forward(exec, l, &f, &[routes], &mut y)?;
        } else {
            let len = self.s.active + usize::from(shared.is_none());
            experts.forward(
                exec,
                l,
                &f,
                &routes.chunks_exact(len).collect::<Vec<_>>(),
                &mut y,
            )?;
        }
        drop(timer);
        if let Some([gate, up, down]) = shared {
            let mut z = gate.run(exec, &f)?;
            for (a, b) in z.iter_mut().zip(up.run(exec, &f)?) {
                *a = silu(*a) * b
            }
            for (i, (a, b)) in y.iter_mut().zip(down.run(exec, &z)?).enumerate() {
                *a += sigmoid(gates[i / self.s.d]) * b
            }
        }
        combine(x, &y, &inj);
        Ok(())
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
        self.layer
            .run(exec, &mut h, &mut self.experts, 0, Some(&self.shared))?;
        Ok((self.head.mix(exec, &h)?.0, h))
    }
}
/// One strict causal session. State is private to this instance, never persisted.
/// A failed execution poisons the session since some layers may have advanced.
pub struct FitqQwen4Engine<'a> {
    embed: Exact<'a>,
    layers: Vec<Layer<'a>>,
    experts: Experts<'a>,
    ple: Ple<'a>,
    head: Mix<'a>,
    output: Linear<'a>,
    head_digest: Option<String>,
    draft_head: Option<svd::DraftHead>,
    #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
    gpu: Option<oxe_gpu::fitq2::Plan>,
    mtp: Option<Mtp<'a>>,
    rollback: Vec<(Vec<f32>, Vec<f32>)>,
    last: Vec<f32>,
    pos: usize,
    capacity: usize,
    broken: bool,
    identity: Option<PrefillIdentity>,
    s: Shape,
}
impl<'a> FitqQwen4Engine<'a> {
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
            embed: Exact::load(v, &format!("{ROOT}.embed_tokens.weight"), &[s.vocab, s.d])?,
            layers,
            experts: Experts::build(v, mode, prior, s.layers, s.experts, s.d, s.ff)?,
            ple: Ple::load(v, s, budget)?,
            head: Mix::load(v, &format!("{ROOT}.hyper_connection_mixer"), s, false)?,
            #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
            gpu: None,
            output: Linear::load(v, "lm_head.weight", s.d, s.vocab)?,
            head_digest: v.model.manifest()["meta"]["tensor_sha256"]["lm_head.weight"]
                .as_str()
                .map(str::to_owned),
            draft_head: None,
            mtp: if mtp { Some(Mtp::load(v, s)?) } else { None },
            rollback: Vec::new(),
            last: Vec::new(),
            pos: 0,
            capacity: LIMIT,
            broken: false,
            identity: None,
            s,
        })
    }
    /// Increase the default 2048-token context only after checking the explicit
    /// KV budget. Native MTP owns one additional independent QSA cache.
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
        self.identity = None;
        self.broken = false;
        self.last.clear();
        self.ple.prev = [self.ple.eos; 2];
        self.ple.conv.history.fill(0.);
        for l in self
            .layers
            .iter_mut()
            .chain(self.mtp.iter_mut().map(|m| &mut m.layer))
        {
            match &mut l.attention {
                Attention::Qsa(q) => q.reset(),
                Attention::Gdn(g) => {
                    g.state.fill(0.);
                    g.conv.history.fill(0.);
                }
            }
        }
    }
    pub fn enable_adreno(&mut self) -> Result<()> {
        #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
        {
            let Weight::Packed(m) = &self.output.weight else {
                return Err(invalid());
            };
            self.gpu = Some(adreno::load(m)?);
            Ok(())
        }
        #[cfg(not(all(feature = "fitq-adreno", target_arch = "aarch64")))]
        Err(Error::other(
            "Adreno requires ARM64 and feature fitq-adreno",
        ))
    }
    fn logits(&mut self, exec: &mut Executor<'_, '_>, x: &[f32]) -> Result<Vec<f32>> {
        #[cfg(all(feature = "fitq-adreno", target_arch = "aarch64"))]
        if let Some(gpu) = &mut self.gpu {
            let Weight::Packed(m) = &self.output.weight else {
                return Err(invalid());
            };
            let _timer = Timer::start(6);
            let mut result = Vec::new();
            for row in x.chunks_exact(self.s.d) {
                result.extend(adreno::run(gpu, m, row)?);
            }
            return Ok(result);
        }
        self.output.run(exec, x)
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
    /// Return full logits for the final position. Decode always uses ARM64 A8.
    pub fn prefill(&mut self, exec: &mut Executor<'_, '_>, tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward(exec, tokens, false)
    }
    fn forward(
        &mut self,
        exec: &mut Executor<'_, '_>,
        tokens: &[u32],
        all: bool,
    ) -> Result<Vec<f32>> {
        if self.broken
            || tokens.is_empty()
            || tokens.len() > LIMIT
            || tokens.len() > self.capacity - self.pos
            || tokens.iter().any(|&t| t as usize >= self.s.vocab)
        {
            return Err(Error::other("FITQ session invalid or capacity exceeded"));
        }
        let backend = match exec {
            Executor::Cpu | Executor::CpuTeam(_) => PrefillIdentity::OryonA8_128,
            #[cfg(feature = "npu-prefill")]
            Executor::HybridQFloat(_, _, n) => PrefillIdentity::HexagonQFloat(*n),
            #[cfg(feature = "npu-prefill")]
            Executor::Hexagon(_) | Executor::Hybrid(..) => PrefillIdentity::HexagonA8_128,
        };
        if tokens.len() > 1 && self.identity.is_some_and(|id| id != backend) {
            return Err(invalid());
        }
        self.identity.get_or_insert(backend);
        self.broken = true;
        let d = self.s.d;
        let mut x = vec![0.; tokens.len() * 4 * d];
        for (&tok, h) in tokens.iter().zip(x.chunks_exact_mut(4 * d)) {
            self.embed.expand(tok as usize * d, &mut h[..d]);
            for i in 1..4 {
                h.copy_within(..d, i * d)
            }
        }
        for (i, layer) in self.layers.iter_mut().enumerate() {
            if i == 1 {
                self.ple.run(exec, tokens, &mut x)?
            }
            layer.run(exec, &mut x, &mut self.experts, i, None)?;
        }
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.prime(exec, &self.embed, tokens, &self.last, &x)?;
        }
        self.last = x[x.len() - 4 * d..].to_vec();
        let y = self.head.mix(exec, if all { &x } else { &self.last })?.0;
        let logits = self.logits(exec, &y)?;
        greedy(&logits)?;
        self.pos += tokens.len();
        self.broken = false;
        Ok(logits)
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
            || !(1..=5).contains(&k)
            || self.capacity - self.pos <= k
            || token as usize >= self.s.vocab
            || !matches!(exec, Executor::Cpu | Executor::CpuTeam(_))
            || self.identity != Some(PrefillIdentity::OryonA8_128)
        {
            return Err(invalid());
        }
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
                let id = match &self.draft_head {
                    Some(head) => head.propose(exec, &h, &self.output)?,
                    None => greedy(&self.logits(exec, &h)?)?,
                };
                DRAFT_TIME.set(
                    DRAFT_TIME
                        .get()
                        .saturating_add(start.elapsed().as_nanos() as u64),
                );
                ids.push(id as u32);
            }
            // Prime from verified hidden states, never recursive draft states.
            let Attention::Qsa(q) = &mut mtp.layer.attention else {
                return Err(invalid());
            };
            q.rewind(pos, mark);
            Ok(ids)
        })();
        self.mtp = Some(mtp);
        self.verify_burst(exec, &draft?)
    }
    fn verify_burst(&mut self, exec: &mut Executor<'_, '_>, ids: &[u32]) -> Result<Vec<u32>> {
        let pos = self.pos;
        let prev = self.ple.prev;
        let history = self.ple.conv.history.clone();
        let last = self.last.clone();
        let mut state_count = 0;
        let mut pending = Vec::new();
        for layer in self.layers.iter().chain(self.mtp.iter().map(|m| &m.layer)) {
            match &layer.attention {
                Attention::Qsa(q) => pending.push(q.mark()),
                Attention::Gdn(g) => {
                    if self.rollback.len() == state_count {
                        self.rollback.push(Default::default());
                    }
                    let (state, conv) = &mut self.rollback[state_count];
                    state.clone_from(&g.state);
                    conv.clone_from(&g.conv.history);
                    state_count += 1;
                }
            }
        }
        self.broken = false;
        let logits = self.forward(exec, ids, true)?;
        self.broken = true;
        let mut emitted = Vec::new();
        for (i, row) in logits.chunks_exact(self.s.vocab).enumerate() {
            let winner = greedy(row)? as u32;
            emitted.push(winner);
            if ids.get(i + 1) != Some(&winner) {
                break;
            }
        }
        if emitted.len() < ids.len() {
            let mut states = self.rollback.iter_mut();
            let mut pending = pending.into_iter();
            for layer in self
                .layers
                .iter_mut()
                .chain(self.mtp.iter_mut().map(|m| &mut m.layer))
            {
                match &mut layer.attention {
                    Attention::Qsa(q) => q.rewind(pos, pending.next().unwrap()),
                    Attention::Gdn(g) => {
                        let (state, conv) = states.next().unwrap();
                        std::mem::swap(&mut g.state, state);
                        std::mem::swap(&mut g.conv.history, conv);
                    }
                }
            }
            self.ple.prev = prev;
            self.ple.conv.history = history;
            self.last = last;
            self.pos = pos;
            self.broken = false;
            self.prefill(exec, &ids[..emitted.len()])?;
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
        let (target, draft) = self.verify_logits(exec, token)?;
        let winner = greedy(&target)?;
        Ok((winner, winner == greedy(&draft)?))
    }
    /// Three independent uniforms for draft sampling, acceptance and residual sampling.
    pub fn sampled_step(&mut self, token: u32, temperature: f64, draws: [f64; 3]) -> Result<usize> {
        if !temperature.is_finite()
            || temperature <= 0.
            || draws.iter().any(|u| !(0.0..1.).contains(u))
        {
            return Err(invalid());
        }
        let (target, draft) = self.verify_logits(&mut Executor::Cpu, token)?;
        let masses = |z: &[f32]| -> Result<Vec<f64>> {
            let max = f64::from(z[greedy(z)?]);
            Ok(z.iter()
                .map(|x| ((f64::from(*x) - max) / temperature).exp())
                .collect())
        };
        let p = masses(&target)?;
        let q = masses(&draft)?;
        let mut r = draws[0] * q.iter().sum::<f64>();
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
        crate::fitq_draft::verify_sampled(
            &p,
            &q,
            candidate.ok_or_else(invalid)?,
            draws[1],
            draws[2],
        )
    }
    fn verify_logits(
        &mut self,
        exec: &mut Executor<'_, '_>,
        token: u32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if self.broken
            || self.last.is_empty()
            || self.pos >= self.capacity
            || token as usize >= self.s.vocab
        {
            return Err(invalid());
        }
        let mut mtp = self.mtp.take().ok_or_else(invalid)?;
        self.broken = true;
        let result = (|| {
            let mut e = vec![0.; self.s.d];
            self.embed.expand(token as usize * self.s.d, &mut e);
            let (h, _) = mtp.run(exec, &mut e, &mut self.last.clone())?;
            let draft = self.logits(exec, &h)?;
            greedy(&draft)?;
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
