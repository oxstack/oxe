//! Strict-only MiniCPM5-15B-A2.5B target. No GGUF conversion or shared KV.
//! Open a [`Checkpoint`], then borrow it with [`Engine::new`]. Checkpoints use
//! original tensor names, per-head interleaved Q/gate, exact embedding/norms
//! and correction bias, and tiled FITQ matrices (router may also be exact).
mod load;
mod moe;
#[cfg(any(test, feature = "npu-prefill"))]
mod npu;
#[cfg(all(test, target_arch = "aarch64"))]
mod tests;
use crate::spec_tree::{leviathan_verify, Decision, Proposal};
use fitq::{
    activation::{Activation128, ActivationCache, ActivationKey},
    code::CodeId,
    cpu::{Backend, Projection},
};
pub use load::Checkpoint;
use load::{Layer, Matrix, Weights};
use std::{
    io::{Error, Result},
    path::Path,
};

const HEAD: usize = 128;
const BATCH: usize = 16;
#[derive(Clone, Copy)]
struct Geometry {
    hidden: usize,
    heads: usize,
    kv: usize,
    layers: usize,
    experts: usize,
    top: usize,
    ff: usize,
    dense: usize,
    vocab: usize,
}
const MODEL: Geometry = Geometry {
    hidden: 2048,
    heads: 32,
    kv: 2,
    layers: 28,
    experts: 160,
    top: 16,
    ff: 512,
    dense: 8192,
    vocab: 130560,
};
fn invalid() -> Error {
    Error::new(
        std::io::ErrorKind::InvalidData,
        "unsupported MiniCPM5 FITQ tensor, shape or input",
    )
}
fn ensure(ok: bool) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(invalid())
    }
}

/// Mapped checkpoint length and FP32 KV are exact. Workspace is an admission
/// ceiling, not a measured RSS. The caller supplies available, not installed RAM.
#[derive(Debug, Clone, Copy)]
pub struct Minicpm5FitqBudget {
    pub resident: u64,
    pub kv: u64,
    pub workspace: u64,
}
impl Minicpm5FitqBudget {
    /// Planning only: 3 bits per tiled parameter, BF16 embeddings and FP32
    /// routing/norm tensors. Use `Checkpoint::budget` for actual shard lengths
    /// including mixed codes, scales, signs, headers and alignment padding.
    pub fn three_bpw(context: usize) -> Result<Self> {
        let g = MODEL;
        let attention = g.layers * g.hidden * HEAD * (3 * g.heads + 2 * g.kv);
        let experts = 3 * g.hidden * (g.dense + (g.layers - 1) * (g.experts + 1) * g.ff);
        let head = g.hidden * g.vocab;
        let exact = 2 * head
            + 4 * ((2 * g.layers + 1) * g.hidden + (g.layers - 1) * g.experts * (g.hidden + 1));
        Self::new(
            (attention as u64 + experts as u64 + head as u64) * 3 / 8 + exact as u64,
            context,
        )
    }
    pub fn new(resident: u64, context: usize) -> Result<Self> {
        ensure((1..=524288).contains(&context))?;
        let kv = (context * MODEL.layers * 2 * MODEL.kv * HEAD) as u64 * 4;
        // Worst-case V1 expanded scales, exact routers, aligned descriptors,
        // live microbatch scratch, and manifest/allocator headroom.
        let projections = (MODEL.layers - 1) * (MODEL.experts + 1);
        let scales = projections * (2 * MODEL.ff + MODEL.hidden)
            + MODEL.layers
                * (2 * MODEL.heads * HEAD + 2 * MODEL.kv * HEAD + MODEL.hidden + MODEL.experts)
            + MODEL.vocab
            + 2 * MODEL.dense
            + MODEL.hidden;
        let routers = (MODEL.layers - 1) * MODEL.hidden * MODEL.experts;
        let tables =
            (projections + 1) * size_of::<load::Expert>() + MODEL.layers * size_of::<Layer>();
        let batch =
            BATCH * (MODEL.vocab + 8 * MODEL.dense + MODEL.hidden * (MODEL.top + 1) * 4) * 4;
        let workspace = (4 * (scales + routers) + tables + batch) as u64 + (512 << 20);
        let b = Self {
            resident,
            kv,
            workspace,
        };
        b.required()?;
        Ok(b)
    }
    pub fn required(self) -> Result<u64> {
        self.resident
            .checked_add(self.kv)
            .and_then(|n| n.checked_add(self.workspace))
            .ok_or_else(invalid)
    }
    pub fn admit(self, available: u64) -> Result<()> {
        if self.required()? > available {
            return Err(Error::other("insufficient MiniCPM5 FITQ memory budget"));
        }
        Ok(())
    }
}

impl Matrix<'_> {
    fn prepare<'a>(
        &self,
        x: &[f32],
        cache: &'a mut ActivationCache,
        group: usize,
    ) -> Result<&'a [Activation128]> {
        cache.prepare(
            ActivationKey {
                activation_id: 0,
                dim: self.plan.k,
                sign_group_id: group as u64,
                rot: if self.signs.is_empty() { 1 } else { 128 },
                block_size: 128,
            },
            x,
            self.signs,
        )
    }
    fn cpu(&self, a: &[Activation128]) -> Result<Vec<f32>> {
        let mut out = vec![0.; a.len() / (self.plan.k / 128) * self.plan.n];
        Projection {
            plan: self.plan,
            weights: self.weights,
            scales: &self.scales,
            out_signs: self.out_signs,
        }
        .project(a, &mut out, Backend::Auto)?;
        ensure(out.iter().all(|x| x.is_finite()))?;
        Ok(out)
    }
    fn apply(&self, x: &[f32]) -> Result<Vec<f32>> {
        self.cpu(self.prepare(x, &mut ActivationCache::default(), 0)?)
    }
}
// Scoped to one immutable layer input; identical signs even in distinct
// records share one transform. Down projections have private inputs.
#[derive(Default)]
struct Groups<'a> {
    entries: Vec<(&'a [u8], ActivationCache)>,
}
impl<'a> Groups<'a> {
    fn add(&mut self, m: &Matrix<'a>) -> usize {
        if let Some(i) = self.entries.iter().position(|(s, _)| *s == m.signs) {
            return i;
        }
        self.entries.push((m.signs, ActivationCache::default()));
        self.entries.len() - 1
    }
    fn get(&mut self, m: &Matrix<'a>, x: &[f32]) -> Result<&[Activation128]> {
        let i = self.add(m);
        m.prepare(x, &mut self.entries[i].1, i)
    }
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let mut y = Vec::with_capacity(x.len());
    for row in x.chunks_exact(w.len()) {
        let r = (row.iter().map(|v| v * v).sum::<f32>() / w.len() as f32 + 1e-6)
            .sqrt()
            .recip();
        y.extend(row.iter().zip(w).map(|(a, b)| a * r * b));
    }
    y
}
type Angles = [(f32, f32); HEAD / 2];
fn rope(x: &mut [f32], angles: &Angles) {
    for row in x.as_chunks_mut::<HEAD>().0 {
        let (a, b) = row.split_at_mut(HEAD / 2);
        for ((x, y), &(s, c)) in a.iter_mut().zip(b).zip(angles) {
            (*x, *y) = (*x * c - *y * s, *y * c + *x * s);
        }
    }
}
fn attention(
    g: Geometry,
    kv: &mut [f32],
    pos: usize,
    qg: &mut [f32],
    k: &mut [f32],
    v: &[f32],
    angles: &[Angles],
) -> Vec<f32> {
    let width = g.kv * HEAD;
    let mut y = vec![0.; v.len() / width * g.heads * HEAD];
    let mut scores = Vec::with_capacity(pos + v.len() / width);
    for (i, (key, value)) in k
        .chunks_exact_mut(width)
        .zip(v.chunks_exact(width))
        .enumerate()
    {
        rope(key, &angles[i]);
        let end = (pos + i + 1) * 2 * width;
        kv[end - 2 * width..end - width].copy_from_slice(key);
        kv[end - width..end].copy_from_slice(value);
        for h in 0..g.heads {
            let offset = (i * g.heads + h) * HEAD;
            let out = &mut y[offset..][..HEAD];
            let (q, gate) = qg[2 * offset..][..2 * HEAD].split_at_mut(HEAD);
            rope(q, &angles[i]);
            let col = h * g.kv / g.heads * HEAD;
            scores.clear();
            for pair in kv[..end].chunks_exact(2 * width) {
                scores.push(
                    q.iter().zip(&pair[col..]).map(|(a, b)| a * b).sum::<f32>()
                        / (HEAD as f32).sqrt(),
                );
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.;
            for s in &mut scores {
                *s = (*s - max).exp();
                sum += *s;
            }
            for (pair, &s) in kv[..end].chunks_exact(2 * width).zip(&scores) {
                for (o, v) in out.iter_mut().zip(&pair[width + col..]) {
                    *o += v * (s / sum);
                }
            }
            for (o, z) in out.iter_mut().zip(gate) {
                *o *= sigmoid(*z);
            }
        }
    }
    y
}
/// Explicit acceleration policy for full 16-row attention projections. Short
/// tails, experts and vocabulary are native ARM64 jobs, never retry paths.
#[derive(Default)]
pub enum Prefill<'a> {
    #[default]
    Cpu,
    #[cfg(any(test, feature = "npu-prefill"))]
    Emulator(&'a mut oxn::emu::Emu),
    #[cfg(feature = "npu-device")]
    Device(&'a mut oxn::device::Device),
    #[cfg(not(any(test, feature = "npu-prefill")))]
    #[doc(hidden)]
    Disabled(&'a std::convert::Infallible),
}
impl Prefill<'_> {
    fn project(&mut self, m: &Matrix<'_>, a: &[Activation128]) -> Result<Vec<f32>> {
        #[cfg(any(test, feature = "npu-prefill"))]
        if a.len() == BATCH * (m.plan.k / 128) && !matches!(self, Self::Cpu) {
            return npu::project(self, m, a);
        }
        m.cpu(a)
    }
}
/// A private strict prefix. No speculative candidate is appended by verify;
/// only feed the returned target token. There is no fast KV import or export.
pub struct Engine<'a> {
    g: Geometry,
    w: Weights<'a>,
    kv: Vec<f32>,
    pos: usize,
    context: usize,
    team: moe::Team<'a>,
}
impl<'a> Engine<'a> {
    pub fn new(
        checkpoint: &'a Checkpoint,
        context: usize,
        available: u64,
        pool: Option<&'a sched::Pool>,
    ) -> Result<Self> {
        checkpoint.budget(context)?.admit(available)?;
        Self::bind(checkpoint, MODEL, context, pool)
    }
    fn bind(
        c: &'a Checkpoint,
        g: Geometry,
        context: usize,
        pool: Option<&'a sched::Pool>,
    ) -> Result<Self> {
        let w = c.bind(g)?;
        let team = moe::Team::new(pool)?;
        let len = context * g.layers * 2 * g.kv * HEAD;
        let mut kv = Vec::new();
        kv.try_reserve_exact(len).map_err(Error::other)?;
        kv.resize(len, 0.);
        Ok(Self {
            w,
            g,
            kv,
            pos: 0,
            context,
            team,
        })
    }
    pub fn position(&self) -> usize {
        self.pos
    }
    /// Drop a draft suffix and clamp any externally tracked fast boundary.
    pub fn rewind(&mut self, prefix: usize, fast_taint_pos: Option<usize>) -> Result<()> {
        ensure(prefix <= self.pos)?;
        self.pos = prefix.min(fast_taint_pos.unwrap_or(prefix));
        Ok(())
    }
    pub fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        self.prefill(&[token], &mut Prefill::Cpu)
    }
    /// Append a prompt, returning the final row. Failed requests commit no KV.
    pub fn prefill(&mut self, tokens: &[u32], backend: &mut Prefill<'_>) -> Result<Vec<f32>> {
        ensure(
            !tokens.is_empty()
                && tokens.len() <= self.context - self.pos
                && tokens.iter().all(|&t| (t as usize) < self.g.vocab),
        )?;
        let mut last = Vec::new();
        let mut pos = self.pos;
        for chunk in tokens.chunks(BATCH) {
            let x = self.forward(chunk, pos, backend)?;
            pos += chunk.len();
            if pos == self.pos + tokens.len() {
                last = self
                    .w
                    .head
                    .apply(&norm(&x[x.len() - self.g.hidden..], &self.w.norm))?;
            }
        }
        self.pos = pos;
        Ok(last)
    }
    /// Score a linear DSpark burst in one native batch. `pending` is already
    /// verified, but not yet in KV. Return accepted drafts followed by the
    /// first replacement (or bonus); the final returned token is pending.
    /// Abandoned rows are invisible even if verification returns an error.
    pub fn verify_burst(
        &mut self,
        pending: u32,
        drafts: &[Proposal<'_>],
        temperature: f32,
        mut uniform: impl FnMut() -> f64,
    ) -> Result<Vec<u32>> {
        ensure(
            drafts.len() < BATCH
                && drafts.len() < self.context - self.pos
                && (pending as usize) < self.g.vocab,
        )?;
        let mut input = vec![pending];
        for &draft in drafts {
            let token = candidate(draft).ok_or_else(invalid)?;
            ensure((token as usize) < self.g.vocab)?;
            input.push(token);
        }
        let hidden = self.forward(&input, self.pos, &mut Prefill::Cpu)?;
        let logits = self.w.head.apply(&norm(&hidden, &self.w.norm))?;
        let mut result = Vec::new();
        for (row, draft) in logits
            .chunks_exact(self.g.vocab)
            .zip(drafts.iter().copied().chain([Proposal::None]))
        {
            let decision = verify(row, temperature, draft, &mut uniform)?;
            result.push(decision.token);
            if !decision.accepted {
                break;
            }
        }
        self.pos += result.len();
        Ok(result)
    }
    fn forward(
        &mut self,
        tokens: &[u32],
        pos: usize,
        backend: &mut Prefill<'_>,
    ) -> Result<Vec<f32>> {
        let g = self.g;
        let mut x = Vec::with_capacity(tokens.len() * g.hidden);
        for &id in tokens {
            x.extend(self.w.embedding.row(id as usize, g.hidden)?);
        }
        let angles: Vec<Angles> = (pos..pos + tokens.len())
            .map(|p| {
                std::array::from_fn(|i| {
                    (p as f32 * 5_000_000f32.powf(-(2. * i as f32) / HEAD as f32)).sin_cos()
                })
            })
            .collect();
        for (l, kv) in self
            .w
            .layers
            .iter()
            .zip(self.kv.chunks_exact_mut(self.context * 2 * g.kv * HEAD))
        {
            let a = norm(&x, &l.input);
            let mut groups = Groups::default();
            let mut q = backend.project(&l.q, groups.get(&l.q, &a)?)?;
            let mut k = backend.project(&l.k, groups.get(&l.k, &a)?)?;
            let v = backend.project(&l.v, groups.get(&l.v, &a)?)?;
            let y = attention(g, kv, pos, &mut q, &mut k, &v, &angles);
            let mut cache = ActivationCache::default();
            let z = backend.project(&l.o, l.o.prepare(&y, &mut cache, 0)?)?;
            for (a, b) in x.iter_mut().zip(z) {
                *a += b;
            }
            let input = norm(&x, &l.post);
            self.team
                .run(g, l, &self.w.experts[l.start..], &input, &mut x)?;
        }
        Ok(x)
    }
}
fn candidate(draft: Proposal<'_>) -> Option<u32> {
    match draft {
        Proposal::None => None,
        Proposal::Point { token }
        | Proposal::Dense { token, .. }
        | Proposal::Sparse { token, .. } => Some(token),
    }
}
/// Strict DSpark boundary. Sampled proposals must carry the actual normalized
/// draft law. Point drafts use the plain target CDF, including seeded replay.
pub fn verify(
    logits: &[f32],
    temperature: f32,
    draft: Proposal<'_>,
    uniform: impl FnMut() -> f64,
) -> Result<Decision> {
    ensure(
        !logits.is_empty()
            && logits.len() <= MODEL.vocab
            && logits.iter().all(|x| x.is_finite())
            && temperature.is_finite()
            && temperature >= 0.,
    )?;
    let winner = (0..logits.len())
        .reduce(|a, b| if logits[b] > logits[a] { b } else { a })
        .ok_or_else(invalid)?;
    let candidate = candidate(draft);
    ensure(candidate.is_none_or(|t| (t as usize) < logits.len()))?;
    if temperature == 0. {
        return Ok(Decision {
            token: winner as _,
            accepted: candidate == Some(winner as _),
        });
    }
    let valid_mass = |mass: f64| (mass - 1.).abs() <= 1e-10;
    match draft {
        Proposal::Dense { token, probs } => ensure(
            probs.len() == logits.len()
                && probs[token as usize] > 0.
                && probs.iter().all(|&p| p >= 0.)
                && valid_mass(probs.iter().sum()),
        )?,
        Proposal::Sparse { token, probs } => {
            ensure(probs.len() <= logits.len())?;
            let mut seen = vec![false; logits.len()];
            for &(id, p) in probs {
                ensure(
                    (id as usize) < logits.len()
                        && p >= 0.
                        && !std::mem::replace(&mut seen[id as usize], true),
                )?;
            }
            ensure(
                probs.iter().any(|&(id, p)| id == token && p > 0.)
                    && valid_mass(probs.iter().map(|&(_, p)| p).sum()),
            )?;
        }
        _ => {}
    }
    let max = logits[winner] as f64;
    let weights = logits
        .iter()
        .enumerate()
        .map(|(i, &x)| (i as u32, ((x as f64 - max) / temperature as f64).exp()));
    Ok(leviathan_verify(weights, draft, uniform))
}
