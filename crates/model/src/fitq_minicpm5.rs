//! Strict by default. MiniCPM5-15B-A2.5B target. No GGUF conversion or shared KV.
//! Open a [`Checkpoint`], then borrow it with [`Engine::new`]. Checkpoints use
//! original tensor names, per-head interleaved Q/gate, exact embedding/norms
//! and correction bias, and tiled FITQ matrices (router may also be exact).
mod kv;
pub use kv::KvQuant;
mod load;
mod moe;
#[cfg(any(test, feature = "npu-prefill"))]
mod npu;
#[cfg(all(test, target_arch = "aarch64"))]
mod tests;
use crate::spec_tree::{leviathan_verify, Decision, Proposal};
use fitq::{
    activation::Activation128,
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
const BATCH: usize = 64;
const CPU_TILE: usize = 16;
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
        let layers = MODEL.layers as u64;
        let hidden = MODEL.hidden as u64;
        let experts = MODEL.experts as u64;
        let attention =
            layers * hidden * HEAD as u64 * (3 * MODEL.heads as u64 + 2 * MODEL.kv as u64);
        let mlp =
            3 * hidden * (MODEL.dense as u64 + (layers - 1) * (experts + 1) * MODEL.ff as u64);
        let head = hidden * MODEL.vocab as u64;
        let exact =
            2 * head + 4 * ((2 * layers + 1) * hidden + (layers - 1) * experts * (hidden + 1));
        Self::new((attention + mlp + head) * 3 / 8 + exact, context)
    }
    pub fn new(resident: u64, context: usize) -> Result<Self> {
        Self::with_kv(resident, context, KvQuant::F32)
    }
    pub fn with_kv(resident: u64, context: usize, mode: KvQuant) -> Result<Self> {
        ensure((1..=524288).contains(&context))?;
        let layers = MODEL.layers as u64;
        let hidden = MODEL.hidden as u64;
        let experts = MODEL.experts as u64;
        let dense = MODEL.dense as u64;
        let vocab = MODEL.vocab as u64;
        let kv_width = MODEL.kv as u64 * HEAD as u64;
        let kv = context as u64 * layers * 2 * kv_width / 32 * mode.bytes() as u64;
        // Worst-case V1 expanded scales, exact routers, aligned descriptors,
        // live microbatch scratch, and manifest/allocator headroom.
        let projections = (layers - 1) * (experts + 1);
        let scales = projections * (2 * MODEL.ff as u64 + hidden)
            + layers * (2 * MODEL.heads as u64 * HEAD as u64 + 2 * kv_width + hidden + experts)
            + vocab
            + 2 * dense
            + hidden;
        let routers = (layers - 1) * hidden * experts;
        let tables = (projections + 1) * size_of::<load::Expert>() as u64
            + layers * size_of::<Layer>() as u64;
        let batch = BATCH as u64 * (vocab + 8 * dense + hidden * (MODEL.top as u64 + 1) * 4) * 4;
        let workspace = 4 * (scales + routers) + tables + batch + (512 << 20);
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
    fn project(
        &self,
        a: &[Activation128],
        start: usize,
        len: usize,
        out: &mut [f32],
        tile: &mut Vec<Activation128>,
    ) -> Result<()> {
        ensure(out.len() == a.len() / (self.plan.k / 128) * len)?;
        let projection = Projection {
            plan: self.plan,
            weights: self.weights,
            scales: &self.scales,
            out_signs: self.out_signs,
        };
        let blocks = self.plan.k / 128;
        let rows = a.len() / blocks;
        if rows <= CPU_TILE {
            projection.project_range(start, len, a, out, Backend::Auto)?;
        } else {
            // CPU kernels take block-major tiles of at most sixteen rows.
            ensure(tile.capacity() >= blocks * CPU_TILE)?;
            for (i, y) in out.chunks_mut(len * CPU_TILE).enumerate() {
                tile.clear();
                for block in a.chunks_exact(rows) {
                    tile.extend_from_slice(&block[i * CPU_TILE..][..y.len() / len]);
                }
                projection.project_range(start, len, tile, y, Backend::Auto)?;
            }
        }
        ensure(out.iter().all(|x| x.is_finite()))
    }
}
// Each slot retains its allocation but its contents belong to one input only.
#[derive(Default)]
struct Groups<'a> {
    entries: Vec<&'a [u8]>,
    blocks: Vec<Vec<Activation128>>,
}
impl<'a> Groups<'a> {
    fn get(&mut self, m: &Matrix<'a>, x: &[f32]) -> Result<usize> {
        if let Some(i) = self.entries.iter().position(|s| *s == m.signs) {
            return Ok(i);
        }
        let i = self.entries.len();
        if i == self.blocks.len() {
            self.blocks.push(Vec::new());
        }
        prepare(m, x, &mut self.blocks[i])?;
        self.entries.push(m.signs);
        Ok(i)
    }
}
fn prepare(m: &Matrix<'_>, x: &[f32], out: &mut Vec<Activation128>) -> Result<()> {
    let k = m.plan.k;
    ensure(m.signs.is_empty() || m.signs.len() == k / 8)?;
    out.clear();
    out.try_reserve(x.len() / 128).map_err(Error::other)?;
    for b in 0..k / 128 {
        let signs = if m.signs.is_empty() {
            None
        } else {
            Some(m.signs[b * 16..][..16].try_into().unwrap())
        };
        for row in x.chunks_exact(k) {
            out.push(Activation128::prepare(
                row[b * 128..][..128].try_into().unwrap(),
                signs,
            )?);
        }
    }
    Ok(())
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn norm(x: &[f32], w: &[f32], y: &mut Vec<f32>) {
    y.clear();
    for row in x.chunks_exact(w.len()) {
        let r = (row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / w.len() as f64 + 1e-6)
            .sqrt()
            .recip() as f32;
        y.extend(row.iter().zip(w).map(|(a, b)| a * r * b));
    }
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
// Round each product before adding it in source order. FMA or a horizontal
// reduction would change strict logits (and potentially router winners).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert!(a.len().is_multiple_of(4));
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::*;
        let mut sum = 0.;
        for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
            // SAFETY: both inputs contain four lanes.
            unsafe {
                let v = vmulq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()));
                sum += vgetq_lane_f32::<0>(v);
                sum += vgetq_lane_f32::<1>(v);
                sum += vgetq_lane_f32::<2>(v);
                sum += vgetq_lane_f32::<3>(v);
            }
        }
        sum
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn add_value(out: &mut [f32], v: &[f32], p: f32) {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use std::arch::aarch64::*;
        for (o, v) in out
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(v.as_chunks::<4>().0)
        {
            // SAFETY: the chunks cover four lanes each and the output is exclusive.
            unsafe {
                let y = vaddq_f32(vld1q_f32(o.as_ptr()), vmulq_n_f32(vld1q_f32(v.as_ptr()), p));
                vst1q_f32(o.as_mut_ptr(), y);
            }
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    for (o, v) in out.iter_mut().zip(v) {
        *o += v * p;
    }
}

#[derive(Default)]
struct Scratch<'a> {
    x: Vec<f32>,
    a: Vec<f32>,
    angles: Vec<Angles>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    y: Vec<f32>,
    z: Vec<f32>,
    groups: Groups<'a>,
    blocks: Vec<Activation128>,
    logits: Vec<f32>,
}
impl Scratch<'_> {
    fn attention(
        &mut self,
        g: Geometry,
        kv: &mut kv::Cache,
        pos: usize,
        p: &mut moe::Parallel<'_>,
    ) -> Result<()> {
        let width = g.kv * HEAD;
        let rows = self.angles.len();
        for (i, (key, value)) in self
            .k
            .chunks_exact_mut(width)
            .zip(self.v.chunks_exact(width))
            .enumerate()
        {
            rope(key, &self.angles[i]);
            let end = (pos + i + 1) * 2 * width;
            kv.write(end - 2 * width, key)?;
            kv.write(end - width, value)?;
            for head in self.q[i * g.heads * 2 * HEAD..]
                .as_chunks_mut::<{ 2 * HEAD }>()
                .0
                .iter_mut()
                .take(g.heads)
            {
                rope(&mut head[..HEAD], &self.angles[i]);
            }
        }
        // Publish all KV first, then restrict each query to its causal prefix.
        p.columns(
            rows,
            g.heads * HEAD,
            HEAD,
            &mut self.y,
            |start, len, y, scores, _| {
                y.clear();
                y.resize(rows * len, 0.);
                for (i, row) in y.chunks_exact_mut(len).enumerate() {
                    let end = (pos + i + 1) * 2 * width;
                    for (local, out) in row.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
                        let h = start / HEAD + local;
                        let offset = (i * g.heads + h) * 2 * HEAD;
                        let (q, gate) = self.q[offset..][..2 * HEAD].split_at(HEAD);
                        let col = h * g.kv / g.heads * HEAD;
                        scores.clear();
                        let mut tmp = [0.; HEAD];
                        for offset in (0..end).step_by(2 * width) {
                            scores.push(
                                dot(q, kv.head(offset + col, &mut tmp)) / (HEAD as f32).sqrt(),
                            );
                        }
                        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.;
                        for s in &mut *scores {
                            *s = (*s - max).exp();
                            sum += *s;
                        }
                        for (offset, &s) in (0..end).step_by(2 * width).zip(scores.iter()) {
                            add_value(out, kv.head(offset + width + col, &mut tmp), s / sum);
                        }
                        for (o, z) in out.iter_mut().zip(gate) {
                            *o *= sigmoid(*z);
                        }
                    }
                }
                Ok(())
            },
        )
    }
}
/// Explicit acceleration policy for full 64-row projections. Short
/// tails and vocabulary are native ARM64 jobs, never retry paths.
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

#[cfg(any(test, feature = "npu-prefill"))]
type Stage<'a> = oxn::fitq::Staging<'a>;
#[cfg(not(any(test, feature = "npu-prefill")))]
type Stage<'a> = &'a std::convert::Infallible;
/// A private strict prefix. No speculative candidate is appended by verify;
/// only feed the returned target token. There is no fast KV import or export.
pub struct Engine<'a> {
    g: Geometry,
    w: Weights<'a>,
    kv: Vec<kv::Cache>,
    mode: KvQuant,
    pos: usize,
    context: usize,
    team: moe::Team<'a>,
    scratch: Scratch<'a>,
    hidden: Vec<f32>,
    companion: Option<fitq::dflash::DFlash2>,
    #[cfg(any(test, feature = "npu-prefill"))]
    npu: npu::Buffers,
}
impl<'a> Engine<'a> {
    pub fn expert_monitor(&self) -> fitq::counters::ExpertMonitor {
        // Layer zero is dense. MiniCPM5 admits resident checkpoints only.
        fitq::counters::ExpertMonitor::new(
            self.g.experts,
            std::iter::repeat_n(self.g.experts, self.g.layers - 1),
        )
    }

    pub fn new(
        checkpoint: &'a Checkpoint,
        context: usize,
        available: u64,
        pool: Option<&'a sched::Pool>,
    ) -> Result<Self> {
        Self::with_kv(checkpoint, context, available, pool, KvQuant::F32)
    }
    /// Probe the same allocation envelope used during device prefill.
    #[cfg(feature = "npu-device")]
    pub fn probe_staging(backend: &mut Prefill<'_>) -> Result<()> {
        npu::staging(backend, MODEL).map(drop)
    }
    pub fn with_kv(
        checkpoint: &'a Checkpoint,
        context: usize,
        available: u64,
        pool: Option<&'a sched::Pool>,
        mode: KvQuant,
    ) -> Result<Self> {
        Minicpm5FitqBudget::with_kv(checkpoint.budget(context)?.resident, context, mode)?
            .admit(available)?;
        Self::bind_mode(checkpoint, MODEL, context, pool, mode)
    }
    #[cfg(all(test, target_arch = "aarch64"))]
    fn bind(
        c: &'a Checkpoint,
        g: Geometry,
        context: usize,
        pool: Option<&'a sched::Pool>,
    ) -> Result<Self> {
        Self::bind_mode(c, g, context, pool, KvQuant::F32)
    }
    fn bind_mode(
        c: &'a Checkpoint,
        g: Geometry,
        context: usize,
        pool: Option<&'a sched::Pool>,
        mode: KvQuant,
    ) -> Result<Self> {
        let w = c.bind(g)?;
        let team = moe::Team::new(pool)?;
        let len = context.checked_mul(2 * g.kv * HEAD).ok_or_else(invalid)?;
        let kv = (0..g.layers)
            .map(|_| kv::Cache::new(mode, len))
            .collect::<Result<_>>()?;
        Ok(Self {
            w,
            g,
            kv,
            mode,
            pos: 0,
            context,
            team,
            scratch: Scratch::default(),
            hidden: Vec::new(),
            companion: None,
            #[cfg(any(test, feature = "npu-prefill"))]
            npu: npu::Buffers::default(),
        })
    }
    /// Numerical identity of the private prefix, including fused HVX experts.
    #[cfg(any(test, feature = "npu-prefill"))]
    pub fn prefill_identity(&self) -> (KvQuant, bool) {
        (self.mode, self.npu.qfloat)
    }
    /// Select approximate F13 accumulation only on an empty prefix.
    #[cfg(any(test, feature = "npu-prefill"))]
    pub fn set_qfloat(&mut self, enabled: bool) -> Result<()> {
        ensure(self.pos == 0)?;
        self.npu.qfloat = enabled;
        Ok(())
    }
    pub fn kv_quant(&self) -> KvQuant {
        self.mode
    }
    pub fn attach_dflash(&mut self, draft: fitq::dflash::DFlash2, depth: usize) -> Result<()> {
        if self.position() != 0 {
            return Err(invalid());
        }
        draft.bind(self.g.hidden, self.g.layers, self.g.vocab, depth)?;
        self.companion = Some(draft);
        Ok(())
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
        let mut out = Vec::new();
        self.prefill_into(tokens, backend, &mut out)?;
        Ok(out)
    }
    /// Reuse caller-owned logits across appends, including single-token decode.
    pub fn prefill_into(
        &mut self,
        tokens: &[u32],
        backend: &mut Prefill<'_>,
        out: &mut Vec<f32>,
    ) -> Result<()> {
        ensure(
            !tokens.is_empty()
                && tokens.len() <= self.context - self.pos
                && tokens.iter().all(|&t| (t as usize) < self.g.vocab),
        )?;

        let mut stage: Option<Stage<'_>> = None;
        #[cfg(any(test, feature = "npu-prefill"))]
        if tokens.len() >= BATCH && !matches!(backend, Prefill::Cpu) {
            stage = Some(npu::staging(backend, self.g)?);
        }
        #[cfg(not(any(test, feature = "npu-prefill")))]
        let _ = backend;
        let mut pos = self.pos;
        for chunk in tokens.chunks(if stage.is_some() { BATCH } else { CPU_TILE }) {
            self.forward(
                chunk,
                pos,
                if chunk.len() == BATCH {
                    stage.as_mut()
                } else {
                    None
                },
            )?;
            pos += chunk.len();
        }
        self.head(true, out)?;
        self.pos = pos;
        Ok(())
    }
    fn head(&mut self, last: bool, out: &mut Vec<f32>) -> Result<()> {
        let s = &mut self.scratch;
        let start = if last { s.x.len() - self.g.hidden } else { 0 };
        norm(&s.x[start..], &self.w.norm, &mut s.a);
        prepare(&self.w.head, &s.a, &mut s.blocks)?;
        self.team.parallel.project(&self.w.head, &s.blocks, out)
    }
    /// Optional recurrent hidden + embedding projection, with the shared LM head.
    pub fn enable_mtp(&mut self, budget: u64) -> Result<()> {
        let len = self
            .context
            .checked_mul(self.g.hidden)
            .ok_or_else(invalid)?;
        ensure(self.pos == 0 && self.w.mtp.is_some() && len as u64 * 4 <= budget)?;
        self.hidden.try_reserve_exact(len).map_err(Error::other)?;
        self.hidden.resize(len, 0.);
        Ok(())
    }
    fn proposals(&mut self, pending: u32, k: usize) -> Result<Vec<u32>> {
        let g = self.g;
        ensure(
            self.pos > 0
                && (1..=8).contains(&k)
                && k < self.context - self.pos
                && (pending as usize) < g.vocab,
        )?;
        let embed = |id: u32| self.w.embedding.row(id as usize, g.hidden);
        let mut head = |h: &[f32]| -> Result<Vec<f32>> {
            let mut row = Vec::new();
            prepare(&self.w.head, h, &mut self.scratch.blocks)?;
            self.team
                .parallel
                .project(&self.w.head, &self.scratch.blocks, &mut row)?;
            Ok(row)
        };
        let ids = if let Some(d) = &self.companion {
            d.propose(
                self.pos,
                pending,
                k,
                &embed(pending)?,
                &embed(d.mask())?,
                head,
            )?
        } else {
            ensure(!self.hidden.is_empty())?;
            let mat = self.w.mtp.as_ref().ok_or_else(invalid)?;
            let mut ids = Vec::with_capacity(k);
            let mut prev = pending;
            let mut x = self.hidden[(self.pos - 1) * g.hidden..self.pos * g.hidden].to_vec();
            let mut h = Vec::new();
            for _ in 0..k {
                x.extend(embed(prev)?);
                let next: Vec<f32> = mat
                    .chunks_exact(2 * g.hidden)
                    .map(|row| row.iter().zip(&x).map(|(a, b)| a * b).sum())
                    .collect();
                x = next;
                norm(&x, &self.w.norm, &mut h);
                let row = head(&h)?;
                ensure(row.iter().all(|v| v.is_finite()))?;
                prev = (1..g.vocab).fold(0, |i, j| if row[j] > row[i] { j } else { i }) as u32;
                ids.push(prev);
            }
            ids
        };
        Ok(ids)
    }
    /// Score point-mass proposals for the request sampler. The owner must
    /// rewind to the chosen prefix before issuing any subsequent forward.
    pub fn score_points(&mut self, pending: u32, k: usize) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
        let mut ids = vec![pending];
        ids.extend(self.proposals(pending, k)?);
        self.forward(&ids, self.pos, None)?;
        let mut flat = Vec::new();
        self.head(false, &mut flat)?;
        ensure(flat.len() == ids.len() * self.g.vocab && flat.iter().all(|x| x.is_finite()))?;
        self.pos += ids.len();
        Ok((
            ids,
            flat.chunks_exact(self.g.vocab)
                .map(<[f32]>::to_vec)
                .collect(),
        ))
    }
    pub fn speculative(&mut self, pending: u32, k: usize) -> Result<Vec<u32>> {
        let proposals: Vec<_> = self
            .proposals(pending, k)?
            .into_iter()
            .map(|token| Proposal::Point { token })
            .collect();
        self.verify_burst(pending, &proposals, 0., || unreachable!())
    }
    /// Greedy context copy. The SAM holds committed history only.
    pub fn verify_copy(
        &mut self,
        pending: u32,
        sam: &crate::dflash::SuffixAutomaton,
        ladder: &mut crate::dflash::CopyLadder,
        limit: usize,
        backend: &mut Prefill<'_>,
    ) -> Result<Vec<u32>> {
        ensure(self.pos < self.context && sam.len() == self.pos)?;
        let draft = ladder.propose(sam, pending, limit.min(self.context - self.pos - 1));
        let mut proposals = [Proposal::None; 127];
        for (slot, &token) in proposals.iter_mut().zip(draft) {
            *slot = Proposal::Point { token };
        }
        let result = self.verify_with_backend(
            pending,
            &proposals[..draft.len()],
            0.,
            || unreachable!(),
            backend,
        )?;
        ladder.observe(result.len() - 1);
        Ok(result)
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
        self.verify_with_backend(
            pending,
            drafts,
            temperature,
            &mut uniform,
            &mut Prefill::Cpu,
        )
    }

    /// Validate the entire proposal before touching KV. Only publish the
    /// committed cursor after all evaluated tiles succeed. A rejection at a
    /// tile boundary must use the next draft, never a synthetic bonus.
    pub fn verify_with_backend(
        &mut self,
        pending: u32,
        drafts: &[Proposal<'_>],
        temperature: f32,
        mut uniform: impl FnMut() -> f64,
        backend: &mut Prefill<'_>,
    ) -> Result<Vec<u32>> {
        ensure(
            drafts.len() < 128
                && drafts.len() < self.context - self.pos
                && (pending as usize) < self.g.vocab
                && temperature.is_finite()
                && temperature >= 0.,
        )?;
        let mut input = [pending; 128];
        for (i, &draft) in drafts.iter().enumerate() {
            input[i + 1] = validate(self.g.vocab, draft)?.ok_or_else(invalid)?;
        }
        let mut stage: Option<Stage<'_>> = None;
        #[cfg(any(test, feature = "npu-prefill"))]
        if drafts.len() + 1 >= BATCH && !matches!(backend, Prefill::Cpu) {
            ensure(!self.npu.qfloat)?;
            stage = Some(npu::staging(backend, self.g)?);
        }
        #[cfg(not(any(test, feature = "npu-prefill")))]
        let _ = backend;
        let mut result = Vec::with_capacity(drafts.len() + 1);
        'tiles: while result.len() <= drafts.len() {
            let start = result.len();
            let remaining = drafts.len() + 1 - start;
            let device = stage.is_some() && remaining >= BATCH;
            let width = if device {
                BATCH
            } else {
                remaining.min(CPU_TILE)
            };
            self.forward(
                &input[start..start + width],
                self.pos + start,
                if device { stage.as_mut() } else { None },
            )?;
            let mut logits = std::mem::take(&mut self.scratch.logits);
            let status = self.head(false, &mut logits);
            self.scratch.logits = logits;
            status?;
            ensure(self.scratch.logits.len() == width * self.g.vocab)?;
            for row in self.scratch.logits.chunks_exact(self.g.vocab) {
                let draft = drafts.get(result.len()).copied().unwrap_or(Proposal::None);
                let decision = decide(row, temperature, draft, &mut uniform)?;
                result.push(decision.token);
                if !decision.accepted {
                    break 'tiles;
                }
            }
        }
        self.pos += result.len();
        Ok(result)
    }

    fn forward(
        &mut self,
        tokens: &[u32],
        pos: usize,
        mut stage: Option<&mut Stage<'_>>,
    ) -> Result<()> {
        let g = self.g;
        let s = &mut self.scratch;
        s.x.clear();
        s.angles.clear();
        for (p, &id) in (pos..).zip(tokens) {
            self.w.embedding.append(id as usize, g.hidden, &mut s.x)?;
            s.angles.push(std::array::from_fn(|i| {
                (p as f32 * 5_000_000f32.powf(-(2. * i as f32) / HEAD as f32)).sin_cos()
            }));
        }
        for (layer, (l, kv)) in self.w.layers.iter().zip(&mut self.kv).enumerate() {
            let mut project = |p: &mut moe::Parallel<'_>,
                               m: &Matrix<'_>,
                               a: &[Activation128],
                               out: &mut Vec<f32>| {
                #[cfg(any(test, feature = "npu-prefill"))]
                if let Some(stage) = stage.as_deref_mut() {
                    return self.npu.project(stage, out, m, a);
                }
                #[cfg(not(any(test, feature = "npu-prefill")))]
                let _ = &mut stage;
                p.project(m, a, out)
            };
            norm(&s.x, &l.input, &mut s.a);
            if let Some(d) = &mut self.companion {
                d.capture(layer, true, tokens.len(), |i, j| s.a[i * g.hidden + j])?;
            }
            s.groups.entries.clear();
            for (m, out) in [(&l.q, &mut s.q), (&l.k, &mut s.k), (&l.v, &mut s.v)] {
                let i = s.groups.get(m, &s.a)?;
                project(&mut self.team.parallel, m, &s.groups.blocks[i], out)?;
            }
            s.attention(g, kv, pos, &mut self.team.parallel)?;
            prepare(&l.o, &s.y, &mut s.blocks)?;
            project(&mut self.team.parallel, &l.o, &s.blocks, &mut s.z)?;
            for (a, b) in s.x.iter_mut().zip(&s.z) {
                *a += b;
            }
            norm(&s.x, &l.post, &mut s.a);
            self.team.run(
                g,
                l,
                &self.w.experts[l.start..],
                &s.a,
                &mut s.x,
                #[cfg(any(test, feature = "npu-prefill"))]
                stage.as_deref_mut().map(|st| (st, &mut self.npu)),
            )?;
            if let Some(d) = &mut self.companion {
                d.capture(layer, false, tokens.len(), |i, j| s.x[i * g.hidden + j])?;
            }
        }
        if let Some(d) = &mut self.companion {
            d.commit(pos, tokens.len())?;
        }
        if !self.hidden.is_empty() {
            self.hidden[pos * g.hidden..(pos + tokens.len()) * g.hidden].copy_from_slice(&s.x);
        }
        Ok(())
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
    validate(logits.len(), draft)?;
    decide(logits, temperature, draft, uniform)
}
fn validate(vocab: usize, draft: Proposal<'_>) -> Result<Option<u32>> {
    let token = candidate(draft);
    ensure(token.is_none_or(|t| (t as usize) < vocab))?;
    let valid_mass = |mass: f64| (mass - 1.).abs() <= 1e-10;
    match draft {
        Proposal::Dense { token, probs } => ensure(
            probs.len() == vocab
                && probs[token as usize] > 0.
                && probs.iter().all(|&p| (0.0..=1.0).contains(&p))
                && valid_mass(probs.iter().sum()),
        )?,
        Proposal::Sparse { token, probs } => {
            ensure(probs.len() <= vocab)?;
            // Standalone verification has no engine to hold scratch. Release the
            // borrow before calling user-supplied sampling code.
            thread_local! {
                static SEEN: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            SEEN.with_borrow_mut(|seen| -> Result<()> {
                seen.clear();
                seen.resize(vocab.div_ceil(64), 0);
                for &(id, p) in probs {
                    let index = id as usize;
                    ensure(index < vocab && (0.0..=1.0).contains(&p))?;
                    let bit = 1u64 << (index % 64);
                    let word = &mut seen[index / 64];
                    ensure(*word & bit == 0)?;
                    *word |= bit;
                }
                Ok(())
            })?;
            ensure(
                probs.iter().any(|&(id, p)| id == token && p > 0.)
                    && valid_mass(probs.iter().map(|&(_, p)| p).sum()),
            )?;
        }
        _ => {}
    }
    Ok(token)
}
fn decide(
    logits: &[f32],
    temperature: f32,
    draft: Proposal<'_>,
    uniform: impl FnMut() -> f64,
) -> Result<Decision> {
    let winner = (0..logits.len())
        .reduce(|a, b| if logits[b] > logits[a] { b } else { a })
        .ok_or_else(invalid)?;
    let candidate = candidate(draft);

    if temperature == 0. {
        return Ok(Decision {
            token: winner as _,
            accepted: candidate == Some(winner as _),
        });
    }
    let max = logits[winner] as f64;
    let weights = logits
        .iter()
        .enumerate()
        .map(|(i, &x)| (i as u32, ((x as f64 - max) / temperature as f64).exp()));
    Ok(leviathan_verify(weights, draft, uniform))
}

impl Engine<'_> {
    pub fn state_layout(&self) -> fitq::state::Layout {
        fitq::state::Layout {
            row: self.companion.as_ref().map_or(0, |d| d.row_bytes())
                + usize::from(!self.hidden.is_empty()) * self.g.hidden * 4
                + self.g.layers * 2 * self.g.kv * HEAD / 32 * self.mode.bytes(),
            ..Default::default()
        }
    }
    /// Only the committed prefix of each interleaved KV layer is visible.
    pub fn transfer_state(&mut self, mut io: fitq::state::Transfer<'_>, n: usize) -> Result<()> {
        ensure(n <= self.context && (io.loading() || n == self.pos))?;
        io.begin(self.state_layout().bytes(n))?;
        if let Some(d) = &mut self.companion {
            d.transfer(&mut io, n)?;
        }
        if !self.hidden.is_empty() {
            io.floats(&mut self.hidden[..n * self.g.hidden])?;
        }
        let count = n * 2 * self.g.kv * HEAD;
        for layer in &mut self.kv {
            match layer {
                kv::Cache::Float(rows) => io.floats(&mut rows[..count])?,
                kv::Cache::Packed(mode, rows) => {
                    io.bytes(&mut rows[..count / 32 * mode.bytes()])?
                }
            }
        }
        self.pos = n;
        Ok(())
    }
}
