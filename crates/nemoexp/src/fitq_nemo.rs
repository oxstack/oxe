//! Native Nano FITQ execution. Checkpoints must remain immutable for the
//! engine lifetime. No GGUF plan, alternate quantizer or reference decoder.
#[cfg(feature = "oxn")]
mod hexagon;
mod layout;
mod storage;
#[cfg(test)]
mod tests;
use crate::{
    descriptor::{Block, Descriptor, Ffn, Mixer},
    graph::{self, add, norm, normalized, read, write, Gdp, Kv},
    weights::Weights,
    Batch, Row, Shape, NANO,
};
use fitq::{
    activation::{ActivationCache, ActivationKey},
    descriptor::ExpertProjDesc,
};
use layout::{rank_major, schema, Layer};
use std::{
    io::{Error, ErrorKind, Result},
    path::Path,
};
use storage::{Arena, Store};
fn invalid() -> Error {
    Error::new(
        ErrorKind::InvalidData,
        "invalid or unsupported Nano FITQ checkpoint or input",
    )
}
fn finite(x: Row) -> Result<Row> {
    if x.iter().all(|v| v.is_finite()) {
        Ok(x)
    } else {
        Err(invalid())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoFitqResidency {
    Resident,
    Streamed { hot_bytes: usize },
}
#[derive(Clone, Copy, Debug)]
pub struct NemoFitqBudget {
    pub mapped: u64,
    pub hot: u64,
    pub tq4: u64,
    pub workspace: u64,
    pub total: u64,
}
impl NemoFitqBudget {
    /// `cold_pages` counts complete pages inside routed weight payloads only.
    /// Include the full nine-layer KV capacity and the existing position reserve.
    pub fn price(
        file_bytes: u64,
        cold_pages: u64,
        mode: NemoFitqResidency,
        context: usize,
    ) -> Result<Self> {
        if cold_pages > file_bytes || !(1..=1048576).contains(&context) {
            return Err(invalid());
        }
        let (mapped, hot) = match mode {
            NemoFitqResidency::Resident => (file_bytes, 0),
            NemoFitqResidency::Streamed { hot_bytes } => {
                (file_bytes - cold_pages, hot_bytes as u64)
            }
        };
        let tq4 = crate::kv_budget_mode(crate::KvMode::Tq4) * context as u64;
        // Metadata, exact controls, 32 recurrent states, direct-read staging,
        // sparse ranking scratch and one bounded native projection tile.
        let workspace = 1 << 30;
        let total = [mapped, hot, tq4, workspace]
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(invalid)?;
        Ok(Self {
            mapped,
            hot,
            tq4,
            workspace,
            total,
        })
    }
    pub fn admits(self, available: u64) -> bool {
        self.total <= available.saturating_sub(crate::RESERVE)
    }
}

type Query<'a> = dyn FnMut(&Store, usize, &Batch) -> Result<Batch> + 'a;

pub struct NemoFitq {
    store: Store,
    root: Layer,
    layers: Vec<(Block, Layer)>,
    mtp: Option<Layer>,
    arena: Arena,
    shape: Shape,
    context: usize,
    position: usize,
    previous: Option<Row>,
    budget: NemoFitqBudget,
}
impl NemoFitq {
    /// Open the fixed 72-stage text architecture, optionally with its separate
    /// draft layer. `available` is the caller's RAM limit in bytes, before reserve.
    pub fn open(
        path: &Path,
        mode: NemoFitqResidency,
        context: usize,
        available: u64,
    ) -> Result<Self> {
        Self::load(
            path,
            mode,
            context,
            available,
            NANO,
            &Descriptor::nano().trunk,
        )
    }
    fn load(
        path: &Path,
        mode: NemoFitqResidency,
        context: usize,
        available: u64,
        s: Shape,
        blocks: &[Block],
    ) -> Result<Self> {
        let admit = |bytes, cold| {
            let budget = NemoFitqBudget::price(bytes, cold, mode, context)?;
            if !budget.admits(available) {
                return Err(Error::new(
                    ErrorKind::OutOfMemory,
                    "Nano FITQ exceeds admission budget",
                ));
            }
            Ok(budget)
        };
        let mut store = Store::open(path, mode, admit)?;
        let root = Layer::load(&mut store, s, schema(s, None, 0, false))?;
        let mut stage = 0;
        let mut layers = vec![];
        for &block in blocks {
            layers.push((
                block,
                Layer::load(&mut store, s, schema(s, Some(block), stage, false))?,
            ));
            stage += 1 + usize::from(block.ffn != Ffn::None);
        }
        let has_mtp = store.root()["tensors"]
            .as_object()
            .ok_or_else(invalid)?
            .keys()
            .any(|k| k.starts_with("mtp_") || k.contains(".mtp_"));
        let mut mtp = if has_mtp {
            Some(Layer::load(
                &mut store,
                s,
                schema(s, Some(Descriptor::nano().mtp), stage, true),
            )?)
        } else {
            None
        };
        // Only complete pages of bound expert payloads count in the final price.
        let budget = admit(store.bytes, store.cold)?;
        // Reserve exact KV capacities so geometric growth cannot double the price.
        for l in layers
            .iter_mut()
            .filter(|(b, _)| b.mixer == Mixer::Dsa)
            .map(|(_, l)| l)
            .chain(mtp.iter_mut())
        {
            l.kv.rows
                .try_reserve_exact(context * 2 * crate::tq4::words_for_dim(s.att))
                .map_err(Error::other)?;
            l.kv.index
                .try_reserve_exact(context * crate::tq4::words_for_dim(s.idx))
                .map_err(Error::other)?;
        }
        Ok(Self {
            store,
            root,
            layers,
            mtp,
            arena: Arena::new(budget.hot as usize),
            shape: s,
            context,
            position: 0,
            previous: None,
            budget,
        })
    }
    pub fn budget(&self) -> NemoFitqBudget {
        self.budget
    }
    pub fn cold_reads(&self) -> u64 {
        self.arena.reads
    }
    pub fn reset(&mut self) {
        self.position = 0;
        self.previous = None;
        for l in self
            .layers
            .iter_mut()
            .map(|(_, l)| l)
            .chain(self.mtp.iter_mut())
        {
            l.gdp = Gdp::default();
            l.kv.rows.clear();
            l.kv.index.clear();
        }
    }
    pub fn decode(&mut self, token: u32) -> Result<Row> {
        Ok(self.prefill(&[token])?.remove(0))
    }
    /// Up to four native tiles (64 rows). Return every causal logit row; callers can discard
    /// completed tiles rather than allocating context × vocabulary storage.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Batch> {
        self.run(tokens, None)
    }
    fn run(&mut self, tokens: &[u32], hook: Option<&mut Query<'_>>) -> Result<Batch> {
        if !(1..=64).contains(&tokens.len())
            || tokens.len() > self.context - self.position
            || tokens.iter().any(|&t| t as usize >= self.shape.vocab)
        {
            return Err(invalid());
        }
        match self.forward(tokens, hook) {
            Ok(rows) => {
                self.position += tokens.len();
                Ok(rows)
            }
            Err(e) => {
                self.reset();
                Err(e)
            }
        }
    }
    fn forward(&mut self, tokens: &[u32], mut hook: Option<&mut Query<'_>>) -> Result<Batch> {
        let s = self.shape;
        let store = &self.store;
        let mut streams = Vec::new();
        for &t in tokens {
            let x = self.root.embed(store, s, t)?;
            streams.push([x.clone(), x.clone(), x]);
        }
        for (b, l) in &mut self.layers {
            let (x, r) = read(&streams, &l.w.v["attn_read"], l.w.v.get("moe_read"));
            let a = l.mix(store, s, b.mixer, x, &mut hook)?;
            let v = &l.w.v;
            write(&mut streams, a, &v["attn_mix"], &v["attn_write"]);
            if b.ffn != Ffn::None {
                let x = read(&streams, &v["ffn_read"], None).0;
                let y = l.ffn(store, &mut self.arena, x, r)?;
                write(&mut streams, y, &v["ffn_mix"], &v["ffn_write"]);
            }
        }
        let v = &self.root.w.v;
        let h = normalized(read(&streams, &v["head_read"], None).0, &v["output_norm"]);
        if let Some(mtp) = &mut self.mtp {
            let mut inputs = vec![];
            for (&t, hidden) in tokens.iter().zip(&h) {
                if let Some(prev) = self.previous.replace(hidden.clone()) {
                    inputs.push(mtp.draft_input(self.root.embed(store, s, t)?, prev));
                }
            }
            if !inputs.is_empty() {
                let x = mtp.project(store, "eh", &inputs)?;
                mtp.append(store, &normalized(x, &mtp.w.v["attn_norm"]))?;
            }
        }
        self.root.project(store, "head", &h)
    }
    /// Predict one draft from a proposed next token. Never commits draft KV
    /// or changes target state; only a subsequent verified token can do so.
    pub fn draft(&mut self, token: u32) -> Result<Row> {
        let l = self.mtp.as_mut().ok_or_else(invalid)?;
        let input = l.draft_input(
            self.root.embed(&self.store, self.shape, token)?,
            self.previous.clone().ok_or_else(invalid)?,
        );
        let mut x = l.project(&self.store, "eh", &vec![input])?;
        let r = x.clone();
        let n = l.kv.len(self.shape);
        let y = l.mix(&self.store, self.shape, Mixer::Dsa, x.clone(), &mut None);
        l.kv.truncate(self.shape, n);
        add(&mut x, y?);
        let y = l.ffn(&self.store, &mut self.arena, x.clone(), r)?;
        add(&mut x, y);
        Ok(self
            .root
            .project(&self.store, "head", &normalized(x, &l.w.v["final"]))?
            .remove(0))
    }
}

impl Layer {
    fn draft_input(&self, mut e: Row, mut h: Row) -> Row {
        norm(&mut e, &self.w.v["enorm"], None);
        norm(&mut h, &self.w.v["hnorm"], None);
        e.extend(h);
        e
    }
    fn project(&self, store: &Store, key: &str, x: &Batch) -> Result<Batch> {
        if let Some(&id) = self.m.get(key) {
            let mut rows = Vec::with_capacity(x.len());
            for tile in x.chunks(16) {
                let flat: Row = tile.iter().flatten().copied().collect();
                let out = store.apply(id, &flat, &mut ActivationCache::default(), None)?;
                rows.extend(
                    out.chunks_exact(store.descriptors[id].n as usize)
                        .map(<[f32]>::to_vec),
                );
            }
            Ok(rows)
        } else {
            self.control(store, key, x)
        }
    }
    fn append(&mut self, store: &Store, x: &Batch) -> Result<()> {
        let mut idx = self.project(store, "ik", x)?;
        for i in &mut idx {
            norm(i, &self.w.v["ik_norm"], Some(&self.w.v["ik_norm_bias"]))
        }
        for ((k, v), i) in self
            .project(store, "k", x)?
            .into_iter()
            .zip(self.project(store, "v", x)?)
            .zip(idx)
        {
            crate::tq4::pack_vec_words(&mut self.kv.rows, &k);
            crate::tq4::pack_vec_words(&mut self.kv.rows, &v);
            crate::tq4::pack_vec_words(&mut self.kv.index, &i);
        }
        Ok(())
    }
    fn mix(
        &mut self,
        store: &Store,
        s: Shape,
        mixer: Mixer,
        x: Batch,
        hook: &mut Option<&mut Query<'_>>,
    ) -> Result<Batch> {
        let x = normalized(x, &self.w.v["attn_norm"]);
        let mut q = match hook {
            Some(f) => f(store, self.m["q"], &x)?,
            None => self.project(store, "q", &x)?,
        };
        match mixer {
            Mixer::Gdp => {
                let ranked = |key| -> Result<Batch> {
                    let mut y = self.project(store, key, &x)?;
                    for row in &mut y {
                        rank_major(row, s.heads)
                    }
                    Ok(y)
                };
                let mut deltas = vec![];
                let mut gate = self.project(store, "gate", &x)?;
                graph::append_deltas(
                    &self.w,
                    &mut deltas,
                    [
                        q,
                        ranked("k")?,
                        ranked("v")?,
                        self.project(store, "alpha", &x)?,
                        ranked("beta")?,
                    ],
                    &mut Default::default(),
                    &mut Default::default(),
                );
                let mut heads = vec![];
                self.gdp
                    .decode(&self.w, s, &deltas, None, Some(&gate), &mut heads);
                graph::scatter_heads(&heads, s, &mut gate);
                q = gate;
            }
            Mixer::Dsa => {
                self.append(store, &x)?;
                let (iq, ip) = if self.kv.len(s) > s.top {
                    let mut nq = x.clone();
                    for row in &mut nq {
                        norm(row, &self.w.v["iq_norm"], Some(&self.w.v["iq_norm_bias"]))
                    }
                    (
                        self.project(store, "iq", &nq)?,
                        self.project(store, "ip", &x)?,
                    )
                } else {
                    (vec![], vec![])
                };
                self.kv
                    .decode_attention(s, &mut q, &iq, &ip, &mut Default::default(), &[]);
            }
        }
        self.project(store, "o", &q)
    }
    fn ffn(&self, store: &Store, arena: &mut Arena, x: Batch, r: Batch) -> Result<Batch> {
        let mut h = self.project(store, "up", &normalized(x, &self.w.v["ffn_norm"]))?;
        for a in h.iter_mut().flatten() {
            *a = crate::mxfp4::squared_relu(*a)
        }
        let mut y = self.project(store, "down", &h)?;
        if r.is_empty() {
            return Ok(y);
        }
        let r = normalized(r, &self.w.v["pre"]);
        let mut sums = vec![];
        for (mut p, z) in self
            .project(store, "router", &r)?
            .into_iter()
            .zip(self.project(store, "ld", &r)?)
        {
            kernels_sys::router::sigmoid_in_place(&mut p);
            let ids = kernels_sys::router::biased_top10(&p, &self.w.v["bias"], 1, 0)
                .ok_or_else(invalid)?;
            let mass = ids.iter().map(|&i| p[i]).sum::<f32>();
            if mass <= 0. || !mass.is_finite() {
                return Err(invalid());
            }
            let mut sum = vec![0.; z.len()];
            // Lifetime is exactly one immutable latent row. W2 always gets
            // a fresh cache, even when it shares the same sign group as W1.
            let mut groups = std::collections::HashMap::new();
            for id in ids {
                let weight = p[id] / mass * 3.16;
                if weight == 0. {
                    continue;
                }
                let up = self.first + id * 2;
                let cache = groups.entry(store.group(up)).or_default();
                let mut a = store.apply(up, &z, cache, Some(arena))?;
                for v in &mut a {
                    *v = crate::mxfp4::squared_relu(*v)
                }
                let out = store.apply(up + 1, &a, &mut ActivationCache::default(), Some(arena))?;
                for (dst, val) in sum.iter_mut().zip(out) {
                    *dst += val * weight
                }
            }
            sums.push(finite(sum)?);
        }
        add(
            &mut y,
            self.project(store, "lu", &normalized(sums, &self.w.v["routed"]))?,
        );
        Ok(y)
    }
}
