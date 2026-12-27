//! Native Nano FITQ execution. Checkpoints must remain immutable for the
//! engine lifetime. No GGUF plan, alternate quantizer or reference decoder.
#[cfg(any(feature = "oxn", feature = "npu-prefill"))]
mod hexagon;
mod layout;
mod parallel;
mod state;
mod storage;
#[cfg(test)]
mod tests;
use crate::{
    descriptor::{Block, Descriptor, Ffn, Mixer},
    graph::{self, add, norm, normalized, read, write, Gdp, Kv},
    weights::Weights,
    Batch, Row, Shape, NANO,
};
use fitq::descriptor::ExpertProjDesc;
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

type Query<'a> = dyn FnMut(&Store, usize, &Batch, &mut [f32]) -> Result<()> + 'a;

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
    shadow: Vec<(Gdp, usize)>,
    journal: Option<(usize, Option<Row>)>,
    companion: Option<fitq::dflash::DFlash2>,
    streams: Vec<[Row; 3]>,
    budget: NemoFitqBudget,
    logit_budget: u64,
    qfloat: bool,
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
        let shadow = layers
            .iter()
            .map(|(b, _)| {
                let mut g = Gdp::default();
                if b.mixer == Mixer::Gdp {
                    g.conv
                        .try_reserve_exact(3 * s.heads * (4 * s.dk + 3 * s.dv))
                        .map_err(Error::other)?;
                    g.state
                        .try_reserve_exact(s.heads * s.dk * s.dv)
                        .map_err(Error::other)?;
                }
                Ok((g, 0))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut arena = Arena::new(budget.hot as usize);
        arena.track_experts(
            s.experts,
            layers
                .iter()
                .filter(|(b, _)| b.ffn == Ffn::Moe)
                .map(|(_, l)| l.first)
                .collect(),
            store.resident(),
        );
        Ok(Self {
            shadow,
            journal: None,
            companion: None,
            streams: Vec::with_capacity(64),
            store,
            root,
            layers,
            mtp,
            arena,
            shape: s,
            context,
            position: 0,
            previous: None,
            logit_budget: available
                .saturating_sub(crate::RESERVE)
                .saturating_sub(budget.total)
                + (64 * s.vocab * 4) as u64,
            qfloat: false,
            budget,
        })
    }
    pub fn attach_dflash(&mut self, draft: fitq::dflash::DFlash2, depth: usize) -> Result<()> {
        if self.position() != 0 {
            return Err(invalid());
        }
        draft.bind(self.shape.d, self.layers.len(), self.shape.vocab, depth)?;
        self.companion = Some(draft);
        Ok(())
    }
    pub fn budget(&self) -> NemoFitqBudget {
        self.budget
    }
    pub fn cold_reads(&self) -> u64 {
        self.arena.reads
    }
    pub fn expert_monitor(&self) -> fitq::counters::ExpertMonitor {
        self.arena.monitor.clone()
    }
    pub fn reset(&mut self) {
        self.position = 0;
        self.journal = None;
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

    /// Score up to 128 inputs in bounded tiles. The returned final token
    /// is pending. On rejection replay only the retained inputs from the
    /// recurrent checkpoint, including the MTP teacher history.
    pub fn verify_copy(&mut self, pending: u32, draft: &[u32]) -> Result<Vec<u32>> {
        self.verify_tiles(pending, draft, |engine, tile| engine.prefill(tile))
    }

    fn verify_tiles(
        &mut self,
        pending: u32,
        draft: &[u32],
        mut score: impl FnMut(&mut Self, &[u32]) -> Result<Batch>,
    ) -> Result<Vec<u32>> {
        if draft.len() >= crate::MAX_VERIFY_ROWS
            || draft.len() >= self.context - self.position
            || pending as usize >= self.shape.vocab
            || draft.iter().any(|&t| t as usize >= self.shape.vocab)
        {
            return Err(invalid());
        }
        let mut tokens = [pending; crate::MAX_VERIFY_ROWS];
        tokens[1..1 + draft.len()].copy_from_slice(draft);
        let mut result = Vec::with_capacity(draft.len() + 1);
        for tile in tokens[..=draft.len()].chunks(64) {
            self.mark_verify();
            let rows = score(self, tile)?;
            let mut keep = 0;
            for row in &rows {
                let id = crate::engine::winner_row(row);
                let accepted = draft.get(result.len()) == Some(&id);
                result.push(id);
                keep += 1;
                if !accepted {
                    break;
                }
            }
            drop(rows);
            if keep < tile.len() {
                self.restore_tile(&tile[..keep])?;
                break;
            }
            if draft.get(result.len() - 1) != result.last() {
                break;
            }
        }
        Ok(result)
    }

    fn restore_tile(&mut self, keep: &[u32]) -> Result<()> {
        let (base, previous) = self.journal.as_ref().ok_or_else(invalid)?;
        for ((b, l), (g, len)) in self.layers.iter_mut().zip(&self.shadow) {
            if b.mixer == Mixer::Gdp {
                l.gdp.conv.clone_from(&g.conv);
                l.gdp.state.clone_from(&g.state);
                l.gdp.oldest = g.oldest;
            }
            l.kv.truncate(self.shape, *len);
        }
        if let Some(l) = &mut self.mtp {
            l.kv.truncate(self.shape, base.saturating_sub(1));
        }
        self.previous.clone_from(previous);
        self.position = *base;
        if !keep.is_empty() {
            self.prefill_last(keep)?;
        }
        Ok(())
    }

    /// Trim a verified burst after sampling rejection while keeping the
    /// verification boundary armed for a follow-up stop or cancellation rewind.
    pub fn trim_verified(&mut self, start: usize, keep: &[u32]) -> Result<()> {
        if self.journal.as_ref().map(|j| j.0) != Some(start)
            || start > self.position
            || keep.len() > self.position - start
            || keep.iter().any(|&id| id as usize >= self.shape.vocab)
        {
            return Err(invalid());
        }
        self.restore_tile(keep)
    }

    /// The last verification tile also handles a stop inside the accepted prefix.
    pub fn rewind_verified(&mut self, start: usize, keep: &[u32]) -> Result<()> {
        self.trim_verified(start, keep)?;
        self.journal = None;
        Ok(())
    }

    /// Return every causal row. Use prefill_last to bound output memory
    /// independently of prompt length.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Batch> {
        self.run(tokens, None, false)
    }
    pub fn prefill_last(&mut self, tokens: &[u32]) -> Result<Row> {
        self.run(tokens, None, true)?.pop().ok_or_else(invalid)
    }
    /// Changing the numerical identity requires a fresh prefix.
    pub fn set_qfloat(&mut self, enabled: bool) -> Result<()> {
        if self.position != 0 {
            return Err(invalid());
        }
        self.qfloat = enabled;
        Ok(())
    }
    pub fn qfloat(&self) -> bool {
        self.qfloat
    }
    fn run(
        &mut self,
        tokens: &[u32],
        mut hook: Option<&mut Query<'_>>,
        last: bool,
    ) -> Result<Batch> {
        if tokens.is_empty()
            || tokens.len() > self.context - self.position
            || tokens.iter().any(|&t| t as usize >= self.shape.vocab)
        {
            return Err(invalid());
        }
        if !last && tokens.len() as u64 * self.shape.vocab as u64 * 4 > self.logit_budget {
            return Err(Error::from(ErrorKind::OutOfMemory));
        }
        let mut rows = Vec::new();
        for (index, tile) in tokens.chunks(64).enumerate() {
            let end = self.position + tile.len();
            let final_tile = index + 1 == tokens.len().div_ceil(64);
            let mut cpu = None;
            let device = if tile.len() == 64 {
                &mut hook
            } else {
                &mut cpu
            };
            match self.forward(tile, device, last.then_some(final_tile)) {
                Ok(batch) => {
                    rows.extend(batch);
                    self.position = end;
                }
                Err(e) => {
                    self.reset();
                    return Err(e);
                }
            }
        }
        Ok(rows)
    }
    fn forward(
        &mut self,
        tokens: &[u32],
        hook: &mut Option<&mut Query<'_>>,
        last: Option<bool>,
    ) -> Result<Batch> {
        let s = self.shape;
        let store = &self.store;
        if self.streams.len() < tokens.len() {
            self.streams.resize_with(tokens.len(), Default::default);
        }
        let streams = &mut self.streams[..tokens.len()];
        for (&t, [a, b, c]) in tokens.iter().zip(&mut *streams) {
            let x = self.root.embed(store, s, t)?;
            a.clone_from(&x);
            b.clone_from(&x);
            *c = x;
        }
        for (layer, (b, l)) in self.layers.iter_mut().enumerate() {
            let (x, r) = read(streams, &l.w.v["attn_read"], l.w.v.get("moe_read"));
            if let Some(d) = &mut self.companion {
                d.capture(layer, true, tokens.len(), |i, j| x[i][j])?;
            }
            let a = l.mix(store, s, b.mixer, x, hook)?;
            let v = &l.w.v;
            write(streams, &a, &v["attn_mix"], &v["attn_write"]);
            store.team.scratch.lock().unwrap().residual = a;
            if b.ffn != Ffn::None {
                let x = read(streams, &v["ffn_read"], None).0;
                let y = l.ffn(store, &mut self.arena, x, r, hook)?;
                write(streams, &y, &v["ffn_mix"], &v["ffn_write"]);
                store.team.scratch.lock().unwrap().residual = y;
            }
            if let Some(d) = &mut self.companion {
                d.capture(layer, false, tokens.len(), |i, j| {
                    streams[i].iter().map(|r| r[j]).sum::<f32>() / 3.
                })?;
            }
        }
        if let Some(d) = &mut self.companion {
            d.commit(self.position, tokens.len())?;
        }
        let v = &self.root.w.v;
        let h = normalized(read(streams, &v["head_read"], None).0, &v["output_norm"]);
        if let Some(mtp) = &mut self.mtp {
            let mut inputs = vec![];
            for (&t, hidden) in tokens.iter().zip(&h) {
                if let Some(prev) = self.previous.replace(hidden.clone()) {
                    inputs.push(mtp.draft_input(self.root.embed(store, s, t)?, prev));
                }
            }
            if !inputs.is_empty() {
                let x = mtp.project(store, "eh", &inputs)?;
                mtp.append(store, &normalized(x, &mtp.w.v["attn_norm"]), &mut None)?;
            }
        }
        match last {
            Some(false) => Ok(vec![]),
            Some(true) => self.root.project(
                store,
                "head",
                &vec![h.into_iter().last().ok_or_else(invalid)?],
            ),
            None => self.root.project(store, "head", &h),
        }
    }
    /// Predict one draft from a proposed next token. Never commits draft KV
    /// or changes target state; only a subsequent verified token can do so.
    pub fn draft(&mut self, token: u32) -> Result<Row> {
        let hidden = self.previous.clone().ok_or_else(invalid)?;
        let n = self.mtp.as_ref().ok_or_else(invalid)?.kv.len(self.shape);
        let result = self.propose(token, hidden);
        self.mtp
            .as_mut()
            .ok_or_else(invalid)?
            .kv
            .truncate(self.shape, n);
        result.map(|(_, logits)| logits)
    }
    fn propose(&mut self, token: u32, hidden: Row) -> Result<(Row, Row)> {
        let l = self.mtp.as_mut().ok_or_else(invalid)?;
        let input = l.draft_input(self.root.embed(&self.store, self.shape, token)?, hidden);
        let mut x = l.project(&self.store, "eh", &vec![input])?;
        let r = x.clone();
        let y = l.mix(&self.store, self.shape, Mixer::Dsa, x.clone(), &mut None)?;
        add(&mut x, y);
        let y = l.ffn(&self.store, &mut self.arena, x.clone(), r, &mut None)?;
        add(&mut x, y);
        let mut h = normalized(x, &l.w.v["final"]);
        let logits = self.root.project(&self.store, "head", &h)?.remove(0);
        Ok((h.remove(0), logits))
    }
    fn mark_verify(&mut self) {
        self.journal = Some((self.position, self.previous.clone()));
        for ((b, l), (g, len)) in self.layers.iter().zip(&mut self.shadow) {
            if b.mixer == Mixer::Gdp {
                g.conv.clone_from(&l.gdp.conv);
                g.state.clone_from(&l.gdp.state);
                g.oldest = l.gdp.oldest;
            }
            *len = l.kv.len(self.shape);
        }
    }
    fn proposals(&mut self, pending: u32, depth: usize) -> Result<Vec<u32>> {
        if !(1..=8).contains(&depth)
            || depth >= self.context - self.position
            || pending as usize >= self.shape.vocab
        {
            return Err(invalid());
        }
        if let Some(d) = &self.companion {
            let embed = |t| self.root.embed(&self.store, self.shape, t);
            let ids = d.propose(
                self.position,
                pending,
                depth,
                &embed(pending)?,
                &embed(d.mask())?,
                |h| {
                    Ok(self
                        .root
                        .project(&self.store, "head", &vec![h.to_vec()])?
                        .remove(0))
                },
            )?;
            return Ok(ids);
        }
        let mut hidden = self.previous.clone().ok_or_else(invalid)?;
        let n = self.mtp.as_ref().ok_or_else(invalid)?.kv.len(self.shape);
        let mut drafts = Vec::with_capacity(depth);
        let mut token = pending;
        let proposal = (|| -> Result<()> {
            for _ in 0..depth {
                let (h, row) = self.propose(token, hidden)?;
                hidden = h;
                token = crate::engine::winner_row(&row);
                drafts.push(token);
            }
            Ok(())
        })();
        self.mtp
            .as_mut()
            .ok_or_else(invalid)?
            .kv
            .truncate(self.shape, n);
        proposal?;
        Ok(drafts)
    }
    pub fn score_points(&mut self, pending: u32, depth: usize) -> Result<(Vec<u32>, Batch)> {
        let mut ids = vec![pending];
        ids.extend(self.proposals(pending, depth)?);
        self.mark_verify();
        let rows = self.prefill(&ids)?;
        Ok((ids, rows))
    }
    pub fn speculative(&mut self, pending: u32, depth: usize) -> Result<Vec<u32>> {
        let drafts = self.proposals(pending, depth)?;
        self.verify_copy(pending, &drafts)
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
        self.placed(store, key, x, &mut None)
    }

    fn placed(
        &self,
        store: &Store,
        key: &str,
        x: &Batch,
        hook: &mut Option<&mut Query<'_>>,
    ) -> Result<Batch> {
        let Some(&id) = self.m.get(key) else {
            return self.control(store, key, x);
        };
        let d = store.descriptors[id];
        let n = d.n as usize;
        let mut scratch = store.team.scratch.lock().unwrap();
        let mut rows = match key {
            "up" => std::mem::take(&mut scratch.hidden),
            "o" | "down" => std::mem::take(&mut scratch.residual),
            _ => Vec::new(),
        };
        rows.resize_with(x.len(), Vec::new);
        let parallel::Scratch {
            blocks,
            scales,
            columns,
            output: out,
            ..
        } = &mut *scratch;
        let copy = |dst: &mut [Row], flat: &[f32]| {
            for (row, src) in dst.iter_mut().zip(flat.chunks_exact(n)) {
                row.clear();
                row.extend_from_slice(src);
            }
        };
        if let Some(f) = hook.as_mut().filter(|_| {
            d.order == fitq::descriptor::TileOrder::InputMajor && d.n.is_multiple_of(32)
        }) {
            // Device staging is independent of the reusable output slab.
            out.resize(x.len().checked_mul(n).ok_or_else(invalid)?, 0.);
            f(store, id, x, out)?;
            copy(&mut rows, out);
        } else {
            let p = store.projection(id, scales)?;
            for (tile, dst) in x.chunks(16).zip(rows.chunks_mut(16)) {
                parallel::prepare(blocks, tile, p.plan.k, store.signs(id)?)?;
                store.team.project(&p, blocks, out, columns)?;
                if !out.iter().all(|v| v.is_finite()) {
                    return Err(invalid());
                }
                copy(dst, out);
            }
        }
        Ok(rows)
    }
    fn append(
        &mut self,
        store: &Store,
        x: &Batch,
        hook: &mut Option<&mut Query<'_>>,
    ) -> Result<()> {
        let mut idx = self.project(store, "ik", x)?;
        for i in &mut idx {
            norm(i, &self.w.v["ik_norm"], Some(&self.w.v["ik_norm_bias"]))
        }
        for ((k, v), i) in self
            .placed(store, "k", x, hook)?
            .into_iter()
            .zip(self.placed(store, "v", x, hook)?)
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
        let mut q = self.placed(store, "q", &x, hook)?;
        match mixer {
            Mixer::Gdp => {
                let mut ranked = |key| -> Result<Batch> {
                    let mut y = if key == "beta" {
                        self.project(store, key, &x)?
                    } else {
                        self.placed(store, key, &x, hook)?
                    };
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
                store.team.coordinator.install(|| {
                    self.gdp
                        .decode(&self.w, s, &deltas, None, Some(&gate), &mut heads)
                });
                graph::scatter_heads(&heads, s, &mut gate);
                q = gate;
            }
            Mixer::Dsa => {
                self.append(store, &x, hook)?;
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
                store.team.attention(&self.kv, s, &mut q, &iq, &ip);
            }
        }
        self.placed(store, "o", &q, hook)
    }
    fn ffn(
        &self,
        store: &Store,
        arena: &mut Arena,
        x: Batch,
        r: Batch,
        hook: &mut Option<&mut Query<'_>>,
    ) -> Result<Batch> {
        let mut h = self.placed(store, "up", &normalized(x, &self.w.v["ffn_norm"]), hook)?;
        for a in h.iter_mut().flatten() {
            *a = crate::mxfp4::squared_relu(*a)
        }
        let mut y = self.placed(store, "down", &h, hook)?;
        store.team.scratch.lock().unwrap().hidden = h;
        if r.is_empty() {
            return Ok(y);
        }
        let r = normalized(r, &self.w.v["pre"]);
        let mut routes = Vec::new();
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
            let weights = ids.map(|id| p[id] / mass * 3.16);
            routes.push(parallel::Routes { ids, weights, z });
        }
        let sums = if store.resident() {
            store.team.routed(store, self.first, &routes)?
        } else {
            routes
                .iter()
                .map(|r| store.streamed_row(self.first, r, arena))
                .collect::<Result<_>>()?
        };
        add(
            &mut y,
            self.project(store, "lu", &normalized(sums, &self.w.v["routed"]))?,
        );
        Ok(y)
    }
}
