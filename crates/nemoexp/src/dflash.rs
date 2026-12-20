//! Nano's four-tap DFlash2 variant. Only target block readouts populate
//! persistent KV. Mask rows and selector state are local to a single proposal.
use crate::{q4, q8, Batch, Result, Row, Shape};
use oxe_safetensors::{Checkpoint, Dtype};
use rayon::prelude::*;
use serde_json::json;
use std::path::Path;

pub(crate) const TAPS: [usize; 5] = [0, 10, 19, 29, 39];
const BLOCK: usize = 16;

#[derive(Clone, Copy)]
struct Geometry {
    d: usize,
    vocab: usize,
    hd: usize,
    kv: usize,
    rank: usize,
    top: usize,
    mask: u32,
    window: usize,
}
impl Geometry {
    fn new(s: Shape) -> Self {
        #[cfg(any(test, feature = "testkit"))]
        if (s.d, s.vocab) == (32, 16) {
            return Self {
                d: 32,
                vocab: 16,
                hd: 8,
                kv: 16,
                rank: 32,
                top: 4,
                mask: 15,
                window: 4,
            };
        }
        Self {
            d: s.d,
            vocab: s.vocab,
            hd: 128,
            kv: 1024,
            rank: 256,
            top: 32,
            mask: 999,
            window: 4096,
        }
    }
    fn contract(self) -> serde_json::Value {
        json!({
            "architectures":["DFlash2DraftModel"],"model_type":"qwen3","dtype":"bfloat16",
            "hidden_size":self.d,"intermediate_size":4*self.d,"num_hidden_layers":5,
            "num_attention_heads":self.d/self.hd,"num_key_value_heads":self.kv/self.hd,
            "head_dim":self.hd,"hidden_act":"silu","rms_norm_eps":1e-6,"rope_theta":10000.,
            "layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
            "sliding_window":self.window,"no_rope_layers":[4],"is_causal":false,
            "vocab_size":self.vocab,"draft_vocab_size":self.vocab,
            "dflash_config":{"block_size":BLOCK,"conv_kernel_size":4,"conv_group_size":16,
            "mask_token_id":self.mask,"selector_rank":self.rank,"selector_top_k":self.top,
            "tap_mode":"block_readout","target_layer_ids":TAPS}
        })
    }
}

// Fixed production bounds include packed tensors, projection panels, tap
// scratch and full vocabulary logits. Keep all five KV histories for rewind.
pub fn dflash_bytes(ctx: usize) -> Result<u64> {
    if !(1..=1048576).contains(&ctx) {
        return Err("invalid DFlash2 context".into());
    }
    let taps = crate::prefill_batch().min(ctx) as u64 * 5 * 3072 * 4;
    Ok((1280 << 20) + taps + ctx as u64 * 5 * 2 * 1024 * 4)
}
struct Matrix(q8::Packed, usize);
impl Matrix {
    fn apply(&self, x: &[Row]) -> Batch {
        q8::Shared::new(x).project(&self.0, self.1, &mut Default::default())
    }
}

enum Projection {
    Q8(Matrix),
    Had(Vec<u8>, usize),
}
impl Projection {
    fn pack(bytes: &[u8], r: usize, c: usize, had: bool) -> Result<Self> {
        if !had {
            return Ok(Self::Q8(Matrix(q8::pack(bytes, c)?, r)));
        }
        let stride = c / 32 * q4::BYTES;
        let mut data = vec![0; r * stride];
        data.par_chunks_exact_mut(stride)
            .zip(bytes.par_chunks_exact(c * 2))
            .try_for_each_init(
                || vec![0.; c],
                |tmp, (dst, src)| {
                    for (v, b) in tmp.iter_mut().zip(src.as_chunks::<2>().0) {
                        *v = half::bf16::from_le_bytes(*b).to_f32()
                    }
                    q4::pack_row(tmp, dst)
                },
            )?;
        q4::interleave(&mut data, c);
        Ok(Self::Had(data, r))
    }
    fn apply(&self, x: &q8::Shared<'_>) -> Batch {
        match self {
            Self::Q8(m) => x.project(&m.0, m.1, &mut Default::default()),
            Self::Had(w, r) => q4::project::<false>(x, w, *r, &mut Default::default()),
        }
    }
    // The first projection in a group prepares all input lanes. Later
    // projections may consume a prefix (the final attention queries).
    fn run(&self, panels: &mut q4::DraftPanels, x: &[Row], out: &mut [Row], first: bool) {
        match self {
            Self::Had(w, r) => {
                if first {
                    panels.prepare(x)
                }
                panels.project(w, *r, out)
            }
            Self::Q8(m) => {
                let n = out.len();
                for (dst, src) in out.iter_mut().zip(m.apply(&x[..n])) {
                    *dst = src
                }
            }
        }
    }
}

#[derive(Default)]
struct Workspace {
    panels: q4::DraftPanels,
    x: Batch,
    delta: Batch,
    pre: Batch,
    q: Batch,
    k: Batch,
    v: Batch,
    y: Batch,
    sub: Batch,
    gate: Batch,
    up: Batch,
    scores: Batch,
}
impl Workspace {
    fn new() -> Self {
        let mut w = Self::default();
        for b in [
            &mut w.x,
            &mut w.delta,
            &mut w.pre,
            &mut w.q,
            &mut w.k,
            &mut w.v,
            &mut w.y,
            &mut w.sub,
            &mut w.gate,
            &mut w.up,
            &mut w.scores,
        ] {
            b.resize_with(BLOCK, Vec::new);
        }
        w
    }
}
struct Conv {
    base: Row,
    proj: Projection,
    norm: Row,
}
struct Layer {
    att: Conv,
    mlp: Conv,
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    qn: Row,
    kn: Row,
    gate: Projection,
    up: Projection,
    down: Projection,
    keys: Row,
    values: Row,
}
pub(crate) struct Draft {
    g: Geometry,
    work: Workspace,
    pub control: Depth,
    pub vocab: usize,
    pub input: Batch,
    pub mask_row: Row,
    fc: Matrix,
    hidden_norm: Row,
    norm: Row,
    layers: Vec<Layer>,
    selector: Matrix,
    pred: Matrix,
    succ: Matrix,
    pub tree: bool,
    pub charge: u64,
}
impl Draft {
    pub fn load(dir: &Path, s: Shape, ctx: usize, tree: bool, charge: u64) -> Result<Self> {
        let had = match std::env::var("OXE_NEMO_DFLASH_QUANT").as_deref() {
            Ok("q4_had") => true,
            Ok("q8") | Err(std::env::VarError::NotPresent) => false,
            _ => return Err("expected OXE_NEMO_DFLASH_QUANT=q4_had or q8".into()),
        };
        let vocab = match std::env::var("OXE_NEMO_DFLASH_VOCAB") {
            Err(std::env::VarError::NotPresent) => s.vocab,
            Ok(v) => match v.parse::<usize>() {
                Ok(0) => s.vocab,
                Ok(n) if n >= Geometry::new(s).top => n.min(s.vocab),
                _ => return Err("expected OXE_NEMO_DFLASH_VOCAB=0 or >=32".into()),
            },
            _ => return Err("invalid OXE_NEMO_DFLASH_VOCAB".into()),
        };
        Self::load_with(dir, s, ctx, tree, charge, had, vocab)
    }
    fn load_with(
        dir: &Path,
        s: Shape,
        ctx: usize,
        tree: bool,
        charge: u64,
        had: bool,
        vocab: usize,
    ) -> Result<Self> {
        let g = Geometry::new(s);
        let config = oxe_safetensors::json(&dir.join("config.json"), 1 << 20)?;
        for (key, value) in g.contract().as_object().unwrap() {
            if config[key] != *value {
                return Err(format!("unsupported Nano DFlash2 {key}"));
            }
        }
        if dir.join("model.safetensors.index.json").exists() {
            return Err("expected single-file DFlash2".into());
        }
        let file = Checkpoint::open(dir)?;
        if file.names().count() != 81 {
            return Err("expected 81 Nano DFlash2 tensors".into());
        }
        let tensor = |name: &str, shape: &[usize]| {
            file.get(name)
                .filter(|t| t.dtype == Dtype::BF16 && t.shape == shape)
                .ok_or_else(|| format!("expected DFlash2 BF16 {name} {shape:?}"))
        };
        let mat = |name: &str, r, c| {
            Ok::<_, String>(Matrix(q8::pack(tensor(name, &[r, c])?.data, c)?, r))
        };
        let vec = |name: &str, shape: &[usize]| {
            let t = tensor(name, shape)?;
            let v: Row = (0..t.data.len() / 2).map(|i| t.value(i)).collect();
            if v.iter().any(|a| !a.is_finite()) {
                return Err(format!("nonfinite {name}"));
            }
            Ok(v)
        };
        let d = g.d;
        let mut work = Workspace::new();
        // Full attention only runs on the anchor and at most five masks.
        // Reserve once so growing histories cannot reallocate score rows.
        for (b, scores) in work.scores.iter_mut().enumerate() {
            scores.reserve_exact(
                BLOCK
                    + if b <= MAX_DEPTH {
                        ctx
                    } else {
                        ctx.min(g.window)
                    },
            );
        }
        let pack = |name: &str, r, c| Projection::pack(tensor(name, &[r, c])?.data, r, c, had);
        let mut layers = vec![];
        for i in 0..5 {
            let name = |suffix: &str| format!("layers.{i}.{suffix}");
            let conv = |stage: &str, norm: &str| {
                Ok::<_, String>(Conv {
                    base: vec(&name(&format!("{stage}_conv.base_kernel")), &[2, 4, d])?,
                    proj: pack(
                        &name(&format!("{stage}_conv.kernel_projection.weight")),
                        d / 2,
                        d,
                    )?,
                    norm: vec(&name(norm), &[d])?,
                })
            };
            let proj = |part: &str, r, c| pack(&name(&format!("{part}_proj.weight")), r, c);
            layers.push(Layer {
                att: conv("attention", "input_layernorm.weight")?,
                mlp: conv("mlp", "post_attention_layernorm.weight")?,
                q: proj("self_attn.q", d, d)?,
                k: proj("self_attn.k", g.kv, d)?,
                v: proj("self_attn.v", g.kv, d)?,
                o: proj("self_attn.o", d, d)?,
                qn: vec(&name("self_attn.q_norm.weight"), &[g.hd])?,
                kn: vec(&name("self_attn.k_norm.weight"), &[g.hd])?,
                gate: proj("mlp.gate", 4 * d, d)?,
                up: proj("mlp.up", 4 * d, d)?,
                down: proj("mlp.down", d, 4 * d)?,
                keys: Vec::with_capacity(ctx * g.kv),
                values: Vec::with_capacity(ctx * g.kv),
            });
        }
        Ok(Self {
            g,
            tree,
            charge,
            work,
            input: vec![vec![0.; d]; BLOCK],
            mask_row: vec![],
            control: Depth::default(),
            vocab,
            layers,
            fc: mat("fc.weight", d, 5 * d)?,
            hidden_norm: vec("hidden_norm.weight", &[d])?,
            norm: vec("norm.weight", &[d])?,
            selector: mat("candidate_selector.hidden_projection.weight", g.rank, d)?,
            pred: mat("candidate_selector.predecessor_codebook", g.vocab, g.rank)?,
            succ: mat("candidate_selector.successor_codebook", g.vocab, g.rank)?,
        })
    }
    pub fn len(&self) -> usize {
        self.layers[0].keys.len() / self.g.kv
    }
    pub fn truncate(&mut self, n: usize) {
        for l in &mut self.layers {
            l.keys.truncate(n * self.g.kv);
            l.values.truncate(n * self.g.kv)
        }
    }
    pub fn inject(&mut self, taps: &[Row]) {
        let pos = self.len();
        let h = normalized(self.fc.apply(taps), &self.hidden_norm);
        let h = q8::Shared::new(&h);
        for (i, l) in self.layers.iter_mut().enumerate() {
            let mut k = l.k.apply(&h);
            heads(&mut k, &l.kn, pos, i != 4);
            l.keys.extend(k.into_iter().flatten());
            l.values.extend(l.v.apply(&h).into_iter().flatten());
        }
    }
    pub fn mask(&self) -> u32 {
        self.g.mask
    }
    pub fn forward(&mut self, h: &mut [Row], depth: usize) {
        let pos = self.len();
        let w = &mut self.work;
        for (i, l) in self.layers.iter().enumerate() {
            // Noncausal attention still needs every mask KV, including
            // layer 4. Both output convolutions are causal, so after the
            // last KV projection only the anchor and readouts are live.
            let n = if i == 4 { depth + 1 } else { BLOCK };
            // The first four-tap convolution stops seeing the anchor at
            // row 4. Identical masks then have identical Q/K/V until RoPE.
            let repeated = i == 0 && h[2..].iter().all(|row| row == &h[1]);
            let kv = if repeated { 5 } else { BLOCK };
            l.att.prepare(&h[..kv], w);
            l.k.run(&mut w.panels, &w.pre[..kv], &mut w.k[..kv], true);
            l.v.run(&mut w.panels, &w.pre[..kv], &mut w.v[..kv], false);
            l.q.run(&mut w.panels, &w.pre[..kv], &mut w.q[..n.min(kv)], false);
            if repeated {
                for rows in [&mut w.q, &mut w.k, &mut w.v, &mut w.delta] {
                    let (first, rest) = rows.split_at_mut(kv);
                    for row in rest {
                        row.clone_from(&first[kv - 1]);
                    }
                }
            }
            heads(&mut w.q[..n], &l.qn, pos, i != 4);
            heads(&mut w.k, &l.kn, pos, i != 4);
            w.y[..n]
                .par_iter_mut()
                .zip(&mut w.scores)
                .with_min_len(if self.g.d * (pos + BLOCK) < 4096 {
                    n
                } else {
                    1
                })
                .enumerate()
                .for_each(|(b, (out, scores))| {
                    let start = if i == 4 {
                        0
                    } else {
                        (pos + b + 1).saturating_sub(self.g.window)
                    };
                    l.attend(self.g, &w.q[b], (&w.k, &w.v), start, out, scores);
                });
            let h = &mut h[..n];
            l.o.run(&mut w.panels, &w.y[..n], &mut w.sub[..n], true);
            l.att.add(h, &w.sub, &w.delta, 1);
            l.mlp.prepare(h, w);
            l.gate
                .run(&mut w.panels, &w.pre[..n], &mut w.gate[..n], true);
            l.up.run(&mut w.panels, &w.pre[..n], &mut w.up[..n], false);
            w.gate[..n]
                .par_iter_mut()
                .zip(&w.up)
                .with_min_len(if self.g.d < 256 { n } else { 1 })
                .for_each(|(gate, up)| {
                    for (a, b) in gate.iter_mut().zip(up) {
                        *a = *a / (1. + (-*a).exp()) * b;
                    }
                });
            l.down
                .run(&mut w.panels, &w.gate[..n], &mut w.sub[..n], true);
            l.mlp.add(h, &w.sub, &w.delta, 1);
        }
        for row in &mut h[1..=depth] {
            rms(row, &self.norm)
        }
    }
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn rms(x: &mut [f32], w: &[f32]) {
    let r = (dot(x, x) / x.len() as f32 + 1e-6).sqrt().recip();
    for (a, b) in x.iter_mut().zip(w) {
        *a *= r * b
    }
}
fn normalized(mut h: Batch, w: &[f32]) -> Batch {
    for x in &mut h {
        rms(x, w)
    }
    h
}
fn heads(h: &mut [Row], w: &[f32], pos: usize, rope: bool) {
    let half = w.len() / 2;
    for (b, row) in h.iter_mut().enumerate() {
        for head in row.chunks_exact_mut(w.len()) {
            rms(head, w);
        }
        if rope {
            // Every head at a position shares the same phase.
            for j in 0..half {
                let (s, c) =
                    ((pos + b) as f32 * 10000f32.powf(-(j as f32) / half as f32)).sin_cos();
                for head in row.chunks_exact_mut(w.len()) {
                    let (a, z) = (head[j], head[j + half]);
                    head[j] = a * c - z * s;
                    head[j + half] = a * s + z * c;
                }
            }
        }
    }
}
impl Conv {
    fn prepare(&self, h: &[Row], w: &mut Workspace) {
        let n = h.len();
        for ((dst, src), pre) in w.x.iter_mut().zip(h).zip(&mut w.pre) {
            dst.clone_from(src);
            rms(dst, &self.norm);
            pre.resize(src.len(), 0.);
            pre.fill(0.);
        }
        self.proj
            .run(&mut w.panels, &w.x[..n], &mut w.delta[..n], true);
        self.add(&mut w.pre[..n], &w.x, &w.delta, 0);
    }
    fn add(&self, y: &mut [Row], x: &[Row], delta: &[Row], side: usize) {
        let d = self.norm.len();
        for (b, row) in y.iter_mut().enumerate() {
            for t in 0..4.min(b + 1) {
                let tap = side * 4 + t;
                for (j, a) in row.iter_mut().enumerate() {
                    *a += (self.base[tap * d + j] + delta[b][tap * (d / 16) + j / 16]) * x[b - t][j]
                }
            }
        }
    }
}
impl Layer {
    fn attend(
        &self,
        g: Geometry,
        q: &[f32],
        kv: (&[Row], &[Row]),
        start: usize,
        out: &mut Row,
        scores: &mut Row,
    ) {
        let (k, v) = kv;
        let pos = self.keys.len() / g.kv;
        out.resize(g.d, 0.);
        out.fill(0.);
        for (i, head) in q.chunks_exact(g.hd).enumerate() {
            let off = i / (g.d / g.kv) * g.hd;
            let rows = |cache, block, j| kv_head(cache, block, j, g, off);
            scores.clear();
            for j in start..pos + k.len() {
                scores.push(dot(head, rows(&self.keys, k, j)) / (g.hd as f32).sqrt());
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.;
            for a in scores.iter_mut() {
                *a = (*a - max).exp();
                total += *a
            }
            let dst = &mut out[i * g.hd..][..g.hd];
            for (j, a) in scores.iter().enumerate() {
                for (y, z) in dst.iter_mut().zip(rows(&self.values, v, start + j)) {
                    *y += a / total * z
                }
            }
        }
    }
}
fn kv_head<'a>(cache: &'a [f32], block: &'a [Row], j: usize, g: Geometry, off: usize) -> &'a [f32] {
    let pos = cache.len() / g.kv;
    if j < pos {
        &cache[j * g.kv + off..][..g.hd]
    } else {
        &block[j - pos][off..][..g.hd]
    }
}

const MAX_DEPTH: usize = 5;
const TREE_BUDGET: usize = 6;

#[derive(Default)]
struct PathTokens {
    tokens: [u32; MAX_DEPTH],
    len: usize,
}
impl PathTokens {
    fn push(&mut self, token: u32) {
        self.tokens[self.len] = token;
        self.len += 1;
    }
    fn slice(&self) -> &[u32] {
        &self.tokens[..self.len]
    }
}

#[derive(Default)]
pub(crate) struct Tree {
    primary: PathTokens,
    alternate: PathTokens,
}
impl Tree {
    pub fn path(&self, prefix: &[u32]) -> &[u32] {
        if prefix.is_empty() {
            return self.primary.slice();
        }
        let branch = self.alternate.slice();
        if branch.starts_with(prefix) {
            branch
        } else {
            &[]
        }
    }
}
impl Draft {
    pub fn select(&self, anchor: u32, h: &[Row], logits: &[Row], limit: usize) -> Tree {
        let depth = limit.min(MAX_DEPTH);
        let gates = self.selector.apply(&h[..depth]);
        // Fixed top-k per live slot, no vocabulary-sized index arrays.
        let mut ids = [[0usize; 32]; MAX_DEPTH];
        ids[..depth]
            .par_iter_mut()
            .zip(logits)
            .for_each(|(ids, row)| {
                let mut n = 0;
                for (id, &score) in row.iter().enumerate() {
                    // Scan in ascending ID order to retain the original tie break.
                    if n == self.g.top {
                        if !score.total_cmp(&row[ids[n - 1]]).is_gt() {
                            continue;
                        }
                        n -= 1;
                    }
                    let at = ids[..n].partition_point(|&a| !score.total_cmp(&row[a]).is_gt());
                    ids.copy_within(at..n, at + 1);
                    ids[at] = id;
                    n += 1;
                }
            });
        let rank = |slot: usize, prev: u32| {
            let mut cond = [0.; 256];
            for ((dst, x), y) in cond
                .iter_mut()
                .zip(self.pred.0.unpack_row(prev as usize, self.g.rank))
                .zip(&gates[slot])
            {
                *dst = x * y;
            }
            let mut scores = [(0u32, f32::NEG_INFINITY); 32];
            for (dst, &id) in scores[..self.g.top].iter_mut().zip(&ids[slot]) {
                let pair: f32 = self
                    .succ
                    .0
                    .unpack_row(id, self.g.rank)
                    .zip(&cond)
                    .map(|(x, y)| x * y)
                    .sum();
                *dst = (id as u32, logits[slot][id] + pair);
            }
            scores[..self.g.top].sort_by(|a, b| b.1.total_cmp(&a.1));
            scores
        };
        // A leaf-only correction buys no extra verified row. Reserve a
        // continuation for the highest cumulative-probability runner-up
        // that fits, charging its common prefix again for GDP replay.
        let mut tree = Tree::default();
        let mut fork = None;
        let mut logp = 0.;
        let mut prev = anchor;
        let room = depth.min(TREE_BUDGET - depth);
        for slot in 0..depth {
            let scores = rank(slot, prev);
            let (id, max) = scores[0];
            if self.tree && slot + 2 <= room {
                let z = scores[..self.g.top]
                    .iter()
                    .map(|(_, s)| (s - max).exp())
                    .sum::<f32>()
                    .ln();
                logp -= z;
                let (alt, score) = scores[1];
                let p = logp + (score - max);
                if fork.is_none_or(|(_, _, best)| p > best) {
                    fork = Some((slot, alt, p));
                }
            }
            tree.primary.push(id);
            prev = id;
        }
        if let Some((slot, alt, _)) = fork {
            for &id in &tree.primary.slice()[..slot] {
                tree.alternate.push(id);
            }
            tree.alternate.push(alt);
            let mut prev = alt;
            for next in slot + 1..room {
                prev = rank(next, prev)[0].0;
                tree.alternate.push(prev);
            }
        }
        tree
    }
}

#[cfg(any(test, feature = "testkit"))]
pub(crate) mod fixture;
#[cfg(feature = "testkit")]
pub use fixture::mini_dflash;

// Keep the verifier inside Nano's narrow journal. One miss immediately
// backs off. Require two complete, warm paths before risking another row.
pub(super) struct Depth {
    pub limit: usize,
    streak: u8,
}
impl Default for Depth {
    fn default() -> Self {
        Self {
            limit: 3,
            streak: 0,
        }
    }
}
impl Depth {
    pub fn observe(&mut self, requested: usize, accepted: usize, misses: u64) {
        if misses > 0 || accepted == 0 {
            self.limit = 2;
            self.streak = 0;
        } else if requested == self.limit && accepted == requested {
            self.streak += 1;
            if self.streak == 2 {
                self.limit = (self.limit + 1).min(MAX_DEPTH);
                self.streak = 0;
            }
        } else {
            self.streak = 0;
        }
    }
}

#[cfg(test)]
mod bench;
