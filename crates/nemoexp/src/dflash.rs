//! Nano's four-tap DFlash2 variant. Only target block readouts populate
//! persistent KV. Mask rows and selector state are local to a single proposal.
use crate::{q8, Batch, Result, Row, Shape};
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
struct Conv {
    base: Row,
    proj: Matrix,
    norm: Row,
}
struct Layer {
    att: Conv,
    mlp: Conv,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    qn: Row,
    kn: Row,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    keys: Row,
    values: Row,
}
pub(crate) struct Draft {
    g: Geometry,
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
        let mut layers = vec![];
        for i in 0..5 {
            let name = |suffix: &str| format!("layers.{i}.{suffix}");
            let conv = |stage: &str, norm: &str| {
                Ok::<_, String>(Conv {
                    base: vec(&name(&format!("{stage}_conv.base_kernel")), &[2, 4, d])?,
                    proj: mat(
                        &name(&format!("{stage}_conv.kernel_projection.weight")),
                        d / 2,
                        d,
                    )?,
                    norm: vec(&name(norm), &[d])?,
                })
            };
            let proj = |part: &str, r, c| mat(&name(&format!("{part}_proj.weight")), r, c);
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
    pub fn forward(&self, mut h: Batch) -> Batch {
        let pos = self.len();
        for (i, l) in self.layers.iter().enumerate() {
            l.att.run(&mut h, |x| {
                let mut q = l.q.apply(x);
                let mut k = l.k.apply(x);
                heads(&mut q, &l.qn, pos, i != 4);
                heads(&mut k, &l.kn, pos, i != 4);
                let v = l.v.apply(x);
                let y: Batch = q
                    .par_iter()
                    .enumerate()
                    .map(|(b, row)| {
                        let start = if i == 4 {
                            0
                        } else {
                            (pos + b + 1).saturating_sub(self.g.window)
                        };
                        l.attend(self.g, row, &k, &v, start)
                    })
                    .collect();
                l.o.apply(&y)
            });
            l.mlp.run(&mut h, |x| {
                let mut gate = l.gate.apply(x);
                for (a, b) in gate
                    .iter_mut()
                    .flatten()
                    .zip(l.up.apply(x).into_iter().flatten())
                {
                    *a = *a / (1. + (-*a).exp()) * b;
                }
                l.down.apply(&gate)
            });
        }
        h.remove(0);
        normalized(h, &self.norm)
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
            if rope {
                for j in 0..half {
                    let (s, c) =
                        ((pos + b) as f32 * 10000f32.powf(-(j as f32) / half as f32)).sin_cos();
                    let (a, z) = (head[j], head[j + half]);
                    head[j] = a * c - z * s;
                    head[j + half] = a * s + z * c;
                }
            }
        }
    }
}
impl Conv {
    fn run(&self, h: &mut Batch, sub: impl FnOnce(&[Row]) -> Batch) {
        let x = normalized(h.clone(), &self.norm);
        let delta = self.proj.apply(&x);
        let mut pre = vec![vec![0.; self.norm.len()]; x.len()];
        self.add(&mut pre, &x, &delta, 0);
        self.add(h, &sub(&pre), &delta, 1);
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
    fn attend(&self, g: Geometry, q: &[f32], k: &[Row], v: &[Row], start: usize) -> Row {
        let pos = self.keys.len() / g.kv;
        let mut out = vec![0.; g.d];
        let mut scores = Vec::with_capacity(pos + k.len() - start);
        for (i, head) in q.chunks_exact(g.hd).enumerate() {
            let off = i / (g.d / g.kv) * g.hd;
            let rows = |cache, block, j| kv_head(cache, block, j, g, off);
            scores.clear();
            for j in start..pos + k.len() {
                scores.push(dot(head, rows(&self.keys, k, j)) / (g.hd as f32).sqrt());
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut total = 0.;
            for a in &mut scores {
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
        out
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

pub(crate) struct Tree(Vec<Vec<u32>>);
impl Tree {
    // Follow the most probable child at every fork. A second walk can
    // select a sibling after the target disambiguates a branch.
    pub fn path(&self, prefix: &[u32]) -> Vec<u32> {
        let mut path = prefix.to_vec();
        for node in &self.0 {
            if node.len() == path.len() + 1 && node.starts_with(&path) {
                path.clone_from(node)
            }
        }
        path
    }
}
impl Draft {
    pub fn select(&self, anchor: u32, h: &[Row], logits: &[Row], limit: usize) -> Tree {
        let depth = limit.min(BLOCK - 1);
        let gates = self.selector.apply(&h[..depth]);
        let candidates: Vec<_> = logits[..depth]
            .par_iter()
            .map(|row| {
                let mut ids: Vec<_> = (0..row.len()).collect();
                let cmp = |&a: &usize, &b: &usize| row[b].total_cmp(&row[a]).then(a.cmp(&b));
                ids.select_nth_unstable_by(self.g.top, cmp);
                ids.truncate(self.g.top);
                ids.sort_unstable_by(cmp);
                ids.into_iter()
                    .map(|id| (id as u32, row[id], self.succ.0.unpack_row(id, self.g.rank)))
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut tree = Tree(vec![]);
        let mut frontier = vec![(0f32, Vec::<u32>::new())];
        let budget = if self.tree {
            crate::MAX_VERIFY_ROWS - 1
        } else {
            depth
        };
        // Best-first expansion by cumulative log probability. Linear mode
        // retains only the highest scoring child from each slot.
        while tree.0.len() < budget && !frontier.is_empty() {
            let best = frontier
                .iter()
                .enumerate()
                .max_by(|(_, (a, _)), (_, (b, _))| a.total_cmp(b))
                .unwrap()
                .0;
            let (parent, path) = frontier.swap_remove(best);
            let slot = path.len();
            if slot > 0 {
                tree.0.push(path.clone())
            }
            if slot == depth {
                continue;
            }
            let prev = path.last().copied().unwrap_or(anchor);
            let mut cond = self.pred.0.unpack_row(prev as usize, self.g.rank);
            for (a, b) in cond.iter_mut().zip(&gates[slot]) {
                *a *= b
            }
            let mut scores: Vec<_> = candidates[slot]
                .iter()
                .map(|(id, unary, succ)| (*id, unary + dot(&cond, succ)))
                .collect();
            scores.sort_by(|a, b| b.1.total_cmp(&a.1));
            let max = scores[0].1;
            let z = scores
                .iter()
                .map(|(_, s)| (s - max).exp())
                .sum::<f32>()
                .ln();
            for (id, score) in scores
                .into_iter()
                .take(if self.tree { self.g.top } else { 1 })
            {
                let mut child = path.clone();
                child.push(id);
                frontier.push((parent + score - max - z, child));
            }
        }
        tree
    }
}

#[cfg(any(test, feature = "testkit"))]
pub(crate) mod fixture;
#[cfg(feature = "testkit")]
pub use fixture::mini_dflash;
