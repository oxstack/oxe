// SPDX-License-Identifier: MIT
//! FITQ2 DFlash2 companion. Only target forwards write the feature KV.
//! The target cursor bounds every read, including after a partial acceptance.
use crate::{
    activation::Activation128,
    check,
    container_v2::{Folder, Shard},
    cpu::Backend,
    invalid,
    state::Transfer,
    Result,
};
use serde_json::{json, Value};
use std::path::Path;

struct Config {
    d: usize,
    ff: usize,
    layers: usize,
    heads: usize,
    kv: usize,
    head: usize,
    taps: Vec<usize>,
    mixed: bool,
    window: usize,
    causal: bool,
    block: usize,
    group: usize,
    rank: usize,
    top: usize,
    mask: u32,
    eps: f32,
    theta: f32,
}

impl Config {
    fn read(folder: &Folder) -> Result<Self> {
        let meta = &folder.manifest()["meta"];
        let c = meta
            .get("dflash")
            .or_else(|| meta.get("config"))
            .unwrap_or(&meta["model"]["config"]);
        let field = |key: &str| {
            c.get(key)
                .or_else(|| c.get(format!("dflash.{key}")))
                .unwrap_or(&Value::Null)
        };
        let int = |key: &str, default: usize, max: usize| -> Result<usize> {
            let v = field(key);
            let n = if v.is_null() {
                default
            } else {
                usize::try_from(v.as_u64().ok_or_else(invalid)?).map_err(|_| invalid())?
            };
            check(n > 0 && n <= max)?;
            Ok(n)
        };
        let d = int("embedding_length", 0, 8192)?;
        let heads = int("attention.head_count", 0, 128)?;
        let kv = int("attention.head_count_kv", 0, heads)?;
        let head = int("attention.key_length", d / heads, 256)?;
        let group = int("conv_group_size", 16, d)?;
        let block = int("block_size", 8, 8)?;
        let eps = field("attention.layer_norm_rms_epsilon")
            .as_f64()
            .unwrap_or(1e-6) as f32;
        let theta = field("rope.freq_base").as_f64().unwrap_or(10000.) as f32;
        check(
            block >= 2
                && heads.is_multiple_of(kv)
                && head.is_multiple_of(2)
                && d.is_multiple_of(group)
                && int("conv_kernel_size", 2, 2)? == 2
                && eps.is_normal()
                && eps > 0.
                && theta.is_finite()
                && theta > 1.,
        )?;
        let mixed = match field("target_feature").as_str().unwrap_or("hc_stream_mean") {
            "hc_mixed" => true,
            "hc_stream_mean" | "hidden_states" => false,
            _ => return Err(invalid()),
        };
        let raw = field("target_layers").as_array().ok_or_else(invalid)?;
        check((1..=16).contains(&raw.len()))?;
        let mut taps = Vec::new();
        for l in raw {
            let i = usize::try_from(l.as_u64().ok_or_else(invalid)?)
                .map_err(|_| invalid())?
                .checked_sub(usize::from(!mixed))
                .ok_or_else(invalid)?;
            check(!taps.contains(&i))?;
            taps.push(i);
        }
        let mask = u32::try_from(field("mask_token_id").as_u64().ok_or_else(invalid)?)
            .map_err(|_| invalid())?;
        let window = field("attention.sliding_window").as_u64().unwrap_or(0);
        Ok(Self {
            d,
            heads,
            kv,
            head,
            group,
            block,
            eps,
            theta,
            mixed,
            taps,
            mask,
            layers: int("block_count", 0, 16)?,
            ff: int("feed_forward_length", 0, 32768)?,
            rank: int("selector_rank", 256, 1024)?,
            top: int("selector_top_k", 16, 64)?,
            causal: field("attention.causal").as_bool().unwrap_or(true),
            window: if window == 0 {
                usize::MAX
            } else {
                usize::try_from(window).map_err(|_| invalid())?
            },
        })
    }
    fn width(&self) -> usize {
        self.kv * self.head
    }
    fn row(&self) -> usize {
        2 * self.width() * self.layers
    }
    fn budget(&self, ctx: usize) -> Result<u64> {
        check((1..=1 << 20).contains(&ctx))?;
        // Context, feature tile and bounded temporary projection/attention rows.
        Ok(4 * (ctx as u64 * self.row() as u64
            + ctx.min(2048) as u64 * (self.d * self.taps.len()) as u64)
            + (64 << 20))
    }
}

/// Read only the manifest for scheduling. Tensor bodies are checked on load.
pub struct Admission {
    pub workspace: u64,
    pub max_depth: usize,
}
pub fn admission(path: &Path, ctx: usize) -> Result<Admission> {
    let c = Config::read(&Folder::open(path)?)?;
    Ok(Admission {
        workspace: c.budget(ctx)?,
        max_depth: c.block - 1,
    })
}

struct Weights(Folder);
impl Weights {
    fn shard(&self, key: &str) -> Result<&Shard> {
        self.0
            .shard_for(key)
            .and_then(|s| self.0.mapped(s))
            .ok_or_else(invalid)
    }
    fn tensor(&self, key: &str) -> &Value {
        &self.0.manifest()["tensors"][key]
    }
    fn exact(&self, key: &str, start: usize, len: usize) -> Result<Vec<f32>> {
        let dtype = self.tensor(key)["dtype"].as_str().ok_or_else(invalid)?;
        let width = match dtype {
            "F32" => 4,
            "F16" | "BF16" => 2,
            _ => return Err(invalid()),
        };
        let raw = self
            .shard(key)?
            .part(key, "data")
            .and_then(|b| b.get(start * width..(start + len) * width))
            .ok_or_else(invalid)?;
        let values: Vec<_> = raw
            .chunks_exact(width)
            .map(|b| match dtype {
                "F16" => half::f16::from_le_bytes([b[0], b[1]]).to_f32(),
                "BF16" => half::bf16::from_le_bytes([b[0], b[1]]).to_f32(),
                _ => f32::from_le_bytes(b.try_into().unwrap()),
            })
            .collect();
        check(values.iter().all(|x| x.is_finite()))?;
        Ok(values)
    }
    fn linear(&self, key: &str, x: &[f32], k: usize, n: usize) -> Result<Vec<f32>> {
        let r = self.tensor(key);
        check(r["shape"] == json!([n, k]) && x.len().is_multiple_of(k))?;
        let mut y = vec![0.; x.len() / k * n];
        if self.0.plan(key).is_some() {
            let p = self.shard(key)?.projection(key)?;
            let signs = r["sign_in"]
                .as_str()
                .map(|s| self.shard(s)?.part(s, "bits").ok_or_else(invalid))
                .transpose()?;
            let mut a = vec![
                Activation128 {
                    q: [0; 128],
                    scale: 0.,
                    sum: 0
                };
                x.len() / 128
            ];
            Activation128::prepare_rows(x, k, signs, &mut a)?;
            p.project(&a, &mut y, Backend::Auto)?;
        } else {
            for j in 0..n {
                let w = self.exact(key, j * k, k)?;
                for (row, out) in x.chunks_exact(k).zip(y.chunks_exact_mut(n)) {
                    out[j] = dot(row, &w);
                }
            }
        }
        check(y.iter().all(|v| v.is_finite()))?;
        Ok(y)
    }
    fn validate(&self, c: &Config, vocab: usize) -> Result<()> {
        let matrix = |name: &str, k, n| -> Result<()> {
            check(self.tensor(name)["shape"] == json!([n, k]))?;
            if self.0.plan(name).is_some() {
                self.shard(name)?.projection(name)?;
            } else {
                self.exact(name, 0, 1)?;
            }
            Ok(())
        };
        matrix("fc.weight", c.d * c.taps.len(), c.d)?;
        matrix("selector_hidden.weight", c.d, c.rank)?;
        for name in ["selector_predecessor.weight", "selector_successor.weight"] {
            matrix(name, c.rank, vocab)?;
            self.exact(name, 0, 1)?;
        }
        for name in ["enc.output_norm.weight", "output_norm.weight"] {
            self.exact(name, 0, c.d)?;
        }
        for l in 0..c.layers {
            for (name, k, n) in [
                ("attn_q", c.d, c.heads * c.head),
                ("attn_k", c.d, c.width()),
                ("attn_v", c.d, c.width()),
                ("attn_output", c.heads * c.head, c.d),
                ("ffn_gate", c.d, c.ff),
                ("ffn_up", c.d, c.ff),
                ("ffn_down", c.ff, c.d),
                ("attn_conv_proj", c.d, 4 * (c.d / c.group)),
                ("ffn_conv_proj", c.d, 4 * (c.d / c.group)),
            ] {
                matrix(&format!("blk.{l}.{name}.weight"), k, n)?;
            }
            for kind in ["attn", "ffn"] {
                self.exact(&format!("blk.{l}.{kind}_norm.weight"), 0, c.d)?;
                self.exact(&format!("blk.{l}.{kind}_conv_base"), 0, 4 * c.d)?;
            }
        }
        Ok(())
    }
}
fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn norm(x: &mut [f32], w: &[f32], eps: f32) {
    for row in x.chunks_exact_mut(w.len()) {
        let s = (dot(row, row) / w.len() as f32 + eps).sqrt().recip();
        for (v, g) in row.iter_mut().zip(w) {
            *v *= s * g;
        }
    }
}
fn rope(c: &Config, x: &mut [f32], heads: usize, pos: usize, w: Option<&[f32]>) {
    for (i, h) in x.chunks_exact_mut(c.head).enumerate() {
        if let Some(w) = w {
            norm(h, w, c.eps);
        }
        let (a, b) = h.split_at_mut(c.head / 2);
        for (j, (x, y)) in a.iter_mut().zip(b).enumerate() {
            let (s, cos) =
                ((pos + i / heads) as f32 * c.theta.powf(-2. * j as f32 / c.head as f32)).sin_cos();
            (*x, *y) = (*x * cos - *y * s, *y * cos + *x * s);
        }
    }
}

pub struct DFlash2 {
    c: Config,
    w: Weights,
    vocab: usize,
    kv: Vec<f32>,
    taps: Vec<f32>,
}
impl DFlash2 {
    pub fn open(path: &Path, ctx: usize, budget: u64) -> Result<Self> {
        let folder = Folder::open(path)?;
        let c = Config::read(&folder)?;
        let charged = folder.manifest()["meta"]["shards"]
            .as_array()
            .ok_or_else(invalid)?
            .iter()
            .try_fold(c.budget(ctx)?, |bytes, s| {
                bytes.checked_add(s["bytes"].as_u64()?)
            })
            .ok_or_else(invalid)?;
        check(charged <= budget)?;
        let vocab = folder.manifest()["tensors"]["selector_successor.weight"]["shape"][0]
            .as_u64()
            .ok_or_else(invalid)?;
        check((1..=524288).contains(&vocab) && (c.mask as u64) < vocab)?;
        let w = Weights(Folder::open_with_options(path, Default::default())?);
        w.validate(&c, vocab as usize)?;
        let mut kv = Vec::new();
        kv.try_reserve_exact(ctx * c.row())
            .map_err(std::io::Error::other)?;
        kv.resize(ctx * c.row(), 0.);
        Ok(Self {
            w,
            c,
            vocab: vocab as usize,
            kv,
            taps: vec![],
        })
    }
    pub fn bind(&self, d: usize, layers: usize, vocab: usize, depth: usize) -> Result<()> {
        check(
            self.c.d == d
                && self.vocab == vocab
                && self.c.taps.iter().all(|&i| i < layers)
                && (1..self.c.block).contains(&depth),
        )
    }
    pub fn row_bytes(&self) -> usize {
        self.c.row() * 4
    }
    pub fn transfer(&mut self, io: &mut Transfer<'_>, n: usize) -> Result<()> {
        io.floats(
            self.kv
                .get_mut(..n.checked_mul(self.c.row()).ok_or_else(invalid)?)
                .ok_or_else(invalid)?,
        )
    }
    pub fn mask(&self) -> u32 {
        self.c.mask
    }
    pub fn wants(&self, l: usize, mixed: bool) -> bool {
        self.c.mixed == mixed && self.c.taps.contains(&l)
    }
    /// Gather raw target features in the training order, independently of the
    /// order in which the target encounters the requested layers.
    pub fn capture(
        &mut self,
        l: usize,
        mixed: bool,
        rows: usize,
        mut read: impl FnMut(usize, usize) -> f32,
    ) -> Result<()> {
        if !self.wants(l, mixed) {
            return Ok(());
        }
        check(rows <= 2048)?;
        let col = self
            .c
            .taps
            .iter()
            .position(|&i| i == l)
            .ok_or_else(invalid)?
            * self.c.d;
        let stride = self.c.taps.len() * self.c.d;
        self.taps.resize(rows * stride, 0.);
        for (i, row) in self.taps.chunks_exact_mut(stride).enumerate() {
            for (j, dst) in row[col..col + self.c.d].iter_mut().enumerate() {
                *dst = read(i, j);
            }
        }
        Ok(())
    }
    fn keys(&self, l: usize, h: &[f32], pos: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let c = &self.c;
        let mut k = self
            .w
            .linear(&format!("blk.{l}.attn_k.weight"), h, c.d, c.width())?;
        let v = self
            .w
            .linear(&format!("blk.{l}.attn_v.weight"), h, c.d, c.width())?;
        let w = self.qk_norm(l, "k")?;
        rope(c, &mut k, c.kv, pos, w.as_deref());
        Ok((k, v))
    }
    fn qk_norm(&self, l: usize, which: &str) -> Result<Option<Vec<f32>>> {
        let name = format!("blk.{l}.attn_{which}_norm.weight");
        self.w
            .0
            .shard_for(&name)
            .map(|_| self.w.exact(&name, 0, self.c.head))
            .transpose()
    }
    pub fn commit(&mut self, pos: usize, rows: usize) -> Result<()> {
        let c = &self.c;
        let stride = c.d * c.taps.len();
        check(
            rows.checked_mul(stride) == Some(self.taps.len())
                && pos
                    .checked_add(rows)
                    .is_some_and(|end| end <= self.kv.len() / c.row()),
        )?;
        let gamma = self.w.exact("enc.output_norm.weight", 0, c.d)?;
        for (i, x) in self.taps.chunks(16 * stride).enumerate() {
            let start = pos + 16 * i;
            let mut h = self.w.linear("fc.weight", x, stride, c.d)?;
            norm(&mut h, &gamma, c.eps);
            for l in 0..c.layers {
                let (k, v) = self.keys(l, &h, start)?;
                for (j, (k, v)) in k
                    .chunks_exact(c.width())
                    .zip(v.chunks_exact(c.width()))
                    .enumerate()
                {
                    let off = (start + j) * c.row() + 2 * l * c.width();
                    let (dst, tail) = self.kv[off..].split_at_mut(c.width());
                    dst.copy_from_slice(k);
                    tail[..c.width()].copy_from_slice(v);
                }
            }
        }
        Ok(())
    }
    fn attention(&self, l: usize, x: &[f32], pos: usize) -> Result<Vec<f32>> {
        let c = &self.c;
        let width = c.head * c.heads;
        let mut q = self
            .w
            .linear(&format!("blk.{l}.attn_q.weight"), x, c.d, width)?;
        let gamma = self.qk_norm(l, "q")?;
        rope(c, &mut q, c.heads, pos, gamma.as_deref());
        let (keys, values) = self.keys(l, x, pos)?;
        let mut y = vec![0.; q.len()];
        let mut scores = Vec::new();
        for (i, (query, out)) in q
            .chunks_exact(c.head)
            .zip(y.chunks_exact_mut(c.head))
            .enumerate()
        {
            let h = i % c.heads / (c.heads / c.kv) * c.head;
            let end = pos
                + if c.causal {
                    i / c.heads + 1
                } else {
                    x.len() / c.d
                };
            let start = (pos + i / c.heads + 1).saturating_sub(c.window);
            let row = |j: usize, values_side: bool| {
                let (buf, offset) = if j < pos {
                    (
                        &self.kv,
                        j * c.row() + (2 * l + usize::from(values_side)) * c.width() + h,
                    )
                } else {
                    (
                        if values_side { &values } else { &keys },
                        (j - pos) * c.width() + h,
                    )
                };
                &buf[offset..offset + c.head]
            };
            scores.clear();
            for j in start..end {
                scores.push(dot(query, row(j, false)) / (c.head as f32).sqrt());
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.;
            for s in &mut scores {
                *s = (*s - max).exp();
                sum += *s;
            }
            for (j, s) in (start..end).zip(&scores) {
                for (a, v) in out.iter_mut().zip(row(j, true)) {
                    *a += s / sum * v;
                }
            }
        }
        self.w
            .linear(&format!("blk.{l}.attn_output.weight"), &y, width, c.d)
    }
    fn layer(&self, l: usize, h: &mut [f32], pos: usize, attention: bool) -> Result<()> {
        let c = &self.c;
        let kind = if attention { "attn" } else { "ffn" };
        let key = |suffix: &str| format!("blk.{l}.{kind}_{suffix}");
        let mut x = h.to_vec();
        norm(&mut x, &self.w.exact(&key("norm.weight"), 0, c.d)?, c.eps);
        let groups = c.d / c.group;
        let coeff = self
            .w
            .linear(&key("conv_proj.weight"), &x, c.d, 4 * groups)?;
        let base = self.w.exact(&key("conv_base"), 0, 4 * c.d)?;
        let conv = |x: &[f32], side: usize| {
            let mut y = vec![0.; x.len()];
            for (i, out) in y.iter_mut().enumerate() {
                let channel = i % c.d;
                for lag in 0..=usize::from(i >= c.d) {
                    let tap = 2 * side + lag;
                    let b = base[tap * c.d + channel];
                    let delta = coeff[(4 * (i / c.d) + tap) * groups + channel / c.group];
                    *out += (b + delta) * x[i - lag * c.d];
                }
            }
            y
        };
        let x = conv(&x, 0);
        let y = if attention {
            self.attention(l, &x, pos)?
        } else {
            let mut gate = self.w.linear(&key("gate.weight"), &x, c.d, c.ff)?;
            let up = self.w.linear(&key("up.weight"), &x, c.d, c.ff)?;
            for (g, u) in gate.iter_mut().zip(up) {
                *g = *g / (1. + (-*g).exp()) * u;
            }
            self.w.linear(&key("down.weight"), &gate, c.ff, c.d)?
        };
        for (r, v) in h.iter_mut().zip(conv(&y, 1)) {
            *r += v;
        }
        Ok(())
    }
    /// Run the masked block with the target's own embedding and LM head.
    /// The selector changes proposals only, never the target's decision.
    pub fn propose(
        &self,
        pos: usize,
        pending: u32,
        k: usize,
        anchor: &[f32],
        mask: &[f32],
        mut logits: impl FnMut(&[f32]) -> Result<Vec<f32>>,
    ) -> Result<Vec<u32>> {
        let c = &self.c;
        check(
            (1..c.block).contains(&k)
                && pos < self.kv.len() / c.row()
                && anchor.len() == c.d
                && mask.len() == c.d
                && (pending as usize) < self.vocab,
        )?;
        let mut h = anchor.to_vec();
        for _ in 0..k {
            h.extend_from_slice(mask);
        }
        for l in 0..c.layers {
            self.layer(l, &mut h, pos, true)?;
            self.layer(l, &mut h, pos, false)?;
        }
        let x = &mut h[c.d..];
        norm(x, &self.w.exact("output_norm.weight", 0, c.d)?, c.eps);
        let g = self.w.linear("selector_hidden.weight", x, c.d, c.rank)?;
        let mut prev = pending as usize;
        let mut ids = Vec::with_capacity(k);
        for (u, gate) in x.chunks_exact(c.d).zip(g.chunks_exact(c.rank)) {
            let scores = logits(u)?;
            check(scores.len() == self.vocab && scores.iter().all(|x| x.is_finite()))?;
            let mut indices: Vec<_> = (0..scores.len()).collect();
            let n = c.top.min(indices.len());
            indices.select_nth_unstable_by(n - 1, |&a, &b| {
                scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
            });
            let mut cond = self
                .w
                .exact("selector_predecessor.weight", prev * c.rank, c.rank)?;
            for (p, g) in cond.iter_mut().zip(gate) {
                *p *= g;
            }
            let mut best = f32::NEG_INFINITY;
            for &id in &indices[..n] {
                let succ = self
                    .w
                    .exact("selector_successor.weight", id * c.rank, c.rank)?;
                let score = scores[id] + dot(&cond, &succ);
                check(score.is_finite())?;
                if score > best || (score == best && id < prev) {
                    best = score;
                    prev = id;
                }
            }
            ids.push(prev as u32);
        }
        Ok(ids)
    }
}
