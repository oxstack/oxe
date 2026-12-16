//! CPU MLX shards. The original checkpoint mapping is dropped after selection.
use super::{Cache, Checkpoint, Model, Path, Result};
use oxe_safetensors::{Dtype, Tensor};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerRange {
    pub start: usize,
    pub end: usize,
    pub has_embed: bool,
    pub has_head: bool,
}
impl LayerRange {
    pub fn new(start: usize, end: usize, total: usize) -> Self {
        Self {
            start,
            end,
            has_embed: start == 0,
            has_head: end == total,
        }
    }
    pub(super) fn validate(self, total: usize) -> Result<()> {
        if self.start >= self.end
            || self.end > total
            || self != Self::new(self.start, self.end, total)
        {
            return Err("invalid layer assignment".into());
        }
        Ok(())
    }
}
pub(super) struct OwnedTensor {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}
pub(super) enum Weights {
    Mapped(Checkpoint),
    Local(HashMap<String, OwnedTensor>),
}
impl Weights {
    pub(super) fn names(&self) -> Box<dyn Iterator<Item = &str> + '_> {
        match self {
            Self::Mapped(c) => Box::new(c.names()),
            Self::Local(m) => Box::new(m.keys().map(String::as_str)),
        }
    }
    pub(super) fn get(&self, key: &str) -> Option<Tensor<'_>> {
        match self {
            Self::Mapped(c) => c.get(key),
            Self::Local(m) => m.get(key).map(|t| Tensor {
                dtype: t.dtype,
                shape: &t.shape,
                data: &t.data,
            }),
        }
    }
    pub(super) fn bytes(&self) -> u64 {
        match self {
            Self::Mapped(c) => c.bytes(),
            Self::Local(m) => m.values().map(|t| t.data.len() as u64).sum(),
        }
    }
    pub(super) fn select(mut self, path: &Path, r: LayerRange, head: &str) -> Result<Self> {
        let mut local = HashMap::new();
        let mut remaining = 8u64 << 30;
        let head = format!("{head}.");
        // Checkpoint owns whole-file mappings. Release faulted source pages
        // periodically, even within a large embedding, to avoid a second
        // shard-sized RSS peak. Checkpoint files must remain immutable.
        const WINDOW: usize = 64 << 20;
        let mut copied = 0;
        let mut names: Vec<_> = self.names().map(str::to_owned).collect();
        names.sort_unstable();
        for name in names {
            let layer = name
                .strip_prefix("model.layers.")
                .and_then(|n| n.split_once('.'))
                .and_then(|(i, _)| i.parse::<usize>().ok());
            if layer.is_some_and(|i| (r.start..r.end).contains(&i))
                || (r.has_embed && name.starts_with("model.embed_tokens."))
                || (r.has_head && (name == "model.norm.weight" || name.starts_with(&head)))
            {
                let t = self.get(&name).ok_or("missing tensor")?;
                let len = t.data.len();
                remaining = remaining
                    .checked_sub(len as u64)
                    .ok_or("shard exceeds 8 GiB")?;
                let mut tensor = OwnedTensor {
                    dtype: t.dtype,
                    shape: t.shape.to_vec(),
                    data: Vec::new(),
                };
                tensor
                    .data
                    .try_reserve_exact(len)
                    .map_err(|e| e.to_string())?;
                while tensor.data.len() < len {
                    if copied == WINDOW {
                        self = Self::Mapped(Checkpoint::open(path)?);
                        copied = 0;
                    }
                    let src = self
                        .get(&name)
                        .filter(|src| {
                            src.shape == tensor.shape
                                && src.dtype == tensor.dtype
                                && src.data.len() == len
                        })
                        .ok_or("checkpoint changed during shard load")?;
                    let start = tensor.data.len();
                    let n = (len - start).min(WINDOW - copied);
                    tensor.data.extend_from_slice(&src.data[start..start + n]);
                    copied += n;
                }
                local.insert(name, tensor);
            }
        }
        Ok(Self::Local(local))
    }
}

pub struct LayerShard {
    model: Model,
    range: LayerRange,
    cache: Cache,
}
impl LayerShard {
    pub fn open(path: &Path, range: LayerRange, context: usize) -> Result<Self> {
        let model = Model::load(path, Some(range))?;
        let count = range.end - range.start;
        let per_token = model.kv_bytes() / model.desc.n_layer * count;
        if context == 0
            || context > model.desc.n_ctx_train.min(131072)
            || context > (4usize << 30) / per_token
        {
            return Err("invalid shard context".into());
        }
        let cache = model.make_cache(context, count, false)?;
        Ok(Self {
            model,
            range,
            cache,
        })
    }
    pub fn range(&self) -> LayerRange {
        self.range
    }
    pub fn width(&self) -> usize {
        self.model.desc.n_embd
    }
    pub fn vocab(&self) -> usize {
        self.model.desc.n_vocab
    }
    pub fn total(&self) -> usize {
        self.model.desc.n_layer
    }
    pub fn weight_bytes(&self) -> u64 {
        self.model.bytes()
    }
    pub fn layer_bytes(&self) -> usize {
        let w = &self.model.weights;
        w.names()
            .filter(|k| k.starts_with("model.layers."))
            .map(|k| w.get(k).unwrap().data.len())
            .sum()
    }
    pub fn kv_allocated(&self) -> usize {
        self.cache
            .layers
            .iter()
            .map(|l| (l.keys.capacity() + l.values.capacity()) * 4)
            .sum()
    }
    pub fn kv_per_token(&self) -> usize {
        self.model.kv_bytes() / self.total() * self.cache.layers.len()
    }
    pub fn pos(&self) -> usize {
        self.cache.len()
    }
    pub fn rewind(&mut self, pos: usize) -> Result<()> {
        self.cache.rewind(pos)
    }
    pub fn tokens(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        if !self.range.has_embed
            || !(1..=16).contains(&ids.len())
            || ids.iter().any(|&i| i as usize >= self.vocab())
        {
            return Err("invalid shard tokens".into());
        }
        self.execute(self.model.embed(ids)?)
    }
    pub fn hidden(&mut self, x: Vec<f32>) -> Result<Vec<f32>> {
        if self.range.has_embed
            || !x.len().is_multiple_of(self.width())
            || !x.iter().all(|v| v.is_finite())
        {
            return Err("invalid hidden input".into());
        }
        self.execute(x)
    }
    fn execute(&mut self, mut x: Vec<f32>) -> Result<Vec<f32>> {
        let rows = x.len() / self.width();
        if !(1..=16).contains(&rows) || rows > self.cache.capacity() - self.pos() {
            return Err("invalid shard batch".into());
        }
        self.model
            .layers(&mut self.cache, self.range.start, &mut x)?;
        if self.range.has_head {
            x = self.model.readout(&mut x)?;
        }
        self.cache.pos += rows;
        Ok(x)
    }
}

impl LayerShard {
    /// Stable, ordered view for authenticating only the assigned tensors.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, Tensor<'_>)> {
        let w = &self.model.weights;
        let mut keys: Vec<_> = w.names().collect();
        keys.sort_unstable();
        keys.into_iter().map(|k| (k, w.get(k).unwrap()))
    }
}

impl LayerRange {
    /// GGUF assignments name physical blocks. A loop reuses their weights but
    /// needs independent KV and a separate phase schedule for each visit.
    pub(crate) fn gguf_plan(self, plan: &mut crate::plan::Plan) -> Result<Vec<usize>> {
        let d = &mut plan.desc;
        self.validate(d.n_blocks)?;
        if self.has_embed && self.has_head {
            let mut ids = plan.tensors();
            ids.sort_unstable();
            ids.dedup();
            return Ok(ids);
        }
        let selected: Vec<_> = (0..d.n_layer)
            .filter(|&l| (self.start..self.end).contains(&d.phys_block(l)))
            .collect();
        fn select<T: Clone>(v: &mut Vec<T>, selected: &[usize]) {
            *v = selected.iter().map(|&i| v[i].clone()).collect();
        }
        select(&mut plan.layers, &selected);
        select(&mut plan.biases, &selected);
        select(&mut plan.residual_norms, &selected);
        select(&mut d.layers, &selected);
        select(&mut d.ffn_layers, &selected);
        if let Some(t) = &mut d.transformer {
            select(&mut t.local_layers, &selected);
        }
        d.n_blocks = self.end - self.start;
        d.n_layer = selected.len();
        plan.phases = crate::plan::Plan::build_phases(d, plan.nthreads);
        let mut ids = plan.tensors();
        ids.retain(|&id| {
            (self.has_embed || id != plan.embd)
                && (self.has_head || (id != plan.output && id != plan.out_norm))
        });
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }
}
