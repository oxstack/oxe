//! HF text decoder with native mapped dense and MLX affine projections.
pub mod mtp;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[path = "../../metal/src/nax_direct.rs"]
pub mod nax_direct;
use crate::desc::{ExpertGating, FfnKind, LayerKind, ModelDesc};
pub use mtp::MlxMtpHead;
use oxe_safetensors::{affine::Matrix, json, Checkpoint};
use serde_json::Value;
use std::path::Path;
type Result<T> = std::result::Result<T, String>;

fn int(v: &Value, k: &str) -> Result<usize> {
    v[k].as_u64()
        .filter(|n| (1..=1_048_576).contains(n))
        .map(|n| n as usize)
        .ok_or_else(|| format!("invalid {k}"))
}
fn float(v: &Value, k: &str, default: f32) -> Result<f32> {
    if v[k].is_null() {
        return Ok(default);
    }
    v[k].as_f64()
        .map(|x| x as f32)
        .filter(|x| x.is_finite() && *x > 0.)
        .ok_or_else(|| format!("invalid {k}"))
}
pub(crate) const ARCHES: [&str; 8] = [
    "qwen2",
    "qwen3",
    "qwen3_moe",
    "llama",
    "mistral",
    "gemma2",
    "gemma3",
    "gemma3_text",
];
impl ModelDesc {
    pub fn from_hf(v: &Value) -> Result<Self> {
        let arch = v["model_type"].as_str().ok_or("missing model_type")?;
        if !ARCHES.contains(&arch) {
            return Err(format!("unsupported model_type {arch}"));
        }
        let n_layer = int(v, "num_hidden_layers")?;
        let n_head = int(v, "num_attention_heads")?;
        let n_head_kv = if v["num_key_value_heads"].is_null() {
            n_head
        } else {
            int(v, "num_key_value_heads")?
        };
        let n_embd = int(v, "hidden_size")?;
        let head_dim = if v["head_dim"].is_null() {
            if !n_embd.is_multiple_of(n_head) {
                return Err("invalid heads".into());
            }
            n_embd / n_head
        } else {
            int(v, "head_dim")?
        };
        let moe = arch == "qwen3_moe";
        let (n_expert, n_expert_used, ff_exp, ff_dense) = if moe {
            (
                int(v, "num_experts")?,
                int(v, "num_experts_per_tok")?,
                int(v, "moe_intermediate_size")?,
                0,
            )
        } else {
            (0, 0, 0, int(v, "intermediate_size")?)
        };
        if n_layer > 256
            || n_expert > 512
            || n_expert_used > n_expert
            || n_expert_used > 32
            || !n_head.is_multiple_of(n_head_kv)
            || !head_dim.is_multiple_of(2)
            || head_dim * n_head > 65536
            || n_embd > 65536
            || ff_exp.max(ff_dense) > 262144
        {
            return Err("unsupported decoder dimensions".into());
        }
        Ok(Self {
            transformer: None,
            arch: arch.into(),
            n_layer,
            n_embd,
            n_vocab: int(v, "vocab_size")?,
            n_head,
            n_head_kv,
            head_dim,
            n_expert,
            n_expert_used,
            ff_exp,
            ff_dense,
            ff_shexp: 0,
            ssm_conv_kernel: 0,
            ssm_d_state: 0,
            ssm_n_kheads: 0,
            ssm_n_vheads: 0,
            ssm_d_inner: 0,
            rms_eps: float(v, "rms_norm_eps", 1e-6)?,
            n_rot: head_dim,
            rope_freq_base: float(v, "rope_theta", 10000.)?,
            rope_attn_factor: 1.,
            rope_sections: [0; 4],
            is_imrope: false,
            n_ctx_train: int(v, "max_position_embeddings")?,
            layers: vec![LayerKind::Attention; n_layer],
            ffn_layers: vec![if moe { FfnKind::Moe } else { FfnKind::Dense }; n_layer],
            has_qk_norm: arch.starts_with("qwen3") || arch.starts_with("gemma3"),
            has_attn_gate: false,
            attn_gate_separate: false,
            rope_neox: true,
            n_blocks: n_layer,
            num_loops: 1,
            skip_loop_final_norm: false,
            expert_gating: ExpertGating::Softmax,
            expert_weights_norm: v["norm_topk_prob"].as_bool().unwrap_or(true),
            expert_weights_scale: 1.,
            has_shexp_gate: false,
            has_exp_probs_b: false,
        })
    }
}
#[path = "shard.rs"]
mod shard;
use shard::Weights;
pub use shard::{LayerRange, LayerShard};

pub struct Model {
    bucket_experts: bool,
    workers: std::sync::OnceLock<Option<sched::DetachedPool>>,
    #[cfg(any(test, feature = "testkit"))]
    scalar: bool,
    identity: std::sync::Arc<()>,
    weights: Weights,
    pub desc: ModelDesc,
    bits: usize,
    group: usize,
    tied: bool,
    window: usize,
    pattern: usize,
    global_freq: Vec<f32>,
    local_freq: Vec<f32>,
    scale: f32,
    attn_cap: f32,
    cap: f32,
}
struct Kv {
    max_elements: usize,
    keys: Vec<f32>,
    values: Vec<f32>,
}
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod metal;
pub struct Cache {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    gpu: Option<metal::Graph>,
    layers: Vec<Kv>,
    identity: std::sync::Arc<()>,
    capacity: usize,
    pos: usize,
}
impl Cache {
    pub fn uses_metal(&self) -> bool {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            self.gpu.is_some()
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            false
        }
    }
    /// Greedy-only readout avoids copying the vocabulary to the host.
    pub fn metal_argmax(&mut self, token: u32) -> Result<Option<u32>> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(g) = &mut self.gpu {
            let mut id = 0;
            g.run(self.pos, &[token], false, Some(&mut id))?;
            if id as usize >= g.vocab {
                return Err("nonfinite logits".into());
            }
            self.pos += 1;
            return Ok(Some(id));
        }
        let _ = token;
        Ok(None)
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn len(&self) -> usize {
        self.pos
    }
    pub fn is_empty(&self) -> bool {
        self.pos == 0
    }
    pub fn rewind(&mut self, pos: usize) -> Result<()> {
        if pos > self.pos {
            return Err("invalid cache position".into());
        }
        self.pos = pos;
        Ok(())
    }
}
impl Model {
    pub fn open(path: &Path) -> Result<Self> {
        Self::load(path, None)
    }
    fn load(path: &Path, range: Option<LayerRange>) -> Result<Self> {
        let config = json(&path.join("config.json"), 1 << 20)?;
        let v = if config["text_config"].is_object() {
            &config["text_config"]
        } else {
            &config
        };
        if v["mlp_bias"] == true || config["mlp_bias"] == true {
            return Err("unsupported mlp_bias: true".into());
        }
        let desc = ModelDesc::from_hf(v)?;
        let q = config
            .get("quantization")
            .filter(|v| !v.is_null())
            .unwrap_or(&config["quantization_config"]);
        let (bits, group) = if q.is_null() {
            (0, 0)
        } else {
            let bits = int(q, "bits")?;
            let g = int(q, "group_size")?;
            if !matches!(bits, 4 | 8)
                || !matches!(g, 32 | 64 | 128)
                || q.get("mode").is_some_and(|m| m != "affine")
            {
                return Err("unsupported quantization".into());
            }
            (bits, g)
        };
        let global_freq = frequencies(desc.head_dim, desc.rope_freq_base, &v["rope_scaling"])?;
        let local_freq = frequencies(
            desc.head_dim,
            float(v, "rope_local_base_freq", 10000.)?,
            &Value::Null,
        )?;
        let weights = Checkpoint::open(path)?;
        // Projection offsets (.bias) are distinct from MLX quantization parameters (.biases).
        if let Some(name) = weights
            .names()
            .find(|n| n.contains(".mlp.") && n.ends_with(".bias"))
        {
            return Err(format!("unsupported MLP bias tensor {name}"));
        }
        let tied = v["tie_word_embeddings"] == true || weights.get("lm_head.weight").is_none();
        let window = if v["sliding_window"].is_null() || v["use_sliding_window"] == false {
            usize::MAX
        } else {
            int(v, "sliding_window")?
        };
        let pattern = if desc.arch.starts_with("gemma3") {
            if v["sliding_window_pattern"].is_null() {
                6
            } else {
                int(v, "sliding_window_pattern")?
            }
        } else if desc.arch == "gemma2" {
            2
        } else {
            0
        };
        let scale = float(v, "query_pre_attn_scalar", desc.head_dim as f32)?
            .sqrt()
            .recip();
        let mut model = Self {
            bucket_experts: cfg!(all(target_os = "macos", target_arch = "aarch64"))
                && std::env::var("OXE_MLX_EXPERT_BUCKETS").as_deref() == Ok("1"),
            workers: Default::default(),
            #[cfg(any(test, feature = "testkit"))]
            scalar: false,
            identity: std::sync::Arc::new(()),
            weights: Weights::Mapped(weights),
            desc,
            bits,
            group,
            tied,
            window,
            pattern,
            scale,
            local_freq,
            global_freq,
            attn_cap: float(v, "attn_logit_softcapping", 0.)?,
            cap: float(v, "final_logit_softcapping", 0.)?,
        };
        if let Some(r) = range {
            r.validate(model.desc.n_layer)?;
            let head = model.head().to_owned();
            model.weights = model.weights.select(path, r, &head)?;
            model.validate_range(r)?;
        } else {
            model.validate()?;
        }
        Ok(model)
    }
    pub fn bytes(&self) -> u64 {
        self.weights.bytes()
    }
    pub fn kv_bytes(&self) -> usize {
        self.desc.n_layer * self.desc.n_head_kv * self.desc.head_dim * 8
    }
    pub fn default_context(&self) -> usize {
        self.desc
            .n_ctx_train
            .min(16384)
            .min((4usize << 30) / self.kv_bytes())
    }
    /// Validate an admission request without allocating a device graph.
    pub fn validate_context(&self, capacity: usize) -> Result<()> {
        if capacity == 0
            || capacity > self.desc.n_ctx_train
            || capacity > 131072
            || capacity * self.kv_bytes() > 4usize << 30
        {
            return Err("context exceeds training length or 4 GiB KV budget".into());
        }
        Ok(())
    }

    pub fn cache(&self, capacity: usize) -> Result<Cache> {
        self.validate_context(capacity)?;
        self.make_cache(capacity, self.desc.n_layer, true)
    }
    fn make_cache(&self, capacity: usize, count: usize, _allow_gpu: bool) -> Result<Cache> {
        Ok(Cache {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            gpu: if _allow_gpu {
                metal::Graph::select(self, capacity)?
            } else {
                None
            },
            identity: self.identity.clone(),
            layers: (0..count)
                .map(|_| Kv {
                    max_elements: capacity * self.desc.n_head_kv * self.desc.head_dim,
                    keys: vec![],
                    values: vec![],
                })
                .collect(),
            capacity,
            pos: 0,
        })
    }
    #[cfg(any(test, feature = "testkit"))]
    pub fn with_scalar_reference(mut self) -> Self {
        self.scalar = true;
        self
    }

    fn mul(&self, matrix: Matrix<'_>, x: &[f32]) -> Vec<f32> {
        use sched::Team;
        #[cfg(any(test, feature = "testkit"))]
        if self.scalar {
            return matrix.portable(x);
        }
        let (rows, cols) = matrix.dimensions();
        // Avoid waking the team for routers and small projections.
        if rows < 64 || rows.saturating_mul(x.len()) < 256 * 1024 {
            return matrix.mul(x);
        }
        let Some(team) = self.workers.get_or_init(|| {
            let mut cpus = sched::online_allowed_cpus();
            #[cfg(target_os = "macos")]
            cpus.truncate(sched::performance_cpus());
            cpus.truncate(8);
            if cpus.len() < 2 {
                return None;
            }
            sched::DetachedPool::new(&cpus, std::time::Duration::from_micros(100)).ok()
        }) else {
            return matrix.mul(x);
        };
        // Workers publish private row tiles once, without locking the hot loop.
        // Dynamic row tiles balance performance and efficiency cores. There
        // is no cross-worker accumulation, so scheduling cannot affect bits.
        use std::sync::atomic::{AtomicUsize, Ordering};
        let n = (team.nthreads() * 8).min(rows / 16);
        let next = AtomicUsize::new(0);
        let tiles: Vec<std::sync::OnceLock<Vec<f32>>> =
            (0..n).map(|_| Default::default()).collect();
        team.run_job(&|_| loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            let range = i * rows / n..(i + 1) * rows / n;
            tiles[i].get_or_init(|| matrix.mul_rows(x, range));
        });
        let mut out = vec![0.; rows * (x.len() / cols)];
        for (i, tile) in tiles.into_iter().enumerate() {
            let begin = i * rows / n;
            let end = (i + 1) * rows / n;
            let tile = tile.into_inner().unwrap();
            for (dst, src) in out
                .chunks_exact_mut(rows)
                .zip(tile.chunks_exact(end - begin))
            {
                dst[begin..end].copy_from_slice(src);
            }
        }
        out
    }

    fn matrix(&self, name: &str, r: usize, c: usize) -> Result<Matrix<'_>> {
        self.projection(name, r, c, None)
    }
    fn projection(
        &self,
        name: &str,
        r: usize,
        c: usize,
        expert: Option<usize>,
    ) -> Result<Matrix<'_>> {
        let get = |suffix: &str| {
            let mut t = self.weights.get(&format!("{name}.{suffix}"))?;
            if let Some(i) = expert {
                if t.shape.len() != 3 || t.shape[0] != self.desc.n_expert || i >= t.shape[0] {
                    return None;
                }
                let stride = t.data.len() / t.shape[0];
                t.shape = &t.shape[1..];
                t.data = &t.data[i * stride..(i + 1) * stride];
            }
            Some(t)
        };
        let w = get("weight").ok_or_else(|| format!("missing {name}.weight"))?;
        let params = match (get("scales"), get("biases")) {
            (Some(s), Some(b)) => Some((s, b)),
            (None, None) => None,
            _ => return Err(format!("partial affine {name}")),
        };
        Matrix::new(w, params, r, c, self.bits, self.group).map_err(|e| format!("{name}: {e}"))
    }
    fn vector(&self, key: &str, n: usize) -> Result<Vec<f32>> {
        let t = self
            .weights
            .get(key)
            .filter(|t| t.shape == [n] && t.dtype.float())
            .ok_or_else(|| format!("missing or invalid {key}"))?;
        Ok((0..n).map(|i| t.value(i)).collect())
    }
    fn head(&self) -> &str {
        if self.tied {
            "model.embed_tokens"
        } else {
            "lm_head"
        }
    }
    fn gemma(&self) -> bool {
        self.desc.arch.starts_with("gemma")
    }
    fn ff_matrix(&self, m: &str, n: &str, i: usize) -> Result<Matrix<'_>> {
        let d = &self.desc;
        let f = d.ff_dense.max(d.ff_exp);
        let (r, c) = if n == "down" {
            (d.n_embd, f)
        } else {
            (f, d.n_embd)
        };
        if d.n_expert == 0 {
            return self.matrix(&format!("{m}.{n}_proj"), r, c);
        }
        let stacked = format!("{m}.switch_mlp.{n}_proj");
        if self.weights.get(&format!("{stacked}.weight")).is_some() {
            self.projection(&stacked, r, c, Some(i))
        } else {
            self.matrix(&format!("{m}.experts.{i}.{n}_proj"), r, c)
        }
    }
    fn validate(&self) -> Result<()> {
        self.validate_range(LayerRange::new(0, self.desc.n_layer, self.desc.n_layer))
    }
    fn validate_range(&self, range: LayerRange) -> Result<()> {
        let d = &self.desc;
        let h = d.n_embd;
        if range.has_embed {
            self.matrix("model.embed_tokens", d.n_vocab, h)?;
        }
        if range.has_head {
            self.matrix(self.head(), d.n_vocab, h)?;
            self.vector("model.norm.weight", h)?;
        }
        for l in range.start..range.end {
            self.validate_layer(&format!("model.layers.{l}"))?;
        }
        Ok(())
    }
    fn validate_layer(&self, p: &str) -> Result<()> {
        let d = &self.desc;
        let h = d.n_embd;
        let q = d.n_head * d.head_dim;
        let k = d.n_head_kv * d.head_dim;
        for n in [
            "input",
            "post_attention",
            "pre_feedforward",
            "post_feedforward",
        ] {
            if self.gemma() || !n.ends_with("feedforward") {
                self.vector(&format!("{p}.{n}_layernorm.weight"), h)?;
            }
        }
        for (n, r, c) in [("q", q, h), ("k", k, h), ("v", k, h), ("o", h, q)] {
            let a = format!("{p}.self_attn.{n}_proj");
            self.matrix(&a, r, c)?;
            let bias = format!("{a}.bias");
            if self.weights.get(&bias).is_some()
                || p.starts_with("model.") && d.arch == "qwen2" && n != "o"
            {
                self.vector(&bias, r)?;
            }
            if d.has_qk_norm && matches!(n, "q" | "k") {
                self.vector(&format!("{p}.self_attn.{n}_norm.weight"), d.head_dim)?;
            }
        }
        if d.n_expert > 0 {
            self.matrix(&format!("{p}.mlp.gate"), d.n_expert, h)?;
        }
        for i in 0..d.n_expert.max(1) {
            for n in ["gate", "up", "down"] {
                self.ff_matrix(&format!("{p}.mlp"), n, i)?;
            }
        }
        Ok(())
    }
}
fn softmax(v: &mut [f32]) {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for x in &mut *v {
        *x = (*x - max).exp();
        sum += *x;
    }
    for x in v {
        *x /= sum;
    }
}
fn cap(x: f32, c: f32) -> f32 {
    if c > 0. {
        c * (x / c).tanh()
    } else {
        x
    }
}
fn frequencies(dim: usize, base: f32, cfg: &Value) -> Result<Vec<f32>> {
    let half = dim / 2;
    let mut freq: Vec<_> = (0..half)
        .map(|i| base.powf(-(i as f32) / half as f32))
        .collect();
    if cfg.is_null() {
        return Ok(freq);
    }
    let kind = cfg
        .get("rope_type")
        .or_else(|| cfg.get("type"))
        .and_then(Value::as_str);
    let factor = float(cfg, "factor", 1.)?;
    match kind {
        Some("default") => {}
        Some("linear") => freq.iter_mut().for_each(|f| *f /= factor),
        Some("llama3") => {
            let low = float(cfg, "low_freq_factor", 1.)?;
            let high = float(cfg, "high_freq_factor", 4.)?;
            if high <= low {
                return Err("invalid Llama RoPE frequencies".into());
            }
            let original = int(cfg, "original_max_position_embeddings")? as f32;
            for f in &mut freq {
                let cycles = original * *f / std::f32::consts::TAU;
                let t = ((cycles - low) / (high - low)).clamp(0., 1.);
                *f *= t + (1. - t) / factor;
            }
        }
        _ => return Err("unsupported rope_scaling".into()),
    }
    Ok(freq)
}
fn rotate(x: &mut [f32], angles: &[(f32, f32)]) {
    let half = angles.len();
    for (i, &(s, c)) in angles.iter().enumerate() {
        (x[i], x[i + half]) = (x[i] * c - x[i + half] * s, x[i] * s + x[i + half] * c);
    }
}
impl Model {
    fn norm(&self, x: &mut [f32], key: &str, n: usize) -> Result<()> {
        let w = self.vector(&format!("{key}.weight"), n)?;
        for row in x.chunks_exact_mut(n) {
            let inv = (row.iter().map(|v| v * v).sum::<f32>() / n as f32 + self.desc.rms_eps)
                .sqrt()
                .recip();
            for (a, b) in row.iter_mut().zip(&w) {
                *a *= inv * (b + if self.gemma() { 1. } else { 0. });
            }
        }
        Ok(())
    }
    fn ff(&self, m: &str, i: usize, x: &[f32]) -> Result<Vec<f32>> {
        let mut g = self.mul(self.ff_matrix(m, "gate", i)?, x);
        let u = self.mul(self.ff_matrix(m, "up", i)?, x);
        for (a, b) in g.iter_mut().zip(u) {
            let z = *a;
            *a = b * if self.gemma() {
                0.5 * z * (1. + (0.7978846 * (z + 0.044715 * z * z * z)).tanh())
            } else {
                z / (1. + (-z).exp())
            };
        }
        Ok(self.mul(self.ff_matrix(m, "down", i)?, &g))
    }
    fn mlp(&self, m: &str, x: &[f32]) -> Result<Vec<f32>> {
        let d = &self.desc;
        if d.n_expert == 0 {
            return self.ff(m, 0, x);
        }
        let mut y = vec![0.; x.len()];
        let gate = self.matrix(&format!("{m}.gate"), d.n_expert, d.n_embd)?;
        let bucket = self.bucket_experts
            && (4..=16).contains(&(x.len() / d.n_embd))
            && x.len().saturating_mul(d.n_expert_used) <= 1 << 22;
        let mut groups = std::collections::BTreeMap::new();
        for (t, (row, out)) in x
            .chunks_exact(d.n_embd)
            .zip(y.chunks_exact_mut(d.n_embd))
            .enumerate()
        {
            let mut probs = self.mul(gate, row);
            softmax(&mut probs);
            let mut ids: Vec<_> = (0..d.n_expert).collect();
            ids.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
            ids.truncate(d.n_expert_used);
            let sum = if d.expert_weights_norm {
                ids.iter().map(|&i| probs[i]).sum()
            } else {
                1.
            };
            for (rank, i) in ids.into_iter().enumerate() {
                let w = probs[i] / sum;
                if w == 0. {
                    continue;
                }
                if bucket {
                    groups.entry(i).or_insert_with(Vec::new).push((t, rank, w));
                    continue;
                }
                for (a, b) in out.iter_mut().zip(self.ff(m, i, row)?) {
                    *a += w * b;
                }
            }
        }
        if bucket {
            // Scatter by original rank and combine in exactly the router order.
            let mut partials = vec![0.; x.len() * d.n_expert_used];
            let h = d.n_embd;
            for (i, group) in groups {
                let mut input = Vec::with_capacity(group.len() * h);
                for &(t, _, _) in &group {
                    input.extend_from_slice(&x[t * h..(t + 1) * h]);
                }
                let rows = self.ff(m, i, &input)?;
                for ((t, rank, w), row) in group.into_iter().zip(rows.chunks_exact(h)) {
                    let start = (rank * x.len()) + t * h;
                    for (a, b) in partials[start..start + h].iter_mut().zip(row) {
                        *a = w * b;
                    }
                }
            }
            for rank in partials.chunks_exact(x.len()) {
                for (a, b) in y.iter_mut().zip(rank) {
                    *a += b;
                }
            }
        }
        Ok(y)
    }
    fn attention(
        &self,
        prefix: &str,
        l: usize,
        x: &[f32],
        kv: &mut Kv,
        pos: usize,
    ) -> Result<Vec<f32>> {
        let d = &self.desc;
        let h = d.n_embd;
        let dim = d.head_dim;
        let qn = d.n_head * dim;
        let kn = d.n_head_kv * dim;
        let p = format!("{prefix}.self_attn");
        let project = |name: &str, x: &[f32], r, c| -> Result<Vec<f32>> {
            let path = format!("{p}.{name}_proj");
            let mut out = self.mul(self.matrix(&path, r, c)?, x);
            let bias = format!("{path}.bias");
            if self.weights.get(&bias).is_some() {
                let b = self.vector(&bias, r)?;
                for (v, w) in out.iter_mut().zip(b.iter().cycle()) {
                    *v += w;
                }
            }
            Ok(out)
        };
        let mut q = project("q", x, qn, h)?;
        let mut k = project("k", x, kn, h)?;
        let v = project("v", x, kn, h)?;
        if d.has_qk_norm {
            self.norm(&mut q, &format!("{p}.q_norm"), dim)?;
            self.norm(&mut k, &format!("{p}.k_norm"), dim)?;
        }
        let local = self.pattern == 0 || !(l + 1).is_multiple_of(self.pattern);
        let freq = if local && d.arch.starts_with("gemma3") {
            &self.local_freq
        } else {
            &self.global_freq
        };
        let mut angles = Vec::with_capacity(dim / 2);
        for (i, (qr, kr)) in q
            .chunks_exact_mut(qn)
            .zip(k.chunks_exact_mut(kn))
            .enumerate()
        {
            angles.clear();
            angles.extend(freq.iter().map(|f| ((pos + i) as f32 * f).sin_cos()));
            for row in qr.chunks_exact_mut(dim).chain(kr.chunks_exact_mut(dim)) {
                rotate(row, &angles);
            }
        }
        for (buf, new) in [(&mut kv.keys, k), (&mut kv.values, v)] {
            buf.truncate(pos * kn);
            if buf.len() != pos * kn {
                return Err("incompatible KV cache".into());
            }
            if buf.capacity() - buf.len() < new.len() {
                let next = (buf.capacity() * 2)
                    .max(buf.len() + new.len())
                    .min(kv.max_elements);
                buf.try_reserve_exact(next - buf.len())
                    .map_err(|e| e.to_string())?;
            }
            buf.extend(new);
        }
        let mut scores = Vec::new();
        for (i, row) in q.chunks_exact_mut(dim).enumerate() {
            let end = pos + i / d.n_head + 1;
            let start = if local {
                end.saturating_sub(self.window)
            } else {
                0
            };
            let off = (i % d.n_head) / (d.n_head / d.n_head_kv) * dim;
            scores.clear();
            for t in start..end {
                let key = &kv.keys[t * kn + off..][..dim];
                scores.push(cap(
                    row.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * self.scale,
                    self.attn_cap,
                ));
            }
            softmax(&mut scores);
            row.fill(0.);
            for (t, &s) in (start..end).zip(&scores) {
                for (a, b) in row.iter_mut().zip(&kv.values[t * kn + off..][..dim]) {
                    *a += s * b;
                }
            }
        }
        project("o", &q, h, qn)
    }
    fn layer(&self, p: &str, l: usize, x: &mut [f32], kv: &mut Kv, pos: usize) -> Result<()> {
        let h = self.desc.n_embd;
        let mut z = x.to_vec();
        self.norm(&mut z, &format!("{p}.input_layernorm"), h)?;
        let mut a = self.attention(p, l, &z, kv, pos)?;
        if self.gemma() {
            self.norm(&mut a, &format!("{p}.post_attention_layernorm"), h)?;
        }
        for (y, v) in x.iter_mut().zip(a) {
            *y += v;
        }
        z.copy_from_slice(x);
        let name = if self.gemma() {
            "pre_feedforward"
        } else {
            "post_attention"
        };
        self.norm(&mut z, &format!("{p}.{name}_layernorm"), h)?;
        let mut f = self.mlp(&format!("{p}.mlp"), &z)?;
        if self.gemma() {
            self.norm(&mut f, &format!("{p}.post_feedforward_layernorm"), h)?;
        }
        for (y, v) in x.iter_mut().zip(f) {
            *y += v;
        }
        Ok(())
    }
    pub fn forward(&self, cache: &mut Cache, tokens: &[u32]) -> Result<Vec<f32>> {
        self.run(cache, tokens, false)
    }
    /// Return one full-vocabulary row per proposal, including the anchor.
    pub fn verify(&self, cache: &mut Cache, tokens: &[u32]) -> Result<Vec<f32>> {
        if tokens.len() > 16 {
            return Err("too many draft rows".into());
        }
        self.run(cache, tokens, true)
    }
    fn run(&self, cache: &mut Cache, tokens: &[u32], all: bool) -> Result<Vec<f32>> {
        if !std::sync::Arc::ptr_eq(&cache.identity, &self.identity) {
            return Err("foreign checkpoint KV".into());
        }
        let old = cache.pos;
        let result = self.evaluate(cache, tokens, all, None);
        if result.is_err() {
            cache.pos = old;
        }
        result
    }
    fn evaluate(
        &self,
        cache: &mut Cache,
        tokens: &[u32],
        all: bool,
        mut hidden: Option<&mut Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let d = &self.desc;
        let h = d.n_embd;
        if tokens.is_empty()
            || tokens.len() > cache.capacity - cache.pos
            || tokens.iter().any(|&t| t as usize >= d.n_vocab)
            || cache.layers.len() != d.n_layer
        {
            return Err("invalid tokens or context".into());
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if let Some(g) = &mut cache.gpu {
            if hidden.is_some() {
                return Err("resident Metal does not support MTP hidden-state capture".into());
            }
            let out = g.run(cache.pos, tokens, all, None)?;
            cache.pos += tokens.len();
            return Ok(out);
        }
        let mut x = Vec::new();
        for batch in tokens.chunks(16) {
            x = self.embed(batch)?;
            self.layers(cache, 0, &mut x)?;
            if let Some(rows) = hidden.as_mut() {
                rows.extend_from_slice(&x);
            }
            cache.pos += batch.len();
        }
        let offset = if all { 0 } else { x.len() - h };
        let last = &mut x[offset..];
        self.readout(last)
    }
    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let d = &self.desc;
        let emb = self.matrix("model.embed_tokens", d.n_vocab, d.n_embd)?;
        let mut x = Vec::with_capacity(tokens.len() * d.n_embd);
        for &t in tokens {
            x.extend(emb.row(t as usize));
        }
        if self.gemma() {
            for a in &mut x {
                *a *= (d.n_embd as f32).sqrt();
            }
        }
        Ok(x)
    }
    fn layers(&self, cache: &mut Cache, start: usize, x: &mut [f32]) -> Result<()> {
        for (l, kv) in (start..).zip(&mut cache.layers) {
            self.layer(&format!("model.layers.{l}"), l, x, kv, cache.pos)?;
        }
        Ok(())
    }
    fn readout(&self, last: &mut [f32]) -> Result<Vec<f32>> {
        let d = &self.desc;
        let h = d.n_embd;
        self.norm(last, "model.norm", h)?;
        let mut logits = self.mul(self.matrix(self.head(), d.n_vocab, h)?, last);
        for a in &mut logits {
            *a = cap(*a, self.cap);
            if !a.is_finite() {
                return Err("nonfinite logits".into());
            }
        }
        Ok(logits)
    }
}

#[test]
fn rejects_configured_and_undeclared_mlp_bias() {
    let dir = std::env::temp_dir().join(format!("oxe-mlx-bias-{}", std::process::id()));
    crate::testkit::mlx_fixture(&dir, "llama", 4, false);
    let path = dir.join("config.json");
    let mut config = json(&path, 1 << 20).unwrap();
    config["mlp_bias"] = true.into();
    std::fs::write(path, config.to_string()).unwrap();
    assert!(Model::open(&dir).err().unwrap().contains("mlp_bias"));
    crate::testkit::mlx_fixture_with_bias(&dir, "llama", 4, false, true);
    assert!(Model::open(&dir).err().unwrap().contains("gate_proj.bias"));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn parallel_affine_tiles_keep_reference_order() {
    use oxe_safetensors::{affine::mlx_affine_matmul_ref, Dtype, Tensor};
    let dir = std::env::temp_dir().join(format!("oxe-mlx-tiles-{}", std::process::id()));
    crate::testkit::mlx_fixture(&dir, "qwen2", 4, false);
    let model = Model::open(&dir).unwrap();
    // Odd row count exercises the last partial tile in decode and prefill.
    let (rows, cols) = (257, 1024);
    for bits in [4, 8] {
        let packed: Vec<_> = (0..rows * cols * bits / 8)
            .map(|i| (i * 37 + i / 131) as u8)
            .collect();
        let weight = Tensor {
            dtype: Dtype::U32,
            shape: &[rows, cols * bits / 32],
            data: &packed,
        };
        let data = 0x2813u16.to_le_bytes().repeat(rows * cols / 64);
        let param = Tensor {
            dtype: Dtype::F16,
            shape: &[rows, cols / 64],
            data: &data,
        };
        let matrix = Matrix::new(weight, Some((param, param)), rows, cols, bits, 64).unwrap();
        for m in [1, 5, 16] {
            let x: Vec<_> = (0..cols * m).map(|i| (i as f32 * 0.17).sin()).collect();
            let expected = mlx_affine_matmul_ref(&matrix, &x);
            for _ in 0..2 {
                assert_eq!(model.mul(matrix, &x), expected);
            }
        }
    }
    drop(model);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn mlx_bucket_replay() {
    let dir = std::env::temp_dir().join(format!("mlx-buckets-{}", std::process::id()));
    crate::testkit::mlx_fixture(&dir, "qwen3_moe", 4, true);
    let mut model = Model::open(&dir).unwrap();
    for m in [1, 2, 4, 8, 16] {
        let x: Vec<_> = (0..m * 64)
            .map(|i| ((i * 17 % 71) as f32 - 35.) / 31.)
            .collect();
        let mut expected = None;
        for bucket in [false, true, true, false] {
            model.bucket_experts = bucket;
            let start = std::time::Instant::now();
            for _ in 0..8 {
                let y = model.mlp("model.layers.0.mlp", &x).unwrap();
                let reference = expected.get_or_insert_with(|| y.clone());
                assert!(y
                    .iter()
                    .zip(reference)
                    .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            }
            println!(
                "MLX routed M={m} bucket={bucket} us={:.3}",
                start.elapsed().as_secs_f64() * 125000.
            );
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}
