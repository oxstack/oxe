//! Native 100% lossless DFlash / DSpark speculative decoding (`general.architecture = "dflash"`),
//! targeting OpenBMB's `MiniCPM5-15B-A2.5B-DSpark.gguf` (and compatible DFlash/DSpark drafts).
//!
//! Verified exact equations (matching Hugging Face `openbmb/MiniCPM5-15B-A2.5B-DSpark` and
//! upstream `llama.cpp` `src/models/dflash.cpp` + `src/models/dspark.cpp`):
//!
//! 1. **Target hidden-state taps**:
//!    GGUF `dflash.target_layers` uses 1-based `t_layer_inp` indices (matching `llama.cpp`'s
//!    `res->t_layer_inp[il] = inpL` before layer `il`), so `lid >= 1` taps the post-layer residual
//!    `x2` (`l_out`) of 0-based target layer `lid - 1` (e.g. `[2, 8, 14, 20, 26]` -> target layers
//!    `[1, 7, 13, 19, 25]`, matching HF `config.json` `target_layer_ids`).
//!
//! 2. **Incremental context KV injection**:
//!    - `inp_g = rms_norm(fc.weight @ concat(x2[target_layers]), enc.output_norm.weight, eps)`
//!    - For each draft layer `l = 0..n_layer`:
//!      `inp_g` feeds directly into `blk.l.attn_k` / `blk.l.attn_v` (NO `blk.l.attn_norm`):
//!      `K_ctx = rope_neox(rms_norm(wk @ inp_g, attn_k_norm), pos)`
//!      `V_ctx = wv @ inp_g`
//!      stored as FP16 in the draft KV cache at position `pos`.
//!
//! 3. **Single-pass bidirectional block forward (`B = block_size = 7`)**:
//!    - Input tokens `[x_anchor, mask, ..., mask]` embedded via the target's `token_embd`, at
//!      positions `p .. p + B - 1` where `p = kv_len` is the context length already injected.
//!    - Each draft layer applies `attn_norm`, projects Q/K/V, applies `attn_q_norm`/`attn_k_norm`
//!      and NeoX RoPE at `p .. p + B - 1`, then performs **non-causal (bidirectional)** attention
//!      over `[K_ctx(0..p-1) ; K_blk(p..p+B-1)]` with `scale = 1 / sqrt(head_dim)`, followed by
//!      `attn_output` residual and SwiGLU FFN (`ffn_norm`, `silu(gate) * up`, `down`) residual.
//!    - Final norm: `U = rms_norm(H, output_norm.weight, eps)` (post-norm `res->t_embd`).
//!    - Base logits: `L_base = lm_head @ U` (shared from target `output.weight` or optional hot
//!      vocab slice).
//!
//! 4. **Sequential Markov + Confidence head (`k = i_draft_beg .. B`, `i_draft_beg = 0` when
//!    `sample_from_anchor = true`)**:
//!    - `prev` starts at `x_anchor`.
//!    - `w1 = markov_w1[prev]` (`[rank]`, BF16).
//!    - Confidence (optional): `conf[k] = sigmoid(dot(conf_proj.w, [U[k]; w1]) + conf_proj.b)`.
//!      If `conf[k]` fails the configured threshold, drafting truncates early before slot `k`.
//!    - Exact argmax: `draft[k] = argmax_v (L_base[k, v] + dot(markov_w2[v], w1))` computed via
//!      **100% exact Cauchy-Schwarz branch-and-bound** using precomputed `||markov_w2[v]||_2`,
//!      cutting `markov_w2` memory traffic by >50x with zero approximation error.
//!
//! 5. **100% lossless verification**:
//!    Verify `[x_anchor, d_0, ..., d_{k-1}]` through `Engine::verify`, commit the longest exact
//!    prefix `a + 1` tokens, and push the `a + 1` committed tapped target hidden states into the
//!    DSpark KV cache. Greedy output is bit-identical to plain `Engine::step()`.

use crate::desc::qtype;
use crate::engine::{Engine, MAX_LANES};
use crate::weights::{Layout, WeightRef};
use gguf::{GgmlType, Gguf, TensorInfo, Value};
use kernels_sys::{ActType, QType};
use sched::{Ctx, Team};
use std::path::Path;
use std::time::Instant;

/// Quantization format for DSpark dense backbone matrices (`fc` + 5 layers).
/// Selected via `OXE_DSPARK_QUANT=q8_0|q4_k|bf16` (default `q8_0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DsparkQuant {
    Q8_0,
    Q4K,
    Bf16,
}

impl DsparkQuant {
    pub fn from_env() -> Self {
        match std::env::var("OXE_DSPARK_QUANT")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "q4_k" | "q4k" => DsparkQuant::Q4K,
            "bf16" | "f32" => DsparkQuant::Bf16,
            _ => DsparkQuant::Q8_0,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            DsparkQuant::Q8_0 => "q8_0",
            DsparkQuant::Q4K => "q4_k",
            DsparkQuant::Bf16 => "bf16",
        }
    }
}

/// Confidence truncation policy (`OXE_DSPARK_CONF_MODE=per_tok|survival`, default `per_tok`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfMode {
    /// Truncate before slot `i` when `conf[i] < thresh` (matches llama.cpp `--spec-draft-p-min`).
    PerToken,
    /// Truncate before slot `i` when cumulative survival `prod_{j<=i} conf[j] < thresh`.
    Survival,
}

impl ConfMode {
    pub fn from_env() -> Self {
        match std::env::var("OXE_DSPARK_CONF_MODE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "survival" | "cum" | "cumulative" => ConfMode::Survival,
            _ => ConfMode::PerToken,
        }
    }
}

/// Default confidence truncation threshold (`OXE_DSPARK_CONF_THRESH`, default `0.65`; `0` disables).
/// Empirically tuned on MiniCPM5-15B-A2.5B-DSpark: trims low-confidence tail slots from 7.0 -> ~4.1
/// while retaining ~2.94/3.00 accepted tokens/step, cutting verify MoE expert reads by ~35%.
pub fn default_conf_thresh() -> f32 {
    std::env::var("OXE_DSPARK_CONF_THRESH")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .map(|v| v.clamp(0.0, 1.0))
        .unwrap_or(0.65)
}

/// Returns `true` if `path` is a GGUF file with `general.architecture == "dflash"`.
pub fn is_dflash_gguf(path: &Path) -> bool {
    let Ok(g) = Gguf::open(path) else {
        return false;
    };
    g.header.get("general.architecture").and_then(Value::as_str) == Some("dflash")
}

/// Metadata parsed from a DFlash / DSpark GGUF file.
#[derive(Clone, Debug)]
pub struct DsparkConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ctx_train: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub block_size: usize,
    /// 1-based `t_layer_inp` ids from `dflash.target_layers` (e.g. `[2, 8, 14, 20, 26]`).
    pub target_layers_raw: Vec<usize>,
    /// 0-based post-layer residual (`x2`) indices to tap on target (e.g. `[1, 7, 13, 19, 25]`).
    pub tap_layers: Vec<usize>,
    pub sample_from_anchor: bool,
    pub has_confidence_head: bool,
    pub mask_token_id: u32,
    pub markov_rank: usize,
    pub n_vocab: usize,
}

impl DsparkConfig {
    pub fn max_draft_tokens(&self) -> usize {
        if self.sample_from_anchor {
            self.block_size
        } else {
            self.block_size.saturating_sub(1)
        }
    }
}

/// Dense matrix weight stored either as repacked `Q8_0_4x8` / `Q4_K_8x8` or raw row-major BF16.
enum DsparkWeight {
    Packed {
        ty: QType,
        data: Box<[u8]>,
        k: usize,
        rows: usize,
    },
    Bf16 {
        data: Box<[u16]>,
        k: usize,
        rows: usize,
    },
}

impl DsparkWeight {
    fn rows(&self) -> usize {
        match self {
            DsparkWeight::Packed { rows, .. } | DsparkWeight::Bf16 { rows, .. } => *rows,
        }
    }

    fn k(&self) -> usize {
        match self {
            DsparkWeight::Packed { k, .. } | DsparkWeight::Bf16 { k, .. } => *k,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            DsparkWeight::Packed { data, .. } => data.len(),
            DsparkWeight::Bf16 { data, .. } => data.len() * 2,
        }
    }
}

struct DsparkLayer {
    attn_norm: Box<[f32]>,
    attn_q: DsparkWeight,
    attn_k: DsparkWeight,
    attn_v: DsparkWeight,
    attn_q_norm: Option<Box<[f32]>>,
    attn_k_norm: Option<Box<[f32]>>,
    attn_out: DsparkWeight,
    ffn_norm: Box<[f32]>,
    ffn_gate: DsparkWeight,
    ffn_up: DsparkWeight,
    ffn_down: DsparkWeight,
}

/// Optional hot-vocabulary subset of target `output.weight` and `markov_w2`.
struct DraftVocabHead {
    ids: Vec<u32>,
    lm_head_w: WeightRef,
    _lm_head_buf: Box<[u8]>,
    /// Gathered BF16 rows of `markov_w2` corresponding to `ids` (`[ids.len(), rank]`).
    markov_w2: Box<[u16]>,
    /// Precomputed L2 norms of `markov_w2` rows (`[ids.len()]`).
    markov_w2_norms: Box<[f32]>,
}

// SAFETY: `_lm_head_buf` owns the memory backing `lm_head_w.ptr`, and neither is mutated after load.
unsafe impl Send for DraftVocabHead {}
unsafe impl Sync for DraftVocabHead {}

/// Incremental FP16 context KV cache for the DSpark drafter.
/// Layout:
/// - `k[layer][kvh][pos * head_dim + d]`
/// - `vt[layer][kvh][d * v_stride + pos]` (transposed for fast tiled `V^T P` matmul)
struct DraftKvCache {
    n_head_kv: usize,
    head_dim: usize,
    n_ctx: usize,
    v_stride: usize,
    len: usize,
    k: Vec<u16>,
    vt: Vec<u16>,
}

impl DraftKvCache {
    fn new(n_layer: usize, n_head_kv: usize, head_dim: usize, n_ctx: usize) -> Self {
        let v_stride = (n_ctx + 8 + 7) & !7;
        let k_len = n_layer * n_head_kv * n_ctx * head_dim;
        let v_len = n_layer * n_head_kv * head_dim * v_stride;
        Self {
            n_head_kv,
            head_dim,
            n_ctx,
            v_stride,
            len: 0,
            k: vec![0u16; k_len],
            vt: vec![0u16; v_len],
        }
    }

    #[inline]
    fn k_head_off(&self, l: usize, kvh: usize) -> usize {
        (l * self.n_head_kv + kvh) * self.n_ctx * self.head_dim
    }

    #[inline]
    fn v_head_off(&self, l: usize, kvh: usize) -> usize {
        (l * self.n_head_kv + kvh) * self.head_dim * self.v_stride
    }

    fn write_k(&mut self, l: usize, kvh: usize, pos: usize, k_f32: &[f32]) {
        let off = self.k_head_off(l, kvh) + pos * self.head_dim;
        f32_to_f16_slice(k_f32, &mut self.k[off..off + self.head_dim]);
    }

    fn write_v(&mut self, l: usize, kvh: usize, pos: usize, v_f32: &[f32], tmp16: &mut [u16]) {
        f32_to_f16_slice(v_f32, &mut tmp16[..self.head_dim]);
        let base = self.v_head_off(l, kvh);
        for d in 0..self.head_dim {
            self.vt[base + d * self.v_stride + pos] = tmp16[d];
        }
    }

    fn k_slice(&self, l: usize, kvh: usize) -> &[u16] {
        let off = self.k_head_off(l, kvh);
        &self.k[off..off + self.n_ctx * self.head_dim]
    }

    fn vt_slice(&self, l: usize, kvh: usize) -> &[u16] {
        let off = self.v_head_off(l, kvh);
        &self.vt[off..off + self.head_dim * self.v_stride]
    }

    fn bytes(&self) -> usize {
        (self.k.len() + self.vt.len()) * 2
    }
}

/// Reusable scratch buffers for `DsparkModel` to avoid per-step heap allocations.
struct DraftScratch {
    // Block forward buffers (`B <= MAX_LANES`)
    h: Vec<f32>,
    norm: Vec<f32>,
    q: Vec<f32>,
    k_blk: Vec<f32>,
    v_blk: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    swiglu: Vec<f32>,
    u_norm: Vec<f32>,
    logits: Vec<f32>,
    rope_cache: Vec<f32>,
    // Injection chunk buffers
    inj_fc: Vec<f32>,
    inj_g: Vec<f32>,
    inj_k: Vec<f32>,
    inj_v: Vec<f32>,
    // Markov & confidence scratch
    w1_f32: Vec<f32>,
    conf_feat: Vec<f32>,
}

impl DraftScratch {
    fn new(cfg: &DsparkConfig, vocab_rows: usize) -> Self {
        let b = cfg.block_size.max(1);
        let de = cfg.n_embd;
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let ff = cfg.n_ff;
        Self {
            h: vec![0.0; b * de],
            norm: vec![0.0; b * de],
            q: vec![0.0; b * q_dim],
            k_blk: vec![0.0; b * kv_dim],
            v_blk: vec![0.0; b * kv_dim],
            attn_out: vec![0.0; b * q_dim],
            proj_out: vec![0.0; b * de],
            gate: vec![0.0; b * ff],
            up: vec![0.0; b * ff],
            swiglu: vec![0.0; b * ff],
            u_norm: vec![0.0; b * de],
            logits: vec![0.0; b * vocab_rows],
            rope_cache: vec![0.0; b * cfg.head_dim],
            inj_fc: Vec::new(),
            inj_g: Vec::new(),
            inj_k: Vec::new(),
            inj_v: Vec::new(),
            w1_f32: vec![0.0; cfg.markov_rank],
            conf_feat: vec![0.0; de + cfg.markov_rank],
        }
    }
}

/// Native DSpark parallel block-diffusion drafter with incremental context KV cache,
/// exact Cauchy-Schwarz Markov argmax, and confidence head.
pub struct DsparkModel {
    pub cfg: DsparkConfig,
    pub quant: DsparkQuant,
    fc: DsparkWeight,
    enc_output_norm: Box<[f32]>,
    layers: Vec<DsparkLayer>,
    output_norm: Box<[f32]>,
    /// `[n_vocab, rank]` BF16
    markov_w1: Box<[u16]>,
    /// `[n_vocab, rank]` BF16
    markov_w2: Box<[u16]>,
    /// Precomputed L2 row norms `||markov_w2[v]||_2` (`[n_vocab]`, 522 KB for 130,560 vocab)
    markov_w2_norms: Box<[f32]>,
    /// Optional confidence head (`[n_embd + rank]` F32 weight + scalar F32 bias)
    conf_proj_w: Option<Box<[f32]>>,
    conf_proj_b: f32,
    /// Optional hot-vocabulary draft head
    draft_head: Option<DraftVocabHead>,
    kv: DraftKvCache,
    scratch: DraftScratch,
    /// Exact branch-and-bound counters (for diagnostics)
    pub bb_rows_eval: u64,
    pub bb_rows_total: u64,
}

impl DsparkModel {
    /// Load a DFlash/DSpark GGUF file, quantizing & repacking the dense backbone in parallel
    /// according to `quant` (default `OXE_DSPARK_QUANT` = `Q8_0_4x8`).
    pub fn load(
        path: &Path,
        target_n_layer: usize,
        target_n_embd: usize,
        target_n_vocab: usize,
        n_ctx: usize,
        load_threads: usize,
    ) -> Result<Self, String> {
        Self::load_with_quant(
            path,
            target_n_layer,
            target_n_embd,
            target_n_vocab,
            n_ctx,
            load_threads,
            DsparkQuant::from_env(),
        )
    }

    pub fn load_with_quant(
        path: &Path,
        target_n_layer: usize,
        target_n_embd: usize,
        target_n_vocab: usize,
        n_ctx: usize,
        load_threads: usize,
        quant: DsparkQuant,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let g = Gguf::open(path).map_err(|e| format!("open dspark {}: {e}", path.display()))?;
        let h = &g.header;
        let arch = h.get("general.architecture").and_then(Value::as_str);
        if arch != Some("dflash") {
            return Err(format!(
                "{}: expected general.architecture = \"dflash\", got {:?}",
                path.display(),
                arch
            ));
        }

        let u_req = |k: &str| -> Result<usize, String> {
            h.get(k)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| format!("dflash GGUF missing integer key {k}"))
        };
        let f_req = |k: &str| -> Result<f32, String> {
            h.get(k)
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .ok_or_else(|| format!("dflash GGUF missing float key {k}"))
        };

        let n_layer = u_req("dflash.block_count")?;
        let n_embd = u_req("dflash.embedding_length")?;
        let n_ff = u_req("dflash.feed_forward_length")?;
        let n_head = u_req("dflash.attention.head_count")?;
        let n_head_kv = u_req("dflash.attention.head_count_kv")?;
        let head_dim = h
            .get("dflash.attention.key_length")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(n_embd / n_head);
        let n_ctx_train = h
            .get("dflash.context_length")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(n_ctx);
        let rms_eps = f_req("dflash.attention.layer_norm_rms_epsilon")?;
        let rope_freq_base = h
            .get("dflash.rope.freq_base")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .unwrap_or(1_000_000.0);
        let block_size = h
            .get("dflash.block_size")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(7);
        let sample_from_anchor = h
            .get("dflash.sample_from_anchor")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let mask_token_id = h
            .get("tokenizer.ggml.mask_token_id")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .ok_or("dflash GGUF missing tokenizer.ggml.mask_token_id")?;

        // Parse dflash.target_layers (1-based t_layer_inp ids -> 0-based post-layer residual indices).
        let target_layers_raw: Vec<usize> = match h.get("dflash.target_layers") {
            Some(Value::Array(items)) if !items.is_empty() => items
                .iter()
                .map(|v| {
                    v.as_u64()
                        .map(|x| x as usize)
                        .ok_or_else(|| "dflash.target_layers contains non-integer".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err("dflash GGUF missing non-empty dflash.target_layers".into()),
        };
        let mut tap_layers = Vec::with_capacity(target_layers_raw.len());
        for &lid in &target_layers_raw {
            if lid == 0 || lid > target_n_layer {
                return Err(format!(
                    "dflash.target_layers entry {lid} out of supported range 1..={target_n_layer}"
                ));
            }
            tap_layers.push(lid - 1);
        }

        if n_embd != target_n_embd {
            return Err(format!(
                "dflash embedding_length {n_embd} != target n_embd {target_n_embd}"
            ));
        }
        if n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 {
            return Err(format!(
                "dflash invalid head_count={n_head} head_count_kv={n_head_kv}"
            ));
        }
        if block_size == 0 || block_size > MAX_LANES {
            return Err(format!(
                "dflash block_size {block_size} outside 1..={MAX_LANES}"
            ));
        }

        let tensor = |name: &str| -> Result<&TensorInfo, String> {
            h.tensor(name)
                .ok_or_else(|| format!("dflash GGUF missing tensor {name}"))
        };

        let fc_ti = tensor("fc.weight")?;
        let expect_fc_k = tap_layers.len() * target_n_embd;
        if fc_ti.shape != vec![expect_fc_k as u64, n_embd as u64] {
            return Err(format!(
                "fc.weight shape {:?}, expected [{expect_fc_k}, {n_embd}]",
                fc_ti.shape
            ));
        }

        let w1_ti = tensor("markov_w1.weight")?;
        let w2_ti = tensor("markov_w2.weight")?;
        if w1_ti.shape.len() != 2 || w2_ti.shape.len() != 2 || w1_ti.shape != w2_ti.shape {
            return Err(format!(
                "markov_w1/w2 shape mismatch: {:?} vs {:?}",
                w1_ti.shape, w2_ti.shape
            ));
        }
        let markov_rank = w1_ti.shape[0] as usize;
        let n_vocab = w1_ti.shape[1] as usize;
        if n_vocab != target_n_vocab {
            return Err(format!(
                "dflash markov vocab {n_vocab} != target n_vocab {target_n_vocab}"
            ));
        }

        let conf_w_ti = h.tensor("conf_proj.weight");
        let conf_b_ti = h.tensor("conf_proj.bias");
        let has_confidence_head = conf_w_ti.is_some()
            && h.get("dflash.has_confidence_head")
                .and_then(Value::as_bool)
                .unwrap_or(true);

        let cfg = DsparkConfig {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            n_ctx_train,
            rms_eps,
            rope_freq_base,
            block_size,
            target_layers_raw,
            tap_layers,
            sample_from_anchor,
            has_confidence_head,
            mask_token_id,
            markov_rank,
            n_vocab,
        };

        // Collect all dense backbone tensor names for parallel quantization & repack.
        let mut dense_names = Vec::with_capacity(1 + n_layer * 7);
        dense_names.push("fc.weight".to_string());
        for l in 0..n_layer {
            for suf in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                dense_names.push(format!("blk.{l}.{suf}"));
            }
        }
        let dense_tis: Vec<&TensorInfo> = dense_names
            .iter()
            .map(|name| tensor(name))
            .collect::<Result<Vec<_>, _>>()?;

        // Quantize & repack dense backbone matrices in parallel across `load_threads`.
        let nth = load_threads.clamp(1, dense_tis.len().max(1));
        let mut dense_out: Vec<Option<Result<DsparkWeight, String>>> =
            (0..dense_tis.len()).map(|_| None).collect();
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            let out_ptr = dense_out.as_mut_ptr() as usize;
            for _ in 0..nth {
                let g_ref = &g;
                let tis = &dense_tis;
                let ctr = &next_idx;
                s.spawn(move || loop {
                    let i = ctr.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= tis.len() {
                        break;
                    }
                    let res = load_dense_weight(g_ref, tis[i], quant);
                    // SAFETY: each index `i` is claimed by at most one thread via `fetch_add`.
                    unsafe {
                        *(out_ptr as *mut Option<Result<DsparkWeight, String>>).add(i) = Some(res);
                    }
                });
            }
        });
        let mut dense_iter = dense_out
            .into_iter()
            .map(|o| o.expect("dense task missing"))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter();

        let fc = dense_iter.next().unwrap();
        let enc_output_norm = load_f32_vec(&g, tensor("enc.output_norm.weight")?)?;
        let output_norm = load_f32_vec(&g, tensor("output_norm.weight")?)?;

        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let attn_norm = load_f32_vec(&g, tensor(&format!("blk.{l}.attn_norm.weight"))?)?;
            let ffn_norm = load_f32_vec(&g, tensor(&format!("blk.{l}.ffn_norm.weight"))?)?;
            let attn_q_norm = h
                .tensor(&format!("blk.{l}.attn_q_norm.weight"))
                .map(|ti| load_f32_vec(&g, ti))
                .transpose()?;
            let attn_k_norm = h
                .tensor(&format!("blk.{l}.attn_k_norm.weight"))
                .map(|ti| load_f32_vec(&g, ti))
                .transpose()?;
            let attn_q = dense_iter.next().unwrap();
            let attn_k = dense_iter.next().unwrap();
            let attn_v = dense_iter.next().unwrap();
            let attn_out = dense_iter.next().unwrap();
            let ffn_gate = dense_iter.next().unwrap();
            let ffn_up = dense_iter.next().unwrap();
            let ffn_down = dense_iter.next().unwrap();
            layers.push(DsparkLayer {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_q_norm,
                attn_k_norm,
                attn_out,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        // Markov head weights (BF16) + precomputed L2 row norms of markov_w2 (parallelized).
        let markov_w1 = load_bf16_matrix(&g, w1_ti)?;
        let markov_w2 = load_bf16_matrix(&g, w2_ti)?;
        let markov_w2_norms = compute_bf16_row_norms(&markov_w2, n_vocab, markov_rank, nth);

        // Optional confidence head (F32).
        let (conf_proj_w, conf_proj_b) = if has_confidence_head {
            let w_ti = conf_w_ti.unwrap();
            let w = load_f32_vec(&g, w_ti)?;
            if w.len() != n_embd + markov_rank {
                return Err(format!(
                    "conf_proj.weight len {}, expected {}",
                    w.len(),
                    n_embd + markov_rank
                ));
            }
            let b = match conf_b_ti {
                Some(ti) => {
                    let bv = load_f32_vec(&g, ti)?;
                    *bv.first().unwrap_or(&0.0)
                }
                None => 0.0,
            };
            (Some(w), b)
        } else {
            (None, 0.0)
        };

        let kv = DraftKvCache::new(n_layer, n_head_kv, head_dim, n_ctx);
        let scratch = DraftScratch::new(&cfg, n_vocab);

        let mut model = Self {
            cfg,
            quant,
            fc,
            enc_output_norm,
            layers,
            output_norm,
            markov_w1,
            markov_w2,
            markov_w2_norms,
            conf_proj_w,
            conf_proj_b,
            draft_head: None,
            kv,
            scratch,
            bb_rows_eval: 0,
            bb_rows_total: 0,
        };

        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if std::env::var_os("OXE_DSPARK_LOG").is_some() {
            eprintln!(
                "oxe dspark: loaded {} ({} layers, block={}, taps={:?}, quant={}, weights={:.1} MiB, kv={:.1} MiB) in {:.1} ms",
                path.display(),
                model.cfg.n_layer,
                model.cfg.block_size,
                model.cfg.tap_layers,
                model.quant.name(),
                model.weight_bytes() as f64 / (1024.0 * 1024.0),
                model.kv.bytes() as f64 / (1024.0 * 1024.0),
                ms
            );
        }

        // Release GGUF mmap pages after load.
        for ti in &g.header.tensors {
            g.release_range(ti, 0, ti.bytes() as usize);
        }
        model.bb_rows_eval = 0;
        Ok(model)
    }

    /// Optional hot-vocabulary draft head slice from target GGUF `output.weight`
    /// (also gathers matching `markov_w2` rows and norms).
    pub fn set_draft_vocab(&mut self, target_gguf: &Path, ids: &[u32]) -> Result<usize, String> {
        let g = Gguf::open(target_gguf).map_err(|e| e.to_string())?;
        let ti = g
            .header
            .tensors
            .iter()
            .find(|t| t.name == "output.weight")
            .ok_or("target GGUF has no output.weight")?;
        let q = qtype(ti.ty).ok_or_else(|| {
            format!(
                "output.weight type {} not supported for restricted draft vocab",
                ti.ty.name()
            )
        })?;
        let k = ti.shape[0] as usize;
        let n_vocab = ti.shape[1] as usize;
        let mut v: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&i| (i as usize) < n_vocab)
            .collect();
        v.sort_unstable();
        v.dedup();
        if v.is_empty() {
            return Err("empty DSpark draft vocabulary".into());
        }
        let nr = q.nr();
        while v.len() % nr != 0 {
            v.push(*v.last().unwrap());
        }
        let rb = q.row_bytes(k);
        let src = g.tensor_data(ti);
        let mut rows = vec![0u8; v.len() * rb];
        let rank = self.cfg.markov_rank;
        let mut w2_sub = vec![0u16; v.len() * rank];
        let mut norms_sub = vec![0.0f32; v.len()];
        for (j, &id) in v.iter().enumerate() {
            let uid = id as usize;
            rows[j * rb..(j + 1) * rb].copy_from_slice(&src[uid * rb..(uid + 1) * rb]);
            w2_sub[j * rank..(j + 1) * rank]
                .copy_from_slice(&self.markov_w2[uid * rank..(uid + 1) * rank]);
            norms_sub[j] = self.markov_w2_norms[uid];
        }
        let mut buf = vec![0u8; v.len() * rb].into_boxed_slice();
        kernels_sys::repack(q, &rows, &mut buf, v.len(), k);
        let lm_head_w = WeightRef {
            ptr: buf.as_ptr() as usize,
            layout: Layout::Packed(q),
            k,
            rows: v.len(),
            n_expert: 1,
            bytes: buf.len(),
        };
        let n_rows = v.len();
        self.draft_head = Some(DraftVocabHead {
            ids: v,
            lm_head_w,
            _lm_head_buf: buf,
            markov_w2: w2_sub.into_boxed_slice(),
            markov_w2_norms: norms_sub.into_boxed_slice(),
        });
        self.scratch
            .logits
            .resize(self.cfg.block_size * n_rows, 0.0);
        Ok(n_rows)
    }

    /// Apply `OXE_DSPARK_DRAFT_VOCAB` if set (integer `N` for first `N` token IDs, or path to a
    /// token-ID ranking file).
    pub fn apply_draft_vocab_from_env(
        &mut self,
        target_gguf: &Path,
    ) -> Result<Option<usize>, String> {
        let Ok(val) = std::env::var("OXE_DSPARK_DRAFT_VOCAB") else {
            return Ok(None);
        };
        let s = val.trim();
        if s.is_empty() || s == "0" || s.eq_ignore_ascii_case("full") {
            return Ok(None);
        }
        let ids: Vec<u32> = if let Ok(n) = s.parse::<usize>() {
            let n = n.min(self.cfg.n_vocab);
            (0..n as u32).collect()
        } else {
            let text = std::fs::read_to_string(s).map_err(|e| format!("{s}: {e}"))?;
            text.lines()
                .filter_map(|l| l.split_whitespace().next()?.parse::<u32>().ok())
                .collect()
        };
        if ids.len() >= self.cfg.n_vocab {
            return Ok(None);
        }
        let rows = self.set_draft_vocab(target_gguf, &ids)?;
        Ok(Some(rows))
    }

    pub fn weight_bytes(&self) -> usize {
        let layer_b: usize = self
            .layers
            .iter()
            .map(|l| {
                l.attn_q.bytes()
                    + l.attn_k.bytes()
                    + l.attn_v.bytes()
                    + l.attn_out.bytes()
                    + l.ffn_gate.bytes()
                    + l.ffn_up.bytes()
                    + l.ffn_down.bytes()
                    + (l.attn_norm.len() + l.ffn_norm.len()) * 4
            })
            .sum();
        self.fc.bytes()
            + layer_b
            + (self.markov_w1.len() + self.markov_w2.len()) * 2
            + self.markov_w2_norms.len() * 4
            + self.draft_head.as_ref().map_or(0, |d| {
                d._lm_head_buf.len() + d.markov_w2.len() * 2 + d.markov_w2_norms.len() * 4
            })
    }

    pub fn kv_len(&self) -> usize {
        self.kv.len
    }

    pub fn rewind(&mut self, pos: usize) {
        self.kv.len = self.kv.len.min(pos);
    }

    pub fn reset(&mut self) {
        self.kv.len = 0;
    }

    /// Encode target tapped hidden states `[count, n_taps * n_embd]` via `fc` -> `enc.output_norm`
    /// -> per-layer `wk`/`wv` (NO `attn_norm`), `attn_k_norm`, NeoX RoPE at positions
    /// `start_pos..start_pos + count`, and append to the incremental FP16 draft KV cache.
    pub fn push_target_features<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        tapped_x2: &[f32],
        start_pos: usize,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        let de = self.cfg.n_embd;
        let in_dim = self.fc.k();
        assert_eq!(tapped_x2.len(), count * in_dim);
        assert!(
            start_pos + count <= self.kv.n_ctx,
            "DSpark KV cache overflow: {} + {} > {}",
            start_pos,
            count,
            self.kv.n_ctx
        );

        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let hd = self.cfg.head_dim;
        let n_head_kv = self.cfg.n_head_kv;
        let eps = self.cfg.rms_eps;
        let freq_base = self.cfg.rope_freq_base;
        let n_ctx_train = self.cfg.n_ctx_train;
        let chunk_max = 64usize;

        self.scratch.inj_fc.resize(chunk_max * de, 0.0);
        self.scratch.inj_g.resize(chunk_max * de, 0.0);
        self.scratch.inj_k.resize(chunk_max * kv_dim, 0.0);
        self.scratch.inj_v.resize(chunk_max * kv_dim, 0.0);
        let mut rope_buf = vec![0.0f32; hd];
        let mut tmp16 = vec![0u16; hd];

        let mut off = 0usize;
        while off < count {
            let n = (count - off).min(chunk_max);
            let x_in = &tapped_x2[off * in_dim..(off + n) * in_dim];

            // 1. fc.weight @ tapped_x2 -> inj_fc [n, de]
            matmul_dspark(pool, &self.fc, x_in, &mut self.scratch.inj_fc[..n * de], n);

            // 2. enc.output_norm -> inj_g [n, de]
            for t in 0..n {
                rms_norm_mul_slice(
                    &self.scratch.inj_fc[t * de..(t + 1) * de],
                    &self.enc_output_norm,
                    &mut self.scratch.inj_g[t * de..(t + 1) * de],
                    eps,
                );
            }

            // 3. Per draft layer: K = rope(k_norm(wk @ inp_g)), V = wv @ inp_g -> KV cache
            for l in 0..self.cfg.n_layer {
                let layer = &self.layers[l];
                matmul_dspark(
                    pool,
                    &layer.attn_k,
                    &self.scratch.inj_g[..n * de],
                    &mut self.scratch.inj_k[..n * kv_dim],
                    n,
                );
                matmul_dspark(
                    pool,
                    &layer.attn_v,
                    &self.scratch.inj_g[..n * de],
                    &mut self.scratch.inj_v[..n * kv_dim],
                    n,
                );

                for t in 0..n {
                    let pos = start_pos + off + t;
                    rope_neox_cache_init(pos, hd, freq_base, n_ctx_train, &mut rope_buf);
                    for kvh in 0..n_head_kv {
                        let h_off = t * kv_dim + kvh * hd;
                        let k_head = &mut self.scratch.inj_k[h_off..h_off + hd];
                        if let Some(kn) = &layer.attn_k_norm {
                            rms_norm_mul_inplace(k_head, kn, eps);
                        }
                        rope_neox_apply_inplace(k_head, &rope_buf);
                        self.kv.write_k(l, kvh, pos, k_head);

                        let v_head = &self.scratch.inj_v[h_off..h_off + hd];
                        self.kv.write_v(l, kvh, pos, v_head, &mut tmp16);
                    }
                }
            }

            off += n;
        }
        self.kv.len = start_pos + count;
    }

    /// Run one single-pass 7-token bidirectional block forward + sequential Markov + Confidence
    /// head, returning `(draft_tokens, confidences)`.
    ///
    /// - `x_anchor`: the last sampled/committed token not yet fed into the target (sits at `pos`).
    /// - `pos`: must equal `self.kv_len()` (target context positions `0..pos` already in KV cache).
    /// - `max_drafts`: capped at `cfg.max_draft_tokens()` (7 for MiniCPM5-DSpark).
    /// - `conf_thresh`: early truncation threshold (`<= 0.0` disables truncation).
    pub fn draft_block<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        target: &Engine,
        x_anchor: u32,
        pos: usize,
        max_drafts: usize,
        conf_thresh: f32,
        conf_mode: ConfMode,
    ) -> (Vec<u32>, Vec<f32>) {
        let max_d = max_drafts.min(self.cfg.max_draft_tokens());
        if max_d == 0 {
            return (Vec::new(), Vec::new());
        }
        debug_assert_eq!(self.kv.len, pos);

        let n_blk = if self.cfg.sample_from_anchor {
            max_d
        } else {
            max_d + 1
        };
        let de = self.cfg.n_embd;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let ff = self.cfg.n_ff;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_eps;

        // 1. Embed block tokens `[x_anchor, mask, ..., mask]` using target's token_embd.
        let embd_ref = target.weights().get(target.plan.embd);
        for b in 0..n_blk {
            let tok = if b == 0 {
                x_anchor
            } else {
                self.cfg.mask_token_id
            };
            embed_token(
                target,
                embd_ref,
                tok as usize,
                &mut self.scratch.h[b * de..(b + 1) * de],
            );
            rope_neox_cache_init(
                pos + b,
                hd,
                self.cfg.rope_freq_base,
                self.cfg.n_ctx_train,
                &mut self.scratch.rope_cache[b * hd..(b + 1) * hd],
            );
        }

        // 2. Run all 5 dense draft layers with bidirectional attention over `[K_ctx(0..pos); K_blk(0..n_blk)]`.
        for l in 0..self.cfg.n_layer {
            let layer = &self.layers[l];

            // Pre-attention RMSNorm
            for b in 0..n_blk {
                rms_norm_mul_slice(
                    &self.scratch.h[b * de..(b + 1) * de],
                    &layer.attn_norm,
                    &mut self.scratch.norm[b * de..(b + 1) * de],
                    eps,
                );
            }

            // Batched Q, K, V projections
            matmul_dspark(
                pool,
                &layer.attn_q,
                &self.scratch.norm[..n_blk * de],
                &mut self.scratch.q[..n_blk * q_dim],
                n_blk,
            );
            matmul_dspark(
                pool,
                &layer.attn_k,
                &self.scratch.norm[..n_blk * de],
                &mut self.scratch.k_blk[..n_blk * kv_dim],
                n_blk,
            );
            matmul_dspark(
                pool,
                &layer.attn_v,
                &self.scratch.norm[..n_blk * de],
                &mut self.scratch.v_blk[..n_blk * kv_dim],
                n_blk,
            );

            // Per-head QK-norm + NeoX RoPE at positions `pos + b`
            for b in 0..n_blk {
                let rc = &self.scratch.rope_cache[b * hd..(b + 1) * hd];
                for h in 0..self.cfg.n_head {
                    let qh = &mut self.scratch.q[b * q_dim + h * hd..b * q_dim + (h + 1) * hd];
                    if let Some(qn) = &layer.attn_q_norm {
                        rms_norm_mul_inplace(qh, qn, eps);
                    }
                    rope_neox_apply_inplace(qh, rc);
                }
                for kvh in 0..self.cfg.n_head_kv {
                    let kh =
                        &mut self.scratch.k_blk[b * kv_dim + kvh * hd..b * kv_dim + (kvh + 1) * hd];
                    if let Some(kn) = &layer.attn_k_norm {
                        rms_norm_mul_inplace(kh, kn, eps);
                    }
                    rope_neox_apply_inplace(kh, rc);
                }
            }

            // Bidirectional (non-causal) attention over context KV [0..pos) + block KV [0..n_blk)
            bidirectional_attention(
                pool,
                &self.cfg,
                &self.kv,
                l,
                pos,
                n_blk,
                &self.scratch.q[..n_blk * q_dim],
                &self.scratch.k_blk[..n_blk * kv_dim],
                &self.scratch.v_blk[..n_blk * kv_dim],
                &mut self.scratch.attn_out[..n_blk * q_dim],
            );

            // Attention output projection + residual
            matmul_dspark(
                pool,
                &layer.attn_out,
                &self.scratch.attn_out[..n_blk * q_dim],
                &mut self.scratch.proj_out[..n_blk * de],
                n_blk,
            );
            for i in 0..n_blk * de {
                self.scratch.h[i] += self.scratch.proj_out[i];
            }

            // Pre-FFN RMSNorm
            for b in 0..n_blk {
                rms_norm_mul_slice(
                    &self.scratch.h[b * de..(b + 1) * de],
                    &layer.ffn_norm,
                    &mut self.scratch.norm[b * de..(b + 1) * de],
                    eps,
                );
            }

            // SwiGLU FFN: down @ (silu(gate @ norm) * (up @ norm)) + residual
            matmul_dspark(
                pool,
                &layer.ffn_gate,
                &self.scratch.norm[..n_blk * de],
                &mut self.scratch.gate[..n_blk * ff],
                n_blk,
            );
            matmul_dspark(
                pool,
                &layer.ffn_up,
                &self.scratch.norm[..n_blk * de],
                &mut self.scratch.up[..n_blk * ff],
                n_blk,
            );
            swiglu_slice(
                &self.scratch.gate[..n_blk * ff],
                &self.scratch.up[..n_blk * ff],
                &mut self.scratch.swiglu[..n_blk * ff],
            );
            matmul_dspark(
                pool,
                &layer.ffn_down,
                &self.scratch.swiglu[..n_blk * ff],
                &mut self.scratch.proj_out[..n_blk * de],
                n_blk,
            );
            for i in 0..n_blk * de {
                self.scratch.h[i] += self.scratch.proj_out[i];
            }
        }

        // 3. Final output norm `U = rms_norm(H, output_norm)` (post-norm `res->t_embd`).
        for b in 0..n_blk {
            rms_norm_mul_slice(
                &self.scratch.h[b * de..(b + 1) * de],
                &self.output_norm,
                &mut self.scratch.u_norm[b * de..(b + 1) * de],
                eps,
            );
        }

        // 4. Batched base logits `L_base = lm_head @ U` (reads lm_head ONCE for all n_blk slots!).
        let lm_head_ref = match &self.draft_head {
            Some(dh) => dh.lm_head_w,
            None => *target.weights().get(target.plan.output),
        };
        let n_rows = lm_head_ref.rows;
        self.scratch.logits.resize(n_blk * n_rows, 0.0);
        matmul_weight_ref(
            pool,
            &lm_head_ref,
            &self.scratch.u_norm[..n_blk * de],
            &mut self.scratch.logits[..n_blk * n_rows],
            n_blk,
        );

        // 5. Sequential Markov + Confidence head loop (`k = i_draft_beg .. n_blk`).
        let i_beg = if self.cfg.sample_from_anchor { 0 } else { 1 };
        let rank = self.cfg.markov_rank;
        let mut prev = x_anchor;
        let mut drafts = Vec::with_capacity(max_d);
        let mut confs = Vec::with_capacity(max_d);
        let mut survival = 1.0f32;

        let (w2_slice, norms_slice, id_map): (&[u16], &[f32], Option<&[u32]>) =
            match &self.draft_head {
                Some(dh) => (&dh.markov_w2, &dh.markov_w2_norms, Some(&dh.ids)),
                None => (&self.markov_w2, &self.markov_w2_norms, None),
            };

        for k in i_beg..n_blk {
            // Look up `markov_w1[prev]` (512 bytes for rank=256)
            let w1_off = (prev as usize) * rank;
            let mut w1_sq = 0.0f32;
            for r in 0..rank {
                let v = bf16_to_f32_scalar(self.markov_w1[w1_off + r]);
                self.scratch.w1_f32[r] = v;
                w1_sq += v * v;
            }
            let w1_norm = w1_sq.sqrt();

            // Confidence head: `sigmoid(dot(conf_proj_w, [U[k]; w1]) + conf_proj_b)`
            let conf = if let Some(cw) = &self.conf_proj_w {
                self.scratch.conf_feat[..de]
                    .copy_from_slice(&self.scratch.u_norm[k * de..(k + 1) * de]);
                self.scratch.conf_feat[de..de + rank].copy_from_slice(&self.scratch.w1_f32[..rank]);
                let z = dot_f32_slice(cw, &self.scratch.conf_feat[..de + rank]) + self.conf_proj_b;
                1.0 / (1.0 + (-z).exp())
            } else {
                1.0
            };
            survival *= conf;
            if conf_thresh > 0.0 && self.conf_proj_w.is_some() {
                let metric = match conf_mode {
                    ConfMode::PerToken => conf,
                    ConfMode::Survival => survival,
                };
                if metric < conf_thresh {
                    break;
                }
            }
            confs.push(conf);

            // Exact Cauchy-Schwarz branch-and-bound argmax over `L_base[k, v] + dot(w2[v], w1)`
            // parallelized across `pool` with deterministic lowest-index tie-breaking.
            let base_row = &self.scratch.logits[k * n_rows..(k + 1) * n_rows];
            let (best_row, evals) = exact_markov_argmax_parallel(
                pool,
                base_row,
                w2_slice,
                norms_slice,
                &self.scratch.w1_f32[..rank],
                w1_norm,
            );
            self.bb_rows_eval += evals as u64;
            self.bb_rows_total += n_rows as u64;

            let tok = match id_map {
                Some(ids) => ids[best_row],
                None => best_row as u32,
            };
            drafts.push(tok);
            prev = tok;
        }

        (drafts, confs)
    }
}

/// 100% exact Cauchy-Schwarz branch-and-bound argmax of:
///   `score(v) = base_logits[v] + dot(markov_w2[v], w1)`
///
/// Guarantees identical result (including deterministic lowest-index tie breaking) to a brute-force
/// evaluation over all `V` rows, while touching only the tiny fraction of rows where
/// `base_logits[v] + ||w1||_2 * ||w2[v]||_2 >= best_score`.
///
/// Returns `(best_row_idx, num_rows_evaluated)`.
pub fn exact_markov_argmax(
    base_logits: &[f32],
    markov_w2_bf16: &[u16],
    markov_w2_norms: &[f32],
    w1: &[f32],
    w1_norm: f32,
) -> (usize, usize) {
    let n = base_logits.len();
    let rank = w1.len();
    debug_assert_eq!(markov_w2_norms.len(), n);
    debug_assert_eq!(markov_w2_bf16.len(), n * rank);
    if n == 0 {
        return (0, 0);
    }

    // Step 1: seed a tight lower bound by scanning the top-8 base logits first.
    let mut top_idx = [0usize; 8];
    let mut top_val = [f32::NEG_INFINITY; 8];
    let mut min_top = f32::NEG_INFINITY;
    let mut min_slot = 0usize;
    for (v, &lv) in base_logits.iter().enumerate() {
        if lv > min_top {
            top_val[min_slot] = lv;
            top_idx[min_slot] = v;
            min_top = top_val[0];
            min_slot = 0;
            for j in 1..8 {
                if top_val[j] < min_top {
                    min_top = top_val[j];
                    min_slot = j;
                }
            }
        }
    }

    let mut best_idx = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    let mut evals = 0usize;
    for &v in &top_idx {
        if !base_logits[v].is_finite() {
            continue;
        }
        let s = base_logits[v] + dot_bf16_f32(&markov_w2_bf16[v * rank..(v + 1) * rank], w1);
        evals += 1;
        if s > best_score || (s == best_score && v < best_idx) {
            best_score = s;
            best_idx = v;
        }
    }

    // Small safety margin for FP32 rounding in L2 norms and dot accumulation.
    let w1_bound = w1_norm * (1.0 + 1e-4);
    let eps = 1e-4f32;

    // Step 2: full exact scan with Cauchy-Schwarz pruning.
    for v in 0..n {
        let ub = base_logits[v] + w1_bound * markov_w2_norms[v] + eps;
        if ub < best_score {
            continue;
        }
        let s = base_logits[v] + dot_bf16_f32(&markov_w2_bf16[v * rank..(v + 1) * rank], w1);
        evals += 1;
        if s > best_score || (s == best_score && v < best_idx) {
            best_score = s;
            best_idx = v;
        }
    }

    (best_idx, evals)
}

/// Parallelized 100% exact Cauchy-Schwarz branch-and-bound argmax across `pool`.
/// Returns bit-identical `(best_row_idx, total_evals)` to [`exact_markov_argmax`].
pub fn exact_markov_argmax_parallel<P: Team + ?Sized>(
    pool: &P,
    base_logits: &[f32],
    markov_w2_bf16: &[u16],
    markov_w2_norms: &[f32],
    w1: &[f32],
    w1_norm: f32,
) -> (usize, usize) {
    let n = base_logits.len();
    let nth = pool.nthreads();
    if nth <= 1 || n < 4096 {
        return exact_markov_argmax(base_logits, markov_w2_bf16, markov_w2_norms, w1, w1_norm);
    }
    let rank = w1.len();

    // Parallel top-4 per thread -> exact global seed lower bound before the Cauchy-Schwarz scan.
    let mut thread_seeds = vec![(0usize, f32::NEG_INFINITY, 0usize); nth];
    let seeds_ptr = thread_seeds.as_mut_ptr() as usize;
    pool.run_job(&|ctx: &mut Ctx| {
        let tid = ctx.tid;
        let v0 = tid * n / nth;
        let v1 = (tid + 1) * n / nth;
        let mut best_lv = f32::NEG_INFINITY;
        let mut best_v = v0;
        let mut second_lv = f32::NEG_INFINITY;
        let mut second_v = v0;
        for v in v0..v1 {
            let lv = base_logits[v];
            if lv > best_lv {
                second_lv = best_lv;
                second_v = best_v;
                best_lv = lv;
                best_v = v;
            } else if lv > second_lv {
                second_lv = lv;
                second_v = v;
            }
        }
        let mut bi = best_v;
        let mut bs = f32::NEG_INFINITY;
        let mut ev = 0usize;
        for cand in [best_v, second_v] {
            if cand < v1 && base_logits[cand].is_finite() {
                let s = base_logits[cand]
                    + dot_bf16_f32(&markov_w2_bf16[cand * rank..(cand + 1) * rank], w1);
                ev += 1;
                if s > bs || (s == bs && cand < bi) {
                    bs = s;
                    bi = cand;
                }
            }
        }
        // SAFETY: each thread owns slot `tid`.
        unsafe {
            *(seeds_ptr as *mut (usize, f32, usize)).add(tid) = (bi, bs, ev);
        }
    });

    let mut seed_idx = 0usize;
    let mut seed_score = f32::NEG_INFINITY;
    let mut total_evals = 0usize;
    for &(bi, bs, ev) in &thread_seeds {
        total_evals += ev;
        if bs > seed_score || (bs == seed_score && bi < seed_idx) {
            seed_score = bs;
            seed_idx = bi;
        }
    }

    // Parallel exact Cauchy-Schwarz scan with a shared monotonic global lower bound so every
    // thread immediately benefits from tighter scores found on other threads.
    let w1_bound = w1_norm * (1.0 + 1e-4);
    let eps = 1e-4f32;
    let shared_best = std::sync::atomic::AtomicU32::new(seed_score.to_bits());
    let mut partials = vec![(seed_idx, seed_score, 0usize); nth];
    let part_ptr = partials.as_mut_ptr() as usize;
    pool.run_job(&|ctx: &mut Ctx| {
        let tid = ctx.tid;
        let v0 = tid * n / nth;
        let v1 = (tid + 1) * n / nth;
        let mut best_i = seed_idx;
        let mut best_s = seed_score;
        let mut global_s = seed_score;
        let mut ev = 0usize;
        for v in v0..v1 {
            if v & 255 == 0 {
                let g = f32::from_bits(shared_best.load(std::sync::atomic::Ordering::Relaxed));
                if g > global_s {
                    global_s = g;
                }
            }
            let thresh = if best_s > global_s { best_s } else { global_s };
            let ub = base_logits[v] + w1_bound * markov_w2_norms[v] + eps;
            if ub < thresh {
                continue;
            }
            let s = base_logits[v] + dot_bf16_f32(&markov_w2_bf16[v * rank..(v + 1) * rank], w1);
            ev += 1;
            if s > best_s || (s == best_s && v < best_i) {
                best_s = s;
                best_i = v;
                if s > global_s {
                    global_s = s;
                    let mut cur = shared_best.load(std::sync::atomic::Ordering::Relaxed);
                    while s > f32::from_bits(cur) {
                        match shared_best.compare_exchange_weak(
                            cur,
                            s.to_bits(),
                            std::sync::atomic::Ordering::Relaxed,
                            std::sync::atomic::Ordering::Relaxed,
                        ) {
                            Ok(_) => break,
                            Err(actual) => cur = actual,
                        }
                    }
                }
            }
        }
        // SAFETY: each thread owns slot `tid`.
        unsafe {
            *(part_ptr as *mut (usize, f32, usize)).add(tid) = (best_i, best_s, ev);
        }
    });

    let mut best_idx = seed_idx;
    let mut best_score = seed_score;
    for &(bi, bs, ev) in &partials {
        total_evals += ev;
        if bs > best_score || (bs == best_score && bi < best_idx) {
            best_score = bs;
            best_idx = bi;
        }
    }
    (best_idx, total_evals)
}

/// Statistics accumulated by [`DsparkDriver`].
#[derive(Clone, Debug, Default)]
pub struct DsparkStats {
    pub steps: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub accepted_at: [u64; MAX_LANES],
    pub tokens_out: u64,
    pub plain_steps: u64,
    pub draft_s: f64,
    pub verify_s: f64,
    pub inject_s: f64,
    pub prefill_s: f64,
    pub prefill_inject_s: f64,
    pub prefill_tokens: u64,
}

impl DsparkStats {
    pub fn mean_accept(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.accepted as f64 / self.steps as f64
        }
    }

    pub fn mean_draft_len(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.drafted as f64 / self.steps as f64
        }
    }

    pub fn tokens_per_step(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.tokens_out as f64 / self.steps as f64
        }
    }
}

/// 100% lossless speculative decoding driver pairing a target [`Engine`] with a [`DsparkModel`].
pub struct DsparkDriver {
    pub model: DsparkModel,
    pub depth: usize,
    pub conf_thresh: f32,
    pub conf_mode: ConfMode,
    pub stats: DsparkStats,
    /// Last speculative step `(pos0, committed_count)` for `rewind()`.
    last: Option<(usize, usize)>,
    /// Reusable buffer for packing `a + 1` committed lanes' tapped features.
    commit_taps: Vec<f32>,
}

impl DsparkDriver {
    pub fn new(eng: &mut Engine, model: DsparkModel, depth: usize) -> Result<Self, String> {
        let max_d = model.cfg.max_draft_tokens();
        let depth = if depth == 0 { max_d } else { depth.min(max_d) };
        if depth + 1 > eng.verify_lanes() {
            return Err(format!(
                "DSpark depth {depth} needs {} verify lanes, engine has {}",
                depth + 1,
                eng.verify_lanes()
            ));
        }
        // Enable target hidden-state tapping at the exact 0-based post-layer indices.
        eng.set_hidden_tap(&model.cfg.tap_layers);
        let tap_dim = model.cfg.tap_layers.len() * model.cfg.n_embd;
        Ok(Self {
            model,
            depth,
            conf_thresh: default_conf_thresh(),
            conf_mode: ConfMode::from_env(),
            stats: DsparkStats::default(),
            last: None,
            commit_taps: Vec::with_capacity(MAX_LANES * tap_dim),
        })
    }

    pub fn reset(&mut self) {
        self.model.reset();
        self.last = None;
    }

    /// Re-sync draft KV position after an engine rewind or snapshot restore.
    pub fn sync(&mut self, pos: usize) {
        self.model.rewind(pos);
        self.last = None;
    }

    /// Prefill prompt tokens through target `Engine` (recording tapped hidden states) and inject
    /// them into the DSpark KV cache. Returns the argmax after the last prompt token.
    pub fn prefill_batched<T: Team + ?Sized, P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        team: &T,
        pool: &P,
        toks: &[u32],
        ubatch: usize,
    ) -> u32 {
        if toks.len() == 1 {
            let mut out = Vec::with_capacity(1);
            self.step_plain(eng, pool, toks[0], &mut out);
            return out[0];
        }
        let p0 = eng.pos();
        let t0 = Instant::now();
        let g = eng
            .prefill(team, toks, ubatch)
            .expect("non-empty DSpark prefill");
        let t1 = Instant::now();
        let tapped = eng.tapped_prefill();
        self.model
            .push_target_features(team, tapped, p0, toks.len());
        let t2 = Instant::now();
        self.stats.prefill_s += (t1 - t0).as_secs_f64();
        self.stats.prefill_inject_s += (t2 - t1).as_secs_f64();
        self.stats.prefill_tokens += toks.len() as u64;
        self.last = None;
        g
    }

    /// One plain (non-speculative) target step that keeps the DSpark KV cache in sync.
    pub fn step_plain<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        x: u32,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let p = eng.pos();
        let g = eng.step(pool, x);
        let t0 = Instant::now();
        let tapped = eng.tapped_lane(0);
        self.model.push_target_features(pool, tapped, p, 1);
        self.stats.inject_s += t0.elapsed().as_secs_f64();
        self.stats.plain_steps += 1;
        self.last = Some((p, 1));
        out.push(g);
    }

    /// One 100% lossless greedy speculative step:
    /// - Drafts up to `self.depth` tokens in a single parallel block forward + Markov/conf pass.
    /// - Verifies `[x, d_0..d_{k-1}]` in one batch-invariant target `Engine::verify` pass.
    /// - Commits `a + 1` tokens, pushes their tapped target hidden states into DSpark KV cache,
    ///   and returns `out = [g_0, ..., g_a]` (accepted drafts + bonus token).
    pub fn step<P: Team + ?Sized>(&mut self, eng: &Engine, pool: &P, x: u32, out: &mut Vec<u32>) {
        out.clear();
        let p = eng.pos();
        let k_max = self
            .depth
            .min(self.model.cfg.max_draft_tokens())
            .min(eng.verify_lanes().saturating_sub(1))
            .min(eng.n_ctx.saturating_sub(p + 1));
        if k_max == 0 || self.model.kv_len() != p {
            self.step_plain(eng, pool, x, out);
            return;
        }

        let t0 = Instant::now();
        let (drafts, _confs) =
            self.model
                .draft_block(pool, eng, x, p, k_max, self.conf_thresh, self.conf_mode);
        let t1 = Instant::now();

        if drafts.is_empty() {
            self.stats.draft_s += (t1 - t0).as_secs_f64();
            self.step_plain(eng, pool, x, out);
            return;
        }

        let k = drafts.len();
        let mut vt = [0u32; MAX_LANES];
        vt[0] = x;
        vt[1..=k].copy_from_slice(&drafts[..k]);
        let g = eng.verify(pool, &vt[..=k]);
        let mut a = 0usize;
        while a < k && drafts[a] == g[a] {
            a += 1;
        }
        eng.commit(a + 1);
        let t2 = Instant::now();

        // Push the `a + 1` committed target tapped hidden states into DSpark KV cache.
        self.commit_taps.clear();
        for ln in 0..=a {
            self.commit_taps.extend_from_slice(eng.tapped_lane(ln));
        }
        self.model
            .push_target_features(pool, &self.commit_taps, p, a + 1);
        let t3 = Instant::now();

        self.last = Some((p, a + 1));
        let s = &mut self.stats;
        s.steps += 1;
        s.drafted += k as u64;
        s.accepted += a as u64;
        for i in 0..a {
            s.accepted_at[i] += 1;
        }
        s.tokens_out += a as u64 + 1;
        s.draft_s += (t1 - t0).as_secs_f64();
        s.verify_s += (t2 - t1).as_secs_f64();
        s.inject_s += (t3 - t2).as_secs_f64();

        if std::env::var_os("OXE_DSPARK_TRACE").is_some() {
            eprintln!(
                "oxe dspark step: pos={p} x={x} drafts={:?} target={:?} accept={a}/{k} draft={:.2}ms verify={:.2}ms inj={:.2}ms",
                &drafts[..k],
                &g[..=k],
                (t1 - t0).as_secs_f64() * 1e3,
                (t2 - t1).as_secs_f64() * 1e3,
                (t3 - t2).as_secs_f64() * 1e3,
            );
        }

        out.extend_from_slice(&g[..=a]);
    }

    /// Standard 100% mathematically lossless speculative rejection sampling step for `temp > 0`.
    /// Given a deterministic uniform `rng_u01` in `[0, 1)`, draws from the exact target
    /// temperature-scaled softmax distribution `p_i = softmax(logits_i / temp)` while using the
    /// DSpark greedy draft tokens as proposals (equivalent to `q(d_i) = 1` acceptance test
    /// `u < p_i(d_i)` with residual `(p_i - q)_+` fallback on rejection — exact target distribution!).
    pub fn step_sampled<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        x: u32,
        temp: f32,
        mut rng_u01: impl FnMut() -> f32,
        out: &mut Vec<u32>,
    ) {
        if temp <= 0.0 {
            self.step(eng, pool, x, out);
            return;
        }
        out.clear();
        let p = eng.pos();
        let k_max = self
            .depth
            .min(self.model.cfg.max_draft_tokens())
            .min(eng.verify_lanes().saturating_sub(1))
            .min(eng.n_ctx.saturating_sub(p + 1));
        if k_max == 0 || self.model.kv_len() != p {
            eng.step(pool, x);
            let tok = sample_softmax(eng.logits(), temp, rng_u01());
            let tapped = eng.tapped_lane(0);
            self.model.push_target_features(pool, tapped, p, 1);
            self.stats.plain_steps += 1;
            self.last = Some((p, 1));
            out.push(tok);
            return;
        }

        let t0 = Instant::now();
        let (drafts, _) =
            self.model
                .draft_block(pool, eng, x, p, k_max, self.conf_thresh, self.conf_mode);
        let t1 = Instant::now();
        if drafts.is_empty() {
            eng.step(pool, x);
            let tok = sample_softmax(eng.logits(), temp, rng_u01());
            let tapped = eng.tapped_lane(0);
            self.model.push_target_features(pool, tapped, p, 1);
            self.stats.draft_s += (t1 - t0).as_secs_f64();
            self.stats.plain_steps += 1;
            self.last = Some((p, 1));
            out.push(tok);
            return;
        }

        let k = drafts.len();
        let mut vt = [0u32; MAX_LANES];
        vt[0] = x;
        vt[1..=k].copy_from_slice(&drafts[..k]);
        eng.verify(pool, &vt[..=k]);

        // Lossless rejection sampling with delta proposal q(d_i) = 1:
        // Accept d_i with probability p_i(d_i); on rejection sample from residual
        // r(v) = p_i(v) / (1 - p_i(d_i)) for v != d_i.
        // Marginal probability: P(d_i) = p_i(d_i), P(v != d_i) = (1 - p_i(d_i)) * p_i(v)/(1 - p_i(d_i)) = p_i(v)!
        let mut a = 0usize;
        let mut final_tok = 0u32;
        let mut rejected = false;
        for (i, &d_tok) in drafts.iter().enumerate() {
            let logits = eng.logits_lane(i);
            let probs = softmax_probs(logits, temp);
            let p_d = probs[d_tok as usize];
            if rng_u01() < p_d {
                out.push(d_tok);
                a += 1;
            } else {
                final_tok = sample_residual(&probs, d_tok as usize, rng_u01());
                out.push(final_tok);
                rejected = true;
                break;
            }
        }
        if !rejected {
            let logits = eng.logits_lane(k);
            final_tok = sample_softmax(logits, temp, rng_u01());
            out.push(final_tok);
        }
        let _ = final_tok;
        eng.commit(a + 1);
        let t2 = Instant::now();

        self.commit_taps.clear();
        for ln in 0..=a {
            self.commit_taps.extend_from_slice(eng.tapped_lane(ln));
        }
        self.model
            .push_target_features(pool, &self.commit_taps, p, a + 1);
        let t3 = Instant::now();

        self.last = Some((p, a + 1));
        let s = &mut self.stats;
        s.steps += 1;
        s.drafted += k as u64;
        s.accepted += a as u64;
        for i in 0..a {
            s.accepted_at[i] += 1;
        }
        s.tokens_out += a as u64 + 1;
        s.draft_s += (t1 - t0).as_secs_f64();
        s.verify_s += (t2 - t1).as_secs_f64();
        s.inject_s += (t3 - t2).as_secs_f64();
    }

    /// Keep only the first `m` (`>= 1`) tokens the last `step` committed (e.g. early EOG stop or
    /// sampler divergence). Valid until the next engine run.
    pub fn rewind(&mut self, eng: &Engine, m: usize) {
        let (p0, n) = self.last.expect("DSpark rewind without a step");
        assert!(m >= 1 && m <= n);
        if m == n {
            return;
        }
        eng.commit(m);
        self.model.rewind(p0 + m);
        self.last = Some((p0, m));
    }
}

// ---------------------------------------------------------------------------
// Low-level math, quantization, repack, and attention kernels
// ---------------------------------------------------------------------------

#[inline]
fn bf16_to_f32_scalar(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
fn dot_bf16_f32(w_bf16: &[u16], x: &[f32]) -> f32 {
    debug_assert_eq!(w_bf16.len(), x.len());
    let n = w_bf16.len();
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    while i + 4 <= n {
        s0 += bf16_to_f32_scalar(w_bf16[i]) * x[i];
        s1 += bf16_to_f32_scalar(w_bf16[i + 1]) * x[i + 1];
        s2 += bf16_to_f32_scalar(w_bf16[i + 2]) * x[i + 2];
        s3 += bf16_to_f32_scalar(w_bf16[i + 3]) * x[i + 3];
        i += 4;
    }
    let mut s = (s0 + s1) + (s2 + s3);
    while i < n {
        s += bf16_to_f32_scalar(w_bf16[i]) * x[i];
        i += 1;
    }
    s
}

#[inline]
fn dot_f32_slice(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        kernels_sys::ops::dot_f32(a, b)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a.iter().zip(b).map(|(&x, &y)| x * y).sum()
    }
}

#[inline]
fn rms_norm_mul_slice(x: &[f32], w: &[f32], y: &mut [f32], eps: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        kernels_sys::ops::rms_norm_mul(x, w, y, eps);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let ss: f32 = x.iter().map(|&v| v * v).sum();
        let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
        for i in 0..x.len() {
            y[i] = x[i] * scale * w[i];
        }
    }
}

#[inline]
fn rms_norm_mul_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `oxe_rms_norm_mul_f32` reads `x` for sum-of-squares first, then scales elementwise.
        unsafe {
            kernels_sys::ffi::oxe_rms_norm_mul_f32(
                x.as_ptr(),
                w.as_ptr(),
                x.as_mut_ptr(),
                x.len() as i64,
                eps,
            );
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let ss: f32 = x.iter().map(|&v| v * v).sum();
        let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
        for i in 0..x.len() {
            x[i] = x[i] * scale * w[i];
        }
    }
}

#[inline]
fn swiglu_slice(gate: &[f32], up: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        kernels_sys::ops::swiglu(gate, up, out);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..gate.len() {
            let g = gate[i];
            out[i] = (g / (1.0 + (-g).exp())) * up[i];
        }
    }
}

#[inline]
fn f32_to_f16_slice(x: &[f32], y: &mut [u16]) {
    #[cfg(target_arch = "aarch64")]
    {
        kernels_sys::ops::fp32_to_fp16(x, y);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..x.len() {
            y[i] = f32_to_f16_bits(x[i]);
        }
    }
}

/// IEEE 754 binary32 -> binary16 conversion (round-to-nearest-even).
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (14 - e);
        return sign | ((m + 1) >> 1) as u16;
    }
    let half = sign | ((e as u16) << 10) | ((frac >> 13) as u16);
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (half & 1) != 0) {
        half.wrapping_add(1)
    } else {
        half
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn f16_to_f32_bits(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            f32::from_bits(sign | (e << 23) | (f << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (frac << 13))
    }
}

#[inline]
fn rope_neox_cache_init(
    pos: usize,
    head_dim: usize,
    freq_base: f32,
    n_ctx_train: usize,
    cache: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        let sections = [(head_dim / 2) as i32, 0, 0, 0];
        // SAFETY: `cache` has length >= `head_dim`.
        unsafe {
            kernels_sys::ffi::oxe_mrope_cache_init(
                pos as i64,
                sections.as_ptr(),
                0,
                head_dim as i32,
                head_dim as i64,
                freq_base,
                1.0,
                0.0,
                1.0,
                32.0,
                1.0,
                n_ctx_train as i32,
                0,
                cache.as_mut_ptr(),
            );
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = n_ctx_train;
        let half = head_dim / 2;
        for i in 0..half {
            let theta = (pos as f32) * freq_base.powf(-(2 * i) as f32 / head_dim as f32);
            cache[2 * i] = theta.cos();
            cache[2 * i + 1] = theta.sin();
        }
    }
}

#[inline]
fn rope_neox_apply_inplace(x: &mut [f32], cache: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `x` and `cache` have length >= `head_dim`.
        unsafe {
            kernels_sys::ffi::oxe_rope_neox_inplace(x.as_mut_ptr(), x.len() as i32, cache.as_ptr());
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let half = x.len() / 2;
        for i in 0..half {
            let (c, s) = (cache[2 * i], cache[2 * i + 1]);
            let (x0, x1) = (x[i], x[i + half]);
            x[i] = x0 * c - x1 * s;
            x[i + half] = x0 * s + x1 * c;
        }
    }
}

fn embed_token(target: &Engine, embd_ref: &WeightRef, tok: usize, out: &mut [f32]) {
    let de = out.len();
    match embd_ref.layout {
        Layout::F32 => {
            let s = embd_ref.f32_slice();
            out.copy_from_slice(&s[tok * de..(tok + 1) * de]);
        }
        Layout::Raw(q) => {
            let row = target.weights().embedding_row(target.plan, tok);
            kernels_sys::dequantize_row(q, row, out);
        }
        Layout::Packed(_) => panic!("unexpected packed layout for token_embd"),
    }
}

/// Quantize one F32 row of length `k` (multiple of 256) into GGML `block_q4_K` (144 bytes/256 elems).
pub fn quantize_row_q4_k(src: &[f32], dst: &mut [u8]) {
    const QK: usize = 256;
    const BLK_BYTES: usize = 144;
    assert!(src.len() % QK == 0);
    let nb = src.len() / QK;
    assert_eq!(dst.len(), nb * BLK_BYTES);

    for b in 0..nb {
        let x = &src[b * QK..(b + 1) * QK];
        let blk = &mut dst[b * BLK_BYTES..(b + 1) * BLK_BYTES];
        let mut scales = [0.0f32; 8];
        let mut mins = [0.0f32; 8];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        // Pass 1: per-32-element sub-block affine (scale, min) where `y = scale * q - min`.
        for j in 0..8 {
            let sub = &x[j * 32..(j + 1) * 32];
            let mut mn = sub[0];
            let mut mx = sub[0];
            for &v in &sub[1..] {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            if mn > 0.0 {
                mn = 0.0;
            }
            let sc = if mx > mn { (mx - mn) / 15.0 } else { 0.0 };
            let m = -mn;
            scales[j] = sc;
            mins[j] = m;
            if sc > max_scale {
                max_scale = sc;
            }
            if m > max_min {
                max_min = m;
            }
        }

        let inv_scale = if max_scale > 0.0 {
            63.0 / max_scale
        } else {
            0.0
        };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
        let d_f32 = max_scale / 63.0;
        let dmin_f32 = max_min / 63.0;
        let d_h = f32_to_f16_bits(d_f32);
        let dmin_h = f32_to_f16_bits(dmin_f32);
        blk[0..2].copy_from_slice(&d_h.to_le_bytes());
        blk[2..4].copy_from_slice(&dmin_h.to_le_bytes());

        // Quantize the 8 scales and 8 mins to 6-bit integers [0..=63].
        let mut ls = [0u8; 8];
        let mut lm = [0u8; 8];
        for j in 0..8 {
            ls[j] = (scales[j] * inv_scale).round().clamp(0.0, 63.0) as u8;
            lm[j] = (mins[j] * inv_min).round().clamp(0.0, 63.0) as u8;
        }
        // Pack 6-bit scales/mins into 12 bytes matching GGML `get_scale_min_k4`.
        let sc_bytes = &mut blk[4..16];
        sc_bytes.fill(0);
        for j in 0..4 {
            sc_bytes[j] = ls[j] & 63;
            sc_bytes[j + 4] = lm[j] & 63;
        }
        for j in 4..8 {
            sc_bytes[j + 4] = (ls[j] & 15) | ((lm[j] & 15) << 4);
            sc_bytes[j - 4] |= (ls[j] >> 4) << 6;
            sc_bytes[j] |= (lm[j] >> 4) << 6;
        }

        // Quantize 4-bit nibbles using the exact dequantized sub-block `d1 = d * ls`, `m1 = dmin * lm`.
        let d_eff = f16_bits_to_f32(d_h);
        let dmin_eff = f16_bits_to_f32(dmin_h);
        let qs = &mut blk[16..144];
        for g in 0..4 {
            let j0 = 2 * g;
            let j1 = 2 * g + 1;
            let d0 = d_eff * ls[j0] as f32;
            let m0 = dmin_eff * lm[j0] as f32;
            let id0 = if d0 > 0.0 { 1.0 / d0 } else { 0.0 };
            let d1 = d_eff * ls[j1] as f32;
            let m1 = dmin_eff * lm[j1] as f32;
            let id1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
            let sub0 = &x[j0 * 32..(j0 + 1) * 32];
            let sub1 = &x[j1 * 32..(j1 + 1) * 32];
            for l in 0..32 {
                let q0 = ((sub0[l] + m0) * id0).round().clamp(0.0, 15.0) as u8;
                let q1 = ((sub1[l] + m1) * id1).round().clamp(0.0, 15.0) as u8;
                qs[g * 32 + l] = q0 | (q1 << 4);
            }
        }
    }
}

#[inline]
fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut f = frac;
            let mut e = 127 - 14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            f32::from_bits(sign | (e << 23) | (f << 13))
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + 127 - 15) << 23) | (frac << 13))
    }
}

fn load_f32_vec(g: &Gguf, ti: &TensorInfo) -> Result<Box<[f32]>, String> {
    let data = g.tensor_data(ti);
    match ti.ty {
        GgmlType::F32 => Ok(data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()),
        GgmlType(30) => Ok(data
            .chunks_exact(2)
            .map(|c| bf16_to_f32_scalar(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        GgmlType::F16 => Ok(data
            .chunks_exact(2)
            .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => Err(format!(
            "{}: unsupported 1D tensor type {}",
            ti.name,
            other.name()
        )),
    }
}

fn load_bf16_matrix(g: &Gguf, ti: &TensorInfo) -> Result<Box<[u16]>, String> {
    let data = g.tensor_data(ti);
    match ti.ty {
        GgmlType(30) => Ok(data
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()),
        GgmlType::F32 => Ok(data
            .chunks_exact(4)
            .map(|c| {
                let bits = u32::from_le_bytes(c.try_into().unwrap());
                // Round-to-nearest-even F32 -> BF16
                let lsb = (bits >> 16) & 1;
                let rounding = 0x7fff + lsb;
                (bits.wrapping_add(rounding) >> 16) as u16
            })
            .collect()),
        other => Err(format!(
            "{}: expected BF16 or F32, got {}",
            ti.name,
            other.name()
        )),
    }
}

fn compute_bf16_row_norms(w: &[u16], rows: usize, rank: usize, nth: usize) -> Box<[f32]> {
    let mut norms = vec![0.0f32; rows].into_boxed_slice();
    let nth = nth.clamp(1, rows.max(1));
    std::thread::scope(|s| {
        let chunk = rows.div_ceil(nth);
        for (tid, out_chunk) in norms.chunks_mut(chunk).enumerate() {
            let r0 = tid * chunk;
            let src = &w[r0 * rank..(r0 + out_chunk.len()) * rank];
            s.spawn(move || {
                for (i, out) in out_chunk.iter_mut().enumerate() {
                    let row = &src[i * rank..(i + 1) * rank];
                    let mut ss = 0.0f32;
                    for &b in row {
                        let v = bf16_to_f32_scalar(b);
                        ss += v * v;
                    }
                    *out = ss.sqrt();
                }
            });
        }
    });
    norms
}

fn load_dense_weight(
    g: &Gguf,
    ti: &TensorInfo,
    quant: DsparkQuant,
) -> Result<DsparkWeight, String> {
    if ti.shape.len() != 2 {
        return Err(format!(
            "{}: expected 2D tensor, got {:?}",
            ti.name, ti.shape
        ));
    }
    let k = ti.shape[0] as usize;
    let rows = ti.shape[1] as usize;
    let src = g.tensor_data(ti);

    // If the GGUF already stores Q8_0 / Q4_K / Q5_K / Q6_K directly, repack it in place!
    if let Some(q) = qtype(ti.ty) {
        if rows % q.nr() == 0 && k % q.qk() == 0 {
            let mut packed = vec![0u8; rows * q.row_bytes(k)].into_boxed_slice();
            kernels_sys::repack(q, src, &mut packed, rows, k);
            return Ok(DsparkWeight::Packed {
                ty: q,
                data: packed,
                k,
                rows,
            });
        }
    }

    // Otherwise decode BF16 / F32 rows and quantize+repack according to `quant`.
    if quant == DsparkQuant::Bf16 {
        let bf16 = load_bf16_matrix(g, ti)?;
        return Ok(DsparkWeight::Bf16 {
            data: bf16,
            k,
            rows,
        });
    }

    let target_q = match quant {
        DsparkQuant::Q8_0 => QType::Q8_0,
        DsparkQuant::Q4K => QType::Q4K,
        DsparkQuant::Bf16 => unreachable!(),
    };
    if rows % target_q.nr() != 0 || k % target_q.qk() != 0 {
        // Fallback to BF16 if dimensions aren't divisible by the quant block/group size
        // (e.g. tiny synthetic test matrices).
        let bf16 = load_bf16_matrix(g, ti)?;
        return Ok(DsparkWeight::Bf16 {
            data: bf16,
            k,
            rows,
        });
    }

    let rb = target_q.row_bytes(k);
    let mut raw = vec![0u8; rows * rb];
    let mut row_f32 = vec![0.0f32; k];
    for r in 0..rows {
        match ti.ty {
            GgmlType(30) => {
                let slice = &src[r * k * 2..(r + 1) * k * 2];
                for c in 0..k {
                    row_f32[c] =
                        bf16_to_f32_scalar(u16::from_le_bytes([slice[2 * c], slice[2 * c + 1]]));
                }
            }
            GgmlType::F32 => {
                let slice = &src[r * k * 4..(r + 1) * k * 4];
                for c in 0..k {
                    row_f32[c] = f32::from_le_bytes(slice[4 * c..4 * c + 4].try_into().unwrap());
                }
            }
            other => {
                return Err(format!(
                    "{}: unsupported dense tensor type {}",
                    ti.name,
                    other.name()
                ));
            }
        }
        let dst = &mut raw[r * rb..(r + 1) * rb];
        match target_q {
            QType::Q8_0 => {
                #[cfg(target_arch = "aarch64")]
                // SAFETY: `row_f32` has `k` floats, `dst` has `Q8_0.row_bytes(k)` bytes.
                unsafe {
                    kernels_sys::quantize_row_raw(
                        ActType::Q8_0,
                        row_f32.as_ptr(),
                        dst.as_mut_ptr(),
                        k,
                    );
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    let _ = dst;
                    let bf16 = load_bf16_matrix(g, ti)?;
                    return Ok(DsparkWeight::Bf16 {
                        data: bf16,
                        k,
                        rows,
                    });
                }
            }
            QType::Q4K => quantize_row_q4_k(&row_f32, dst),
            _ => unreachable!(),
        }
    }

    let mut packed = vec![0u8; rows * rb].into_boxed_slice();
    kernels_sys::repack(target_q, &raw, &mut packed, rows, k);
    Ok(DsparkWeight::Packed {
        ty: target_q,
        data: packed,
        k,
        rows,
    })
}

/// Batched matrix multiply `out[m, rows] = W[rows, k] @ x[m, k]` parallelized across `pool`.
fn matmul_dspark<P: Team + ?Sized>(
    pool: &P,
    w: &DsparkWeight,
    x: &[f32],
    out: &mut [f32],
    m: usize,
) {
    let k = w.k();
    let rows = w.rows();
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(out.len(), m * rows);
    if m == 0 || rows == 0 {
        return;
    }

    match w {
        DsparkWeight::Packed { ty, data, .. } => {
            matmul_packed(pool, *ty, data.as_ptr(), k, rows, x, out, m);
        }
        DsparkWeight::Bf16 { data, .. } => {
            let nth = pool.nthreads();
            let out_ptr = out.as_mut_ptr() as usize;
            pool.run_job(&|ctx: &mut Ctx| {
                let r0 = ctx.tid * rows / nth;
                let r1 = (ctx.tid + 1) * rows / nth;
                for t in 0..m {
                    let xv = &x[t * k..(t + 1) * k];
                    // SAFETY: each thread owns disjoint columns `[r0..r1)` of every row `t`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_ptr as *mut f32).add(t * rows + r0),
                            r1 - r0,
                        )
                    };
                    for r in r0..r1 {
                        dst[r - r0] = dot_bf16_f32(&data[r * k..(r + 1) * k], xv);
                    }
                }
            });
        }
    }
}

/// Batched matrix multiply against a target `WeightRef` (used for shared `lm_head`).
fn matmul_weight_ref<P: Team + ?Sized>(
    pool: &P,
    w: &WeightRef,
    x: &[f32],
    out: &mut [f32],
    m: usize,
) {
    let k = w.k;
    let rows = w.rows;
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(out.len(), m * rows);
    if m == 0 || rows == 0 {
        return;
    }

    match w.layout {
        Layout::Packed(ty) => {
            matmul_packed(pool, ty, w.ptr as *const u8, k, rows, x, out, m);
        }
        Layout::F32 => {
            let wf = w.f32_slice();
            let nth = pool.nthreads();
            let out_ptr = out.as_mut_ptr() as usize;
            pool.run_job(&|ctx: &mut Ctx| {
                let r0 = ctx.tid * rows / nth;
                let r1 = (ctx.tid + 1) * rows / nth;
                for t in 0..m {
                    let xv = &x[t * k..(t + 1) * k];
                    // SAFETY: disjoint column range `[r0..r1)` per thread.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_ptr as *mut f32).add(t * rows + r0),
                            r1 - r0,
                        )
                    };
                    for r in r0..r1 {
                        dst[r - r0] = dot_f32_slice(&wf[r * k..(r + 1) * k], xv);
                    }
                }
            });
        }
        Layout::Raw(_) => panic!("matmul_weight_ref on Raw layout"),
    }
}

/// Parallel repacked quantized GEMM/GEMV over `m` activation rows (`Q8_0_4x8` / `Q4_K_8x8` /
/// `Q5_K_8x8` / `Q6_K_8x8` / `Q3_K_8x8`).
fn matmul_packed<P: Team + ?Sized>(
    pool: &P,
    ty: QType,
    w_base: *const u8,
    k: usize,
    rows: usize,
    x: &[f32],
    out: &mut [f32],
    m: usize,
) {
    let act = ty.act();
    let act_rb = act.bytes(k);
    let nr = ty.nr();
    let nth = pool.nthreads();
    debug_assert!(rows % nr == 0 && k % ty.qk() == 0);

    // For `m >= 2` we use 4-row interleaved GEMM (`oxe_pf_gemm_*` / `gemm_raw`) for full 4-row
    // groups, and for `m == 7` (the hot DSpark block size!) padding to `m_pad = 8` lets ONE single
    // 4-row GEMM pass read weights ONCE for all 7 rows!
    let use_pad4 = m >= 3 && m % 4 != 0;
    let m4 = if use_pad4 { (m + 3) & !3 } else { m & !3 };
    let rem = if use_pad4 { 0 } else { m - m4 };

    // Quantize activations once before dispatching across threads.
    let grp_bytes = 4 * act_rb;
    let mut act4 = vec![0u8; (m4 / 4) * grp_bytes];
    if m4 > 0 {
        let mut pad_buf = Vec::new();
        for g in 0..(m4 / 4) {
            let src_ptr = if (g + 1) * 4 <= m {
                x[g * 4 * k..].as_ptr()
            } else {
                pad_buf.clear();
                pad_buf.resize(4 * k, 0.0);
                let avail = m - g * 4;
                pad_buf[..avail * k].copy_from_slice(&x[g * 4 * k..(g * 4 + avail) * k]);
                pad_buf.as_ptr()
            };
            // SAFETY: `src_ptr` has `4 * k` floats, `act4` slice has `4 * act_rb` bytes.
            unsafe {
                kernels_sys::quantize_mat4_raw(act, src_ptr, act4[g * grp_bytes..].as_mut_ptr(), k);
            }
        }
    }

    let mut act1 = vec![0u8; rem * act_rb];
    for i in 0..rem {
        let t = m4 + i;
        // SAFETY: `x` has `k` floats, `act1` has `act_rb` bytes.
        unsafe {
            kernels_sys::quantize_row_raw(
                act,
                x[t * k..].as_ptr(),
                act1[i * act_rb..].as_mut_ptr(),
                k,
            );
        }
    }

    // If padded, allocate a small temporary output buffer for the padded rows so we never write
    // past `out[..m * rows]`.
    let mut pad_out = if use_pad4 {
        vec![0.0f32; m4 * rows]
    } else {
        Vec::new()
    };
    let gemm_out_ptr = if use_pad4 {
        pad_out.as_mut_ptr() as usize
    } else {
        out.as_mut_ptr() as usize
    };
    let out_ptr = out.as_mut_ptr() as usize;
    let w_addr = w_base as usize;
    let act4_ptr = act4.as_ptr() as usize;
    let act1_ptr = act1.as_ptr() as usize;

    let n_groups = rows / nr;
    pool.run_job(&|ctx: &mut Ctx| {
        let g0 = ctx.tid * n_groups / nth;
        let g1 = (ctx.tid + 1) * n_groups / nth;
        let r0 = g0 * nr;
        let nc = (g1 - g0) * nr;
        if nc == 0 {
            return;
        }
        let wp = (w_addr + ty.group_offset(r0, k)) as *const u8;

        if m4 > 0 {
            let dst = unsafe { (gemm_out_ptr as *mut f32).add(r0) };
            // SAFETY: thread owns disjoint columns `[r0..r0+nc)` across all `m4` rows with stride `rows`.
            unsafe {
                if matches!(ty, QType::Q4K | QType::Q5K | QType::Q6K | QType::Q8_0) {
                    kernels_sys::gemm_tile_raw(ty, k, dst, rows, wp, act4_ptr as *const u8, m4, nc);
                } else {
                    kernels_sys::gemm_raw(ty, k, dst, rows, wp, act4_ptr as *const u8, m4, nc);
                }
            }
        }

        if rem > 0 {
            if rem >= 2 && rem <= kernels_sys::VL_MAX_LANES {
                let mut outs = [std::ptr::null_mut(); kernels_sys::VL_MAX_LANES];
                let mut acts = [std::ptr::null(); kernels_sys::VL_MAX_LANES];
                for i in 0..rem {
                    let t = m4 + i;
                    // SAFETY: disjoint column range `[r0..r0+nc)` of row `t`.
                    outs[i] = unsafe { (out_ptr as *mut f32).add(t * rows + r0) };
                    acts[i] = unsafe { (act1_ptr as *const u8).add(i * act_rb) };
                }
                // SAFETY: all slices sized and non-overlapping.
                let ok = unsafe {
                    kernels_sys::gemv_lanes_raw(ty, k, &outs[..rem], wp, &acts[..rem], nc)
                };
                if ok {
                    return;
                }
            }
            for i in 0..rem {
                let t = m4 + i;
                // SAFETY: thread owns disjoint columns `[r0..r0+nc)` of row `t`.
                unsafe {
                    let dst = (out_ptr as *mut f32).add(t * rows + r0);
                    let ap = (act1_ptr as *const u8).add(i * act_rb);
                    kernels_sys::gemv_raw(ty, k, dst, wp, ap, nc);
                }
            }
        }
    });

    if use_pad4 {
        out.copy_from_slice(&pad_out[..m * rows]);
    }
}

/// Non-causal (bidirectional) GQA attention over context KV `[0..n_ctx_kv)` + block KV `[0..n_blk)`.
#[allow(clippy::too_many_arguments)]
fn bidirectional_attention<P: Team + ?Sized>(
    pool: &P,
    cfg: &DsparkConfig,
    kv: &DraftKvCache,
    layer: usize,
    n_ctx_kv: usize,
    n_blk: usize,
    q: &[f32],
    k_blk: &[f32],
    v_blk: &[f32],
    out: &mut [f32],
) {
    let n_head = cfg.n_head;
    let n_head_kv = cfg.n_head_kv;
    let group = n_head / n_head_kv;
    let hd = cfg.head_dim;
    let q_dim = n_head * hd;
    let kv_dim = n_head_kv * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let total_kv = n_ctx_kv + n_blk;
    let p_pad = (n_ctx_kv + 7) & !7;
    let nth = pool.nthreads();
    let out_ptr = out.as_mut_ptr() as usize;

    pool.run_job(&|ctx: &mut Ctx| {
        let h0 = ctx.tid * n_head / nth;
        let h1 = (ctx.tid + 1) * n_head / nth;
        if h0 >= h1 {
            return;
        }

        // Process this thread's heads grouped by KV head so K/V context stays L2-hot.
        let mut h = h0;
        let mut scores = vec![0.0f32; total_kv];
        let mut probs = vec![0.0f32; total_kv];
        let mut q16 = Vec::new();
        let mut ctx_scores = Vec::new();
        let mut p16 = Vec::new();
        let mut ctx_out = Vec::new();

        while h < h1 {
            let kvh = h / group;
            let h_end = ((kvh + 1) * group).min(h1);
            let nh = h_end - h;
            let ncols = nh * n_blk;

            // 1. Context KQ scores via fast F32-accumulated FP16 NEON tile kernel (when n_ctx_kv > 0).
            if n_ctx_kv > 0 {
                q16.resize(ncols * hd, 0);
                for (hi, head) in (h..h_end).enumerate() {
                    for b in 0..n_blk {
                        let col = hi * n_blk + b;
                        let q_src = &q[b * q_dim + head * hd..b * q_dim + (head + 1) * hd];
                        f32_to_f16_slice(q_src, &mut q16[col * hd..(col + 1) * hd]);
                    }
                }
                ctx_scores.resize(ncols * n_ctx_kv, 0.0);
                let k_ctx = kv.k_slice(layer, kvh);
                dot_f16_tile_f32_compat(
                    hd,
                    k_ctx,
                    hd,
                    n_ctx_kv,
                    &q16,
                    hd,
                    ncols,
                    &mut ctx_scores,
                    1,
                    n_ctx_kv,
                );
                p16.resize(ncols * p_pad, 0);
            }

            // 2. Append block KQ scores + numerically stable softmax over all `n_ctx_kv + n_blk` keys.
            let mut blk_probs = vec![0.0f32; ncols * n_blk];
            for (hi, head) in (h..h_end).enumerate() {
                for b in 0..n_blk {
                    let col = hi * n_blk + b;
                    let q_src = &q[b * q_dim + head * hd..b * q_dim + (head + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    if n_ctx_kv > 0 {
                        let cs = &ctx_scores[col * n_ctx_kv..(col + 1) * n_ctx_kv];
                        for t in 0..n_ctx_kv {
                            let s = cs[t] * scale;
                            scores[t] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                    }
                    for b2 in 0..n_blk {
                        let kb = &k_blk[b2 * kv_dim + kvh * hd..b2 * kv_dim + (kvh + 1) * hd];
                        let s = dot_f32_slice(q_src, kb) * scale;
                        scores[n_ctx_kv + b2] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for t in 0..total_kv {
                        let e = (scores[t] - max_s).exp();
                        probs[t] = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum;
                    for t in 0..total_kv {
                        probs[t] *= inv;
                    }
                    if n_ctx_kv > 0 {
                        let p_row = &mut p16[col * p_pad..(col + 1) * p_pad];
                        f32_to_f16_slice(&probs[..n_ctx_kv], &mut p_row[..n_ctx_kv]);
                        for z in &mut p_row[n_ctx_kv..p_pad] {
                            *z = 0;
                        }
                    }
                    blk_probs[col * n_blk..(col + 1) * n_blk]
                        .copy_from_slice(&probs[n_ctx_kv..total_kv]);
                }
            }

            // 3. Context PV via fast F32-accumulated FP16 NEON tile kernel (V^T . P).
            ctx_out.resize(ncols * hd, 0.0);
            if n_ctx_kv > 0 {
                let vt_ctx = kv.vt_slice(layer, kvh);
                dot_f16_tile_f32_compat(
                    p_pad,
                    vt_ctx,
                    kv.v_stride,
                    hd,
                    &p16,
                    p_pad,
                    ncols,
                    &mut ctx_out,
                    1,
                    hd,
                );
            } else {
                ctx_out.fill(0.0);
            }

            // 4. Add block V contribution and write to `out[b, head, 0..hd]`.
            for (hi, head) in (h..h_end).enumerate() {
                for b in 0..n_blk {
                    let col = hi * n_blk + b;
                    let acc = &mut ctx_out[col * hd..(col + 1) * hd];
                    let bp = &blk_probs[col * n_blk..(col + 1) * n_blk];
                    for b2 in 0..n_blk {
                        let w = bp[b2];
                        let vb = &v_blk[b2 * kv_dim + kvh * hd..b2 * kv_dim + (kvh + 1) * hd];
                        for d in 0..hd {
                            acc[d] += w * vb[d];
                        }
                    }
                    // SAFETY: each thread owns disjoint heads `[h0..h1)` across all `b`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_ptr as *mut f32).add(b * q_dim + head * hd),
                            hd,
                        )
                    };
                    dst.copy_from_slice(acc);
                }
            }

            h = h_end;
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn dot_f16_tile_f32_compat(
    n: usize,
    x: &[u16],
    xs: usize,
    nx: usize,
    y: &[u16],
    ys: usize,
    ny: usize,
    out: &mut [f32],
    ox: usize,
    oy: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: callers size `x`, `y`, `out` for `(nx, ny, n)` with strides `(xs, ys, ox, oy)`.
        unsafe {
            kernels_sys::ffi::oxe_dot_f16_tile_f32(
                n as i32,
                x.as_ptr(),
                xs as i64,
                nx as i32,
                y.as_ptr(),
                ys as i64,
                ny as i32,
                out.as_mut_ptr(),
                ox as i64,
                oy as i64,
                std::ptr::null(),
            );
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for r in 0..nx {
            for c in 0..ny {
                let mut s = 0.0f32;
                for i in 0..n {
                    s += f16_to_f32_bits(x[r * xs + i]) * f16_to_f32_bits(y[c * ys + i]);
                }
                out[r * ox + c * oy] = s;
            }
        }
    }
}

fn softmax_probs(logits: &[f32], temp: f32) -> Vec<f32> {
    let inv_t = 1.0 / temp;
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        let s = v * inv_t;
        if s > max_v {
            max_v = s;
        }
    }
    let mut p = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &v in logits {
        let e = ((v * inv_t) - max_v).exp();
        p.push(e);
        sum += e as f64;
    }
    let inv = (1.0 / sum) as f32;
    for v in &mut p {
        *v *= inv;
    }
    p
}

fn sample_softmax(logits: &[f32], temp: f32, u: f32) -> u32 {
    let probs = softmax_probs(logits, temp);
    let mut acc = 0.0f32;
    for (i, &p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i as u32;
        }
    }
    (probs.len() - 1) as u32
}

fn sample_residual(probs: &[f32], exclude: usize, u: f32) -> u32 {
    let rem = (1.0 - probs[exclude]).max(1e-12);
    let target = u * rem;
    let mut acc = 0.0f32;
    let mut last = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if i == exclude {
            continue;
        }
        last = i;
        acc += p;
        if target < acc {
            return i as u32;
        }
    }
    last as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{EngineConfig, EngineOptions};
    use crate::testkit::{mini_minicpm5_model, GgufWriter};
    use crate::weights::LoadOptions;
    use sched::Pool;

    fn f32_to_bf16(v: f32) -> u16 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn det_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((s >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0) * scale
            })
            .collect()
    }

    /// Build a synthetic `general.architecture = "dflash"` GGUF matching the synthetic mini
    /// MiniCPM5 target (`n_layer=4`, `n_embd=256`, `n_vocab=64`).
    fn write_synthetic_dspark(path: &Path) {
        let n_layer = 2usize;
        let n_embd = 256usize;
        let n_ff = 512usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let head_dim = 64usize;
        let block_size = 7usize;
        let rank = 32usize;
        let n_vocab = 64usize;
        // 1-based t_layer_inp [1, 3] -> 0-based post-layer taps [0, 2]
        let target_layers = [1i32, 3i32];

        let mut b = GgufWriter {
            kv: Vec::new(),
            n_kv: 0,
            tensors: Vec::new(),
        };
        b.str("general.architecture", "dflash");
        b.u32("dflash.block_count", n_layer as u32);
        b.u32("dflash.context_length", 512);
        b.u32("dflash.embedding_length", n_embd as u32);
        b.u32("dflash.feed_forward_length", n_ff as u32);
        b.u32("dflash.attention.head_count", n_head as u32);
        b.u32("dflash.attention.head_count_kv", n_head_kv as u32);
        b.u32("dflash.attention.key_length", head_dim as u32);
        b.f32("dflash.rope.freq_base", 5_000_000.0);
        b.f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
        b.u32("dflash.block_size", block_size as u32);
        b.arr_i32("dflash.target_layers", &target_layers);
        b.bool("dflash.sample_from_anchor", true);
        b.bool("dflash.has_confidence_head", true);
        b.u32("tokenizer.ggml.mask_token_id", 5);

        let mut seed = 100u64;
        let mut next = |n: usize, scale: f32| {
            seed += 17;
            det_vec(n, seed, scale)
        };
        let push_t =
            |b: &mut GgufWriter, name: &str, shape: &[u64], ty: GgmlType, data: Vec<u8>| {
                b.tensors.push((name.into(), shape.to_vec(), ty, data));
            };

        let fc_k = target_layers.len() * n_embd;
        push_t(
            &mut b,
            "fc.weight",
            &[fc_k as u64, n_embd as u64],
            GgmlType(30),
            bf16_bytes(&next(fc_k * n_embd, 0.05)),
        );
        push_t(
            &mut b,
            "enc.output_norm.weight",
            &[n_embd as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; n_embd]),
        );

        for l in 0..n_layer {
            push_t(
                &mut b,
                &format!("blk.{l}.attn_norm.weight"),
                &[n_embd as u64],
                GgmlType::F32,
                f32_bytes(&vec![1.0f32; n_embd]),
            );
            push_t(
                &mut b,
                &format!("blk.{l}.ffn_norm.weight"),
                &[n_embd as u64],
                GgmlType::F32,
                f32_bytes(&vec![1.0f32; n_embd]),
            );
            push_t(
                &mut b,
                &format!("blk.{l}.attn_q_norm.weight"),
                &[head_dim as u64],
                GgmlType::F32,
                f32_bytes(&vec![1.0f32; head_dim]),
            );
            push_t(
                &mut b,
                &format!("blk.{l}.attn_k_norm.weight"),
                &[head_dim as u64],
                GgmlType::F32,
                f32_bytes(&vec![1.0f32; head_dim]),
            );
            let q_dim = n_head * head_dim;
            let kv_dim = n_head_kv * head_dim;
            push_t(
                &mut b,
                &format!("blk.{l}.attn_q.weight"),
                &[n_embd as u64, q_dim as u64],
                GgmlType(30),
                bf16_bytes(&next(n_embd * q_dim, 0.05)),
            );
            push_t(
                &mut b,
                &format!("blk.{l}.attn_k.weight"),
                &[n_embd as u64, kv_dim as u64],
                GgmlType(30),
                bf16_bytes(&next(n_embd * kv_dim, 0.05)),
            );
            push_t(
                &mut b,
                &format!("blk.{l}.attn_v.weight"),
                &[n_embd as u64, kv_dim as u64],
                GgmlType(30),
                bf16_bytes(&next(n_embd * kv_dim, 0.05)),
            );
            push_t(
                &mut b,
                &format!("blk.{l}.attn_output.weight"),
                &[q_dim as u64, n_embd as u64],
                GgmlType(30),
                bf16_bytes(&next(q_dim * n_embd, 0.05)),
            );
            push_t(
                &mut b,
                &format!("blk.{l}.ffn_gate.weight"),
                &[n_embd as u64, n_ff as u64],
                GgmlType(30),
                bf16_bytes(&next(n_embd * n_ff, 0.05)),
            );
            push_t(
                &mut b,
                &format!("blk.{l}.ffn_up.weight"),
                &[n_embd as u64, n_ff as u64],
                GgmlType(30),
                bf16_bytes(&next(n_embd * n_ff, 0.05)),
            );
            push_t(
                &mut b,
                &format!("blk.{l}.ffn_down.weight"),
                &[n_ff as u64, n_embd as u64],
                GgmlType(30),
                bf16_bytes(&next(n_ff * n_embd, 0.05)),
            );
        }

        push_t(
            &mut b,
            "output_norm.weight",
            &[n_embd as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; n_embd]),
        );
        push_t(
            &mut b,
            "markov_w1.weight",
            &[rank as u64, n_vocab as u64],
            GgmlType(30),
            bf16_bytes(&next(rank * n_vocab, 0.2)),
        );
        push_t(
            &mut b,
            "markov_w2.weight",
            &[rank as u64, n_vocab as u64],
            GgmlType(30),
            bf16_bytes(&next(rank * n_vocab, 0.2)),
        );
        push_t(
            &mut b,
            "conf_proj.weight",
            &[(n_embd + rank) as u64, 1],
            GgmlType(30),
            bf16_bytes(&next(n_embd + rank, 0.05)),
        );
        push_t(
            &mut b,
            "conf_proj.bias",
            &[1],
            GgmlType::F32,
            f32_bytes(&[0.5]),
        );
        b.write(path);
    }

    #[test]
    fn exact_cauchy_schwarz_markov_argmax_matches_bruteforce() {
        let vocab = 8192usize;
        let rank = 256usize;
        let w2_f32 = det_vec(vocab * rank, 12345, 0.15);
        let w2_bf16: Vec<u16> = w2_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let norms = compute_bf16_row_norms(&w2_bf16, vocab, rank, 2);

        let pool = Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        for trial in 0..8u64 {
            let mut base = det_vec(vocab, 999 + trial * 37, 4.0);
            // Realistic peaked LLM logit distribution (top candidates ~14..16, background ~[-4, 4])
            // plus a stealth candidate whose Markov boost beats the base argmax.
            let peak = (trial as usize * 313 + 7) % vocab;
            let stealth = (trial as usize * 777 + 13) % vocab;
            base[peak] = 14.5;
            base[stealth] = 14.2;
            let w1 = det_vec(rank, 5555 + trial * 19, 0.25);
            let w1_norm: f32 = w1.iter().map(|&v| v * v).sum::<f32>().sqrt();

            let mut brute_idx = 0usize;
            let mut brute_score = f32::NEG_INFINITY;
            for v in 0..vocab {
                let s = base[v] + dot_bf16_f32(&w2_bf16[v * rank..(v + 1) * rank], &w1);
                if s > brute_score {
                    brute_score = s;
                    brute_idx = v;
                }
            }

            let (bb_idx, evals) = exact_markov_argmax(&base, &w2_bf16, &norms, &w1, w1_norm);
            let (par_idx, _) =
                exact_markov_argmax_parallel(&pool, &base, &w2_bf16, &norms, &w1, w1_norm);
            assert_eq!(
                bb_idx, brute_idx,
                "Cauchy-Schwarz branch-and-bound disagreed with brute force on trial {trial}"
            );
            assert_eq!(
                par_idx, brute_idx,
                "Parallel Cauchy-Schwarz disagreed with brute force on trial {trial}"
            );
            assert!(
                evals < vocab / 10,
                "expected >90% pruning on peaked logits, evaluated {evals}/{vocab}"
            );
        }
    }

    #[test]
    fn q4k_quantize_roundtrips_accurately() {
        let k = 1024usize;
        let src = det_vec(k, 42, 1.5);
        let mut q4k = vec![0u8; QType::Q4K.row_bytes(k)];
        quantize_row_q4_k(&src, &mut q4k);
        let mut recon = vec![0.0f32; k];
        kernels_sys::dequantize_row(QType::Q4K, &q4k, &mut recon);
        let mse: f32 = src
            .iter()
            .zip(&recon)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / k as f32;
        assert!(mse < 0.02, "Q4_K roundtrip MSE too high: {mse}");
    }

    #[test]
    fn synthetic_dspark_roundtrip_and_lossless_greedy_parity() {
        let dir = std::env::temp_dir().join(format!("oxe-dspark-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target_path = dir.join("minicpm5.gguf");
        let draft_path = dir.join("dspark.gguf");
        mini_minicpm5_model(&target_path);
        write_synthetic_dspark(&draft_path);

        assert!(is_dflash_gguf(&draft_path));
        assert!(!is_dflash_gguf(&target_path));

        let opt = LoadOptions {
            cache_dir: Some(dir.join("cache")),
            progress: false,
            threads: 2,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&target_path, 2, 512, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let cfg = EngineConfig {
            n_ctx: 512,
            logits: true,
            trace: false,
            profile: false,
        };

        // Baseline: plain autoregressive decoding (prefill prompt + 24 greedy tokens).
        let prompt = [2u32, 7, 13, 19, 29, 31];
        let n_gen = 24usize;
        let base_eng = Engine::new(&plan, &ws, cfg.clone()).unwrap();
        let mut base_toks = Vec::with_capacity(n_gen);
        let mut tok = base_eng.prefill(&pool, &prompt, 16).unwrap();
        base_toks.push(tok);
        while base_toks.len() < n_gen {
            tok = base_eng.step(&pool, tok);
            base_toks.push(tok);
        }

        // Test all 3 quantization modes (Q8_0, Q4_K, BF16): every single mode MUST produce 100%
        // bit-identical token IDs to plain autoregressive decoding!
        for quant in [DsparkQuant::Q8_0, DsparkQuant::Q4K, DsparkQuant::Bf16] {
            let mut eng = Engine::with_options(
                &plan,
                &ws,
                cfg.clone(),
                EngineOptions {
                    verify_lanes: 8,
                    ..Default::default()
                },
            )
            .unwrap();
            let dspark = DsparkModel::load_with_quant(
                &draft_path,
                plan.desc.n_layer,
                plan.desc.n_embd,
                plan.desc.n_vocab,
                512,
                2,
                quant,
            )
            .unwrap();
            assert_eq!(dspark.cfg.tap_layers, vec![0, 2]);
            let mut driver = DsparkDriver::new(&mut eng, dspark, 7).unwrap();
            driver.conf_thresh = 0.0; // full 7-token block

            let mut gen_toks = Vec::with_capacity(n_gen);
            let mut next = driver.prefill_batched(&eng, &pool, &pool, &prompt, 16);
            gen_toks.push(next);
            let mut step_out = Vec::new();
            while gen_toks.len() < n_gen {
                driver.step(&eng, &pool, next, &mut step_out);
                assert!(!step_out.is_empty());
                for &t in &step_out {
                    if gen_toks.len() < n_gen {
                        gen_toks.push(t);
                    }
                }
                next = *step_out.last().unwrap();
            }

            assert_eq!(
                gen_toks,
                base_toks,
                "DSpark ({}) diverged from plain autoregressive greedy decoding!",
                quant.name()
            );
            assert!(driver.stats.steps > 0);
            assert!(driver.stats.drafted > 0);

            // Also verify rewind() keeps KV in sync!
            let pos_before = eng.pos();
            driver.step(&eng, &pool, next, &mut step_out);
            driver.rewind(&eng, 1);
            assert_eq!(eng.pos(), pos_before + 1);
            assert_eq!(driver.model.kv_len(), pos_before + 1);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "requires local MiniCPM5-15B-A2.5B-Q4_K_M.gguf and MiniCPM5-15B-A2.5B-DSpark.gguf"]
    fn real_minicpm5_dspark_lossless_parity_and_acceptance() {
        let target_path = std::env::var("OXE_TEST_TARGET_GGUF").unwrap_or_else(|_| {
            "/mnt/data/models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-Q4_K_M.gguf".into()
        });
        let draft_path = std::env::var("OXE_TEST_DSPARK_GGUF").unwrap_or_else(|_| {
            "/mnt/data/models/MiniCPM5-15B-A2.5B-GGUF/MiniCPM5-15B-A2.5B-DSpark.gguf".into()
        });
        let target_path = Path::new(&target_path);
        let draft_path = Path::new(&draft_path);
        assert!(target_path.exists(), "missing {}", target_path.display());
        assert!(draft_path.exists(), "missing {}", draft_path.display());

        let n_threads = std::env::var("OXE_TEST_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(6usize);
        let n_gen = std::env::var("OXE_TEST_N_GEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(48usize);
        let cpus: Vec<usize> = (0..n_threads).collect();
        let pool = Pool::new(&cpus, std::time::Duration::from_micros(200)).unwrap();

        let opt = LoadOptions {
            threads: n_threads,
            progress: false,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(target_path, n_threads, 2048, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let cfg = EngineConfig {
            n_ctx: 2048,
            logits: true,
            trace: false,
            profile: false,
        };

        // Real MiniCPM5 chat prompt:
        // "<s><|im_start|>user\nWrite a Python function to compute Fibonacci numbers:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        let prompt_ids: Vec<u32> = vec![
            0, 130072, 8448, 220, 24934, 280, 21417, 1323, 317, 12167, 76712, 4330, 47, 130073,
            220, 130072, 130071, 220, 8, 130063, 9, 130063,
        ];

        // 1. Plain autoregressive greedy baseline
        let base_eng = Engine::new(plan, ws, cfg.clone()).unwrap();
        let t_base0 = Instant::now();
        let mut base_toks = Vec::with_capacity(n_gen);
        let mut tok = base_eng.prefill(&pool, &prompt_ids, 256).unwrap();
        let t_base_dec0 = Instant::now();
        base_toks.push(tok);
        while base_toks.len() < n_gen {
            tok = base_eng.step(&pool, tok);
            base_toks.push(tok);
        }
        let base_dec_s = t_base_dec0.elapsed().as_secs_f64();
        let base_tps = (n_gen - 1) as f64 / base_dec_s;
        eprintln!(
            "BASELINE plain decode: {} tokens in {:.1} ms ({:.2} tok/s), prefill {:.1} ms",
            n_gen,
            base_dec_s * 1e3,
            base_tps,
            (t_base_dec0 - t_base0).as_secs_f64() * 1e3
        );
        drop(base_eng);

        // 2. Test DSpark across Q8_0 (and optionally Q4_K / BF16 via env)
        let quant = DsparkQuant::from_env();
        let conf_thresh = std::env::var("OXE_DSPARK_CONF_THRESH")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.0);

        let mut eng = Engine::with_options(
            plan,
            ws,
            cfg,
            EngineOptions {
                verify_lanes: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let t_load0 = Instant::now();
        let mut dspark = DsparkModel::load_with_quant(
            draft_path,
            plan.desc.n_layer,
            plan.desc.n_embd,
            plan.desc.n_vocab,
            2048,
            n_threads,
            quant,
        )
        .unwrap();
        if let Some(rows) = dspark.apply_draft_vocab_from_env(target_path).unwrap() {
            eprintln!("DSPARK draft vocab restricted to {rows} rows");
        }
        let load_ms = t_load0.elapsed().as_secs_f64() * 1e3;
        let mut driver = DsparkDriver::new(&mut eng, dspark, 7).unwrap();
        driver.conf_thresh = conf_thresh;

        let mut gen_toks = Vec::with_capacity(n_gen);
        let mut next = driver.prefill_batched(&eng, &pool, &pool, &prompt_ids, 256);
        let t_dec0 = Instant::now();
        gen_toks.push(next);
        let mut step_out = Vec::new();
        while gen_toks.len() < n_gen {
            driver.step(&eng, &pool, next, &mut step_out);
            for &t in &step_out {
                if gen_toks.len() < n_gen {
                    gen_toks.push(t);
                }
            }
            next = *step_out.last().unwrap();
        }
        let dec_s = t_dec0.elapsed().as_secs_f64();
        let spec_tps = (n_gen - 1) as f64 / dec_s;
        let st = &driver.stats;
        let bb_pct = if driver.model.bb_rows_total > 0 {
            100.0 * driver.model.bb_rows_eval as f64 / driver.model.bb_rows_total as f64
        } else {
            0.0
        };
        eprintln!(
            "DSPARK ({}, conf_thresh={:.2}, load={:.1}ms): {} tokens in {:.1} ms ({:.2} tok/s, {:.2}x vs baseline)",
            quant.name(),
            conf_thresh,
            load_ms,
            n_gen,
            dec_s * 1e3,
            spec_tps,
            spec_tps / base_tps,
        );
        eprintln!(
            "  steps={} mean_draft={:.2} mean_accept={:.2}/7 tok/step={:.2} accepted_at={:?}",
            st.steps,
            st.mean_draft_len(),
            st.mean_accept(),
            st.tokens_per_step(),
            &st.accepted_at[..7],
        );
        eprintln!(
            "  avg draft={:.2}ms verify={:.2}ms inject={:.2}ms | Cauchy-Schwarz eval={:.3}% ({}/{})",
            st.draft_s * 1e3 / st.steps.max(1) as f64,
            st.verify_s * 1e3 / st.steps.max(1) as f64,
            st.inject_s * 1e3 / st.steps.max(1) as f64,
            bb_pct,
            driver.model.bb_rows_eval,
            driver.model.bb_rows_total,
        );

        assert_eq!(
            gen_toks, base_toks,
            "DSpark REAL MODEL greedy parity FAILED!"
        );
        assert!(
            st.mean_accept() >= 2.5,
            "DSpark acceptance too low ({:.2} < 2.5) — check target_layers/attn_norm/RoPE/conf_proj!",
            st.mean_accept()
        );
    }
}
