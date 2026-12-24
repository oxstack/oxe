//! Transformer geometry and execution features derived from GGUF.
use gguf::{GgmlType, Header, TensorInfo};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Qwen35Moe,
    Qwen35,
    MiniCpm5Moe,
    Nanbeige,
    Llama,
    Mixtral,
    Qwen2,
    Qwen3,
    Qwen3moe,
    Gemma2,
    Gemma3,
    Phi3,
    Glm4Moe,
    DeepSeek2,
    DeepSeek3,
    NemoChonk,
    HuggingFace(&'static str),
}

impl Arch {
    pub fn parse(s: &str) -> Option<Arch> {
        match s {
            "llama" => Some(Self::Llama),
            "mixtral" => Some(Self::Mixtral),
            "qwen2" => Some(Self::Qwen2),
            "qwen3" => Some(Self::Qwen3),
            "qwen3moe" => Some(Self::Qwen3moe),
            "gemma2" => Some(Self::Gemma2),
            "gemma3" => Some(Self::Gemma3),
            "phi3" => Some(Self::Phi3),
            "glm4moe" => Some(Self::Glm4Moe),
            "deepseek2" => Some(Self::DeepSeek2),
            "deepseek3" => Some(Self::DeepSeek3),
            "nemochonk" => Some(Self::NemoChonk),

            "qwen35moe" => Some(Arch::Qwen35Moe),
            "qwen35" => Some(Arch::Qwen35),
            "minicpm5_moe" => Some(Arch::MiniCpm5Moe),
            "nanbeige" => Some(Arch::Nanbeige),
            _ => crate::mlx::ARCHES
                .iter()
                .copied()
                .find(|&a| a == s)
                .map(Arch::HuggingFace),
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Mixtral => "mixtral",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Qwen3moe => "qwen3moe",
            Self::Gemma2 => "gemma2",
            Self::Gemma3 => "gemma3",
            Self::Phi3 => "phi3",
            Self::Glm4Moe => "glm4moe",
            Self::DeepSeek2 => "deepseek2",
            Self::DeepSeek3 => "deepseek3",
            Self::NemoChonk => "nemochonk",

            Arch::Qwen35Moe => "qwen35moe",
            Arch::Qwen35 => "qwen35",
            Arch::MiniCpm5Moe => "minicpm5_moe",
            Arch::Nanbeige => "nanbeige",
            Arch::HuggingFace(name) => name,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated delta-net (linear attention) mixer.
    Recurrent,
    /// Full softmax attention (every `full_attention_interval`-th layer, or all layers in `minicpm5_moe`).
    Attention,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    /// Dense SwiGLU FFN (`qwen35`, and leading dense blocks of `minicpm5_moe`).
    Dense,
    /// Sparse Mixture-of-Experts FFN (`qwen35moe`, and MoE blocks of `minicpm5_moe`).
    Moe,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertGating {
    /// Softmax over router logits (`qwen35moe`, `expert_gating_func = 1`).
    Softmax,
    /// Sigmoid over router logits (`minicpm5_moe`, `expert_gating_func = 2`).
    Sigmoid,
}

#[derive(Clone, Debug)]
pub struct Transformer {
    pub window: usize,
    pub local_layers: Vec<bool>,
    pub attention_scale: f32,
    pub local_base: f32,
    pub attention_cap: f32,
    pub final_cap: f32,
    pub gemma: bool,
    pub scaling: String,
    pub factor: f32,
    pub original_ctx: usize,
}

#[derive(Clone, Debug)]
pub struct ModelDesc {
    pub transformer: Option<Transformer>,
    pub arch: String,
    /// Target layers (MTP / nextn layers excluded).
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub ff_exp: usize,
    pub ff_shexp: usize,
    /// Dense FFN width (`feed_forward_length`, used on layers with [`FfnKind::Dense`]);
    /// 0 when no layer has a dense FFN.
    pub ff_dense: usize,
    pub ssm_conv_kernel: usize,
    /// Key head dim of the delta net (`ssm.state_size`).
    pub ssm_d_state: usize,
    /// Number of key heads (`ssm.group_count`).
    pub ssm_n_kheads: usize,
    /// Number of value heads (`ssm.time_step_rank`).
    pub ssm_n_vheads: usize,
    /// Value width (`ssm.inner_size`) = n_vheads * head_v_dim.
    pub ssm_d_inner: usize,
    pub rms_eps: f32,
    /// RoPE: rotated dims (`rope.dimension_count`), base, M-RoPE sections, IMRoPE flag, training context.
    pub n_rot: usize,
    pub rope_freq_base: f32,
    pub rope_attn_factor: f32,
    pub rope_sections: [i32; 4],
    pub is_imrope: bool,
    pub n_ctx_train: usize,
    pub layers: Vec<LayerKind>,
    /// Per-layer FFN kind (same length as `layers`).
    pub ffn_layers: Vec<FfnKind>,
    /// Per-head Q/K RMSNorm (`qwen35moe`/`qwen35` = true; `minicpm5_moe`/`nanbeige` = false).
    pub has_qk_norm: bool,
    /// Attention output gate present (`qwen35moe`/`qwen35`/`minicpm5_moe` = true; `nanbeige` = false).
    pub has_attn_gate: bool,
    /// Separate `attn_gate.weight` (`minicpm5_moe` = true) vs interleaved `[Q, gate]` in `attn_q.weight`.
    pub attn_gate_separate: bool,
    /// RoPE layout: `true` = NeoX split-half (`[ic, ic + n_rot/2]`), `false` = Llama interleaved (`[2*ic, 2*ic+1]`).
    pub rope_neox: bool,
    /// Physical GGUF transformer block count (`n_blocks == n_layer` for non-looped models;
    /// for looped `nanbeige`, `n_layer == n_blocks * num_loops` sharing `n_blocks` weight blocks).
    pub n_blocks: usize,
    /// Number of recurrent passes over the physical block stack (`1` for standard models; `2` for Nanbeige4.3-3B).
    pub num_loops: usize,
    /// Looped transformer flag (`nanbeige.skip_loop_final_norm`): when `false` and `num_loops > 1`,
    /// `output_norm` is applied after every non-final loop pass before entering the next loop.
    pub skip_loop_final_norm: bool,
    /// MoE router gating function.
    pub expert_gating: ExpertGating,
    /// Normalize top-k expert weights to sum to 1 before scaling.
    pub expert_weights_norm: bool,
    /// Multiply top-k expert weights by this factor (`minicpm5_moe`: `expert_weights_scale`, e.g. 3.66).
    pub expert_weights_scale: f32,
    /// Scalar gate on shared expert (`qwen35moe` = true; `minicpm5_moe`/`nanbeige` = false).
    pub has_shexp_gate: bool,
    /// Router selection bias `blk.L.exp_probs_b.bias` (`minicpm5_moe` = true).
    pub has_exp_probs_b: bool,
}

/// Accepted GGUF architecture names.
pub const ARCHES: [&str; 16] = [
    "glm4moe",
    "deepseek2",
    "deepseek3",
    "nemochonk",
    "llama",
    "mixtral",
    "qwen2",
    "qwen3",
    "qwen3moe",
    "gemma2",
    "gemma3",
    "phi3",
    "qwen35moe",
    "qwen35",
    "minicpm5_moe",
    "nanbeige",
];

impl ModelDesc {
    pub fn scale_embedding(&self, x: &mut [f32]) {
        if self.is_gemma() {
            let scale = (self.n_embd as f32).sqrt();
            for v in x {
                *v *= scale;
            }
        }
    }
    pub fn activate(&self, g: &[f32], u: &[f32], out: &mut [f32]) {
        if self.is_gemma() {
            for ((y, &x), &up) in out.iter_mut().zip(g).zip(u) {
                *y = 0.5 * x * (1. + (0.7978846 * x * (1. + 0.044715 * x * x)).tanh()) * up;
            }
        } else {
            kernels_sys::ops::swiglu(g, u, out);
        }
    }
    pub fn is_gemma(&self) -> bool {
        self.transformer.as_ref().is_some_and(|t| t.gemma)
    }
    pub fn window(&self, l: usize) -> usize {
        let Some(t) = &self.transformer else { return 0 };
        if t.local_layers.get(l).copied().unwrap_or(false) {
            t.window
        } else {
            0
        }
    }
    pub fn custom_attention(&self) -> bool {
        self.transformer.as_ref().is_some_and(|t| {
            t.window > 0
                || t.attention_cap > 0.
                || t.attention_scale != (self.head_dim as f32).sqrt().recip()
        })
    }
    pub fn cap_logits(&self, x: &mut [f32]) {
        if let Some(t) = &self.transformer {
            if t.final_cap > 0. {
                for v in x {
                    *v = t.final_cap * (*v / t.final_cap).tanh();
                }
            }
        }
    }
    /// Typed architecture kind.
    #[inline]
    pub fn arch_kind(&self) -> Arch {
        Arch::parse(&self.arch).expect("validated architecture")
    }
    /// Physical GGUF block index for logical layer `il` (`il % n_blocks` for looped models).
    #[inline]
    pub fn phys_block(&self, il: usize) -> usize {
        il % self.n_blocks
    }
    /// True iff logical layer `il` ends a non-final loop pass and must apply `output_norm`
    /// before entering the next loop (`num_loops > 1 && !skip_loop_final_norm`).
    #[inline]
    #[expect(clippy::manual_is_multiple_of)]
    pub fn inter_loop_norm_after(&self, il: usize) -> bool {
        self.num_loops > 1
            && !self.skip_loop_final_norm
            && (il + 1) % self.n_blocks == 0
            && il + 1 < self.n_layer
    }
    /// A fully-dense FFN model (`qwen35`): no router, no experts on any layer.
    pub fn is_dense(&self) -> bool {
        self.n_expert == 0
    }
    /// Whether layer `il` uses a dense FFN rather than MoE.
    pub fn layer_is_dense(&self, il: usize) -> bool {
        self.ffn_layers[il] == FfnKind::Dense
    }
    /// Whether any layer uses a dense FFN.
    pub fn has_dense_ffn(&self) -> bool {
        self.ffn_layers.contains(&FfnKind::Dense)
    }
    /// Whether any layer uses a MoE FFN.
    pub fn has_moe_ffn(&self) -> bool {
        self.ffn_layers.contains(&FfnKind::Moe)
    }
    pub fn ssm_head_v_dim(&self) -> usize {
        self.ssm_d_inner.checked_div(self.ssm_n_vheads).unwrap_or(0)
    }
    /// Channels of the causal conv (q, k, v concatenated) = rows of `attn_qkv`.
    pub fn ssm_conv_channels(&self) -> usize {
        self.ssm_d_inner + 2 * self.ssm_n_kheads * self.ssm_d_state
    }
    /// f32 recurrent state per recurrent layer: conv state + delta-rule S (bytes).
    pub fn recurrent_state_bytes_per_layer(&self) -> usize {
        if self.ssm_conv_kernel == 0 {
            0
        } else {
            4 * ((self.ssm_conv_kernel - 1) * self.ssm_conv_channels()
                + self.ssm_d_state * self.ssm_d_inner)
        }
    }
    /// f16 K+V bytes per cached position per attention layer.
    pub fn kv_bytes_per_pos_per_layer(&self) -> usize {
        2 * 2 * self.n_head_kv * self.head_dim
    }
    pub fn n_recurrent(&self) -> usize {
        self.layers
            .iter()
            .filter(|k| **k == LayerKind::Recurrent)
            .count()
    }
    pub fn n_attention(&self) -> usize {
        self.layers
            .iter()
            .filter(|k| **k == LayerKind::Attention)
            .count()
    }

    pub fn from_header(h: &Header) -> Result<ModelDesc, String> {
        let arch = h
            .architecture()
            .ok_or("no general.architecture")?
            .to_string();
        if arch == "nemochonk" {
            return Err("nemochonk requires the dedicated nemoexp descriptor".into());
        }
        if !ARCHES.contains(&arch.as_str()) {
            return Err(format!("architecture {arch} is not supported"));
        }
        let rope_attn_factor = match h.get(&format!("{arch}.rope.scaling.attn_factor")) {
            None => 1.,
            Some(v) => v
                .as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite() && *x > 0.)
                .ok_or_else(|| format!("bad {arch}.rope.scaling.attn_factor"))?,
        };
        let u = |k: &str| -> Result<usize, String> {
            h.get(&format!("{arch}.{k}"))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .ok_or(format!("missing {arch}.{k}"))
        };
        let u_or_uniform_arr = |k: &str| -> Result<usize, String> {
            match h.get(&format!("{arch}.{k}")) {
                Some(gguf::Value::Array(a)) if !a.is_empty() => {
                    let first = a[0]
                        .as_u64()
                        .ok_or_else(|| format!("bad {arch}.{k} array"))?
                        as usize;
                    if a.iter().any(|v| v.as_u64() != Some(first as u64)) {
                        return Err(format!(
                            "{arch}.{k} must be uniform across layers (got {a:?})"
                        ));
                    }
                    Ok(first)
                }
                Some(v) => v
                    .as_u64()
                    .map(|v| v as usize)
                    .ok_or_else(|| format!("missing {arch}.{k}")),
                None => Err(format!("missing {arch}.{k}")),
            }
        };
        let eps = h
            .get(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .and_then(|v| v.as_f64())
            .ok_or("missing rms eps")? as f32;
        let output = h.tensor("output.weight").ok_or("no output.weight")?;
        if output.shape.len() != 2 {
            return Err("expected a matrix output head".into());
        }
        let d = if !matches!(
            arch.as_str(),
            "nanbeige" | "minicpm5_moe" | "qwen35" | "qwen35moe"
        ) {
            let n_layer = h.nextn()?.map_or(u("block_count")?, |m| m.first);
            let nextn_moe = matches!(arch.as_str(), "glm4moe" | "deepseek2" | "deepseek3");
            if nextn_moe {
                // Only expanded GQA projections use this backend. Never interpret
                // a latent KV projection as independent K and V matrices.
                if h.tensor("blk.0.attn_kv_a_mqa.weight").is_some()
                    || u("attention.kv_lora_rank").is_ok_and(|v| v != 0)
                {
                    return Err(format!("{arch}: compressed MLA attention is unsupported"));
                }
                if u("expert_group_count").unwrap_or(1) > 1 {
                    return Err(format!("{arch}: grouped expert selection is unsupported"));
                }
            }
            let n_embd = u("embedding_length")?;
            let n_head = u("attention.head_count")?;
            let n_head_kv = u("attention.head_count_kv").unwrap_or(n_head);
            let head_dim = u("attention.key_length")
                .unwrap_or(n_embd.checked_div(n_head).ok_or("zero heads")?);
            let n_rot = u("rope.dimension_count").unwrap_or(head_dim);
            let n_ctx_train = u("context_length")?;
            let n_vocab = output.shape[1] as usize;
            if !(1..=1024).contains(&n_layer)
                || !(1..=65536).contains(&n_embd)
                || !(1..=1024).contains(&n_head)
                || !(1..=1024).contains(&head_dim)
                || n_head_kv > n_head
                || n_rot == 0
                || u("attention.value_length").unwrap_or(head_dim) != head_dim
                || !(1..=1048576).contains(&n_vocab)
                || output.shape[0] != n_embd as u64
                || h.tensor("token_embd.weight")
                    .is_none_or(|t| t.shape != output.shape)
            {
                return Err("invalid transformer geometry".into());
            }
            let get = |k: &str| h.get(&format!("{arch}.{k}"));
            let float = |k: &str, default: f32| {
                get(k)
                    .and_then(|v| v.as_f64())
                    .map_or(default, |v| v as f32)
            };
            let n_expert = u("expert_count").unwrap_or(0);
            let moe = n_expert > 0;
            let lead = u("leading_dense_block_count").unwrap_or(if moe { 0 } else { n_layer });
            if n_expert > 1024
                || lead > n_layer
                || moe != (lead < n_layer)
                || (!moe && matches!(arch.as_str(), "mixtral" | "qwen3moe"))
            {
                return Err("invalid MoE geometry".into());
            }
            let ff_dense = if lead > 0 {
                u_or_uniform_arr("feed_forward_length")?
            } else {
                0
            };
            let ff_exp = if moe {
                u_or_uniform_arr("expert_feed_forward_length")
                    .or_else(|_| u_or_uniform_arr("feed_forward_length"))?
            } else {
                0
            };
            let ff_shexp = u("expert_shared_feed_forward_length").unwrap_or(
                ff_exp
                    .checked_mul(u("expert_shared_count").unwrap_or(0))
                    .ok_or("shared width overflow")?,
            );
            if ff_dense.max(ff_exp).max(ff_shexp) > 262144 || (moe && ff_exp == 0) {
                return Err("bad FFN width".into());
            }
            let rope_freq_base = float("rope.freq_base", 10000.);
            let gemma = matches!(arch.as_str(), "gemma2" | "gemma3");
            let scaling = get("rope.scaling.type")
                .and_then(|v| v.as_str())
                .unwrap_or("none")
                .to_owned();
            let factor = float("rope.scaling.factor", 1.);
            if !matches!(
                scaling.as_str(),
                "none" | "linear" | "yarn" | "llama3" | "longrope"
            ) || !factor.is_finite()
                || factor <= 0.
                || !rope_freq_base.is_finite()
                || rope_freq_base <= 1.
            {
                return Err("unsupported RoPE scaling".into());
            }
            let pattern = "attention.sliding_window_pattern";
            let local_layers = match get(pattern) {
                Some(gguf::Value::Array(v)) if v.len() == n_layer => v
                    .iter()
                    .map(|x| {
                        x.as_bool()
                            .or_else(|| x.as_u64().map(|n| n != 0))
                            .ok_or("bad sliding window pattern")
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                Some(gguf::Value::Array(_)) => return Err("sliding window pattern length".into()),
                _ => {
                    let period = u(pattern).unwrap_or(match arch.as_str() {
                        "gemma2" => 2,
                        "gemma3" => 6,
                        _ => 0,
                    });
                    (1..=n_layer)
                        .map(|i| period == 0 || !i.is_multiple_of(period))
                        .collect()
                }
            };
            let scale_dim = if matches!((arch.as_str(), n_layer), ("gemma2", 46) | ("gemma3", 62)) {
                n_embd / n_head
            } else {
                head_dim
            };
            let transformer = Some(Transformer {
                window: u("attention.sliding_window").unwrap_or(if arch == "gemma2" {
                    4096
                } else {
                    0
                }),
                local_layers,
                attention_scale: 1. / (scale_dim as f32).sqrt(),
                local_base: float(
                    "rope.freq_base_swa",
                    if arch == "gemma3" {
                        10000.
                    } else {
                        rope_freq_base
                    },
                ),
                attention_cap: float("attn_logit_softcapping", 0.),
                final_cap: float("final_logit_softcapping", 0.),
                gemma,
                scaling,
                factor,
                original_ctx: u("rope.scaling.original_context_length").unwrap_or(n_ctx_train),
            });
            ModelDesc {
                transformer,
                n_layer,
                n_embd,
                n_vocab,
                n_head,
                n_head_kv,
                head_dim,
                n_expert,
                n_expert_used: if moe { u("expert_used_count")? } else { 0 },
                ff_dense,
                ff_exp,
                ff_shexp,
                ssm_conv_kernel: 0,
                ssm_d_state: 0,
                ssm_n_kheads: 0,
                ssm_n_vheads: 0,
                ssm_d_inner: 0,
                rms_eps: eps,
                n_rot,
                rope_freq_base,
                rope_attn_factor,
                rope_sections: [(n_rot / 2) as i32, 0, 0, 0],
                is_imrope: false,
                n_ctx_train,
                layers: vec![LayerKind::Attention; n_layer],
                ffn_layers: (0..n_layer)
                    .map(|i| {
                        if i < lead {
                            FfnKind::Dense
                        } else {
                            FfnKind::Moe
                        }
                    })
                    .collect(),
                has_qk_norm: matches!(arch.as_str(), "qwen3" | "qwen3moe" | "gemma3")
                    || nextn_moe && h.tensor("blk.0.attn_q_norm.weight").is_some(),
                has_attn_gate: false,
                attn_gate_separate: false,
                rope_neox: !matches!(arch.as_str(), "llama" | "mixtral"),
                n_blocks: n_layer,
                num_loops: 1,
                skip_loop_final_norm: true,
                expert_gating: if nextn_moe {
                    match u("expert_gating_func").unwrap_or(2) {
                        0 | 2 => ExpertGating::Sigmoid,
                        1 => ExpertGating::Softmax,
                        _ => return Err("unsupported NextN router".into()),
                    }
                } else {
                    ExpertGating::Softmax
                },
                expert_weights_norm: get("expert_weights_norm")
                    .or_else(|| get("norm_top_k_prob"))
                    .and_then(|v| v.as_bool())
                    .unwrap_or(true),
                expert_weights_scale: float("expert_weights_scale", 1.),
                has_shexp_gate: ff_shexp > 0
                    && h.tensor(&format!("blk.{lead}.ffn_gate_inp_shexp.weight"))
                        .is_some(),
                has_exp_probs_b: nextn_moe
                    && moe
                    && h.tensor(&format!("blk.{lead}.exp_probs_b.bias")).is_some(),
                arch,
            }
        } else if arch == "nanbeige" {
            let n_blocks = u("block_count")?;
            let num_loops = u("num_loops").unwrap_or(1);
            if n_blocks == 0 || num_loops == 0 {
                return Err(format!(
                    "nanbeige requires block_count >= 1 and num_loops >= 1 (got {n_blocks}, {num_loops})"
                ));
            }
            let n_layer = n_blocks
                .checked_mul(num_loops)
                .ok_or("nanbeige block_count * num_loops overflow")?;
            let n_embd = u("embedding_length")?;
            let n_head = u("attention.head_count")?;
            let n_head_kv = u("attention.head_count_kv")?;
            let head_dim = u("attention.key_length").unwrap_or(n_embd / n_head);
            if let Ok(vd) = u("attention.value_length") {
                if vd != head_dim {
                    return Err(format!(
                        "nanbeige requires equal key_length ({head_dim}) and value_length ({vd})"
                    ));
                }
            }
            let n_rot = u("rope.dimension_count").unwrap_or(head_dim);
            let skip_loop_final_norm = h
                .get(&format!("{arch}.skip_loop_final_norm"))
                .and_then(|v| v.as_bool().or_else(|| v.as_u64().map(|x| x != 0)))
                .unwrap_or(false);
            ModelDesc {
                transformer: None,
                n_layer,
                n_embd,
                n_vocab: output.shape[1] as usize,
                n_head,
                n_head_kv,
                head_dim,
                n_expert: 0,
                n_expert_used: 0,
                ff_exp: 0,
                ff_shexp: 0,
                ff_dense: u("feed_forward_length")?,
                ssm_conv_kernel: 0,
                ssm_d_state: 0,
                ssm_n_kheads: 0,
                ssm_n_vheads: 0,
                ssm_d_inner: 0,
                rms_eps: eps,
                n_rot,
                rope_freq_base: h
                    .get(&format!("{arch}.rope.freq_base"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(10_000.0) as f32,
                rope_attn_factor,
                rope_sections: [(n_rot / 2) as i32, 0, 0, 0],
                is_imrope: false,
                n_ctx_train: u("context_length")?,
                layers: vec![LayerKind::Attention; n_layer],
                ffn_layers: vec![FfnKind::Dense; n_layer],
                has_qk_norm: false,
                has_attn_gate: false,
                attn_gate_separate: false,
                rope_neox: false,
                n_blocks,
                num_loops,
                skip_loop_final_norm,
                expert_gating: ExpertGating::Softmax,
                expert_weights_norm: true,
                expert_weights_scale: 1.0,
                has_shexp_gate: false,
                has_exp_probs_b: false,
                arch,
            }
        } else if arch == "minicpm5_moe" {
            let n_layer = u("block_count")?;
            let leading_dense = u("leading_dense_block_count").unwrap_or(0);
            if leading_dense > n_layer {
                return Err(format!(
                    "leading_dense_block_count {leading_dense} > block_count {n_layer}"
                ));
            }
            let head_dim = u("attention.key_length")?;
            if let Ok(vd) = u("attention.value_length") {
                if vd != head_dim {
                    return Err(format!(
                        "minicpm5_moe requires equal key_length ({head_dim}) and value_length ({vd})"
                    ));
                }
            }
            let has_moe = leading_dense < n_layer;
            let ff_exp = if has_moe {
                u_or_uniform_arr("expert_feed_forward_length")?
            } else {
                0
            };
            let n_expert_shared = if has_moe {
                u("expert_shared_count").unwrap_or(0)
            } else {
                0
            };
            if has_moe && n_expert_shared == 0 {
                return Err("minicpm5_moe requires expert_shared_count >= 1".into());
            }
            let gating_code = u("expert_gating_func").unwrap_or(2);
            let expert_gating = match gating_code {
                0 | 2 => ExpertGating::Sigmoid,
                1 => ExpertGating::Softmax,
                x => {
                    return Err(format!(
                    "minicpm5_moe: unsupported expert_gating_func {x} (only 1=softmax, 2=sigmoid)"
                ))
                }
            };
            let expert_weights_norm = h
                .get(&format!("{arch}.expert_weights_norm"))
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let expert_weights_scale = h
                .get(&format!("{arch}.expert_weights_scale"))
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32;
            let n_rot = u("rope.dimension_count")?;
            let ffn_layers = (0..n_layer)
                .map(|il| {
                    if il < leading_dense {
                        FfnKind::Dense
                    } else {
                        FfnKind::Moe
                    }
                })
                .collect();
            ModelDesc {
                transformer: None,
                n_layer,
                n_embd: u("embedding_length")?,
                n_vocab: output.shape[1] as usize,
                n_head: u("attention.head_count")?,
                n_head_kv: u("attention.head_count_kv")?,
                head_dim,
                n_expert: if has_moe { u("expert_count")? } else { 0 },
                n_expert_used: if has_moe { u("expert_used_count")? } else { 0 },
                ff_exp,
                ff_shexp: ff_exp * n_expert_shared,
                ff_dense: if leading_dense > 0 {
                    u("feed_forward_length")?
                } else {
                    0
                },
                ssm_conv_kernel: 0,
                ssm_d_state: 0,
                ssm_n_kheads: 0,
                ssm_n_vheads: 0,
                ssm_d_inner: 0,
                rms_eps: eps,
                n_rot,
                rope_freq_base: h
                    .get(&format!("{arch}.rope.freq_base"))
                    .and_then(|v| v.as_f64())
                    .ok_or("missing rope.freq_base")? as f32,
                rope_attn_factor,
                rope_sections: [(n_rot / 2) as i32, 0, 0, 0],
                is_imrope: false,
                n_ctx_train: u("context_length")?,
                layers: vec![LayerKind::Attention; n_layer],
                ffn_layers,
                has_qk_norm: false,
                has_attn_gate: true,
                attn_gate_separate: true,
                rope_neox: true,
                n_blocks: n_layer,
                num_loops: 1,
                skip_loop_final_norm: true,
                expert_gating,
                expert_weights_norm,
                expert_weights_scale,
                has_shexp_gate: false,
                has_exp_probs_b: has_moe,
                arch,
            }
        } else {
            let dense = arch == "qwen35";
            let block_count = u("block_count")?;
            let n_layer = h.nextn()?.map_or(block_count, |m| m.first);
            if !(1..=1024).contains(&n_layer) {
                return Err("invalid block_count".into());
            }
            let interval = u("full_attention_interval")?;
            if interval == 0 {
                return Err("zero attention interval".into());
            }
            let mut layers = Vec::with_capacity(n_layer);
            for il in 0..n_layer {
                let rec = h.tensor(&format!("blk.{il}.ssm_a")).is_some();
                let att = h.tensor(&format!("blk.{il}.attn_q.weight")).is_some();
                let kind = match (rec, att) {
                    (true, false) => LayerKind::Recurrent,
                    (false, true) => LayerKind::Attention,
                    _ => {
                        return Err(format!(
                            "layer {il}: cannot classify (ssm_a {rec}, attn_q {att})"
                        ))
                    }
                };
                // llama.cpp qwen35moe: recurrent iff (il + 1) % interval != 0
                let expect = if (il + 1) % interval != 0 {
                    LayerKind::Recurrent
                } else {
                    LayerKind::Attention
                };
                if kind != expect {
                    return Err(format!(
                        "layer {il}: tensors say {kind:?}, full_attention_interval says {expect:?}"
                    ));
                }
                layers.push(kind);
            }
            let ffn_layers = vec![if dense { FfnKind::Dense } else { FfnKind::Moe }; n_layer];
            ModelDesc {
                transformer: None,
                n_layer,
                n_embd: u("embedding_length")?,
                n_vocab: output.shape[1] as usize,
                n_head: u("attention.head_count")?,
                n_head_kv: u("attention.head_count_kv")?,
                head_dim: u("attention.key_length")?,
                n_expert: if dense { 0 } else { u("expert_count")? },
                n_expert_used: if dense { 0 } else { u("expert_used_count")? },
                ff_exp: if dense {
                    0
                } else {
                    u("expert_feed_forward_length")?
                },
                ff_shexp: if dense {
                    0
                } else {
                    u("expert_shared_feed_forward_length")?
                },
                ff_dense: if dense { u("feed_forward_length")? } else { 0 },
                ssm_conv_kernel: u("ssm.conv_kernel")?,
                ssm_d_state: u("ssm.state_size")?,
                ssm_n_kheads: u("ssm.group_count")?,
                ssm_n_vheads: u("ssm.time_step_rank")?,
                ssm_d_inner: u("ssm.inner_size")?,
                rms_eps: eps,
                n_rot: u("rope.dimension_count")?,
                rope_freq_base: h
                    .get(&format!("{arch}.rope.freq_base"))
                    .and_then(|v| v.as_f64())
                    .ok_or("missing rope.freq_base")? as f32,
                rope_attn_factor,
                rope_sections: {
                    let mut s = [0i32; 4];
                    match h.get(&format!("{arch}.rope.dimension_sections")) {
                        Some(gguf::Value::Array(a)) => {
                            for (i, v) in a.iter().take(4).enumerate() {
                                s[i] = v.as_f64().ok_or("bad rope section")? as i32;
                            }
                        }
                        _ => {
                            return Err(
                                "missing rope.dimension_sections (qwen35moe uses IMRoPE)".into()
                            )
                        }
                    }
                    s
                },
                is_imrope: true,
                n_ctx_train: u("context_length")?,
                layers,
                ffn_layers,
                has_qk_norm: true,
                has_attn_gate: true,
                attn_gate_separate: false,
                rope_neox: true,
                n_blocks: n_layer,
                num_loops: 1,
                skip_loop_final_norm: true,
                expert_gating: ExpertGating::Softmax,
                expert_weights_norm: true,
                expert_weights_scale: 1.0,
                has_shexp_gate: !dense,
                has_exp_probs_b: false,
                arch,
            }
        };
        if d.has_dense_ffn() && d.ff_dense == 0 {
            return Err(format!("{}.feed_forward_length is 0", d.arch));
        }
        d.check(h)?;
        Ok(d)
    }

    fn check_transformer(&self, h: &Header, t: &Transformer) -> Result<(), String> {
        if !self.rms_eps.is_finite()
            || self.rms_eps <= 0.
            || t.original_ctx == 0
            || !t.local_base.is_finite()
            || t.local_base <= 1.
            || !t.attention_scale.is_finite()
            || [t.attention_cap, t.final_cap]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.)
            || self.n_expert_used > 64
            || self.n_head * self.head_dim > 65536
            || !self.head_dim.is_multiple_of(8)
        {
            return Err("invalid transformer parameters".into());
        }
        let vector = |name: &str, n: usize, required: bool| -> Result<(), String> {
            match h.tensor(name) {
                None if !required => Ok(()),
                Some(v) if v.ty == GgmlType::F32 && v.shape == [n as u64] => Ok(()),
                _ => Err(format!("expected {name} F32 [{n}]")),
            }
        };
        let e = self.n_embd;
        vector("output_norm.weight", e, true)?;
        for name in [
            "rope_freqs.weight",
            "rope_factors_short.weight",
            "rope_factors_long.weight",
        ] {
            vector(name, self.n_rot / 2, false)?;
        }
        for name in ["output.weight", "token_embd.weight"] {
            if h.tensor(name).and_then(|v| qtype(v.ty)).is_none() {
                return Err(format!("{name} requires quantized rows"));
            }
        }
        for l in 0..self.n_layer {
            let p = |name: &str| format!("blk.{l}.{name}");
            for name in ["attn_norm.weight", "ffn_norm.weight"] {
                vector(&p(name), e, true)?;
            }
            for name in ["post_attention_norm.weight", "post_ffw_norm.weight"] {
                vector(&p(name), e, false)?;
            }
            for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                vector(&p(name), self.head_dim, self.has_qk_norm)?;
            }
            for (name, heads) in [
                ("attn_q.bias", self.n_head),
                ("attn_k.bias", self.n_head_kv),
                ("attn_v.bias", self.n_head_kv),
            ] {
                vector(&p(name), heads * self.head_dim, false)?;
            }
            if self.layer_is_dense(l) {
                continue;
            }
            let matrix = |name: &str, dims: &[usize]| -> Result<(), String> {
                let tensor = h
                    .tensor(&p(name))
                    .ok_or_else(|| format!("missing {}", p(name)))?;
                if !tensor
                    .shape
                    .iter()
                    .copied()
                    .eq(dims.iter().map(|&v| v as u64))
                    || (name != "ffn_gate_inp.weight" && qtype(tensor.ty).is_none())
                {
                    return Err(format!("bad {}", p(name)));
                }
                Ok(())
            };
            let f = self.ff_exp;
            let n = self.n_expert;
            if self.has_exp_probs_b {
                vector(&p("exp_probs_b.bias"), n, true)?;
            }
            matrix("ffn_gate_inp.weight", &[e, n])?;
            for name in ["ffn_gate_exps.weight", "ffn_up_exps.weight"] {
                matrix(name, &[e, f, n])?;
            }
            matrix("ffn_down_exps.weight", &[f, e, n])?;
            if self.ff_shexp > 0 {
                for name in ["ffn_gate_shexp.weight", "ffn_up_shexp.weight"] {
                    matrix(name, &[e, self.ff_shexp])?;
                }
                matrix("ffn_down_shexp.weight", &[self.ff_shexp, e])?;
                vector(&p("ffn_gate_inp_shexp.weight"), e, self.has_shexp_gate)?;
            }
        }
        Ok(())
    }

    /// Shape cross-checks between metadata and tensors (what the plan relies on).
    #[expect(clippy::manual_is_multiple_of)]
    fn check(&self, h: &Header) -> Result<(), String> {
        if let Some(t) = &self.transformer {
            self.check_transformer(h, t)?;
        }
        let shape = |n: &str| {
            h.tensor(n)
                .map(|t| t.shape.clone())
                .ok_or(format!("missing tensor {n}"))
        };
        let e = self.n_embd as u64;
        for il in 0..self.n_blocks {
            let kind = &self.layers[il];
            let p = |s: &str| format!("blk.{il}.{s}");
            match kind {
                LayerKind::Recurrent => {
                    if shape(&p("attn_qkv.weight"))? != vec![e, self.ssm_conv_channels() as u64] {
                        return Err(format!("layer {il}: attn_qkv shape"));
                    }
                    if shape(&p("ssm_out.weight"))? != vec![self.ssm_d_inner as u64, e] {
                        return Err(format!("layer {il}: ssm_out shape"));
                    }
                }
                LayerKind::Attention => {
                    let aw = (self.n_head * self.head_dim) as u64;
                    let kvw = (self.n_head_kv * self.head_dim) as u64;
                    if !self.has_attn_gate {
                        if shape(&p("attn_q.weight"))? != vec![e, aw] {
                            return Err(format!("layer {il}: attn_q shape (expected [{e}, {aw}])"));
                        }
                        if shape(&p("attn_k.weight"))? != vec![e, kvw] {
                            return Err(format!("layer {il}: attn_k shape"));
                        }
                        if shape(&p("attn_v.weight"))? != vec![e, kvw] {
                            return Err(format!("layer {il}: attn_v shape"));
                        }
                        if shape(&p("attn_output.weight"))? != vec![aw, e] {
                            return Err(format!("layer {il}: attn_output shape"));
                        }
                    } else if self.attn_gate_separate {
                        if shape(&p("attn_q.weight"))? != vec![e, aw] {
                            return Err(format!("layer {il}: attn_q shape (expected [{e}, {aw}])"));
                        }
                        if shape(&p("attn_gate.weight"))? != vec![e, aw] {
                            return Err(format!(
                                "layer {il}: attn_gate shape (expected [{e}, {aw}])"
                            ));
                        }
                        if shape(&p("attn_k.weight"))? != vec![e, kvw] {
                            return Err(format!("layer {il}: attn_k shape"));
                        }
                        if shape(&p("attn_v.weight"))? != vec![e, kvw] {
                            return Err(format!("layer {il}: attn_v shape"));
                        }
                        if shape(&p("attn_output.weight"))? != vec![aw, e] {
                            return Err(format!("layer {il}: attn_output shape"));
                        }
                    } else if shape(&p("attn_q.weight"))? != vec![e, 2 * aw] {
                        return Err(format!(
                            "layer {il}: attn_q shape (expected q + gate per head)"
                        ));
                    }
                }
            }
            if self.layer_is_dense(il) {
                let ff = self.ff_dense as u64;
                for (t, want) in [
                    ("ffn_gate.weight", vec![e, ff]),
                    ("ffn_up.weight", vec![e, ff]),
                    ("ffn_down.weight", vec![ff, e]),
                ] {
                    if shape(&p(t))? != want {
                        return Err(format!("layer {il}: {t} shape (dense FFN {ff})"));
                    }
                }
            } else {
                if shape(&p("ffn_gate_exps.weight"))?
                    != vec![e, self.ff_exp as u64, self.n_expert as u64]
                {
                    return Err(format!("layer {il}: ffn_gate_exps shape"));
                }
                if self.has_exp_probs_b
                    && shape(&p("exp_probs_b.bias"))? != vec![self.n_expert as u64]
                {
                    return Err(format!("layer {il}: exp_probs_b.bias shape"));
                }
            }
        }
        // OXE-TOPK-EQ-N: every expert may be used (k == n selects all, the routing weights stay
        // softmax/sigmoid + normalisation); more than there are is a malformed GGUF, refused here.
        // The dense FFN runs in 256-row blocks (one activation block of the down projection).
        if self.has_dense_ffn() && self.ff_dense % kernels_sys::QK_K != 0 {
            return Err("dense FFN width must be a multiple of 256".into());
        }
        if self.has_moe_ffn() {
            if self.n_expert == 0 || self.n_expert_used == 0 || self.n_expert_used > self.n_expert {
                return Err(format!(
                    "expert_used_count {} must be between 1 and expert_count {}",
                    self.n_expert_used, self.n_expert
                ));
            }
            if self.ff_exp % kernels_sys::QK_K != 0 || self.ff_shexp % kernels_sys::QK_K != 0 {
                return Err(
                    "expert FFN width must be a multiple of 256 (one activation block per MoE unit)"
                        .into(),
                );
            }
        }
        if self.n_head_kv == 0 || self.n_head % self.n_head_kv != 0 {
            return Err("head counts do not divide".into());
        }
        if self.n_recurrent() > 0 {
            if self.ssm_n_kheads == 0 || self.ssm_n_vheads % self.ssm_n_kheads != 0 {
                return Err("ssm head counts do not divide".into());
            }
            if self.ssm_d_state != self.ssm_head_v_dim() {
                return Err(
                    "delta-net head_k_dim != head_v_dim (the fused GDN op requires S_k == S_v)"
                        .into(),
                );
            }
        }
        if self.n_rot > self.head_dim || self.n_rot % 2 != 0 {
            return Err("bad rope.dimension_count".into());
        }
        Ok(())
    }
}

/// How a tensor contributes to per-token decode traffic (same roles as model_inspect.py).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Read in full every token.
    Dense,
    /// Routed expert tensor: `n_expert_used / n_expert` of it per token.
    Expert,
    /// Token embedding: one row per token.
    Embedding,
    /// MTP / nextn layer: not read during plain decode.
    Mtp,
}

pub fn role(t: &TensorInfo, desc: &ModelDesc) -> Role {
    if let Some(rest) = t.name.strip_prefix("blk.") {
        let il: usize = rest
            .split('.')
            .next()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        if il >= desc.n_blocks || t.name.contains(".nextn.") {
            return Role::Mtp;
        }
    }
    if t.name.contains("_exps") {
        Role::Expert
    } else if t.name.starts_with("token_embd.") {
        Role::Embedding
    } else {
        Role::Dense
    }
}

/// Is this a matmul weight the kernel set can run, and with which kernel?
pub fn qtype(ty: GgmlType) -> Option<kernels_sys::QType> {
    match ty {
        GgmlType::Q2_K => Some(kernels_sys::QType::Q2K),
        GgmlType::IQ2_XXS => Some(kernels_sys::QType::Iq2Xxs),
        GgmlType::IQ2_XS => Some(kernels_sys::QType::Iq2Xs),
        GgmlType::IQ3_XXS => Some(kernels_sys::QType::Iq3Xxs),
        GgmlType::IQ1_S => Some(kernels_sys::QType::Iq1S),
        GgmlType::IQ3_S => Some(kernels_sys::QType::Iq3S),
        GgmlType::IQ2_S => Some(kernels_sys::QType::Iq2S),
        GgmlType::Q3_K => Some(kernels_sys::QType::Q3K),
        GgmlType::Q4_K => Some(kernels_sys::QType::Q4K),
        GgmlType::Q5_K => Some(kernels_sys::QType::Q5K),
        GgmlType::Q6_K => Some(kernels_sys::QType::Q6K),
        GgmlType::Q8_0 => Some(kernels_sys::QType::Q8_0),
        _ => None,
    }
}

#[test]
fn recognizes_nemochonk() {
    assert_eq!(Arch::parse("nemochonk"), Some(Arch::NemoChonk));
    assert!(ARCHES.contains(&Arch::NemoChonk.as_str()));
}
