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
//! 2. **Lazy deferred incremental context KV injection**:
//!    - Target tapped hidden states from decode/verify steps are queued in `pending_taps` (`0.00 ms`
//!      on consecutive SAM bypass steps) and flushed lazily inside the SAME single `pool.run_job`
//!      right before `draft_block`:
//!    - `inp_g = rms_norm(fc.weight @ concat(x2[target_layers]), enc.output_norm.weight, eps)`
//!    - For each draft layer `l = 0..n_layer` (sharing ONE fused activation quantization of `inp_g`):
//!      `K_ctx = rope_neox(rms_norm(wk @ inp_g, attn_k_norm), pos)`
//!      `V_ctx = wv @ inp_g`
//!      stored as FP16 in the draft KV cache at position `pos`.
//!
//! 3. **Single-job zero-alloc bidirectional block forward (`B = block_size = 7`, `m_pad = 8`)**:
//!    - ALL 5 dense draft layers + `output_norm` + 2-slice `Q4_K_8x8` `lm_head` + parallel Top-64
//!      candidate extraction + NEON `vbfdotq_f32` Markov rerank execute inside **ONE persistent
//!      `pool.run_job`** synchronized with `ctx.barrier()`.
//!    - All scratch buffers are preallocated once to `m_pad = 8` (ZERO per-step heap allocations,
//!      ZERO `pad_out` copies), with fused QKV and Gate+Up activation quantization and L1-hot
//!      fused SwiGLU + residual adds.
//!
//! 4. **2-Slice Session-Adaptive Hot `DRAFT_VOCAB` (`Q4_K_8x8`) + Top-64 NEON Markov**:
//!    - Static core (`0..16384`, quantized & repacked into `Q4_K_8x8` in parallel at load time) +
//!      dynamic session slice (up to `2,048` unique high-ID tokens observed in the prompt & turns),
//!      with contiguous `markov_w2` rows for 100% cache locality.
//!    - Top-64 base-logit candidates are extracted in parallel while `logits` are L1/L2-hot and
//!      reranked via NEON `vbfdotq_f32` (`OXE_DSPARK_MARKOV=exact` keeps exact Cauchy-Schwarz).
//!
//! 5. **Online `SpecCostModel` Optimal Stopping + O(1) Suffix Automaton (SAM) Bypass**:
//!    - When the trailing context matches an earlier span of length `>= 6` with `>= 4` following
//!      tokens in the incremental SAM, neural drafting is bypassed (`0.00 ms`) and up to `7`
//!      verbatim continuation tokens go straight to `Engine::verify`.
//!    - Otherwise `SpecCostModel` selects `k* = argmax_k (1 + sum_{i=1}^k S_i) / (T_draft + V(k+1))`
//!      using calibrated `conf_proj` survival probabilities and EWMA `draft_ms`/`verify_ms(M)`.
//!
//! 6. **100% lossless verification**:
//!    Every drafted token (neural or SAM) is verified against the full target `Engine::verify`,
//!    guaranteeing 100% bit-identical greedy output vs plain `Engine::step()`.

use crate::desc::qtype;
use crate::engine::{Engine, MAX_LANES};
use crate::weights::{Layout, WeightRef};
use gguf::{GgmlType, Gguf, TensorInfo, Value};
use kernels_sys::{ActType, QType};
use sched::{Ctx, Team};
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

/// Default static core size for the 2-slice `Q4_K_8x8` `DraftVocabHead`.
pub const DEFAULT_STATIC_DRAFT_VOCAB: usize = 16_384;
/// Default dynamic session slice capacity for out-of-core prompt/turn tokens.
pub const DEFAULT_DYNAMIC_DRAFT_VOCAB: usize = 2_048;
/// Number of base-logit candidates reranked per slot in Top-64 Markov mode.
const MARKOV_TOP_K: usize = 64;
/// Minimum suffix match length to trigger O(1) SAM fast-path bypass.
const SAM_MIN_MATCH: usize = 6;
/// Minimum available continuation tokens after the matched suffix to trigger SAM bypass.
const SAM_MIN_AVAIL: usize = 4;
/// Suffix scan window for SAM queries.
const SAM_QUERY_WINDOW: usize = 64;

/// Quantization format for DSpark dense backbone matrices (`fc` + 5 layers).
/// Selected via `OXE_DSPARK_QUANT=q8_0|q4_k|bf16` (default `q8_0`, highest net wall-clock tok/s
/// on MiniCPM5-15B-A2.5B in A/B testing).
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
            "q4_k" | "q4k" | "q4" => DsparkQuant::Q4K,
            "bf16" | "f32" => DsparkQuant::Bf16,
            "q8_0" | "q80" | "q8" => DsparkQuant::Q8_0,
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

/// Markov reranking mode (`OXE_DSPARK_MARKOV=top64|exact`, default `top64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkovMode {
    /// Parallel Top-64 base-logit extraction + NEON `vbfdotq_f32` Markov rerank (~0.02 ms).
    Top64,
    /// Exact Cauchy-Schwarz branch-and-bound over all active vocab rows (debug/reference).
    Exact,
}

impl MarkovMode {
    pub fn from_env() -> Self {
        match std::env::var("OXE_DSPARK_MARKOV")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "exact" | "bb" | "cs" => MarkovMode::Exact,
            _ => MarkovMode::Top64,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            MarkovMode::Top64 => "top64",
            MarkovMode::Exact => "exact",
        }
    }
}

/// Confidence truncation policy (`OXE_DSPARK_CONF_MODE=per_tok|survival`, default `per_tok`).
/// Used when `OXE_DSPARK_CONF_THRESH` is explicitly set or `SpecCostModel` optimal stopping is off.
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

/// Explicit `OXE_DSPARK_CONF_THRESH` override if set in the environment.
pub fn conf_thresh_from_env() -> Option<f32> {
    std::env::var("OXE_DSPARK_CONF_THRESH")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .map(|v| v.clamp(0.0, 1.0))
}

/// Default confidence truncation threshold (`OXE_DSPARK_CONF_THRESH`, fallback `0.65`; `0` disables).
pub fn default_conf_thresh() -> f32 {
    conf_thresh_from_env().unwrap_or(0.65)
}

/// Whether `SpecCostModel` optimal stopping is enabled (`OXE_DSPARK_OPT_STOP=1`, default `false`).
/// Real-model MiniCPM5 A/B on Snapdragon Oryon showed fixed `CONF_THRESH=0.65` achieves +10 tok/s
/// higher net throughput (`88.2` vs `78.1 tok/s`) by avoiding under-drafting on high-acceptance runs.
pub fn optimal_stop_from_env() -> bool {
    if conf_thresh_from_env().is_some() {
        return false;
    }
    match std::env::var("OXE_DSPARK_OPT_STOP")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "1" | "true" | "on" | "yes" => true,
        _ => false,
    }
}

/// Whether O(1) Suffix Automaton (SAM) fast-path bypass is enabled (`OXE_DSPARK_SAM=1|0`, default `1`).
pub fn sam_enabled_from_env() -> bool {
    match std::env::var("OXE_DSPARK_SAM")
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "0" | "false" | "off" | "no" => false,
        _ => true,
    }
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
    #[inline]
    fn k(&self) -> usize {
        match self {
            DsparkWeight::Packed { k, .. } | DsparkWeight::Bf16 { k, .. } => *k,
        }
    }

    #[inline]
    fn act_type(&self) -> Option<ActType> {
        match self {
            DsparkWeight::Packed { ty, .. } => Some(ty.act()),
            DsparkWeight::Bf16 { .. } => None,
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

/// Mmap-backed view of target `output.weight` for fast on-demand dynamic session slice updates.
struct OutputWeightSource {
    gguf: Gguf,
    ti: TensorInfo,
    ty: GgmlType,
    k: usize,
    n_vocab: usize,
    src_row_bytes: usize,
    tmp_f32: Vec<f32>,
}

impl OutputWeightSource {
    fn open(target_gguf: &Path) -> Result<Self, String> {
        let gguf =
            Gguf::open(target_gguf).map_err(|e| format!("open target output.weight: {e}"))?;
        let ti = gguf
            .header
            .tensors
            .iter()
            .find(|t| t.name == "output.weight")
            .cloned()
            .ok_or_else(|| "target GGUF has no output.weight".to_string())?;
        if ti.shape.len() != 2 {
            return Err(format!("output.weight expected 2D, got {:?}", ti.shape));
        }
        let k = ti.shape[0] as usize;
        let n_vocab = ti.shape[1] as usize;
        let ty = ti.ty;
        let src_row_bytes = output_src_row_bytes(ty, k)?;
        Ok(Self {
            gguf,
            ti,
            ty,
            k,
            n_vocab,
            src_row_bytes,
            tmp_f32: vec![0.0f32; k],
        })
    }

    #[inline]
    fn quantize_row_to_q4k(&mut self, row_idx: usize, dst_q4k: &mut [u8]) {
        let src = self.gguf.tensor_data(&self.ti);
        quantize_output_row_q4k_raw(
            src,
            self.ty,
            row_idx,
            self.k,
            self.src_row_bytes,
            &mut self.tmp_f32,
            dst_q4k,
        );
    }
}

fn output_src_row_bytes(ty: GgmlType, k: usize) -> Result<usize, String> {
    if let Some(q) = qtype(ty) {
        if k % q.qk() != 0 {
            return Err(format!("output.weight k={k} not divisible by {}", q.qk()));
        }
        return Ok(q.row_bytes(k));
    }
    match ty {
        GgmlType::F32 => Ok(k * 4),
        GgmlType::F16 | GgmlType(30) => Ok(k * 2),
        other => Err(format!(
            "output.weight type {} not supported for Q4_K draft vocab",
            other.name()
        )),
    }
}

fn quantize_output_row_q4k_raw(
    src: &[u8],
    ty: GgmlType,
    row_idx: usize,
    k: usize,
    src_row_bytes: usize,
    f32_buf: &mut [f32],
    dst_q4k: &mut [u8],
) {
    let row_bytes = &src[row_idx * src_row_bytes..(row_idx + 1) * src_row_bytes];
    if ty == GgmlType::Q4_K {
        dst_q4k.copy_from_slice(row_bytes);
        return;
    }
    if let Some(q) = qtype(ty) {
        kernels_sys::dequantize_row(q, row_bytes, f32_buf);
        quantize_row_q4_k(f32_buf, dst_q4k);
        return;
    }
    match ty {
        GgmlType::F32 => {
            for c in 0..k {
                f32_buf[c] = f32::from_le_bytes(row_bytes[4 * c..4 * c + 4].try_into().unwrap());
            }
            quantize_row_q4_k(f32_buf, dst_q4k);
        }
        GgmlType::F16 => {
            for c in 0..k {
                f32_buf[c] =
                    f16_bits_to_f32(u16::from_le_bytes([row_bytes[2 * c], row_bytes[2 * c + 1]]));
            }
            quantize_row_q4_k(f32_buf, dst_q4k);
        }
        GgmlType(30) => {
            for c in 0..k {
                f32_buf[c] = bf16_to_f32_scalar(u16::from_le_bytes([
                    row_bytes[2 * c],
                    row_bytes[2 * c + 1],
                ]));
            }
            quantize_row_q4_k(f32_buf, dst_q4k);
        }
        other => panic!("unsupported output.weight type {}", other.name()),
    }
}

/// 2-Slice Session-Adaptive Hot `DRAFT_VOCAB` in `Q4_K_8x8`:
/// - **Slice 0 (Static Core)**: e.g. `16,384` rows (`0..16384`), quantized & repacked into
///   `Q4_K_8x8` (`18.87 MB` for `k=2048`) in parallel at load time and never reallocated.
/// - **Slice 1 (Dynamic Session Slice)**: up to `2,048` unique high-ID tokens observed in the
///   prompt + recent turns, quantized & repacked incrementally in 8-row groups (`<= 2.36 MB`).
/// - Matching `markov_w2` rows are stored contiguously per slice for 100% cache locality.
struct DraftVocabHead {
    k: usize,
    rank: usize,
    q4k_rb: usize,
    // --- Slice 0: static core ---
    static_ids: Vec<u32>,
    /// Fast path when `static_ids` is exact contiguous `0..static_prefix_len`.
    static_prefix_len: usize,
    static_set: HashSet<u32>,
    static_w: Box<[u8]>,
    static_w2: Box<[u16]>,
    static_w2_norms: Box<[f32]>,
    // --- Slice 1: dynamic session slice ---
    max_dyn: usize,
    dyn_len: usize,
    dyn_rows_padded: usize,
    dyn_cursor: usize,
    dyn_ids: Vec<u32>,
    dyn_seen: HashSet<u32>,
    dyn_raw_q4k: Vec<u8>,
    dyn_w: Box<[u8]>,
    dyn_w2: Box<[u16]>,
    dyn_w2_norms: Box<[f32]>,
    // Mmap source for fast on-demand dynamic row repacking
    src: OutputWeightSource,
}

impl DraftVocabHead {
    fn build(
        target_gguf: &Path,
        markov_w2: &[u16],
        markov_w2_norms: &[f32],
        rank: usize,
        static_ids_in: &[u32],
        max_dyn_in: usize,
        load_threads: usize,
    ) -> Result<Self, String> {
        let src = OutputWeightSource::open(target_gguf)?;
        let k = src.k;
        let n_vocab = src.n_vocab;
        if k % QType::Q4K.qk() != 0 {
            return Err(format!(
                "output.weight k={k} not divisible by Q4_K block size {}",
                QType::Q4K.qk()
            ));
        }
        let nr = QType::Q4K.nr(); // 8
        let q4k_rb = QType::Q4K.row_bytes(k);

        let mut static_ids: Vec<u32> = static_ids_in
            .iter()
            .copied()
            .filter(|&i| (i as usize) < n_vocab)
            .collect();
        static_ids.sort_unstable();
        static_ids.dedup();
        if static_ids.is_empty() {
            return Err("empty DSpark static draft vocabulary".into());
        }
        let unique_static = static_ids.len();
        let is_contiguous_prefix = static_ids
            .iter()
            .enumerate()
            .all(|(i, &id)| id as usize == i);
        let static_prefix_len = if is_contiguous_prefix {
            unique_static
        } else {
            0
        };
        let static_set: HashSet<u32> = if is_contiguous_prefix {
            HashSet::new()
        } else {
            static_ids.iter().copied().collect()
        };
        while static_ids.len() % nr != 0 {
            static_ids.push(*static_ids.last().unwrap());
        }
        let n_static = static_ids.len();
        let n_groups = n_static / nr;

        let mut static_w = vec![0u8; n_static * q4k_rb].into_boxed_slice();
        let mut static_w2 = vec![0u16; n_static * rank].into_boxed_slice();
        let mut static_w2_norms = vec![0.0f32; n_static].into_boxed_slice();

        // Quantize & repack static core into Q4_K_8x8 in parallel across `load_threads`.
        let raw_src = src.gguf.tensor_data(&src.ti);
        let src_ty = src.ty;
        let src_rb = src.src_row_bytes;
        let nth = load_threads.clamp(1, n_groups.max(1));
        std::thread::scope(|s| {
            let sw_ptr = static_w.as_mut_ptr() as usize;
            let sw2_ptr = static_w2.as_mut_ptr() as usize;
            let swn_ptr = static_w2_norms.as_mut_ptr() as usize;
            let ids_ref = &static_ids;
            for tid in 0..nth {
                let g0 = tid * n_groups / nth;
                let g1 = (tid + 1) * n_groups / nth;
                if g0 >= g1 {
                    continue;
                }
                s.spawn(move || {
                    let mut f32_buf = vec![0.0f32; k];
                    let mut grp_raw = vec![0u8; nr * q4k_rb];
                    for g in g0..g1 {
                        let r_base = g * nr;
                        for j in 0..nr {
                            let uid = ids_ref[r_base + j] as usize;
                            quantize_output_row_q4k_raw(
                                raw_src,
                                src_ty,
                                uid,
                                k,
                                src_rb,
                                &mut f32_buf,
                                &mut grp_raw[j * q4k_rb..(j + 1) * q4k_rb],
                            );
                            // SAFETY: each thread owns disjoint row range `[g0*nr..g1*nr)`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    markov_w2.as_ptr().add(uid * rank),
                                    (sw2_ptr as *mut u16).add((r_base + j) * rank),
                                    rank,
                                );
                                *(swn_ptr as *mut f32).add(r_base + j) = markov_w2_norms[uid];
                            }
                        }
                        // SAFETY: each thread owns disjoint group bytes `[g*nr*q4k_rb..(g+1)*nr*q4k_rb)`.
                        let dst_grp = unsafe {
                            std::slice::from_raw_parts_mut(
                                (sw_ptr as *mut u8).add(r_base * q4k_rb),
                                nr * q4k_rb,
                            )
                        };
                        kernels_sys::repack(QType::Q4K, &grp_raw, dst_grp, nr, k);
                    }
                });
            }
        });

        let remaining_vocab = n_vocab.saturating_sub(unique_static);
        let max_dyn = ((max_dyn_in.min(remaining_vocab) + nr - 1) / nr) * nr;
        let dyn_ids = vec![0u32; max_dyn];
        let dyn_raw_q4k = vec![0u8; max_dyn * q4k_rb];
        let dyn_w = vec![0u8; max_dyn * q4k_rb].into_boxed_slice();
        let dyn_w2 = vec![0u16; max_dyn * rank].into_boxed_slice();
        let dyn_w2_norms = vec![0.0f32; max_dyn].into_boxed_slice();

        Ok(Self {
            k,
            rank,
            q4k_rb,
            static_ids,
            static_prefix_len,
            static_set,
            static_w,
            static_w2,
            static_w2_norms,
            max_dyn,
            dyn_len: 0,
            dyn_rows_padded: 0,
            dyn_cursor: 0,
            dyn_ids,
            dyn_seen: HashSet::with_capacity(max_dyn.min(2048)),
            dyn_raw_q4k,
            dyn_w,
            dyn_w2,
            dyn_w2_norms,
            src,
        })
    }

    #[inline]
    fn static_rows(&self) -> usize {
        self.static_ids.len()
    }

    #[inline]
    fn dyn_rows(&self) -> usize {
        self.dyn_rows_padded
    }

    #[inline]
    fn active_rows(&self) -> usize {
        self.static_ids.len() + self.dyn_rows_padded
    }

    #[inline]
    fn max_total_rows(&self) -> usize {
        self.static_ids.len() + self.max_dyn
    }

    #[inline]
    fn in_static(&self, id: u32) -> bool {
        if self.static_prefix_len > 0 {
            (id as usize) < self.static_prefix_len
        } else {
            self.static_set.contains(&id)
        }
    }

    #[inline]
    fn row_to_token(&self, row: usize) -> u32 {
        let n_static = self.static_ids.len();
        if row < n_static {
            self.static_ids[row]
        } else {
            self.dyn_ids[row - n_static]
        }
    }

    #[inline]
    fn row_w2(&self, row: usize) -> &[u16] {
        let n_static = self.static_ids.len();
        if row < n_static {
            &self.static_w2[row * self.rank..(row + 1) * self.rank]
        } else {
            let d = row - n_static;
            &self.dyn_w2[d * self.rank..(d + 1) * self.rank]
        }
    }

    #[inline]
    fn row_norm(&self, row: usize) -> f32 {
        let n_static = self.static_ids.len();
        if row < n_static {
            self.static_w2_norms[row]
        } else {
            self.dyn_w2_norms[row - n_static]
        }
    }

    fn reset_dynamic(&mut self) {
        self.dyn_len = 0;
        self.dyn_rows_padded = 0;
        self.dyn_cursor = 0;
        self.dyn_seen.clear();
    }

    /// Add any unseen out-of-core token IDs to the dynamic session slice, repacking only dirty
    /// 8-row `Q4_K_8x8` groups in place (`< 1 ms` on prefill, `~5 us` per new decode token).
    fn observe_tokens(
        &mut self,
        toks: &[u32],
        markov_w2: &[u16],
        markov_w2_norms: &[f32],
    ) -> usize {
        if self.max_dyn == 0 || toks.is_empty() {
            return 0;
        }
        let nr = QType::Q4K.nr(); // 8
        let rb = self.q4k_rb;
        let rank = self.rank;
        let n_vocab = self.src.n_vocab;
        // Support up to 4096 dynamic groups (32,768 rows) without heap allocation for typical <=2048.
        let n_max_groups = self.max_dyn / nr;
        let mut dirty_inline = [0u64; 8]; // covers up to 512 groups = 4096 dynamic tokens
        let mut dirty_extra: Vec<bool> = if n_max_groups > 512 {
            vec![false; n_max_groups]
        } else {
            Vec::new()
        };
        let mut added = 0usize;

        for &tok in toks {
            if (tok as usize) >= n_vocab || self.in_static(tok) || self.dyn_seen.contains(&tok) {
                continue;
            }
            let slot = if self.dyn_len < self.max_dyn {
                let s = self.dyn_len;
                self.dyn_len += 1;
                s
            } else {
                let s = self.dyn_cursor;
                let old = self.dyn_ids[s];
                self.dyn_seen.remove(&old);
                self.dyn_cursor = (self.dyn_cursor + 1) % self.max_dyn;
                s
            };
            self.dyn_ids[slot] = tok;
            self.dyn_seen.insert(tok);
            let uid = tok as usize;
            self.src
                .quantize_row_to_q4k(uid, &mut self.dyn_raw_q4k[slot * rb..(slot + 1) * rb]);
            self.dyn_w2[slot * rank..(slot + 1) * rank]
                .copy_from_slice(&markov_w2[uid * rank..(uid + 1) * rank]);
            self.dyn_w2_norms[slot] = markov_w2_norms[uid];
            let g = slot / nr;
            if g < 512 {
                dirty_inline[g / 64] |= 1u64 << (g % 64);
            } else {
                dirty_extra[g] = true;
            }
            added += 1;
        }

        if added == 0 {
            return 0;
        }

        self.dyn_rows_padded = ((self.dyn_len + nr - 1) / nr) * nr;
        if self.dyn_len < self.dyn_rows_padded && self.dyn_len > 0 {
            let last_slot = self.dyn_len - 1;
            let last_tok = self.dyn_ids[last_slot];
            let last_norm = self.dyn_w2_norms[last_slot];
            for pad in self.dyn_len..self.dyn_rows_padded {
                self.dyn_ids[pad] = last_tok;
                self.dyn_raw_q4k
                    .copy_within(last_slot * rb..(last_slot + 1) * rb, pad * rb);
                self.dyn_w2
                    .copy_within(last_slot * rank..(last_slot + 1) * rank, pad * rank);
                self.dyn_w2_norms[pad] = last_norm;
            }
            let lg = (self.dyn_rows_padded / nr) - 1;
            if lg < 512 {
                dirty_inline[lg / 64] |= 1u64 << (lg % 64);
            } else {
                dirty_extra[lg] = true;
            }
        }

        let active_groups = self.dyn_rows_padded / nr;
        for g in 0..active_groups {
            let is_dirty = if g < 512 {
                (dirty_inline[g / 64] & (1u64 << (g % 64))) != 0
            } else {
                dirty_extra[g]
            };
            if is_dirty {
                let off = g * nr * rb;
                kernels_sys::repack(
                    QType::Q4K,
                    &self.dyn_raw_q4k[off..off + nr * rb],
                    &mut self.dyn_w[off..off + nr * rb],
                    nr,
                    self.k,
                );
            }
        }
        added
    }

    fn bytes(&self) -> usize {
        self.static_w.len()
            + self.static_w2.len() * 2
            + self.static_w2_norms.len() * 4
            + self.dyn_w.len()
            + self.dyn_raw_q4k.len()
            + self.dyn_w2.len() * 2
            + self.dyn_w2_norms.len() * 4
    }
}

/// Incremental FP16 context KV cache for the DSpark drafter.
/// Layout:
/// - `k[layer][kvh][pos * head_dim + d]`
/// - `vt[layer][kvh][d * v_stride + pos]` (transposed for fast tiled `V^T P` matmul)
struct DraftKvCache {
    n_layer: usize,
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
            n_layer,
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

    #[inline]
    fn row_bytes(&self) -> usize {
        // K (f16) + V (f16) per position across all draft layers and KV heads.
        self.n_layer * self.n_head_kv * self.head_dim * 4
    }

    fn bytes(&self) -> usize {
        (self.k.len() + self.vt.len()) * 2
    }

    /// Serialize DSpark FP16 K and V rows for positions `[a, b)` (exact `row_bytes()` per pos).
    fn write_rows(&self, a: usize, b: usize, w: &mut dyn Write) -> std::io::Result<()> {
        if a > b || b > self.n_ctx {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "DSpark KV write_rows range out of bounds",
            ));
        }
        let hd = self.head_dim;
        let mut row_buf = vec![0u8; self.row_bytes()];
        for pos in a..b {
            let mut off = 0usize;
            for l in 0..self.n_layer {
                for kvh in 0..self.n_head_kv {
                    let k_off = self.k_head_off(l, kvh) + pos * hd;
                    for d in 0..hd {
                        let bytes = self.k[k_off + d].to_le_bytes();
                        row_buf[off] = bytes[0];
                        row_buf[off + 1] = bytes[1];
                        off += 2;
                    }
                    let v_base = self.v_head_off(l, kvh);
                    for d in 0..hd {
                        let bytes = self.vt[v_base + d * self.v_stride + pos].to_le_bytes();
                        row_buf[off] = bytes[0];
                        row_buf[off + 1] = bytes[1];
                        off += 2;
                    }
                }
            }
            w.write_all(&row_buf)?;
        }
        Ok(())
    }

    /// Deserialize DSpark FP16 K and V rows into positions `[a, b)`. Does not change `self.len`.
    fn read_rows(&mut self, a: usize, b: usize, r: &mut dyn Read) -> std::io::Result<()> {
        if a > b || b > self.n_ctx {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "DSpark KV read_rows range out of bounds",
            ));
        }
        let hd = self.head_dim;
        let mut row_buf = vec![0u8; self.row_bytes()];
        for pos in a..b {
            r.read_exact(&mut row_buf)?;
            let mut off = 0usize;
            for l in 0..self.n_layer {
                for kvh in 0..self.n_head_kv {
                    let k_off = self.k_head_off(l, kvh) + pos * hd;
                    for d in 0..hd {
                        self.k[k_off + d] = u16::from_le_bytes([row_buf[off], row_buf[off + 1]]);
                        off += 2;
                    }
                    let v_base = self.v_head_off(l, kvh);
                    for d in 0..hd {
                        self.vt[v_base + d * self.v_stride + pos] =
                            u16::from_le_bytes([row_buf[off], row_buf[off + 1]]);
                        off += 2;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Per-thread preallocated scratch for zero-allocation bidirectional GQA attention.
#[derive(Default)]
struct AttnThreadScratch {
    scores: Vec<f32>,
    probs: Vec<f32>,
    q16: Vec<u16>,
    ctx_scores: Vec<f32>,
    p16: Vec<u16>,
    ctx_out: Vec<f32>,
    blk_probs: Vec<f32>,
}

/// Reusable `m_pad = 8` scratch buffers for `DsparkModel` — ZERO per-step heap allocations.
struct DraftScratch {
    max_m_pad: usize,
    // Block forward buffers sized to `max_m_pad` (padded rows zeroed once; ZERO pad_out copies!)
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
    // Preallocated quantized activation buffers (sized for max(block, inject_chunk))
    act4: Vec<u8>,
    act1: Vec<u8>,
    // Injection buffers (preallocated for chunk_max = 64 so both lazy <=8 and prefill are zero-alloc)
    inj_in: Vec<f32>,
    inj_fc: Vec<f32>,
    inj_g: Vec<f32>,
    inj_k: Vec<f32>,
    inj_v: Vec<f32>,
    inj_rope: Vec<f32>,
    inj_tmp16: Vec<u16>,
    // Per-thread attention scratch (resized lazily to `nth`, never shrunk)
    attn: Vec<AttnThreadScratch>,
    // Parallel Top-64 candidate buffers for Markov rerank
    top64_partials: Vec<(u32, f32)>,
    top64_global: Vec<(u32, f32)>,
    top64_counts: [usize; MAX_LANES],
    // Markov & confidence scratch
    w1_f32: Vec<f32>,
}

impl DraftScratch {
    const INJ_CHUNK_MAX: usize = 64;

    fn new(cfg: &DsparkConfig, fc_k: usize, vocab_cap: usize) -> Self {
        let max_m_pad = ((cfg.block_size.max(1) + 3) & !3).max(4);
        let de = cfg.n_embd;
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let ff = cfg.n_ff;
        let hd = cfg.head_dim;
        let max_k = fc_k.max(de).max(q_dim).max(ff);
        let max_act_rb = ActType::Q8_0.bytes(max_k).max(ActType::Q8K.bytes(max_k));
        let act4_m = Self::INJ_CHUNK_MAX.max(max_m_pad);

        Self {
            max_m_pad,
            h: vec![0.0; max_m_pad * de],
            norm: vec![0.0; max_m_pad * de],
            q: vec![0.0; max_m_pad * q_dim],
            k_blk: vec![0.0; max_m_pad * kv_dim],
            v_blk: vec![0.0; max_m_pad * kv_dim],
            attn_out: vec![0.0; max_m_pad * q_dim],
            proj_out: vec![0.0; max_m_pad * de],
            gate: vec![0.0; max_m_pad * ff],
            up: vec![0.0; max_m_pad * ff],
            swiglu: vec![0.0; max_m_pad * ff],
            u_norm: vec![0.0; max_m_pad * de],
            logits: vec![0.0; max_m_pad * vocab_cap],
            rope_cache: vec![0.0; max_m_pad * hd],
            act4: vec![0u8; act4_m * max_act_rb],
            act1: vec![0u8; MAX_LANES * max_act_rb],
            inj_in: vec![0.0; Self::INJ_CHUNK_MAX * fc_k],
            inj_fc: vec![0.0; Self::INJ_CHUNK_MAX * de],
            inj_g: vec![0.0; Self::INJ_CHUNK_MAX * de],
            inj_k: vec![0.0; Self::INJ_CHUNK_MAX * kv_dim],
            inj_v: vec![0.0; Self::INJ_CHUNK_MAX * kv_dim],
            inj_rope: vec![0.0; Self::INJ_CHUNK_MAX * hd],
            inj_tmp16: vec![0u16; Self::INJ_CHUNK_MAX * cfg.n_head_kv * hd],
            attn: Vec::new(),
            top64_partials: Vec::new(),
            top64_global: vec![(u32::MAX, f32::NEG_INFINITY); MAX_LANES * MARKOV_TOP_K],
            top64_counts: [0; MAX_LANES],
            w1_f32: vec![0.0; cfg.markov_rank],
        }
    }

    fn ensure_threads(&mut self, nth: usize) {
        if self.attn.len() < nth {
            self.attn.resize_with(nth, AttnThreadScratch::default);
        }
        let need_partials = nth * MAX_LANES * MARKOV_TOP_K;
        if self.top64_partials.len() < need_partials {
            self.top64_partials
                .resize(need_partials, (u32::MAX, f32::NEG_INFINITY));
        }
    }
}

/// Native DSpark parallel block-diffusion drafter with single-job fused execution,
/// 2-slice `Q4_K_8x8` hot vocab, Top-64 NEON Markov rerank, and lazy deferred KV injection.
pub struct DsparkModel {
    pub cfg: DsparkConfig,
    pub quant: DsparkQuant,
    pub markov_mode: MarkovMode,
    load_threads: usize,
    fc: DsparkWeight,
    enc_output_norm: Box<[f32]>,
    layers: Vec<DsparkLayer>,
    output_norm: Box<[f32]>,
    /// `[n_vocab, rank]` BF16
    markov_w1: Box<[u16]>,
    /// `[n_vocab, rank]` BF16
    markov_w2: Box<[u16]>,
    /// Precomputed L2 row norms `||markov_w2[v]||_2` (`[n_vocab]`, used for `OXE_DSPARK_MARKOV=exact`)
    markov_w2_norms: Box<[f32]>,
    /// Optional confidence head (`[n_embd + rank]` F32 weight + scalar F32 bias)
    conf_proj_w: Option<Box<[f32]>>,
    conf_proj_b: f32,
    /// Optional 2-slice `Q4_K_8x8` hot-vocabulary draft head
    draft_head: Option<DraftVocabHead>,
    kv: DraftKvCache,
    /// Deferred target tapped hidden states waiting to be injected lazily before next neural draft.
    pending_taps: Vec<f32>,
    pending_count: usize,
    scratch: DraftScratch,
    /// Exact branch-and-bound / Top-64 counters (for diagnostics)
    pub bb_rows_eval: u64,
    pub bb_rows_total: u64,
}

impl DsparkModel {
    /// Load a DFlash/DSpark GGUF file, quantizing & repacking the dense backbone in parallel
    /// according to `OXE_DSPARK_QUANT` (default `Q4_K_8x8`).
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

        let markov_w1 = load_bf16_matrix(&g, w1_ti)?;
        let markov_w2 = load_bf16_matrix(&g, w2_ti)?;
        let markov_w2_norms = compute_bf16_row_norms(&markov_w2, n_vocab, markov_rank, nth);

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
        let scratch = DraftScratch::new(&cfg, fc.k(), n_vocab);
        let markov_mode = MarkovMode::from_env();

        let model = Self {
            cfg,
            quant,
            markov_mode,
            load_threads: load_threads.max(1),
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
            pending_taps: Vec::with_capacity(MAX_LANES * expect_fc_k),
            pending_count: 0,
            scratch,
            bb_rows_eval: 0,
            bb_rows_total: 0,
        };

        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if std::env::var_os("OXE_DSPARK_LOG").is_some() {
            eprintln!(
                "oxe dspark: loaded {} ({} layers, block={}, taps={:?}, quant={}, markov={}, weights={:.1} MiB, kv={:.1} MiB) in {:.1} ms",
                path.display(),
                model.cfg.n_layer,
                model.cfg.block_size,
                model.cfg.tap_layers,
                model.quant.name(),
                model.markov_mode.name(),
                model.weight_bytes() as f64 / (1024.0 * 1024.0),
                model.kv.bytes() as f64 / (1024.0 * 1024.0),
                ms
            );
        }

        for ti in &g.header.tensors {
            g.release_range(ti, 0, ti.bytes() as usize);
        }
        Ok(model)
    }

    /// Build a 2-slice `Q4_K_8x8` hot-vocabulary draft head from target GGUF `output.weight`
    /// (`static_ids` static core + up to `max_dyn` session-adaptive dynamic rows).
    pub fn set_draft_vocab_2slice(
        &mut self,
        target_gguf: &Path,
        static_ids: &[u32],
        max_dyn: usize,
    ) -> Result<usize, String> {
        let head = DraftVocabHead::build(
            target_gguf,
            &self.markov_w2,
            &self.markov_w2_norms,
            self.cfg.markov_rank,
            static_ids,
            max_dyn,
            self.load_threads,
        )?;
        let n_static = head.static_rows();
        let max_rows = head.max_total_rows();
        self.scratch
            .logits
            .resize(self.scratch.max_m_pad * max_rows, 0.0);
        self.draft_head = Some(head);
        Ok(n_static)
    }

    /// Build a hot-vocabulary draft head from `target_gguf` (static `ids` + dynamic session slice).
    pub fn set_draft_vocab(&mut self, target_gguf: &Path, ids: &[u32]) -> Result<usize, String> {
        self.set_draft_vocab_2slice(target_gguf, ids, DEFAULT_DYNAMIC_DRAFT_VOCAB)
    }

    /// Apply `OXE_DSPARK_DRAFT_VOCAB`:
    /// - Unset / `full` / `0` (default): use full target `output.weight` (zero extra RAM, 100%
    ///   vocab coverage; +10 tok/s faster net throughput on MiniCPM5 where English/code BPE IDs
    ///   span beyond `0..16384`).
    /// - `2slice` or `auto`: 2-slice `Q4_K_8x8` hot vocab (`16,384` static + `2,048` dynamic).
    /// - Integer `N`: `0..N` static core + `2,048` dynamic session slice.
    /// - Path to token-ID ranking file: static IDs from file + `2,048` dynamic session slice.
    pub fn apply_draft_vocab_from_env(
        &mut self,
        target_gguf: &Path,
    ) -> Result<Option<usize>, String> {
        let env_val = std::env::var("OXE_DSPARK_DRAFT_VOCAB").ok();
        let ids: Vec<u32> = match env_val.as_deref().map(str::trim) {
            None | Some("") => {
                self.draft_head = None;
                self.scratch
                    .logits
                    .resize(self.scratch.max_m_pad * self.cfg.n_vocab, 0.0);
                return Ok(None);
            }
            Some(s) if s == "0" || s.eq_ignore_ascii_case("full") => {
                self.draft_head = None;
                self.scratch
                    .logits
                    .resize(self.scratch.max_m_pad * self.cfg.n_vocab, 0.0);
                return Ok(None);
            }
            Some(s) if s.eq_ignore_ascii_case("2slice") || s.eq_ignore_ascii_case("auto") => {
                if self.cfg.n_vocab <= DEFAULT_STATIC_DRAFT_VOCAB
                    || self.cfg.n_embd % QType::Q4K.qk() != 0
                {
                    return Ok(None);
                }
                (0..DEFAULT_STATIC_DRAFT_VOCAB as u32).collect()
            }
            Some(s) => {
                if let Ok(n) = s.parse::<usize>() {
                    let n = n.min(self.cfg.n_vocab);
                    if n >= self.cfg.n_vocab {
                        return Ok(None);
                    }
                    (0..n as u32).collect()
                } else {
                    let text = std::fs::read_to_string(s).map_err(|e| format!("{s}: {e}"))?;
                    text.lines()
                        .filter_map(|l| l.split_whitespace().next()?.parse::<u32>().ok())
                        .collect()
                }
            }
        };
        if ids.is_empty() || ids.len() >= self.cfg.n_vocab {
            return Ok(None);
        }
        let rows = self.set_draft_vocab_2slice(target_gguf, &ids, DEFAULT_DYNAMIC_DRAFT_VOCAB)?;
        Ok(Some(rows))
    }

    /// Observe prompt/generated tokens to keep the dynamic session slice warm.
    #[inline]
    pub fn observe_tokens(&mut self, toks: &[u32]) -> usize {
        if let Some(dh) = &mut self.draft_head {
            dh.observe_tokens(toks, &self.markov_w2, &self.markov_w2_norms)
        } else {
            0
        }
    }

    /// Active `(static_rows, dynamic_rows)` of the 2-slice hot vocab, or `None` if full vocab.
    pub fn draft_vocab_shape(&self) -> Option<(usize, usize)> {
        self.draft_head
            .as_ref()
            .map(|dh| (dh.static_rows(), dh.dyn_rows()))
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
            + self.draft_head.as_ref().map_or(0, DraftVocabHead::bytes)
    }

    /// Logical KV length (materialized KV + deferred `pending_taps`).
    #[inline]
    pub fn kv_len(&self) -> usize {
        self.kv.len + self.pending_count
    }

    /// Materialized KV length already written into `DraftKvCache`.
    #[inline]
    pub fn materialized_kv_len(&self) -> usize {
        self.kv.len
    }

    #[inline]
    pub fn kv_row_bytes(&self) -> usize {
        self.kv.row_bytes()
    }

    pub fn rewind(&mut self, pos: usize) {
        if pos >= self.kv.len {
            let keep_pend = (pos - self.kv.len).min(self.pending_count);
            self.pending_count = keep_pend;
            self.pending_taps.truncate(keep_pend * self.fc.k());
        } else {
            self.pending_taps.clear();
            self.pending_count = 0;
            self.kv.len = pos;
        }
    }

    pub fn reset(&mut self) {
        self.kv.len = 0;
        self.pending_taps.clear();
        self.pending_count = 0;
        if let Some(dh) = &mut self.draft_head {
            dh.reset_dynamic();
        }
    }

    /// Queue tapped target hidden states lazily (`~2 us` memcpy) so consecutive SAM bypass steps
    /// pay `0.00 ms` neural injection work; flushed automatically before the next neural draft.
    pub fn queue_target_features(&mut self, tapped_x2: &[f32], start_pos: usize, count: usize) {
        if count == 0 {
            return;
        }
        let in_dim = self.fc.k();
        assert_eq!(tapped_x2.len(), count * in_dim);
        assert_eq!(
            start_pos,
            self.kv.len + self.pending_count,
            "DSpark queue_target_features position gap: start_pos={} != kv_len={}",
            start_pos,
            self.kv.len + self.pending_count
        );
        assert!(
            start_pos + count <= self.kv.n_ctx,
            "DSpark KV cache overflow: {} + {} > {}",
            start_pos,
            count,
            self.kv.n_ctx
        );
        self.pending_taps.extend_from_slice(tapped_x2);
        self.pending_count += count;
    }

    /// Materialize all deferred `pending_taps` into `DraftKvCache` immediately.
    pub fn flush_pending<P: Team + ?Sized>(&mut self, pool: &P) {
        if self.pending_count == 0 {
            return;
        }
        let count = self.pending_count;
        let start_pos = self.kv.len;
        let taps = std::mem::take(&mut self.pending_taps);
        self.pending_count = 0;
        self.push_target_features(pool, &taps, start_pos, count);
        self.pending_taps = taps;
        self.pending_taps.clear();
    }

    /// Encode target tapped hidden states `[count, n_taps * n_embd]` via `fc` -> `enc.output_norm`
    /// -> per-layer `wk`/`wv` (NO `attn_norm`), `attn_k_norm`, NeoX RoPE at positions
    /// `start_pos..start_pos + count`, and append to the incremental FP16 draft KV cache.
    ///
    /// Runs each chunk (up to 64 tokens) inside ONE single `pool.run_job` with 1 fused `inp_g`
    /// quantization shared across all `2 * n_layer` K/V projections.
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
        // If callers push directly while pending taps exist, flush or align first.
        if self.pending_count > 0 {
            if start_pos == self.kv.len + self.pending_count {
                self.flush_pending(pool);
            } else {
                self.pending_taps.clear();
                self.pending_count = 0;
            }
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

        let chunk_max = DraftScratch::INJ_CHUNK_MAX;
        let nth = pool.nthreads();
        let mut off = 0usize;
        while off < count {
            let n = (count - off).min(chunk_max);
            let x_in = &tapped_x2[off * in_dim..(off + n) * in_dim];
            let (m4, rem) = split_m_pad(n);
            let m_pad = if m4 > 0 { m4 } else { n };
            self.scratch.inj_in[..n * in_dim].copy_from_slice(x_in);
            if n < m_pad {
                self.scratch.inj_in[n * in_dim..m_pad * in_dim].fill(0.0);
                self.scratch.inj_g[n * de..m_pad * de].fill(0.0);
            }

            let cfg = &self.cfg;
            let fc = &self.fc;
            let enc_norm = &self.enc_output_norm;
            let layers = &self.layers;
            let kv_k_ptr = self.kv.k.as_mut_ptr() as usize;
            let kv_vt_ptr = self.kv.vt.as_mut_ptr() as usize;
            let kv_n_ctx = self.kv.n_ctx;
            let kv_v_stride = self.kv.v_stride;

            let inj_in_ptr = self.scratch.inj_in.as_ptr() as usize;
            let inj_fc_ptr = self.scratch.inj_fc.as_mut_ptr() as usize;
            let inj_g_ptr = self.scratch.inj_g.as_mut_ptr() as usize;
            let inj_k_ptr = self.scratch.inj_k.as_mut_ptr() as usize;
            let inj_v_ptr = self.scratch.inj_v.as_mut_ptr() as usize;
            let inj_rope_ptr = self.scratch.inj_rope.as_mut_ptr() as usize;
            let inj_tmp16_ptr = self.scratch.inj_tmp16.as_mut_ptr() as usize;
            let act4_ptr = self.scratch.act4.as_mut_ptr() as usize;
            let act1_ptr = self.scratch.act1.as_mut_ptr() as usize;
            let chunk_start_pos = start_pos + off;

            pool.run_job(&|ctx: &mut Ctx| {
                // SAFETY: all pointers are live for the duration of `run_job`, and every phase
                // writes strictly disjoint slices separated by `ctx.barrier()`.
                unsafe {
                    inject_chunk_in_job(
                        ctx,
                        nth,
                        cfg,
                        fc,
                        enc_norm,
                        layers,
                        kv_k_ptr as *mut u16,
                        kv_vt_ptr as *mut u16,
                        kv_n_ctx,
                        kv_v_stride,
                        chunk_start_pos,
                        n,
                        m4,
                        rem,
                        inj_in_ptr as *const f32,
                        inj_fc_ptr as *mut f32,
                        inj_g_ptr as *mut f32,
                        inj_k_ptr as *mut f32,
                        inj_v_ptr as *mut f32,
                        inj_rope_ptr as *mut f32,
                        inj_tmp16_ptr as *mut u16,
                        act4_ptr as *mut u8,
                        act1_ptr as *mut u8,
                    );
                }
            });

            off += n;
        }
        self.kv.len = start_pos + count;
    }

    /// Run ONE single-job fused bidirectional block forward (including lazy flush of `pending_taps`
    /// when `1 <= pending_count <= 8`) + 2-slice `lm_head` + Markov + Confidence head.
    ///
    /// When `conf_thresh <= 0.0`, returns ALL `max_d` `(draft_tokens, confidences)` so callers
    /// (e.g. `SpecCostModel` optimal stopping) can pick the exact optimal prefix `k*`.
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
        debug_assert_eq!(self.kv_len(), pos);

        // If a long SAM streak accumulated > 8 pending tokens, flush the bulk first.
        if self.pending_count > MAX_LANES {
            self.flush_pending(pool);
        }

        let n_pend = self.pending_count;
        let pend_start_pos = self.kv.len;
        let fc_k = self.fc.k();
        let (pend_m4, pend_rem) = if n_pend > 0 {
            let (m4, rem) = split_m_pad(n_pend);
            let m_pad = if m4 > 0 { m4 } else { n_pend };
            self.scratch.inj_in[..n_pend * fc_k]
                .copy_from_slice(&self.pending_taps[..n_pend * fc_k]);
            if n_pend < m_pad {
                self.scratch.inj_in[n_pend * fc_k..m_pad * fc_k].fill(0.0);
                self.scratch.inj_g[n_pend * self.cfg.n_embd..m_pad * self.cfg.n_embd].fill(0.0);
            }
            (m4, rem)
        } else {
            (0, 0)
        };

        let n_blk = if self.cfg.sample_from_anchor {
            max_d
        } else {
            max_d + 1
        };
        let (m4, rem) = split_m_pad(n_blk);
        let m_pad = if m4 > 0 { m4 } else { n_blk };
        let de = self.cfg.n_embd;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let ff = self.cfg.n_ff;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_eps;
        let nth = pool.nthreads();
        self.scratch.ensure_threads(nth);

        // Determine active lm_head configuration (2-slice Q4_K_8x8 vs full target output.weight).
        let (n_rows, has_draft_head, n_static, n_dyn) = match &self.draft_head {
            Some(dh) => (dh.active_rows(), true, dh.static_rows(), dh.dyn_rows()),
            None => {
                let w = target.weights().get(target.plan.output);
                (w.rows, false, w.rows, 0)
            }
        };
        let need_logits = m_pad * n_rows;
        if self.scratch.logits.len() < need_logits {
            self.scratch.logits.resize(need_logits, 0.0);
        }

        let i_beg = if self.cfg.sample_from_anchor { 0 } else { 1 };
        let use_top64 = self.markov_mode == MarkovMode::Top64;
        let embd_ref = *target.weights().get(target.plan.embd);
        let full_lm_head = *target.weights().get(target.plan.output);

        // Output slots written by thread 0 at the end of the single persistent job (in Top-64 mode).
        let mut out_drafts = [0u32; MAX_LANES];
        let mut out_confs = [1.0f32; MAX_LANES];
        let mut out_len = 0usize;
        let mut top64_evals = 0u64;
        let prof = std::env::var_os("OXE_DSPARK_PROF").is_some();
        let mut prof_us = [0u64; 6]; // [p0_inj, p1_emb, p2_attn, p2_ffn, p3_lm, p4_markov]

        {
            let cfg = &self.cfg;
            let fc = &self.fc;
            let enc_norm = &self.enc_output_norm;
            let layers = &self.layers;
            let output_norm = &self.output_norm;
            let markov_w1 = &self.markov_w1;
            let markov_w2 = &self.markov_w2;
            let conf_proj_w = self.conf_proj_w.as_deref();
            let conf_proj_b = self.conf_proj_b;
            let draft_head = self.draft_head.as_ref();

            let kv_k_ptr = self.kv.k.as_mut_ptr() as usize;
            let kv_vt_ptr = self.kv.vt.as_mut_ptr() as usize;
            let kv_n_ctx = self.kv.n_ctx;
            let kv_v_stride = self.kv.v_stride;

            let h_ptr = self.scratch.h.as_mut_ptr() as usize;
            let norm_ptr = self.scratch.norm.as_mut_ptr() as usize;
            let q_ptr = self.scratch.q.as_mut_ptr() as usize;
            let k_blk_ptr = self.scratch.k_blk.as_mut_ptr() as usize;
            let v_blk_ptr = self.scratch.v_blk.as_mut_ptr() as usize;
            let attn_out_ptr = self.scratch.attn_out.as_mut_ptr() as usize;
            let proj_out_ptr = self.scratch.proj_out.as_mut_ptr() as usize;
            let gate_ptr = self.scratch.gate.as_mut_ptr() as usize;
            let up_ptr = self.scratch.up.as_mut_ptr() as usize;
            let swiglu_ptr = self.scratch.swiglu.as_mut_ptr() as usize;
            let u_norm_ptr = self.scratch.u_norm.as_mut_ptr() as usize;
            let logits_ptr = self.scratch.logits.as_mut_ptr() as usize;
            let rope_ptr = self.scratch.rope_cache.as_mut_ptr() as usize;
            let act4_ptr = self.scratch.act4.as_mut_ptr() as usize;
            let act1_ptr = self.scratch.act1.as_mut_ptr() as usize;

            let inj_in_ptr = self.scratch.inj_in.as_ptr() as usize;
            let inj_fc_ptr = self.scratch.inj_fc.as_mut_ptr() as usize;
            let inj_g_ptr = self.scratch.inj_g.as_mut_ptr() as usize;
            let inj_k_ptr = self.scratch.inj_k.as_mut_ptr() as usize;
            let inj_v_ptr = self.scratch.inj_v.as_mut_ptr() as usize;
            let inj_rope_ptr = self.scratch.inj_rope.as_mut_ptr() as usize;
            let inj_tmp16_ptr = self.scratch.inj_tmp16.as_mut_ptr() as usize;

            let attn_scratch_ptr = self.scratch.attn.as_mut_ptr() as usize;
            let top64_part_ptr = self.scratch.top64_partials.as_mut_ptr() as usize;
            let top64_glob_ptr = self.scratch.top64_global.as_mut_ptr() as usize;
            let top64_cnt_ptr = self.scratch.top64_counts.as_mut_ptr() as usize;
            let w1_f32_ptr = self.scratch.w1_f32.as_mut_ptr() as usize;

            let out_drafts_ptr = out_drafts.as_mut_ptr() as usize;
            let out_confs_ptr = out_confs.as_mut_ptr() as usize;
            let out_len_ptr = (&mut out_len as *mut usize) as usize;
            let top64_evals_ptr = (&mut top64_evals as *mut u64) as usize;
            let prof_ptr = prof_us.as_mut_ptr() as usize;

            // ONE SINGLE PERSISTENT `pool.run_job` FOR THE ENTIRE DRAFT STEP!
            pool.run_job(&|ctx: &mut Ctx| {
                let tid = ctx.tid;
                let t_p0 = if prof && tid == 0 {
                    Some(Instant::now())
                } else {
                    None
                };

                // ---------------------------------------------------------------
                // Phase 0: Lazy deferred KV injection (0 < n_pend <= 8) in same job
                // ---------------------------------------------------------------
                if n_pend > 0 {
                    // SAFETY: disjoint per-thread writes separated by `ctx.barrier()`.
                    unsafe {
                        inject_chunk_in_job(
                            ctx,
                            nth,
                            cfg,
                            fc,
                            enc_norm,
                            layers,
                            kv_k_ptr as *mut u16,
                            kv_vt_ptr as *mut u16,
                            kv_n_ctx,
                            kv_v_stride,
                            pend_start_pos,
                            n_pend,
                            pend_m4,
                            pend_rem,
                            inj_in_ptr as *const f32,
                            inj_fc_ptr as *mut f32,
                            inj_g_ptr as *mut f32,
                            inj_k_ptr as *mut f32,
                            inj_v_ptr as *mut f32,
                            inj_rope_ptr as *mut f32,
                            inj_tmp16_ptr as *mut u16,
                            act4_ptr as *mut u8,
                            act1_ptr as *mut u8,
                        );
                    }
                }

                if let Some(t0) = t_p0 {
                    unsafe {
                        *(prof_ptr as *mut u64).add(0) = t0.elapsed().as_micros() as u64;
                    }
                }
                let t_p1 = if prof && tid == 0 {
                    Some(Instant::now())
                } else {
                    None
                };

                // ---------------------------------------------------------------
                // Phase 1: Parallel embed [x_anchor, mask, ...] + RoPE cache + zero pad rows
                // ---------------------------------------------------------------
                let mut b = tid;
                while b < n_blk {
                    let tok = if b == 0 { x_anchor } else { cfg.mask_token_id };
                    // SAFETY: each `b` owns disjoint `[b*de..(b+1)*de)` and `[b*hd..(b+1)*hd)`.
                    unsafe {
                        let h_row =
                            std::slice::from_raw_parts_mut((h_ptr as *mut f32).add(b * de), de);
                        embed_token(target, &embd_ref, tok as usize, h_row);
                        let rc_row =
                            std::slice::from_raw_parts_mut((rope_ptr as *mut f32).add(b * hd), hd);
                        rope_neox_cache_init(
                            pos + b,
                            hd,
                            cfg.rope_freq_base,
                            cfg.n_ctx_train,
                            rc_row,
                        );
                    }
                    b += nth;
                }
                if tid == 0 && n_blk < m_pad {
                    // Zero padded rows ONCE for all 5 layers + output_norm (never overwritten).
                    // SAFETY: tid 0 owns padded rows `[n_blk..m_pad)` before the barrier.
                    unsafe {
                        let pad = m_pad - n_blk;
                        std::ptr::write_bytes((norm_ptr as *mut f32).add(n_blk * de), 0, pad * de);
                        std::ptr::write_bytes(
                            (attn_out_ptr as *mut f32).add(n_blk * q_dim),
                            0,
                            pad * q_dim,
                        );
                        std::ptr::write_bytes(
                            (swiglu_ptr as *mut f32).add(n_blk * ff),
                            0,
                            pad * ff,
                        );
                        std::ptr::write_bytes(
                            (u_norm_ptr as *mut f32).add(n_blk * de),
                            0,
                            pad * de,
                        );
                    }
                }
                ctx.barrier();
                if let Some(t1) = t_p1 {
                    unsafe {
                        *(prof_ptr as *mut u64).add(1) = t1.elapsed().as_micros() as u64;
                    }
                }

                // ---------------------------------------------------------------
                // Phase 2: All 5 dense draft layers inside the SAME pool job
                // ---------------------------------------------------------------
                for (l, layer) in layers.iter().enumerate() {
                    let t_la = if prof && tid == 0 {
                        Some(Instant::now())
                    } else {
                        None
                    };
                    // 2a. Pre-attention RMSNorm (parallel across block rows)
                    let mut b = tid;
                    while b < n_blk {
                        // SAFETY: disjoint row `b`.
                        unsafe {
                            let h_row =
                                std::slice::from_raw_parts((h_ptr as *const f32).add(b * de), de);
                            let n_row = std::slice::from_raw_parts_mut(
                                (norm_ptr as *mut f32).add(b * de),
                                de,
                            );
                            rms_norm_mul_slice(h_row, &layer.attn_norm, n_row, eps);
                        }
                        b += nth;
                    }
                    ctx.barrier();

                    // 2b. Fused Q, K, V projections (1 activation quantize + 0 barriers between Q/K/V!)
                    let q_act = layer.attn_q.act_type();
                    let qkv_same_act =
                        q_act == layer.attn_k.act_type() && q_act == layer.attn_v.act_type();
                    if qkv_same_act {
                        unsafe {
                            quantize_input_in_job(
                                tid,
                                nth,
                                q_act,
                                norm_ptr as *const f32,
                                de,
                                m4,
                                rem,
                                act4_ptr as *mut u8,
                                act1_ptr as *mut u8,
                            );
                        }
                        ctx.barrier();
                        unsafe {
                            matmul_dspark_in_job(
                                tid,
                                nth,
                                &layer.attn_q,
                                norm_ptr as *const f32,
                                act4_ptr as *const u8,
                                act1_ptr as *const u8,
                                q_ptr as *mut f32,
                                q_dim,
                                0,
                                n_blk,
                                m4,
                                rem,
                            );
                            matmul_dspark_in_job(
                                tid,
                                nth,
                                &layer.attn_k,
                                norm_ptr as *const f32,
                                act4_ptr as *const u8,
                                act1_ptr as *const u8,
                                k_blk_ptr as *mut f32,
                                kv_dim,
                                0,
                                n_blk,
                                m4,
                                rem,
                            );
                            matmul_dspark_in_job(
                                tid,
                                nth,
                                &layer.attn_v,
                                norm_ptr as *const f32,
                                act4_ptr as *const u8,
                                act1_ptr as *const u8,
                                v_blk_ptr as *mut f32,
                                kv_dim,
                                0,
                                n_blk,
                                m4,
                                rem,
                            );
                        }
                        ctx.barrier();
                    } else {
                        for (w, dst, stride) in [
                            (&layer.attn_q, q_ptr, q_dim),
                            (&layer.attn_k, k_blk_ptr, kv_dim),
                            (&layer.attn_v, v_blk_ptr, kv_dim),
                        ] {
                            unsafe {
                                quantize_input_in_job(
                                    tid,
                                    nth,
                                    w.act_type(),
                                    norm_ptr as *const f32,
                                    de,
                                    m4,
                                    rem,
                                    act4_ptr as *mut u8,
                                    act1_ptr as *mut u8,
                                );
                            }
                            ctx.barrier();
                            unsafe {
                                matmul_dspark_in_job(
                                    tid,
                                    nth,
                                    w,
                                    norm_ptr as *const f32,
                                    act4_ptr as *const u8,
                                    act1_ptr as *const u8,
                                    dst as *mut f32,
                                    stride,
                                    0,
                                    n_blk,
                                    m4,
                                    rem,
                                );
                            }
                            ctx.barrier();
                        }
                    }

                    // 2c. Parallel per-head QK-norm + NeoX RoPE across all `n_blk * (n_head + n_head_kv)`
                    let total_qk = n_blk * (cfg.n_head + cfg.n_head_kv);
                    let mut idx = tid;
                    while idx < total_qk {
                        let b = idx / (cfg.n_head + cfg.n_head_kv);
                        let rem_h = idx % (cfg.n_head + cfg.n_head_kv);
                        // SAFETY: every `(b, rem_h)` maps to a unique head slice in `q` or `k_blk`.
                        unsafe {
                            let rc = std::slice::from_raw_parts(
                                (rope_ptr as *const f32).add(b * hd),
                                hd,
                            );
                            if rem_h < cfg.n_head {
                                let qh = std::slice::from_raw_parts_mut(
                                    (q_ptr as *mut f32).add(b * q_dim + rem_h * hd),
                                    hd,
                                );
                                if let Some(qn) = &layer.attn_q_norm {
                                    rms_norm_mul_inplace(qh, qn, eps);
                                }
                                rope_neox_apply_inplace(qh, rc);
                            } else {
                                let kvh = rem_h - cfg.n_head;
                                let kh = std::slice::from_raw_parts_mut(
                                    (k_blk_ptr as *mut f32).add(b * kv_dim + kvh * hd),
                                    hd,
                                );
                                if let Some(kn) = &layer.attn_k_norm {
                                    rms_norm_mul_inplace(kh, kn, eps);
                                }
                                rope_neox_apply_inplace(kh, rc);
                            }
                        }
                        idx += nth;
                    }
                    ctx.barrier();

                    // 2d. Parallel Bidirectional Attention with zero-alloc per-thread scratch
                    // SAFETY: thread `tid` owns `attn_scratch[tid]` and disjoint heads `[h0..h1)`.
                    unsafe {
                        let ts = &mut *(attn_scratch_ptr as *mut AttnThreadScratch).add(tid);
                        bidirectional_attention_in_job(
                            tid,
                            nth,
                            cfg,
                            kv_k_ptr as *const u16,
                            kv_vt_ptr as *const u16,
                            kv_n_ctx,
                            kv_v_stride,
                            l,
                            pos,
                            n_blk,
                            std::slice::from_raw_parts(q_ptr as *const f32, n_blk * q_dim),
                            std::slice::from_raw_parts(k_blk_ptr as *const f32, n_blk * kv_dim),
                            std::slice::from_raw_parts(v_blk_ptr as *const f32, n_blk * kv_dim),
                            attn_out_ptr as *mut f32,
                            ts,
                        );
                    }
                    ctx.barrier();

                    // 2e. Attention output projection
                    unsafe {
                        quantize_input_in_job(
                            tid,
                            nth,
                            layer.attn_out.act_type(),
                            attn_out_ptr as *const f32,
                            q_dim,
                            m4,
                            rem,
                            act4_ptr as *mut u8,
                            act1_ptr as *mut u8,
                        );
                    }
                    ctx.barrier();
                    unsafe {
                        matmul_dspark_in_job(
                            tid,
                            nth,
                            &layer.attn_out,
                            attn_out_ptr as *const f32,
                            act4_ptr as *const u8,
                            act1_ptr as *const u8,
                            proj_out_ptr as *mut f32,
                            de,
                            0,
                            n_blk,
                            m4,
                            rem,
                        );
                    }
                    ctx.barrier();

                    // 2f. Fused Residual Add (`h += proj_out`) + Pre-FFN RMSNorm per row (0 barrier between!)
                    let mut b = tid;
                    while b < n_blk {
                        // SAFETY: thread owns disjoint row `b`.
                        unsafe {
                            let h_row =
                                std::slice::from_raw_parts_mut((h_ptr as *mut f32).add(b * de), de);
                            let p_row = std::slice::from_raw_parts(
                                (proj_out_ptr as *const f32).add(b * de),
                                de,
                            );
                            for i in 0..de {
                                h_row[i] += p_row[i];
                            }
                            let n_row = std::slice::from_raw_parts_mut(
                                (norm_ptr as *mut f32).add(b * de),
                                de,
                            );
                            rms_norm_mul_slice(h_row, &layer.ffn_norm, n_row, eps);
                        }
                        b += nth;
                    }
                    ctx.barrier();
                    if let Some(ta) = t_la {
                        unsafe {
                            *(prof_ptr as *mut u64).add(2) += ta.elapsed().as_micros() as u64;
                        }
                    }
                    let t_lf = if prof && tid == 0 {
                        Some(Instant::now())
                    } else {
                        None
                    };

                    // 2g. Fused Gate + Up + L1-hot SwiGLU!
                    let g_act = layer.ffn_gate.act_type();
                    let gu_same_act = g_act == layer.ffn_up.act_type();
                    let (g_range, u_range) = if gu_same_act {
                        unsafe {
                            quantize_input_in_job(
                                tid,
                                nth,
                                g_act,
                                norm_ptr as *const f32,
                                de,
                                m4,
                                rem,
                                act4_ptr as *mut u8,
                                act1_ptr as *mut u8,
                            );
                        }
                        ctx.barrier();
                        unsafe {
                            let gr = matmul_dspark_in_job(
                                tid,
                                nth,
                                &layer.ffn_gate,
                                norm_ptr as *const f32,
                                act4_ptr as *const u8,
                                act1_ptr as *const u8,
                                gate_ptr as *mut f32,
                                ff,
                                0,
                                n_blk,
                                m4,
                                rem,
                            );
                            let ur = matmul_dspark_in_job(
                                tid,
                                nth,
                                &layer.ffn_up,
                                norm_ptr as *const f32,
                                act4_ptr as *const u8,
                                act1_ptr as *const u8,
                                up_ptr as *mut f32,
                                ff,
                                0,
                                n_blk,
                                m4,
                                rem,
                            );
                            (gr, ur)
                        }
                    } else {
                        unsafe {
                            quantize_input_in_job(
                                tid,
                                nth,
                                g_act,
                                norm_ptr as *const f32,
                                de,
                                m4,
                                rem,
                                act4_ptr as *mut u8,
                                act1_ptr as *mut u8,
                            );
                        }
                        ctx.barrier();
                        let gr = unsafe {
                            matmul_dspark_in_job(
                                tid,
                                nth,
                                &layer.ffn_gate,
                                norm_ptr as *const f32,
                                act4_ptr as *const u8,
                                act1_ptr as *const u8,
                                gate_ptr as *mut f32,
                                ff,
                                0,
                                n_blk,
                                m4,
                                rem,
                            )
                        };
                        ctx.barrier();
                        unsafe {
                            quantize_input_in_job(
                                tid,
                                nth,
                                layer.ffn_up.act_type(),
                                norm_ptr as *const f32,
                                de,
                                m4,
                                rem,
                                act4_ptr as *mut u8,
                                act1_ptr as *mut u8,
                            );
                        }
                        ctx.barrier();
                        let ur = unsafe {
                            matmul_dspark_in_job(
                                tid,
                                nth,
                                &layer.ffn_up,
                                norm_ptr as *const f32,
                                act4_ptr as *const u8,
                                act1_ptr as *const u8,
                                up_ptr as *mut f32,
                                ff,
                                0,
                                n_blk,
                                m4,
                                rem,
                            )
                        };
                        (gr, ur)
                    };

                    if g_range == u_range {
                        // FUSED L1-hot SwiGLU on this thread's exact `[r0..r1)` columns!
                        let (r0, r1) = g_range;
                        if r1 > r0 {
                            for b in 0..n_blk {
                                // SAFETY: disjoint `[r0..r1)` columns per thread.
                                unsafe {
                                    let g_s = std::slice::from_raw_parts(
                                        (gate_ptr as *const f32).add(b * ff + r0),
                                        r1 - r0,
                                    );
                                    let u_s = std::slice::from_raw_parts(
                                        (up_ptr as *const f32).add(b * ff + r0),
                                        r1 - r0,
                                    );
                                    let o_s = std::slice::from_raw_parts_mut(
                                        (swiglu_ptr as *mut f32).add(b * ff + r0),
                                        r1 - r0,
                                    );
                                    swiglu_slice(g_s, u_s, o_s);
                                }
                            }
                        }
                        ctx.barrier();
                    } else {
                        ctx.barrier();
                        let c0 = tid * ff / nth;
                        let c1 = (tid + 1) * ff / nth;
                        if c1 > c0 {
                            for b in 0..n_blk {
                                unsafe {
                                    let g_s = std::slice::from_raw_parts(
                                        (gate_ptr as *const f32).add(b * ff + c0),
                                        c1 - c0,
                                    );
                                    let u_s = std::slice::from_raw_parts(
                                        (up_ptr as *const f32).add(b * ff + c0),
                                        c1 - c0,
                                    );
                                    let o_s = std::slice::from_raw_parts_mut(
                                        (swiglu_ptr as *mut f32).add(b * ff + c0),
                                        c1 - c0,
                                    );
                                    swiglu_slice(g_s, u_s, o_s);
                                }
                            }
                        }
                        ctx.barrier();
                    }

                    // 2h. FFN Down projection + Fused L1-hot Residual Add (`h += proj_out`)!
                    unsafe {
                        quantize_input_in_job(
                            tid,
                            nth,
                            layer.ffn_down.act_type(),
                            swiglu_ptr as *const f32,
                            ff,
                            m4,
                            rem,
                            act4_ptr as *mut u8,
                            act1_ptr as *mut u8,
                        );
                    }
                    ctx.barrier();
                    let (d0, d1) = unsafe {
                        matmul_dspark_in_job(
                            tid,
                            nth,
                            &layer.ffn_down,
                            swiglu_ptr as *const f32,
                            act4_ptr as *const u8,
                            act1_ptr as *const u8,
                            proj_out_ptr as *mut f32,
                            de,
                            0,
                            n_blk,
                            m4,
                            rem,
                        )
                    };
                    if d1 > d0 {
                        for b in 0..n_blk {
                            // SAFETY: disjoint `[d0..d1)` columns per thread.
                            unsafe {
                                let hp = (h_ptr as *mut f32).add(b * de + d0);
                                let pp = (proj_out_ptr as *const f32).add(b * de + d0);
                                for i in 0..(d1 - d0) {
                                    *hp.add(i) += *pp.add(i);
                                }
                            }
                        }
                    }
                    ctx.barrier();
                    if let Some(tf) = t_lf {
                        unsafe {
                            *(prof_ptr as *mut u64).add(3) += tf.elapsed().as_micros() as u64;
                        }
                    }
                }

                let t_p3 = if prof && tid == 0 {
                    Some(Instant::now())
                } else {
                    None
                };

                // ---------------------------------------------------------------
                // Phase 3: Final output_norm + 2-slice (or full) lm_head + Fused Top-64 scan
                // ---------------------------------------------------------------
                let mut b = tid;
                while b < n_blk {
                    unsafe {
                        let h_row =
                            std::slice::from_raw_parts((h_ptr as *const f32).add(b * de), de);
                        let u_row = std::slice::from_raw_parts_mut(
                            (u_norm_ptr as *mut f32).add(b * de),
                            de,
                        );
                        rms_norm_mul_slice(h_row, output_norm, u_row, eps);
                    }
                    b += nth;
                }
                ctx.barrier();

                let lm_act = if has_draft_head {
                    Some(QType::Q4K.act())
                } else {
                    match full_lm_head.layout {
                        Layout::Packed(ty) => Some(ty.act()),
                        Layout::F32 => None,
                        Layout::Raw(_) => panic!("unexpected Raw layout for lm_head"),
                    }
                };
                unsafe {
                    quantize_input_in_job(
                        tid,
                        nth,
                        lm_act,
                        u_norm_ptr as *const f32,
                        de,
                        m4,
                        rem,
                        act4_ptr as *mut u8,
                        act1_ptr as *mut u8,
                    );
                }
                ctx.barrier();

                let (s0, s1, d0, d1) = if let Some(dh) = draft_head {
                    // Slice 0: static core (Q4_K_8x8)
                    let (sr0, sr1) = unsafe {
                        matmul_packed_in_job(
                            tid,
                            nth,
                            QType::Q4K,
                            dh.static_w.as_ptr(),
                            de,
                            n_static,
                            act4_ptr as *const u8,
                            act1_ptr as *const u8,
                            logits_ptr as *mut f32,
                            n_rows,
                            0,
                            m4,
                            rem,
                        )
                    };
                    // Slice 1: dynamic session slice (Q4_K_8x8)
                    let (dr0, dr1) = if n_dyn > 0 {
                        unsafe {
                            matmul_packed_in_job(
                                tid,
                                nth,
                                QType::Q4K,
                                dh.dyn_w.as_ptr(),
                                de,
                                n_dyn,
                                act4_ptr as *const u8,
                                act1_ptr as *const u8,
                                logits_ptr as *mut f32,
                                n_rows,
                                n_static,
                                m4,
                                rem,
                            )
                        }
                    } else {
                        (0, 0)
                    };
                    (sr0, sr1, n_static + dr0, n_static + dr1)
                } else {
                    let (r0, r1) = unsafe {
                        matmul_weight_ref_in_job(
                            tid,
                            nth,
                            &full_lm_head,
                            u_norm_ptr as *const f32,
                            act4_ptr as *const u8,
                            act1_ptr as *const u8,
                            logits_ptr as *mut f32,
                            n_rows,
                            0,
                            n_blk,
                            m4,
                            rem,
                        )
                    };
                    (r0, r1, 0, 0)
                };

                if use_top64 {
                    // Fused L1/L2-hot local Top-64 extraction for each slot `k in i_beg..n_blk`!
                    for k in i_beg..n_blk {
                        let dst_off = (tid * MAX_LANES + k) * MARKOV_TOP_K;
                        // SAFETY: thread `tid` owns `top64_partials[dst_off..dst_off+64]`.
                        unsafe {
                            let dst = std::slice::from_raw_parts_mut(
                                (top64_part_ptr as *mut (u32, f32)).add(dst_off),
                                MARKOV_TOP_K,
                            );
                            let row = std::slice::from_raw_parts(
                                (logits_ptr as *const f32).add(k * n_rows),
                                n_rows,
                            );
                            extract_top64_two_ranges(row, s0..s1, d0..d1, dst);
                        }
                    }
                    ctx.barrier();

                    // Parallel merge across slots `k in i_beg..n_blk` (1 thread per slot!).
                    let n_slots = n_blk - i_beg;
                    let mut si = tid;
                    while si < n_slots {
                        let k = i_beg + si;
                        // SAFETY: each slot `k` is owned by a unique thread.
                        unsafe {
                            let g_dst = std::slice::from_raw_parts_mut(
                                (top64_glob_ptr as *mut (u32, f32)).add(k * MARKOV_TOP_K),
                                MARKOV_TOP_K,
                            );
                            let cnt = merge_top64_partials(
                                top64_part_ptr as *const (u32, f32),
                                nth,
                                k,
                                g_dst,
                            );
                            *(top64_cnt_ptr as *mut usize).add(k) = cnt;
                        }
                        si += nth;
                    }
                    ctx.barrier();
                    if let Some(t3) = t_p3 {
                        unsafe {
                            *(prof_ptr as *mut u64).add(4) = t3.elapsed().as_micros() as u64;
                        }
                    }
                    let t_p4 = if prof && tid == 0 {
                        Some(Instant::now())
                    } else {
                        None
                    };

                    // Phase 4: Thread 0 runs sequential confidence + Top-64 NEON vbfdotq_f32 Markov!
                    if tid == 0 {
                        let rank = cfg.markov_rank;
                        let mut prev = x_anchor;
                        let mut survival = 1.0f32;
                        let mut len = 0usize;
                        let mut evals = 0u64;
                        // SAFETY: tid 0 exclusively owns `w1_f32`, `out_drafts`, `out_confs`, `out_len`.
                        unsafe {
                            let w1_f32 =
                                std::slice::from_raw_parts_mut(w1_f32_ptr as *mut f32, rank);
                            for k in i_beg..n_blk {
                                let w1_off = (prev as usize) * rank;
                                let w1_bf16 = &markov_w1[w1_off..w1_off + rank];

                                let conf = if let Some(cw) = conf_proj_w {
                                    for r in 0..rank {
                                        w1_f32[r] = bf16_to_f32_scalar(w1_bf16[r]);
                                    }
                                    let uk = std::slice::from_raw_parts(
                                        (u_norm_ptr as *const f32).add(k * de),
                                        de,
                                    );
                                    let z = dot_f32_slice(&cw[..de], uk)
                                        + dot_f32_slice(&cw[de..de + rank], w1_f32)
                                        + conf_proj_b;
                                    1.0 / (1.0 + (-z).exp())
                                } else {
                                    1.0
                                };
                                survival *= conf;
                                if conf_thresh > 0.0 && conf_proj_w.is_some() {
                                    let metric = match conf_mode {
                                        ConfMode::PerToken => conf,
                                        ConfMode::Survival => survival,
                                    };
                                    if metric < conf_thresh {
                                        break;
                                    }
                                }

                                let cnt = *(top64_cnt_ptr as *const usize).add(k);
                                let cands = std::slice::from_raw_parts(
                                    (top64_glob_ptr as *const (u32, f32)).add(k * MARKOV_TOP_K),
                                    cnt,
                                );
                                let mut best_row = 0usize;
                                let mut best_score = f32::NEG_INFINITY;
                                for &(r_u32, base_lv) in cands {
                                    let r = r_u32 as usize;
                                    let w2_row = match draft_head {
                                        Some(dh) => dh.row_w2(r),
                                        None => &markov_w2[r * rank..(r + 1) * rank],
                                    };
                                    let s = base_lv + dot_bf16_bf16(w2_row, w1_bf16);
                                    if s > best_score || (s == best_score && r < best_row) {
                                        best_score = s;
                                        best_row = r;
                                    }
                                }
                                evals += cnt as u64;

                                let tok = match draft_head {
                                    Some(dh) => dh.row_to_token(best_row),
                                    None => best_row as u32,
                                };
                                *(out_drafts_ptr as *mut u32).add(len) = tok;
                                *(out_confs_ptr as *mut f32).add(len) = conf;
                                len += 1;
                                prev = tok;
                            }
                            *(out_len_ptr as *mut usize) = len;
                            *(top64_evals_ptr as *mut u64) = evals;
                            if let Some(t4) = t_p4 {
                                *(prof_ptr as *mut u64).add(5) = t4.elapsed().as_micros() as u64;
                            }
                        }
                    }
                }
            });
        }

        if prof {
            eprintln!(
                "  [prof us] inj={} emb={} attn5={} ffn5={} lm+top64={} markov={}",
                prof_us[0], prof_us[1], prof_us[2], prof_us[3], prof_us[4], prof_us[5]
            );
        }

        // Commit lazy injection state if Phase 0 ran.
        if n_pend > 0 {
            self.kv.len += n_pend;
            self.pending_taps.clear();
            self.pending_count = 0;
        }

        if use_top64 {
            self.bb_rows_eval += top64_evals;
            self.bb_rows_total += (out_len * n_rows) as u64;
            let drafts = out_drafts[..out_len].to_vec();
            let confs = out_confs[..out_len].to_vec();
            return (drafts, confs);
        }

        // Exact Cauchy-Schwarz fallback (`OXE_DSPARK_MARKOV=exact` debug mode).
        let rank = self.cfg.markov_rank;
        let mut prev = x_anchor;
        let mut drafts = Vec::with_capacity(max_d);
        let mut confs = Vec::with_capacity(max_d);
        let mut survival = 1.0f32;

        for k in i_beg..n_blk {
            let w1_off = (prev as usize) * rank;
            let mut w1_sq = 0.0f32;
            for r in 0..rank {
                let v = bf16_to_f32_scalar(self.markov_w1[w1_off + r]);
                self.scratch.w1_f32[r] = v;
                w1_sq += v * v;
            }
            let w1_norm = w1_sq.sqrt();

            let conf = if let Some(cw) = &self.conf_proj_w {
                let uk = &self.scratch.u_norm[k * de..(k + 1) * de];
                let z = dot_f32_slice(&cw[..de], uk)
                    + dot_f32_slice(&cw[de..de + rank], &self.scratch.w1_f32[..rank])
                    + self.conf_proj_b;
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

            let base_row = &self.scratch.logits[k * n_rows..(k + 1) * n_rows];
            let (best_row, evals) = match &self.draft_head {
                Some(dh) => {
                    exact_markov_argmax_2slice(base_row, dh, &self.scratch.w1_f32[..rank], w1_norm)
                }
                None => exact_markov_argmax_parallel(
                    pool,
                    base_row,
                    &self.markov_w2,
                    &self.markov_w2_norms,
                    &self.scratch.w1_f32[..rank],
                    w1_norm,
                ),
            };
            self.bb_rows_eval += evals as u64;
            self.bb_rows_total += n_rows as u64;

            let tok = match &self.draft_head {
                Some(dh) => dh.row_to_token(best_row),
                None => best_row as u32,
            };
            drafts.push(tok);
            prev = tok;
        }

        (drafts, confs)
    }
}

/// Exact Cauchy-Schwarz branch-and-bound over a 2-slice `DraftVocabHead` (debug mode).
fn exact_markov_argmax_2slice(
    base_logits: &[f32],
    dh: &DraftVocabHead,
    w1: &[f32],
    w1_norm: f32,
) -> (usize, usize) {
    let n = base_logits.len();
    if n == 0 {
        return (0, 0);
    }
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
        let s = base_logits[v] + dot_bf16_f32(dh.row_w2(v), w1);
        evals += 1;
        if s > best_score || (s == best_score && v < best_idx) {
            best_score = s;
            best_idx = v;
        }
    }
    let w1_bound = w1_norm * (1.0 + 1e-4);
    let eps = 1e-4f32;
    for v in 0..n {
        let ub = base_logits[v] + w1_bound * dh.row_norm(v) + eps;
        if ub < best_score {
            continue;
        }
        let s = base_logits[v] + dot_bf16_f32(dh.row_w2(v), w1);
        evals += 1;
        if s > best_score || (s == best_score && v < best_idx) {
            best_score = s;
            best_idx = v;
        }
    }
    (best_idx, evals)
}

/// Extract Top-64 `(row_idx, logit)` from up to two disjoint column ranges `[r0..r1)` and `[d0..d1)`.
#[inline]
fn extract_top64_two_ranges(
    row: &[f32],
    r_static: std::ops::Range<usize>,
    r_dyn: std::ops::Range<usize>,
    dst: &mut [(u32, f32)],
) {
    debug_assert_eq!(dst.len(), MARKOV_TOP_K);
    let mut count = 0usize;
    let mut min_val = f32::INFINITY;
    let mut min_pos = 0usize;

    let mut scan_range = |rng: std::ops::Range<usize>| {
        for r in rng {
            let lv = row[r];
            if count < MARKOV_TOP_K {
                dst[count] = (r as u32, lv);
                if lv < min_val {
                    min_val = lv;
                    min_pos = count;
                }
                count += 1;
            } else if lv > min_val {
                dst[min_pos] = (r as u32, lv);
                let mut mv = dst[0].1;
                let mut mp = 0usize;
                for j in 1..MARKOV_TOP_K {
                    let v = dst[j].1;
                    if v < mv {
                        mv = v;
                        mp = j;
                    }
                }
                min_val = mv;
                min_pos = mp;
            }
        }
    };

    scan_range(r_static);
    scan_range(r_dyn);

    for slot in &mut dst[count..MARKOV_TOP_K] {
        *slot = (u32::MAX, f32::NEG_INFINITY);
    }
}

/// Merge `nth` per-thread Top-64 arrays for slot `k` into `dst[0..cnt]` (`cnt <= 64`).
///
/// # Safety
/// `partials` must point to at least `nth * MAX_LANES * MARKOV_TOP_K` initialized entries.
#[inline]
unsafe fn merge_top64_partials(
    partials: *const (u32, f32),
    nth: usize,
    k: usize,
    dst: &mut [(u32, f32)],
) -> usize {
    debug_assert_eq!(dst.len(), MARKOV_TOP_K);
    let mut count = 0usize;
    let mut min_val = f32::INFINITY;
    let mut min_pos = 0usize;

    for tid in 0..nth {
        let src = std::slice::from_raw_parts(
            partials.add((tid * MAX_LANES + k) * MARKOV_TOP_K),
            MARKOV_TOP_K,
        );
        for &(r, lv) in src {
            if r == u32::MAX {
                break;
            }
            if count < MARKOV_TOP_K {
                dst[count] = (r, lv);
                if lv < min_val {
                    min_val = lv;
                    min_pos = count;
                }
                count += 1;
            } else if lv > min_val {
                dst[min_pos] = (r, lv);
                let mut mv = dst[0].1;
                let mut mp = 0usize;
                for j in 1..MARKOV_TOP_K {
                    let v = dst[j].1;
                    if v < mv {
                        mv = v;
                        mp = j;
                    }
                }
                min_val = mv;
                min_pos = mp;
            }
        }
    }
    count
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

    let w1_bound = w1_norm * (1.0 + 1e-4);
    let eps = 1e-4f32;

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

// ---------------------------------------------------------------------------
// Online SpecCostModel (Optimal Stopping)
// ---------------------------------------------------------------------------

/// Online throughput cost model for optimal draft-length stopping:
///   `k* = argmax_{k in 0..=max_d} (1 + sum_{i=1}^k S_i) / (T_draft + V(k + 1))`
/// where `S_i = prod_{j<=i} p_j` uses calibrated `conf_proj` probabilities and EWMA
/// `draft_ms` / `verify_ms(M)` (`M = 1..=MAX_LANES`).
#[derive(Clone, Debug)]
pub struct SpecCostModel {
    /// EWMA neural draft time (ms).
    pub draft_ms: f64,
    draft_obs: u32,
    /// Per-batch-size (`M = 1..=MAX_LANES`) EWMA verify time (ms).
    verify_ms: [f64; MAX_LANES + 1],
    verify_obs: [u32; MAX_LANES + 1],
    /// Online linear verify latency model `V(M) = v_base + v_slope * (M - 1)` for unobserved `M`.
    v_base: f64,
    v_slope: f64,
    /// Online confidence calibration (`cal_acc / cal_pred`).
    cal_pred_sum: f64,
    cal_acc_sum: f64,
    /// Per-slot fallback empirical conditional acceptance when `conf_proj` is absent.
    slot_succ: [f64; MAX_LANES],
    slot_tries: [f64; MAX_LANES],
}

impl Default for SpecCostModel {
    fn default() -> Self {
        Self::new()
    }
}

impl SpecCostModel {
    pub fn new() -> Self {
        Self {
            draft_ms: 3.5,
            draft_obs: 0,
            verify_ms: [0.0; MAX_LANES + 1],
            verify_obs: [0; MAX_LANES + 1],
            // Linear MoE verify cold-start prior: V(M) = 17.5 + 5.3 * (M - 1) ms
            // (matches MiniCPM5-15B-A2.5B on 8 Oryon cores within <1 ms for M = 1..8).
            v_base: 17.5,
            v_slope: 5.3,
            // Strong unbiased prior: trust conf_proj directly and adapt gently.
            cal_pred_sum: 24.0,
            cal_acc_sum: 24.0,
            slot_succ: [0.75; MAX_LANES],
            slot_tries: [1.0; MAX_LANES],
        }
    }

    pub fn observe_draft(&mut self, ms: f64) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        if self.draft_obs == 0 {
            self.draft_ms = ms;
        } else {
            self.draft_ms = 0.75 * self.draft_ms + 0.25 * ms;
        }
        self.draft_obs = self.draft_obs.saturating_add(1);
    }

    pub fn observe_verify(&mut self, m: usize, ms: f64) {
        if m == 0 || m > MAX_LANES || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        if self.verify_obs[m] == 0 {
            self.verify_ms[m] = ms;
        } else {
            self.verify_ms[m] = 0.75 * self.verify_ms[m] + 0.25 * ms;
        }
        self.verify_obs[m] = self.verify_obs[m].saturating_add(1);
        self.refit_linear();
    }

    #[inline]
    fn moe_phi(m: usize) -> f64 {
        (m - 1) as f64
    }

    fn refit_linear(&mut self) {
        let mut n = 0.0f64;
        let mut sx = 0.0f64;
        let mut sy = 0.0f64;
        let mut sxx = 0.0f64;
        let mut sxy = 0.0f64;
        let mut single_m = 0usize;
        let mut single_y = 0.0f64;
        for m in 1..=MAX_LANES {
            if self.verify_obs[m] > 0 {
                let x = Self::moe_phi(m);
                let y = self.verify_ms[m];
                n += 1.0;
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
                single_m = m;
                single_y = y;
            }
        }
        if n == 1.0 {
            let prior_y = 17.5 + 5.3 * Self::moe_phi(single_m);
            let ratio = (single_y / prior_y).clamp(0.1, 20.0);
            self.v_base = 17.5 * ratio;
            self.v_slope = 5.3 * ratio;
        } else if n >= 2.0 {
            let denom = n * sxx - sx * sx;
            if denom > 1e-9 {
                let slope = ((n * sxy - sx * sy) / denom).clamp(0.1, 500.0);
                let base = ((sy - slope * sx) / n).max(0.5);
                self.v_slope = slope;
                self.v_base = base;
            }
        }
    }

    /// Estimate verify latency `V(M)` (ms) for batch size `M = k + 1` (`1..=MAX_LANES`).
    #[inline]
    pub fn predict_verify_ms(&self, m: usize) -> f64 {
        let m = m.clamp(1, MAX_LANES);
        let curve = self.v_base + self.v_slope * Self::moe_phi(m);
        if self.verify_obs[m] >= 2 {
            self.verify_ms[m]
        } else if self.verify_obs[m] == 1 {
            0.5 * self.verify_ms[m] + 0.5 * curve
        } else {
            curve
        }
    }

    /// Update confidence calibration & per-slot acceptance rates after verifying `k` drafts where
    /// `accepted` were accepted (`0 <= accepted <= k`).
    pub fn observe_acceptance(&mut self, confs: &[f32], accepted: usize, has_conf_head: bool) {
        let k = confs.len();
        let tested = (accepted + 1).min(k);
        for i in 0..tested {
            let y = if i < accepted { 1.0 } else { 0.0 };
            self.slot_succ[i] = 0.94 * self.slot_succ[i] + y;
            self.slot_tries[i] = 0.94 * self.slot_tries[i] + 1.0;
            if has_conf_head {
                let c = (confs[i] as f64).clamp(0.01, 0.999);
                self.cal_pred_sum = 0.98 * self.cal_pred_sum + c;
                self.cal_acc_sum = 0.98 * self.cal_acc_sum + y;
            }
        }
    }

    /// Choose optimal draft count `k* in 0..=confs.len()` maximizing steady-state tokens/ms:
    ///   `k* = argmax_k (1 + sum_{i=1}^k S_i) / (T_draft + V(k + 1))`.
    pub fn choose_k(&self, confs: &[f32], has_conf_head: bool) -> usize {
        let max_k = confs.len().min(MAX_LANES - 1);
        if max_k == 0 {
            return 0;
        }
        let cal = if has_conf_head {
            (self.cal_acc_sum / self.cal_pred_sum.max(1e-6)).clamp(0.92, 1.15)
        } else {
            1.0
        };

        let t_draft = self.draft_ms.max(0.1);
        let mut best_k = 0usize;
        let mut best_tps = 1.0 / (t_draft + self.predict_verify_ms(1));

        let mut survival = 1.0f64;
        let mut expected_toks = 1.0f64;
        let mut prev_v = self.predict_verify_ms(1);

        for k in 1..=max_k {
            let p_i = if has_conf_head {
                (confs[k - 1] as f64 * cal).clamp(0.0, 1.0)
            } else {
                (self.slot_succ[k - 1] / self.slot_tries[k - 1].max(1e-6)).clamp(0.0, 1.0)
            };
            survival *= p_i;
            expected_toks += survival;
            let v_m = self.predict_verify_ms(k + 1).max(prev_v);
            prev_v = v_m;
            let tps = expected_toks / (t_draft + v_m);
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        best_k
    }
}

// ---------------------------------------------------------------------------
// O(1) Incremental Dynamic Suffix Automaton (SAM) for Zero-Cost Verbatim Bypass
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SamState {
    len: u32,
    link: i32,
    first_end_pos: u32,
    latest_end_pos: u32,
    /// Small adjacency list for non-root states (average out-degree < 2).
    next: Vec<(u32, u32)>,
}

impl SamState {
    #[inline]
    fn get(&self, tok: u32) -> Option<u32> {
        for &(k, v) in &self.next {
            if k == tok {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    fn set(&mut self, tok: u32, dst: u32) {
        for entry in &mut self.next {
            if entry.0 == tok {
                entry.1 = dst;
                return;
            }
        }
        self.next.push((tok, dst));
    }
}

/// Lightweight O(1)-amortized incremental Suffix Automaton over committed prompt + output tokens.
/// Enables `0.00 ms` verbatim drafting on code/edit/RAG/repetitive spans (100% lossless via target verify).
#[derive(Clone, Debug)]
pub struct SuffixAutomaton {
    tokens: Vec<u32>,
    states: Vec<SamState>,
    root_next: HashMap<u32, u32>,
    last: usize,
}

impl Default for SuffixAutomaton {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixAutomaton {
    pub fn new() -> Self {
        let mut s = Self {
            tokens: Vec::new(),
            states: Vec::with_capacity(64),
            root_next: HashMap::new(),
            last: 0,
        };
        s.init_root();
        s
    }

    fn init_root(&mut self) {
        self.states.clear();
        self.root_next.clear();
        self.states.push(SamState {
            len: 0,
            link: -1,
            first_end_pos: u32::MAX,
            latest_end_pos: u32::MAX,
            next: Vec::new(),
        });
        self.last = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    #[inline]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.init_root();
    }

    pub fn rewind(&mut self, new_len: usize) {
        if new_len >= self.tokens.len() {
            return;
        }
        let kept = self.tokens[..new_len].to_vec();
        self.reset();
        self.extend_slice(&kept);
    }

    pub fn rebuild_from(&mut self, toks: &[u32]) {
        if self.tokens.as_slice() == toks {
            return;
        }
        self.reset();
        self.extend_slice(toks);
    }

    #[inline]
    fn trans_get(&self, state: usize, tok: u32) -> Option<u32> {
        if state == 0 {
            self.root_next.get(&tok).copied()
        } else {
            self.states[state].get(tok)
        }
    }

    #[inline]
    fn trans_set(&mut self, state: usize, tok: u32, dst: u32) {
        if state == 0 {
            self.root_next.insert(tok, dst);
        } else {
            self.states[state].set(tok, dst);
        }
    }

    /// Append one token in O(1) amortized time.
    pub fn extend(&mut self, tok: u32) {
        let idx = self.tokens.len() as u32;
        self.tokens.push(tok);

        let cur = self.states.len();
        let cur_len = self.states[self.last].len + 1;
        self.states.push(SamState {
            len: cur_len,
            link: 0,
            first_end_pos: idx,
            latest_end_pos: idx,
            next: Vec::new(),
        });

        let mut p = self.last as i32;
        while p != -1 && self.trans_get(p as usize, tok).is_none() {
            self.trans_set(p as usize, tok, cur as u32);
            p = self.states[p as usize].link;
        }

        if p == -1 {
            self.states[cur].link = 0;
        } else {
            let p_u = p as usize;
            let q = self.trans_get(p_u, tok).unwrap() as usize;
            if self.states[p_u].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
                self.states[q].latest_end_pos = idx;
            } else {
                let clone = self.states.len();
                let q_clone = SamState {
                    len: self.states[p_u].len + 1,
                    link: self.states[q].link,
                    first_end_pos: self.states[q].first_end_pos,
                    latest_end_pos: self.states[q].latest_end_pos,
                    next: self.states[q].next.clone(),
                };
                self.states.push(q_clone);
                let mut pp = p;
                while pp != -1 {
                    let pp_u = pp as usize;
                    if self.trans_get(pp_u, tok) == Some(q as u32) {
                        self.trans_set(pp_u, tok, clone as u32);
                        pp = self.states[pp_u].link;
                    } else {
                        break;
                    }
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
                self.states[clone].latest_end_pos = idx;
            }
        }
        self.last = cur;
    }

    pub fn extend_slice(&mut self, toks: &[u32]) {
        self.tokens.reserve(toks.len());
        self.states.reserve(toks.len() * 2);
        for &t in toks {
            self.extend(t);
        }
    }

    /// Query the longest suffix of `[tokens[..], x_anchor]` matching an earlier span in `tokens`.
    /// When match length `>= min_match` and `>= min_avail` continuation tokens follow the matched
    /// position, writes up to `max_draft` continuation tokens into `out` and returns `true`.
    pub fn try_draft(
        &self,
        x_anchor: u32,
        min_match: usize,
        min_avail: usize,
        max_draft: usize,
        out: &mut Vec<u32>,
    ) -> bool {
        out.clear();
        let n = self.tokens.len();
        if n < min_match + min_avail || max_draft == 0 {
            return false;
        }

        // Walk the last `min(n, SAM_QUERY_WINDOW - 1)` committed tokens followed by `x_anchor`.
        let start = n.saturating_sub(SAM_QUERY_WINDOW - 1);
        let mut v = 0usize;
        let mut l = 0usize;
        for &t in self.tokens[start..n]
            .iter()
            .chain(std::iter::once(&x_anchor))
        {
            while v != 0 && self.trans_get(v, t).is_none() {
                v = self.states[v].link as usize;
                l = self.states[v].len as usize;
            }
            if let Some(nxt) = self.trans_get(v, t) {
                v = nxt as usize;
                l += 1;
            } else {
                v = 0;
                l = 0;
            }
        }

        if l < min_match {
            return false;
        }

        // Prefer the most recent occurrence with enough following tokens, falling back to first
        // occurrence and shorter suffix links (still >= min_match).
        let mut cur = v;
        let mut cur_len = l;
        while cur != 0 && cur_len >= min_match {
            let st = &self.states[cur];
            for ep_u32 in [st.latest_end_pos, st.first_end_pos] {
                if ep_u32 == u32::MAX {
                    continue;
                }
                let ep = ep_u32 as usize;
                if ep + 1 < n {
                    let avail = n - (ep + 1);
                    if avail >= min_avail {
                        let take = avail.min(max_draft);
                        out.extend_from_slice(&self.tokens[ep + 1..ep + 1 + take]);
                        return true;
                    }
                }
            }
            if st.link <= 0 {
                break;
            }
            cur = st.link as usize;
            cur_len = self.states[cur].len as usize;
        }
        false
    }
}

// ---------------------------------------------------------------------------
// Snapshot & Persistence Metadata for DSparkDriver
// ---------------------------------------------------------------------------

const DSPARK_KV_MAGIC: &[u8; 8] = b"DSPKKV01";

/// Compact RAM/disk snapshot descriptor for [`DsparkDriver`] (live KV stays in place for RAM
/// restore; segmented disk store saves KV rows via `write_kv_rows`/`read_kv_rows`).
#[derive(Clone, Debug)]
pub struct DsparkSnapshot {
    pub kv_len: usize,
    pub sam_tokens: Vec<u32>,
}

impl DsparkSnapshot {
    pub fn bytes(&self) -> usize {
        16 + self.sam_tokens.len() * 4
    }

    pub fn write(&self, w: &mut dyn Write) -> std::io::Result<()> {
        w.write_all(&(self.kv_len as u64).to_le_bytes())?;
        w.write_all(&(self.sam_tokens.len() as u64).to_le_bytes())?;
        for &t in &self.sam_tokens {
            w.write_all(&t.to_le_bytes())?;
        }
        Ok(())
    }

    pub fn read(r: &mut dyn Read, expected_pos: usize) -> std::io::Result<Self> {
        let mut u = [0u8; 8];
        r.read_exact(&mut u)?;
        let kv_len = u64::from_le_bytes(u) as usize;
        r.read_exact(&mut u)?;
        let sam_len = u64::from_le_bytes(u) as usize;
        if kv_len != expected_pos || sam_len > expected_pos {
            return Err(std::io::Error::other("DSpark snapshot position mismatch"));
        }
        let mut raw = vec![0u8; sam_len * 4];
        r.read_exact(&mut raw)?;
        let sam_tokens = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Ok(Self { kv_len, sam_tokens })
    }
}

// ---------------------------------------------------------------------------
// DsparkStats & DsparkDriver
// ---------------------------------------------------------------------------

/// Statistics accumulated by [`DsparkDriver`].
#[derive(Clone, Debug, Default)]
pub struct DsparkStats {
    pub steps: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub accepted_at: [u64; MAX_LANES],
    pub tokens_out: u64,
    pub plain_steps: u64,
    pub sam_steps: u64,
    pub sam_drafted: u64,
    pub sam_accepted: u64,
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

/// 100% lossless speculative decoding driver pairing a target [`Engine`] with a [`DsparkModel`],
/// online [`SpecCostModel`] optimal stopping, lazy deferred KV injection, and O(1) SAM bypass.
pub struct DsparkDriver {
    pub model: DsparkModel,
    pub depth: usize,
    pub conf_thresh: f32,
    pub conf_mode: ConfMode,
    pub use_optimal_stop: bool,
    pub sam_enabled: bool,
    pub cost_model: SpecCostModel,
    pub sam: SuffixAutomaton,
    pub stats: DsparkStats,
    /// Last speculative step `(pos0, committed_count)` for `rewind()`.
    last: Option<(usize, usize)>,
    /// Reusable buffer for packing `a + 1` committed lanes' tapped features.
    commit_taps: Vec<f32>,
    /// Reusable buffer for SAM bypass drafts.
    sam_draft_buf: Vec<u32>,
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
        eng.set_hidden_tap(&model.cfg.tap_layers);
        let tap_dim = model.cfg.tap_layers.len() * model.cfg.n_embd;
        let use_optimal_stop = optimal_stop_from_env();
        let conf_thresh = conf_thresh_from_env().unwrap_or(0.65);
        Ok(Self {
            model,
            depth,
            conf_thresh,
            conf_mode: ConfMode::from_env(),
            use_optimal_stop,
            sam_enabled: sam_enabled_from_env(),
            cost_model: SpecCostModel::new(),
            sam: SuffixAutomaton::new(),
            stats: DsparkStats::default(),
            last: None,
            commit_taps: Vec::with_capacity(MAX_LANES * tap_dim),
            sam_draft_buf: Vec::with_capacity(MAX_LANES),
        })
    }

    pub fn stop_policy_summary(&self) -> String {
        if self.use_optimal_stop {
            "optimal".to_string()
        } else {
            format!("fixed({:.2})", self.conf_thresh)
        }
    }

    pub fn reset(&mut self) {
        self.model.reset();
        self.sam.reset();
        self.last = None;
    }

    /// Re-sync draft KV position and SAM after an engine rewind or snapshot restore.
    pub fn sync(&mut self, pos: usize) {
        self.model.rewind(pos);
        self.sam.rewind(pos);
        self.last = None;
    }

    /// Flush any lazily queued tapped hidden states into the materialized DSpark KV cache.
    pub fn flush_pending<P: Team + ?Sized>(&mut self, pool: &P) {
        self.model.flush_pending(pool);
    }

    #[inline]
    pub fn kv_row_bytes(&self) -> usize {
        self.model.kv_row_bytes()
    }

    /// Write materialized DSpark KV rows `[a, b)` (call `flush_pending` first when live).
    pub fn write_kv_rows(&self, a: usize, b: usize, w: &mut dyn Write) -> std::io::Result<()> {
        self.model.kv.write_rows(a, b, w)
    }

    /// Read DSpark KV rows into `[a, b)` (does not change `kv.len`; follow with `restore_snapshot`).
    pub fn read_kv_rows(&mut self, a: usize, b: usize, r: &mut dyn Read) -> std::io::Result<()> {
        self.model.kv.read_rows(a, b, r)
    }

    /// Take a compact snapshot (flushes deferred taps so live KV is complete up to `kv_len`).
    pub fn snapshot<P: Team + ?Sized>(&mut self, pool: &P) -> DsparkSnapshot {
        self.flush_pending(pool);
        DsparkSnapshot {
            kv_len: self.model.kv.len,
            sam_tokens: self.sam.tokens().to_vec(),
        }
    }

    /// Restore DSpark KV length, SAM history, and dynamic hot-vocab slice from a snapshot.
    pub fn restore_snapshot(&mut self, snap: &DsparkSnapshot) {
        self.model.pending_taps.clear();
        self.model.pending_count = 0;
        self.model.kv.len = snap.kv_len;
        self.sam.rebuild_from(&snap.sam_tokens);
        self.model.observe_tokens(&snap.sam_tokens);
        self.last = None;
    }

    /// Serialize complete DSpark KV cache (`0..kv_len`) + SAM token history for `save_state`.
    /// Call `flush_pending` beforehand so `kv_len == materialized_kv_len`.
    pub fn save_kv(&self, w: &mut dyn Write) -> std::io::Result<()> {
        let kv_len = self.model.kv.len;
        w.write_all(DSPARK_KV_MAGIC)?;
        w.write_all(&(kv_len as u64).to_le_bytes())?;
        w.write_all(&(self.model.cfg.n_layer as u32).to_le_bytes())?;
        w.write_all(&(self.model.cfg.n_head_kv as u32).to_le_bytes())?;
        w.write_all(&(self.model.cfg.head_dim as u32).to_le_bytes())?;
        let sam_toks = self.sam.tokens();
        w.write_all(&(sam_toks.len() as u64).to_le_bytes())?;
        self.model.kv.write_rows(0, kv_len, w)?;
        for &t in sam_toks {
            w.write_all(&t.to_le_bytes())?;
        }
        Ok(())
    }

    /// Deserialize complete DSpark KV cache + SAM token history for `load_state`.
    pub fn load_kv(&mut self, r: &mut dyn Read, expected_pos: usize) -> std::io::Result<()> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != DSPARK_KV_MAGIC {
            return Err(std::io::Error::other("DSpark KV state bad magic"));
        }
        let mut u8b = [0u8; 8];
        let mut u4b = [0u8; 4];
        r.read_exact(&mut u8b)?;
        let kv_len = u64::from_le_bytes(u8b) as usize;
        r.read_exact(&mut u4b)?;
        let n_layer = u32::from_le_bytes(u4b) as usize;
        r.read_exact(&mut u4b)?;
        let n_head_kv = u32::from_le_bytes(u4b) as usize;
        r.read_exact(&mut u4b)?;
        let head_dim = u32::from_le_bytes(u4b) as usize;
        r.read_exact(&mut u8b)?;
        let sam_len = u64::from_le_bytes(u8b) as usize;

        if kv_len != expected_pos
            || kv_len > self.model.kv.n_ctx
            || n_layer != self.model.cfg.n_layer
            || n_head_kv != self.model.cfg.n_head_kv
            || head_dim != self.model.cfg.head_dim
            || sam_len > expected_pos
        {
            return Err(std::io::Error::other(
                "DSpark KV state header does not match model or position",
            ));
        }

        self.model.kv.read_rows(0, kv_len, r)?;
        let mut raw_sam = vec![0u8; sam_len * 4];
        r.read_exact(&mut raw_sam)?;
        let sam_tokens: Vec<u32> = raw_sam
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        self.model.pending_taps.clear();
        self.model.pending_count = 0;
        self.model.kv.len = kv_len;
        self.sam.rebuild_from(&sam_tokens);
        self.model.observe_tokens(&sam_tokens);
        self.last = None;
        Ok(())
    }

    /// Prefill prompt tokens through target `Engine` (recording tapped hidden states), inject
    /// them into the DSpark KV cache, seed SAM, and warm the 2-slice dynamic draft vocab.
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
        self.sam.extend_slice(toks);
        self.model.observe_tokens(toks);
        self.model.observe_tokens(&[g]);
        let t2 = Instant::now();
        self.stats.prefill_s += (t1 - t0).as_secs_f64();
        self.stats.prefill_inject_s += (t2 - t1).as_secs_f64();
        self.stats.prefill_tokens += toks.len() as u64;
        self.last = None;
        g
    }

    /// One plain (non-speculative) target step that keeps the DSpark KV cache & SAM in sync
    /// (with lazy deferred KV injection).
    pub fn step_plain<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        x: u32,
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let p = eng.pos();
        let t0 = Instant::now();
        let g = eng.step(pool, x);
        let t1 = Instant::now();
        self.cost_model
            .observe_verify(1, (t1 - t0).as_secs_f64() * 1e3);
        let tapped = eng.tapped_lane(0);
        if self.model.kv_len() == p {
            self.model.queue_target_features(tapped, p, 1);
        } else {
            self.model.push_target_features(pool, tapped, p, 1);
        }
        if self.sam.len() == p {
            self.sam.extend(x);
        }
        self.model.observe_tokens(&[x, g]);
        self.stats.inject_s += t1.elapsed().as_secs_f64();
        self.stats.plain_steps += 1;
        self.last = Some((p, 1));
        out.push(g);
    }

    /// One 100% lossless greedy speculative step:
    /// - Fast-path: O(1) SAM bypass (`0.00 ms` draft, `0.00 ms` neural inject) on repeated spans.
    /// - Neural path: single persistent `pool.run_job` flushing `pending_taps` + 5 layers +
    ///   2-slice `Q4_K_8x8` `lm_head` + Top-64 NEON Markov + `SpecCostModel` optimal stopping.
    /// - Verifies `[x, d_0..d_{k-1}]` in one batch-invariant target `Engine::verify` pass,
    ///   commits `a + 1` tokens, lazily queues their tapped hidden states, and returns `[g_0..=g_a]`.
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

        self.model.observe_tokens(&[x]);

        // 1. O(1) Suffix Automaton fast-path bypass (0.00 ms draft + 0.00 ms neural inject!).
        if self.sam_enabled
            && k_max >= SAM_MIN_AVAIL
            && self.sam.len() == p
            && self.sam.try_draft(
                x,
                SAM_MIN_MATCH,
                SAM_MIN_AVAIL,
                k_max,
                &mut self.sam_draft_buf,
            )
        {
            let k = self.sam_draft_buf.len();
            let t1 = Instant::now();
            let mut vt = [0u32; MAX_LANES];
            vt[0] = x;
            vt[1..=k].copy_from_slice(&self.sam_draft_buf[..k]);
            let g = eng.verify(pool, &vt[..=k]);
            let mut a = 0usize;
            while a < k && self.sam_draft_buf[a] == g[a] {
                a += 1;
            }
            eng.commit(a + 1);
            let t2 = Instant::now();
            let verify_ms = (t2 - t1).as_secs_f64() * 1e3;
            self.cost_model.observe_verify(k + 1, verify_ms);

            // Lazy deferred tap queue (0.00 ms neural inject!).
            self.commit_taps.clear();
            for ln in 0..=a {
                self.commit_taps.extend_from_slice(eng.tapped_lane(ln));
            }
            self.model
                .queue_target_features(&self.commit_taps, p, a + 1);
            self.sam.extend(x);
            for i in 0..a {
                self.sam.extend(self.sam_draft_buf[i]);
            }
            self.model.observe_tokens(&g[..=a]);
            let t3 = Instant::now();

            self.last = Some((p, a + 1));
            let s = &mut self.stats;
            s.steps += 1;
            s.drafted += k as u64;
            s.accepted += a as u64;
            s.sam_steps += 1;
            s.sam_drafted += k as u64;
            s.sam_accepted += a as u64;
            for i in 0..a {
                s.accepted_at[i] += 1;
            }
            s.tokens_out += a as u64 + 1;
            s.verify_s += (t2 - t1).as_secs_f64();
            s.inject_s += (t3 - t2).as_secs_f64();

            if std::env::var_os("OXE_DSPARK_TRACE").is_some() {
                eprintln!(
                    "oxe dspark SAM step: pos={p} x={x} drafts={:?} accept={a}/{k} verify={:.2}ms",
                    &self.sam_draft_buf[..k],
                    verify_ms,
                );
            }

            out.extend_from_slice(&g[..=a]);
            return;
        }

        // 2. Neural fused single-job draft_block (also lazily flushes pending_taps!).
        let t0 = Instant::now();
        let inner_thresh = if self.use_optimal_stop {
            0.0
        } else {
            self.conf_thresh
        };
        let (mut drafts, mut confs) =
            self.model
                .draft_block(pool, eng, x, p, k_max, inner_thresh, self.conf_mode);
        let t1 = Instant::now();
        let draft_ms = (t1 - t0).as_secs_f64() * 1e3;
        self.cost_model.observe_draft(draft_ms);

        // Apply online SpecCostModel optimal stopping when enabled.
        if self.use_optimal_stop && !drafts.is_empty() {
            let k_opt = self
                .cost_model
                .choose_k(&confs, self.model.conf_proj_w.is_some());
            drafts.truncate(k_opt);
            confs.truncate(k_opt);
        }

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
        let verify_ms = (t2 - t1).as_secs_f64() * 1e3;
        self.cost_model.observe_verify(k + 1, verify_ms);
        self.cost_model
            .observe_acceptance(&confs, a, self.model.conf_proj_w.is_some());

        // Lazily queue the `a + 1` committed tapped hidden states (flushed on next neural draft!).
        self.commit_taps.clear();
        for ln in 0..=a {
            self.commit_taps.extend_from_slice(eng.tapped_lane(ln));
        }
        self.model
            .queue_target_features(&self.commit_taps, p, a + 1);
        if self.sam.len() == p {
            self.sam.extend(x);
            for i in 0..a {
                self.sam.extend(drafts[i]);
            }
        }
        self.model.observe_tokens(&g[..=a]);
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
                "oxe dspark step: pos={p} x={x} drafts={:?} target={:?} accept={a}/{k} draft={:.2}ms verify={:.2}ms q={:.3}ms",
                &drafts[..k],
                &g[..=k],
                draft_ms,
                verify_ms,
                (t3 - t2).as_secs_f64() * 1e3,
            );
        }

        out.extend_from_slice(&g[..=a]);
    }

    /// Standard 100% mathematically lossless speculative rejection sampling step for `temp > 0`.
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
            if self.model.kv_len() == p {
                self.model.queue_target_features(tapped, p, 1);
            } else {
                self.model.push_target_features(pool, tapped, p, 1);
            }
            if self.sam.len() == p {
                self.sam.extend(x);
            }
            self.model.observe_tokens(&[x, tok]);
            self.stats.plain_steps += 1;
            self.last = Some((p, 1));
            out.push(tok);
            return;
        }

        self.model.observe_tokens(&[x]);

        let t0 = Instant::now();
        let inner_thresh = if self.use_optimal_stop {
            0.0
        } else {
            self.conf_thresh
        };
        let (mut drafts, mut confs) =
            self.model
                .draft_block(pool, eng, x, p, k_max, inner_thresh, self.conf_mode);
        let t1 = Instant::now();
        self.cost_model.observe_draft((t1 - t0).as_secs_f64() * 1e3);
        if self.use_optimal_stop && !drafts.is_empty() {
            let k_opt = self
                .cost_model
                .choose_k(&confs, self.model.conf_proj_w.is_some());
            drafts.truncate(k_opt);
            confs.truncate(k_opt);
        }

        if drafts.is_empty() {
            eng.step(pool, x);
            let tok = sample_softmax(eng.logits(), temp, rng_u01());
            let tapped = eng.tapped_lane(0);
            self.model.queue_target_features(tapped, p, 1);
            if self.sam.len() == p {
                self.sam.extend(x);
            }
            self.model.observe_tokens(&[tok]);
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

        let mut a = 0usize;
        let mut rejected = false;
        for (i, &d_tok) in drafts.iter().enumerate() {
            let logits = eng.logits_lane(i);
            let probs = softmax_probs(logits, temp);
            let p_d = probs[d_tok as usize];
            if rng_u01() < p_d {
                out.push(d_tok);
                a += 1;
            } else {
                let final_tok = sample_residual(&probs, d_tok as usize, rng_u01());
                out.push(final_tok);
                rejected = true;
                break;
            }
        }
        if !rejected {
            let logits = eng.logits_lane(k);
            let final_tok = sample_softmax(logits, temp, rng_u01());
            out.push(final_tok);
        }
        eng.commit(a + 1);
        let t2 = Instant::now();
        self.cost_model
            .observe_verify(k + 1, (t2 - t1).as_secs_f64() * 1e3);
        self.cost_model
            .observe_acceptance(&confs, a, self.model.conf_proj_w.is_some());

        self.commit_taps.clear();
        for ln in 0..=a {
            self.commit_taps.extend_from_slice(eng.tapped_lane(ln));
        }
        self.model
            .queue_target_features(&self.commit_taps, p, a + 1);
        if self.sam.len() == p {
            self.sam.extend(x);
            for i in 0..a {
                self.sam.extend(drafts[i]);
            }
        }
        self.model.observe_tokens(out);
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
        self.sam.rewind(p0 + m);
        self.last = Some((p0, m));
    }
}

// ---------------------------------------------------------------------------
// In-job fused helpers (called inside ONE persistent `pool.run_job`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum SmallMatmulMode {
    Vl,
    Tile,
    Raw,
}

#[inline]
fn small_matmul_mode() -> SmallMatmulMode {
    static MODE: std::sync::OnceLock<SmallMatmulMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("OXE_DSPARK_GEMM_MODE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "tile" => SmallMatmulMode::Tile,
            "raw" => SmallMatmulMode::Raw,
            _ => SmallMatmulMode::Vl,
        }
    })
}

#[inline]
fn split_m_pad(m: usize) -> (usize, usize) {
    if m <= MAX_LANES && small_matmul_mode() == SmallMatmulMode::Vl {
        // Use single-pass `oxe_vl_gemv` (`gemv_lanes_raw`) across all `m <= 8` lanes:
        // reads weights ONCE in registers, zero padding rows, and parallelizes activation
        // quantization across all `m` threads!
        return (0, m);
    }
    if m >= 3 && m % 4 != 0 {
        ((m + 3) & !3, 0)
    } else {
        (m & !3, m & 3)
    }
}

/// Quantize `m4` (4-row interleaved groups) and/or `rem` (single rows) activations in parallel.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn quantize_input_in_job(
    tid: usize,
    nth: usize,
    act_opt: Option<ActType>,
    x_ptr: *const f32,
    k: usize,
    m4: usize,
    rem: usize,
    act4_ptr: *mut u8,
    act1_ptr: *mut u8,
) {
    let Some(act) = act_opt else {
        return;
    };
    let act_rb = act.bytes(k);
    if m4 > 0 {
        let n_grp = m4 / 4;
        let grp_bytes = 4 * act_rb;
        let mut g = tid;
        while g < n_grp {
            kernels_sys::quantize_mat4_raw(
                act,
                x_ptr.add(g * 4 * k),
                act4_ptr.add(g * grp_bytes),
                k,
            );
            g += nth;
        }
    }
    if rem > 0 {
        let mut i = tid;
        while i < rem {
            kernels_sys::quantize_row_raw(
                act,
                x_ptr.add((m4 + i) * k),
                act1_ptr.add(i * act_rb),
                k,
            );
            i += nth;
        }
    }
}

#[inline]
fn use_gemm_tile_for_m4(m4: usize) -> bool {
    if m4 >= 16 {
        return true;
    }
    small_matmul_mode() == SmallMatmulMode::Tile
}

/// Parallel repacked quantized GEMM/GEMV inside an active `pool.run_job`.
/// Returns this thread's owned column range `(r0, r1)` (relative to `col_off`).
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn matmul_packed_in_job(
    tid: usize,
    nth: usize,
    ty: QType,
    w_base: *const u8,
    k: usize,
    rows: usize,
    act4_ptr: *const u8,
    act1_ptr: *const u8,
    out_ptr: *mut f32,
    out_stride: usize,
    col_off: usize,
    m4: usize,
    rem: usize,
) -> (usize, usize) {
    let nr = ty.nr();
    let n_groups = rows / nr;
    let g0 = tid * n_groups / nth;
    let g1 = (tid + 1) * n_groups / nth;
    let r0 = g0 * nr;
    let r1 = g1 * nr;
    let nc = r1 - r0;
    if nc == 0 {
        return (r0, r0);
    }
    let wp = w_base.add(ty.group_offset(r0, k));
    let act_rb = ty.act().bytes(k);

    if m4 > 0 {
        let dst = out_ptr.add(col_off + r0);
        if use_gemm_tile_for_m4(m4)
            && matches!(ty, QType::Q4K | QType::Q5K | QType::Q6K | QType::Q8_0)
        {
            kernels_sys::gemm_tile_raw(ty, k, dst, out_stride, wp, act4_ptr, m4, nc);
        } else {
            kernels_sys::gemm_raw(ty, k, dst, out_stride, wp, act4_ptr, m4, nc);
        }
    }

    if rem > 0 {
        if rem >= 2 && rem <= kernels_sys::VL_MAX_LANES {
            let mut outs = [std::ptr::null_mut(); kernels_sys::VL_MAX_LANES];
            let mut acts = [std::ptr::null(); kernels_sys::VL_MAX_LANES];
            for i in 0..rem {
                let t = m4 + i;
                outs[i] = out_ptr.add(t * out_stride + col_off + r0);
                acts[i] = act1_ptr.add(i * act_rb);
            }
            if kernels_sys::gemv_lanes_raw(ty, k, &outs[..rem], wp, &acts[..rem], nc) {
                return (r0, r1);
            }
        }
        for i in 0..rem {
            let t = m4 + i;
            let dst = out_ptr.add(t * out_stride + col_off + r0);
            let ap = act1_ptr.add(i * act_rb);
            kernels_sys::gemv_raw(ty, k, dst, wp, ap, nc);
        }
    }

    (r0, r1)
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn matmul_dspark_in_job(
    tid: usize,
    nth: usize,
    w: &DsparkWeight,
    x_ptr: *const f32,
    act4_ptr: *const u8,
    act1_ptr: *const u8,
    out_ptr: *mut f32,
    out_stride: usize,
    col_off: usize,
    m: usize,
    m4: usize,
    rem: usize,
) -> (usize, usize) {
    match w {
        DsparkWeight::Packed { ty, data, k, rows } => matmul_packed_in_job(
            tid,
            nth,
            *ty,
            data.as_ptr(),
            *k,
            *rows,
            act4_ptr,
            act1_ptr,
            out_ptr,
            out_stride,
            col_off,
            m4,
            rem,
        ),
        DsparkWeight::Bf16 { data, k, rows } => {
            let r0 = tid * (*rows) / nth;
            let r1 = (tid + 1) * (*rows) / nth;
            for t in 0..m {
                let xv = std::slice::from_raw_parts(x_ptr.add(t * (*k)), *k);
                let dst = std::slice::from_raw_parts_mut(
                    out_ptr.add(t * out_stride + col_off + r0),
                    r1 - r0,
                );
                for r in r0..r1 {
                    dst[r - r0] = dot_bf16_f32(&data[r * (*k)..(r + 1) * (*k)], xv);
                }
            }
            (r0, r1)
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn matmul_weight_ref_in_job(
    tid: usize,
    nth: usize,
    w: &WeightRef,
    x_ptr: *const f32,
    act4_ptr: *const u8,
    act1_ptr: *const u8,
    out_ptr: *mut f32,
    out_stride: usize,
    col_off: usize,
    m: usize,
    m4: usize,
    rem: usize,
) -> (usize, usize) {
    match w.layout {
        Layout::Packed(ty) => matmul_packed_in_job(
            tid,
            nth,
            ty,
            w.ptr as *const u8,
            w.k,
            w.rows,
            act4_ptr,
            act1_ptr,
            out_ptr,
            out_stride,
            col_off,
            m4,
            rem,
        ),
        Layout::F32 => {
            let wf = w.f32_slice();
            let r0 = tid * w.rows / nth;
            let r1 = (tid + 1) * w.rows / nth;
            for t in 0..m {
                let xv = std::slice::from_raw_parts(x_ptr.add(t * w.k), w.k);
                let dst = std::slice::from_raw_parts_mut(
                    out_ptr.add(t * out_stride + col_off + r0),
                    r1 - r0,
                );
                for r in r0..r1 {
                    dst[r - r0] = dot_f32_slice(&wf[r * w.k..(r + 1) * w.k], xv);
                }
            }
            (r0, r1)
        }
        Layout::Raw(_) => panic!("matmul_weight_ref_in_job on Raw layout"),
    }
}

/// Fused in-job context KV injection for a chunk of `n` tokens (`1..=64`), sharing ONE `inp_g`
/// quantization across all `2 * n_layer` K/V projections and writing KV in parallel.
#[allow(clippy::too_many_arguments)]
unsafe fn inject_chunk_in_job(
    ctx: &mut Ctx,
    nth: usize,
    cfg: &DsparkConfig,
    fc: &DsparkWeight,
    enc_output_norm: &[f32],
    layers: &[DsparkLayer],
    kv_k: *mut u16,
    kv_vt: *mut u16,
    kv_n_ctx: usize,
    kv_v_stride: usize,
    start_pos: usize,
    n: usize,
    m4: usize,
    rem: usize,
    inj_in: *const f32,
    inj_fc: *mut f32,
    inj_g: *mut f32,
    inj_k: *mut f32,
    inj_v: *mut f32,
    inj_rope: *mut f32,
    inj_tmp16: *mut u16,
    act4: *mut u8,
    act1: *mut u8,
) {
    let tid = ctx.tid;
    let de = cfg.n_embd;
    let in_dim = fc.k();
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let hd = cfg.head_dim;
    let n_head_kv = cfg.n_head_kv;
    let eps = cfg.rms_eps;

    // 1. fc.weight @ inj_in -> inj_fc [n, de]
    quantize_input_in_job(tid, nth, fc.act_type(), inj_in, in_dim, m4, rem, act4, act1);
    ctx.barrier();
    matmul_dspark_in_job(tid, nth, fc, inj_in, act4, act1, inj_fc, de, 0, n, m4, rem);
    ctx.barrier();

    // 2. Parallel enc.output_norm -> inj_g [n, de] + RoPE caches for positions `start_pos..start_pos+n`
    let mut t = tid;
    while t < n {
        let src = std::slice::from_raw_parts(inj_fc.add(t * de), de);
        let dst = std::slice::from_raw_parts_mut(inj_g.add(t * de), de);
        rms_norm_mul_slice(src, enc_output_norm, dst, eps);
        let rc = std::slice::from_raw_parts_mut(inj_rope.add(t * hd), hd);
        rope_neox_cache_init(start_pos + t, hd, cfg.rope_freq_base, cfg.n_ctx_train, rc);
        t += nth;
    }
    ctx.barrier();

    // 3. Quantize `inj_g` ONCE for ALL `2 * n_layer` K/V projections when all share the same ActType!
    let shared_kv_act = layers[0].attn_k.act_type();
    let all_same_kv_act = layers
        .iter()
        .all(|l| l.attn_k.act_type() == shared_kv_act && l.attn_v.act_type() == shared_kv_act);
    if all_same_kv_act {
        quantize_input_in_job(tid, nth, shared_kv_act, inj_g, de, m4, rem, act4, act1);
        ctx.barrier();
    }

    let total_tk = n * n_head_kv;
    for (l, layer) in layers.iter().enumerate() {
        if all_same_kv_act {
            matmul_dspark_in_job(
                tid,
                nth,
                &layer.attn_k,
                inj_g,
                act4,
                act1,
                inj_k,
                kv_dim,
                0,
                n,
                m4,
                rem,
            );
            matmul_dspark_in_job(
                tid,
                nth,
                &layer.attn_v,
                inj_g,
                act4,
                act1,
                inj_v,
                kv_dim,
                0,
                n,
                m4,
                rem,
            );
            ctx.barrier();
        } else {
            quantize_input_in_job(
                tid,
                nth,
                layer.attn_k.act_type(),
                inj_g,
                de,
                m4,
                rem,
                act4,
                act1,
            );
            ctx.barrier();
            matmul_dspark_in_job(
                tid,
                nth,
                &layer.attn_k,
                inj_g,
                act4,
                act1,
                inj_k,
                kv_dim,
                0,
                n,
                m4,
                rem,
            );
            ctx.barrier();
            quantize_input_in_job(
                tid,
                nth,
                layer.attn_v.act_type(),
                inj_g,
                de,
                m4,
                rem,
                act4,
                act1,
            );
            ctx.barrier();
            matmul_dspark_in_job(
                tid,
                nth,
                &layer.attn_v,
                inj_g,
                act4,
                act1,
                inj_v,
                kv_dim,
                0,
                n,
                m4,
                rem,
            );
            ctx.barrier();
        }

        // Parallel k_norm + NeoX RoPE + FP16 K/V cache writes across `(t, kvh)`.
        let mut idx = tid;
        while idx < total_tk {
            let t = idx / n_head_kv;
            let kvh = idx % n_head_kv;
            let pos = start_pos + t;
            let h_off = t * kv_dim + kvh * hd;
            let k_head = std::slice::from_raw_parts_mut(inj_k.add(h_off), hd);
            if let Some(kn) = &layer.attn_k_norm {
                rms_norm_mul_inplace(k_head, kn, eps);
            }
            let rc = std::slice::from_raw_parts(inj_rope.add(t * hd), hd);
            rope_neox_apply_inplace(k_head, rc);

            let k_off = (l * n_head_kv + kvh) * kv_n_ctx * hd + pos * hd;
            let k_dst = std::slice::from_raw_parts_mut(kv_k.add(k_off), hd);
            f32_to_f16_slice(k_head, k_dst);

            let v_head = std::slice::from_raw_parts(inj_v.add(h_off), hd);
            let tmp16 = std::slice::from_raw_parts_mut(inj_tmp16.add(idx * hd), hd);
            f32_to_f16_slice(v_head, tmp16);
            let v_base = (l * n_head_kv + kvh) * hd * kv_v_stride;
            for d in 0..hd {
                *kv_vt.add(v_base + d * kv_v_stride + pos) = tmp16[d];
            }
            idx += nth;
        }
        ctx.barrier();
    }
}

/// Zero-allocation bidirectional GQA attention called inside the persistent `pool.run_job`.
#[allow(clippy::too_many_arguments)]
unsafe fn bidirectional_attention_in_job(
    tid: usize,
    nth: usize,
    cfg: &DsparkConfig,
    kv_k: *const u16,
    kv_vt: *const u16,
    kv_n_ctx: usize,
    kv_v_stride: usize,
    layer: usize,
    n_ctx_kv: usize,
    n_blk: usize,
    q: &[f32],
    k_blk: &[f32],
    v_blk: &[f32],
    out_ptr: *mut f32,
    ts: &mut AttnThreadScratch,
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

    let h0 = tid * n_head / nth;
    let h1 = (tid + 1) * n_head / nth;
    if h0 >= h1 {
        return;
    }

    if ts.scores.len() < total_kv {
        ts.scores.resize(total_kv, 0.0);
    }
    if ts.probs.len() < total_kv {
        ts.probs.resize(total_kv, 0.0);
    }

    let mut h = h0;
    while h < h1 {
        let kvh = h / group;
        let h_end = ((kvh + 1) * group).min(h1);
        let nh = h_end - h;
        let ncols = nh * n_blk;

        if n_ctx_kv > 0 {
            if ts.q16.len() < ncols * hd {
                ts.q16.resize(ncols * hd, 0);
            }
            for (hi, head) in (h..h_end).enumerate() {
                for b in 0..n_blk {
                    let col = hi * n_blk + b;
                    let q_src = &q[b * q_dim + head * hd..b * q_dim + (head + 1) * hd];
                    f32_to_f16_slice(q_src, &mut ts.q16[col * hd..(col + 1) * hd]);
                }
            }
            if ts.ctx_scores.len() < ncols * n_ctx_kv {
                ts.ctx_scores.resize(ncols * n_ctx_kv, 0.0);
            }
            let k_off = (layer * n_head_kv + kvh) * kv_n_ctx * hd;
            let k_ctx = std::slice::from_raw_parts(kv_k.add(k_off), kv_n_ctx * hd);
            dot_f16_tile_f32_compat(
                hd,
                k_ctx,
                hd,
                n_ctx_kv,
                &ts.q16[..ncols * hd],
                hd,
                ncols,
                &mut ts.ctx_scores[..ncols * n_ctx_kv],
                1,
                n_ctx_kv,
            );
            if ts.p16.len() < ncols * p_pad {
                ts.p16.resize(ncols * p_pad, 0);
            }
        }

        if ts.blk_probs.len() < ncols * n_blk {
            ts.blk_probs.resize(ncols * n_blk, 0.0);
        }
        for (hi, head) in (h..h_end).enumerate() {
            for b in 0..n_blk {
                let col = hi * n_blk + b;
                let q_src = &q[b * q_dim + head * hd..b * q_dim + (head + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                if n_ctx_kv > 0 {
                    let cs = &ts.ctx_scores[col * n_ctx_kv..(col + 1) * n_ctx_kv];
                    for t in 0..n_ctx_kv {
                        let s = cs[t] * scale;
                        ts.scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                }
                for b2 in 0..n_blk {
                    let kb = &k_blk[b2 * kv_dim + kvh * hd..b2 * kv_dim + (kvh + 1) * hd];
                    let s = dot_f32_slice(q_src, kb) * scale;
                    ts.scores[n_ctx_kv + b2] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum = 0.0f32;
                for t in 0..total_kv {
                    let e = (ts.scores[t] - max_s).exp();
                    ts.probs[t] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for t in 0..total_kv {
                    ts.probs[t] *= inv;
                }
                if n_ctx_kv > 0 {
                    let p_row = &mut ts.p16[col * p_pad..(col + 1) * p_pad];
                    f32_to_f16_slice(&ts.probs[..n_ctx_kv], &mut p_row[..n_ctx_kv]);
                    for z in &mut p_row[n_ctx_kv..p_pad] {
                        *z = 0;
                    }
                }
                ts.blk_probs[col * n_blk..(col + 1) * n_blk]
                    .copy_from_slice(&ts.probs[n_ctx_kv..total_kv]);
            }
        }

        if ts.ctx_out.len() < ncols * hd {
            ts.ctx_out.resize(ncols * hd, 0.0);
        }
        if n_ctx_kv > 0 {
            let v_off = (layer * n_head_kv + kvh) * hd * kv_v_stride;
            let vt_ctx = std::slice::from_raw_parts(kv_vt.add(v_off), hd * kv_v_stride);
            dot_f16_tile_f32_compat(
                p_pad,
                vt_ctx,
                kv_v_stride,
                hd,
                &ts.p16[..ncols * p_pad],
                p_pad,
                ncols,
                &mut ts.ctx_out[..ncols * hd],
                1,
                hd,
            );
        } else {
            ts.ctx_out[..ncols * hd].fill(0.0);
        }

        for (hi, head) in (h..h_end).enumerate() {
            for b in 0..n_blk {
                let col = hi * n_blk + b;
                let acc = &mut ts.ctx_out[col * hd..(col + 1) * hd];
                let bp = &ts.blk_probs[col * n_blk..(col + 1) * n_blk];
                for b2 in 0..n_blk {
                    let w = bp[b2];
                    let vb = &v_blk[b2 * kv_dim + kvh * hd..b2 * kv_dim + (kvh + 1) * hd];
                    for d in 0..hd {
                        acc[d] += w * vb[d];
                    }
                }
                let dst = std::slice::from_raw_parts_mut(out_ptr.add(b * q_dim + head * hd), hd);
                dst.copy_from_slice(acc);
            }
        }

        h = h_end;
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
fn dot_bf16_bf16(a: &[u16], b: &[u16]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        kernels_sys::ops::dot_bf16_bf16(a, b)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut s = 0.0f32;
        for i in 0..a.len() {
            s += bf16_to_f32_scalar(a[i]) * bf16_to_f32_scalar(b[i]);
        }
        s
    }
}

#[inline]
fn dot_bf16_f32(w_bf16: &[u16], x: &[f32]) -> f32 {
    debug_assert_eq!(w_bf16.len(), x.len());
    #[cfg(target_arch = "aarch64")]
    {
        kernels_sys::ops::dot_bf16_f32(w_bf16, x)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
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

/// IEEE 754 binary32 -> binary16 conversion (exact round-to-nearest-even, including subnormals).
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
        let sig = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = (sig >> shift) as u16;
        let rem = sig & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        let rounded = if rem > halfway || (rem == halfway && (half & 1) != 0) {
            half.wrapping_add(1)
        } else {
            half
        };
        return sign | rounded;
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
    f16_bits_to_f32(h)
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

        let mut ls = [0u8; 8];
        let mut lm = [0u8; 8];
        for j in 0..8 {
            ls[j] = (scales[j] * inv_scale).round().clamp(0.0, 63.0) as u8;
            lm[j] = (mins[j] * inv_min).round().clamp(0.0, 63.0) as u8;
        }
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
            assert_eq!(bb_idx, brute_idx);
            assert_eq!(par_idx, brute_idx);
            assert!(evals < vocab / 10);
        }
    }

    #[test]
    fn bf16_neon_dot_matches_scalar_reference() {
        let n = 256usize;
        let a_f32 = det_vec(n, 777, 1.0);
        let b_f32 = det_vec(n, 888, 1.0);
        let a_bf16: Vec<u16> = a_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        let b_bf16: Vec<u16> = b_f32.iter().map(|&v| f32_to_bf16(v)).collect();

        let ref_bb: f32 = a_bf16
            .iter()
            .zip(&b_bf16)
            .map(|(&x, &y)| bf16_to_f32_scalar(x) * bf16_to_f32_scalar(y))
            .sum();
        let ref_bf: f32 = a_bf16
            .iter()
            .zip(&b_f32)
            .map(|(&x, &y)| bf16_to_f32_scalar(x) * y)
            .sum();
        let got_bb = dot_bf16_bf16(&a_bf16, &b_bf16);
        let got_bf = dot_bf16_f32(&a_bf16, &b_f32);
        assert!(
            (got_bb - ref_bb).abs() < 1e-4,
            "dot_bf16_bf16 mismatch: got={got_bb} ref={ref_bb}"
        );
        assert!(
            (got_bf - ref_bf).abs() < 1e-4,
            "dot_bf16_f32 mismatch: got={got_bf} ref={ref_bf}"
        );
    }

    #[test]
    fn suffix_automaton_o1_bypass_and_rewind() {
        let mut sam = SuffixAutomaton::new();
        // Repeat a 12-token code-like pattern.
        let pattern: Vec<u32> = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        sam.extend_slice(&pattern);
        sam.extend_slice(&[999, 998, 997]);
        // Push first 5 tokens of `pattern`; anchor is the 6th token (`60`).
        sam.extend_slice(&pattern[..5]);

        let mut out = Vec::new();
        assert!(sam.try_draft(60, 6, 4, 7, &mut out));
        assert_eq!(out, vec![70, 80, 90, 100, 110, 120, 999]);

        // Rewind before the repeated prefix and verify no match on unrelated anchor.
        sam.rewind(15);
        assert_eq!(sam.len(), 15);
        assert!(!sam.try_draft(777, 6, 4, 7, &mut out));
        assert!(out.is_empty());
    }

    #[test]
    fn spec_cost_model_optimal_stopping_behavior() {
        let mut cm = SpecCostModel::new();
        cm.observe_draft(3.0);
        // MoE verify curve: V(1)=20, V(2)=26, ..., V(8)=62 ms
        for m in 1..=8 {
            cm.observe_verify(m, 20.0 + 6.0 * (m - 1) as f64);
            cm.observe_verify(m, 20.0 + 6.0 * (m - 1) as f64);
        }
        // High confidence everywhere -> should choose all 7 slots.
        let high = [0.98f32; 7];
        assert_eq!(cm.choose_k(&high, true), 7);

        // High for first 3, collapses at slot 4 -> should truncate around 3.
        let drop = [0.95f32, 0.92, 0.90, 0.10, 0.05, 0.05, 0.05];
        let k = cm.choose_k(&drop, true);
        assert!((2..=3).contains(&k), "expected k in 2..=3, got {k}");

        // Very low confidence everywhere -> k = 0 (skip verify, plain step!).
        let low = [0.05f32; 7];
        assert_eq!(cm.choose_k(&low, true), 0);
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

        // Also test subnormal FP16 scales (typical LLM weight magnitude ~0.02 -> d ~ 3e-5).
        for &(val, expect_bits) in &[
            (2.0f32.powi(-14), 0x0400u16),
            (2.0f32.powi(-15), 0x0200u16),
            (2.0f32.powi(-16), 0x0100u16),
            (2.0f32.powi(-24), 0x0001u16),
        ] {
            assert_eq!(
                f32_to_f16_bits(val),
                expect_bits,
                "f32_to_f16_bits({val:e}) wrong"
            );
        }
        let llm_src = det_vec(k, 99, 0.03);
        quantize_row_q4_k(&llm_src, &mut q4k);
        kernels_sys::dequantize_row(QType::Q4K, &q4k, &mut recon);
        let rel_mse: f32 = llm_src
            .iter()
            .zip(&recon)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / llm_src.iter().map(|a| a * a).sum::<f32>();
        assert!(
            rel_mse < 0.01,
            "Q4_K LLM-scale relative MSE too high: {rel_mse}"
        );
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

        let prompt = [2u32, 7, 13, 19, 29, 31, 41, 53];
        let n_gen = 24usize;
        let base_eng = Engine::new(&plan, &ws, cfg.clone()).unwrap();
        let mut base_toks = Vec::with_capacity(n_gen);
        let mut tok = base_eng.prefill(&pool, &prompt, 16).unwrap();
        base_toks.push(tok);
        while base_toks.len() < n_gen {
            tok = base_eng.step(&pool, tok);
            base_toks.push(tok);
        }

        // Test all 3 quant modes + 2-slice hot vocab + Top-64 / Exact Markov + lazy taps + KV save/load!
        for (qi, quant) in [DsparkQuant::Q4K, DsparkQuant::Q8_0, DsparkQuant::Bf16]
            .into_iter()
            .enumerate()
        {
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
            let mut dspark = DsparkModel::load_with_quant(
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
            if qi == 0 {
                // Exercise 2-slice hot vocab (static 0..32 + dynamic up to 16) on Q4_K.
                let static_ids: Vec<u32> = (0..32).collect();
                let n_static = dspark
                    .set_draft_vocab_2slice(&target_path, &static_ids, 16)
                    .unwrap();
                assert_eq!(n_static, 32);
                dspark.markov_mode = MarkovMode::Top64;
            } else if qi == 1 {
                dspark.markov_mode = MarkovMode::Exact;
            } else {
                dspark.markov_mode = MarkovMode::Top64;
            }

            let mut driver = DsparkDriver::new(&mut eng, dspark, 7).unwrap();
            driver.use_optimal_stop = false;
            driver.conf_thresh = 0.0;

            let mut gen_toks = Vec::with_capacity(n_gen);
            let mut next = driver.prefill_batched(&eng, &pool, &pool, &prompt, 16);
            gen_toks.push(next);
            if qi == 0 {
                // Prompt contained high-ID tokens 41, 53 -> dynamic slice must be populated!
                assert!(driver.model.draft_vocab_shape().unwrap().1 >= 8);
            }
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

            // Verify rewind() keeps logical KV & SAM in sync even with deferred pending_taps!
            let pos_before = eng.pos();
            driver.step(&eng, &pool, next, &mut step_out);
            driver.rewind(&eng, 1);
            assert_eq!(eng.pos(), pos_before + 1);
            assert_eq!(driver.model.kv_len(), pos_before + 1);
            assert_eq!(driver.sam.len(), pos_before + 1);

            // Verify save_kv / load_kv roundtrip preserves exact KV + SAM state!
            driver.flush_pending(&pool);
            let mut saved = Vec::new();
            driver.save_kv(&mut saved).unwrap();
            let snap_pos = eng.pos();
            let kv_k_before = driver.model.kv.k.clone();
            let kv_vt_before = driver.model.kv.vt.clone();
            driver.reset();
            assert_eq!(driver.model.kv_len(), 0);
            driver.load_kv(&mut &saved[..], snap_pos).unwrap();
            assert_eq!(driver.model.kv_len(), snap_pos);
            assert_eq!(driver.sam.len(), snap_pos);
            // Verify loaded positions `[0..snap_pos)` match bit-for-bit!
            for l in 0..driver.model.cfg.n_layer {
                for kvh in 0..driver.model.cfg.n_head_kv {
                    let hd = driver.model.cfg.head_dim;
                    let k_off = driver.model.kv.k_head_off(l, kvh);
                    assert_eq!(
                        &driver.model.kv.k[k_off..k_off + snap_pos * hd],
                        &kv_k_before[k_off..k_off + snap_pos * hd]
                    );
                    let v_base = driver.model.kv.v_head_off(l, kvh);
                    for d in 0..hd {
                        let off = v_base + d * driver.model.kv.v_stride;
                        assert_eq!(
                            &driver.model.kv.vt[off..off + snap_pos],
                            &kv_vt_before[off..off + snap_pos]
                        );
                    }
                }
            }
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
            .unwrap_or(8usize);
        let n_gen = std::env::var("OXE_TEST_N_GEN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(96usize);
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

        // 2. DSpark Turbo
        let quant = DsparkQuant::from_env();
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
            eprintln!("DSPARK 2-slice draft vocab: static={rows} + dynamic up to {DEFAULT_DYNAMIC_DRAFT_VOCAB}");
        } else {
            eprintln!("DSPARK draft vocab: full ({})", plan.desc.n_vocab);
        }
        let load_ms = t_load0.elapsed().as_secs_f64() * 1e3;
        let mut driver = DsparkDriver::new(&mut eng, dspark, 7).unwrap();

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
        let neural_steps = st.steps.saturating_sub(st.sam_steps).max(1);
        let eval_pct = if driver.model.bb_rows_total > 0 {
            100.0 * driver.model.bb_rows_eval as f64 / driver.model.bb_rows_total as f64
        } else {
            0.0
        };
        eprintln!(
            "DSPARK ({}, markov={}, stop={}, vocab={:?}, load={:.1}ms): {} tokens in {:.1} ms ({:.2} tok/s, {:.2}x vs baseline)",
            quant.name(),
            driver.model.markov_mode.name(),
            driver.stop_policy_summary(),
            driver.model.draft_vocab_shape(),
            load_ms,
            n_gen,
            dec_s * 1e3,
            spec_tps,
            spec_tps / base_tps,
        );
        eprintln!(
            "  steps={} (sam={}) plain={} mean_draft={:.2} mean_accept={:.2}/7 tok/step={:.2} accepted_at={:?}",
            st.steps,
            st.sam_steps,
            st.plain_steps,
            st.mean_draft_len(),
            st.mean_accept(),
            st.tokens_per_step(),
            &st.accepted_at[..7],
        );
        eprintln!(
            "  avg draft={:.2}ms (per neural step) verify={:.2}ms inject_q={:.3}ms | markov eval={:.3}% ({}/{})",
            st.draft_s * 1e3 / neural_steps as f64,
            st.verify_s * 1e3 / st.steps.max(1) as f64,
            st.inject_s * 1e3 / st.steps.max(1) as f64,
            eval_pct,
            driver.model.bb_rows_eval,
            driver.model.bb_rows_total,
        );

        assert_eq!(
            gen_toks, base_toks,
            "DSpark REAL MODEL greedy parity FAILED!"
        );
        assert!(
            st.mean_accept() >= 2.0,
            "DSpark acceptance too low ({:.2} < 2.0)",
            st.mean_accept()
        );
    }
}
