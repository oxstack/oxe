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
use crate::engine::{Engine, NanbeigeSplitVerifyMode, MAX_LANES};
use crate::weights::{Layout, WeightRef};
use gguf::{GgmlType, Gguf, TensorInfo, Value};
use kernels_sys::{ActType, QType};
use sched::{Ctx, Team};
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Default static core size for the adaptive 2-slice `Q4_K_8x8` (or `Q2_K`) `DraftVocabHead`
/// (`24,576` ASCII-first static core + `2,048` dynamic ring = `26,624` rows ≈ `36.6 MB` Q4_K or
/// `21.4 MB` Q2_K, saving `180+ MB`/step vs `122,753`-row target `output.weight`).
pub const DEFAULT_STATIC_DRAFT_VOCAB: usize = 24_576;
/// Default dynamic session slice capacity for out-of-core prompt/turn tokens.
pub const DEFAULT_DYNAMIC_DRAFT_VOCAB: usize = 2_048;
/// Default `:fast` prefix slice cap for DSpark `DraftVocabHead` (zero extra RAM).
pub const FAST_DSPARK_VOCAB_CAP: usize = 16_384;
/// Default `:fast` prefix slice cap for DFlash2 `DFlash2VocabHead` (zero extra RAM).
pub const FAST_DFLASH2_VOCAB_CAP: usize = 12_288;
/// Quantization format for 2-slice hot-vocabulary draft LM heads (`DraftVocabHead` / `DFlash2VocabHead`).
/// Both `Q4K` and `Q2K` are 100% strictly lossless because target `Engine::verify` always uses
/// the untouched target `output.weight`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftHeadQuant {
    Q4K,
    Q2K,
}

/// Bytes per 256-weight `Q2_K` superblock (`16` 4-bit scale/min bytes + `64` 2-bit quant bytes + `4` f16 `d`/`dmin`).
pub const Q2K_BLK_BYTES: usize = 84;
/// High-ID token miss EWMA threshold (`10%`) above which adaptive `DraftVocabHead` auto-widens
/// to the full target `output.weight` (e.g., CJK / multilingual sessions).
pub const DSPARK_HOT_VOCAB_WIDEN_THRESH: f32 = 0.10;
/// Minimum observed tokens in a session before adaptive hot-vocab auto-widening may trigger.
const DSPARK_HOT_VOCAB_MIN_OBS: u64 = 16;
/// Number of base-logit candidates reranked per slot in Top-64 Markov mode.
const MARKOV_TOP_K: usize = 64;
/// Minimum suffix match length to trigger O(1) SAM fast-path bypass.
pub const SAM_MIN_MATCH: usize = 6;
/// Minimum available continuation tokens after the matched suffix to trigger SAM bypass.
const SAM_MIN_AVAIL: usize = 4;
/// Default minimum SAM / N-gram match length merged into unified best-first verify trees
/// (`OXE_SAM_TREE_MIN_MATCH`, default `2`; `0` disables hybrid SAM-in-tree merging).
pub const DEFAULT_SAM_TREE_MIN_MATCH: usize = 2;
/// Suffix scan window for SAM queries.
const SAM_QUERY_WINDOW: usize = 64;

/// Quantization format for DSpark dense backbone matrices (`fc` + 5 layers).
/// Selected via `OXE_DSPARK_QUANT=q8_0|q4_k|bf16` (default `q8_0`: full precision DSpark
/// backbone for maximum strict & warm-edit acceptance; `q4_k` opts into half-DRAM mixed MSE-`Q4_K`).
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
            "bf16" | "f32" => DsparkQuant::Bf16,
            "q4_k" | "q4k" => DsparkQuant::Q4K,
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
    matches!(
        std::env::var("OXE_DSPARK_OPT_STOP")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "on" | "yes"
    )
}

/// Whether O(1) Suffix Automaton (SAM) fast-path bypass is enabled (`OXE_DSPARK_SAM=1|0`, default `1`).
pub fn sam_enabled_from_env() -> bool {
    !matches!(
        std::env::var("OXE_DSPARK_SAM")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Minimum SAM / N-gram match length merged into unified best-first trees
/// (`OXE_SAM_TREE_MIN_MATCH`, default `2`; `"0"` disables hybrid SAM-in-tree merging).
pub fn sam_tree_min_match_from_env() -> usize {
    match std::env::var("OXE_SAM_TREE_MIN_MATCH") {
        Ok(s) => {
            let t = s.trim();
            if t.is_empty() {
                DEFAULT_SAM_TREE_MIN_MATCH
            } else if t == "0" || t.eq_ignore_ascii_case("off") || t.eq_ignore_ascii_case("false") {
                0
            } else {
                t.parse::<usize>()
                    .ok()
                    .map(|v| v.clamp(2, 16))
                    .unwrap_or(DEFAULT_SAM_TREE_MIN_MATCH)
            }
        }
        Err(_) => DEFAULT_SAM_TREE_MIN_MATCH,
    }
}

/// Default maximum prompt tokens injected into MiniCPM5 DSpark KV on a single prefill
/// (`OXE_DSPARK_MAX_CTX`, default `2048`; set `0` for unlimited) so DSpark sees full 2K prompts.
pub const DEFAULT_DSPARK_MAX_CTX: usize = 2048;

/// Read `OXE_DSPARK_MAX_CTX` (default `512`; `"0"` or `"unlimited"` disables the cap).
pub fn dspark_max_ctx_from_env() -> usize {
    match std::env::var("OXE_DSPARK_MAX_CTX") {
        Ok(s) => {
            let t = s.trim();
            if t.is_empty() {
                DEFAULT_DSPARK_MAX_CTX
            } else if t == "0" || t.eq_ignore_ascii_case("unlimited") {
                usize::MAX
            } else {
                t.parse::<usize>()
                    .ok()
                    .filter(|&v| v > 0)
                    .unwrap_or(DEFAULT_DSPARK_MAX_CTX)
            }
        }
        Err(_) => DEFAULT_DSPARK_MAX_CTX,
    }
}

/// Whether lossless best-first pairwise tree drafting is enabled for DSpark
/// (`OXE_DSPARK_TREE=1|0`, default ON `1`). Setting `0` falls back to linear chain drafting.
pub fn dspark_tree_enabled_from_env() -> bool {
    !matches!(
        std::env::var("OXE_DSPARK_TREE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Default survival floor for DSpark best-first tree expansion stopping (`tau_stop`).
pub const DEFAULT_DSPARK_TREE_TAU_STOP: f32 = 0.05;

/// Whether lossless best-first pairwise tree drafting is enabled for DFlash2
/// (`OXE_DFLASH2_TREE=1|0`, default ON `1`). Setting `0` falls back to linear chain drafting.
pub fn dflash2_tree_enabled_from_env() -> bool {
    !matches!(
        std::env::var("OXE_DFLASH2_TREE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Default survival floor for best-first tree expansion stopping (`tau_stop`).
pub const DEFAULT_DFLASH2_TREE_TAU_STOP: f32 = 0.05;

/// Maximum verify batch size supported by the stack-allocated 2D Tree-DP and concave MoE cost
/// model (`1..=16`, matching v0.5.4 widened verify slots `{1..=16}`).
pub const SPEC_TREE_MAX_VERIFY: usize = 16;

/// Maximum candidate tree size fed into exact 2D Tree-DP (`Sequoia / OPT-Tree`).
pub const TREE_DP_MAX_CAND: usize = 32;

/// Minimum depth-7 survival `S_7` on Block 1 required to trigger Conditional 2-Block Chaining.
pub const DEFAULT_SPEC_2BLOCK_MIN_S7: f32 = 0.55;

/// Minimum verify batch budget (`max_verify`) required for Conditional 2-Block Chaining (`T <= 15`).
pub const SPEC_2BLOCK_MIN_VERIFY: usize = 12;

/// Default maximum context ring capacity for full-attention DFlash2 models that omit
/// `dflash.attention.sliding_window` (e.g. `Nanbeige4.3-3B-Dflash2`), bounding KV RAM to ~160 MiB.
pub const DEFAULT_DFLASH2_MAX_CTX: usize = 8192;

/// Whether Conditional 2-Block Chaining (`OXE_SPEC_2BLOCK=1|0`, default ON `1` when
/// `max_verify >= 12` and Block 1 depth-7 survival `S_7 >= 0.55`) is enabled.
pub fn spec_2block_enabled_from_env() -> bool {
    !matches!(
        std::env::var("OXE_SPEC_2BLOCK")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "0" | "false" | "off" | "no"
    )
}

/// Returns `true` when `OXE_SPEC_2BLOCK` was explicitly forced ON (`1|true|on|yes`) by the user.
pub fn spec_2block_explicit_from_env() -> bool {
    matches!(
        std::env::var("OXE_SPEC_2BLOCK")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "on" | "yes"
    )
}

/// Gate condition for Conditional 2-Block Chaining:
/// triggers a 2nd DSpark/DFlash2 micro-pass ONLY when enabled, SAM did not bypass,
/// `max_verify >= 12`, and Block 1's un-bonused depth-7 survival `S_7 >= 0.55`.
#[inline]
pub fn should_chain_second_block(
    enabled: bool,
    sam_bypassed: bool,
    max_verify: usize,
    s7: f32,
) -> bool {
    enabled
        && !sam_bypassed
        && max_verify >= SPEC_2BLOCK_MIN_VERIFY
        && s7.is_finite()
        && s7 >= DEFAULT_SPEC_2BLOCK_MIN_S7
}

/// Read `OXE_DFLASH2_MAX_CTX` (default `8192`; `"0"` or `"unlimited"` disables the cap for
/// full-attention DFlash2 models without `dflash.attention.sliding_window`).
pub fn dflash2_max_ctx_from_env() -> usize {
    match std::env::var("OXE_DFLASH2_MAX_CTX") {
        Ok(s) => {
            let t = s.trim();
            if t.is_empty() {
                DEFAULT_DFLASH2_MAX_CTX
            } else if t == "0" || t.eq_ignore_ascii_case("unlimited") {
                usize::MAX
            } else {
                t.parse::<usize>()
                    .ok()
                    .filter(|&v| v > 0)
                    .unwrap_or(DEFAULT_DFLASH2_MAX_CTX)
            }
        }
        Err(_) => DEFAULT_DFLASH2_MAX_CTX,
    }
}

/// Returns `true` if `path` is a GGUF file with `general.architecture == "dflash"`.
pub fn is_dflash_gguf(path: &Path) -> bool {
    let Ok(g) = Gguf::open(path) else {
        return false;
    };
    g.header.get("general.architecture").and_then(Value::as_str) == Some("dflash")
}

#[inline]
fn is_dflash2_header(h: &gguf::Header) -> bool {
    h.get("general.architecture").and_then(Value::as_str) == Some("dflash")
        && h.tensor("blk.0.attn_conv_base").is_some()
        && h.tensor("selector_hidden.weight").is_some()
}

/// Returns `true` if `path` is a DFlash2 GGUF (`general.architecture == "dflash"` with
/// `blk.0.attn_conv_base` and `selector_hidden.weight` present, e.g. `Qwen4-35B-A3B-DFlash2`).
pub fn is_dflash2_gguf(path: &Path) -> bool {
    let Ok(g) = Gguf::open(path) else {
        return false;
    };
    is_dflash2_header(&g.header)
}

fn target_draft_shape(h: &gguf::Header) -> Option<(&str, bool, usize, Option<usize>)> {
    let arch = h.get("general.architecture").and_then(Value::as_str)?;
    let is_qwen4 = gguf::qwen4::is_35b(h);
    let n_embd = h
        .get(&format!("{arch}.embedding_length"))
        .and_then(Value::as_u64)
        .map(|v| v as usize)?;
    let n_vocab = h
        .tensor("output.weight")
        .or_else(|| h.tensor("token_embd.weight"))
        .and_then(|ti| ti.shape.get(1).copied())
        .map(|v| v as usize)
        .or_else(|| {
            h.get("tokenizer.ggml.tokens").and_then(|v| match v {
                Value::Array(items) => Some(items.len()),
                _ => None,
            })
        })
        .or_else(|| is_qwen4.then_some(248_320));
    Some((arch, is_qwen4, n_embd, n_vocab))
}

fn draft_matches_target(
    cand_path: &Path,
    expect_dflash2: bool,
    target_n_embd: usize,
    target_n_vocab: Option<usize>,
) -> bool {
    let Ok(g) = Gguf::open(cand_path) else {
        return false;
    };
    let h = &g.header;
    if h.get("general.architecture").and_then(Value::as_str) != Some("dflash") {
        return false;
    }
    if is_dflash2_header(h) != expect_dflash2 {
        return false;
    }
    let Some(draft_embd) = h
        .get("dflash.embedding_length")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
    else {
        return false;
    };
    if draft_embd != target_n_embd {
        return false;
    }
    let draft_vocab = if expect_dflash2 {
        h.tensor("selector_predecessor.weight")
            .or_else(|| h.tensor("selector_successor.weight"))
            .and_then(|ti| ti.shape.get(1).copied())
            .map(|v| v as usize)
    } else {
        h.tensor("markov_w1.weight")
            .or_else(|| h.tensor("markov_w2.weight"))
            .and_then(|ti| ti.shape.get(1).copied())
            .map(|v| v as usize)
    }
    .or_else(|| {
        h.get("tokenizer.ggml.tokens").and_then(|v| match v {
            Value::Array(items) => Some(items.len()),
            _ => None,
        })
    });
    match (target_n_vocab, draft_vocab) {
        (Some(tv), Some(dv)) => tv == dv,
        _ => true,
    }
}

fn sorted_gguf_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = rd
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|x| x.to_str())
                    .is_some_and(|x| x.eq_ignore_ascii_case("gguf"))
        })
        .collect();
    files.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    files
}

/// Deterministic companion draft auto-discovery for zero-config lossless speculation:
/// 1. Same directory `*.gguf` with `general.architecture == "dflash"` and matching `n_embd` & `n_vocab`
///    (and matching draft family: DFlash2 for Qwen4-35B & Nanbeige, DSpark for MiniCPM5/other).
/// 2. Sibling directories under `parent/..` and `parent/../..` whose name matches `*DFlash2*`
///    (Qwen4 / Nanbeige) or `*DSpark*` (MiniCPM5/other), verified via GGUF header!
pub fn find_companion_draft(model_path: &Path) -> Option<PathBuf> {
    let g = Gguf::open(model_path).ok()?;
    let (arch, is_qwen4, target_n_embd, target_n_vocab) = target_draft_shape(&g.header)?;
    let expect_dflash2 = is_qwen4 || arch == "nanbeige";
    let model_dir = model_path.parent()?;
    let model_canon = std::fs::canonicalize(model_path).ok();

    // Tier 2: same directory `*.gguf`
    for cand in sorted_gguf_files(model_dir) {
        if cand == model_path
            || model_canon
                .as_ref()
                .is_some_and(|mc| std::fs::canonicalize(&cand).ok().as_ref() == Some(mc))
        {
            continue;
        }
        if draft_matches_target(&cand, expect_dflash2, target_n_embd, target_n_vocab) {
            return Some(cand);
        }
    }

    // Tier 3: sibling directories under `parent/..` and `parent/../..` matching
    // `*DFlash2*` (Qwen4 / Nanbeige) or `*DSpark*` (MiniCPM5).
    let needle = if expect_dflash2 {
        "dflash2"
    } else if arch == "minicpm5_moe" || arch.starts_with("minicpm5") {
        "dspark"
    } else {
        return None;
    };
    let mut ancestors = Vec::with_capacity(2);
    if let Some(p1) = model_dir.parent() {
        ancestors.push(p1);
        if let Some(p2) = p1.parent() {
            ancestors.push(p2);
        }
    }
    for anc in ancestors {
        let Ok(rd) = std::fs::read_dir(anc) else {
            continue;
        };
        let mut dirs: Vec<PathBuf> = rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().contains(needle))
            })
            .collect();
        dirs.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
        for d in dirs {
            for cand in sorted_gguf_files(&d) {
                if draft_matches_target(&cand, expect_dflash2, target_n_embd, target_n_vocab) {
                    return Some(cand);
                }
            }
        }
    }
    None
}

/// Resolve companion draft honoring:
/// - Opt-out via `spec_disabled` (`--spec-type none`) or `explicit == Some("none")` (`--draft-model none`)
/// - Tier 1 explicit `--draft-model PATH`
/// - Tier 2/3 deterministic auto-discovery via [`find_companion_draft`].
pub fn resolve_companion_draft(
    model_path: &Path,
    explicit: Option<&str>,
    spec_disabled: bool,
) -> Option<PathBuf> {
    if spec_disabled {
        return None;
    }
    if let Some(raw) = explicit {
        if raw.trim().eq_ignore_ascii_case("none") || raw.trim().is_empty() {
            return None;
        }
        return Some(PathBuf::from(raw));
    }
    find_companion_draft(model_path)
}

/// Resolved Snapdragon Hexagon CDSP runtime paths returned by [`probe_npu_device`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NpuDeviceInfo {
    pub fastrpc_lib: PathBuf,
    pub dsp_library_path: String,
}

/// Read-only filesystem probe for Snapdragon Hexagon CDSP NPU prefill artifacts:
/// checks `/dev/fastrpc-cdsp` + `libcdsprpc.so` + `fastrpc_shell_unsigned_3` + `liboxn_skel_v73.so`.
/// Never opens `/dev/fastrpc-cdsp` or touches the live CDSP driver.
pub fn probe_npu_device_in(
    dev_path: &Path,
    fastrpc_candidates: &[PathBuf],
    dsp_dirs: &[PathBuf],
) -> Option<NpuDeviceInfo> {
    if !dev_path.exists() {
        return None;
    }
    let fastrpc_lib = fastrpc_candidates.iter().find(|p| p.is_file())?.clone();
    let has_shell = dsp_dirs
        .iter()
        .any(|d| d.join("fastrpc_shell_unsigned_3").is_file());
    let has_skel = dsp_dirs
        .iter()
        .any(|d| d.join("liboxn_skel_v73.so").is_file());
    if !has_shell || !has_skel {
        return None;
    }
    let dsp_library_path = dsp_dirs
        .iter()
        .map(|d| d.display().to_string())
        .collect::<Vec<_>>()
        .join(";");
    Some(NpuDeviceInfo {
        fastrpc_lib,
        dsp_library_path,
    })
}

// install.sh uses a versioned binary with a sibling dsp directory.
// Updated binaries live in <prefix>/bin with the skeleton in <prefix>/lib/oxe/dsp.
fn add_bundled_dsp_dirs(exe: &Path, dirs: &mut Vec<PathBuf>) {
    let Some(dir) = exe.parent() else { return };
    let mut add = |path: PathBuf| {
        if path.join("liboxn_skel_v73.so").is_file() && !dirs.contains(&path) {
            dirs.push(path);
        }
    };
    add(dir.join("dsp"));
    if let Some(prefix) = dir.parent() {
        add(prefix.join("lib/oxe/dsp"));
    }
}

/// Probe the host for Hexagon CDSP NPU prefill support across standard locations
/// (`~/.local/lib/oxe/dsp` and `/usr/share/qcom/hexagon/v73`, honoring `FASTRPC_LIB` /
/// `DSP_LIBRARY_PATH` overrides if set).
pub fn probe_npu_device() -> Option<NpuDeviceInfo> {
    let mut fastrpc_candidates = Vec::new();
    if let Ok(env_lib) = std::env::var("FASTRPC_LIB") {
        let trimmed = env_lib.trim();
        if !trimmed.is_empty() {
            fastrpc_candidates.push(PathBuf::from(trimmed));
        }
    }
    fastrpc_candidates.push(PathBuf::from("/usr/lib/libcdsprpc.so"));
    fastrpc_candidates.push(PathBuf::from("/usr/lib/aarch64-linux-gnu/libcdsprpc.so"));
    fastrpc_candidates.push(PathBuf::from("/usr/lib64/libcdsprpc.so"));

    let mut dsp_dirs = Vec::new();
    if let Ok(env_dsp) = std::env::var("DSP_LIBRARY_PATH") {
        for part in env_dsp.split([';', ':']) {
            let p = part.trim();
            if !p.is_empty() {
                let pb = PathBuf::from(p);
                if !dsp_dirs.contains(&pb) {
                    dsp_dirs.push(pb);
                }
            }
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        let user_dsp = PathBuf::from(home).join(".local/lib/oxe/dsp");
        if !dsp_dirs.contains(&user_dsp) {
            dsp_dirs.push(user_dsp);
        }
    }
    // Explicit and per-user overrides retain priority across upgrades.
    if let Ok(exe) = std::env::current_exe() {
        add_bundled_dsp_dirs(&exe, &mut dsp_dirs);
    }
    let sys_dsp = PathBuf::from("/usr/share/qcom/hexagon/v73");
    if !dsp_dirs.contains(&sys_dsp) {
        dsp_dirs.push(sys_dsp);
    }

    probe_npu_device_in(
        Path::new("/dev/fastrpc-cdsp"),
        &fastrpc_candidates,
        &dsp_dirs,
    )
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

/// 2 MiB THP-backed byte buffer (`posix_memalign(2 MiB)` + `madvise(MADV_HUGEPAGE)` on Linux)
/// so repacked draft backbone weights minimize dTLB misses.
struct ThpBytes {
    #[cfg(target_os = "linux")]
    ptr: *mut u8,
    #[cfg(target_os = "linux")]
    len: usize,
    #[cfg(not(target_os = "linux"))]
    buf: Box<[u64]>,
    #[cfg(not(target_os = "linux"))]
    len: usize,
}

#[cfg(target_os = "linux")]
unsafe impl Send for ThpBytes {}
#[cfg(target_os = "linux")]
unsafe impl Sync for ThpBytes {}

impl ThpBytes {
    fn zeroed(len: usize) -> Self {
        #[cfg(target_os = "linux")]
        {
            if len == 0 {
                return Self {
                    ptr: std::ptr::NonNull::<u8>::dangling().as_ptr(),
                    len: 0,
                };
            }
            const THP_ALIGN: usize = 2 << 20;
            let align = if len >= THP_ALIGN { THP_ALIGN } else { 64 };
            let alloc_len = (len + align - 1) & !(align - 1);
            let mut p: *mut libc::c_void = std::ptr::null_mut();
            // SAFETY: align is a power of two >= sizeof(void*) and alloc_len > 0.
            let rc = unsafe { libc::posix_memalign(&mut p, align, alloc_len) };
            assert!(
                rc == 0 && !p.is_null(),
                "ThpBytes posix_memalign({alloc_len}, align={align}) failed: {rc}"
            );
            // SAFETY: p is valid for alloc_len bytes.
            unsafe {
                if len >= THP_ALIGN {
                    libc::madvise(p, alloc_len, libc::MADV_HUGEPAGE);
                }
                std::ptr::write_bytes(p as *mut u8, 0, len);
            }
            Self {
                ptr: p as *mut u8,
                len,
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self {
                buf: vec![0u64; len.div_ceil(8)].into_boxed_slice(),
                len,
            }
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        #[cfg(target_os = "linux")]
        {
            self.ptr
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.buf.as_ptr() as *const u8
        }
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        #[cfg(target_os = "linux")]
        {
            self.ptr
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.buf.as_mut_ptr() as *mut u8
        }
    }

    #[inline]
    #[cfg(feature = "npu-prefill")]
    fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: backing buffer is valid for self.len bytes.
            unsafe { std::slice::from_raw_parts(self.as_ptr(), self.len) }
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: backing buffer is valid for self.len bytes.
            unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), self.len) }
        }
    }

    #[inline]
    fn as_u16_mut_ptr(&mut self) -> *mut u16 {
        // SAFETY: backing buffer is >= 8-byte aligned (64B/2MiB on Linux, u64 on non-Linux).
        self.as_mut_ptr() as *mut u16
    }

    #[inline]
    fn as_u16_slice(&self) -> &[u16] {
        let n = self.len / 2;
        if n == 0 {
            &[]
        } else {
            // SAFETY: backing buffer is >= 8-byte aligned and valid for `n * 2 <= self.len` bytes.
            unsafe { std::slice::from_raw_parts(self.as_ptr() as *const u16, n) }
        }
    }

    #[inline]
    fn as_u16_mut_slice(&mut self) -> &mut [u16] {
        let n = self.len / 2;
        if n == 0 {
            &mut []
        } else {
            // SAFETY: backing buffer is >= 8-byte aligned and valid for `n * 2 <= self.len` bytes.
            unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr() as *mut u16, n) }
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for ThpBytes {
    fn drop(&mut self) {
        if self.len > 0 && !self.ptr.is_null() {
            // SAFETY: allocated by posix_memalign.
            unsafe { libc::free(self.ptr as *mut libc::c_void) };
        }
    }
}

/// Dense matrix weight stored either as repacked `Q8_0_4x8` / `Q4_K_8x8` (2 MiB THP-backed) or BF16.
enum DsparkWeight {
    Packed {
        ty: QType,
        data: ThpBytes,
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

    #[cfg(feature = "npu-prefill")]
    #[inline]
    fn packed_q4k_slice(&self) -> Option<&[u8]> {
        match self {
            DsparkWeight::Packed {
                ty: QType::Q4K,
                data,
                ..
            } => Some(data.as_slice()),
            _ => None,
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

    #[inline]
    fn quantize_row_to_q2k(&mut self, row_idx: usize, dst_q2k: &mut [u8]) {
        let src = self.gguf.tensor_data(&self.ti);
        quantize_output_row_q2k_raw(
            src,
            self.ty,
            row_idx,
            self.k,
            self.src_row_bytes,
            &mut self.tmp_f32,
            dst_q2k,
        );
    }

    #[inline]
    fn quantize_row_to_qtype(&mut self, dst_qtype: QType, row_idx: usize, dst: &mut [u8]) {
        let src = self.gguf.tensor_data(&self.ti);
        match dst_qtype {
            QType::Q8_0 => quantize_output_row_q80_raw(
                src,
                self.ty,
                row_idx,
                self.k,
                self.src_row_bytes,
                &mut self.tmp_f32,
                dst,
            ),
            QType::Q4K => quantize_output_row_q4k_raw(
                src,
                self.ty,
                row_idx,
                self.k,
                self.src_row_bytes,
                &mut self.tmp_f32,
                dst,
            ),
            other => panic!("unsupported hot-vocab target qtype {other:?}"),
        }
    }
}

#[expect(clippy::manual_is_multiple_of)]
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

fn quantize_output_row_q80_raw(
    src: &[u8],
    ty: GgmlType,
    row_idx: usize,
    k: usize,
    src_row_bytes: usize,
    f32_buf: &mut [f32],
    dst_q80: &mut [u8],
) {
    let row_bytes = &src[row_idx * src_row_bytes..(row_idx + 1) * src_row_bytes];
    if ty == GgmlType::Q8_0 {
        dst_q80.copy_from_slice(row_bytes);
        return;
    }
    if let Some(q) = qtype(ty) {
        kernels_sys::dequantize_row(q, row_bytes, f32_buf);
        kernels_sys::quantize_act(ActType::Q8_0, &f32_buf[..k], dst_q80);
        return;
    }
    match ty {
        GgmlType::F32 => {
            for c in 0..k {
                f32_buf[c] = f32::from_le_bytes(row_bytes[4 * c..4 * c + 4].try_into().unwrap());
            }
            kernels_sys::quantize_act(ActType::Q8_0, &f32_buf[..k], dst_q80);
        }
        GgmlType::F16 => {
            for c in 0..k {
                f32_buf[c] =
                    f16_bits_to_f32(u16::from_le_bytes([row_bytes[2 * c], row_bytes[2 * c + 1]]));
            }
            kernels_sys::quantize_act(ActType::Q8_0, &f32_buf[..k], dst_q80);
        }
        GgmlType(30) => {
            for c in 0..k {
                f32_buf[c] = bf16_to_f32_scalar(u16::from_le_bytes([
                    row_bytes[2 * c],
                    row_bytes[2 * c + 1],
                ]));
            }
            kernels_sys::quantize_act(ActType::Q8_0, &f32_buf[..k], dst_q80);
        }
        other => panic!("unsupported output.weight type {}", other.name()),
    }
}

fn quantize_output_row_q2k_raw(
    src: &[u8],
    ty: GgmlType,
    row_idx: usize,
    k: usize,
    src_row_bytes: usize,
    f32_buf: &mut [f32],
    dst_q2k: &mut [u8],
) {
    let row_bytes = &src[row_idx * src_row_bytes..(row_idx + 1) * src_row_bytes];
    if let Some(q) = qtype(ty) {
        kernels_sys::dequantize_row(q, row_bytes, f32_buf);
        quantize_row_q2_k(&f32_buf[..k], dst_q2k);
        return;
    }
    match ty {
        GgmlType::F32 => {
            for c in 0..k {
                f32_buf[c] = f32::from_le_bytes(row_bytes[4 * c..4 * c + 4].try_into().unwrap());
            }
            quantize_row_q2_k(&f32_buf[..k], dst_q2k);
        }
        GgmlType::F16 => {
            for c in 0..k {
                f32_buf[c] =
                    f16_bits_to_f32(u16::from_le_bytes([row_bytes[2 * c], row_bytes[2 * c + 1]]));
            }
            quantize_row_q2_k(&f32_buf[..k], dst_q2k);
        }
        GgmlType(30) => {
            for c in 0..k {
                f32_buf[c] = bf16_to_f32_scalar(u16::from_le_bytes([
                    row_bytes[2 * c],
                    row_bytes[2 * c + 1],
                ]));
            }
            quantize_row_q2_k(&f32_buf[..k], dst_q2k);
        }
        other => panic!("unsupported output.weight type {}", other.name()),
    }
}

/// Classify whether a GGUF tokenizer piece belongs to the ASCII/code core:
/// non-empty and composed exclusively of printable ASCII (`0x20..=0x7E`), common whitespace
/// (`\t`, `\n`, `\r`), GPT-2/Qwen/MiniCPM byte-level BPE markers (`ĉ`, `Ċ`, `č`, `Ġ`), or
/// SentencePiece space marker (`▁`).
#[inline]
pub fn is_ascii_code_core_token(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if matches!(b, 0x09 | 0x0A | 0x0D | 0x20..=0x7E) {
            i += 1;
        } else if b == 0xC4
            && i + 1 < bytes.len()
            && matches!(bytes[i + 1], 0x89 | 0x8A | 0x8D | 0xA0)
        {
            // GPT-2 / Qwen / MiniCPM byte-level BPE markers: ĉ (\t), Ċ (\n), č (\r), Ġ (' ').
            i += 2;
        } else if b == 0xE2 && i + 2 < bytes.len() && bytes[i + 1] == 0x96 && bytes[i + 2] == 0x81 {
            // SentencePiece space marker: ▁ (U+2581).
            i += 3;
        } else {
            return false;
        }
    }
    true
}

/// Select up to `target_count` static hot-vocabulary token IDs from a target GGUF (`< 5 ms` at
/// load, zero external files):
/// - Reads `tokenizer.ggml.tokens` from `gguf.header` (gracefully falling back to `0..cap` when
///   the metadata key is absent, e.g., synthetic test GGUFs).
/// - Prioritizes lowest-ID ASCII/code-core tokens first (covering 100% of English/code tokens
///   even when non-ASCII/CJK tokens occupy lower ID ranges), then fills remaining slots with
///   lowest-ID non-ASCII tokens.
/// - Returns IDs sorted ascending for sequential, cache-friendly GGUF row reads.
pub fn select_ascii_first_vocab_ids(gguf: &Gguf, n_vocab: usize, target_count: usize) -> Vec<u32> {
    let cap = target_count.min(n_vocab);
    if cap == 0 {
        return Vec::new();
    }
    if cap >= n_vocab {
        return (0..n_vocab as u32).collect();
    }
    let Some(Value::Array(items)) = gguf.header.get("tokenizer.ggml.tokens") else {
        return (0..cap as u32).collect();
    };
    if items.is_empty() {
        return (0..cap as u32).collect();
    }

    let mut ascii = Vec::with_capacity(cap);
    let mut non_ascii = Vec::new();
    let limit = items.len().min(n_vocab);
    for (id, item) in items.iter().take(limit).enumerate() {
        if let Some(s) = item.as_str() {
            if is_ascii_code_core_token(s) {
                if ascii.len() < cap {
                    ascii.push(id as u32);
                }
                continue;
            }
        }
        if ascii.len() + non_ascii.len() < cap {
            non_ascii.push(id as u32);
        }
    }
    let mut tail_id = limit;
    while ascii.len() + non_ascii.len() < cap && tail_id < n_vocab {
        non_ascii.push(tail_id as u32);
        tail_id += 1;
    }
    let rem = cap.saturating_sub(ascii.len());
    ascii.extend_from_slice(&non_ascii[..rem.min(non_ascii.len())]);
    ascii.sort_unstable();
    ascii
}

/// Adaptive 2-Slice Session-Adaptive Hot `DRAFT_VOCAB` in `Q4_K_8x8`:
/// - **Slice 0 (Static Core)**: default `48,128` rows (`0..48128`, covering GPT-2/BPE English +
///   code tokens cleanly), quantized with MSE-`Q4_K` & repacked into 2 MiB THP-backed `Q4_K_8x8`
///   in parallel at load time and never reallocated.
/// - **Slice 1 (Dynamic Session Slice)**: up to `2,048` unique high-ID tokens observed in the
///   prompt + recent turns, quantized & repacked incrementally in 8-row groups.
/// - **Auto-Widening**: tracks rolling high-ID token rate (`!in_static(tok)`); when enabled and
///   EWMA exceeds `10%` after `>= 16` tokens (e.g., CJK/multilingual sessions), falls back
///   cleanly to the full target `output.weight` for the remainder of the session, then resets
///   back to fast hot-vocab on the next session reset.
/// - Matching `markov_w2` rows are stored contiguously per slice for 100% cache locality.
struct DraftVocabHead {
    head_quant: DraftHeadQuant,
    k: usize,
    rank: usize,
    row_bytes: usize,
    // --- Slice 0: static core ---
    static_ids: Vec<u32>,
    /// Fast path when `static_ids` is exact contiguous `0..static_prefix_len`.
    static_prefix_len: usize,
    static_set: HashSet<u32>,
    /// Zero-RAM `:fast` prefix slice cap (`0` = full `static_ids.len()`).
    fast_vocab_cap: usize,
    static_w: ThpBytes,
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
    dyn_w: ThpBytes,
    dyn_w2: Box<[u16]>,
    dyn_w2_norms: Box<[f32]>,
    // --- Adaptive high-ID auto-widening state ---
    auto_widen_enabled: bool,
    high_id_ewma: f32,
    observed_tokens: u64,
    widened_to_full: bool,
    // Mmap source for fast on-demand dynamic row repacking
    src: OutputWeightSource,
}

impl DraftVocabHead {
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::manual_div_ceil, clippy::manual_is_multiple_of)]
    fn build_with_quant(
        target_gguf: &Path,
        markov_w2: &[u16],
        markov_w2_norms: &[f32],
        rank: usize,
        static_ids_in: &[u32],
        max_dyn_in: usize,
        load_threads: usize,
        head_quant: DraftHeadQuant,
    ) -> Result<Self, String> {
        let src = OutputWeightSource::open(target_gguf)?;
        let k = src.k;
        let n_vocab = src.n_vocab;
        if k % QType::Q4K.qk() != 0 {
            return Err(format!(
                "output.weight k={k} not divisible by Q4_K/Q2_K block size {}",
                QType::Q4K.qk()
            ));
        }
        let nr = QType::Q4K.nr(); // 8
        let row_bytes = match head_quant {
            DraftHeadQuant::Q4K => QType::Q4K.row_bytes(k),
            DraftHeadQuant::Q2K => (k / 256) * Q2K_BLK_BYTES,
        };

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

        let mut static_w = ThpBytes::zeroed(n_static * row_bytes);
        let mut static_w2 = vec![0u16; n_static * rank].into_boxed_slice();
        let mut static_w2_norms = vec![0.0f32; n_static].into_boxed_slice();

        // Quantize (& repack for Q4_K_8x8) static core in parallel across `load_threads`.
        let raw_src = src.gguf.tensor_data(&src.ti);
        let src_ty = src.ty;
        let src_rb = src.src_row_bytes;
        let nth = load_threads.clamp(1, n_groups.max(1));
        std::thread::scope(|s| {
            let sw_ptr = static_w.as_mut_slice().as_mut_ptr() as usize;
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
                    let mut grp_raw = vec![0u8; nr * row_bytes];
                    for g in g0..g1 {
                        let r_base = g * nr;
                        for j in 0..nr {
                            let uid = ids_ref[r_base + j] as usize;
                            let dst_row = &mut grp_raw[j * row_bytes..(j + 1) * row_bytes];
                            match head_quant {
                                DraftHeadQuant::Q4K => quantize_output_row_q4k_raw(
                                    raw_src,
                                    src_ty,
                                    uid,
                                    k,
                                    src_rb,
                                    &mut f32_buf,
                                    dst_row,
                                ),
                                DraftHeadQuant::Q2K => quantize_output_row_q2k_raw(
                                    raw_src,
                                    src_ty,
                                    uid,
                                    k,
                                    src_rb,
                                    &mut f32_buf,
                                    dst_row,
                                ),
                            }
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
                        // SAFETY: each thread owns disjoint group bytes `[g*nr*row_bytes..(g+1)*nr*row_bytes)`.
                        let dst_grp = unsafe {
                            std::slice::from_raw_parts_mut(
                                (sw_ptr as *mut u8).add(r_base * row_bytes),
                                nr * row_bytes,
                            )
                        };
                        match head_quant {
                            DraftHeadQuant::Q4K => {
                                kernels_sys::repack(QType::Q4K, &grp_raw, dst_grp, nr, k);
                            }
                            DraftHeadQuant::Q2K => {
                                dst_grp.copy_from_slice(&grp_raw);
                            }
                        }
                    }
                });
            }
        });

        let remaining_vocab = n_vocab.saturating_sub(unique_static);
        let max_dyn = ((max_dyn_in.min(remaining_vocab.max(max_dyn_in)) + nr - 1) / nr) * nr;
        let dyn_ids = vec![0u32; max_dyn];
        let dyn_raw_q4k = vec![0u8; max_dyn * row_bytes];
        let dyn_w = ThpBytes::zeroed(max_dyn * row_bytes);
        let dyn_w2 = vec![0u16; max_dyn * rank].into_boxed_slice();
        let dyn_w2_norms = vec![0.0f32; max_dyn].into_boxed_slice();

        Ok(Self {
            head_quant,
            k,
            rank,
            row_bytes,
            static_ids,
            static_prefix_len,
            static_set,
            fast_vocab_cap: 0,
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
            auto_widen_enabled: false,
            high_id_ewma: 0.0,
            observed_tokens: 0,
            widened_to_full: false,
            src,
        })
    }

    #[inline]
    fn static_rows(&self) -> usize {
        self.eff_static_rows()
    }

    #[inline]
    fn eff_static_rows(&self) -> usize {
        let full = self.static_ids.len();
        if self.fast_vocab_cap == 0 || self.fast_vocab_cap >= full {
            full
        } else {
            let nr = QType::Q4K.nr();
            ((self.fast_vocab_cap / nr) * nr).max(nr).min(full)
        }
    }

    #[inline]
    fn dyn_rows(&self) -> usize {
        self.dyn_rows_padded
    }

    #[inline]
    fn active_rows(&self) -> usize {
        self.eff_static_rows() + self.dyn_rows_padded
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
    fn in_active_static(&self, id: u32) -> bool {
        let eff = self.eff_static_rows();
        if eff >= self.static_ids.len() {
            self.in_static(id)
        } else if self.static_prefix_len > 0 {
            (id as usize) < eff
        } else {
            self.static_ids[..eff].binary_search(&id).is_ok()
        }
    }

    #[inline]
    fn row_to_token(&self, row: usize) -> u32 {
        let n_static = self.eff_static_rows();
        if row < n_static {
            self.static_ids[row]
        } else {
            self.dyn_ids[row - n_static]
        }
    }

    #[inline]
    fn row_w2(&self, row: usize) -> &[u16] {
        let n_static = self.eff_static_rows();
        if row < n_static {
            &self.static_w2[row * self.rank..(row + 1) * self.rank]
        } else {
            let d = row - n_static;
            &self.dyn_w2[d * self.rank..(d + 1) * self.rank]
        }
    }

    #[inline]
    fn row_norm(&self, row: usize) -> f32 {
        let n_static = self.eff_static_rows();
        if row < n_static {
            self.static_w2_norms[row]
        } else {
            self.dyn_w2_norms[row - n_static]
        }
    }

    #[inline]
    fn is_widened_to_full(&self) -> bool {
        self.widened_to_full
    }

    #[inline]
    fn high_id_rate(&self) -> f32 {
        self.high_id_ewma
    }

    fn reset_dynamic(&mut self) {
        self.dyn_len = 0;
        self.dyn_rows_padded = 0;
        self.dyn_cursor = 0;
        self.dyn_seen.clear();
        self.high_id_ewma = 0.0;
        self.observed_tokens = 0;
        self.widened_to_full = false;
    }

    /// Add any unseen out-of-core token IDs to the dynamic session slice, repacking only dirty
    /// 8-row `Q4_K_8x8` groups in place (`< 1 ms` on prefill, `~5 us` per new decode token).
    /// Also tracks the high-ID token rate (`!in_static(tok)`) and auto-widens to full vocab
    /// cleanly when `auto_widen_enabled` is on and the miss EWMA exceeds `10%`.
    #[expect(clippy::manual_div_ceil)]
    fn observe_tokens(
        &mut self,
        toks: &[u32],
        markov_w2: &[u16],
        markov_w2_norms: &[f32],
    ) -> usize {
        if toks.is_empty() {
            return 0;
        }
        let nr = QType::Q4K.nr(); // 8
        let rb = self.row_bytes;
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
            if (tok as usize) >= n_vocab {
                continue;
            }
            let is_high = !self.in_static(tok);
            let is_miss = !self.in_active_static(tok);
            self.observed_tokens = self.observed_tokens.saturating_add(1);
            // Zero-bias exact running mean over first 20 tokens, then EWMA alpha = 0.05.
            let alpha = 1.0f32 / (self.observed_tokens.min(20) as f32);
            let sample = if is_high { 1.0f32 } else { 0.0f32 };
            self.high_id_ewma += alpha * (sample - self.high_id_ewma);
            if self.auto_widen_enabled
                && !self.widened_to_full
                && self.observed_tokens >= DSPARK_HOT_VOCAB_MIN_OBS
                && self.high_id_ewma > DSPARK_HOT_VOCAB_WIDEN_THRESH
            {
                self.widened_to_full = true;
            }
            if self.widened_to_full || self.max_dyn == 0 || !is_miss || self.dyn_seen.contains(&tok)
            {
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
            match self.head_quant {
                DraftHeadQuant::Q4K => self
                    .src
                    .quantize_row_to_q4k(uid, &mut self.dyn_raw_q4k[slot * rb..(slot + 1) * rb]),
                DraftHeadQuant::Q2K => self
                    .src
                    .quantize_row_to_q2k(uid, &mut self.dyn_raw_q4k[slot * rb..(slot + 1) * rb]),
            }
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
        let dyn_w_slice = self.dyn_w.as_mut_slice();
        for g in 0..active_groups {
            let is_dirty = if g < 512 {
                (dirty_inline[g / 64] & (1u64 << (g % 64))) != 0
            } else {
                dirty_extra[g]
            };
            if is_dirty {
                let off = g * nr * rb;
                match self.head_quant {
                    DraftHeadQuant::Q4K => {
                        kernels_sys::repack(
                            QType::Q4K,
                            &self.dyn_raw_q4k[off..off + nr * rb],
                            &mut dyn_w_slice[off..off + nr * rb],
                            nr,
                            self.k,
                        );
                    }
                    DraftHeadQuant::Q2K => {
                        dyn_w_slice[off..off + nr * rb]
                            .copy_from_slice(&self.dyn_raw_q4k[off..off + nr * rb]);
                    }
                }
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
    start: usize,
    len: usize,
    k: ThpBytes,
    vt: ThpBytes,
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
            start: 0,
            len: 0,
            k: ThpBytes::zeroed(k_len * 2),
            vt: ThpBytes::zeroed(v_len * 2),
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
        self.k.len() + self.vt.len()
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
        let k_sl = self.k.as_u16_slice();
        let vt_sl = self.vt.as_u16_slice();
        let mut row_buf = vec![0u8; self.row_bytes()];
        for pos in a..b {
            let mut off = 0usize;
            for l in 0..self.n_layer {
                for kvh in 0..self.n_head_kv {
                    let k_off = self.k_head_off(l, kvh) + pos * hd;
                    for d in 0..hd {
                        let bytes = k_sl[k_off + d].to_le_bytes();
                        row_buf[off] = bytes[0];
                        row_buf[off + 1] = bytes[1];
                        off += 2;
                    }
                    let v_base = self.v_head_off(l, kvh);
                    for d in 0..hd {
                        let bytes = vt_sl[v_base + d * self.v_stride + pos].to_le_bytes();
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
        let n_layer = self.n_layer;
        let n_head_kv = self.n_head_kv;
        let n_ctx = self.n_ctx;
        let v_stride = self.v_stride;
        let mut row_buf = vec![0u8; self.row_bytes()];
        let k_sl = self.k.as_u16_mut_slice();
        let vt_sl = self.vt.as_u16_mut_slice();
        for pos in a..b {
            r.read_exact(&mut row_buf)?;
            let mut off = 0usize;
            for l in 0..n_layer {
                for kvh in 0..n_head_kv {
                    let k_off = (l * n_head_kv + kvh) * n_ctx * hd + pos * hd;
                    for d in 0..hd {
                        k_sl[k_off + d] = u16::from_le_bytes([row_buf[off], row_buf[off + 1]]);
                        off += 2;
                    }
                    let v_base = (l * n_head_kv + kvh) * hd * v_stride;
                    for d in 0..hd {
                        vt_sl[v_base + d * v_stride + pos] =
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
    /// Optional Hexagon v73 HMX drafter offload engine (`OXE_DFLASH_NPU`).
    #[cfg(feature = "npu-prefill")]
    npu: Option<crate::dflash_npu::DFlashNpuEngine>,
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
        // Under default mixed-precision `Q4K`, keep context projection `fc` and `K/V` projections
        // (<7% of backbone params) in `Q8_0` so cross-attention KV injection stays full precision
        // while the 5 layers' big dense projections (`Q, O, Gate, Up, Down`, ~93%) use MSE-`Q4_K`.
        let kv_fc_quant = match quant {
            DsparkQuant::Q4K => DsparkQuant::Q8_0,
            other => other,
        };
        let mut dense_names = Vec::with_capacity(1 + n_layer * 7);
        let mut dense_quants = Vec::with_capacity(1 + n_layer * 7);
        dense_names.push("fc.weight".to_string());
        dense_quants.push(kv_fc_quant);
        for l in 0..n_layer {
            for (suf, q) in [
                ("attn_q.weight", quant),
                ("attn_k.weight", kv_fc_quant),
                ("attn_v.weight", kv_fc_quant),
                ("attn_output.weight", quant),
                ("ffn_gate.weight", quant),
                ("ffn_up.weight", quant),
                ("ffn_down.weight", quant),
            ] {
                dense_names.push(format!("blk.{l}.{suf}"));
                dense_quants.push(q);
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
                let quants = &dense_quants;
                let ctr = &next_idx;
                s.spawn(move || loop {
                    let i = ctr.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if i >= tis.len() {
                        break;
                    }
                    let res = load_dense_weight(g_ref, tis[i], quants[i]);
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

        #[cfg(feature = "npu-prefill")]
        let npu: Option<crate::dflash_npu::DFlashNpuEngine> = {
            #[cfg(feature = "npu-device")]
            {
                let npu_cfg = crate::dflash_npu::DFlashNpuConfig::from_env();
                let shape = crate::dflash_npu::DFlashNpuShape {
                    n_layer: cfg.n_layer,
                    n_embd: cfg.n_embd,
                    n_ff: cfg.n_ff,
                    q_dim: cfg.n_head * cfg.head_dim,
                    kv_dim: cfg.n_head_kv * cfg.head_dim,
                    block_size: cfg.block_size,
                    cpu_is_bf16: quant == DsparkQuant::Bf16,
                    target_holds_npu: false,
                };
                let want = match npu_cfg.mode {
                    crate::dflash_npu::DFlashNpuMode::Force => true,
                    crate::dflash_npu::DFlashNpuMode::Auto => {
                        crate::dflash_npu::should_auto_enable(&shape)
                    }
                    crate::dflash_npu::DFlashNpuMode::Off => false,
                };
                if want && probe_npu_device().is_some() {
                    let layer_q4k: Vec<crate::dflash_npu::DFlashLayerQ4kRefs<'_>> = layers
                        .iter()
                        .map(|l| crate::dflash_npu::DFlashLayerQ4kRefs {
                            q: l.attn_q.packed_q4k_slice(),
                            k: l.attn_k.packed_q4k_slice(),
                            v: l.attn_v.packed_q4k_slice(),
                            attn_out: l.attn_out.packed_q4k_slice(),
                            ffn_gate: l.ffn_gate.packed_q4k_slice(),
                            ffn_up: l.ffn_up.packed_q4k_slice(),
                            ffn_down: l.ffn_down.packed_q4k_slice(),
                        })
                        .collect();
                    match crate::dflash_npu::DFlashNpuEngine::open_device_gguf(
                        &g,
                        cfg.n_layer,
                        cfg.n_embd,
                        cfg.n_ff,
                        cfg.n_head * cfg.head_dim,
                        cfg.n_head_kv * cfg.head_dim,
                        npu_cfg,
                        fc.packed_q4k_slice(),
                        &layer_q4k,
                    ) {
                        Ok(eng) => Some(eng),
                        Err(e) => {
                            eprintln!("oxe dspark: NPU offload unavailable ({e}); staying on CPU");
                            None
                        }
                    }
                } else {
                    None
                }
            }
            #[cfg(not(feature = "npu-device"))]
            {
                None
            }
        };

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
            #[cfg(feature = "npu-prefill")]
            npu,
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

    /// Attach a pre-built [`crate::dflash_npu::DFlashNpuEngine`] (e.g. emulator or live device).
    #[cfg(feature = "npu-prefill")]
    pub fn attach_npu_engine(&mut self, npu: crate::dflash_npu::DFlashNpuEngine) {
        self.npu = Some(npu);
    }

    /// Build and attach a [`crate::dflash_npu::DFlashNpuEngine`] from a GGUF path and any `oxn::Backend`.
    #[cfg(feature = "npu-prefill")]
    pub fn attach_npu_backend(
        &mut self,
        draft_path: &Path,
        backend: Box<dyn oxn::Backend>,
        cfg: crate::dflash_npu::DFlashNpuConfig,
    ) -> Result<(), String> {
        let g = Gguf::open(draft_path)
            .map_err(|e| format!("open dspark for npu {}: {e}", draft_path.display()))?;
        let layer_q4k: Vec<crate::dflash_npu::DFlashLayerQ4kRefs<'_>> = self
            .layers
            .iter()
            .map(|l| crate::dflash_npu::DFlashLayerQ4kRefs {
                q: l.attn_q.packed_q4k_slice(),
                k: l.attn_k.packed_q4k_slice(),
                v: l.attn_v.packed_q4k_slice(),
                attn_out: l.attn_out.packed_q4k_slice(),
                ffn_gate: l.ffn_gate.packed_q4k_slice(),
                ffn_up: l.ffn_up.packed_q4k_slice(),
                ffn_down: l.ffn_down.packed_q4k_slice(),
            })
            .collect();
        let eng = crate::dflash_npu::DFlashNpuEngine::from_backend_gguf(
            backend,
            &g,
            self.cfg.n_layer,
            self.cfg.n_embd,
            self.cfg.n_ff,
            self.cfg.n_head * self.cfg.head_dim,
            self.cfg.n_head_kv * self.cfg.head_dim,
            cfg,
            self.fc.packed_q4k_slice(),
            &layer_q4k,
        )?;
        self.npu = Some(eng);
        Ok(())
    }

    /// Detach any attached Hexagon HMX engine (returns to pure CPU execution).
    #[cfg(feature = "npu-prefill")]
    pub fn detach_npu_engine(&mut self) {
        self.npu = None;
    }

    /// True if an active (non-faulted) Hexagon HMX engine is attached.
    #[cfg(feature = "npu-prefill")]
    pub fn has_active_npu(&self) -> bool {
        self.npu.as_ref().is_some_and(|e| e.is_active())
    }

    /// Snapshot runtime telemetry from the attached Hexagon HMX engine, if any.
    #[cfg(feature = "npu-prefill")]
    pub fn npu_stats(&self) -> Option<crate::dflash_npu::DFlashNpuStats> {
        self.npu.as_ref().map(|e| e.stats())
    }

    /// Reset per-step telemetry counters on the attached Hexagon HMX engine, if any.
    #[cfg(feature = "npu-prefill")]
    pub fn reset_npu_stats(&self) {
        if let Some(e) = &self.npu {
            e.reset_step_stats();
        }
    }

    #[cfg(all(test, feature = "npu-prefill"))]
    pub(crate) fn last_logits(&self) -> &[f32] {
        &self.scratch.logits
    }

    /// Build a 2-slice `Q4_K_8x8` (or `Q2_K`) hot-vocabulary draft head from target GGUF `output.weight`
    /// (`static_ids` static core + up to `max_dyn` session-adaptive dynamic rows).
    pub fn set_draft_vocab_2slice_quant(
        &mut self,
        target_gguf: &Path,
        static_ids: &[u32],
        max_dyn: usize,
        head_quant: DraftHeadQuant,
    ) -> Result<usize, String> {
        let head = DraftVocabHead::build_with_quant(
            target_gguf,
            &self.markov_w2,
            &self.markov_w2_norms,
            self.cfg.markov_rank,
            static_ids,
            max_dyn,
            self.load_threads,
            head_quant,
        )?;
        let n_static = head.static_rows();
        let max_rows = head.max_total_rows();
        self.scratch
            .logits
            .resize(self.scratch.max_m_pad * max_rows, 0.0);
        self.draft_head = Some(head);
        Ok(n_static)
    }

    /// Build a 2-slice `Q4_K_8x8` hot-vocabulary draft head from target GGUF `output.weight`
    /// (`static_ids` static core + up to `max_dyn` session-adaptive dynamic rows).
    pub fn set_draft_vocab_2slice(
        &mut self,
        target_gguf: &Path,
        static_ids: &[u32],
        max_dyn: usize,
    ) -> Result<usize, String> {
        self.set_draft_vocab_2slice_quant(target_gguf, static_ids, max_dyn, DraftHeadQuant::Q4K)
    }

    /// Build a hot-vocabulary draft head from `target_gguf` (static `ids` + dynamic session slice).
    pub fn set_draft_vocab(&mut self, target_gguf: &Path, ids: &[u32]) -> Result<usize, String> {
        self.set_draft_vocab_2slice(target_gguf, ids, DEFAULT_DYNAMIC_DRAFT_VOCAB)
    }

    /// Set zero-RAM `:fast` prefix slice cap on the active `DraftVocabHead` (`0` = full static slice).
    #[inline]
    pub fn set_fast_vocab_cap(&mut self, cap: usize) {
        if let Some(dh) = &mut self.draft_head {
            dh.fast_vocab_cap = cap;
        }
    }

    /// Active draft LM head quantization (`Q4K` or `Q2K`), if a hot-vocab head is installed.
    #[inline]
    pub fn draft_head_quant(&self) -> Option<DraftHeadQuant> {
        self.draft_head.as_ref().map(|dh| dh.head_quant)
    }

    /// Apply `OXE_DSPARK_DRAFT_VOCAB`:
    /// - Unset / empty / `2slice` / `auto` (default): auto-enable adaptive 2-slice `Q4_K_8x8`
    ///   ASCII-first hot vocab (`24,576` static core + `2,048` dynamic ring) with automatic
    ///   fallback to full vocab if high-ID miss EWMA exceeds `10%`.
    /// - `q2k` / `q2_k` (or `<N>:q2k`): adaptive 2-slice `Q2_K` hot vocab (`2.625 bpw`, 100% lossless).
    /// - `full` / `0`: use full target `output.weight` (zero extra RAM).
    /// - Integer `N`: pinned `N` ASCII-first static core + `2,048` dynamic session slice.
    /// - Path to token-ID ranking file: pinned static IDs from file + `2,048` dynamic session slice.
    #[expect(clippy::manual_is_multiple_of)]
    pub fn apply_draft_vocab_from_env(
        &mut self,
        target_gguf: &Path,
    ) -> Result<Option<usize>, String> {
        let env_val = std::env::var("OXE_DSPARK_DRAFT_VOCAB").ok();
        let raw_trimmed = env_val.as_deref().map(str::trim);
        let (spec, head_quant) = match raw_trimmed {
            Some(s) if s.eq_ignore_ascii_case("q2k") || s.eq_ignore_ascii_case("q2_k") => {
                (Some("auto"), DraftHeadQuant::Q2K)
            }
            Some(s) => {
                if let Some((lhs, rhs)) = s.split_once(':') {
                    if rhs.eq_ignore_ascii_case("q2k") || rhs.eq_ignore_ascii_case("q2_k") {
                        (Some(lhs.trim()), DraftHeadQuant::Q2K)
                    } else {
                        (Some(s), DraftHeadQuant::Q4K)
                    }
                } else {
                    (Some(s), DraftHeadQuant::Q4K)
                }
            }
            None => (None, DraftHeadQuant::Q4K),
        };
        let (ids, auto_widen): (Vec<u32>, bool) = match spec {
            Some(s) if s == "0" || s.eq_ignore_ascii_case("full") => {
                self.draft_head = None;
                self.scratch
                    .logits
                    .resize(self.scratch.max_m_pad * self.cfg.n_vocab, 0.0);
                return Ok(None);
            }
            None | Some("") => {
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
                let g = Gguf::open(target_gguf)
                    .map_err(|e| format!("{}: {e}", target_gguf.display()))?;
                (
                    select_ascii_first_vocab_ids(&g, self.cfg.n_vocab, DEFAULT_STATIC_DRAFT_VOCAB),
                    true,
                )
            }
            Some(s) => {
                let parsed = if let Ok(n) = s.parse::<usize>() {
                    let n = n.min(self.cfg.n_vocab);
                    if n >= self.cfg.n_vocab {
                        return Ok(None);
                    }
                    let g = Gguf::open(target_gguf)
                        .map_err(|e| format!("{}: {e}", target_gguf.display()))?;
                    select_ascii_first_vocab_ids(&g, self.cfg.n_vocab, n)
                } else {
                    let text = std::fs::read_to_string(s).map_err(|e| format!("{s}: {e}"))?;
                    text.lines()
                        .filter_map(|l| l.split_whitespace().next()?.parse::<u32>().ok())
                        .collect()
                };
                (parsed, false)
            }
        };
        if ids.is_empty() || ids.len() >= self.cfg.n_vocab {
            return Ok(None);
        }
        let rows = self.set_draft_vocab_2slice_quant(
            target_gguf,
            &ids,
            DEFAULT_DYNAMIC_DRAFT_VOCAB,
            head_quant,
        )?;
        if let Some(dh) = &mut self.draft_head {
            dh.auto_widen_enabled = auto_widen;
        }
        Ok(Some(rows))
    }

    /// Enable or disable adaptive high-ID auto-widening on the active `DraftVocabHead`.
    #[inline]
    pub fn set_draft_vocab_auto_widen(&mut self, enabled: bool) {
        if let Some(dh) = &mut self.draft_head {
            dh.auto_widen_enabled = enabled;
        }
    }

    /// Whether the adaptive hot-vocab head has auto-widened to full vocab for the current session.
    #[inline]
    pub fn is_draft_vocab_widened(&self) -> bool {
        self.draft_head
            .as_ref()
            .is_some_and(DraftVocabHead::is_widened_to_full)
    }

    /// Current rolling high-ID token rate (`!in_static(tok)`) tracked by the hot-vocab head.
    #[inline]
    pub fn draft_vocab_high_id_rate(&self) -> f32 {
        self.draft_head
            .as_ref()
            .map_or(0.0, DraftVocabHead::high_id_rate)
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

    /// Active `(static_rows, dynamic_rows)` of the 2-slice hot vocab, or `None` if full vocab
    /// (including when auto-widened to full vocab on high-ID/multilingual sessions).
    pub fn draft_vocab_shape(&self) -> Option<(usize, usize)> {
        self.draft_head
            .as_ref()
            .filter(|dh| !dh.is_widened_to_full())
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
        if pos == 0 {
            self.kv.start = 0;
        } else if self.kv.start > pos {
            self.kv.start = pos;
        }
    }

    pub fn reset(&mut self) {
        self.kv.start = 0;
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
    #[cfg_attr(feature = "npu-prefill", expect(clippy::needless_range_loop))]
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
            let kv_k_ptr = self.kv.k.as_u16_mut_ptr() as usize;
            let kv_vt_ptr = self.kv.vt.as_u16_mut_ptr() as usize;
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

            #[cfg(feature = "npu-prefill")]
            let mut npu_inj_done = false;
            #[cfg(feature = "npu-prefill")]
            if let Some(npu) = self.npu.as_ref().filter(|e| e.can_inject(n)) {
                let kv_dim = cfg.n_head_kv * cfg.head_dim;
                let n_layer = cfg.n_layer;
                let mut all_kv_buf = vec![0.0f32; n * n_layer * 2 * kv_dim];
                let ok = npu
                    .run_fc(
                        &self.scratch.inj_in[..n * in_dim],
                        n,
                        &mut self.scratch.inj_fc[..n * de],
                    )
                    .is_ok();
                if ok {
                    for t in 0..n {
                        rms_norm_mul_slice(
                            &self.scratch.inj_fc[t * de..(t + 1) * de],
                            enc_norm,
                            &mut self.scratch.inj_g[t * de..(t + 1) * de],
                            cfg.rms_eps,
                        );
                        rope_neox_cache_init(
                            chunk_start_pos + t,
                            cfg.head_dim,
                            cfg.rope_freq_base,
                            cfg.n_ctx_train,
                            &mut self.scratch.inj_rope[t * cfg.head_dim..(t + 1) * cfg.head_dim],
                        );
                    }
                    if npu
                        .run_all_kv(&self.scratch.inj_g[..n * de], n, &mut all_kv_buf)
                        .is_ok()
                    {
                        let hd = cfg.head_dim;
                        let n_head_kv = cfg.n_head_kv;
                        let eps = cfg.rms_eps;
                        let row_stride = n_layer * 2 * kv_dim;
                        let all_kv_ptr = all_kv_buf.as_mut_ptr() as usize;
                        let total_items = n_layer * n * n_head_kv;
                        pool.run_job(&|ctx: &mut Ctx| {
                            let tid = ctx.tid;
                            let mut idx = tid;
                            while idx < total_items {
                                let l = idx / (n * n_head_kv);
                                let rem_i = idx % (n * n_head_kv);
                                let t = rem_i / n_head_kv;
                                let kvh = rem_i % n_head_kv;
                                let pos = chunk_start_pos + t;
                                unsafe {
                                    let row_base = (all_kv_ptr as *mut f32).add(t * row_stride);
                                    let k_head = std::slice::from_raw_parts_mut(
                                        row_base.add((2 * l) * kv_dim + kvh * hd),
                                        hd,
                                    );
                                    let rc = std::slice::from_raw_parts(
                                        (inj_rope_ptr as *const f32).add(t * hd),
                                        hd,
                                    );
                                    draft_norm_rope(
                                        k_head,
                                        layers[l].attn_k_norm.as_deref(),
                                        eps,
                                        rc,
                                        true,
                                    );
                                    let k_off = (l * n_head_kv + kvh) * kv_n_ctx * hd + pos * hd;
                                    let k_dst = std::slice::from_raw_parts_mut(
                                        (kv_k_ptr as *mut u16).add(k_off),
                                        hd,
                                    );
                                    f32_to_f16_slice(k_head, k_dst);

                                    let v_head = std::slice::from_raw_parts(
                                        row_base.add((2 * l + 1) * kv_dim + kvh * hd),
                                        hd,
                                    );
                                    let mut tmp16 = [0u16; 256];
                                    f32_to_f16_slice(v_head, &mut tmp16[..hd]);
                                    let v_base = (l * n_head_kv + kvh) * hd * kv_v_stride;
                                    for d in 0..hd {
                                        *(kv_vt_ptr as *mut u16)
                                            .add(v_base + d * kv_v_stride + pos) = tmp16[d];
                                    }
                                }
                                idx += nth;
                            }
                        });
                        npu_inj_done = true;
                    }
                }
            }
            #[cfg(not(feature = "npu-prefill"))]
            let npu_inj_done = false;

            if !npu_inj_done {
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
            }

            off += n;
        }
        if start_pos > self.kv.len {
            // Prompt injection cap skipped earlier prefix positions `[0..start_pos)`.
            self.kv.start = start_pos;
        } else if start_pos < self.kv.start {
            self.kv.start = start_pos;
        }
        self.kv.len = start_pos + count;
    }

    /// Return the last RMS-normalized drafter hidden state vector for draft slot `slot_depth`
    /// (`0` = anchor predicting depth 1), or `None` if unavailable. Zero-copy L1/L2-hot slice.
    #[inline]
    pub fn last_draft_hidden(&self, slot_depth: usize) -> Option<&[f32]> {
        let i_beg = if self.cfg.sample_from_anchor { 0 } else { 1 };
        let k = i_beg + slot_depth;
        let de = self.cfg.n_embd;
        let start = k.checked_mul(de)?;
        let end = start.checked_add(de)?;
        if end <= self.scratch.u_norm.len() {
            Some(&self.scratch.u_norm[start..end])
        } else {
            None
        }
    }

    /// Run ONE single-job fused bidirectional block forward (including lazy flush of `pending_taps`
    /// when `1 <= pending_count <= 8`) + 2-slice `lm_head` + Markov + Confidence head.
    ///
    /// When `conf_thresh <= 0.0`, returns ALL `max_d` `(draft_tokens, confidences)` so callers
    /// (e.g. `SpecCostModel` optimal stopping) can pick the exact optimal prefix `k*`.
    #[expect(clippy::too_many_arguments)]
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
        self.draft_block_impl(
            pool,
            target,
            x_anchor,
            pos,
            max_drafts,
            conf_thresh,
            conf_mode,
            &[],
            None,
            None,
        )
    }

    /// Run ONE single-job fused bidirectional block forward + 2-slice `lm_head` + parallel Top-64
    /// + best-first pairwise tree expansion (`DsparkTreeDraft`, `len <= max_nodes <= MAX_LANES`).
    pub fn draft_block_tree<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        target: &Engine,
        x_anchor: u32,
        pos: usize,
        max_nodes: usize,
        tau_stop: f32,
    ) -> DsparkTreeDraft {
        let max_nodes = max_nodes.clamp(1, MAX_LANES);
        let cand =
            self.draft_block_candidate_tree(pool, target, x_anchor, pos, max_nodes, tau_stop);
        let mut tree = DsparkTreeDraft::root_only(x_anchor);
        let n = cand.len.min(max_nodes);
        tree.len = n;
        for i in 1..n {
            tree.tokens[i] = cand.tokens[i];
            tree.parents[i] = cand.parents[i];
            tree.depth[i] = cand.depth[i];
            tree.raw_survivals[i] = cand.raw_survivals[i];
            tree.survivals[i] = cand.raw_survivals[i].min(tree.survivals[i - 1]);
        }
        tree
    }

    /// Run ONE single-job fused bidirectional block forward + 2-slice `lm_head` + parallel Top-64
    /// + rich best-first candidate tree expansion (`CandidateTree`, up to `TREE_DP_MAX_CAND = 32`
    ///   nodes) ready for exact Sequoia / OPT-Tree 2D Dynamic Programming!
    pub fn draft_block_candidate_tree<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        target: &Engine,
        x_anchor: u32,
        pos: usize,
        max_nodes: usize,
        tau_stop: f32,
    ) -> CandidateTree {
        self.draft_block_candidate_tree_seeded(
            pool,
            target,
            x_anchor,
            pos,
            max_nodes,
            tau_stop,
            &[],
        )
    }

    /// Run ONE single-job fused bidirectional block forward with optional CoPyro prefix slot
    /// seeding (`seed_toks` replaces `[MASK]` in slots `1..=s`) and emit a rich [`CandidateTree`].
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_candidate_tree_seeded<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        target: &Engine,
        x_anchor: u32,
        pos: usize,
        max_nodes: usize,
        tau_stop: f32,
        seed_toks: &[u32],
    ) -> CandidateTree {
        self.draft_block_candidate_tree_seeded_with_episodic(
            pool, target, x_anchor, pos, max_nodes, tau_stop, seed_toks, None,
        )
    }

    /// Variant of [`Self::draft_block_candidate_tree_seeded`] applying optional bounded online
    /// episodic logit boosts (`EpisodicDraftMemory`) inside best-first tree expansion.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_block_candidate_tree_seeded_with_episodic<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        target: &Engine,
        x_anchor: u32,
        pos: usize,
        max_nodes: usize,
        tau_stop: f32,
        seed_toks: &[u32],
        episodic: Option<(&crate::episodic::EpisodicDraftMemory, &[u32])>,
    ) -> CandidateTree {
        let max_nodes = max_nodes.clamp(1, TREE_DP_MAX_CAND);
        let max_d = max_nodes.saturating_sub(1).min(self.cfg.max_draft_tokens());
        let mut cand = CandidateTree::root_only(x_anchor);
        if max_d == 0 {
            return cand;
        }
        let _ = self.draft_block_impl(
            pool,
            target,
            x_anchor,
            pos,
            max_d,
            0.0,
            ConfMode::PerToken,
            seed_toks,
            Some((&mut cand, max_nodes, tau_stop)),
            episodic,
        );
        cand
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_block_impl<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        target: &Engine,
        x_anchor: u32,
        pos: usize,
        max_drafts: usize,
        conf_thresh: f32,
        conf_mode: ConfMode,
        seed_toks: &[u32],
        tree_req: Option<(&mut CandidateTree, usize, f32)>,
        episodic: Option<(&crate::episodic::EpisodicDraftMemory, &[u32])>,
    ) -> (Vec<u32>, Vec<f32>) {
        let max_d = max_drafts.min(self.cfg.max_draft_tokens());
        if max_d == 0 {
            return (Vec::new(), Vec::new());
        }
        debug_assert!(self.kv_len() <= pos);

        // If a long SAM streak accumulated > 8 pending tokens, flush the bulk first.
        if self.pending_count > MAX_LANES {
            self.flush_pending(pool);
        }

        let n_pend = self.pending_count;
        let pend_start_pos = self.kv.len;
        let kv_end_after_pend = pend_start_pos + n_pend;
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

        // Determine active lm_head configuration (adaptive 2-slice Q4_K_8x8 vs full target
        // output.weight; automatically falls back to full when auto-widened on high-ID sessions).
        let (n_rows, has_draft_head, n_static, n_dyn) = match self
            .draft_head
            .as_ref()
            .filter(|dh| !dh.is_widened_to_full())
        {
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
        let use_top64 = self.markov_mode == MarkovMode::Top64 || tree_req.is_some();
        let (tree_out_ptr, tree_max_nodes, tree_tau_stop) = match tree_req {
            Some((t, mn, ts)) => ((t as *mut CandidateTree) as usize, mn, ts),
            None => (0usize, 0usize, 0.0f32),
        };
        let embd_ref = *target.weights().get(target.plan.embd);
        let full_lm_head = *target.weights().get(target.plan.output);
        let mut seed_arr = [0u32; MAX_LANES];
        let n_seed = seed_toks
            .len()
            .min(n_blk.saturating_sub(1))
            .min(COPYRO_MAX_SEED_SLOTS)
            .min(MAX_LANES);
        seed_arr[..n_seed].copy_from_slice(&seed_toks[..n_seed]);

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
            let draft_head = self
                .draft_head
                .as_ref()
                .filter(|dh| !dh.is_widened_to_full());
            #[cfg(feature = "npu-prefill")]
            let npu = self.npu.as_ref().filter(|e| e.is_active());
            #[cfg(feature = "npu-prefill")]
            let npu_step_ok = std::sync::atomic::AtomicBool::new(false);
            #[cfg(feature = "npu-prefill")]
            let npu_live = std::sync::atomic::AtomicBool::new(npu.is_some());

            let kv_k_ptr = self.kv.k.as_u16_mut_ptr() as usize;
            let kv_vt_ptr = self.kv.vt.as_u16_mut_ptr() as usize;
            let kv_n_ctx = self.kv.n_ctx;
            let kv_v_stride = self.kv.v_stride;
            let kv_start = self.kv.start.min(kv_end_after_pend);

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
                // Phase 1: Parallel embed [x_anchor, copyro_seeds..., mask, ...] + RoPE + zero pad
                // ---------------------------------------------------------------
                let mut b = tid;
                while b < n_blk {
                    let tok = if b == 0 {
                        x_anchor
                    } else if b <= n_seed {
                        seed_arr[b - 1]
                    } else {
                        cfg.mask_token_id
                    };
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
                    // 2a+2b. Fused Pre-attention RMSNorm + Q/K/V activation quantize on each
                    // thread's exact row groups (eliminates 1 barrier per layer = -5 barriers;
                    // 100% bit-exact, L1-hot norm -> quantize!).
                    let q_act = layer.attn_q.act_type();
                    let qkv_same_act =
                        q_act == layer.attn_k.act_type() && q_act == layer.attn_v.act_type();
                    #[cfg(feature = "npu-prefill")]
                    let try_npu_qkv = npu_live.load(std::sync::atomic::Ordering::Acquire);
                    #[cfg(not(feature = "npu-prefill"))]
                    let try_npu_qkv = false;
                    unsafe {
                        rms_norm_and_quantize_in_job(
                            tid,
                            nth,
                            h_ptr as *mut f32,
                            std::ptr::null(),
                            &layer.attn_norm,
                            norm_ptr as *mut f32,
                            eps,
                            de,
                            n_blk,
                            if try_npu_qkv { None } else { q_act },
                            m4,
                            rem,
                            act4_ptr as *mut u8,
                            act1_ptr as *mut u8,
                        );
                    }
                    ctx.barrier();

                    #[cfg(feature = "npu-prefill")]
                    let qkv_npu_done = if try_npu_qkv {
                        if tid == 0 {
                            let ok = unsafe {
                                npu.unwrap()
                                    .run_qkv(
                                        l,
                                        std::slice::from_raw_parts(
                                            norm_ptr as *const f32,
                                            n_blk * de,
                                        ),
                                        n_blk,
                                        std::slice::from_raw_parts_mut(
                                            q_ptr as *mut f32,
                                            n_blk * q_dim,
                                        ),
                                        std::slice::from_raw_parts_mut(
                                            k_blk_ptr as *mut f32,
                                            n_blk * kv_dim,
                                        ),
                                        std::slice::from_raw_parts_mut(
                                            v_blk_ptr as *mut f32,
                                            n_blk * kv_dim,
                                        ),
                                    )
                                    .is_ok()
                            };
                            npu_step_ok.store(ok, std::sync::atomic::Ordering::Release);
                            npu_live.store(
                                npu.unwrap().is_active(),
                                std::sync::atomic::Ordering::Release,
                            );
                        }
                        ctx.barrier();
                        let done = npu_step_ok.load(std::sync::atomic::Ordering::Acquire);
                        if !done {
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
                        }
                        done
                    } else {
                        false
                    };
                    #[cfg(not(feature = "npu-prefill"))]
                    let qkv_npu_done = false;

                    if !qkv_npu_done && qkv_same_act {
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
                    } else if !qkv_npu_done {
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
                        }
                        ctx.barrier();
                        if layer.attn_k.act_type() == layer.attn_v.act_type() {
                            // Mixed-precision common case (`Q` in Q4_K / `K,V` both in Q8_0):
                            // quantize `norm` ONCE for both K and V (-1 quantize, -2 barriers/layer).
                            unsafe {
                                quantize_input_in_job(
                                    tid,
                                    nth,
                                    layer.attn_k.act_type(),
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
                                draft_norm_rope(qh, layer.attn_q_norm.as_deref(), eps, rc, true);
                            } else {
                                let kvh = rem_h - cfg.n_head;
                                let kh = std::slice::from_raw_parts_mut(
                                    (k_blk_ptr as *mut f32).add(b * kv_dim + kvh * hd),
                                    hd,
                                );
                                draft_norm_rope(kh, layer.attn_k_norm.as_deref(), eps, rc, true);
                            }
                        }
                        idx += nth;
                    }
                    ctx.barrier();

                    // 2d. Parallel Bidirectional Attention with zero-alloc per-thread scratch.
                    // Read strictly valid materialized KV `[kv_start..kv_end_after_pend)` (NEVER
                    // `pos`! On Block-2 chaining `pos = p + 7 > kv_end_after_pend = p`, so passing
                    // `pos` would attend over 7 unwritten/stale KV slots).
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
                            kv_start,
                            kv_end_after_pend,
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
                    #[cfg(feature = "npu-prefill")]
                    let attn_out_npu_done = if npu_live.load(std::sync::atomic::Ordering::Acquire) {
                        if tid == 0 {
                            let ok = unsafe {
                                npu.unwrap()
                                    .run_attn_out(
                                        l,
                                        std::slice::from_raw_parts(
                                            attn_out_ptr as *const f32,
                                            n_blk * q_dim,
                                        ),
                                        n_blk,
                                        std::slice::from_raw_parts_mut(
                                            proj_out_ptr as *mut f32,
                                            n_blk * de,
                                        ),
                                    )
                                    .is_ok()
                            };
                            npu_step_ok.store(ok, std::sync::atomic::Ordering::Release);
                            npu_live.store(
                                npu.unwrap().is_active(),
                                std::sync::atomic::Ordering::Release,
                            );
                        }
                        ctx.barrier();
                        npu_step_ok.load(std::sync::atomic::Ordering::Acquire)
                    } else {
                        false
                    };
                    #[cfg(not(feature = "npu-prefill"))]
                    let attn_out_npu_done = false;
                    if !attn_out_npu_done {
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
                    }

                    // 2f+2g. Fused Residual Add (`h += proj_out`) + Pre-FFN RMSNorm + Gate/Up
                    // activation quantize on each thread's exact row groups (eliminates 1 barrier
                    // per layer = -5 barriers; 100% bit-exact!).
                    let g_act = layer.ffn_gate.act_type();
                    let gu_same_act = g_act == layer.ffn_up.act_type();
                    #[cfg(feature = "npu-prefill")]
                    let try_npu_ffn = npu_live.load(std::sync::atomic::Ordering::Acquire);
                    #[cfg(not(feature = "npu-prefill"))]
                    let try_npu_ffn = false;
                    unsafe {
                        rms_norm_and_quantize_in_job(
                            tid,
                            nth,
                            h_ptr as *mut f32,
                            proj_out_ptr as *const f32,
                            &layer.ffn_norm,
                            norm_ptr as *mut f32,
                            eps,
                            de,
                            n_blk,
                            if try_npu_ffn { None } else { g_act },
                            m4,
                            rem,
                            act4_ptr as *mut u8,
                            act1_ptr as *mut u8,
                        );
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

                    #[cfg(feature = "npu-prefill")]
                    let ffn_npu_done = if try_npu_ffn {
                        if tid == 0 {
                            let ok = unsafe {
                                npu.unwrap()
                                    .run_ffn(
                                        l,
                                        std::slice::from_raw_parts(
                                            norm_ptr as *const f32,
                                            n_blk * de,
                                        ),
                                        n_blk,
                                        std::slice::from_raw_parts_mut(
                                            proj_out_ptr as *mut f32,
                                            n_blk * de,
                                        ),
                                    )
                                    .is_ok()
                            };
                            npu_step_ok.store(ok, std::sync::atomic::Ordering::Release);
                            npu_live.store(
                                npu.unwrap().is_active(),
                                std::sync::atomic::Ordering::Release,
                            );
                        }
                        ctx.barrier();
                        let done = npu_step_ok.load(std::sync::atomic::Ordering::Acquire);
                        if done {
                            let mut b = tid;
                            while b < n_blk {
                                unsafe {
                                    let hp = (h_ptr as *mut f32).add(b * de);
                                    let pp = (proj_out_ptr as *const f32).add(b * de);
                                    for i in 0..de {
                                        *hp.add(i) += *pp.add(i);
                                    }
                                }
                                b += nth;
                            }
                            ctx.barrier();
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
                        }
                        done
                    } else {
                        false
                    };
                    #[cfg(not(feature = "npu-prefill"))]
                    let ffn_npu_done = false;

                    if !ffn_npu_done {
                        let (g_range, u_range) = if gu_same_act {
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
                    } // !ffn_npu_done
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
                // Phase 3: Fused output_norm + lm_head quantize (-1 barrier) + Top-64 scan
                // ---------------------------------------------------------------
                let lm_act = if has_draft_head {
                    Some(QType::Q4K.act())
                } else {
                    match full_lm_head.layout {
                        Layout::Packed(ty) => Some(ty.act()),
                        Layout::F32 => None,
                        Layout::Raw(_) => panic!("unexpected Raw layout for lm_head"),
                    }
                };
                let is_q2k_head = draft_head.is_some_and(|dh| dh.head_quant == DraftHeadQuant::Q2K);
                let (lm_m4, lm_rem) = if is_q2k_head { (0, n_blk) } else { (m4, rem) };
                unsafe {
                    rms_norm_and_quantize_in_job(
                        tid,
                        nth,
                        h_ptr as *mut f32,
                        std::ptr::null(),
                        output_norm,
                        u_norm_ptr as *mut f32,
                        eps,
                        de,
                        n_blk,
                        lm_act,
                        lm_m4,
                        lm_rem,
                        act4_ptr as *mut u8,
                        act1_ptr as *mut u8,
                    );
                }
                ctx.barrier();

                let (s0, s1, d0, d1) = if let Some(dh) = draft_head {
                    let (sr0, sr1) = if dh.head_quant == DraftHeadQuant::Q2K {
                        unsafe {
                            matmul_q2k_q8k_in_job(
                                tid,
                                nth,
                                dh.static_w.as_ptr(),
                                de,
                                n_static,
                                act1_ptr as *const u8,
                                logits_ptr as *mut f32,
                                n_rows,
                                0,
                                n_blk,
                            )
                        }
                    } else {
                        unsafe {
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
                        }
                    };
                    let (dr0, dr1) = if n_dyn > 0 {
                        if dh.head_quant == DraftHeadQuant::Q2K {
                            unsafe {
                                matmul_q2k_q8k_in_job(
                                    tid,
                                    nth,
                                    dh.dyn_w.as_ptr(),
                                    de,
                                    n_dyn,
                                    act1_ptr as *const u8,
                                    logits_ptr as *mut f32,
                                    n_rows,
                                    n_static,
                                    n_blk,
                                )
                            }
                        } else {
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

                    // Phase 4: Thread 0 runs best-first Tree-DSpark OR linear Top-64 NEON Markov!
                    if tid == 0 {
                        let rank = cfg.markov_rank;
                        // SAFETY: tid 0 exclusively owns `w1_f32`, `out_drafts`, `out_confs`, `out_len`, `tree_out_ptr`.
                        unsafe {
                            let w1_f32 =
                                std::slice::from_raw_parts_mut(w1_f32_ptr as *mut f32, rank);
                            if tree_out_ptr != 0 {
                                let top64_glob = std::slice::from_raw_parts(
                                    top64_glob_ptr as *const (u32, f32),
                                    n_blk * MARKOV_TOP_K,
                                );
                                let top64_cnts = std::slice::from_raw_parts(
                                    top64_cnt_ptr as *const usize,
                                    n_blk,
                                );
                                let u_norm_sl = std::slice::from_raw_parts(
                                    u_norm_ptr as *const f32,
                                    n_blk * de,
                                );
                                let (cand, evals) = dspark_select_candidate_tree(
                                    x_anchor,
                                    tree_max_nodes,
                                    i_beg,
                                    n_blk - i_beg,
                                    de,
                                    rank,
                                    top64_glob,
                                    top64_cnts,
                                    u_norm_sl,
                                    markov_w1,
                                    markov_w2,
                                    draft_head,
                                    conf_proj_w,
                                    conf_proj_b,
                                    tree_tau_stop,
                                    w1_f32,
                                    episodic,
                                );
                                *(out_len_ptr as *mut usize) = cand.len.saturating_sub(1);
                                *(tree_out_ptr as *mut CandidateTree) = cand;
                                *(top64_evals_ptr as *mut u64) = evals;
                                if let Some(t4) = t_p4 {
                                    *(prof_ptr as *mut u64).add(5) =
                                        t4.elapsed().as_micros() as u64;
                                }
                            } else {
                                let mut prev = x_anchor;
                                let mut survival = 1.0f32;
                                let mut len = 0usize;
                                let mut evals = 0u64;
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
                                    *(prof_ptr as *mut u64).add(5) =
                                        t4.elapsed().as_micros() as u64;
                                }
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
            if tree_out_ptr != 0 {
                return (Vec::new(), Vec::new());
            }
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
            let active_dh = self
                .draft_head
                .as_ref()
                .filter(|dh| !dh.is_widened_to_full());
            let (best_row, evals) = match active_dh {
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

            let tok = match active_dh {
                Some(dh) => dh.row_to_token(best_row),
                None => best_row as u32,
            };
            drafts.push(tok);
            prev = tok;
        }

        (drafts, confs)
    }
}

/// Lossless speculative draft tree for DSpark (`len <= MAX_LANES = 8`).
///
/// Node `0` is always the anchor token (`parents[0] = -1, depth[0] = 0, survivals[0] = 1.0`).
/// Nodes `1..len` are strictly topological (`parents[i] < i`) with strictly non-increasing
/// survival probabilities (`survivals[0] >= survivals[1] >= ... >= survivals[len - 1]`).
#[derive(Clone, Debug)]
pub struct DsparkTreeDraft {
    pub tokens: [u32; MAX_LANES],
    pub parents: [i32; MAX_LANES],
    pub depth: [u8; MAX_LANES],
    /// Monotonically non-increasing priority survivals (for mid-verify lane dropping).
    pub survivals: [f32; MAX_LANES],
    /// Exact un-bonused joint acceptance probabilities `prod_{e on root->node} p(e)` for
    /// `SpecCostModel` expected-token tree pruning.
    pub raw_survivals: [f32; MAX_LANES],
    pub len: usize,
}

impl Default for DsparkTreeDraft {
    fn default() -> Self {
        Self {
            tokens: [0; MAX_LANES],
            parents: [-1; MAX_LANES],
            depth: [0; MAX_LANES],
            survivals: [0.0; MAX_LANES],
            raw_survivals: [0.0; MAX_LANES],
            len: 0,
        }
    }
}

/// Linear copies include an anchor. Reserve the last active prediction for
/// the bonus and stop at the first divergence, even in relaxed modes.
pub fn exact_copy_prefix(block: &[u32], winners: &[u32]) -> usize {
    block
        .iter()
        .skip(1)
        .zip(winners)
        .take(winners.len().saturating_sub(1))
        .take_while(|(a, b)| a == b)
        .count()
}

impl DsparkTreeDraft {
    /// Both drivers walk only live rows. In strict mode follow the exact
    /// target winner, emitting one correction or bonus outside committed KV.
    pub(crate) fn walk_verified(
        &self,
        eng: &Engine,
        g: &[u32],
        path: &mut [usize; MAX_LANES],
        out: &mut Vec<u32>,
    ) -> usize {
        self.walk_path(g, path, out, (eng.relax_delta() > 0.0).then_some(eng))
    }

    // History-only trees pass None. Never let a near match displace an
    // exact sibling, even when the near match appears first in lane order.
    fn walk_path(
        &self,
        g: &[u32],
        path: &mut [usize; MAX_LANES],
        out: &mut Vec<u32>,
        relax: Option<&Engine>,
    ) -> usize {
        let active = g.len();
        debug_assert!((1..=self.len).contains(&active));
        let mut commit_m = 1usize;
        path[0] = 0;
        let mut cur = 0usize;
        loop {
            let pred_id = g[cur];
            let children = || ((cur + 1)..active).filter(|&ln| self.parents[ln] == cur as i32);
            let next_lane = children()
                .find(|&ln| self.tokens[ln] == pred_id)
                .or_else(|| {
                    let eng = relax?;
                    let (_, pred_val) = eng.gather_argmax_val(cur);
                    let mut best = f32::NEG_INFINITY;
                    let mut lane = None;
                    for ln in children() {
                        if let Some(val) =
                            eng.accepts_child(cur, ln, self.tokens[ln], pred_id, pred_val)
                        {
                            if val > best {
                                best = val;
                                lane = Some(ln);
                            }
                        }
                    }
                    lane
                });
            match next_lane {
                Some(ln) => {
                    out.push(self.tokens[ln]);
                    path[commit_m] = ln;
                    commit_m += 1;
                    cur = ln;
                }
                None => {
                    out.push(pred_id);
                    break;
                }
            }
        }
        commit_m
    }

    #[inline]
    pub fn root_only(x_anchor: u32) -> Self {
        let mut out = Self::default();
        out.tokens[0] = x_anchor;
        out.parents[0] = -1;
        out.depth[0] = 0;
        out.survivals[0] = 1.0;
        out.raw_survivals[0] = 1.0;
        out.len = 1;
        out
    }
}

/// Lossless best-first pairwise tree expansion over DSpark's already-computed Top-64 base logits
/// + NEON `dot_bf16_bf16(w2, w1)` Markov transition scores + `conf_proj` confidence head
///   (zero heap allocations):
/// - Root `0 = (x_anchor, parent = -1, depth = 0, S = 1.0)`.
/// - Expands top-4 children of root and top-3 children of subsequent popped nodes, incorporating
///   `SIBLING_COST_BONUS = 1.15` for siblings while strictly preserving `prio(child) <= prio(parent)`
///   and non-increasing `survivals[0] >= survivals[1] >= ... >= survivals[len - 1]`.
/// - Guarantees strictly topological order (`parents[i] < i`) and deduplicates under each parent.
#[allow(clippy::too_many_arguments)]
#[expect(clippy::needless_range_loop)]
fn dspark_select_candidate_tree(
    x_anchor: u32,
    max_nodes: usize,
    i_beg: usize,
    n_draft: usize,
    de: usize,
    rank: usize,
    top64_glob: &[(u32, f32)],
    top64_cnts: &[usize],
    u_norm: &[f32],
    markov_w1: &[u16],
    markov_w2: &[u16],
    draft_head: Option<&DraftVocabHead>,
    conf_proj_w: Option<&[f32]>,
    conf_proj_b: f32,
    tau_stop: f32,
    w1_f32: &mut [f32],
    episodic: Option<(&crate::episodic::EpisodicDraftMemory, &[u32])>,
) -> (CandidateTree, u64) {
    const ROOT_BRANCH_K: usize = 4;
    const CHILD_BRANCH_K: usize = 3;
    // Siblings share parent context & MoE experts; kept strictly internal to frontier ordering!
    const SIBLING_COST_BONUS: f32 = 1.15;
    const FRONTIER_CAP: usize = 64;

    #[derive(Clone, Copy)]
    struct FrontierNode {
        tok: u32,
        parent: i32,
        depth: u8,
        raw_s: f32,
        prio: f32,
    }

    let max_nodes = max_nodes.clamp(1, TREE_DP_MAX_CAND);
    let mut out = CandidateTree::root_only(x_anchor);
    if max_nodes <= 1 || n_draft == 0 {
        return (out, 0);
    }

    let mut frontier = [FrontierNode {
        tok: 0,
        parent: -1,
        depth: 0,
        raw_s: 0.0,
        prio: 0.0,
    }; FRONTIER_CAP];
    let mut f_len = 0usize;
    let mut evals = 0u64;
    let mut scores = [f32::NEG_INFINITY; MARKOV_TOP_K];
    let mut probs = [0.0f32; MARKOV_TOP_K];

    let mut expand = |parent_idx: usize,
                      parent_tok: u32,
                      slot_depth: usize,
                      parent_raw_s: f32,
                      parent_prio: f32,
                      branch_k: usize,
                      out_tokens: &[u32],
                      out_parents: &[i32],
                      frontier: &mut [FrontierNode; FRONTIER_CAP],
                      f_len: &mut usize,
                      evals: &mut u64| {
        if slot_depth >= n_draft {
            return;
        }
        let k = i_beg + slot_depth;
        if k >= top64_cnts.len() {
            return;
        }
        let cnt = top64_cnts[k].min(MARKOV_TOP_K);
        if cnt == 0 {
            return;
        }
        let w1_off = (parent_tok as usize) * rank;
        if w1_off + rank > markov_w1.len() {
            return;
        }
        let w1_bf16 = &markov_w1[w1_off..w1_off + rank];

        let conf = if let Some(cw) = conf_proj_w {
            for r in 0..rank {
                w1_f32[r] = bf16_to_f32_scalar(w1_bf16[r]);
            }
            let uk = &u_norm[k * de..(k + 1) * de];
            let z = dot_f32_slice(&cw[..de], uk)
                + dot_f32_slice(&cw[de..de + rank], &w1_f32[..rank])
                + conf_proj_b;
            (1.0 / (1.0 + (-z).exp())).clamp(0.0, 1.0)
        } else {
            1.0
        };

        let (ep_boosts, ep_n) = match episodic {
            Some((ep, hist)) if ep.is_enabled() => {
                let (p3, p2, p1) = crate::episodic::candidate_node_context(
                    out_tokens,
                    out_parents,
                    hist,
                    parent_idx,
                );
                ep.lookup_logit_boosts(p3, p2, p1)
            }
            _ => ([crate::episodic::EpisodicLogitBoost::default(); 2], 0),
        };

        let cands = &top64_glob[k * MARKOV_TOP_K..k * MARKOV_TOP_K + cnt];
        let mut mx = f32::NEG_INFINITY;
        for (j, &(r_u32, base_lv)) in cands.iter().enumerate() {
            let r = r_u32 as usize;
            let w2_row = match draft_head {
                Some(dh) => dh.row_w2(r),
                None => &markov_w2[r * rank..(r + 1) * rank],
            };
            let mut sc = base_lv + dot_bf16_bf16(w2_row, w1_bf16);
            if ep_n > 0 {
                let tok = match draft_head {
                    Some(dh) => dh.row_to_token(r),
                    None => r as u32,
                };
                for eb in &ep_boosts[..ep_n] {
                    if eb.token == tok {
                        sc += eb.delta;
                        break;
                    }
                }
            }
            scores[j] = sc;
            if sc > mx {
                mx = sc;
            }
        }
        *evals += cnt as u64;

        let mut sum_exp = 0.0f32;
        for j in 0..cnt {
            let e = (scores[j] - mx).exp();
            probs[j] = e;
            sum_exp += e;
        }
        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            return;
        }
        let inv_sum = 1.0f32 / sum_exp;
        for j in 0..cnt {
            probs[j] = (probs[j] * inv_sum * conf).clamp(0.0, 1.0);
        }

        // Select top-`branch_k` distinct candidate tokens in descending probability order.
        let take = branch_k.min(cnt);
        let mut used_mask = 0u64;
        let mut pushed_toks = [0u32; 4];
        let mut n_pushed = 0usize;
        for _ in 0..take {
            let mut best_j = usize::MAX;
            let mut best_p = f32::NEG_INFINITY;
            for j in 0..cnt {
                if (used_mask & (1u64 << j)) != 0 {
                    continue;
                }
                let p = probs[j];
                if p > best_p {
                    best_p = p;
                    best_j = j;
                }
            }
            if best_j == usize::MAX {
                break;
            }
            used_mask |= 1u64 << best_j;
            let row = cands[best_j].0 as usize;
            let tok = match draft_head {
                Some(dh) => dh.row_to_token(row),
                None => row as u32,
            };
            if pushed_toks[..n_pushed].contains(&tok) {
                continue;
            }
            let raw_s = (parent_raw_s * best_p).clamp(0.0, parent_raw_s);
            let bonus = if n_pushed == 0 {
                1.0f32
            } else {
                SIBLING_COST_BONUS
            };
            let prio = (raw_s * bonus).min(parent_prio);
            if *f_len < FRONTIER_CAP {
                frontier[*f_len] = FrontierNode {
                    tok,
                    parent: parent_idx as i32,
                    depth: (slot_depth + 1) as u8,
                    raw_s,
                    prio,
                };
                *f_len += 1;
            }
            if n_pushed < pushed_toks.len() {
                pushed_toks[n_pushed] = tok;
            }
            n_pushed += 1;
        }
    };

    // Expand root 0 -> top-4 depth-1 children.
    expand(
        0,
        x_anchor,
        0,
        1.0,
        1.0,
        ROOT_BRANCH_K,
        &out.tokens[..out.len],
        &out.parents[..out.len],
        &mut frontier,
        &mut f_len,
        &mut evals,
    );

    while out.len < max_nodes && f_len > 0 {
        let mut best_i = 0usize;
        for i in 1..f_len {
            let a = frontier[i];
            let b = frontier[best_i];
            let better = if a.prio != b.prio {
                a.prio > b.prio
            } else if a.depth != b.depth {
                a.depth < b.depth
            } else if a.parent != b.parent {
                a.parent < b.parent
            } else {
                a.tok < b.tok
            };
            if better {
                best_i = i;
            }
        }
        let v = frontier[best_i];
        f_len -= 1;
        frontier[best_i] = frontier[f_len];

        if out.len > 1 && v.prio < tau_stop {
            break;
        }
        // Deduplicate under the same parent.
        if (1..out.len).any(|j| out.parents[j] == v.parent && out.tokens[j] == v.tok) {
            continue;
        }
        let idx = out.len;
        out.tokens[idx] = v.tok;
        out.parents[idx] = v.parent;
        out.depth[idx] = v.depth;
        out.raw_survivals[idx] = v.raw_s;
        out.len = idx + 1;

        if out.len < max_nodes && (v.depth as usize) < n_draft {
            expand(
                idx,
                v.tok,
                v.depth as usize,
                v.raw_s,
                v.prio,
                CHILD_BRANCH_K,
                &out.tokens[..out.len],
                &out.parents[..out.len],
                &mut frontier,
                &mut f_len,
                &mut evals,
            );
        }
    }
    (out, evals)
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn dspark_select_tree(
    x_anchor: u32,
    max_nodes: usize,
    i_beg: usize,
    n_draft: usize,
    de: usize,
    rank: usize,
    top64_glob: &[(u32, f32)],
    top64_cnts: &[usize],
    u_norm: &[f32],
    markov_w1: &[u16],
    markov_w2: &[u16],
    draft_head: Option<&DraftVocabHead>,
    conf_proj_w: Option<&[f32]>,
    conf_proj_b: f32,
    tau_stop: f32,
    w1_f32: &mut [f32],
) -> (DsparkTreeDraft, u64) {
    let max_nodes = max_nodes.clamp(1, MAX_LANES);
    let (cand, evals) = dspark_select_candidate_tree(
        x_anchor,
        max_nodes,
        i_beg,
        n_draft,
        de,
        rank,
        top64_glob,
        top64_cnts,
        u_norm,
        markov_w1,
        markov_w2,
        draft_head,
        conf_proj_w,
        conf_proj_b,
        tau_stop,
        w1_f32,
        None,
    );
    let mut out = DsparkTreeDraft::root_only(x_anchor);
    let n = cand.len.min(max_nodes);
    out.len = n;
    for i in 1..n {
        out.tokens[i] = cand.tokens[i];
        out.parents[i] = cand.parents[i];
        out.depth[i] = cand.depth[i];
        out.raw_survivals[i] = cand.raw_survivals[i];
        out.survivals[i] = cand.raw_survivals[i].min(out.survivals[i - 1]);
    }
    (out, evals)
}

/// Exact Cauchy-Schwarz branch-and-bound over a 2-slice `DraftVocabHead` (debug mode).
#[expect(clippy::needless_range_loop)]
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
#[expect(clippy::needless_range_loop)]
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
#[expect(clippy::needless_range_loop)]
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
#[expect(clippy::needless_range_loop)]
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
#[expect(clippy::needless_range_loop)]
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

/// Minimum Block-1 depth-7 survival (`S_7`) required for EcoSpec conditional 2-block chaining
/// (`T = 9..12`) on wide MoE models (e.g. Qwen4 256E/top-8).
pub const ECOSPEC_2BLOCK_MIN_S7: f32 = 0.65;

/// Maximum verify batch size (`T = 12`, i.e. 11 drafts) unlocked by EcoSpec auto 2-block chaining
/// when `S_7 >= ECOSPEC_2BLOCK_MIN_S7` and observed expert overlap justifies the wider batch.
pub const ECOSPEC_2BLOCK_MAX_VERIFY: usize = 12;

/// Upper bound on observed `chain_novel_ratio` (observed novel experts vs i.i.d. coupon-collector)
/// below which MoE expert sharing is strong enough to justify EcoSpec conditional 2-block chaining.
pub const ECOSPEC_MAX_CHAIN_NOVEL_RATIO: f64 = 0.90;

/// Online throughput cost model for optimal draft-length stopping:
/// Online concave MoE expert-union speculative verify cost model & exact Sequoia/OPT-Tree 2D DP:
///
/// Models verify latency for batch size `M in 1..=16` with `s` sibling branches as:
///   `V_concave(M, s) = V_fixed + c_exp * U_cal(M, s) + c_tok * (M - 1)`
/// where `U_cal(M, s)` is the online-calibrated expected distinct routed expert union per MoE
/// layer (combining analytical `U_{E,K}((M - s) + sibling_alpha * s)` with online EWMA of actual
/// observed `unique_experts_per_layer` distinguishing high-overlap copy/syntax chains vs
/// novel-token prose branches). For dense models (`E == 0`, e.g. Nanbeige4.3-3B), `c_exp = 0`.
#[derive(Clone, Debug)]
pub struct SpecCostModel {
    /// EWMA neural draft time (ms).
    pub draft_ms: f64,
    draft_obs: u32,
    /// Per-batch-size (`M = 1..=SPEC_TREE_MAX_VERIFY`) EWMA chain-equivalent verify time (ms).
    verify_ms: [f64; SPEC_TREE_MAX_VERIFY + 1],
    verify_obs: [u32; SPEC_TREE_MAX_VERIFY + 1],
    /// Direct linear-chain (`n_siblings == 0`) observation counts per verify width `M`.
    chain_obs: [u32; SPEC_TREE_MAX_VERIFY + 1],
    /// MoE geometry (`n_expert == 0` for dense targets).
    n_expert: usize,
    n_expert_used: usize,
    /// Average DRAM footprint (bytes) of one routed expert (`gate + up + down`, `0` if unknown).
    expert_bytes: usize,
    /// Per-width online EWMA of actual observed unique active experts per MoE layer.
    unique_experts_ewma: [f64; SPEC_TREE_MAX_VERIFY + 1],
    unique_experts_obs: [u32; SPEC_TREE_MAX_VERIFY + 1],
    /// Online EWMA ratio `(U_obs - K) / (U_iid - K)` for depth continuations (`s == 0`):
    /// `< 1.0` = high-overlap copy/syntax chain; `>= 1.0` = novel-token prose dispersion.
    chain_novel_ratio: f64,
    /// Online EWMA ratio `(U_obs - K) / (U_iid - K)` for branching verify trees (`s > 0`).
    branch_novel_ratio: f64,
    /// Total count of `observe_unique_experts` updates in the current session.
    novel_ratio_obs: u32,
    /// Online-calibrated concave verify model parameters `(V_fixed, c_exp, c_tok, sibling_alpha)`.
    v_fixed: f64,
    c_exp: f64,
    c_tok: f64,
    sibling_alpha: f64,
    /// Cold-start priors kept for single-observation scaling & damped 3x3 refit.
    prior_v_fixed: f64,
    prior_c_exp: f64,
    prior_c_tok: f64,
    /// Online confidence calibration (`cal_acc / cal_pred`) — strict mode.
    cal_pred_sum: f64,
    cal_acc_sum: f64,
    /// Per-slot fallback empirical conditional acceptance when `conf_proj` is absent — strict mode.
    slot_succ: [f64; SPEC_TREE_MAX_VERIFY],
    slot_tries: [f64; SPEC_TREE_MAX_VERIFY],
    /// Separate online confidence calibration for near-lossless `:fast` mode so relaxed acceptance
    /// never distorts strict tree sizing.
    cal_pred_sum_fast: f64,
    cal_acc_sum_fast: f64,
    slot_succ_fast: [f64; SPEC_TREE_MAX_VERIFY],
    slot_tries_fast: [f64; SPEC_TREE_MAX_VERIFY],
}

/// Fixed-capacity stack candidate tree (`<= TREE_DP_MAX_CAND = 32` nodes, zero heap allocations)
/// fed into exact 2D Tree-DP ([`SpecCostModel::select_optimal_subtree_2d`]).
///
/// Node `0` is the anchor (`parents[0] = -1, depth[0] = 0, raw_survivals[0] = 1.0`).
/// Nodes `1..len` are strictly topological (`0 <= parents[i] < i`) with exact un-bonused joint
/// survival probabilities `raw_survivals[i] = prod_{e on root->i} p(e)`.
#[derive(Clone, Copy, Debug)]
pub struct CandidateTree {
    pub tokens: [u32; TREE_DP_MAX_CAND],
    pub parents: [i32; TREE_DP_MAX_CAND],
    pub depth: [u8; TREE_DP_MAX_CAND],
    pub raw_survivals: [f32; TREE_DP_MAX_CAND],
    pub len: usize,
    /// Node index where Block-2 chained nodes begin (`TREE_DP_MAX_CAND` when no Block-2 nodes
    /// are present). Used by `select_optimal_subtree_2d` to charge `extra_draft_ms` ONLY to
    /// subtrees that actually include Block-2 nodes.
    pub block2_start: usize,
}

impl Default for CandidateTree {
    fn default() -> Self {
        Self {
            tokens: [0; TREE_DP_MAX_CAND],
            parents: [-1; TREE_DP_MAX_CAND],
            depth: [0; TREE_DP_MAX_CAND],
            raw_survivals: [0.0; TREE_DP_MAX_CAND],
            len: 0,
            block2_start: TREE_DP_MAX_CAND,
        }
    }
}

impl CandidateTree {
    #[inline]
    pub fn root_only(x_anchor: u32) -> Self {
        let mut out = Self::default();
        out.tokens[0] = x_anchor;
        out.parents[0] = -1;
        out.depth[0] = 0;
        out.raw_survivals[0] = 1.0;
        out.len = 1;
        out
    }

    /// Push one child node (returns its index if capacity allows and parent is valid).
    #[inline]
    pub fn push(&mut self, parent: usize, tok: u32, raw_survival: f32) -> Option<usize> {
        if self.len == 0 || self.len >= TREE_DP_MAX_CAND || parent >= self.len {
            return None;
        }
        // Deduplicate under the same parent.
        if (1..self.len).any(|i| self.parents[i] == parent as i32 && self.tokens[i] == tok) {
            return None;
        }
        let idx = self.len;
        self.tokens[idx] = tok;
        self.parents[idx] = parent as i32;
        self.depth[idx] = self.depth[parent].saturating_add(1);
        self.raw_survivals[idx] = raw_survival.clamp(0.0, self.raw_survivals[parent]);
        self.len = idx + 1;
        Some(idx)
    }

    /// Build a `CandidateTree` from an existing `DsparkTreeDraft`.
    #[expect(clippy::field_reassign_with_default)]
    pub fn from_dspark_tree(tree: &DsparkTreeDraft) -> Self {
        let n = tree.len.min(TREE_DP_MAX_CAND);
        let mut out = Self::default();
        out.len = n;
        for i in 0..n {
            out.tokens[i] = tree.tokens[i];
            out.parents[i] = tree.parents[i];
            out.depth[i] = tree.depth[i];
            out.raw_survivals[i] = if i == 0 {
                1.0
            } else if tree.raw_survivals[i] > 0.0 {
                tree.raw_survivals[i]
            } else {
                tree.survivals[i]
            };
        }
        out
    }

    /// Build a `CandidateTree` from an existing `DFlash2TreeDraft`.
    #[expect(clippy::field_reassign_with_default)]
    pub fn from_dflash2_tree(tree: &DFlash2TreeDraft) -> Self {
        let n = tree.len.min(TREE_DP_MAX_CAND);
        let mut out = Self::default();
        out.len = n;
        for i in 0..n {
            out.tokens[i] = tree.tokens[i];
            out.parents[i] = tree.parents[i];
            out.depth[i] = tree.depth[i];
            out.raw_survivals[i] = if i == 0 {
                1.0
            } else if tree.raw_survivals[i] > 0.0 {
                tree.raw_survivals[i]
            } else {
                tree.survivals[i]
            };
        }
        out
    }

    /// Find the highest-survival node at `target_depth` (e.g. `depth == 7` for Block-1 -> Block-2
    /// chaining). Returns `(node_idx, token, raw_survival)` if present.
    pub fn best_node_at_depth(&self, target_depth: u8) -> Option<(usize, u32, f32)> {
        let mut best: Option<(usize, u32, f32)> = None;
        for i in 1..self.len {
            if self.depth[i] == target_depth {
                let s = self.raw_survivals[i];
                if best.is_none_or(|b| s > b.2) {
                    best = Some((i, self.tokens[i], s));
                }
            }
        }
        best
    }

    /// Chain a Block-2 linear sequence `(tokens, rel_survivals)` directly onto `anchor_idx`
    /// (typically Block 1's depth-7 primary chain leaf), scaling each Block-2 survival by
    /// `self.raw_survivals[anchor_idx]`. Returns how many Block-2 nodes were appended.
    pub fn chain_linear_block2(
        &mut self,
        anchor_idx: usize,
        tokens: &[u32],
        rel_survivals: &[f32],
    ) -> usize {
        self.chain_block2(anchor_idx, tokens, rel_survivals, false)
    }

    /// In horizon mode a cheap hint may already extend the anchor. Walk
    /// that shared prefix so it consumes one lane per token and does not
    /// discard the rest of an already computed second block.
    pub fn chain_block2(
        &mut self,
        anchor_idx: usize,
        tokens: &[u32],
        rel_survivals: &[f32],
        merge_prefix: bool,
    ) -> usize {
        if anchor_idx >= self.len || tokens.is_empty() {
            return 0;
        }
        let start_idx = self.len;
        let base_s = self.raw_survivals[anchor_idx];
        let mut parent = anchor_idx;
        let mut added = 0usize;
        let n = tokens.len().min(rel_survivals.len());
        for i in 0..n {
            let s =
                (base_s * rel_survivals[i].clamp(0.0, 1.0)).clamp(0.0, self.raw_survivals[parent]);
            if merge_prefix && added == 0 {
                if let Some(j) = (parent + 1..start_idx)
                    .find(|&j| self.parents[j] == parent as i32 && self.tokens[j] == tokens[i])
                {
                    // Zero denotes a filtered rejection. Never revive it.
                    if self.raw_survivals[j] <= 0.0 {
                        break;
                    }
                    self.raw_survivals[j] = self.raw_survivals[j].max(s);
                    parent = j;
                    continue;
                }
            }
            if let Some(idx) = self.push(parent, tokens[i], s) {
                parent = idx;
                added += 1;
            } else {
                break;
            }
        }
        if added > 0 && self.block2_start > start_idx {
            self.block2_start = start_idx;
        }
        added
    }
}

/// Optimal rooted subtree (`len <= SPEC_TREE_MAX_VERIFY = 16`) returned by exact 2D Tree-DP
/// ([`SpecCostModel::select_optimal_subtree_2d`]) in strictly topological and non-increasing
/// `survivals[]` order (zero heap allocations).
#[derive(Clone, Copy, Debug)]
pub struct SelectedTree {
    pub tokens: [u32; SPEC_TREE_MAX_VERIFY],
    pub parents: [i32; SPEC_TREE_MAX_VERIFY],
    pub depth: [u8; SPEC_TREE_MAX_VERIFY],
    pub survivals: [f32; SPEC_TREE_MAX_VERIFY],
    pub raw_survivals: [f32; SPEC_TREE_MAX_VERIFY],
    pub len: usize,
    pub n_siblings: usize,
    pub expected_tokens: f64,
    pub expected_ms: f64,
    pub tps: f64,
}

impl Default for SelectedTree {
    fn default() -> Self {
        let mut survivals = [0.0f32; SPEC_TREE_MAX_VERIFY];
        let mut raw_survivals = [0.0f32; SPEC_TREE_MAX_VERIFY];
        survivals[0] = 1.0;
        raw_survivals[0] = 1.0;
        Self {
            tokens: [0; SPEC_TREE_MAX_VERIFY],
            parents: [-1; SPEC_TREE_MAX_VERIFY],
            depth: [0; SPEC_TREE_MAX_VERIFY],
            survivals,
            raw_survivals,
            len: 0,
            n_siblings: 0,
            expected_tokens: 1.0,
            expected_ms: 1.0,
            tps: 1.0,
        }
    }
}

impl SelectedTree {
    /// Convert into a `DsparkTreeDraft` (truncating to `MAX_LANES` if `len > MAX_LANES`).
    #[expect(clippy::field_reassign_with_default)]
    pub fn to_dspark_tree(&self) -> DsparkTreeDraft {
        let n = self.len.min(MAX_LANES);
        let mut out = DsparkTreeDraft::default();
        out.len = n;
        for i in 0..n {
            out.tokens[i] = self.tokens[i];
            out.parents[i] = self.parents[i];
            out.depth[i] = self.depth[i];
            out.survivals[i] = self.survivals[i];
            out.raw_survivals[i] = self.raw_survivals[i];
        }
        out
    }

    /// Convert into a `DFlash2TreeDraft` (truncating to `DFLASH2_MAX_TREE` if `len > DFLASH2_MAX_TREE`).
    #[expect(clippy::field_reassign_with_default)]
    pub fn to_dflash2_tree(&self) -> DFlash2TreeDraft {
        let n = self.len.min(DFLASH2_MAX_TREE);
        let mut out = DFlash2TreeDraft::default();
        out.len = n;
        for i in 0..n {
            out.tokens[i] = self.tokens[i];
            out.parents[i] = self.parents[i];
            out.depth[i] = self.depth[i];
            out.survivals[i] = self.survivals[i];
            out.raw_survivals[i] = self.raw_survivals[i];
        }
        out
    }

    #[inline]
    pub fn is_branching(&self) -> bool {
        (1..self.len).any(|i| self.parents[i] != (i as i32) - 1)
    }

    #[inline]
    pub fn max_depth(&self) -> u8 {
        self.depth[..self.len].iter().copied().max().unwrap_or(0)
    }
}

impl Default for SpecCostModel {
    fn default() -> Self {
        Self::new()
    }
}

impl SpecCostModel {
    const PRIOR_MOE_SIBLING_ALPHA: f64 = 0.65;

    /// Fixed hardware prior for Horizon. Timing jitter and measurements
    /// retained from earlier requests must not change the fusion schedule.
    pub fn horizon_verify_ms(&self, width: usize, siblings: usize) -> f64 {
        let m = width.clamp(1, SPEC_TREE_MAX_VERIFY);
        let s = siblings.min(m.saturating_sub(2));
        let effective = (m - s) as f64 + Self::PRIOR_MOE_SIBLING_ALPHA * s as f64;
        (self.prior_v_fixed
            + self.prior_c_exp * self.expected_expert_union(effective)
            + self.prior_c_tok * (m - 1) as f64)
            .max(0.5)
    }

    /// Default MiniCPM5 `160E/top-16` concave MoE verify cost model (`V_fixed = 10.41`,
    /// `c_exp = 0.443`, `c_tok = 0.55`, `sibling_alpha = 0.65`, `draft_ms = 3.5`).
    pub fn new() -> Self {
        Self::for_model(160, 16)
    }

    /// Dimensionless `V2_fixed / c2_tok` ratio for v0.5.17 Two-Wave Split-Loop strict verify
    /// wave sizing, derived from the live calibrated cost model (Nanbeige4.3-3B prior ≈ `3.0`).
    #[inline]
    pub fn split_loop_fixed_to_tok_ratio(&self) -> f32 {
        if self.c_tok > 0.1 {
            ((self.v_fixed / self.c_tok) as f32).clamp(1.5, 3.5)
        } else {
            2.75
        }
    }

    /// Construct a verify cost model for a dense target scaled to `(n_layer, n_embd, n_ff)`.
    ///
    /// Anchored to live Snapdragon X measurements on Nanbeige4.3-3B (`44L × 3072 × 10752`:
    /// `V(1) ≈ 52.0 ms`, `c_tok ≈ 16.9 ms/tok`, `draft_ms ≈ 15.0 ms`) and scaled linearly with
    /// active dense MACs (`n_layer * (3 * n_embd * n_ff + 3 * n_embd^2)`) so small dense models
    /// receive proportionally small priors while heavy dense models never under-price verify cost.
    pub fn for_dense(n_layer: usize, n_embd: usize, n_ff: usize) -> Self {
        const NANBEIGE_REF_MACS: f64 = 44.0 * (3.0 * 3072.0 * 10_752.0 + 3.0 * 3072.0 * 3072.0);
        let nl = n_layer.max(1) as f64;
        let ne = n_embd.max(64) as f64;
        let nf = (if n_ff > 0 {
            n_ff
        } else {
            n_embd.saturating_mul(4)
        })
        .max(64) as f64;
        let active_macs = nl * (3.0 * ne * nf + 3.0 * ne * ne);
        let scale = active_macs / NANBEIGE_REF_MACS;
        let prior_v_fixed = (52.0 * scale).clamp(5.0, 200.0);
        let prior_c_tok = (16.9 * scale).clamp(1.0, 80.0);
        let draft_ms = (15.0 * (ne / 3072.0).powi(2)).clamp(2.0, 40.0);
        Self {
            draft_ms,
            draft_obs: 0,
            verify_ms: [0.0; SPEC_TREE_MAX_VERIFY + 1],
            verify_obs: [0; SPEC_TREE_MAX_VERIFY + 1],
            chain_obs: [0; SPEC_TREE_MAX_VERIFY + 1],
            n_expert: 0,
            n_expert_used: 0,
            expert_bytes: 0,
            unique_experts_ewma: [0.0; SPEC_TREE_MAX_VERIFY + 1],
            unique_experts_obs: [0; SPEC_TREE_MAX_VERIFY + 1],
            chain_novel_ratio: 1.0,
            branch_novel_ratio: 1.0,
            novel_ratio_obs: 0,
            v_fixed: prior_v_fixed,
            c_exp: 0.0,
            c_tok: prior_c_tok,
            sibling_alpha: 1.0,
            prior_v_fixed,
            prior_c_exp: 0.0,
            prior_c_tok,
            cal_pred_sum: 24.0,
            cal_acc_sum: 24.0,
            slot_succ: [0.75; SPEC_TREE_MAX_VERIFY],
            slot_tries: [1.0; SPEC_TREE_MAX_VERIFY],
            cal_pred_sum_fast: 24.0,
            cal_acc_sum_fast: 24.0,
            slot_succ_fast: [0.75; SPEC_TREE_MAX_VERIFY],
            slot_tries_fast: [1.0; SPEC_TREE_MAX_VERIFY],
        }
    }

    /// Construct a flat-tile Hexagon HMX dense verify cost model (`T = 6..16` all execute in ONE
    /// 32-row HMX tile, so marginal per-token verify latency `c_tok` is near zero).
    /// Anchored to live Snapdragon X measurements on Nanbeige4.3-3B (`V_hmx(6..16) ≈ 85 ms`,
    /// `c_tok ≈ 0.5 ms/tok`, `draft_ms ≈ 11 ms` on unclamped `verify_pool`).
    pub fn for_dense_npu_verify(n_layer: usize, n_embd: usize, n_ff: usize) -> Self {
        const NANBEIGE_REF_MACS: f64 = 44.0 * (3.0 * 3072.0 * 10_752.0 + 3.0 * 3072.0 * 3072.0);
        let nl = n_layer.max(1) as f64;
        let ne = n_embd.max(64) as f64;
        let nf = (if n_ff > 0 {
            n_ff
        } else {
            n_embd.saturating_mul(4)
        })
        .max(64) as f64;
        let active_macs = nl * (3.0 * ne * nf + 3.0 * ne * ne);
        let scale = active_macs / NANBEIGE_REF_MACS;
        let prior_v_fixed = (85.0 * scale).clamp(5.0, 220.0);
        let prior_c_tok = (0.5 * scale).clamp(0.1, 8.0);
        let draft_ms = (11.0 * (ne / 3072.0).powi(2)).clamp(2.0, 35.0);
        Self {
            draft_ms,
            draft_obs: 0,
            verify_ms: [0.0; SPEC_TREE_MAX_VERIFY + 1],
            verify_obs: [0; SPEC_TREE_MAX_VERIFY + 1],
            chain_obs: [0; SPEC_TREE_MAX_VERIFY + 1],
            n_expert: 0,
            n_expert_used: 0,
            expert_bytes: 0,
            unique_experts_ewma: [0.0; SPEC_TREE_MAX_VERIFY + 1],
            unique_experts_obs: [0; SPEC_TREE_MAX_VERIFY + 1],
            chain_novel_ratio: 1.0,
            branch_novel_ratio: 1.0,
            novel_ratio_obs: 0,
            v_fixed: prior_v_fixed,
            c_exp: 0.0,
            c_tok: prior_c_tok,
            sibling_alpha: 1.0,
            prior_v_fixed,
            prior_c_exp: 0.0,
            prior_c_tok,
            cal_pred_sum: 24.0,
            cal_acc_sum: 24.0,
            slot_succ: [0.75; SPEC_TREE_MAX_VERIFY],
            slot_tries: [1.0; SPEC_TREE_MAX_VERIFY],
            cal_pred_sum_fast: 24.0,
            cal_acc_sum_fast: 24.0,
            slot_succ_fast: [0.75; SPEC_TREE_MAX_VERIFY],
            slot_tries_fast: [1.0; SPEC_TREE_MAX_VERIFY],
        }
    }

    /// Construct a verify cost model tailored to a target [`crate::desc::ModelDesc`]:
    /// uses the concave MoE expert-union prior for MoE models and [`SpecCostModel::for_dense`]
    /// scaled to `(n_layer, n_embd, ff_dense)` for dense models.
    pub fn for_desc(desc: &crate::desc::ModelDesc) -> Self {
        let is_moe =
            desc.n_expert > 0 && desc.n_expert_used > 0 && desc.n_expert_used < desc.n_expert;
        if is_moe {
            Self::for_model(desc.n_expert, desc.n_expert_used)
        } else {
            Self::for_dense(desc.n_layer, desc.n_embd, desc.ff_dense)
        }
    }

    /// Construct a concave verify cost model tailored to `(n_expert, n_expert_used)`:
    /// - MoE (`n_expert > n_expert_used > 0`): exact expert-union curve `U_{E,K}(n_eff)` + `sibling_alpha`.
    /// - Dense (`n_expert == 0` or `n_expert_used >= n_expert`, e.g. Nanbeige4.3-3B): Nanbeige-scale
    ///   dense prior (`v_fixed = 52.0 ms`, `c_tok = 16.9 ms/tok`, `draft_ms = 15.0 ms`, `c_exp = 0`,
    ///   `sibling_alpha = 1.0`). Prefer [`SpecCostModel::for_dense`] when dimensions are known.
    pub fn for_model(n_expert: usize, n_expert_used: usize) -> Self {
        let is_moe = n_expert > 0 && n_expert_used > 0 && n_expert_used < n_expert;
        if !is_moe {
            return Self::for_dense(44, 3072, 10_752);
        }
        let (prior_v_fixed, prior_c_exp, prior_c_tok, sibling_alpha, draft_ms) =
            if n_expert == 160 && n_expert_used == 16 {
                // MiniCPM5-15B-A2.5B (160E/top-16) calibrated concave prior:
                //   V(1) = 17.50 ms, dV(2) = 6.93 ms/tok, V(8) = 54.63 ms, dV(16) = 2.01 ms/tok.
                (10.41, 0.443, 0.55, Self::PRIOR_MOE_SIBLING_ALPHA, 3.5)
            } else {
                // General MoE prior: match V(1) ≈ 17.5 ms with ~40% active-expert weight share.
                let k = n_expert_used as f64;
                let c_exp = (7.09 / k).clamp(0.05, 4.0);
                (10.41, c_exp, 0.55, Self::PRIOR_MOE_SIBLING_ALPHA, 3.5)
            };
        Self {
            draft_ms,
            draft_obs: 0,
            verify_ms: [0.0; SPEC_TREE_MAX_VERIFY + 1],
            verify_obs: [0; SPEC_TREE_MAX_VERIFY + 1],
            chain_obs: [0; SPEC_TREE_MAX_VERIFY + 1],
            n_expert: if is_moe { n_expert } else { 0 },
            n_expert_used: if is_moe { n_expert_used } else { 0 },
            expert_bytes: 0,
            unique_experts_ewma: [0.0; SPEC_TREE_MAX_VERIFY + 1],
            unique_experts_obs: [0; SPEC_TREE_MAX_VERIFY + 1],
            chain_novel_ratio: 1.0,
            branch_novel_ratio: 1.0,
            novel_ratio_obs: 0,
            v_fixed: prior_v_fixed,
            c_exp: prior_c_exp,
            c_tok: prior_c_tok,
            sibling_alpha,
            prior_v_fixed,
            prior_c_exp,
            prior_c_tok,
            // Strong unbiased prior: trust conf_proj directly and adapt gently.
            cal_pred_sum: 24.0,
            cal_acc_sum: 24.0,
            slot_succ: [0.75; SPEC_TREE_MAX_VERIFY],
            slot_tries: [1.0; SPEC_TREE_MAX_VERIFY],
            cal_pred_sum_fast: 24.0,
            cal_acc_sum_fast: 24.0,
            slot_succ_fast: [0.75; SPEC_TREE_MAX_VERIFY],
            slot_tries_fast: [1.0; SPEC_TREE_MAX_VERIFY],
        }
    }

    /// Soft-reset session-specific acceptance calibration while preserving measured hardware
    /// timings (`draft_ms`, `sibling_alpha`, and — unless context length dropped by `> 256`
    /// tokens — `verify_ms[]`, `v_fixed`, `c_exp`, `c_tok`).
    ///
    /// When `reset_verify_for_ctx_drop` is `true` (e.g. restoring a BOS snapshot after a 2K-token
    /// prompt), context-sensitive verify timings reset to the short-context prior so slow
    /// long-context attention does not poison short-context decode, while hardware `draft_ms`
    /// and `sibling_alpha` remain preserved.
    pub fn reset_session(&mut self, reset_verify_for_ctx_drop: bool) {
        self.cal_pred_sum = 24.0;
        self.cal_acc_sum = 24.0;
        self.slot_succ = [0.75; SPEC_TREE_MAX_VERIFY];
        self.slot_tries = [1.0; SPEC_TREE_MAX_VERIFY];
        self.cal_pred_sum_fast = 24.0;
        self.cal_acc_sum_fast = 24.0;
        self.slot_succ_fast = [0.75; SPEC_TREE_MAX_VERIFY];
        self.slot_tries_fast = [1.0; SPEC_TREE_MAX_VERIFY];
        self.unique_experts_ewma = [0.0; SPEC_TREE_MAX_VERIFY + 1];
        self.unique_experts_obs = [0; SPEC_TREE_MAX_VERIFY + 1];
        self.chain_novel_ratio = 1.0;
        self.branch_novel_ratio = 1.0;
        self.novel_ratio_obs = 0;
        if reset_verify_for_ctx_drop {
            self.verify_ms = [0.0; SPEC_TREE_MAX_VERIFY + 1];
            self.verify_obs = [0; SPEC_TREE_MAX_VERIFY + 1];
            self.chain_obs = [0; SPEC_TREE_MAX_VERIFY + 1];
            self.v_fixed = self.prior_v_fixed;
            self.c_exp = self.prior_c_exp;
            self.c_tok = self.prior_c_tok;
        }
    }

    /// Economic gate for Conditional 2-Block Chaining (`OXE_SPEC_2BLOCK`):
    /// - Strict (`is_fast == false`): requires `S_7 >= 0.55` and MoE `draft_ms <= 4.5 ms` (unless explicitly enabled).
    /// - Fast (`is_fast == true`): unlocks `T = 15` 2-block chaining at `S_7 >= 0.35` and `draft_ms <= 8.0 ms`.
    /// - Verifies that projected Block-2 marginal throughput `E_gain_b2 / (draft_ms + V(target_m) - V(b1_m))`
    ///   beats Block 1's current expected throughput `cur_tps = b1_exp_toks / (draft_ms + V(b1_m))`.
    #[allow(clippy::too_many_arguments)]
    pub fn should_chain_second_block_cost(
        &self,
        enabled: bool,
        explicitly_enabled: bool,
        sam_bypassed: bool,
        max_verify: usize,
        s7: f32,
        b1_exp_toks: f64,
        b1_nodes: usize,
        is_fast: bool,
    ) -> bool {
        let s7_min = if is_fast {
            0.35
        } else {
            DEFAULT_SPEC_2BLOCK_MIN_S7
        };
        if !enabled || sam_bypassed || max_verify < SPEC_2BLOCK_MIN_VERIFY || s7 < s7_min {
            return false;
        }
        let moe_draft_cap = if is_fast { 8.0 } else { 4.5 };
        if !explicitly_enabled && self.is_moe() && self.draft_ms > moe_draft_cap {
            return false;
        }
        let b1_m = b1_nodes.clamp(1, SPEC_TREE_MAX_VERIFY);
        let rem_drafts = max_verify.saturating_sub(b1_m).min(DFLASH2_MAX_DRAFT);
        if rem_drafts == 0 {
            return false;
        }
        let target_m = (b1_m + rem_drafts).min(SPEC_TREE_MAX_VERIFY);
        let t_draft = self.draft_ms.max(0.1);
        let v_b1 = self.predict_verify_ms(b1_m);
        let v_target = self.predict_verify_ms(target_m).max(v_b1);
        let cur_tps = b1_exp_toks.max(1.0) / (t_draft + v_b1);

        // Geometric continuation estimate from depth-7 survival `S_7`: `r = S_7^(1/7)`.
        let s7_f = (s7 as f64).clamp(0.0, 1.0);
        let r = s7_f.powf(1.0 / 7.0);
        let mut e_gain_b2 = 0.0f64;
        let mut cur = s7_f;
        for _ in 0..rem_drafts {
            cur *= r;
            e_gain_b2 += cur;
        }
        let extra_ms = t_draft + (v_target - v_b1);
        e_gain_b2 / extra_ms.max(1e-3) > cur_tps
    }

    /// EcoSpec conditional 2-block chaining gate (`T = 9..12`) for wide MoE models:
    /// unlocks Block 2 ONLY when:
    /// 1. Block-1 depth-7 survival `s7 >= ECOSPEC_2BLOCK_MIN_S7` (`0.65`),
    /// 2. `max_verify >= 9` (target capped to `ECOSPEC_2BLOCK_MAX_VERIFY = 12`),
    /// 3. Online expert calibration has observed genuine expert sharing
    ///    (`novel_ratio_obs > 0 && chain_novel_ratio < ECOSPEC_MAX_CHAIN_NOVEL_RATIO`), and
    /// 4. Calibrated expert-byte expected throughput `(b1_exp_toks + e_gain_b2) / (t_b1 + t_b2 + V_cal(target_m))`
    ///    is strictly higher than Block-1 throughput `b1_exp_toks / (t_b1 + V_cal(b1_m))`.
    pub fn should_chain_second_block_ecospec(
        &self,
        max_verify: usize,
        s7: f32,
        b1_exp_toks: f64,
        b1_nodes: usize,
        b1_draft_ms: f64,
    ) -> bool {
        if !self.is_moe()
            || max_verify < 9
            || s7 < ECOSPEC_2BLOCK_MIN_S7
            || self.novel_ratio_obs == 0
            || self.chain_novel_ratio >= ECOSPEC_MAX_CHAIN_NOVEL_RATIO
        {
            return false;
        }
        let b1_m = b1_nodes.clamp(1, SPEC_TREE_MAX_VERIFY);
        let target_m = max_verify.min(ECOSPEC_2BLOCK_MAX_VERIFY);
        if target_m <= b1_m {
            return false;
        }
        let rem_drafts = (target_m - b1_m).min(DFLASH2_MAX_DRAFT);
        let t_b1 = if b1_draft_ms.is_finite() && b1_draft_ms > 0.0 {
            b1_draft_ms
        } else {
            self.draft_ms.max(0.1)
        };
        let t_b2 = self.draft_ms.max(0.1);
        let v_b1 = self.predict_verify_ms(b1_m);
        let v_target = self.predict_verify_ms(target_m).max(v_b1);
        let b1_toks = b1_exp_toks.max(1.0);
        let b1_tps = b1_toks / (t_b1 + v_b1);

        let s7_f = (s7 as f64).clamp(0.0, 1.0);
        let r = s7_f.powf(1.0 / 7.0);
        let mut e_gain_b2 = 0.0f64;
        let mut cur = s7_f;
        for _ in 0..rem_drafts {
            cur *= r;
            e_gain_b2 += cur;
        }
        let b2_tps = (b1_toks + e_gain_b2) / (t_b1 + t_b2 + v_target);
        b2_tps > b1_tps + 1e-12
    }

    #[inline]
    pub fn is_moe(&self) -> bool {
        self.n_expert > 0 && self.n_expert_used > 0 && self.n_expert_used < self.n_expert
    }

    #[inline]
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    #[inline]
    pub fn n_expert_used(&self) -> usize {
        self.n_expert_used
    }

    #[inline]
    pub fn v_fixed(&self) -> f64 {
        self.v_fixed
    }

    #[inline]
    pub fn c_exp(&self) -> f64 {
        self.c_exp
    }

    #[inline]
    pub fn c_tok(&self) -> f64 {
        self.c_tok
    }

    #[inline]
    pub fn sibling_alpha(&self) -> f64 {
        self.sibling_alpha
    }

    /// Configure the average DRAM footprint (bytes) of one routed expert (`gate + up + down`).
    #[inline]
    pub fn set_expert_bytes(&mut self, bytes_per_expert: usize) {
        self.expert_bytes = bytes_per_expert;
    }

    #[inline]
    pub fn expert_bytes(&self) -> usize {
        self.expert_bytes
    }

    #[inline]
    pub fn chain_novel_ratio(&self) -> f64 {
        self.chain_novel_ratio
    }

    #[inline]
    pub fn branch_novel_ratio(&self) -> f64 {
        self.branch_novel_ratio
    }

    #[inline]
    pub fn novel_ratio_obs(&self) -> u32 {
        self.novel_ratio_obs
    }

    /// Online EWMA of observed unique active experts per layer at linear width `m` (if observed).
    #[inline]
    pub fn observed_unique_experts(&self, m: usize) -> Option<f64> {
        if m == 0 || m > SPEC_TREE_MAX_VERIFY || self.unique_experts_obs[m] == 0 {
            None
        } else {
            Some(self.unique_experts_ewma[m])
        }
    }

    /// Whether at least one direct plain (`M = 1`) target step has been observed in this session.
    #[inline]
    pub fn has_plain_obs(&self) -> bool {
        self.verify_obs[1] > 0
    }

    /// Ground-truth plain decode latency `V(1)` (ms) for [`DsparkGuard`]:
    /// directly uses measured `verify_ms[1]` as soon as `verify_obs[1] > 0` (never diluted by
    /// the cold-start prior), falling back to `predict_verify_ms(1)` before any plain step runs.
    #[inline]
    pub fn plain_verify_ms(&self) -> f64 {
        if self.verify_obs[1] > 0 {
            self.verify_ms[1].max(0.1)
        } else {
            self.predict_verify_ms(1).max(0.1)
        }
    }

    /// Analytical expected number of distinct routed experts activated across `n_eff` effective
    /// independent tokens: `E * (1 - (1 - K / E)^n_eff)` (`0.0` for dense models).
    #[inline]
    pub fn expected_expert_union(&self, n_eff: f64) -> f64 {
        if !self.is_moe() || n_eff <= 0.0 {
            return 0.0;
        }
        let e = self.n_expert as f64;
        let k = self.n_expert_used as f64;
        let p_miss = 1.0 - (k / e);
        e * (1.0 - p_miss.powf(n_eff))
    }

    /// Record actual measured mean `unique_per_layer` active routed experts observed during a
    /// verify pass of width `m` with `n_siblings` sibling branches.
    ///
    /// Distinguishes high-overlap copy/syntax chains (`chain_novel_ratio < 1.0`) from novel-token
    /// prose branches (`chain_novel_ratio >= 1.0` / `branch_novel_ratio >= 1.0`) so subsequent
    /// tree pricing and conditional 2-block sizing reflect real expert DRAM bytes instead of
    /// static i.i.d. coupon-collector assumptions.
    pub fn observe_unique_experts(&mut self, m: usize, n_siblings: usize, unique_per_layer: f64) {
        if !self.is_moe()
            || m == 0
            || m > SPEC_TREE_MAX_VERIFY
            || !unique_per_layer.is_finite()
            || unique_per_layer <= 0.0
        {
            return;
        }
        let e = self.n_expert as f64;
        let k = self.n_expert_used as f64;
        let max_u = e.min(m as f64 * k);
        let u_obs = unique_per_layer.clamp(k, max_u);
        let s = n_siblings.min(m.saturating_sub(2));
        if s == 0 {
            if self.unique_experts_obs[m] == 0 {
                self.unique_experts_ewma[m] = u_obs;
            } else {
                self.unique_experts_ewma[m] = 0.75 * self.unique_experts_ewma[m] + 0.25 * u_obs;
            }
            self.unique_experts_obs[m] = self.unique_experts_obs[m].saturating_add(1);
            if m >= 2 {
                let u_iid = self.expected_expert_union(m as f64);
                let denom = (u_iid - k).max(1e-6);
                let ratio = ((u_obs - k) / denom).clamp(0.25, 1.35);
                if self.novel_ratio_obs == 0 {
                    self.chain_novel_ratio = (0.5 * 1.0 + 0.5 * ratio).clamp(0.25, 1.35);
                } else {
                    self.chain_novel_ratio =
                        (0.75 * self.chain_novel_ratio + 0.25 * ratio).clamp(0.25, 1.35);
                }
                self.novel_ratio_obs = self.novel_ratio_obs.saturating_add(1);
            }
        } else if m >= 2 {
            let n_eff = (m - s) as f64 + self.sibling_alpha * (s as f64);
            let u_iid = self.expected_expert_union(n_eff);
            let denom = (u_iid - k).max(1e-6);
            let ratio = ((u_obs - k) / denom).clamp(0.25, 1.35);
            if self.novel_ratio_obs == 0 {
                self.branch_novel_ratio = (0.5 * 1.0 + 0.5 * ratio).clamp(0.25, 1.35);
            } else {
                self.branch_novel_ratio =
                    (0.75 * self.branch_novel_ratio + 0.25 * ratio).clamp(0.25, 1.35);
            }
            self.novel_ratio_obs = self.novel_ratio_obs.saturating_add(1);
        }
        self.refit_concave();
    }

    /// Online-calibrated expected distinct routed experts activated per MoE layer for batch width
    /// `m` with `n_siblings` sibling branches.
    ///
    /// Reduces identically to [`Self::expected_expert_union`] before any online unique-expert
    /// measurements arrive, and smoothly adapts to observed expert overlap on copy/syntax chains
    /// vs novel-token prose branches once [`Self::observe_unique_experts`] is called.
    #[inline]
    pub fn calibrated_expert_union(&self, m: usize, n_siblings: usize) -> f64 {
        if !self.is_moe() || m == 0 {
            return 0.0;
        }
        let m = m.clamp(1, SPEC_TREE_MAX_VERIFY);
        let k = self.n_expert_used as f64;
        if m == 1 {
            return k;
        }
        let e = self.n_expert as f64;
        let s = n_siblings.min(m.saturating_sub(2));
        let n_eff = (m - s) as f64 + self.sibling_alpha * (s as f64);
        let u_iid = self.expected_expert_union(n_eff);
        let depth_nodes = (m - 1 - s) as f64;
        let sib_nodes = s as f64;
        let rho = (depth_nodes * self.chain_novel_ratio + sib_nodes * self.branch_novel_ratio)
            / ((m - 1) as f64).max(1.0);
        let max_u = e.min(m as f64 * k);
        let u_param = (k + rho * (u_iid - k).max(0.0)).clamp(k, max_u);

        let obs = self.unique_experts_obs[m];
        if obs == 0 {
            return u_param;
        }
        let w = if obs >= 2 { 0.75 } else { 0.5 };
        if s == 0 {
            (w * self.unique_experts_ewma[m] + (1.0 - w) * u_param).clamp(k, max_u)
        } else {
            let u_chain_iid = self.expected_expert_union(m as f64);
            let u_chain_param =
                (k + self.chain_novel_ratio * (u_chain_iid - k).max(0.0)).clamp(k, max_u);
            let novel_chain = (u_chain_param - k).max(1e-6);
            let tree_frac = ((u_param - k) / novel_chain).clamp(0.35, 1.35);
            let direct_tree =
                (k + (self.unique_experts_ewma[m] - k).max(0.0) * tree_frac).clamp(k, max_u);
            (w * direct_tree + (1.0 - w) * u_param).clamp(k, max_u)
        }
    }

    /// Expected novel routed experts per MoE layer beyond single-token decode (`U_cal(m, s) - K`).
    #[inline]
    pub fn expected_novel_experts(&self, m: usize, n_siblings: usize) -> f64 {
        if !self.is_moe() || m <= 1 {
            return 0.0;
        }
        (self.calibrated_expert_union(m, n_siblings) - self.n_expert_used as f64).max(0.0)
    }

    /// Expected total routed-expert DRAM bytes per layer (`expert_bytes * U_cal(m, s)`).
    #[inline]
    pub fn expected_expert_dram_bytes(&self, m: usize, n_siblings: usize) -> f64 {
        self.expert_bytes as f64 * self.calibrated_expert_union(m, n_siblings)
    }

    /// Expected novel routed-expert DRAM bytes per layer beyond single-token decode.
    #[inline]
    pub fn expected_novel_expert_dram_bytes(&self, m: usize, n_siblings: usize) -> f64 {
        self.expert_bytes as f64 * self.expected_novel_experts(m, n_siblings)
    }

    /// Marginal novel experts added by growing a `(cur_m, cur_sibs)` verify tree by one node
    /// (either a depth continuation when `!add_sibling` or a sibling branch when `add_sibling`).
    #[inline]
    pub fn marginal_novel_experts(&self, cur_m: usize, cur_sibs: usize, add_sibling: bool) -> f64 {
        if !self.is_moe() || cur_m == 0 || cur_m >= SPEC_TREE_MAX_VERIFY {
            return 0.0;
        }
        let next_m = cur_m + 1;
        let next_s = (cur_sibs + usize::from(add_sibling)).min(next_m.saturating_sub(2));
        (self.calibrated_expert_union(next_m, next_s)
            - self.calibrated_expert_union(cur_m, cur_sibs))
        .max(0.0)
    }

    /// Marginal routed-expert DRAM bytes per layer added by one speculative branch node.
    #[inline]
    pub fn marginal_expert_dram_bytes(
        &self,
        cur_m: usize,
        cur_sibs: usize,
        add_sibling: bool,
    ) -> f64 {
        self.expert_bytes as f64 * self.marginal_novel_experts(cur_m, cur_sibs, add_sibling)
    }

    /// Fraction of routed-expert slots shared across tokens in a `(m, n_siblings)` verify tree
    /// (`1.0 - U_cal(m, s) / (m * K)`): `0.0` = disjoint experts, higher = stronger reuse.
    #[inline]
    pub fn expert_overlap_ratio(&self, m: usize, n_siblings: usize) -> f64 {
        if !self.is_moe() || m <= 1 {
            return 0.0;
        }
        let total_slots = (m as f64) * (self.n_expert_used as f64);
        if total_slots <= 0.0 {
            return 0.0;
        }
        (1.0 - self.calibrated_expert_union(m, n_siblings) / total_slots).clamp(0.0, 1.0)
    }

    /// Novel-expert-aware verify width cap for candidate tree `cand` under calibrated MoE
    /// expert-byte pricing:
    /// - On high-dispersion novel-token prose (`chain_novel_ratio >= 0.95` on `>= 128E` MoE),
    ///   prevents low-confidence tail branches from blowing up unique expert DRAM reads.
    /// - On high-overlap copy/syntax chains (`chain_novel_ratio < 0.90`), preserves full width
    ///   (including `T = 9..12` conditional 2-block chains).
    pub fn recommended_width_cap_expert_bytes(
        &self,
        cand: &CandidateTree,
        n: usize,
        max_verify: usize,
        cal: f64,
    ) -> usize {
        let mut budget = max_verify.clamp(1, SPEC_TREE_MAX_VERIFY).min(n.max(1));
        if self.n_expert >= 128 && self.n_expert_used >= 12 && budget > 6 {
            let mut s4_sum = 0.0f64;
            for u in 1..n {
                if cand.depth[u] == 4 {
                    s4_sum += (cand.raw_survivals[u] as f64 * cal).clamp(0.0, 1.0);
                }
            }
            if s4_sum < 0.60 {
                budget = budget.min(6);
            }
        } else if self.is_moe()
            && self.n_expert >= 128
            && self.novel_ratio_obs > 0
            && self.chain_novel_ratio >= 0.95
            && budget > 6
        {
            let mut s4_sum = 0.0f64;
            for u in 1..n {
                if cand.depth[u] == 4 {
                    s4_sum += (cand.raw_survivals[u] as f64 * cal).clamp(0.0, 1.0);
                }
            }
            if s4_sum < 0.55 {
                budget = budget.min(6);
            } else if budget > 8 {
                budget = budget.min(8);
            }
        }
        budget
    }

    /// Count sibling branches in a rooted verify tree (`parents[0] == -1`, `0 <= parents[i] < i`).
    /// Each parent's first child is a depth continuation; additional children are sibling branches.
    #[inline]
    pub fn count_tree_siblings(parents: &[i32]) -> usize {
        if parents.len() <= 2 {
            return 0;
        }
        let mut seen_parents = 0u64;
        let mut distinct_parents = 0usize;
        for &p in &parents[1..] {
            if p >= 0 && (p as u32) < 64 {
                let bit = 1u64 << (p as u32);
                if (seen_parents & bit) == 0 {
                    seen_parents |= bit;
                    distinct_parents += 1;
                }
            }
        }
        (parents.len() - 1).saturating_sub(distinct_parents)
    }

    /// Pure parametric concave verify latency `V_concave(M, s)` (ms), incorporating online
    /// calibrated unique-expert counts when available.
    #[inline]
    pub fn concave_verify_ms(&self, m: usize, n_siblings: usize) -> f64 {
        let m = m.clamp(1, SPEC_TREE_MAX_VERIFY);
        let s = n_siblings.min(m.saturating_sub(2));
        let u = self.calibrated_expert_union(m, s);
        (self.v_fixed + self.c_exp * u + self.c_tok * (m - 1) as f64).max(0.5)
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
        self.observe_verify_tree(m, 0, ms);
    }

    /// Compute the layer-weighted effective verify width when Mid-Verify Lane Drop or Two-Wave
    /// Conditional `Head` shrinks `planned_lanes -> active_lanes` at checkpoint `drop_layer` out
    /// of `total_layers`:
    /// `round((planned * drop_layer + active * (total_layers - drop_layer)) / total_layers)`.
    #[inline]
    pub fn effective_verify_width(
        planned_lanes: usize,
        active_lanes: usize,
        drop_layer: usize,
        total_layers: usize,
    ) -> usize {
        let planned = planned_lanes.clamp(1, SPEC_TREE_MAX_VERIFY);
        let active = active_lanes.clamp(1, planned);
        if active == planned || total_layers == 0 {
            return active;
        }
        let d = drop_layer.min(total_layers);
        let num = planned * d + active * (total_layers - d);
        ((num + total_layers / 2) / total_layers).clamp(active, planned)
    }

    /// Estimate the layer checkpoint where `planned_lanes` shrank to `active_lanes` when the
    /// target backend reports only the final `active_lanes` (e.g. FFI `fg_ctx_active_lanes`):
    /// - Dense targets (`!is_moe`): only Two-Wave Conditional `Head` shrinks `active_lanes` after
    ///   all trunk layers ran at `planned_lanes` -> `~7/8 * total_layers`.
    /// - MoE targets (`is_moe`):
    ///   - `surv_at_active >= 0.55`: Two-Wave `Head` only -> `~7/8 * total_layers`.
    ///   - `active_lanes >= 8`: Two-Wave `Head` skips Wave B at `wave_a_lanes = 8` whenever
    ///     `surv_at_active <= 0.35`, so never misclassify `active >= 8` as an early Layer-12 MoE
    ///     drop -> `>= 3/4 * total_layers`.
    ///   - `active_lanes < 8 && 0.25 <= surv_at_active < 0.55`: partial-residency cold-miss drop ->
    ///     `total_layers / 2`.
    ///   - `active_lanes < 8 && surv_at_active < 0.25`: early/mid MoE router-dispersion lane drop
    ///     (`l >= 4`) -> `max(4, 3/10 * total_layers)`.
    #[inline]
    pub fn estimate_drop_layer(
        planned_lanes: usize,
        active_lanes: usize,
        surv_at_active: f32,
        is_moe: bool,
        total_layers: usize,
    ) -> usize {
        let tot = total_layers.max(1);
        if active_lanes >= planned_lanes {
            return tot;
        }
        if !is_moe || surv_at_active >= 0.55 {
            return ((tot * 7) / 8).clamp(1, tot);
        }
        if active_lanes >= 8 {
            return ((tot * 3) / 4).clamp(1, tot);
        }
        if surv_at_active >= 0.25 {
            return (tot / 2).clamp(1, tot);
        }
        ((tot * 3) / 10).max(4.min(tot)).clamp(1, tot)
    }

    /// Observe wall-clock verify latency (ms) for a pass that planned `planned_lanes`
    /// (`planned_sibs` siblings) and shrank to `active_lanes` (`active_sibs` siblings) at
    /// `drop_layer` out of `total_layers`.
    ///
    /// Charges the elapsed time to the layer-weighted effective width and blended sibling count
    /// instead of attributing early wider-layer work solely to `active_lanes`, and never lets a
    /// dropped multi-lane pass (`planned_lanes > 1`) pollute ground-truth plain decode `V(1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn observe_verify_tree_with_drop(
        &mut self,
        planned_lanes: usize,
        active_lanes: usize,
        planned_sibs: usize,
        active_sibs: usize,
        drop_layer: usize,
        total_layers: usize,
        ms: f64,
    ) {
        if planned_lanes == 0 || planned_lanes > SPEC_TREE_MAX_VERIFY {
            return;
        }
        let planned = planned_lanes.clamp(1, SPEC_TREE_MAX_VERIFY);
        let active = active_lanes.clamp(1, planned);
        if active == planned {
            self.observe_verify_tree(active, active_sibs, ms);
            return;
        }
        let tot = total_layers.max(1);
        let d = drop_layer.min(tot);
        let mut eff_w = Self::effective_verify_width(planned, active, d, tot);
        if planned > 1 {
            eff_w = eff_w.max(2);
        }
        let eff_sibs = ((planned_sibs * d + active_sibs * (tot - d) + tot / 2) / tot)
            .min(eff_w.saturating_sub(2));
        self.observe_verify_tree(eff_w, eff_sibs, ms);
    }

    /// Observe wall-clock verify latency (ms) for a batch of size `m` with `n_siblings` sibling
    /// branches:
    /// - Linear chains (`s == 0`): directly update `verify_ms[m]` + `chain_obs[m]` and refit
    ///   `(V_fixed, c_exp, c_tok)`.
    /// - Branching trees (`s > 0`) at a width with existing direct chain observations
    ///   (`chain_obs[m] > 0`): calibrate `sibling_alpha` cleanly against the grounded chain curve.
    /// - Branching trees (`s > 0`) at a width WITHOUT direct chain observations yet: project
    ///   `ms` through `V_concave(m, 0) / V_concave(m, s)` to update `verify_ms[m]` and trigger
    ///   `refit_concave()` so `DsparkDriver` and `DFlash2Driver` never stay frozen on cold priors!
    pub fn observe_verify_tree(&mut self, m: usize, n_siblings: usize, ms: f64) {
        if m == 0 || m > SPEC_TREE_MAX_VERIFY || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let s = n_siblings.min(m.saturating_sub(2));
        if s == 0 {
            if self.verify_obs[m] == 0 {
                self.verify_ms[m] = ms;
            } else {
                self.verify_ms[m] = 0.75 * self.verify_ms[m] + 0.25 * ms;
            }
            self.verify_obs[m] = self.verify_obs[m].saturating_add(1);
            self.chain_obs[m] = self.chain_obs[m].saturating_add(1);
            self.refit_concave();
        } else if self.chain_obs[m] > 0 {
            if self.is_moe() && self.c_exp > 1e-4 {
                // Invert the MoE expert-union curve against the calibrated chain curve to update
                // `sibling_alpha` cleanly via bounded EWMA.
                let v1 = self.predict_verify_ms(1);
                let vm = self.predict_verify_ms(m);
                let tok_inc = self.c_tok * (m - 1) as f64;
                let chain_exp_inc = (vm - v1 - tok_inc).max(0.0);
                if chain_exp_inc > 0.05 * v1 {
                    let u1 = self.expected_expert_union(1.0);
                    let um = self.expected_expert_union(m as f64);
                    let tree_exp_inc = (ms - v1 - tok_inc).max(0.0);
                    let u_target = u1 + (um - u1) * (tree_exp_inc / chain_exp_inc);
                    let e = self.n_expert as f64;
                    let k = self.n_expert_used as f64;
                    let p_miss = 1.0 - (k / e);
                    let ratio = (1.0 - u_target / e).clamp(0.01, 0.99);
                    let n_eff_obs = ratio.ln() / p_miss.ln();
                    let n_chain_nodes = (m - s) as f64;
                    let alpha_obs = ((n_eff_obs - n_chain_nodes) / (s as f64)).clamp(0.40, 0.92);
                    self.sibling_alpha =
                        (0.85 * self.sibling_alpha + 0.15 * alpha_obs).clamp(0.40, 0.92);
                }
            }
        } else {
            // No direct linear-chain observation at width `m` yet: project branching-tree wall
            // latency through the concave MoE occupancy ratio `V(m, 0) / V(m, s)` (exact 1.0 on
            // dense targets) so `(v_fixed, c_exp, c_tok)` calibrates live on every verify step!
            let curve_chain = self.concave_verify_ms(m, 0);
            let curve_tree = self.concave_verify_ms(m, s).max(0.5);
            let ratio = (curve_chain / curve_tree).clamp(1.0, 1.40);
            let chain_equiv_ms = ms * ratio;
            if self.verify_obs[m] == 0 {
                self.verify_ms[m] = chain_equiv_ms;
            } else {
                self.verify_ms[m] = 0.75 * self.verify_ms[m] + 0.25 * chain_equiv_ms;
            }
            self.verify_obs[m] = self.verify_obs[m].saturating_add(1);
            self.refit_concave();
        }
    }

    fn refit_concave(&mut self) {
        let mut obs_m = [0usize; SPEC_TREE_MAX_VERIFY];
        let mut obs_y = [0.0f64; SPEC_TREE_MAX_VERIFY];
        let mut n = 0usize;
        for m in 1..=SPEC_TREE_MAX_VERIFY {
            if self.verify_obs[m] > 0 {
                obs_m[n] = m;
                obs_y[n] = self.verify_ms[m];
                n += 1;
            }
        }
        if n == 0 {
            return;
        }
        if n == 1 {
            let m = obs_m[0];
            let y = obs_y[0];
            let prior_y = self.prior_v_fixed
                + self.prior_c_exp * self.calibrated_expert_union(m, 0)
                + self.prior_c_tok * (m - 1) as f64;
            let ratio = (y / prior_y.max(0.5)).clamp(0.1, 20.0);
            if m > 1 && ratio > 1.0 {
                // Never scale V(1) upward from a single slow V(m>1) measurement (e.g. cold V(8)
                // on 160E MoE): anchor V(1) at its prior and attribute excess latency to marginal
                // multi-lane cost so V(m) matches `y` without distorting plain-decode TPS!
                let u1 = self.calibrated_expert_union(1, 0);
                let um = self.calibrated_expert_union(m, 0);
                let prior_v1 = self.prior_v_fixed + self.prior_c_exp * u1;
                self.v_fixed = self.prior_v_fixed.max(0.5);
                self.c_exp = self.prior_c_exp;
                self.c_tok = ((y - prior_v1 - self.prior_c_exp * (um - u1)).max(0.05)
                    / (m - 1) as f64)
                    .clamp(0.05, 500.0);
            } else {
                self.v_fixed = (self.prior_v_fixed * ratio).max(0.5);
                self.c_exp = self.prior_c_exp * ratio;
                self.c_tok = (self.prior_c_tok * ratio).max(0.05);
            }
            return;
        }

        if !self.is_moe() {
            // Dense model: 2-parameter OLS `V(m) = v_fixed + c_tok * (m - 1)`.
            let nf = n as f64;
            let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
            for i in 0..n {
                let x = (obs_m[i] - 1) as f64;
                let y = obs_y[i];
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
            }
            let denom = nf * sxx - sx * sx;
            if denom > 1e-9 {
                let slope = ((nf * sxy - sx * sy) / denom).clamp(0.05, 500.0);
                let base = ((sy - slope * sx) / nf).max(0.5);
                self.v_fixed = base;
                self.c_exp = 0.0;
                self.c_tok = slope;
            }
            return;
        }

        let u1 = self.calibrated_expert_union(1, 0);
        if n == 2 {
            // 2 observed widths: fit intercept + scale along prior concave shape.
            let phi = |m: usize| -> f64 {
                self.prior_c_exp * (self.calibrated_expert_union(m, 0) - u1)
                    + self.prior_c_tok * (m - 1) as f64
            };
            let p0 = phi(obs_m[0]);
            let p1 = phi(obs_m[1]);
            let dp = p1 - p0;
            if dp.abs() > 1e-9 {
                let scale = ((obs_y[1] - obs_y[0]) / dp).clamp(0.05, 20.0);
                let v1 = (obs_y[0] - scale * p0).max(0.5);
                let ce = self.prior_c_exp * scale;
                let ct = (self.prior_c_tok * scale).max(0.05);
                self.c_exp = ce;
                self.c_tok = ct;
                self.v_fixed = (v1 - ce * u1).max(0.5);
            }
            return;
        }

        // >= 3 observed widths on MoE: damped 3x3 OLS on `[1, U(m) - U(1), m - 1]`.
        let mut prior_sum = 0.0;
        let mut y_sum = 0.0;
        for i in 0..n {
            let m = obs_m[i];
            prior_sum += self.prior_v_fixed
                + self.prior_c_exp * self.calibrated_expert_union(m, 0)
                + self.prior_c_tok * (m - 1) as f64;
            y_sum += obs_y[i];
        }
        let ratio = (y_sum / prior_sum.max(0.5)).clamp(0.1, 20.0);
        let ce0 = self.prior_c_exp * ratio;
        let ct0 = self.prior_c_tok * ratio;
        let reg = 1e-2f64;

        // Normal matrix A (3x3 symmetric) and RHS b (3) for theta = [v1, c_exp, c_tok].
        let mut a = [[0.0f64; 3]; 3];
        let mut b = [0.0f64; 3];
        for i in 0..n {
            let m = obs_m[i];
            let f = [1.0, self.calibrated_expert_union(m, 0) - u1, (m - 1) as f64];
            let y = obs_y[i];
            for r in 0..3 {
                b[r] += f[r] * y;
                for c in 0..3 {
                    a[r][c] += f[r] * f[c];
                }
            }
        }
        a[1][1] += reg;
        b[1] += reg * ce0;
        a[2][2] += reg;
        b[2] += reg * ct0;

        if let Some([v1, ce, ct]) = solve_3x3(a, b) {
            if ce >= 0.0 && ct >= 0.0 {
                self.c_exp = ce.clamp(0.0, 50.0);
                self.c_tok = ct.clamp(0.05, 500.0);
                self.v_fixed = (v1 - self.c_exp * u1).max(0.5);
                return;
            }
        }

        // Non-negative fallback: try pure-concave (`c_tok = ct0`) and pure-linear (`c_exp = 0`)
        // and keep whichever achieves lower SSE on the observed widths.
        let mut best_sse = f64::INFINITY;
        let mut best_params = (self.v_fixed, self.c_exp, self.c_tok);

        // Candidate 1: `c_exp = 0`, fit `(v1, c_tok)`.
        {
            let nf = n as f64;
            let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
            for i in 0..n {
                let x = (obs_m[i] - 1) as f64;
                let y = obs_y[i];
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
            }
            let d = nf * sxx - sx * sx;
            if d > 1e-9 {
                let ct = ((nf * sxy - sx * sy) / d).clamp(0.05, 500.0);
                let vf = ((sy - ct * sx) / nf).max(0.5);
                let sse: f64 = (0..n)
                    .map(|i| {
                        let e = vf + ct * (obs_m[i] - 1) as f64 - obs_y[i];
                        e * e
                    })
                    .sum();
                if sse < best_sse {
                    best_sse = sse;
                    best_params = (vf, 0.0, ct);
                }
            }
        }
        // Candidate 2: `c_tok = 0.05`, fit `(v1, c_exp)`.
        {
            let ct = 0.05f64;
            let nf = n as f64;
            let (mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0);
            for i in 0..n {
                let x = self.calibrated_expert_union(obs_m[i], 0) - u1;
                let y = obs_y[i] - ct * (obs_m[i] - 1) as f64;
                sx += x;
                sy += y;
                sxx += x * x;
                sxy += x * y;
            }
            let d = nf * sxx - sx * sx;
            if d > 1e-9 {
                let ce = ((nf * sxy - sx * sy) / d).clamp(0.0, 50.0);
                let v1 = ((sy - ce * sx) / nf).max(0.5);
                let vf = (v1 - ce * u1).max(0.5);
                let sse: f64 = (0..n)
                    .map(|i| {
                        let m = obs_m[i];
                        let pred =
                            vf + ce * self.calibrated_expert_union(m, 0) + ct * (m - 1) as f64;
                        let e = pred - obs_y[i];
                        e * e
                    })
                    .sum();
                if sse < best_sse {
                    best_params = (vf, ce, ct);
                }
            }
        }
        self.v_fixed = best_params.0;
        self.c_exp = best_params.1;
        self.c_tok = best_params.2;
    }

    /// Estimate verify latency `V(M, 0)` (ms) for linear chain batch size `M = k + 1` (`1..=16`).
    #[inline]
    pub fn predict_verify_ms(&self, m: usize) -> f64 {
        self.predict_verify_tree_ms(m, 0)
    }

    /// Estimate concave verify latency `V(M, s)` (ms) for batch size `M` (`1..=16`) containing
    /// `s` sibling branches (`0 <= s <= M.saturating_sub(2)`). Sibling branches share parent
    /// routing context on MoE models (`sibling_alpha < 1.0`), reducing marginal verify cost.
    #[inline]
    pub fn predict_verify_tree_ms(&self, m: usize, n_siblings: usize) -> f64 {
        let m = m.clamp(1, SPEC_TREE_MAX_VERIFY);
        let s = n_siblings.min(m.saturating_sub(2));
        let curve_chain = self.concave_verify_ms(m, 0);
        let v_chain = if self.verify_obs[m] >= 2 {
            self.verify_ms[m]
        } else if self.verify_obs[m] == 1 {
            0.5 * self.verify_ms[m] + 0.5 * curve_chain
        } else {
            curve_chain
        };
        if s == 0 || !self.is_moe() {
            return v_chain;
        }
        let curve_tree = self.concave_verify_ms(m, s);
        if self.verify_obs[m] == 0 {
            return curve_tree;
        }
        let curve_1 = self.concave_verify_ms(1, 0);
        let v1 = if self.verify_obs[1] >= 2 {
            self.verify_ms[1]
        } else if self.verify_obs[1] == 1 {
            0.5 * self.verify_ms[1] + 0.5 * curve_1
        } else {
            curve_1
        };
        let denom = (curve_chain - curve_1).max(1e-6);
        let frac = ((curve_tree - curve_1) / denom).clamp(0.40, 1.0);
        (v1 + (v_chain - v1).max(0.0) * frac).max(0.5)
    }

    /// Update confidence calibration & per-slot acceptance rates after verifying `k` drafts where
    /// `accepted` were accepted (`0 <= accepted <= k`).
    pub fn observe_acceptance(&mut self, confs: &[f32], accepted: usize, has_conf_head: bool) {
        self.observe_acceptance_for(confs, accepted, has_conf_head, false);
    }

    /// Mode-separated variant of [`Self::observe_acceptance`] (`fast = false` strict, `true` fast).
    pub fn observe_acceptance_for(
        &mut self,
        confs: &[f32],
        accepted: usize,
        has_conf_head: bool,
        fast: bool,
    ) {
        let k = confs.len().min(SPEC_TREE_MAX_VERIFY);
        let tested = (accepted + 1).min(k);
        let (slot_succ, slot_tries, cal_pred, cal_acc) = if fast {
            (
                &mut self.slot_succ_fast,
                &mut self.slot_tries_fast,
                &mut self.cal_pred_sum_fast,
                &mut self.cal_acc_sum_fast,
            )
        } else {
            (
                &mut self.slot_succ,
                &mut self.slot_tries,
                &mut self.cal_pred_sum,
                &mut self.cal_acc_sum,
            )
        };
        for i in 0..tested {
            let y = if i < accepted { 1.0 } else { 0.0 };
            slot_succ[i] = 0.94 * slot_succ[i] + y;
            slot_tries[i] = 0.94 * slot_tries[i] + 1.0;
            if has_conf_head {
                let c = (confs[i] as f64).clamp(0.01, 0.999);
                *cal_pred = 0.98 * *cal_pred + c;
                *cal_acc = 0.98 * *cal_acc + y;
            }
        }
    }

    /// Choose optimal draft count `k* in 0..=confs.len()` maximizing steady-state tokens/ms:
    ///   `k* = argmax_k (1 + sum_{i=1}^k S_i) / (T_draft + V(k + 1, 0))`.
    pub fn choose_k(&self, confs: &[f32], has_conf_head: bool) -> usize {
        self.choose_k_for(confs, has_conf_head, false)
    }

    /// Mode-separated variant of [`Self::choose_k`].
    pub fn choose_k_for(&self, confs: &[f32], has_conf_head: bool, fast: bool) -> usize {
        let max_k = confs.len().min(SPEC_TREE_MAX_VERIFY - 1);
        if max_k == 0 {
            return 0;
        }
        let (slot_succ, slot_tries, cal_pred, cal_acc) = if fast {
            (
                &self.slot_succ_fast,
                &self.slot_tries_fast,
                self.cal_pred_sum_fast,
                self.cal_acc_sum_fast,
            )
        } else {
            (
                &self.slot_succ,
                &self.slot_tries,
                self.cal_pred_sum,
                self.cal_acc_sum,
            )
        };
        let cal = if has_conf_head {
            (cal_acc / cal_pred.max(1e-6)).clamp(0.92, 1.15)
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
                (slot_succ[k - 1] / slot_tries[k - 1].max(1e-6)).clamp(0.0, 1.0)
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

    /// Expected throughput delta (`tok/ms`) from adding a node with calibrated joint survival
    /// `delta_toks` and marginal verify latency `delta_ms` to a prefix currently expecting
    /// `exp_tokens` tokens in `exp_ms` milliseconds.
    #[inline]
    pub fn marginal_value_gain(
        exp_tokens: f64,
        exp_ms: f64,
        delta_toks: f64,
        delta_ms: f64,
    ) -> f64 {
        let base_ms = exp_ms.max(1e-3);
        let cur_rate = exp_tokens / base_ms;
        let new_rate = (exp_tokens + delta_toks) / (base_ms + delta_ms.max(0.0));
        new_rate - cur_rate
    }

    /// Online confidence calibration factor (`cal_acc / cal_pred`, clamped to `[0.85, 1.15]`).
    #[inline]
    pub fn calibration_factor(&self, has_conf_head: bool) -> f64 {
        self.calibration_factor_for(has_conf_head, false)
    }

    /// Mode-separated online confidence calibration factor (`fast = false` strict, `true` fast).
    #[inline]
    pub fn calibration_factor_for(&self, has_conf_head: bool, fast: bool) -> f64 {
        if has_conf_head {
            let (acc, pred) = if fast {
                (self.cal_acc_sum_fast, self.cal_pred_sum_fast)
            } else {
                (self.cal_acc_sum, self.cal_pred_sum)
            };
            (acc / pred.max(1e-6)).clamp(0.85, 1.15)
        } else {
            1.0
        }
    }

    /// Update online confidence calibration from an executed tree verify step:
    /// along the accepted root-to-node path `path[0..commit_m]`, each visited parent `u` with
    /// surviving children in `1..active` forms one Bernoulli trial with predicted acceptance
    /// `sum_{c: parent(c)==u} P(c | u)` and outcome `1.0` if `u` has a child on `path`, else `0.0`.
    pub fn observe_tree_acceptance(
        &mut self,
        tree: &DsparkTreeDraft,
        path: &[usize],
        active: usize,
        has_conf_head: bool,
    ) {
        self.observe_tree_acceptance_for(tree, path, active, has_conf_head, false);
    }

    /// Mode-separated variant of [`Self::observe_tree_acceptance`].
    pub fn observe_tree_acceptance_for(
        &mut self,
        tree: &DsparkTreeDraft,
        path: &[usize],
        active: usize,
        has_conf_head: bool,
        fast: bool,
    ) {
        self.observe_tree_acceptance_raw_for(
            &tree.parents[..tree.len],
            &tree.raw_survivals[..tree.len],
            &tree.survivals[..tree.len],
            path,
            active,
            has_conf_head,
            fast,
        );
    }

    /// Generic online tree acceptance calibration over slice views (`parents`, `raw_survivals`,
    /// `survivals`) usable by both `DsparkDriver` and `DFlash2Driver`.
    pub fn observe_tree_acceptance_raw(
        &mut self,
        parents: &[i32],
        raw_survivals: &[f32],
        survivals: &[f32],
        path: &[usize],
        active: usize,
        has_conf_head: bool,
    ) {
        self.observe_tree_acceptance_raw_for(
            parents,
            raw_survivals,
            survivals,
            path,
            active,
            has_conf_head,
            false,
        );
    }

    /// Mode-separated variant of [`Self::observe_tree_acceptance_raw`].
    #[allow(clippy::too_many_arguments)]
    pub fn observe_tree_acceptance_raw_for(
        &mut self,
        parents: &[i32],
        raw_survivals: &[f32],
        survivals: &[f32],
        path: &[usize],
        active: usize,
        has_conf_head: bool,
        fast: bool,
    ) {
        if !has_conf_head || path.is_empty() || active <= 1 {
            return;
        }
        let (cal_pred, cal_acc) = if fast {
            (&mut self.cal_pred_sum_fast, &mut self.cal_acc_sum_fast)
        } else {
            (&mut self.cal_pred_sum, &mut self.cal_acc_sum)
        };
        let n = active.min(parents.len());
        for (step, &u) in path.iter().enumerate() {
            if u >= n {
                continue;
            }
            let parent_s = if raw_survivals[u] > 0.0 {
                raw_survivals[u] as f64
            } else {
                survivals[u] as f64
            };
            if parent_s <= 1e-6 {
                continue;
            }
            let mut sum_cond = 0.0f64;
            let mut has_child = false;
            for c in (u + 1)..n {
                if parents[c] == u as i32 {
                    has_child = true;
                    let cs = if raw_survivals[c] > 0.0 {
                        raw_survivals[c] as f64
                    } else {
                        survivals[c] as f64
                    };
                    sum_cond += (cs / parent_s).clamp(0.0, 1.0);
                }
            }
            if !has_child {
                continue;
            }
            let y = if step + 1 < path.len() { 1.0 } else { 0.0 };
            let c = sum_cond.clamp(0.01, 0.999);
            *cal_pred = 0.98 * *cal_pred + c;
            *cal_acc = 0.98 * *cal_acc + y;
        }
    }

    /// Exact stack-allocated **Sequoia / OPT-Tree 2D Dynamic Programming** (`< 15 us`/step, ZERO
    /// heap allocations):
    ///
    /// Finds the connected rooted subtree `S ⊆ cand` (`0 ∈ S`, `1 <= |S| <= max_verify <= 16`)
    /// maximizing exact steady-state throughput under the concave MoE expert-union verify model:
    ///   `TPS(S) = (sum_{u in S} w[u]) / (T_draft(S) + V_concave(|S|, sib(S)))`
    /// where `T_draft(S) = draft_ms` for Block-1-only subtrees (`S ⊆ 0..cand.block2_start`), and
    /// `T_draft(S) = draft_ms + extra_draft_ms` ONLY for subtrees that include Block-2 nodes!
    ///
    /// State per node `u`: `dp[u][sz][sib]` = maximum expected accepted tokens of a connected
    /// subtree rooted at `u` of size `sz` containing `sib` sibling edges (`0 <= sib <= sz - 2`).
    /// Exact additivity: merging non-empty child `c` (`sz_c >= 1`) into `u` adds `+1` sibling edge
    /// iff `u` already has `>= 1` chosen child (`sz_u >= 2`).
    pub fn select_optimal_subtree_2d(
        &self,
        cand: &CandidateTree,
        max_verify: usize,
        cal: f64,
        extra_draft_ms: f64,
    ) -> SelectedTree {
        self.select_optimal_subtree_2d_with_npu(cand, max_verify, cal, extra_draft_ms, None)
    }

    /// Like [`Self::select_optimal_subtree_2d`], with optional piecewise Hexagon HMX flat-tile
    /// verify pricing `npu_cost = Some((npu_cm, min_t))`: sizes `sz < min_t` are priced on `self`
    /// (CPU) while sizes `sz >= min_t` are priced on `npu_cm` (flat 32-row HMX tile), allowing
    /// Tree-DP to jump cleanly into the HMX sweet spot (`T = 6..16`).
    pub fn select_optimal_subtree_2d_with_npu(
        &self,
        cand: &CandidateTree,
        max_verify: usize,
        cal: f64,
        extra_draft_ms: f64,
        npu_cost: Option<(&SpecCostModel, usize)>,
    ) -> SelectedTree {
        let n = cand.len.min(TREE_DP_MAX_CAND);
        let t_draft_b1 = npu_cost
            .map_or(self.draft_ms, |(nc, _)| nc.draft_ms)
            .max(0.1);
        let extra = extra_draft_ms.max(0.0);
        let b2_start = cand.block2_start.min(n);

        if extra <= 0.0 || b2_start >= n {
            return self
                .select_optimal_subtree_2d_raw(cand, n, max_verify, cal, t_draft_b1, npu_cost);
        }

        // Exact piecewise draft-cost optimization:
        // 1. Optimal Block-1-only subtree (prefix `0..b2_start`), charged ONLY `draft_ms`.
        // 2. Optimal full subtree (`0..n`), charged `draft_ms + extra_draft_ms`.
        // Any Block-1-only subtree in (2) has strictly lower TPS than in (1), so if (2) beats (1)
        // it is mathematically guaranteed to include at least one Block-2 node AND beat Block-1!
        let best_b1 = self
            .select_optimal_subtree_2d_raw(cand, b2_start, max_verify, cal, t_draft_b1, npu_cost);
        let best_b2 = self.select_optimal_subtree_2d_raw(
            cand,
            n,
            max_verify,
            cal,
            t_draft_b1 + extra,
            npu_cost,
        );
        if best_b2.tps > best_b1.tps + 1e-12 {
            best_b2
        } else {
            best_b1
        }
    }

    /// Exact Sequoia / OPT-Tree 2D Tree-DP with an explicit draft cost `draft_ms` (e.g. `0.0`
    /// for zero-neural `DraftArm::CheapTree` built from SAM + WorkspaceSam + N-gram + Ouroboros +
    /// TokenRecycler hints).
    pub fn select_optimal_subtree_2d_with_draft_ms(
        &self,
        cand: &CandidateTree,
        max_verify: usize,
        cal: f64,
        draft_ms: f64,
    ) -> SelectedTree {
        let n = cand.len.min(TREE_DP_MAX_CAND);
        self.select_optimal_subtree_2d_raw(cand, n, max_verify, cal, draft_ms.max(0.0), None)
    }

    #[expect(clippy::needless_range_loop)]
    fn select_optimal_subtree_2d_raw(
        &self,
        cand: &CandidateTree,
        n: usize,
        max_verify: usize,
        cal: f64,
        t_draft: f64,
        npu_cost: Option<(&SpecCostModel, usize)>,
    ) -> SelectedTree {
        const MAX_B: usize = SPEC_TREE_MAX_VERIFY;
        const NEG_INF: f32 = f32::NEG_INFINITY;

        let n = n.min(cand.len).min(TREE_DP_MAX_CAND);
        let budget = self.recommended_width_cap_expert_bytes(cand, n, max_verify, cal);
        let mut out = SelectedTree::default();
        if n == 0 {
            return out;
        }
        out.tokens[0] = cand.tokens[0];
        out.parents[0] = -1;
        out.depth[0] = 0;
        out.survivals[0] = 1.0;
        out.raw_survivals[0] = 1.0;
        out.len = 1;

        let v1 = self.predict_verify_tree_ms(1, 0);
        out.expected_tokens = 1.0;
        out.expected_ms = t_draft + v1;
        out.tps = 1.0 / out.expected_ms;
        if n == 1 || budget == 1 {
            return out;
        }

        // 1. Build CSR child adjacency list on stack (65 bytes).
        let mut deg = [0u8; TREE_DP_MAX_CAND];
        for c in 1..n {
            let p = cand.parents[c];
            if p >= 0 && (p as usize) < c {
                deg[p as usize] += 1;
            }
        }
        let mut child_start = [0u8; TREE_DP_MAX_CAND + 1];
        for u in 0..n {
            child_start[u + 1] = child_start[u] + deg[u];
        }
        let mut child_list = [0u8; TREE_DP_MAX_CAND];
        let mut cursor = child_start;
        for c in 1..n {
            let p = cand.parents[c];
            if p >= 0 && (p as usize) < c {
                let pu = p as usize;
                let pos = cursor[pu] as usize;
                child_list[pos] = c as u8;
                cursor[pu] += 1;
            }
        }

        // 2. Stack-allocated 2D DP tables (`dp[u][sz][sib]`) + 1-byte choice backpointers
        //    `choice[edge][new_sz][new_sib] = (sz_c << 4) | sib_c` (`0` means child skipped).
        let mut dp = [[[NEG_INF; MAX_B]; MAX_B + 1]; TREE_DP_MAX_CAND];
        let mut choice = [[[0u8; MAX_B]; MAX_B + 1]; TREE_DP_MAX_CAND];
        let mut max_sz = [1u8; TREE_DP_MAX_CAND];
        let mut max_sib = [0u8; TREE_DP_MAX_CAND];
        let mut next_dp = [[NEG_INF; MAX_B]; MAX_B + 1];

        for u in (0..n).rev() {
            let wu = if u == 0 {
                1.0f32
            } else {
                (cand.raw_survivals[u] as f64 * cal).clamp(0.0, 1.0) as f32
            };
            dp[u][1][0] = wu;
            let mut cur_sz = 1usize;
            let mut cur_sib = 0usize;

            let e0 = child_start[u] as usize;
            let e1 = child_start[u + 1] as usize;
            for e in e0..e1 {
                let c = child_list[e] as usize;
                let c_max_sz = max_sz[c] as usize;
                let c_max_sib = max_sib[c] as usize;
                let new_max_sz = (cur_sz + c_max_sz).min(budget);
                let new_max_sib = (cur_sib + c_max_sib + usize::from(cur_sz >= 2))
                    .min(new_max_sz.saturating_sub(2));

                // Initialize `next_dp` with the "skip child c" choice (`choice = 0`).
                for sz in 1..=new_max_sz {
                    let lim_s = sz.saturating_sub(2).min(new_max_sib);
                    for s in 0..=lim_s {
                        next_dp[sz][s] = if sz <= cur_sz && s <= cur_sib {
                            dp[u][sz][s]
                        } else {
                            NEG_INF
                        };
                        choice[e][sz][s] = 0;
                    }
                }

                // Merge every reachable `(sz_u, s_u)` with every reachable `(sz_c, s_c)`.
                for sz_u in 1..=cur_sz {
                    let add_sib = usize::from(sz_u >= 2);
                    let lim_su = sz_u.saturating_sub(2).min(cur_sib);
                    let max_take_c = c_max_sz.min(budget - sz_u);
                    if max_take_c == 0 {
                        continue;
                    }
                    for s_u in 0..=lim_su {
                        let base_v = dp[u][sz_u][s_u];
                        if base_v == NEG_INF {
                            continue;
                        }
                        for sz_c in 1..=max_take_c {
                            let nsz = sz_u + sz_c;
                            let lim_sc = sz_c.saturating_sub(2).min(c_max_sib);
                            for s_c in 0..=lim_sc {
                                let cv = dp[c][sz_c][s_c];
                                if cv == NEG_INF {
                                    continue;
                                }
                                let nsib = s_u + s_c + add_sib;
                                let val = base_v + cv;
                                if val > next_dp[nsz][nsib] {
                                    next_dp[nsz][nsib] = val;
                                    choice[e][nsz][nsib] = ((sz_c as u8) << 4) | (s_c as u8);
                                }
                            }
                        }
                    }
                }

                for sz in 1..=new_max_sz {
                    let lim_s = sz.saturating_sub(2).min(new_max_sib);
                    for s in 0..=lim_s {
                        dp[u][sz][s] = next_dp[sz][s];
                    }
                }
                cur_sz = new_max_sz;
                cur_sib = new_max_sib;
            }
            max_sz[u] = cur_sz as u8;
            max_sib[u] = cur_sib as u8;
        }

        // 3. Pick `(best_sz, best_sib)` maximizing exact `dp[0][sz][sib] / (T_draft + V(sz, sib))`.
        let mut best_sz = 1usize;
        let mut best_sib = 0usize;
        let mut best_exp = 1.0f64;
        let mut best_ms = t_draft + v1;
        let mut best_tps = best_exp / best_ms;
        let root_max_sz = max_sz[0] as usize;
        let root_max_sib = max_sib[0] as usize;

        for sz in 1..=root_max_sz {
            let lim_s = sz.saturating_sub(2).min(root_max_sib);
            for s in 0..=lim_s {
                let exp_v = dp[0][sz][s];
                if exp_v == NEG_INF {
                    continue;
                }
                let exp_toks = exp_v as f64;
                let v_ms = match npu_cost {
                    Some((nc, min_t)) if sz >= min_t => nc.predict_verify_tree_ms(sz, s),
                    _ => self.predict_verify_tree_ms(sz, s),
                };
                let eff_ms = t_draft + v_ms;
                let tps = exp_toks / eff_ms.max(1e-3);
                if tps > best_tps + 1e-12
                    || ((tps - best_tps).abs() <= 1e-12
                        && (s < best_sib || (s == best_sib && sz < best_sz)))
                {
                    best_tps = tps;
                    best_sz = sz;
                    best_sib = s;
                    best_exp = exp_toks;
                    best_ms = eff_ms;
                }
            }
        }

        // 4. Exact top-down reconstruction of the optimal node subset.
        let mut selected = [false; TREE_DP_MAX_CAND];
        let mut stack = [(0u8, 0u8, 0u8); MAX_B];
        let mut sp = 1usize;
        stack[0] = (0, best_sz as u8, best_sib as u8);
        selected[0] = true;

        while sp > 0 {
            sp -= 1;
            let (u_u8, sz_u8, sib_u8) = stack[sp];
            let u = u_u8 as usize;
            let mut rem_sz = sz_u8 as usize;
            let mut rem_sib = sib_u8 as usize;
            let e0 = child_start[u] as usize;
            let e1 = child_start[u + 1] as usize;
            for e in (e0..e1).rev() {
                let code = choice[e][rem_sz][rem_sib];
                if code != 0 {
                    let sz_c = (code >> 4) as usize;
                    let sib_c = (code & 0x0f) as usize;
                    let c = child_list[e] as usize;
                    selected[c] = true;
                    if sp < MAX_B {
                        stack[sp] = (c as u8, sz_c as u8, sib_c as u8);
                        sp += 1;
                    }
                    let prev_sz = rem_sz - sz_c;
                    let delta_sib = usize::from(prev_sz >= 2);
                    rem_sz = prev_sz;
                    rem_sib = rem_sib - sib_c - delta_sib;
                }
            }
        }

        // 5. Emit selected nodes in strictly topological + non-increasing survival order so every
        //    prefix `0..k` is valid for mid-verify lane dropping!
        let mut placed = [false; TREE_DP_MAX_CAND];
        let mut cand_to_out = [-1i32; TREE_DP_MAX_CAND];
        placed[0] = true;
        cand_to_out[0] = 0;
        let mut out_len = 1usize;

        while out_len < best_sz {
            let mut best_u = None;
            let mut best_rs = f32::NEG_INFINITY;
            let mut best_d = u8::MAX;
            for u in 1..n {
                if !selected[u] || placed[u] {
                    continue;
                }
                let p = cand.parents[u] as usize;
                if cand_to_out[p] < 0 {
                    continue;
                }
                let rs = cand.raw_survivals[u];
                let d = cand.depth[u];
                let better = rs > best_rs + 1e-7 || ((rs - best_rs).abs() <= 1e-7 && d < best_d);
                if better {
                    best_u = Some(u);
                    best_rs = rs;
                    best_d = d;
                }
            }
            let Some(u) = best_u else {
                break;
            };
            let par_out = cand_to_out[cand.parents[u] as usize];
            let rs = cand.raw_survivals[u];
            let surv = rs
                .min(out.survivals[out_len - 1])
                .min(out.survivals[par_out as usize]);
            out.tokens[out_len] = cand.tokens[u];
            out.parents[out_len] = par_out;
            out.depth[out_len] = out.depth[par_out as usize] + 1;
            out.raw_survivals[out_len] = rs;
            out.survivals[out_len] = surv;
            placed[u] = true;
            cand_to_out[u] = out_len as i32;
            out_len += 1;
        }

        out.len = out_len;
        out.n_siblings = Self::count_tree_siblings(&out.parents[..out_len]);
        out.expected_tokens = best_exp;
        out.expected_ms = best_ms;
        out.tps = best_tps;
        out
    }

    /// Prune `tree` in-place to the throughput-optimal connected rooted subtree using exact
    /// Sequoia / OPT-Tree 2D Dynamic Programming over the calibrated concave MoE cost model.
    /// Returns the kept node count (`1..=old_len`).
    pub fn prune_tree(&self, tree: &mut DsparkTreeDraft, has_conf_head: bool) -> usize {
        let n = tree.len.min(MAX_LANES);
        if n <= 1 {
            return n;
        }
        let cand = CandidateTree::from_dspark_tree(tree);
        let cal = self.calibration_factor(has_conf_head);
        let sel = self.select_optimal_subtree_2d(&cand, n, cal, 0.0);
        *tree = sel.to_dspark_tree();
        tree.len
    }

    /// Prune a [`DFlash2TreeDraft`] in-place via exact 2D Tree-DP using true un-bonused
    /// `raw_survivals` (never overestimating sibling EV by +15%).
    pub fn prune_dflash2_tree(&self, tree: &mut DFlash2TreeDraft, has_conf_head: bool) -> usize {
        let n = tree.len.min(DFLASH2_MAX_TREE);
        if n <= 1 {
            return n;
        }
        let cand = CandidateTree::from_dflash2_tree(tree);
        let cal = self.calibration_factor(has_conf_head);
        let sel = self.select_optimal_subtree_2d(&cand, n, cal, 0.0);
        *tree = sel.to_dflash2_tree();
        tree.len
    }
}

/// Solve a tiny 3x3 linear system `A x = b` via Gaussian elimination with partial pivoting.
#[expect(clippy::needless_range_loop)]
fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..3 {
            let v = a[r][col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for r in (col + 1)..3 {
            let f = a[r][col] / diag;
            for c in col..3 {
                a[r][c] -= f * a[col][c];
            }
            b[r] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 3];
    for r in (0..3).rev() {
        let mut s = b[r];
        for c in (r + 1)..3 {
            s -= a[r][c] * x[c];
        }
        if a[r][r].abs() < 1e-12 {
            return None;
        }
        x[r] = s / a[r][r];
    }
    Some(x)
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
        self.try_draft_with_match_len(x_anchor, min_match, min_avail, max_draft, out)
            .is_some()
    }

    /// Like [`Self::try_draft`], returning `Some(match_len)` on hit so callers can calibrate
    /// empirical `LinearCopy` survival probabilities for Mid-Verify Lane Drop & Two-Wave `Head`.
    pub fn try_draft_with_match_len(
        &self,
        x_anchor: u32,
        min_match: usize,
        min_avail: usize,
        max_draft: usize,
        out: &mut Vec<u32>,
    ) -> Option<usize> {
        out.clear();
        let n = self.tokens.len();
        if n < min_match + min_avail || max_draft == 0 {
            return None;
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
            return None;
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
                        return Some(cur_len);
                    }
                }
            }
            if st.link <= 0 {
                break;
            }
            cur = st.link as usize;
            cur_len = self.states[cur].len as usize;
        }
        None
    }

    /// Query the longest suffix of an arbitrary `query` slice matching an earlier span in `tokens`
    /// (used for whitespace/indentation-normalized re-anchoring on warm code edits).
    pub fn try_draft_slice_with_match_len(
        &self,
        query: &[u32],
        min_match: usize,
        min_avail: usize,
        max_draft: usize,
        out: &mut Vec<u32>,
    ) -> Option<usize> {
        out.clear();
        let n = self.tokens.len();
        if query.is_empty() || n < min_match + min_avail || max_draft == 0 {
            return None;
        }
        let start = query.len().saturating_sub(SAM_QUERY_WINDOW);
        let mut v = 0usize;
        let mut l = 0usize;
        for &t in &query[start..] {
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
            return None;
        }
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
                        return Some(cur_len);
                    }
                }
            }
            if st.link <= 0 {
                break;
            }
            cur = st.link as usize;
            cur_len = self.states[cur].len as usize;
        }
        None
    }

    /// 1-token skip-anchor copy re-anchoring for warm code edits (identifier renames, literal
    /// edits, 1-token insertions/deletions):
    ///
    /// When raw exact SAM misses because a single token changed `s` (`>= min_right`) tokens ago,
    /// verifies at least `min_left` tokens immediately to the LEFT of the 1-token edit match the
    /// historical occurrence (substitution, insertion, or deletion) with `left + s >= min_total`
    /// and `>= min_avail` continuation tokens available. 100% lossless (target verifies all tokens).
    #[allow(clippy::too_many_arguments)]
    pub fn try_draft_reanchored(
        &self,
        x_anchor: u32,
        min_right: usize,
        min_left: usize,
        min_total: usize,
        min_avail: usize,
        max_draft: usize,
        out: &mut Vec<u32>,
    ) -> Option<usize> {
        out.clear();
        let n = self.tokens.len();
        let min_right = min_right.max(2);
        let min_left = min_left.max(2);
        if max_draft == 0 || n < min_right + min_left + min_avail {
            return None;
        }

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
        if l < min_right {
            return None;
        }

        let mut best: Option<(usize, usize, usize)> = None; // (total_match, ep, take)
        let mut cur = v;
        let mut cur_len = l;
        let mut steps = 0usize;
        while cur != 0 && cur_len >= min_right && steps < 6 {
            steps += 1;
            let st = &self.states[cur];
            // Live stream is `[self.tokens[0..n], x_anchor]` (virtual len `n + 1`).
            // The matched `cur_len`-token suffix covers virtual `[n + 1 - cur_len ..= n]`,
            // so the token immediately before the suffix in live stream is at `n - cur_len`.
            if cur_len > n {
                if st.link <= 0 {
                    break;
                }
                cur = st.link as usize;
                cur_len = self.states[cur].len as usize;
                continue;
            }
            let live_before = n - cur_len;
            for ep_u32 in [st.latest_end_pos, st.first_end_pos] {
                if ep_u32 == u32::MAX {
                    continue;
                }
                let ep = ep_u32 as usize;
                if ep + 1 >= n || ep < cur_len {
                    continue;
                }
                let avail = n - (ep + 1);
                if avail < min_avail {
                    continue;
                }
                let hist_before = ep - cur_len;
                // Test 1-token substitution, 1-token insertion in live, and 1-token deletion in live.
                let alignments = [
                    // Substitution: skip 1 token in both history and live.
                    (hist_before.checked_sub(1), live_before.checked_sub(1)),
                    // Insertion in live: skip 1 token in live only.
                    (Some(hist_before), live_before.checked_sub(1)),
                    // Deletion in live: skip 1 token in history only.
                    (hist_before.checked_sub(1), Some(live_before)),
                ];
                for (hi_opt, li_opt) in alignments {
                    let (Some(mut hi), Some(mut li)) = (hi_opt, li_opt) else {
                        continue;
                    };
                    if hi == li {
                        continue;
                    }
                    let mut left = 0usize;
                    while left < 16 && self.tokens[hi] == self.tokens[li] {
                        left += 1;
                        if hi == 0 || li == 0 {
                            break;
                        }
                        hi -= 1;
                        li -= 1;
                    }
                    let total = left + cur_len;
                    if left >= min_left && total >= min_total {
                        let take = avail.min(max_draft);
                        if best.is_none_or(|(bt, bep, _)| total > bt || (total == bt && ep > bep)) {
                            best = Some((total, ep, take));
                        }
                    }
                }
            }
            if st.link <= 0 {
                break;
            }
            cur = st.link as usize;
            cur_len = self.states[cur].len as usize;
        }
        if let Some((total, ep, take)) = best {
            out.extend_from_slice(&self.tokens[ep + 1..ep + 1 + take]);
            return Some(total);
        }
        None
    }

    /// Query up to `max_branches` distinct SAM / N-gram continuation chains of length `<= max_depth`
    /// for suffixes of `[tokens.., x_anchor]` with match length `>= min_match` (supporting
    /// `min_match >= 2`, i.e. bigram/trigram and longer verbatim matches in O(1) via suffix links).
    /// Returns `(match_len, continuation_tokens)` pairs ordered from longest/most-recent match
    /// downward, deduplicated by first continuation token. Zero allocations when no match exists.
    pub fn query_tree_branches(
        &self,
        x_anchor: u32,
        min_match: usize,
        max_branches: usize,
        max_depth: usize,
    ) -> Vec<(usize, Vec<u32>)> {
        let n = self.tokens.len();
        if min_match == 0 || max_branches == 0 || max_depth == 0 || n < min_match + 1 {
            return Vec::new();
        }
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
            return Vec::new();
        }
        let mut out: Vec<(usize, Vec<u32>)> = Vec::with_capacity(max_branches);
        let mut cur = v;
        let mut cur_len = l;
        while cur != 0 && cur_len >= min_match && out.len() < max_branches {
            let st = &self.states[cur];
            for ep_u32 in [st.latest_end_pos, st.first_end_pos] {
                if ep_u32 == u32::MAX || out.len() >= max_branches {
                    continue;
                }
                let ep = ep_u32 as usize;
                if ep + 1 >= n {
                    continue;
                }
                let take = (n - (ep + 1)).min(max_depth);
                let cand = &self.tokens[ep + 1..ep + 1 + take];
                if out.iter().any(|(_, prev)| prev.first() == cand.first()) {
                    continue;
                }
                out.push((cur_len, cand.to_vec()));
            }
            if st.link <= 0 {
                break;
            }
            cur = st.link as usize;
            cur_len = self.states[cur].len as usize;
        }
        out
    }
}

/// Calibrated edge survival probability for a SAM / N-gram continuation at chain step `step` (`0..`).
/// Conservative at `match_len == 2` so bigrams only fill spare/low-confidence tree slots and never
/// displace high-confidence neural depth-1/2 tokens; stronger at `match_len >= 3..5`.
#[inline]
fn sam_edge_prob(match_len: usize, step: usize) -> f32 {
    match match_len {
        0 | 1 => 0.0,
        2 => {
            if step == 0 {
                0.36
            } else {
                0.48
            }
        }
        3 => {
            if step == 0 {
                0.56
            } else {
                0.62
            }
        }
        4 => {
            if step == 0 {
                0.72
            } else {
                0.74
            }
        }
        _ => {
            if step == 0 {
                0.85
            } else {
                0.82
            }
        }
    }
}

/// Unified best-first tree node merger (zero heap allocations): fuses an existing neural verify
/// tree with up to 2 SAM / N-gram continuation branches (`match_len >= min_match`) into a single
/// connected rooted tree of `<= max_nodes` (`<= MAX_LANES`) nodes in strictly topological
/// (`parents[i] < i`) and non-increasing survival order.
///
/// - When SAM/N-gram agrees with an existing neural node `(parent, tok)`, boosts that node's
///   survival via noisy-OR and continues grafting downstream SAM tokens onto it.
/// - When SAM/N-gram disagrees, inserts it as a sibling branch competing cleanly by survival.
/// - Returns the number of SAM/N-gram tokens that entered or boosted the unified tree (`0` on miss).
#[allow(clippy::too_many_arguments)]
fn merge_sam_into_unified_tree(
    sam: &SuffixAutomaton,
    x_anchor: u32,
    min_match: usize,
    max_nodes: usize,
    tokens: &mut [u32],
    parents: &mut [i32],
    depth: &mut [u8],
    survivals: &mut [f32],
    mut raw_survivals: Option<&mut [f32]>,
    len: &mut usize,
) -> usize {
    let cap = tokens.len();
    let max_nodes = max_nodes.clamp(1, cap);
    if max_nodes <= 1 || *len == 0 || min_match < 2 {
        return 0;
    }
    let branches = sam.query_tree_branches(x_anchor, min_match, 2, max_nodes - 1);
    if branches.is_empty() {
        return 0;
    }

    const POOL_CAP: usize = 48;
    #[derive(Clone, Copy)]
    struct PoolNode {
        tok: u32,
        parent: i32,
        depth: u8,
        prio: f32,
        raw_s: f32,
        from_neural: bool,
    }
    let mut pool = [PoolNode {
        tok: 0,
        parent: -1,
        depth: 0,
        prio: 0.0,
        raw_s: 0.0,
        from_neural: false,
    }; POOL_CAP];
    let n_orig = (*len).min(max_nodes).min(POOL_CAP);
    let mut p_len = n_orig;
    for i in 0..n_orig {
        let raw_s = raw_survivals.as_deref().map_or(survivals[i], |r| r[i]);
        pool[i] = PoolNode {
            tok: tokens[i],
            parent: parents[i],
            depth: depth[i],
            prio: survivals[i],
            raw_s,
            from_neural: true,
        };
    }

    let mut sam_hits = 0usize;
    for (match_len, chain) in &branches {
        let mut cur_parent = 0usize;
        for (step, &tok) in chain.iter().enumerate() {
            let edge_p = sam_edge_prob(*match_len, step);
            let par = pool[cur_parent];
            if (par.depth as usize) + 1 >= max_nodes {
                break;
            }
            let cand_raw = (par.raw_s * edge_p).min(par.raw_s);
            let cand_prio = (par.prio * edge_p).min(par.prio);
            // Check if `(cur_parent, tok)` already exists in pool.
            let mut found = None;
            for (idx, node) in pool.iter().enumerate().take(p_len).skip(1) {
                if node.parent == cur_parent as i32 && node.tok == tok {
                    found = Some(idx);
                    break;
                }
            }
            if let Some(idx) = found {
                // Synergy boost: neural + SAM agreement increases survival (clamped <= parent).
                let boosted_prio =
                    (1.0 - (1.0 - pool[idx].prio) * (1.0 - edge_p * 0.5)).min(par.prio);
                let boosted_raw =
                    (1.0 - (1.0 - pool[idx].raw_s) * (1.0 - edge_p * 0.5)).min(par.raw_s);
                pool[idx].prio = pool[idx].prio.max(boosted_prio);
                pool[idx].raw_s = pool[idx].raw_s.max(boosted_raw);
                cur_parent = idx;
                sam_hits += 1;
            } else if p_len < POOL_CAP {
                let idx = p_len;
                pool[idx] = PoolNode {
                    tok,
                    parent: cur_parent as i32,
                    depth: par.depth + 1,
                    prio: cand_prio,
                    raw_s: cand_raw,
                    from_neural: false,
                };
                p_len += 1;
                cur_parent = idx;
                sam_hits += 1;
            } else {
                break;
            }
        }
    }

    // Best-first selection from `pool[0..p_len]` preserving strict topological + non-increasing order.
    let mut picked = [false; POOL_CAP];
    let mut pool_to_out = [-1i32; POOL_CAP];
    picked[0] = true;
    pool_to_out[0] = 0;

    let mut out_len = 1usize;
    tokens[0] = x_anchor;
    parents[0] = -1;
    depth[0] = 0;
    survivals[0] = 1.0;
    if let Some(rs) = raw_survivals.as_deref_mut() {
        rs[0] = 1.0;
    }

    while out_len < max_nodes {
        let mut best_idx = None;
        let mut best_prio = f32::NEG_INFINITY;
        let mut best_neural = false;
        let mut best_depth = u8::MAX;
        for (i, node) in pool.iter().enumerate().take(p_len).skip(1) {
            if picked[i] {
                continue;
            }
            let par_out = pool_to_out[node.parent as usize];
            if par_out < 0 {
                continue;
            }
            let better = node.prio > best_prio + 1e-6
                || ((node.prio - best_prio).abs() <= 1e-6
                    && ((node.from_neural && !best_neural)
                        || (node.from_neural == best_neural && node.depth < best_depth)));
            if better {
                best_idx = Some(i);
                best_prio = node.prio;
                best_neural = node.from_neural;
                best_depth = node.depth;
            }
        }
        let Some(bi) = best_idx else {
            break;
        };
        let node = pool[bi];
        let par_out = pool_to_out[node.parent as usize];
        let prev_s = survivals[out_len - 1];
        let s = node.prio.min(prev_s).min(survivals[par_out as usize]);
        let r = if let Some(rs) = raw_survivals.as_deref() {
            node.raw_s.min(rs[par_out as usize])
        } else {
            s
        };
        tokens[out_len] = node.tok;
        parents[out_len] = par_out;
        depth[out_len] = depth[par_out as usize] + 1;
        survivals[out_len] = s;
        if let Some(rs) = raw_survivals.as_deref_mut() {
            rs[out_len] = r;
        }
        picked[bi] = true;
        pool_to_out[bi] = out_len as i32;
        out_len += 1;
    }
    *len = out_len;
    sam_hits
}

/// Merge SAM (`min_match >= 2`) + N-gram continuation branches into a [`DsparkTreeDraft`]
/// into a unified lossless best-first tree (`<= max_nodes <= MAX_LANES`).
pub fn merge_sam_into_dspark_tree(
    sam: &SuffixAutomaton,
    x_anchor: u32,
    min_match: usize,
    max_nodes: usize,
    tree: &mut DsparkTreeDraft,
) -> usize {
    merge_sam_into_unified_tree(
        sam,
        x_anchor,
        min_match,
        max_nodes,
        &mut tree.tokens,
        &mut tree.parents,
        &mut tree.depth,
        &mut tree.survivals,
        Some(&mut tree.raw_survivals),
        &mut tree.len,
    )
}

/// Merge SAM (`min_match >= 2`) + N-gram continuation branches into a [`DFlash2TreeDraft`]
/// into a unified lossless best-first tree (`<= max_nodes <= DFLASH2_MAX_BLOCK`), solving
/// `swa=2048` long-context blindness with 0.00 ms overhead on SAM misses.
pub fn merge_sam_into_dflash2_tree(
    sam: &SuffixAutomaton,
    x_anchor: u32,
    min_match: usize,
    max_nodes: usize,
    tree: &mut DFlash2TreeDraft,
) -> usize {
    merge_sam_into_unified_tree(
        sam,
        x_anchor,
        min_match,
        max_nodes,
        &mut tree.tokens,
        &mut tree.parents,
        &mut tree.depth,
        &mut tree.survivals,
        Some(&mut tree.raw_survivals),
        &mut tree.len,
    )
}

/// Merge SAM (`min_match >= 2`) + N-gram continuation branches into a [`CandidateTree`]
/// before 2D Tree-DP selection (`<= max_nodes <= TREE_DP_MAX_CAND`).
pub fn merge_sam_into_candidate_tree(
    sam: &SuffixAutomaton,
    x_anchor: u32,
    min_match: usize,
    max_nodes: usize,
    tree: &mut CandidateTree,
) -> usize {
    let mut surv = tree.raw_survivals;
    merge_sam_into_unified_tree(
        sam,
        x_anchor,
        min_match,
        max_nodes.min(TREE_DP_MAX_CAND),
        &mut tree.tokens,
        &mut tree.parents,
        &mut tree.depth,
        &mut surv,
        Some(&mut tree.raw_survivals),
        &mut tree.len,
    )
}

/// Extract the single highest-expected-tokens root-to-leaf linear chain from a `CandidateTree`
/// (used when `CheapTree` runs on recurrent targets where branching `verify_tree` is unsupported).
fn restrict_candidate_to_linear(cand: &CandidateTree) -> CandidateTree {
    if cand.len <= 1 {
        return *cand;
    }
    let n = cand.len.min(TREE_DP_MAX_CAND);
    let mut best_leaf = 0usize;
    let mut best_sum = 1.0f32;
    let mut path_sum = [0.0f32; TREE_DP_MAX_CAND];
    path_sum[0] = 1.0;
    for i in 1..n {
        let p = cand.parents[i];
        if p >= 0 && (p as usize) < i {
            path_sum[i] = path_sum[p as usize] + cand.raw_survivals[i];
            if path_sum[i] > best_sum {
                best_sum = path_sum[i];
                best_leaf = i;
            }
        }
    }
    let mut chain = [0usize; TREE_DP_MAX_CAND];
    let mut clen = 0usize;
    let mut cur = best_leaf;
    while cur > 0 && clen < TREE_DP_MAX_CAND {
        chain[clen] = cur;
        clen += 1;
        let p = cand.parents[cur];
        if p < 0 {
            break;
        }
        cur = p as usize;
    }
    let mut out = CandidateTree::root_only(cand.tokens[0]);
    let mut par = 0usize;
    for idx in chain[..clen].iter().rev().copied() {
        if let Some(new_i) = out.push(par, cand.tokens[idx], cand.raw_survivals[idx]) {
            par = new_i;
        }
    }
    out
}

/// Merge external `(match_len, tokens)` history chains (e.g. cross-turn `WorkspaceSam` branches)
/// into a [`CandidateTree`] before exact Sequoia 2D Tree-DP (`<= max_nodes <= TREE_DP_MAX_CAND`).
pub fn merge_external_hints_into_candidate_tree(
    hints: &[(usize, &[u32])],
    max_nodes: usize,
    tree: &mut CandidateTree,
) -> usize {
    merge_hints(hints, max_nodes, tree, |_, _| {})
}

// Report provenance while interning edges so Horizon need not walk the trie twice.
fn merge_hints(
    hints: &[(usize, &[u32])],
    max_nodes: usize,
    tree: &mut CandidateTree,
    mut visit: impl FnMut(usize, usize),
) -> usize {
    let cap = max_nodes.clamp(1, TREE_DP_MAX_CAND);
    if tree.len == 0 || hints.is_empty() || cap <= 1 {
        return 0;
    }
    let mut added = 0usize;
    for &(match_len, chain) in hints {
        let mut cur = 0usize;
        for (step, &tok) in chain.iter().enumerate() {
            let edge_p = sam_edge_prob(match_len, step);
            if edge_p <= 0.0 || (tree.depth[cur] as usize) + 1 >= SPEC_TREE_MAX_VERIFY {
                break;
            }
            let cand_s = (tree.raw_survivals[cur] * edge_p).min(tree.raw_survivals[cur]);
            let mut found = None;
            for v in 1..tree.len {
                if tree.parents[v] == cur as i32 && tree.tokens[v] == tok {
                    found = Some(v);
                    break;
                }
            }
            if let Some(v) = found {
                let boosted = (1.0 - (1.0 - tree.raw_survivals[v]) * (1.0 - edge_p * 0.5))
                    .min(tree.raw_survivals[cur]);
                if boosted > tree.raw_survivals[v] {
                    tree.raw_survivals[v] = boosted;
                    added += 1;
                }
                cur = v;
                visit(cur, match_len);
            } else if tree.len < cap {
                if let Some(idx) = tree.push(cur, tok, cand_s) {
                    cur = idx;
                    visit(cur, match_len);
                    added += 1;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
    }
    added
}

/// Compact description of a single-token whitespace/indentation piece (`"\n   "`, `"    "`,
/// `"\n\t"`, etc.) for indentation-aware copy re-anchoring on warm code edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IndentSpec {
    has_nl: bool,
    is_tab: bool,
    count: u8,
}

/// Lightweight (`< 2 KiB`) tokenizer-derived indentation token mapper that enables `SAM` /
/// `WorkspaceSam` to re-anchor immediately across re-indented code blocks (`    ` -> `        `
/// or `\t` -> `\t\t`, including BPE leading-space-absorbed indents like `"\n   "` + `" let"`),
/// and translates subsequent indent tokens inside the drafted continuation!
#[derive(Clone, Debug, Default)]
pub struct IndentReanchorTable {
    tok_to_spec: HashMap<u32, IndentSpec>,
    /// `[has_nl as usize][is_tab as usize][count]` -> single token ID if present in vocab.
    spec_to_tok: [[[Option<u32>; 17]; 2]; 2],
}

impl IndentReanchorTable {
    /// Build from any single-token encoder closure `encode_single(piece) -> Option<token_id>`
    /// (returns `Some(id)` iff `piece` encodes to exactly 1 token).
    pub fn from_encoder(mut encode_single: impl FnMut(&str) -> Option<u32>) -> Self {
        let mut t = Self::default();
        let mut register = |s: &str, spec: IndentSpec| {
            if let Some(id) = encode_single(s) {
                let nl = usize::from(spec.has_nl);
                let tb = usize::from(spec.is_tab);
                let c = (spec.count as usize).min(16);
                if t.spec_to_tok[nl][tb][c].is_none() {
                    t.spec_to_tok[nl][tb][c] = Some(id);
                    t.tok_to_spec.entry(id).or_insert(spec);
                }
            }
        };
        // Newline + 0..=16 spaces (covers both `\n    ` and BPE-absorbed `\n   ` before ` let`).
        for n in 0usize..=16 {
            let mut s = String::with_capacity(1 + n);
            s.push('\n');
            for _ in 0..n {
                s.push(' ');
            }
            register(
                &s,
                IndentSpec {
                    has_nl: true,
                    is_tab: false,
                    count: n as u8,
                },
            );
        }
        // Pure spaces 2..=16 (inline indent / continuation; exclude single space `" "`!).
        for n in 2usize..=16 {
            let s = " ".repeat(n);
            register(
                &s,
                IndentSpec {
                    has_nl: false,
                    is_tab: false,
                    count: n as u8,
                },
            );
        }
        // Newline + 1..=4 tabs and pure 1..=4 tabs.
        for n in 1usize..=4 {
            let mut s = String::with_capacity(1 + n);
            s.push('\n');
            for _ in 0..n {
                s.push('\t');
            }
            register(
                &s,
                IndentSpec {
                    has_nl: true,
                    is_tab: true,
                    count: n as u8,
                },
            );
            let st = "\t".repeat(n);
            register(
                &st,
                IndentSpec {
                    has_nl: false,
                    is_tab: true,
                    count: n as u8,
                },
            );
        }
        t
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tok_to_spec.is_empty()
    }

    #[inline]
    pub fn is_indent(&self, tok: u32) -> bool {
        self.tok_to_spec.contains_key(&tok)
    }

    /// Shift an indent token by `(delta_spaces, delta_tabs)` within the same newline/tab class.
    #[inline]
    pub fn shift_token(&self, tok: u32, delta_spaces: i32, delta_tabs: i32) -> Option<u32> {
        let spec = *self.tok_to_spec.get(&tok)?;
        let (delta, max_c) = if spec.is_tab {
            (delta_tabs, 4i32)
        } else {
            (delta_spaces, 16i32)
        };
        if delta == 0 {
            return Some(tok);
        }
        let min_c = if spec.has_nl && !spec.is_tab {
            0i32
        } else if !spec.has_nl && !spec.is_tab {
            2i32
        } else {
            1i32
        };
        let next_c = spec.count as i32 + delta;
        if next_c < min_c || next_c > max_c {
            return None;
        }
        self.spec_to_tok[usize::from(spec.has_nl)][usize::from(spec.is_tab)][next_c as usize]
    }

    /// Try indentation-shifted copy re-anchoring on `tail` (last tokens ending at the current
    /// anchor). Zero heap allocations on miss. When `probe(&alt_tail, out)` returns
    /// `Some(match_len)`, translates every indent token inside `out` by the inverse indent shift
    /// so multi-line re-indented code blocks draft at full `SAM-15` speed!
    pub fn try_reanchor_tail(
        &self,
        tail: &[u32],
        mut probe: impl FnMut(&[u32], &mut Vec<u32>) -> Option<usize>,
        out: &mut Vec<u32>,
    ) -> Option<(usize, i32, i32)> {
        out.clear();
        if self.is_empty() || tail.len() < 3 {
            return None;
        }
        // Only activate when an indent token appeared in the last 8 tokens (fast O(1) bailout on prose).
        let recent_start = tail.len().saturating_sub(8);
        let mut recent_spec: Option<IndentSpec> = None;
        for &tok in tail[recent_start..].iter().rev() {
            if let Some(&spec) = self.tok_to_spec.get(&tok) {
                recent_spec = Some(spec);
                break;
            }
        }
        let recent_spec = recent_spec?;

        let win_start = tail.len().saturating_sub(24);
        let win = &tail[win_start..];
        let win_len = win.len();
        let mut alt = [0u32; 24];

        let deltas: &[(i32, i32)] = if recent_spec.is_tab {
            &[(0, -1), (0, 1), (0, -2), (0, 2)]
        } else {
            &[(-4, 0), (4, 0), (-2, 0), (2, 0), (-8, 0), (8, 0)]
        };

        for &(ds, dt) in deltas {
            let mut changed = false;
            for (i, &tok) in win.iter().enumerate() {
                if let Some(mapped) = self.shift_token(tok, ds, dt) {
                    if mapped != tok {
                        changed = true;
                    }
                    alt[i] = mapped;
                } else {
                    alt[i] = tok;
                }
            }
            if !changed {
                continue;
            }
            if let Some(ml) = probe(&alt[..win_len], out) {
                // Only accept when a shifted indent token actually lies inside the matched suffix;
                // otherwise an unshifted short suffix would trigger a false remap of `out`!
                let match_start = win_len.saturating_sub(ml);
                if !(match_start..win_len).any(|i| alt[i] != win[i]) {
                    out.clear();
                    continue;
                }
                // Remap indent tokens in the drafted continuation back into the new indentation level.
                for tok in out.iter_mut() {
                    if let Some(mapped) = self.shift_token(*tok, -ds, -dt) {
                        *tok = mapped;
                    }
                }
                return Some((ml, ds, dt));
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// <2 MiB Token Recycling + Ouroboros Verified-Phrase Pool + CoPyro Bandit
// ---------------------------------------------------------------------------

/// Fixed bucket count for [`TokenRecycler`] (`65536 * 8 * 4 B = 2.00 MiB` exact).
pub const TOKEN_RECYCLER_BUCKETS: usize = 65_536;
/// Number of LRU-ordered next-token slots per bucket in [`TokenRecycler`].
pub const TOKEN_RECYCLER_WAYS: usize = 8;
/// Empty-slot sentinel inside [`TokenRecycler`].
pub const TOKEN_RECYCLER_EMPTY: u32 = u32::MAX;
/// Cap on per-bucket dirty tracking before `reset()` falls back to a bulk zero fill.
const TOKEN_RECYCLER_DIRTY_CAP: usize = 8_192;

/// Fixed-footprint (`2.0 MiB`) zero-allocation LRU adjacency table harvesting every active
/// target-verified `(vtoks[i] -> argmax[i])` transition across both accepted and rejected lanes.
///
/// Keyed by `prev_tok & 0xFFFF` (collision-free for the 65,536 most frequent BPE IDs) with
/// 8-way MRU-ordered next-token predictions (`< 2 us/step` update & lookup).
pub struct TokenRecycler {
    table: Box<[[u32; TOKEN_RECYCLER_WAYS]; TOKEN_RECYCLER_BUCKETS]>,
    dirty: Vec<u16>,
    dirty_overflow: bool,
    updates: u64,
}

impl Default for TokenRecycler {
    fn default() -> Self {
        Self::new()
    }
}

impl TokenRecycler {
    pub fn new() -> Self {
        let table: Box<[[u32; TOKEN_RECYCLER_WAYS]; TOKEN_RECYCLER_BUCKETS]> =
            vec![[TOKEN_RECYCLER_EMPTY; TOKEN_RECYCLER_WAYS]; TOKEN_RECYCLER_BUCKETS]
                .into_boxed_slice()
                .try_into()
                .expect("TokenRecycler bucket dimensions");
        Self {
            table,
            dirty: Vec::new(),
            dirty_overflow: false,
            updates: 0,
        }
    }

    #[inline]
    fn bucket_index(prev_tok: u32) -> usize {
        (prev_tok as usize) & (TOKEN_RECYCLER_BUCKETS - 1)
    }

    /// Total heap memory footprint in bytes (`<= 2.1 MiB` guaranteed).
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of::<[[u32; TOKEN_RECYCLER_WAYS]; TOKEN_RECYCLER_BUCKETS]>()
            + self.dirty.capacity() * std::mem::size_of::<u16>()
    }

    /// Number of observed transitions since the last [`reset`](Self::reset).
    #[inline]
    pub fn updates(&self) -> u64 {
        self.updates
    }

    /// Record one target-verified `(prev_tok -> next_tok)` transition in MRU order.
    #[inline]
    pub fn observe(&mut self, prev_tok: u32, next_tok: u32) {
        if prev_tok == TOKEN_RECYCLER_EMPTY || next_tok == TOKEN_RECYCLER_EMPTY {
            return;
        }
        let b = Self::bucket_index(prev_tok);
        let row = &mut self.table[b];
        if !self.dirty_overflow && row[0] == TOKEN_RECYCLER_EMPTY {
            if self.dirty.len() < TOKEN_RECYCLER_DIRTY_CAP {
                self.dirty.push(b as u16);
            } else {
                self.dirty_overflow = true;
                self.dirty.clear();
            }
        }
        if row[0] == next_tok {
            self.updates += 1;
            return;
        }
        let pos = row.iter().position(|&t| t == next_tok);
        let shift_end = pos.unwrap_or(TOKEN_RECYCLER_WAYS - 1);
        row.copy_within(0..shift_end, 1);
        row[0] = next_tok;
        self.updates += 1;
    }

    /// Harvest all `n_active` verified `(vtoks[i] -> argmaxes[i])` transitions from a verify step.
    #[inline]
    pub fn observe_verify(&mut self, vtoks: &[u32], argmaxes: &[u32]) {
        let n = vtoks.len().min(argmaxes.len());
        for i in 0..n {
            self.observe(vtoks[i], argmaxes[i]);
        }
    }

    /// Lookup up to 8 MRU-ordered predicted next tokens for `prev_tok` (zero allocation).
    #[inline]
    pub fn lookup(&self, prev_tok: u32) -> &[u32] {
        if prev_tok == TOKEN_RECYCLER_EMPTY {
            return &[];
        }
        let row = &self.table[Self::bucket_index(prev_tok)];
        let len = row
            .iter()
            .position(|&t| t == TOKEN_RECYCLER_EMPTY)
            .unwrap_or(TOKEN_RECYCLER_WAYS);
        &row[..len]
    }

    /// Follow top-1 MRU predictions from `anchor` up to `max_len` tokens (cycle-guarded).
    pub fn propose_chain(&self, anchor: u32, max_len: usize, out: &mut Vec<u32>) -> usize {
        out.clear();
        if max_len == 0 {
            return 0;
        }
        let mut cur = anchor;
        for _ in 0..max_len {
            let cands = self.lookup(cur);
            let Some(&nxt) = cands.first() else {
                break;
            };
            if nxt == anchor || out.contains(&nxt) {
                break;
            }
            out.push(nxt);
            cur = nxt;
        }
        out.len()
    }

    /// Clear all recycled transitions (session-scoped, zero cross-user leakage).
    pub fn reset(&mut self) {
        if self.dirty_overflow {
            self.table.fill([TOKEN_RECYCLER_EMPTY; TOKEN_RECYCLER_WAYS]);
        } else {
            for &b in &self.dirty {
                self.table[b as usize] = [TOKEN_RECYCLER_EMPTY; TOKEN_RECYCLER_WAYS];
            }
        }
        self.dirty.clear();
        self.dirty_overflow = false;
        self.updates = 0;
    }
}

/// Ring capacity (in tokens) for [`OuroborosPool`] (`16,384 * 4 B = 64 KiB`).
pub const OUROBOROS_RING_CAP: usize = 16_384;
const OUROBOROS_RING_MASK: usize = OUROBOROS_RING_CAP - 1;
const OUROBOROS_IDX_CAP: usize = 8_192;
const OUROBOROS_IDX_MASK: usize = OUROBOROS_IDX_CAP - 1;
const OUROBOROS_SEP: u32 = u32::MAX;

/// 16K-token ring buffer of target-verified multi-token continuations harvested whenever
/// `parents[j] == i && argmax[i] == vtoks[j]` across accepted or rejected verify branches.
///
/// Indexed by direct-mapped bigram `(prev, anchor)` and unigram `(anchor)` tables for O(1)
/// zero-allocation lookup (`192 KiB` fixed footprint).
pub struct OuroborosPool {
    ring: Box<[u32; OUROBOROS_RING_CAP]>,
    write_pos: u64,
    /// Maps `hash2(prev, tok)` -> `logical_pos(tok) + 1` (`0` = empty).
    bigram_idx: Box<[u64; OUROBOROS_IDX_CAP]>,
    /// Maps `hash1(tok)` -> `logical_pos(tok) + 1` (`0` = empty).
    unigram_idx: Box<[u64; OUROBOROS_IDX_CAP]>,
    phrases_harvested: u64,
    tokens_harvested: u64,
}

impl Default for OuroborosPool {
    fn default() -> Self {
        Self::new()
    }
}

impl OuroborosPool {
    pub fn new() -> Self {
        let ring: Box<[u32; OUROBOROS_RING_CAP]> = vec![OUROBOROS_SEP; OUROBOROS_RING_CAP]
            .into_boxed_slice()
            .try_into()
            .expect("Ouroboros ring dimensions");
        let bigram_idx: Box<[u64; OUROBOROS_IDX_CAP]> = vec![0u64; OUROBOROS_IDX_CAP]
            .into_boxed_slice()
            .try_into()
            .expect("Ouroboros bigram index dimensions");
        let unigram_idx: Box<[u64; OUROBOROS_IDX_CAP]> = vec![0u64; OUROBOROS_IDX_CAP]
            .into_boxed_slice()
            .try_into()
            .expect("Ouroboros unigram index dimensions");
        Self {
            ring,
            write_pos: 0,
            bigram_idx,
            unigram_idx,
            phrases_harvested: 0,
            tokens_harvested: 0,
        }
    }

    #[inline]
    fn hash1(a: u32) -> usize {
        let x = a.wrapping_mul(0x9E37_79B1);
        ((x ^ (x >> 16)) as usize) & OUROBOROS_IDX_MASK
    }

    #[inline]
    fn hash2(a: u32, b: u32) -> usize {
        let x = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77);
        ((x ^ (x >> 15)) as usize) & OUROBOROS_IDX_MASK
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of::<[u32; OUROBOROS_RING_CAP]>()
            + 2 * std::mem::size_of::<[u64; OUROBOROS_IDX_CAP]>()
    }

    #[inline]
    pub fn phrases_harvested(&self) -> u64 {
        self.phrases_harvested
    }

    #[inline]
    pub fn tokens_harvested(&self) -> u64 {
        self.tokens_harvested
    }

    /// Push one target-verified phrase (`len >= 2`) into the circular ring and index every
    /// non-terminal position by unigram and bigram.
    pub fn push_phrase(&mut self, phrase: &[u32]) {
        if phrase.len() < 2 || phrase.contains(&OUROBOROS_SEP) {
            return;
        }
        let last_idx = phrase.len() - 1;
        for (i, &tok) in phrase.iter().enumerate() {
            let pos = self.write_pos;
            self.ring[(pos as usize) & OUROBOROS_RING_MASK] = tok;
            self.write_pos = pos + 1;
            if i < last_idx {
                self.unigram_idx[Self::hash1(tok)] = pos + 1;
                if i >= 1 {
                    self.bigram_idx[Self::hash2(phrase[i - 1], tok)] = pos + 1;
                }
            }
        }
        let sep_pos = self.write_pos;
        self.ring[(sep_pos as usize) & OUROBOROS_RING_MASK] = OUROBOROS_SEP;
        self.write_pos = sep_pos + 1;
        self.phrases_harvested += 1;
        self.tokens_harvested += phrase.len() as u64;
    }

    /// Extract all maximal target-verified chains (`parents[j] == i && argmaxes[i] == vtoks[j]`)
    /// from an active verify tree (`n <= MAX_LANES`), emitting `[vtoks[i0], ..., vtoks[im], argmax[im]]`
    /// (`len >= 3`) into the ring. Returns the number of harvested phrases.
    pub fn harvest_verify_tree(
        &mut self,
        vtoks: &[u32],
        parents: &[i32],
        argmaxes: &[u32],
    ) -> usize {
        let n = vtoks
            .len()
            .min(parents.len())
            .min(argmaxes.len())
            .min(MAX_LANES);
        if n < 2 {
            return 0;
        }
        let mut vchild = [None::<usize>; MAX_LANES];
        let mut has_vparent = [false; MAX_LANES];
        for j in 0..n {
            let p = parents[j];
            if p >= 0 && (p as usize) < n && (p as usize) != j {
                let pi = p as usize;
                if vchild[pi].is_none() && argmaxes[pi] == vtoks[j] {
                    vchild[pi] = Some(j);
                    has_vparent[j] = true;
                }
            }
        }
        let mut harvested = 0usize;
        let mut phrase = [0u32; MAX_LANES + 1];
        for start in 0..n {
            if vchild[start].is_none() || has_vparent[start] {
                continue;
            }
            let mut plen = 0usize;
            let mut cur = start;
            phrase[plen] = vtoks[cur];
            plen += 1;
            while let Some(nxt) = vchild[cur] {
                if plen >= MAX_LANES {
                    break;
                }
                phrase[plen] = vtoks[nxt];
                plen += 1;
                cur = nxt;
            }
            phrase[plen] = argmaxes[cur];
            plen += 1;
            self.push_phrase(&phrase[..plen]);
            harvested += 1;
        }
        harvested
    }

    /// Extract all maximal target-verified chains from a linear verify sequence (`parents[i] = i - 1`).
    #[inline]
    pub fn harvest_verify_linear(&mut self, vtoks: &[u32], argmaxes: &[u32]) -> usize {
        const LINEAR_PARENTS: [i32; MAX_LANES] = [
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
            23, 24, 25, 26, 27, 28, 29, 30,
        ];
        let n = vtoks.len().min(argmaxes.len()).min(MAX_LANES);
        self.harvest_verify_tree(&vtoks[..n], &LINEAR_PARENTS[..n], &argmaxes[..n])
    }

    fn extract_after(&self, pos: u64, max_len: usize, out: &mut Vec<u32>) -> bool {
        out.clear();
        for k in 1..=(max_len as u64) {
            let p = pos + k;
            if p >= self.write_pos || self.write_pos - p > OUROBOROS_RING_CAP as u64 {
                break;
            }
            let tok = self.ring[(p as usize) & OUROBOROS_RING_MASK];
            if tok == OUROBOROS_SEP {
                break;
            }
            out.push(tok);
        }
        !out.is_empty()
    }

    /// Query the latest target-verified continuation following `(prev_tok, anchor)` (returns `2`),
    /// falling back to `(anchor)` (returns `1`), or `0` on miss.
    pub fn query(
        &self,
        prev_tok: Option<u32>,
        anchor: u32,
        max_len: usize,
        out: &mut Vec<u32>,
    ) -> usize {
        out.clear();
        if max_len == 0 || self.write_pos == 0 || anchor == OUROBOROS_SEP {
            return 0;
        }
        if let Some(p) = prev_tok {
            if p != OUROBOROS_SEP {
                let slot = self.bigram_idx[Self::hash2(p, anchor)];
                if slot > 0 {
                    let pos = slot - 1;
                    if pos >= 1
                        && pos < self.write_pos
                        && self.write_pos - (pos - 1) <= OUROBOROS_RING_CAP as u64
                        && self.ring[((pos - 1) as usize) & OUROBOROS_RING_MASK] == p
                        && self.ring[(pos as usize) & OUROBOROS_RING_MASK] == anchor
                        && self.extract_after(pos, max_len, out)
                    {
                        return 2;
                    }
                }
            }
        }
        let slot = self.unigram_idx[Self::hash1(anchor)];
        if slot > 0 {
            let pos = slot - 1;
            if pos < self.write_pos
                && self.write_pos - pos <= OUROBOROS_RING_CAP as u64
                && self.ring[(pos as usize) & OUROBOROS_RING_MASK] == anchor
                && self.extract_after(pos, max_len, out)
            {
                return 1;
            }
        }
        0
    }

    /// Clear all stored phrases and indices (session-scoped, zero cross-user leakage).
    pub fn reset(&mut self) {
        self.ring.fill(OUROBOROS_SEP);
        self.write_pos = 0;
        self.bigram_idx.fill(0);
        self.unigram_idx.fill(0);
        self.phrases_harvested = 0;
        self.tokens_harvested = 0;
    }
}

/// Graft top [`OuroborosPool`] verified phrases and [`TokenRecycler`] MRU continuations into a
/// [`CandidateTree`] before Sequoia 2D Tree-DP (`select_optimal_subtree_2d`), adding zero-draft-cost
/// candidate branches that are still strictly verified by the exact target model.
/// Returns the number of newly added or boosted nodes.
pub fn merge_recycled_into_candidate_tree(
    ouroboros: &OuroborosPool,
    recycler: &TokenRecycler,
    prev_tok: Option<u32>,
    x_anchor: u32,
    max_nodes: usize,
    tree: &mut CandidateTree,
) -> usize {
    let cap = max_nodes.min(TREE_DP_MAX_CAND);
    if tree.len == 0 || cap <= 1 {
        return 0;
    }
    let mut touched = 0usize;
    let mut chain = Vec::with_capacity(8);

    // 1. Ouroboros verified phrase continuation (higher prior on bigram match).
    let tier = ouroboros.query(prev_tok, x_anchor, 8, &mut chain);
    if tier > 0 {
        let (base_p, decay) = if tier >= 2 {
            (0.72f32, 0.85f32)
        } else {
            (0.50f32, 0.78f32)
        };
        let mut cur = 0usize;
        let mut s = base_p;
        for &tok in &chain {
            let existing =
                (1..tree.len).find(|&i| tree.parents[i] == cur as i32 && tree.tokens[i] == tok);
            if let Some(idx) = existing {
                let boosted = tree.raw_survivals[idx].max(s).min(tree.raw_survivals[cur]);
                if boosted > tree.raw_survivals[idx] {
                    tree.raw_survivals[idx] = boosted;
                    touched += 1;
                }
                cur = idx;
            } else if tree.len < cap {
                if let Some(idx) = tree.push(cur, tok, s) {
                    cur = idx;
                    touched += 1;
                } else {
                    break;
                }
            } else {
                break;
            }
            s *= decay;
        }
    }

    // 2. TokenRecycler top-3 MRU direct children + 2-hop chain from MRU #0.
    let direct = recycler.lookup(x_anchor);
    const REC_PRIORS: [f32; 3] = [0.46, 0.30, 0.20];
    for (rank, &tok) in direct.iter().take(3).enumerate() {
        let p0 = REC_PRIORS[rank];
        let existing = (1..tree.len).find(|&i| tree.parents[i] == 0 && tree.tokens[i] == tok);
        let node_idx = if let Some(idx) = existing {
            let boosted = tree.raw_survivals[idx].max(p0).min(1.0);
            if boosted > tree.raw_survivals[idx] {
                tree.raw_survivals[idx] = boosted;
                touched += 1;
            }
            Some(idx)
        } else if tree.len < cap {
            let idx = tree.push(0, tok, p0);
            if idx.is_some() {
                touched += 1;
            }
            idx
        } else {
            None
        };
        if rank == 0 {
            if let Some(mut cur) = node_idx {
                let mut cur_tok = tok;
                let mut s = tree.raw_survivals[cur] * 0.72;
                for _ in 0..2 {
                    let Some(&nxt) = recycler.lookup(cur_tok).first() else {
                        break;
                    };
                    if nxt == x_anchor || nxt == cur_tok {
                        break;
                    }
                    if let Some(idx) = (1..tree.len)
                        .find(|&i| tree.parents[i] == cur as i32 && tree.tokens[i] == nxt)
                    {
                        cur = idx;
                        cur_tok = nxt;
                        s *= 0.72;
                        continue;
                    }
                    if tree.len >= cap {
                        break;
                    }
                    if let Some(idx) = tree.push(cur, nxt, s) {
                        cur = idx;
                        cur_tok = nxt;
                        touched += 1;
                        s *= 0.72;
                    } else {
                        break;
                    }
                }
            }
        }
    }

    touched
}

/// Default per-arm exploration steps (`16 + 16`) for [`CoPyroBandit`].
pub const COPYRO_EXPLORE_PER_ARM: u32 = 16;
/// Maximum prefix draft slots seeded by CoPyro (leaving tail slots as `[MASK]` for continuation).
pub const COPYRO_MAX_SEED_SLOTS: usize = 4;

/// Arm selected by [`CoPyroBandit`] on a step with a short partial copy candidate (`len >= 2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoPyroArm {
    MaskOnly,
    Seeded,
}

/// Self-tuning online EWMA acceptance bandit gating CoPyro non-`[MASK]` draft slot seeding.
///
/// Runs a conservative paired A/B exploration window (`16 + 16` steps by default) comparing
/// CoPyro-seeded vs pure-`[MASK]` mean acceptance on steps with short partial SAM/Ouroboros
/// matches, and auto-disables CoPyro if seeded EWMA acceptance ever drops to or below pure-`[MASK]`.
#[derive(Clone, Debug)]
pub struct CoPyroBandit {
    explore_per_arm: u32,
    mask_steps: u32,
    seeded_steps: u32,
    mask_ewma: f32,
    seeded_ewma: f32,
    default_disabled: bool,
    disabled: bool,
    next_explore_seeded: bool,
    pub seeded_applied: u64,
}

impl Default for CoPyroBandit {
    fn default() -> Self {
        Self::new()
    }
}

impl CoPyroBandit {
    pub fn new() -> Self {
        let mut b = Self::with_explore_per_arm(COPYRO_EXPLORE_PER_ARM);
        let enabled = std::env::var("OXE_SPEC_COPYRO")
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "on" | "yes"
                )
            })
            .unwrap_or(false);
        b.default_disabled = !enabled;
        b.disabled = !enabled;
        b
    }

    pub fn with_explore_per_arm(explore_per_arm: u32) -> Self {
        Self {
            explore_per_arm: explore_per_arm.max(1),
            mask_steps: 0,
            seeded_steps: 0,
            mask_ewma: 0.0,
            seeded_ewma: 0.0,
            default_disabled: false,
            disabled: false,
            next_explore_seeded: false,
            seeded_applied: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self) {
        self.mask_steps = 0;
        self.seeded_steps = 0;
        self.mask_ewma = 0.0;
        self.seeded_ewma = 0.0;
        self.disabled = self.default_disabled;
        self.next_explore_seeded = false;
        self.seeded_applied = 0;
    }

    #[inline]
    pub fn is_disabled(&self) -> bool {
        self.disabled
    }

    #[inline]
    pub fn is_exploring(&self) -> bool {
        !self.disabled
            && (self.mask_steps < self.explore_per_arm || self.seeded_steps < self.explore_per_arm)
    }

    #[inline]
    pub fn mask_ewma(&self) -> f32 {
        self.mask_ewma
    }

    #[inline]
    pub fn seeded_ewma(&self) -> f32 {
        self.seeded_ewma
    }

    #[inline]
    pub fn mask_steps(&self) -> u32 {
        self.mask_steps
    }

    #[inline]
    pub fn seeded_steps(&self) -> u32 {
        self.seeded_steps
    }

    /// Choose whether to seed prefix draft slots with copy tokens or use pure `[MASK]`.
    #[inline]
    #[expect(clippy::manual_is_multiple_of)]
    pub fn choose_arm(&self) -> CoPyroArm {
        if self.disabled {
            return CoPyroArm::MaskOnly;
        }
        if self.mask_steps < self.explore_per_arm || self.seeded_steps < self.explore_per_arm {
            if (self.next_explore_seeded && self.seeded_steps < self.explore_per_arm)
                || self.mask_steps >= self.explore_per_arm
            {
                return CoPyroArm::Seeded;
            }
            return CoPyroArm::MaskOnly;
        }
        if self.seeded_ewma <= self.mask_ewma {
            return CoPyroArm::MaskOnly;
        }
        // Keep the pure-[MASK] baseline calibrated with a 1-in-16 control probe after exploration.
        let post = self.seeded_steps.saturating_sub(self.explore_per_arm);
        if post > 0 && post % 16 == 0 && self.mask_steps < self.explore_per_arm + (post / 16) {
            return CoPyroArm::MaskOnly;
        }
        CoPyroArm::Seeded
    }

    /// Record exact target-verified accepted count for the chosen arm and update auto-disable gate.
    #[inline]
    pub fn observe(&mut self, arm: CoPyroArm, accepted: usize) {
        let a = accepted as f32;
        match arm {
            CoPyroArm::MaskOnly => {
                self.mask_steps = self.mask_steps.saturating_add(1);
                if self.mask_steps <= self.explore_per_arm {
                    self.mask_ewma += (a - self.mask_ewma) / self.mask_steps as f32;
                } else {
                    self.mask_ewma = 0.875 * self.mask_ewma + 0.125 * a;
                }
                self.next_explore_seeded = true;
            }
            CoPyroArm::Seeded => {
                self.seeded_steps = self.seeded_steps.saturating_add(1);
                self.seeded_applied = self.seeded_applied.saturating_add(1);
                if self.seeded_steps <= self.explore_per_arm {
                    self.seeded_ewma += (a - self.seeded_ewma) / self.seeded_steps as f32;
                } else {
                    self.seeded_ewma = 0.875 * self.seeded_ewma + 0.125 * a;
                }
                self.next_explore_seeded = false;
            }
        }
        if self.mask_steps >= self.explore_per_arm
            && self.seeded_steps >= self.explore_per_arm
            && self.seeded_ewma <= self.mask_ewma
        {
            self.disabled = true;
        }
    }
}

/// Probe live SAM (`min_match >= 2`) or [`OuroborosPool`] for a short partial copy prefix
/// (`2 <= len <= min(max_seed, COPYRO_MAX_SEED_SLOTS)`) suitable for CoPyro non-`[MASK]` seeding.
pub fn query_copyro_seed(
    sam: &SuffixAutomaton,
    sam_aligned: bool,
    ouroboros: &OuroborosPool,
    prev_tok: Option<u32>,
    anchor: u32,
    max_seed: usize,
    out: &mut Vec<u32>,
) -> bool {
    out.clear();
    let cap = max_seed.min(COPYRO_MAX_SEED_SLOTS);
    if cap < 2 {
        return false;
    }
    if sam_aligned && sam.try_draft(anchor, 2, 2, cap, out) && out.len() >= 2 {
        return true;
    }
    out.clear();
    let tier = ouroboros.query(prev_tok, anchor, cap, out);
    if tier >= 1 && out.len() >= 2 {
        return true;
    }
    out.clear();
    false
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
    pub kv_start: usize,
    pub sam_tokens: Vec<u32>,
}

impl DsparkSnapshot {
    pub fn bytes(&self) -> usize {
        24 + self.sam_tokens.len() * 4
    }

    pub fn write(&self, w: &mut dyn Write) -> std::io::Result<()> {
        w.write_all(&(self.kv_len as u64).to_le_bytes())?;
        w.write_all(&(self.sam_tokens.len() as u64).to_le_bytes())?;
        for &t in &self.sam_tokens {
            w.write_all(&t.to_le_bytes())?;
        }
        w.write_all(&(self.kv_start as u64).to_le_bytes())?;
        Ok(())
    }

    #[expect(clippy::chunks_exact_to_as_chunks)]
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
        // Optional trailing 8-byte `kv_start` (v0.5.6+); absent in legacy v0.5.5 snapshots -> 0.
        let mut kv_start = 0usize;
        let mut tail = [0u8; 8];
        let mut n = 0usize;
        while n < 8 {
            match r.read(&mut tail[n..])? {
                0 => break,
                k => n += k,
            }
        }
        if n == 8 {
            kv_start = u64::from_le_bytes(tail) as usize;
            if kv_start > kv_len {
                return Err(std::io::Error::other(
                    "DSpark snapshot kv_start out of range",
                ));
            }
        } else if n != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "truncated DSpark snapshot kv_start",
            ));
        }
        Ok(Self {
            kv_len,
            kv_start,
            sam_tokens,
        })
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
    pub cheap_tree_steps: u64,
    pub reanchor_steps: u64,
    pub two_block_steps: u64,
    pub split_loop_steps: u64,
    pub split_loop_early_exits: u64,
    pub split_loop_wave_b_runs: u64,
    pub split_loop_lanes_skipped: u64,
    pub episodic_hits: u64,
    pub episodic_overrides: u64,
    pub episodic_accepted: u64,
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

/// 4-arm speculative draft decision chosen on every decode round:
/// 1. [`DraftArm::LinearCopy`]: `0.00 ms` linear verbatim / re-anchored copy burst (`SAM-15`,
///    `WorkspaceSam`, indent/skip re-anchor, or deterministic tool-call jump) verified with
///    empirical per-source & match-length survival curves so Mid-Verify Lane Drop & Two-Wave `Head`
///    fire on early copy divergence!
/// 2. [`DraftArm::CheapTree`]: `0.00 ms` candidate tree built from short SAM (`min>=2`),
///    `WorkspaceSam` (`min>=4`), PromptLookup N-gram (`gram>=3`), `OuroborosPool`, and
///    `TokenRecycler`, pruned by exact Sequoia 2D Tree-DP at `t_draft = 0.0` (keeps cheap copy
///    bursts alive during neural cooldown AND skips neural drafting when cheap hints alone beat
///    neural throughput!).
/// 3. [`DraftArm::NeuralPlusHints`]: DFlash2/DSpark neural block(s) + cheap hints grafted into
///    exact Sequoia 2D Tree-DP.
/// 4. [`DraftArm::Plain`]: `T = 1` plain target verify (calibration plain step, or when neither
///    cheap hints nor neural drafting beat plain decode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftArm {
    LinearCopy,
    CheapTree,
    NeuralPlusHints,
    Plain,
}

/// Source of a [`DraftArm::LinearCopy`] burst for empirical survival calibration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearCopySource {
    LiveSam,
    WorkspaceSam,
    ReanchoredSam,
    ToolJump,
    Triple,
}

/// Empirical per-source & match-length survival estimator for [`DraftArm::LinearCopy`] bursts.
///
/// Replaces `None` survivals on direct `SAM-15` / `WorkspaceSam` / re-anchored copy verify calls
/// so **Mid-Verify Lane Drop** (`surv < 0.25` all-warm / `< 0.55` streaming) and **Two-Wave
/// Conditional `Head`** (`entry_prob <= 0.35` for `T=9..16`, `<= 0.25` for `T=5..8`) fire
/// automatically whenever a copy burst is short-matched or empirically diverging early, while
/// deep verbatim copy streaks stay at full width!
#[derive(Clone, Debug)]
pub struct CopySurvivalEstimator {
    rate_ewma: [f32; 5],
    obs: [u32; 5],
}

impl Default for CopySurvivalEstimator {
    fn default() -> Self {
        Self::new()
    }
}

impl CopySurvivalEstimator {
    pub fn new() -> Self {
        Self {
            // Prior per-step continuation rate for [LiveSam, WorkspaceSam, ReanchoredSam, ToolJump, Triple].
            rate_ewma: [0.88, 0.82, 0.78, 0.92, 0.88],
            obs: [0; 5],
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    fn idx(source: LinearCopySource) -> usize {
        match source {
            LinearCopySource::LiveSam => 0,
            LinearCopySource::WorkspaceSam => 1,
            LinearCopySource::ReanchoredSam => 2,
            LinearCopySource::ToolJump => 3,
            LinearCopySource::Triple => 4,
        }
    }

    #[inline]
    fn prior_curve(source: LinearCopySource, match_len: usize) -> (f32, f32) {
        match source {
            LinearCopySource::LiveSam => {
                if match_len >= 12 {
                    (0.94, 0.93)
                } else if match_len >= 8 {
                    (0.90, 0.89)
                } else if match_len >= 5 {
                    (0.86, 0.84)
                } else {
                    (0.76, 0.78)
                }
            }
            LinearCopySource::WorkspaceSam => {
                if match_len >= 12 {
                    (0.91, 0.90)
                } else if match_len >= 8 {
                    (0.85, 0.85)
                } else {
                    (0.78, 0.80)
                }
            }
            LinearCopySource::ReanchoredSam => {
                if match_len >= 8 {
                    (0.84, 0.86)
                } else {
                    (0.76, 0.80)
                }
            }
            LinearCopySource::ToolJump => (0.95, 0.92),
            LinearCopySource::Triple => (0.90, 0.89),
        }
    }

    /// Fill `out[0..=k]` with calibrated monotonically non-increasing cumulative survivals
    /// (`out[0] = 1.0`, `out[1..=k]`) and return `k + 1`.
    pub fn fill_survivals(
        &self,
        source: LinearCopySource,
        match_len: usize,
        k: usize,
        out: &mut [f32],
    ) -> usize {
        let n = (k + 1).min(out.len());
        if n == 0 {
            return 0;
        }
        out[0] = 1.0;
        if n == 1 {
            return 1;
        }
        let (prior_first, prior_decay) = Self::prior_curve(source, match_len);
        let si = Self::idx(source);
        let (mut p_first, mut decay) = if self.obs[si] >= 2 {
            let emp = self.rate_ewma[si].clamp(0.55, 0.992);
            (
                (0.20 * prior_first + 0.80 * emp).clamp(0.50, 0.995),
                (0.20 * prior_decay + 0.80 * emp).clamp(0.55, 0.992),
            )
        } else {
            (prior_first, prior_decay)
        };
        if self.is_high_confidence_exact(source, match_len) {
            p_first = p_first.max(0.985);
            decay = decay.max(0.985);
        }
        let mut s = p_first;
        for slot in &mut out[1..n] {
            *slot = s.clamp(0.05, 0.995);
            s *= decay;
        }
        n
    }

    /// Update the empirical per-token continuation rate for `source` after verifying `drafted`
    /// tokens and accepting `accepted` (`0 <= accepted <= drafted`).
    pub fn observe(&mut self, source: LinearCopySource, drafted: usize, accepted: usize) {
        if drafted == 0 {
            return;
        }
        let si = Self::idx(source);
        // Geometric MLE for continuation probability: `accepted / min(drafted, accepted + 1)`
        // captures exact full-burst survival (`k / k = 1.0`) AND early divergence (`a / (a + 1)`).
        let denom = drafted.min(accepted + 1).max(1) as f32;
        let obs_rate = ((accepted as f32) / denom).clamp(0.45, 0.995);
        if self.obs[si] == 0 {
            self.rate_ewma[si] = obs_rate;
        } else {
            self.rate_ewma[si] = 0.70 * self.rate_ewma[si] + 0.30 * obs_rate;
        }
        self.obs[si] = self.obs[si].saturating_add(1);
    }

    #[inline]
    pub fn empirical_rate(&self, source: LinearCopySource) -> f32 {
        self.rate_ewma[Self::idx(source)]
    }

    #[inline]
    pub fn observations(&self, source: LinearCopySource) -> u32 {
        self.obs[Self::idx(source)]
    }

    /// True for exact (`LiveSam` / `WorkspaceSam` / `ToolJump`) linear copies that should never
    /// suffer premature Mid-Verify Lane Drop or 2x Two-Wave `Head` overhead:
    /// - Cold start (`obs < 2`): `match_len >= 8`
    /// - Calibrated (`obs >= 2`): `empirical_rate >= 0.90`
    ///   Always `false` for `ReanchoredSam` (keeps full drop protection) and empirically diverging
    ///   copies (`obs >= 2 && empirical_rate < 0.90`).
    #[inline]
    pub fn is_high_confidence_exact(&self, source: LinearCopySource, match_len: usize) -> bool {
        if !matches!(
            source,
            LinearCopySource::LiveSam
                | LinearCopySource::WorkspaceSam
                | LinearCopySource::ToolJump
                | LinearCopySource::Triple
        ) {
            return false;
        }
        let si = Self::idx(source);
        if self.obs[si] >= 2 {
            self.rate_ewma[si] >= 0.90
        } else {
            match_len >= 8
        }
    }

    /// Cap `ReanchoredSam` draft length to `8` tokens until at least 2 observations confirm
    /// empirical survival rate `>= 0.80` (Fix 1B).
    #[inline]
    pub fn reanchor_draft_cap(&self, max_draft: usize) -> usize {
        if self.observations(LinearCopySource::ReanchoredSam) < 2
            || self.empirical_rate(LinearCopySource::ReanchoredSam) < 0.80
        {
            max_draft.min(8)
        } else {
            max_draft
        }
    }

    /// Adaptive `LinearCopy` Burst-31 unlock gate (Fix 1E):
    /// allow `k > SPEC_TREE_MAX_VERIFY - 1` (up to `MAX_LANES - 1 = 31`) ONLY for exact
    /// `LiveSam` / `WorkspaceSam` hits with `match_len >= 8`, `obs >= 2 && empirical_rate >= 0.90`,
    /// and `avail >= 24`.
    #[inline]
    pub fn allow_burst31(&self, source: LinearCopySource, match_len: usize, avail: usize) -> bool {
        matches!(
            source,
            LinearCopySource::LiveSam | LinearCopySource::WorkspaceSam
        ) && match_len >= 8
            && self.observations(source) >= 2
            && self.empirical_rate(source) >= 0.90
            && avail >= 24
    }
}

/// Decision returned by [`DsparkGuard::decide`] to drive the 4-arm draft controller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuardDecision {
    /// Neural drafting is healthy (or probing): evaluate `CheapTree` fast-bypass or run `NeuralPlusHints`.
    RunNeural,
    /// Neural drafting is in cooldown: skip neural draft, try `CheapTree`, else `Plain`.
    Cooldown,
    /// Run a 1-token `Plain` step so `SpecCostModel` anchors ground-truth `V(1)`.
    CalibratePlain,
}

/// Decide whether a `0.00 ms` `CheapTree` already delivers higher expected throughput (`tok/ms`)
/// than paying for neural drafting (when NOT in neural cooldown).
///
/// Requires at least 2 draft tokens (`cheap_sel.len >= 3`), at least `1.25x` plain decode
/// throughput, and beating the guard's rolling neural throughput EWMA by `>= 5%` when known.
#[inline]
pub fn cheap_tree_beats_neural(
    cheap_sel: &SelectedTree,
    cost_model: &SpecCostModel,
    guard: &DsparkGuard,
) -> bool {
    if cheap_sel.len < 3 {
        return false;
    }
    let plain_tps_ms = 1.0 / cost_model.plain_verify_ms().max(0.1);
    if cheap_sel.tps < plain_tps_ms * 1.25 {
        return false;
    }
    let neural_tps_ms = guard.spec_tps_ewma() / 1000.0;
    if neural_tps_ms > 0.0 {
        cheap_sel.tps >= neural_tps_ms * 1.05
    } else {
        // Before neural EWMA is populated, require a strong cheap-hint gain (>= 1.5x plain).
        cheap_sel.tps >= plain_tps_ms * 1.50
    }
}

/// Skip-draft hysteresis guard for [`DsparkDriver::step_tree`]:
/// tracks rolling EWMA of neural speculative throughput (`spec_tps`) against plain decode
/// throughput (`plain_tps = 1000.0 / V(1)`).
///
/// If rolling `spec_tps < 0.985 * plain_tps` for `6` consecutive non-SAM neural steps, bypasses
/// neural drafting for an exponentially backed-off cooldown (`4 -> 8 -> 16` steps, while O(1)
/// SAM is still checked on every step!), then probes `1` neural draft step to re-engage
/// immediately as soon as entropy drops (`step_tps >= 0.985 * plain_tps`).
///
/// When `verify_obs[1] == 0` (no live plain `V(1)` observation yet) and early neural spec
/// throughput is borderline (`< 1.08 * prior_plain_tps` after `3` steps), schedules `1`
/// lightweight calibration plain step so subsequent steps compare against ground-truth live
/// `V(1)` rather than a stale cold-start prior.
#[derive(Clone, Debug)]
pub struct DsparkGuard {
    misses: u8,
    skip: u8,
    spec_tps_ewma: f64,
    obs: u32,
    low_streak: u32,
    cooldown_remaining: u32,
    cooldown_tier: usize,
    cooldown_tiers: [u32; 3],
    plain_cooldown: bool,
    low_streak_trigger: u32,
    probing: bool,
    cal_plain_pending: bool,
    cal_plain_steps: u64,
    bypass_steps: u64,
}

impl Default for DsparkGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl DsparkGuard {
    pub const RATIO_THRESH: f64 = 0.985;
    pub const CAL_PLAIN_RATIO_THRESH: f64 = 1.08;
    pub const CAL_PLAIN_AFTER_OBS: u32 = 2;
    pub const LOW_STREAK_TRIGGER: u32 = 3;
    pub const COOLDOWN_TIERS: [u32; 3] = [6, 12, 24];
    /// Dense-model (e.g. Nanbeige) skip-draft guard parameters: tighter cooldown cap (`[3, 5, 8]`)
    /// and higher streak trigger (`4`) so brief prose fluctuations never cause 24-step plain dips.
    pub const DENSE_LOW_STREAK_TRIGGER: u32 = 4;
    pub const DENSE_COOLDOWN_TIERS: [u32; 3] = [3, 5, 8];
    const EWMA_ALPHA: f64 = 0.25;

    pub fn new() -> Self {
        Self::new_for_model(true)
    }

    pub fn new_for_model(is_moe: bool) -> Self {
        Self {
            misses: 0,
            skip: 0,
            spec_tps_ewma: 0.0,
            obs: 0,
            low_streak: 0,
            cooldown_remaining: 0,
            cooldown_tier: 0,
            plain_cooldown: false,
            cooldown_tiers: if is_moe {
                Self::COOLDOWN_TIERS
            } else {
                Self::DENSE_COOLDOWN_TIERS
            },
            low_streak_trigger: if is_moe {
                Self::LOW_STREAK_TRIGGER
            } else {
                Self::DENSE_LOW_STREAK_TRIGGER
            },
            probing: false,
            cal_plain_pending: false,
            cal_plain_steps: 0,
            bypass_steps: 0,
        }
    }

    /// Favor single-token target steps when measured neural throughput
    /// falls below plain decode. The exact SAM arm still runs first.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub fn prefer_plain_cooldown(&mut self) {
        self.low_streak_trigger = 1;
        self.cooldown_tiers = [64, 96, 128];
        self.plain_cooldown = true;
    }

    pub fn reset(&mut self) {
        self.misses = 0;
        self.skip = 0;
        self.spec_tps_ewma = 0.0;
        self.obs = 0;
        self.low_streak = 0;
        self.cooldown_remaining = 0;
        self.cooldown_tier = 0;
        self.probing = false;
        self.cal_plain_pending = false;
    }

    fn observe_horizon_miss(&mut self, missed: bool) {
        self.misses = if missed { self.misses + 1 } else { 0 };
        if self.misses == 3 {
            self.skip = 3;
            self.misses = 0;
        }
    }

    /// After three consecutive anchor-only rounds, give cheap hints
    /// three turns before probing the neural arm again. Keep this state
    /// independent of the timing-based guard.
    pub fn decide_horizon(&mut self) -> GuardDecision {
        if self.skip == 0 {
            return GuardDecision::RunNeural;
        }
        self.skip -= 1;
        self.bypass_steps = self.bypass_steps.saturating_add(1);
        GuardDecision::Cooldown
    }

    /// Classify the neural-draft guard state for the 4-arm draft controller:
    /// - [`GuardDecision::CalibratePlain`]: force 1-token plain verify to measure ground-truth `V(1)`.
    /// - [`GuardDecision::Cooldown`]: skip neural drafting, keep `CheapTree` alive, else `Plain`.
    /// - [`GuardDecision::RunNeural`]: neural drafting permitted.
    #[inline]
    pub fn decide(&mut self) -> GuardDecision {
        if self.cal_plain_pending {
            self.cal_plain_pending = false;
            self.cal_plain_steps = self.cal_plain_steps.saturating_add(1);
            return GuardDecision::CalibratePlain;
        }
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
            self.bypass_steps = self.bypass_steps.saturating_add(1);
            if self.cooldown_remaining == 0 {
                self.probing = true;
            }
            GuardDecision::Cooldown
        } else {
            GuardDecision::RunNeural
        }
    }

    /// Called before neural drafting (AFTER O(1) SAM check). Returns `true` when in cooldown
    /// (or running a 1-step `V(1)` calibration plain step) and the caller should skip neural draft.
    #[inline]
    pub fn should_bypass_neural(&mut self) -> bool {
        !matches!(self.decide(), GuardDecision::RunNeural)
    }

    /// Observe one completed non-SAM neural speculative step (`tokens_out` committed in `step_ms`,
    /// compared against `plain_tps = 1000.0 / V(1)`), assuming `V(1)` is already calibrated.
    pub fn observe_neural_step(&mut self, tokens_out: usize, step_ms: f64, plain_tps: f64) {
        self.observe_neural_step_with_plain_obs(tokens_out, step_ms, plain_tps, true);
    }

    /// Observe one completed non-SAM neural speculative step with explicit `has_plain_obs`:
    /// when `has_plain_obs == false` and early rolling `spec_tps_ewma < 1.08 * plain_tps` after
    /// `CAL_PLAIN_AFTER_OBS` steps, schedules 1 lightweight calibration plain step to anchor true
    /// live `V(1)`.
    pub fn observe_neural_step_with_plain_obs(
        &mut self,
        tokens_out: usize,
        step_ms: f64,
        plain_tps: f64,
        has_plain_obs: bool,
    ) {
        self.observe_horizon_miss(tokens_out == 1);
        if !step_ms.is_finite() || step_ms <= 0.0 || !plain_tps.is_finite() || plain_tps <= 0.0 {
            return;
        }
        let step_tps = (tokens_out.max(1) as f64) * 1000.0 / step_ms.max(0.1);
        let thresh = Self::RATIO_THRESH * plain_tps;

        if self.probing {
            self.probing = false;
            self.obs = self.obs.saturating_add(1);
            if step_tps >= thresh {
                // Entropy dropped: probe beat threshold -> re-engage immediately!
                self.spec_tps_ewma = step_tps;
                self.low_streak = 0;
                self.cooldown_tier = 0;
            } else {
                // Still hard prose / low-yield -> escalate cooldown tier.
                self.spec_tps_ewma =
                    (1.0 - Self::EWMA_ALPHA) * self.spec_tps_ewma + Self::EWMA_ALPHA * step_tps;
                self.cooldown_tier = (self.cooldown_tier + 1).min(self.cooldown_tiers.len() - 1);
                self.cooldown_remaining = self.cooldown_tiers[self.cooldown_tier];
            }
            return;
        }

        if self.obs == 0 {
            self.spec_tps_ewma = step_tps;
        } else {
            self.spec_tps_ewma =
                (1.0 - Self::EWMA_ALPHA) * self.spec_tps_ewma + Self::EWMA_ALPHA * step_tps;
        }
        self.obs = self.obs.saturating_add(1);

        if self.spec_tps_ewma < thresh {
            self.low_streak = self.low_streak.saturating_add(1);
            if self.low_streak >= self.low_streak_trigger {
                self.cooldown_tier = 0;
                self.cooldown_remaining = self.cooldown_tiers[0];
                self.low_streak = 0;
            }
        } else {
            self.low_streak = 0;
            self.cooldown_tier = 0;
        }

        // If V(1) has never been measured on live silicon and spec throughput is borderline
        // (`< 1.08 * prior_plain_tps`), trigger 1 lightweight plain calibration step so the guard
        // anchors to true V(1) instead of staying blind under a pessimistic prior.
        if !has_plain_obs
            && self.cooldown_remaining == 0
            && !self.cal_plain_pending
            && self.obs >= Self::CAL_PLAIN_AFTER_OBS
            && self.spec_tps_ewma < Self::CAL_PLAIN_RATIO_THRESH * plain_tps
        {
            self.cal_plain_pending = true;
        }
    }

    #[inline]
    pub fn bypass_steps(&self) -> u64 {
        self.bypass_steps
    }

    #[inline]
    pub fn cal_plain_pending(&self) -> bool {
        self.cal_plain_pending
    }

    #[inline]
    pub fn cal_plain_steps(&self) -> u64 {
        self.cal_plain_steps
    }

    #[inline]
    pub fn cooldown_remaining(&self) -> u32 {
        self.cooldown_remaining
    }

    #[inline]
    pub fn cooldown_tier(&self) -> usize {
        self.cooldown_tier
    }

    #[inline]
    pub fn low_streak(&self) -> u32 {
        self.low_streak
    }

    #[inline]
    pub fn is_probing(&self) -> bool {
        self.probing
    }

    #[inline]
    pub fn spec_tps_ewma(&self) -> f64 {
        self.spec_tps_ewma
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
    pub sam_tree_min_match: usize,
    pub tree_enabled: bool,
    pub horizon: bool,
    pub spec_tree: horizon::TreeMode,
    pub tree_budget: horizon::AdaptiveTreeBudget,
    pub two_block_enabled: bool,
    two_block_explicit: bool,
    pub cost_model: SpecCostModel,
    pub guard: DsparkGuard,
    pub copy_survivals: CopySurvivalEstimator,
    pub indent_table: IndentReanchorTable,
    pub sam: SuffixAutomaton,
    pub recycler: TokenRecycler,
    pub ouroboros: OuroborosPool,
    pub episodic: crate::episodic::EpisodicDraftMemory,
    pub copyro_bandit: CoPyroBandit,
    pub stats: DsparkStats,
    /// Last speculative step `(pos0, committed_count)` for `rewind()`.
    last: Option<(usize, usize)>,
    /// Lane indices of the accepted root-to-node path from the last step (`0..last_path_len`),
    /// so callers reading target logits (e.g. `OxeEngine::decode_spec`) index `logits_lane(path[i])`.
    last_path: [usize; MAX_LANES],
    last_path_len: usize,
    /// Reusable buffer for packing `a + 1` committed lanes' tapped features.
    commit_taps: Vec<f32>,
    /// Reusable buffer for SAM bypass drafts.
    sam_draft_buf: Vec<u32>,
    /// Reusable buffer for CoPyro non-`[MASK]` slot seed tokens.
    copyro_seed_buf: Vec<u32>,
}

pub mod horizon;
mod sampled_tree;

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
            sam_tree_min_match: sam_tree_min_match_from_env(),
            tree_enabled: dspark_tree_enabled_from_env(),
            horizon: horizon::enabled(),
            spec_tree: horizon::TreeMode::from_env(),
            tree_budget: Default::default(),
            two_block_enabled: spec_2block_enabled_from_env(),
            two_block_explicit: spec_2block_explicit_from_env(),
            cost_model: SpecCostModel::for_desc(&eng.plan.desc),
            guard: DsparkGuard::new_for_model(eng.plan.desc.n_expert > 0),
            copy_survivals: CopySurvivalEstimator::new(),
            indent_table: IndentReanchorTable::default(),
            sam: SuffixAutomaton::new(),
            recycler: TokenRecycler::new(),
            ouroboros: OuroborosPool::new(),
            episodic: crate::episodic::EpisodicDraftMemory::new(),
            copyro_bandit: CoPyroBandit::new(),
            stats: DsparkStats::default(),
            last: None,
            last_path: [0; MAX_LANES],
            last_path_len: 0,
            commit_taps: Vec::with_capacity(MAX_LANES * tap_dim),
            sam_draft_buf: Vec::with_capacity(MAX_LANES),
            copyro_seed_buf: Vec::with_capacity(COPYRO_MAX_SEED_SLOTS),
        })
    }

    /// Accepted target verify lane indices `[path[0], ..., path[commit_m - 1]]` from the last
    /// `step` / `step_tree` / `step_plain` / `step_sampled` call. For linear or plain steps this
    /// is `[0, 1, ..., commit_m - 1]`; for branching tree steps it holds the non-linear lane IDs
    /// whose logits live in `eng.logits_lane(path[i])`.
    #[inline]
    pub fn last_path(&self) -> &[usize] {
        &self.last_path[..self.last_path_len]
    }

    #[inline]
    #[expect(clippy::needless_range_loop)]
    fn set_linear_last_path(&mut self, len: usize) {
        let n = len.min(MAX_LANES);
        for i in 0..n {
            self.last_path[i] = i;
        }
        self.last_path_len = n;
    }

    #[inline]
    pub fn set_indent_table(&mut self, table: IndentReanchorTable) {
        self.indent_table = table;
    }

    pub fn stop_policy_summary(&self) -> String {
        if self.use_optimal_stop {
            "optimal".to_string()
        } else {
            format!("fixed({:.2})", self.conf_thresh)
        }
    }

    pub fn reset(&mut self) {
        if std::env::var_os("OXE_DSPARK_LOG").is_some() && self.stats.steps > 0 {
            let es = self.episodic.stats();
            eprintln!(
                "oxe dspark: steps={} drafted={} accepted={} alpha={:.3} sam_steps={} ep_enabled={} ep_hits={} ep_ovr={} ep_acc={} ep_rej={}",
                self.stats.steps,
                self.stats.drafted,
                self.stats.accepted,
                self.stats.mean_accept(),
                self.stats.sam_steps,
                self.episodic.is_enabled(),
                es.table_hits + es.proto_hits + es.logit_boost_hits,
                es.tree_nodes_injected + es.tree_nodes_replaced + es.tree_nodes_boosted,
                es.episodic_accepted,
                es.rejections_recorded,
            );
        }
        let ctx_drop = self.model.kv_len() > 256;
        self.model.reset();
        self.sam.reset();
        self.recycler.reset();
        self.ouroboros.reset();
        self.episodic.clear();
        self.copyro_bandit.reset();
        self.cost_model.reset_session(ctx_drop);
        self.tree_budget = Default::default();
        self.guard.reset();
        self.copy_survivals.reset();
        self.last = None;
    }

    /// Re-sync draft KV position and SAM after an engine rewind or snapshot restore.
    pub fn sync(&mut self, pos: usize) {
        if std::env::var_os("OXE_DSPARK_LOG").is_some() && pos < 64 && self.stats.steps > 0 {
            let es = self.episodic.stats();
            eprintln!(
                "oxe dspark: steps={} drafted={} accepted={} alpha={:.3} sam_steps={} ep_enabled={} ep_hits={} ep_ovr={} ep_acc={} ep_rej={}",
                self.stats.steps,
                self.stats.drafted,
                self.stats.accepted,
                self.stats.mean_accept(),
                self.stats.sam_steps,
                self.episodic.is_enabled(),
                es.table_hits + es.proto_hits + es.logit_boost_hits,
                es.tree_nodes_injected + es.tree_nodes_replaced + es.tree_nodes_boosted,
                es.episodic_accepted,
                es.rejections_recorded,
            );
        }
        let prev = self.model.kv_len();
        self.model.rewind(pos);
        self.sam.rewind(pos);
        self.episodic.truncate(pos);
        let ctx_drop = prev > pos.saturating_add(256);
        if ctx_drop || pos < 64 {
            self.recycler.reset();
            self.ouroboros.reset();
            self.cost_model.reset_session(ctx_drop);
            self.tree_budget = Default::default();
            self.guard.reset();
        }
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
            kv_start: self.model.kv.start.min(self.model.kv.len),
            sam_tokens: self.sam.tokens().to_vec(),
        }
    }

    /// Restore DSpark KV length, KV start window, SAM history, and dynamic hot-vocab slice from a snapshot.
    pub fn restore_snapshot(&mut self, snap: &DsparkSnapshot) {
        let prev_len = self.model.kv_len();
        self.model.pending_taps.clear();
        self.model.pending_count = 0;
        self.model.kv.len = snap.kv_len;
        self.model.kv.start = snap.kv_start.min(snap.kv_len);
        self.sam.rebuild_from(&snap.sam_tokens);
        self.recycler.reset();
        self.ouroboros.reset();
        self.episodic.clear();
        self.episodic.observe_prefill(0, &snap.sam_tokens);
        self.copyro_bandit.reset();
        let ctx_drop = prev_len > snap.kv_len.saturating_add(256);
        if ctx_drop || snap.kv_len < 64 {
            self.cost_model.reset_session(ctx_drop);
            self.tree_budget = Default::default();
            self.guard.reset();
            if let Some(dh) = &mut self.model.draft_head {
                dh.reset_dynamic();
            }
        }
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
    #[expect(clippy::chunks_exact_to_as_chunks)]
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

        let prev_len = self.model.kv_len();
        self.model.pending_taps.clear();
        self.model.pending_count = 0;
        self.model.kv.len = kv_len;
        self.model.kv.start = 0;
        self.sam.rebuild_from(&sam_tokens);
        self.recycler.reset();
        self.ouroboros.reset();
        self.episodic.clear();
        self.episodic.observe_prefill(0, &sam_tokens);
        self.copyro_bandit.reset();
        let ctx_drop = prev_len > kv_len.saturating_add(256);
        if ctx_drop || kv_len < 64 {
            self.cost_model.reset_session(ctx_drop);
            self.tree_budget = Default::default();
            self.guard.reset();
            if let Some(dh) = &mut self.model.draft_head {
                dh.reset_dynamic();
            }
        }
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
        let max_ctx = dspark_max_ctx_from_env();
        if toks.len() > max_ctx {
            let skip = toks.len() - max_ctx;
            let tap_dim = self.model.fc.k();
            self.model
                .push_target_features(team, &tapped[skip * tap_dim..], p0 + skip, max_ctx);
        } else {
            self.model
                .push_target_features(team, tapped, p0, toks.len());
        }
        self.sam.extend_slice(toks);
        self.episodic.observe_prefill(p0, toks);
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
            let hist = self.sam.tokens();
            let h_len = hist.len();
            let p3 = if h_len >= 2 {
                Some(hist[h_len - 2])
            } else {
                None
            };
            let p2 = if h_len >= 1 {
                Some(hist[h_len - 1])
            } else {
                None
            };
            self.episodic.record_committed(p3, p2, x, g, p);
            self.sam.extend(x);
        }
        self.model.observe_tokens(&[x, g]);
        self.stats.inject_s += t1.elapsed().as_secs_f64();
        self.stats.plain_steps += 1;
        self.last = Some((p, 1));
        self.set_linear_last_path(1);
        out.push(g);
    }

    /// Try Arm 1 (`DraftArm::LinearCopy`) against live `SuffixAutomaton`:
    /// 1) exact suffix match (`LiveSam`),
    /// 2) indentation-normalized suffix re-anchor (`ReanchoredSam`),
    /// 3) 1-token skip-anchor edit re-anchor (`ReanchoredSam`).
    fn try_linear_copy_sam(
        &mut self,
        x: u32,
        p: usize,
        sam_min_match: usize,
        sam_k_max: usize,
        adaptive: bool,
    ) -> Option<(LinearCopySource, usize)> {
        if !self.sam_enabled || sam_k_max < SAM_MIN_AVAIL || self.sam.len() != p {
            return None;
        }
        let base_k_max = sam_k_max.min(SPEC_TREE_MAX_VERIFY - 1);
        if let Some(ml) = self.sam.try_draft_with_match_len(
            x,
            sam_min_match,
            SAM_MIN_AVAIL,
            sam_k_max,
            &mut self.sam_draft_buf,
        ) {
            let avail = self.sam_draft_buf.len();
            if !self.cost_model.is_moe()
                || !self
                    .copy_survivals
                    .allow_burst31(LinearCopySource::LiveSam, ml, avail)
            {
                self.sam_draft_buf.truncate(base_k_max);
            }
            return Some((LinearCopySource::LiveSam, ml));
        }
        if adaptive {
            if let Some(ml) =
                horizon::periodic_copy(self.sam.tokens(), x, base_k_max, &mut self.sam_draft_buf)
            {
                return Some((LinearCopySource::LiveSam, ml));
            }
        }
        let reanchor_min = sam_min_match.max(5);
        let reanchor_k_max = self.copy_survivals.reanchor_draft_cap(base_k_max);
        if !self.indent_table.is_empty() && reanchor_k_max >= SAM_MIN_AVAIL {
            let live_toks = self.sam.tokens();
            let mut tail = [0u32; 25];
            let keep = live_toks.len().min(24);
            tail[..keep].copy_from_slice(&live_toks[live_toks.len() - keep..]);
            tail[keep] = x;
            if let Some((ml, _, _)) = self.indent_table.try_reanchor_tail(
                &tail[..=keep],
                |alt, out| {
                    self.sam.try_draft_slice_with_match_len(
                        alt,
                        reanchor_min,
                        SAM_MIN_AVAIL,
                        reanchor_k_max,
                        out,
                    )
                },
                &mut self.sam_draft_buf,
            ) {
                return Some((LinearCopySource::ReanchoredSam, ml));
            }
        }
        // 1-token skip-anchor re-anchoring requires strong structural framing (`>= 3` left + `>= 2`
        // right, `>= 6` total) so it recovers code-edit renames without firing false prose matches.
        let skip_min_total = sam_min_match.max(6);
        if reanchor_k_max >= SAM_MIN_AVAIL {
            if let Some(ml) = self.sam.try_draft_reanchored(
                x,
                3,
                2,
                skip_min_total,
                SAM_MIN_AVAIL,
                reanchor_k_max,
                &mut self.sam_draft_buf,
            ) {
                return Some((LinearCopySource::ReanchoredSam, ml));
            }
        }
        None
    }

    /// Build a zero-neural `CandidateTree` (`DraftArm::CheapTree`) from short SAM (`min>=2`),
    /// external history hints (e.g. `WorkspaceSam` `min>=4`), `OuroborosPool`, and `TokenRecycler`.
    fn build_cheap_candidate_tree(
        &self,
        x: u32,
        p: usize,
        prev_tok: Option<u32>,
        allow_branching: bool,
        cap: usize,
        extra_hints: &[(usize, &[u32])],
    ) -> CandidateTree {
        let mut cand = CandidateTree::root_only(x);
        if self.sam_enabled && self.sam.len() == p {
            merge_sam_into_candidate_tree(&self.sam, x, 2, cap, &mut cand);
        }
        if !extra_hints.is_empty() {
            merge_external_hints_into_candidate_tree(extra_hints, cap, &mut cand);
        }
        merge_recycled_into_candidate_tree(
            &self.ouroboros,
            &self.recycler,
            prev_tok,
            x,
            cap,
            &mut cand,
        );
        if self.episodic.is_enabled() {
            let hist_tail = if self.sam.len() == p {
                let st = self.sam.tokens();
                &st[st.len().saturating_sub(2)..]
            } else {
                &[]
            };
            let _ = crate::episodic::merge_episodic_into_candidate_tree(
                &self.episodic,
                hist_tail,
                None,
                cap,
                &mut cand,
            );
        }
        if !allow_branching && cand.len > 1 {
            restrict_candidate_to_linear(&cand)
        } else {
            cand
        }
    }

    /// Execute Arm 1 (`DraftArm::LinearCopy`) verify with empirical per-source & match-length
    /// survivals so Mid-Verify Lane Drop and Two-Wave Conditional `Head` fire on early divergence.
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::needless_range_loop)]
    fn execute_linear_copy<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        verify_pool: Option<&P>,
        x: u32,
        p: usize,
        source: LinearCopySource,
        match_len: usize,
        out: &mut Vec<u32>,
    ) {
        let k = self.sam_draft_buf.len();
        let n = k + 1;
        let t1 = Instant::now();
        let mut vt = [0u32; MAX_LANES];
        let mut surv = [1.0f32; MAX_LANES];
        vt[0] = x;
        vt[1..=k].copy_from_slice(&self.sam_draft_buf[..k]);
        self.copy_survivals
            .fill_survivals(source, match_len, k, &mut surv[..n]);
        let vpool = eng.select_verify_team_for(pool, verify_pool, n);
        let (g, active) = eng.verify_copy(vpool, &vt[..n], &surv[..n]);
        self.recycler.observe_verify(&vt[..active], &g[..active]);
        self.ouroboros
            .harvest_verify_linear(&vt[..active], &g[..active]);
        let a = exact_copy_prefix(&vt[..n], &g[..active]);
        eng.commit(a + 1);
        let t2 = Instant::now();
        let verify_ms = (t2 - t1).as_secs_f64() * 1e3;
        self.copy_survivals.observe(source, k, a);
        let drop_layer = eng.last_verify_drop_layer();
        self.cost_model.observe_verify_tree_with_drop(
            n,
            active,
            0,
            0,
            drop_layer,
            eng.plan.desc.n_layer,
            verify_ms,
        );

        self.commit_taps.clear();
        for ln in 0..=a {
            self.commit_taps.extend_from_slice(eng.tapped_lane(ln));
        }
        self.model
            .queue_target_features(&self.commit_taps, p, a + 1);
        if self.sam.len() == p {
            let hist = self.sam.tokens();
            let hist_tail = &hist[hist.len().saturating_sub(2)..];
            self.episodic
                .observe_verify_linear(hist_tail, &vt[..active], a, g[a], p, None);
            self.sam.extend(x);
            for i in 0..a {
                self.sam.extend(self.sam_draft_buf[i]);
            }
        }
        out.extend_from_slice(&self.sam_draft_buf[..a]);
        out.push(g[a]);
        self.model.observe_tokens(out);
        let t3 = Instant::now();

        self.last = Some((p, a + 1));
        self.set_linear_last_path(a + 1);
        let s = &mut self.stats;
        s.steps += 1;
        s.drafted += k as u64;
        s.accepted += a as u64;
        s.sam_steps += 1;
        s.sam_drafted += k as u64;
        s.sam_accepted += a as u64;
        if source == LinearCopySource::ReanchoredSam {
            s.reanchor_steps += 1;
        }
        for i in 0..a {
            s.accepted_at[i] += 1;
        }
        s.tokens_out += a as u64 + 1;
        s.verify_s += (t2 - t1).as_secs_f64();
        s.inject_s += (t3 - t2).as_secs_f64();
    }

    /// Execute Arm 2 (`DraftArm::CheapTree`) verify (`0.00 ms` neural draft, exact target verify
    /// with Mid-Verify Lane Drop & Two-Wave `Head`, lazy tap queue, no neural guard update).
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::needless_range_loop)]
    fn execute_cheap_tree<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        verify_pool: Option<&P>,
        x: u32,
        p: usize,
        tree: &DsparkTreeDraft,
        out: &mut Vec<u32>,
    ) {
        let n = tree.len;
        let is_tree = (1..n).any(|i| tree.parents[i] != (i as i32) - 1);
        let t1 = Instant::now();
        let vpool = eng.select_verify_team_for(pool, verify_pool, n);
        let (g, active) = eng.verify_with_survivals(
            vpool,
            &tree.tokens[..n],
            is_tree.then_some(&tree.parents[..n]),
            &tree.survivals[..n],
        );
        self.recycler
            .observe_verify(&tree.tokens[..active], &g[..active]);
        self.ouroboros.harvest_verify_tree(
            &tree.tokens[..active],
            &tree.parents[..active],
            &g[..active],
        );

        let mut path = [0usize; MAX_LANES];
        let commit_m = tree.walk_path(&g[..active], &mut path, out, None);
        let a = commit_m - 1;
        if is_tree {
            eng.commit_tree(&path[..commit_m]);
        } else {
            eng.commit(commit_m);
        }
        let t2 = Instant::now();
        let verify_ms = (t2 - t1).as_secs_f64() * 1e3;
        let planned_sibs = SpecCostModel::count_tree_siblings(&tree.parents[..n]);
        let active_sibs = SpecCostModel::count_tree_siblings(&tree.parents[..active]);
        let drop_layer = eng.last_verify_drop_layer();
        self.cost_model.observe_verify_tree_with_drop(
            n,
            active,
            planned_sibs,
            active_sibs,
            drop_layer,
            eng.plan.desc.n_layer,
            verify_ms,
        );

        self.commit_taps.clear();
        for &ln in &path[..commit_m] {
            self.commit_taps.extend_from_slice(eng.tapped_lane(ln));
        }
        self.model
            .queue_target_features(&self.commit_taps, p, commit_m);
        if self.sam.len() == p {
            let hist = self.sam.tokens();
            let hist_tail = &hist[hist.len().saturating_sub(2)..];
            self.episodic.observe_verify_tree(
                hist_tail,
                &tree.tokens[..active],
                &tree.parents[..active],
                active,
                &path[..commit_m],
                out[a],
                p,
                None,
            );
            self.sam.extend(x);
            for &tok in &out[..a] {
                self.sam.extend(tok);
            }
        }
        self.model.observe_tokens(out);
        let t3 = Instant::now();

        self.last = Some((p, commit_m));
        self.last_path[..commit_m].copy_from_slice(&path[..commit_m]);
        self.last_path_len = commit_m;

        let s = &mut self.stats;
        s.steps += 1;
        s.drafted += (n - 1) as u64;
        s.accepted += a as u64;
        s.cheap_tree_steps += 1;
        for i in 0..a {
            s.accepted_at[i] += 1;
        }
        s.tokens_out += commit_m as u64;
        s.verify_s += (t2 - t1).as_secs_f64();
        s.inject_s += (t3 - t2).as_secs_f64();
    }

    /// One 100% lossless greedy speculative step using the 4-arm draft controller:
    /// 1) `LinearCopy` (SAM / indent re-anchor / 1-token skip-anchor with empirical survivals),
    /// 2) `CheapTree` (short SAM + WorkspaceSam + Ouroboros + TokenRecycler during neural cooldown
    ///    or when cheap hints alone already beat neural throughput),
    /// 3) `NeuralPlusHints` (best-first pairwise tree + Sequoia 2D Tree-DP + mid-verify lane drop),
    /// 4) `Plain` (`T = 1`).
    pub fn step_tree<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        x: u32,
        out: &mut Vec<u32>,
    ) {
        self.step_tree_with_hints(eng, pool, x, &[], out);
    }

    /// Like [`Self::step_tree`], also grafting external `(match_len, tokens)` hints (e.g.
    /// cross-turn `WorkspaceSam` branches from `OxeEngine`) into `CheapTree` and `NeuralPlusHints`.
    pub fn step_tree_with_hints<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        x: u32,
        extra_hints: &[(usize, &[u32])],
        out: &mut Vec<u32>,
    ) {
        self.step_tree_with_hints_and_verify_pool(eng, pool, None, x, extra_hints, out);
    }

    /// Like [`Self::step_tree_with_hints`], automatically unclamping `T >= 4` speculative verify
    /// onto `verify_pool` (e.g. `prefill_pool`, 12c Yoga / 8c Mini) when wider than `pool`.
    #[expect(clippy::needless_range_loop)]
    pub fn step_tree_with_hints_and_verify_pool<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        verify_pool: Option<&P>,
        x: u32,
        extra_hints: &[(usize, &[u32])],
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let p = eng.pos();
        let max_verify = eng
            .verify_lanes()
            .min(MAX_LANES)
            .min(eng.n_ctx.saturating_sub(p));
        let single_cap = self.model.cfg.max_draft_tokens();
        let sam_k_max = if self.depth >= single_cap {
            max_verify.saturating_sub(1)
        } else {
            self.depth.min(max_verify.saturating_sub(1))
        };
        let k_max = self.depth.min(single_cap).min(max_verify.saturating_sub(1));
        if k_max == 0 || self.model.kv_len() != p {
            self.step_plain(eng, pool, x, out);
            return;
        }

        // Sync zero-RAM `:fast` prefix slice cap (`0` = keep full/strict vocab; explicit `>0` caps prefix)
        // BEFORE `observe_tokens` so any misses outside an explicit cap land in `dyn_w`!
        let fast_cap = eng.fast_vocab_cap();
        self.model.set_fast_vocab_cap(fast_cap);
        self.model.observe_tokens(&[x]);

        // Arm 1: `LinearCopy` (0.00 ms SAM / indent-aware / skip-anchor copy with empirical survivals!).
        let sam_min_match = SAM_MIN_MATCH;
        let fusion = self.tree_enabled
            && eng.plan.desc.n_recurrent() == 0
            && self.spec_tree.enabled(self.horizon);
        let sam_k_max = if fusion || self.horizon {
            sam_k_max.min(SPEC_TREE_MAX_VERIFY - 1)
        } else {
            sam_k_max
        };
        let copy = self.try_linear_copy_sam(x, p, sam_min_match, sam_k_max, self.horizon);
        if copy.is_some() && self.horizon {
            self.episodic
                .filter_copy(self.sam.tokens(), x, &mut self.sam_draft_buf);
        }
        if let Some((src, match_len)) = copy.filter(|_| !self.sam_draft_buf.is_empty()) {
            // During a plain cooldown, probe an unproven copy with at most
            // four lanes. Exact, high-confidence edit bursts stay uncapped.
            if self.guard.plain_cooldown
                && !self.horizon
                && self.guard.cooldown_remaining() > 0
                && !self.copy_survivals.is_high_confidence_exact(src, match_len)
            {
                self.sam_draft_buf.truncate(3);
            }
            self.execute_linear_copy(eng, pool, verify_pool, x, p, src, match_len, out);
            return;
        }

        let tree_max_verify = max_verify.min(SPEC_TREE_MAX_VERIFY);
        let budget = if self.depth >= single_cap {
            tree_max_verify
        } else {
            (k_max + 1).min(tree_max_verify)
        };
        let adaptive = self.horizon;
        let cand_cap = if fusion {
            horizon::FUSION_HINT_CAP
        } else if adaptive {
            horizon::capacity(budget, single_cap)
        } else {
            (budget * 2).clamp(16, TREE_DP_MAX_CAND)
        };
        let prev_tok = self.sam.tokens().last().copied();

        // Guard decision + Arm 2 (`CheapTree`) vs Arm 4 (`Plain`).
        match if adaptive {
            self.guard.decide_horizon()
        } else {
            self.guard.decide()
        } {
            GuardDecision::CalibratePlain => {
                self.step_plain(eng, pool, x, out);
                return;
            }
            GuardDecision::Cooldown if self.guard.plain_cooldown && !adaptive => {
                self.step_plain(eng, pool, x, out);
                return;
            }
            GuardDecision::Cooldown => {
                let mut cheap_cand =
                    self.build_cheap_candidate_tree(x, p, prev_tok, true, cand_cap, extra_hints);
                if cheap_cand.len >= 3 {
                    let cheap_sel = if adaptive {
                        self.episodic
                            .filter_tree(self.sam.tokens(), &mut cheap_cand);
                        horizon::select(&cheap_cand, budget)
                    } else {
                        self.cost_model.select_optimal_subtree_2d_with_draft_ms(
                            &cheap_cand,
                            budget,
                            1.0,
                            0.0,
                        )
                    };
                    if (adaptive && cheap_sel.len >= 2)
                        || (!adaptive
                            && cheap_tree_beats_neural(&cheap_sel, &self.cost_model, &self.guard))
                    {
                        let tree = cheap_sel.to_dspark_tree();
                        self.execute_cheap_tree(eng, pool, verify_pool, x, p, &tree, out);
                        return;
                    }
                }
                self.step_plain(eng, pool, x, out);
                return;
            }
            GuardDecision::RunNeural => {
                // Cheap hints are grafted into Arm 3 (`NeuralPlusHints`) alongside DSpark; never
                // bypass neural drafting with uncalibrated 2-token hint trees during `RunNeural`.
            }
        }

        // Arm 3: `NeuralPlusHints` (fused single-job Tree-DSpark + cheap hints + Sequoia 2D Tree-DP).
        let copyro_arm = if query_copyro_seed(
            &self.sam,
            self.sam_enabled && self.sam.len() == p,
            &self.ouroboros,
            prev_tok,
            x,
            k_max.saturating_sub(1).max(2).min(k_max),
            &mut self.copyro_seed_buf,
        ) {
            Some(self.copyro_bandit.choose_arm())
        } else {
            None
        };
        let seed_slice: &[u32] = if copyro_arm == Some(CoPyroArm::Seeded) {
            &self.copyro_seed_buf
        } else {
            &[]
        };
        let ep_hist_tail: &[u32] = if self.episodic.is_enabled() && self.sam.len() == p {
            let st = self.sam.tokens();
            &st[st.len().saturating_sub(2)..]
        } else {
            &[]
        };
        let mut sources = horizon::FusionSources::default();
        let neural_cap = if fusion {
            horizon::FUSION_NEURAL_CAP
        } else {
            cand_cap
        };
        let ep_ctx = self
            .episodic
            .is_enabled()
            .then_some((&self.episodic, ep_hist_tail));
        let t0 = Instant::now();
        let mut cand = self.model.draft_block_candidate_tree_seeded_with_episodic(
            pool,
            eng,
            x,
            p,
            neural_cap,
            DEFAULT_DSPARK_TREE_TAU_STOP,
            seed_slice,
            if fusion { None } else { ep_ctx },
        );
        if fusion {
            sources = horizon::FusionSources::neural(&cand);
            sources.workspace(&mut cand, extra_hints);
        }

        // 2b. Unified Hybrid SAM (min>=2) + WorkspaceSam + Ouroboros + TokenRecycling + Episodic merge (0.00 ms).
        if self.sam_enabled && self.sam_tree_min_match >= 2 && self.sam.len() == p {
            merge_sam_into_candidate_tree(
                &self.sam,
                x,
                self.sam_tree_min_match,
                cand_cap,
                &mut cand,
            );
        }
        if !fusion && !extra_hints.is_empty() {
            merge_external_hints_into_candidate_tree(extra_hints, cand_cap, &mut cand);
        }
        merge_recycled_into_candidate_tree(
            &self.ouroboros,
            &self.recycler,
            prev_tok,
            x,
            cand_cap,
            &mut cand,
        );
        let ep_merge = if self.episodic.is_enabled() {
            crate::episodic::merge_episodic_into_candidate_tree(
                &self.episodic,
                ep_hist_tail,
                self.model.last_draft_hidden(0),
                if fusion { TREE_DP_MAX_CAND } else { cand_cap },
                &mut cand,
            )
        } else {
            crate::episodic::EpisodicMergeResult::default()
        };
        sources.episodic(ep_merge.touched_mask);
        let (ep_edges, n_ep_edges) =
            crate::episodic::collect_episodic_edges(&cand, ep_merge.touched_mask);
        let t1_b1 = Instant::now();
        let b1_draft_ms = (t1_b1 - t0).as_secs_f64() * 1e3;
        self.cost_model.observe_draft(b1_draft_ms);

        // 2c. Conditional 2-Block Chaining (`OXE_SPEC_2BLOCK`):
        // when SAM did not bypass, `budget >= 12`, Block 1 depth-7 survival `S_7 >= 0.55`, AND
        // the economic cost gate passes (default OFF on MoE when `draft_ms > 4.5 ms`),
        // chain a 2nd DSpark micro-pass anchored at `d_7` (`pos = p + 7`) for up to 14 drafts (`T <= 15`).
        let fast = eng.relax_delta() > 0.0;
        let cal = self
            .cost_model
            .calibration_factor_for(self.model.conf_proj_w.is_some(), fast);
        let mut block2_ms = 0.0f64;
        let mut block2_ran = false;
        if adaptive {
            self.episodic.filter_tree(ep_hist_tail, &mut cand);
        }
        let b1_depth = single_cap.min(7) as u8;
        if let Some((d7_idx, d7_tok, s7)) = cand.best_node_at_depth(b1_depth) {
            let mut b1_exp_toks = 1.0f64;
            let mut walk = d7_idx;
            while walk > 0 {
                b1_exp_toks += (cand.raw_survivals[walk] as f64 * cal).clamp(0.0, 1.0);
                let par = cand.parents[walk];
                if par < 0 {
                    break;
                }
                walk = par as usize;
            }
            let chain = if adaptive {
                self.two_block_enabled && horizon::chain(budget, s7)
            } else {
                self.cost_model.should_chain_second_block_cost(
                    self.two_block_enabled,
                    self.two_block_explicit,
                    false,
                    budget,
                    s7,
                    b1_exp_toks,
                    b1_depth as usize + 1,
                    fast,
                )
            };
            if chain && p + (b1_depth as usize) + 1 < eng.n_ctx {
                let rem_drafts = (budget - 1)
                    .saturating_sub(b1_depth as usize)
                    .min(single_cap)
                    .min(eng.n_ctx.saturating_sub(p + b1_depth as usize + 1));
                if rem_drafts > 0 {
                    block2_ran = true;
                    let tb2 = Instant::now();
                    let (b2_toks, b2_confs) = self.model.draft_block(
                        pool,
                        eng,
                        d7_tok,
                        p + b1_depth as usize,
                        rem_drafts,
                        0.0,
                        ConfMode::PerToken,
                    );
                    block2_ms = tb2.elapsed().as_secs_f64() * 1e3;
                    let mut rel_surv = [0.0f32; MAX_LANES];
                    let mut cur_s = 1.0f32;
                    let n2 = b2_toks.len().min(b2_confs.len()).min(MAX_LANES);
                    for i in 0..n2 {
                        cur_s *= b2_confs[i].clamp(0.0, 1.0);
                        rel_surv[i] = cur_s;
                    }
                    if cand.chain_block2(d7_idx, &b2_toks[..n2], &rel_surv[..n2], adaptive) > 0 {
                        self.stats.two_block_steps += 1;
                    }
                }
            }
        }
        let t1 = Instant::now();
        let draft_ms = (t1 - t0).as_secs_f64() * 1e3;

        // 2d. Exact Sequoia / OPT-Tree 2D Tree-DP over concave MoE cost model (`< 15 us`, zero alloc).
        let sel = if adaptive || fusion {
            if adaptive && cand.block2_start < cand.len {
                self.episodic.filter_tree(ep_hist_tail, &mut cand);
            }
            if fusion {
                self.tree_budget.select(&cand, budget, &sources, |n, s| {
                    self.cost_model.horizon_verify_ms(n, s)
                })
            } else {
                horizon::select(&cand, budget)
            }
        } else {
            self.cost_model
                .select_optimal_subtree_2d(&cand, budget, cal, block2_ms)
        };
        let tree = sel.to_dspark_tree();

        if tree.len <= 1 {
            self.stats.draft_s += (t1 - t0).as_secs_f64();
            let tp0 = Instant::now();
            self.step_plain(eng, pool, x, out);
            let plain_ms = tp0.elapsed().as_secs_f64() * 1e3;
            let plain_tps = 1000.0 / self.cost_model.plain_verify_ms();
            self.guard.observe_neural_step_with_plain_obs(
                1,
                draft_ms + plain_ms,
                plain_tps,
                self.cost_model.has_plain_obs(),
            );
            return;
        }

        // 3. Target tree verification with mid-verify lane dropping!
        let n = tree.len;
        let vpool = eng.select_verify_team_for(pool, verify_pool, n);
        let (g, active) = eng.verify_with_survivals(
            vpool,
            &tree.tokens[..n],
            Some(&tree.parents[..n]),
            &tree.survivals[..n],
        );
        self.recycler
            .observe_verify(&tree.tokens[..active], &g[..active]);
        self.ouroboros.harvest_verify_tree(
            &tree.tokens[..active],
            &tree.parents[..active],
            &g[..active],
        );

        let mut path = [0usize; MAX_LANES];
        let commit_m = tree.walk_verified(eng, &g[..active], &mut path, out);
        if fusion {
            self.tree_budget.observe(&sel, &path[..commit_m]);
        }
        let a = commit_m - 1;
        if let Some(arm) = copyro_arm {
            self.copyro_bandit.observe(arm, a);
        }
        eng.commit_tree(&path[..commit_m]);
        let t2 = Instant::now();
        let verify_ms = (t2 - t1).as_secs_f64() * 1e3;
        let planned_sibs = SpecCostModel::count_tree_siblings(&tree.parents[..n]);
        let active_sibs = SpecCostModel::count_tree_siblings(&tree.parents[..active]);
        let drop_layer = eng.last_verify_drop_layer();
        self.cost_model.observe_verify_tree_with_drop(
            n,
            active,
            planned_sibs,
            active_sibs,
            drop_layer,
            eng.plan.desc.n_layer,
            verify_ms,
        );
        self.cost_model.observe_tree_acceptance_for(
            &tree,
            &path[..commit_m],
            active,
            self.model.conf_proj_w.is_some(),
            fast,
        );
        let plain_tps = 1000.0 / self.cost_model.plain_verify_ms();
        self.guard.observe_neural_step_with_plain_obs(
            commit_m,
            draft_ms + verify_ms,
            plain_tps,
            self.cost_model.has_plain_obs(),
        );

        // Gather tapped hidden states STRICTLY along `path[0..commit_m]`!
        self.commit_taps.clear();
        for &ln in &path[..commit_m] {
            self.commit_taps.extend_from_slice(eng.tapped_lane(ln));
        }
        self.model
            .queue_target_features(&self.commit_taps, p, commit_m);
        if self.sam.len() == p {
            let hist = self.sam.tokens();
            let hist_tail = &hist[hist.len().saturating_sub(2)..];
            let div_depth = tree.depth[path[commit_m - 1]] as usize;
            let div_hidden = if !block2_ran {
                self.model.last_draft_hidden(div_depth)
            } else {
                None
            };
            self.episodic.observe_verify_tree(
                hist_tail,
                &tree.tokens[..active],
                &tree.parents[..active],
                active,
                &path[..commit_m],
                out[a],
                p,
                div_hidden,
            );
            let ep_acc = crate::episodic::count_accepted_episodic_edges(
                &tree.tokens[..active],
                &path[..commit_m],
                &ep_edges[..n_ep_edges],
            );
            self.episodic.record_episodic_accepted(ep_acc);
            self.sam.extend(x);
            for &tok in &out[..a] {
                self.sam.extend(tok);
            }
        }
        self.model.observe_tokens(out);
        let t3 = Instant::now();

        self.last = Some((p, commit_m));
        self.last_path[..commit_m].copy_from_slice(&path[..commit_m]);
        self.last_path_len = commit_m;

        let ep_snap = self.episodic.stats();
        let s = &mut self.stats;
        s.steps += 1;
        s.drafted += (n - 1) as u64;
        s.accepted += a as u64;
        s.episodic_hits = ep_snap.table_hits + ep_snap.proto_hits + ep_snap.logit_boost_hits;
        s.episodic_overrides =
            ep_snap.tree_nodes_injected + ep_snap.tree_nodes_replaced + ep_snap.tree_nodes_boosted;
        s.episodic_accepted = ep_snap.episodic_accepted;
        for i in 0..a {
            s.accepted_at[i] += 1;
        }
        s.tokens_out += commit_m as u64;
        s.draft_s += (t1 - t0).as_secs_f64();
        s.verify_s += (t2 - t1).as_secs_f64();
        s.inject_s += (t3 - t2).as_secs_f64();

        if std::env::var_os("OXE_DSPARK_TRACE").is_some() {
            eprintln!(
                "oxe dspark tree step: pos={p} x={x} nodes={n} active={active} parents={:?} path={:?} accept={a}/{} draft={:.2}ms verify={:.2}ms ep_hits={} ep_ovr={} ep_acc={}",
                &tree.parents[..n],
                &path[..commit_m],
                n - 1,
                draft_ms,
                verify_ms,
                s.episodic_hits,
                s.episodic_overrides,
                s.episodic_accepted,
            );
        }
    }

    /// One 100% lossless greedy speculative step:
    /// - When `tree_enabled` is on (default, `OXE_DSPARK_TREE=1`) and the target is pure-attention,
    ///   delegates to [`DsparkDriver::step_tree`] (4-arm controller + mid-verify lane drop).
    /// - Otherwise runs linear 4-arm drafting with empirical SAM survivals, linear `CheapTree`
    ///   during cooldown, and `SpecCostModel` / `conf_thresh`.
    pub fn step<P: Team + ?Sized>(&mut self, eng: &Engine, pool: &P, x: u32, out: &mut Vec<u32>) {
        self.step_with_hints(eng, pool, x, &[], out);
    }

    /// Like [`Self::step`], also accepting external `(match_len, tokens)` hints (e.g. cross-turn
    /// `WorkspaceSam` branches from `OxeEngine`).
    pub fn step_with_hints<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        x: u32,
        extra_hints: &[(usize, &[u32])],
        out: &mut Vec<u32>,
    ) {
        self.step_with_hints_and_verify_pool(eng, pool, None, x, extra_hints, out);
    }

    /// Like [`Self::step_with_hints`], automatically unclamping `T >= 4` speculative verify onto
    /// `verify_pool` (e.g. `prefill_pool`, 12c Yoga / 8c Mini) when wider than `pool`.
    #[expect(clippy::needless_range_loop)]
    pub fn step_with_hints_and_verify_pool<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        verify_pool: Option<&P>,
        x: u32,
        extra_hints: &[(usize, &[u32])],
        out: &mut Vec<u32>,
    ) {
        if self.tree_enabled
            && eng.plan.desc.n_recurrent() == 0
            && self.model.markov_mode == MarkovMode::Top64
        {
            self.step_tree_with_hints_and_verify_pool(eng, pool, verify_pool, x, extra_hints, out);
            return;
        }
        out.clear();
        let p = eng.pos();
        let adaptive = self.horizon;
        let k_max = self
            .depth
            .min(self.model.cfg.max_draft_tokens())
            .min(if adaptive {
                SPEC_TREE_MAX_VERIFY - 1
            } else {
                MAX_LANES - 1
            })
            .min(eng.verify_lanes().saturating_sub(1))
            .min(eng.n_ctx.saturating_sub(p + 1));
        if k_max == 0 || self.model.kv_len() != p {
            self.step_plain(eng, pool, x, out);
            return;
        }

        self.model.observe_tokens(&[x]);

        // Arm 1: `LinearCopy` (SAM / indent re-anchor / 1-token skip-anchor with empirical survivals!).
        let sam_min_match = SAM_MIN_MATCH;
        let copy = self.try_linear_copy_sam(x, p, sam_min_match, k_max, adaptive);
        if adaptive && copy.is_some() {
            self.episodic
                .filter_copy(self.sam.tokens(), x, &mut self.sam_draft_buf);
        }
        if let Some((src, match_len)) = copy.filter(|_| !self.sam_draft_buf.is_empty()) {
            self.execute_linear_copy(eng, pool, verify_pool, x, p, src, match_len, out);
            return;
        }

        // Guard decision + linear Arm 2 (`CheapTree`) vs Arm 4 (`Plain`).
        let allow_branching = eng.plan.desc.n_recurrent() == 0;
        let budget = (k_max + 1).min(SPEC_TREE_MAX_VERIFY);
        let prev_tok = self.sam.tokens().last().copied();
        match if adaptive {
            self.guard.decide_horizon()
        } else {
            self.guard.decide()
        } {
            GuardDecision::CalibratePlain => {
                self.step_plain(eng, pool, x, out);
                return;
            }
            GuardDecision::Cooldown => {
                let mut cheap_cand = self.build_cheap_candidate_tree(
                    x,
                    p,
                    prev_tok,
                    allow_branching,
                    budget,
                    extra_hints,
                );
                if cheap_cand.len >= 3 {
                    let cheap_sel = if adaptive {
                        self.episodic
                            .filter_tree(self.sam.tokens(), &mut cheap_cand);
                        horizon::select(&cheap_cand, budget)
                    } else {
                        self.cost_model.select_optimal_subtree_2d_with_draft_ms(
                            &cheap_cand,
                            budget,
                            1.0,
                            0.0,
                        )
                    };
                    if (adaptive && cheap_sel.len >= 2)
                        || (!adaptive
                            && cheap_tree_beats_neural(&cheap_sel, &self.cost_model, &self.guard))
                    {
                        let tree = cheap_sel.to_dspark_tree();
                        self.execute_cheap_tree(eng, pool, verify_pool, x, p, &tree, out);
                        return;
                    }
                }
                self.step_plain(eng, pool, x, out);
                return;
            }
            GuardDecision::RunNeural => {
                // Cheap hints are grafted into Arm 3 (`NeuralPlusHints`) alongside DSpark; never
                // bypass neural drafting with uncalibrated 2-token hint trees during `RunNeural`.
            }
        }

        // 2. Neural fused single-job draft_block (also lazily flushes pending_taps!).
        let t0 = Instant::now();
        let inner_thresh = if self.use_optimal_stop && !adaptive {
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
        let fast = eng.relax_delta() > 0.0;
        if adaptive {
            self.episodic.filter_copy(self.sam.tokens(), x, &mut drafts);
            confs.truncate(drafts.len());
        } else if self.use_optimal_stop && !drafts.is_empty() {
            let k_opt =
                self.cost_model
                    .choose_k_for(&confs, self.model.conf_proj_w.is_some(), fast);
            drafts.truncate(k_opt);
            confs.truncate(k_opt);
        }

        if drafts.is_empty() {
            if adaptive {
                self.guard.observe_horizon_miss(true);
            }
            self.stats.draft_s += (t1 - t0).as_secs_f64();
            self.step_plain(eng, pool, x, out);
            return;
        }

        let k = drafts.len();
        let mut vt = [0u32; MAX_LANES];
        vt[0] = x;
        vt[1..=k].copy_from_slice(&drafts[..k]);
        let vpool = eng.select_verify_team_for(pool, verify_pool, k + 1);
        let g = eng.verify(vpool, &vt[..=k]);
        self.recycler.observe_verify(&vt[..=k], &g[..=k]);
        self.ouroboros.harvest_verify_linear(&vt[..=k], &g[..=k]);
        let mut a = 0usize;
        while a < k {
            let d = drafts[a];
            let ok = if d == g[a] {
                true
            } else if fast {
                let (pred_id, pred_val) = eng.gather_argmax_val(a);
                eng.accepts_child(a, a + 1, d, pred_id, pred_val).is_some()
            } else {
                false
            };
            if ok {
                a += 1;
            } else {
                break;
            }
        }
        eng.commit(a + 1);
        if adaptive {
            self.guard.observe_horizon_miss(a == 0);
        }
        let t2 = Instant::now();
        let verify_ms = (t2 - t1).as_secs_f64() * 1e3;
        self.cost_model.observe_verify(k + 1, verify_ms);
        self.cost_model
            .observe_acceptance_for(&confs, a, self.model.conf_proj_w.is_some(), fast);

        // Lazily queue the `a + 1` committed tapped hidden states (flushed on next neural draft!).
        self.commit_taps.clear();
        for ln in 0..=a {
            self.commit_taps.extend_from_slice(eng.tapped_lane(ln));
        }
        self.model
            .queue_target_features(&self.commit_taps, p, a + 1);
        if self.sam.len() == p {
            let hist = self.sam.tokens();
            let hist_tail = &hist[hist.len().saturating_sub(2)..];
            self.episodic.observe_verify_linear(
                hist_tail,
                &vt[..=k],
                a,
                g[a],
                p,
                self.model.last_draft_hidden(a),
            );
            self.sam.extend(x);
            for i in 0..a {
                self.sam.extend(drafts[i]);
            }
        }
        out.extend_from_slice(&drafts[..a]);
        out.push(g[a]);
        self.model.observe_tokens(out);
        let t3 = Instant::now();

        self.last = Some((p, a + 1));
        self.set_linear_last_path(a + 1);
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
    }

    /// Standard 100% mathematically lossless speculative rejection sampling step for `temp > 0`.
    #[expect(clippy::needless_range_loop)]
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
        // Reuse one row across the walk. Leviathan normalizes in f64.
        let mut weights = Vec::new();
        if self.try_sampled_tree(eng, pool, x, out, |_, logits, draft| {
            softmax_weights(logits, temp, &mut weights);
            crate::spec_tree::leviathan(
                weights
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| (i as u32, f64::from(w))),
                draft,
                |t| f64::from(Some(t) == draft),
                || f64::from(rng_u01()),
            )
        }) {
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
            self.set_linear_last_path(1);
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
            self.set_linear_last_path(1);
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
            let hist = self.sam.tokens();
            let hist_tail = &hist[hist.len().saturating_sub(2)..];
            if let Some(&bonus) = out.get(a) {
                self.episodic
                    .observe_verify_linear(hist_tail, &vt[..=k], a, bonus, p, None);
            }
            self.sam.extend(x);
            for i in 0..a {
                self.sam.extend(drafts[i]);
            }
        }
        self.model.observe_tokens(out);
        let t3 = Instant::now();

        self.last = Some((p, a + 1));
        self.set_linear_last_path(a + 1);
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
        self.episodic.truncate(p0 + m);
        self.last = Some((p0, m));
        self.last_path_len = m.min(self.last_path_len);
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
#[expect(clippy::manual_is_multiple_of)]
fn split_m_pad(m: usize) -> (usize, usize) {
    if m <= kernels_sys::VL_MAX_LANES && small_matmul_mode() == SmallMatmulMode::Vl {
        // Use single-pass `oxe_vl_gemv` (`gemv_lanes_raw`) across all `m <= VL_MAX_LANES` (8) lanes:
        // reads weights ONCE in registers, zero padding rows, and parallelizes activation
        // quantization across all `m` threads! Larger batches (`m > 8`) MUST take the `m4` GEMM
        // path so `rem` never exceeds `VL_MAX_LANES` or `DFlash2Scratch::act1` capacity!
        return (0, m);
    }
    if m >= 3 && m % 4 != 0 {
        ((m + 3) & !3, 0)
    } else {
        (m & !3, m & 3)
    }
}

/// Fused row-parallel `(optional residual add) + RMSNorm -> activation quantize` on each thread's
/// exact `(m4 / 4)` 4-row groups and `rem` single rows: eliminates 1 barrier per call (-11
/// barriers across a 5-layer DSpark draft step) with 100% bit-exact parity.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn rms_norm_and_quantize_in_job(
    tid: usize,
    nth: usize,
    h_ptr: *mut f32,
    resid_ptr: *const f32,
    norm_w: &[f32],
    norm_out_ptr: *mut f32,
    eps: f32,
    de: usize,
    n_blk: usize,
    act_opt: Option<ActType>,
    m4: usize,
    rem: usize,
    act4_ptr: *mut u8,
    act1_ptr: *mut u8,
) {
    let act_rb = act_opt.map_or(0, |a| a.bytes(de));
    if m4 > 0 {
        let n_grp = m4 / 4;
        let grp_bytes = 4 * act_rb;
        let mut g = tid;
        while g < n_grp {
            let row0 = g * 4;
            let row1 = (row0 + 4).min(n_blk);
            for b in row0..row1 {
                let h_row = std::slice::from_raw_parts_mut(h_ptr.add(b * de), de);
                if !resid_ptr.is_null() {
                    let p_row = std::slice::from_raw_parts(resid_ptr.add(b * de), de);
                    for j in 0..de {
                        h_row[j] += p_row[j];
                    }
                }
                let n_row = std::slice::from_raw_parts_mut(norm_out_ptr.add(b * de), de);
                rms_norm_mul_slice(h_row, norm_w, n_row, eps);
            }
            if let Some(act) = act_opt {
                kernels_sys::draft::quantize_mat4(
                    act,
                    norm_out_ptr.add(row0 * de) as *const f32,
                    act4_ptr.add(g * grp_bytes),
                    de,
                );
            }
            g += nth;
        }
    }
    if rem > 0 {
        let mut i = tid;
        while i < rem {
            let b = m4 + i;
            if b < n_blk {
                let h_row = std::slice::from_raw_parts_mut(h_ptr.add(b * de), de);
                if !resid_ptr.is_null() {
                    let p_row = std::slice::from_raw_parts(resid_ptr.add(b * de), de);
                    for j in 0..de {
                        h_row[j] += p_row[j];
                    }
                }
                let n_row = std::slice::from_raw_parts_mut(norm_out_ptr.add(b * de), de);
                rms_norm_mul_slice(h_row, norm_w, n_row, eps);
            }
            if let Some(act) = act_opt {
                kernels_sys::quantize_row_raw(
                    act,
                    norm_out_ptr.add(b * de) as *const f32,
                    act1_ptr.add(i * act_rb),
                    de,
                );
            }
            i += nth;
        }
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
            kernels_sys::draft::quantize_mat4(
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
        if (2..=kernels_sys::VL_MAX_LANES).contains(&rem) {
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
#[expect(clippy::needless_range_loop)]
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
            let rc = std::slice::from_raw_parts(inj_rope.add(t * hd), hd);
            draft_norm_rope(k_head, layer.attn_k_norm.as_deref(), eps, rc, true);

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
#[expect(clippy::needless_range_loop)]
unsafe fn bidirectional_attention_in_job(
    tid: usize,
    nth: usize,
    cfg: &DsparkConfig,
    kv_k: *const u16,
    kv_vt: *const u16,
    kv_n_ctx: usize,
    kv_v_stride: usize,
    layer: usize,
    kv_start: usize,
    kv_end: usize,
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
    let n_ctx_kv = kv_end.saturating_sub(kv_start);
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
            let k_off = (layer * n_head_kv + kvh) * kv_n_ctx * hd + kv_start * hd;
            let k_ctx = std::slice::from_raw_parts(kv_k.add(k_off), (kv_n_ctx - kv_start) * hd);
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
            let v_off = (layer * n_head_kv + kvh) * hd * kv_v_stride + kv_start;
            let vt_ctx = std::slice::from_raw_parts(kv_vt.add(v_off), hd * kv_v_stride - kv_start);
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
        kernels_sys::draft::swiglu(gate, up, out);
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
pub(crate) fn f32_to_f16_bits(v: f32) -> u16 {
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
            let theta = (pos as f32) * freq_base.powf(-((2 * i) as f32) / head_dim as f32);
            cache[2 * i] = theta.cos();
            cache[2 * i + 1] = theta.sin();
        }
    }
}

#[inline]
fn draft_norm_rope(x: &mut [f32], norm: Option<&[f32]>, eps: f32, cache: &[f32], neox: bool) {
    if let Some(w) = norm {
        if kernels_sys::draft::try_norm_rope(x, w, cache, eps, neox) {
            return;
        }
        rms_norm_mul_inplace(x, w, eps);
    }
    rope_apply_inplace(x, cache, neox);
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

/// Apply RoPE in-place: NeoX split-half (`rope_neox = true`) or Llama interleaved (`rope_neox = false`).
#[inline]
fn rope_apply_inplace(x: &mut [f32], cache: &[f32], rope_neox: bool) {
    if rope_neox {
        rope_neox_apply_inplace(x, cache);
    } else {
        let half = x.len() / 2;
        for i in 0..half {
            let (c, s) = (cache[2 * i], cache[2 * i + 1]);
            let (x0, x1) = (x[2 * i], x[2 * i + 1]);
            x[2 * i] = x0 * c - x1 * s;
            x[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

/// Dequantize a single row `tok` of length `rank` from a selector table (`BF16`, `F16`, `F32`,
/// `Q4_K`, `Q6_K`, `Q8_0`, `Q4_0`, etc.) directly into `dst[0..rank]` with zero heap allocation.
#[inline]
fn read_selector_row_f32(
    raw: &[u8],
    ty: GgmlType,
    row_bytes: usize,
    rank: usize,
    tok: u32,
    dst: &mut [f32],
) {
    let off = (tok as usize) * row_bytes;
    let src = &raw[off..off + row_bytes];
    if let Some(q) = qtype(ty) {
        kernels_sys::dequantize_row(q, src, &mut dst[..rank]);
        return;
    }
    match ty {
        GgmlType(30) => {
            for r in 0..rank {
                dst[r] = bf16_to_f32_scalar(u16::from_le_bytes([src[2 * r], src[2 * r + 1]]));
            }
        }
        GgmlType::F16 => {
            for r in 0..rank {
                dst[r] = f16_bits_to_f32(u16::from_le_bytes([src[2 * r], src[2 * r + 1]]));
            }
        }
        GgmlType::F32 => {
            for r in 0..rank {
                dst[r] = f32::from_le_bytes(src[4 * r..4 * r + 4].try_into().unwrap());
            }
        }
        other => panic!("unsupported DFlash2 selector table type {}", other.name()),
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

/// Embed a single target token ID `tok` directly from `(plan, ws)` into `out[0..n_embd]`
/// (used at load time to cache `DFlash2Model`'s `mask_token_id` embedding).
pub fn embed_token_from_weights(
    plan: &crate::plan::Plan,
    ws: &crate::weights::WeightStore,
    tok: u32,
    out: &mut [f32],
) -> Result<(), String> {
    let tid = tok as usize;
    let de = plan.desc.n_embd;
    if tid >= plan.desc.n_vocab || out.len() != de {
        return Err(format!(
            "embed_token_from_weights: tok={tid} out_len={} (n_vocab={} n_embd={de})",
            out.len(),
            plan.desc.n_vocab
        ));
    }
    let embd_ref = *ws.get(plan.embd);
    match embd_ref.layout {
        Layout::F32 => {
            let s = embd_ref.f32_slice();
            out.copy_from_slice(&s[tid * de..(tid + 1) * de]);
        }
        Layout::Raw(q) => {
            let row = ws.embedding_row(plan, tid);
            kernels_sys::dequantize_row(q, row, out);
        }
        Layout::Packed(_) => return Err("unexpected packed layout for token_embd".into()),
    }
    Ok(())
}

/// Compute MSE-optimal `(scale, min)` for one 32-element `Q4_K` sub-block (`x_hat = s * q - m`,
/// `q in 0..=15`, `s >= 0`, `m >= 0`) via candidate range-clipping search + closed-form exact
/// least-squares refinement (matching ggml's `make_qkx2_quants` MSE philosophy while staying fast
/// enough for `< 200 ms` parallel load-time quantization).
#[inline]
fn fit_q4k_subblock_mse(sub: &[f32; 32]) -> (f32, f32) {
    let mut mn_raw = sub[0];
    let mut mx_raw = sub[0];
    let mut sum_x = 0.0f64;
    let mut sum_x2 = 0.0f64;
    for &v in sub {
        if v < mn_raw {
            mn_raw = v;
        }
        if v > mx_raw {
            mx_raw = v;
        }
        let vd = v as f64;
        sum_x += vd;
        sum_x2 += vd * vd;
    }

    // Exact handling for constant or all-zero sub-blocks:
    // - v == 0: scale = 0, min = 0 -> exact 0
    // - v < 0:  scale = 0, min = -v -> exact v (q = 0 -> 0 - (-v) = v)
    // - v > 0:  scale = v / 15, min = 0 -> exact v (q = 15 -> 15*(v/15) - 0 = v)
    if mx_raw <= mn_raw {
        if mx_raw == 0.0 {
            return (0.0, 0.0);
        } else if mx_raw < 0.0 {
            return (0.0, -mx_raw);
        } else {
            return (mx_raw / 15.0, 0.0);
        }
    }

    let mn0 = mn_raw.min(0.0);
    let mx0 = mx_raw;
    let mm_scale = if mx0 > mn0 { (mx0 - mn0) / 15.0 } else { 0.0 };
    let mm_min = -mn0;

    // Helper: given initial `(s_in, m_in)`, quantize `L[i] in 0..=15`, solve exact closed-form
    // least squares `(s, m)` with `s >= 0, m >= 0`, and return `(s, m, sse)` for those codes.
    let eval_ls = |s_in: f32, m_in: f32| -> (f32, f32, f64) {
        let inv_s = if s_in > 0.0 { 1.0 / s_in } else { 0.0 };
        let mut sum_l = 0.0f64;
        let mut sum_l2 = 0.0f64;
        let mut sum_xl = 0.0f64;
        for &v in sub {
            let q = ((v + m_in) * inv_s).round().clamp(0.0, 15.0) as f64;
            sum_l += q;
            sum_l2 += q * q;
            sum_xl += (v as f64) * q;
        }
        let n = 32.0f64;
        let d = n * sum_l2 - sum_l * sum_l;
        let (s_opt, m_opt) = if d > 1e-12 {
            let mut s = (n * sum_xl - sum_x * sum_l) / d;
            if s < 0.0 {
                s = 0.0;
            }
            let b = (sum_x - s * sum_l) / n;
            if b > 0.0 {
                // Constraint `m = -b >= 0` active: refit with `m = 0`.
                let s0 = if sum_l2 > 1e-12 {
                    (sum_xl / sum_l2).max(0.0)
                } else {
                    0.0
                };
                (s0, 0.0)
            } else {
                (s, -b)
            }
        } else if sum_x <= 0.0 {
            (0.0, -sum_x / n)
        } else {
            (sum_x / (n * 15.0), 0.0)
        };
        let sse = sum_x2 + s_opt * s_opt * sum_l2 + n * m_opt * m_opt - 2.0 * s_opt * sum_xl
            + 2.0 * m_opt * sum_x
            - 2.0 * s_opt * m_opt * sum_l;
        (s_opt as f32, m_opt as f32, sse.max(0.0))
    };

    // Baseline: exact naive min-max SSE (guarantees we can never do worse than min-max).
    let (mut best_s, mut best_m, mut best_err) = {
        let inv_s = if mm_scale > 0.0 { 1.0 / mm_scale } else { 0.0 };
        let mut err = 0.0f64;
        for &v in sub {
            let q = ((v + mm_min) * inv_s).round().clamp(0.0, 15.0);
            let diff = (v - (mm_scale * q - mm_min)) as f64;
            err += diff * diff;
        }
        (mm_scale, mm_min, err)
    };

    // Search 8 `(scale, min)` candidates combining ggml `make_qkx2_quants` scale sweeps
    // (`r in {-1.0, 0.0, +1.0, +1.5, +3.0}`) with half-bin phase shifts (`m ± 0.5 * s`) so both
    // skewed-bulk Voronoi partitions and outlier-clipped grids reach within ~1% of global MSE!
    let span = mx0 - mn0;
    let cands: [(f32, f32); 8] = [
        (mm_scale, mm_min),
        (mm_scale, (mm_min - 0.5 * mm_scale).max(0.0)),
        (mm_scale, mm_min + 0.5 * mm_scale),
        (span / 14.0, mm_min),
        (span / 16.0, mm_min),
        (span / 14.0, (mm_min - 0.5 * mm_scale).max(0.0)),
        (span / 16.5, (mm_min - 0.5 * mm_scale).max(0.0)),
        (span / 18.0, (mm_min - mm_scale).max(0.0)),
    ];
    for &(s_init, m_init) in &cands {
        if s_init <= 0.0 {
            continue;
        }
        let (s_cand, m_cand, err) = eval_ls(s_init, m_init);
        if err < best_err {
            best_err = err;
            best_s = s_cand;
            best_m = m_cand;
        }
    }

    // Up to 2 alternating least-squares (Lloyd-Max) polish iterations on the winning candidate.
    for _ in 0..2 {
        if best_s <= 0.0 {
            break;
        }
        let (s_pol, m_pol, err_pol) = eval_ls(best_s, best_m);
        if err_pol + 1e-12 < best_err {
            best_err = err_pol;
            best_s = s_pol;
            best_m = m_pol;
        } else {
            break;
        }
    }

    (best_s, best_m)
}

/// Quantize one F32 row of length `k` (multiple of 256) into GGML `block_q4_K` (144 bytes/256 elems)
/// using MSE-optimal per-sub-block `(scale, min)` search + closed-form least-squares refinement.
#[expect(clippy::manual_is_multiple_of)]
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
            let sub: &[f32; 32] = x[j * 32..(j + 1) * 32].try_into().unwrap();
            let (sc, m) = fit_q4k_subblock_mse(sub);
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

/// MSE-optimal `(scale, min)` fit for one 16-weight `Q2_K` sub-block (`q in 0..=3`, `x ≈ s * q - m`).
#[inline]
fn fit_q2k_subblock_mse(sub: &[f32; 16]) -> (f32, f32) {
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
    if mx <= mn {
        return (0.0, (-mn).max(0.0));
    }
    let range = mx - mn;
    let s0 = range / 3.0;
    let m0 = -mn;

    let eval_ls = |s_in: f32, m_in: f32| -> (f32, f32, f32) {
        let inv_s = 1.0 / s_in;
        let mut sum_q = 0.0f32;
        let mut sum_qq = 0.0f32;
        let mut sum_x = 0.0f32;
        let mut sum_xq = 0.0f32;
        let mut qs = [0.0f32; 16];
        for i in 0..16 {
            let v = sub[i];
            let q = ((v + m_in) * inv_s).round().clamp(0.0, 3.0);
            qs[i] = q;
            sum_q += q;
            sum_qq += q * q;
            sum_x += v;
            sum_xq += v * q;
        }
        let det = 16.0 * sum_qq - sum_q * sum_q;
        let (s_new, m_new) = if det > 1e-9 {
            let s_ls = (16.0 * sum_xq - sum_q * sum_x) / det;
            let m_ls = (s_ls * sum_q - sum_x) * (1.0 / 16.0);
            if s_ls > 0.0 && m_ls >= 0.0 {
                (s_ls, m_ls)
            } else if s_ls > 0.0 {
                let s_nm = if sum_qq > 0.0 {
                    (sum_xq / sum_qq).max(0.0)
                } else {
                    0.0
                };
                (s_nm, 0.0)
            } else {
                (s_in, m_in)
            }
        } else {
            (s_in, m_in)
        };
        let mut err = 0.0f32;
        for i in 0..16 {
            let diff = (s_new * qs[i] - m_new) - sub[i];
            err += diff * diff;
        }
        (s_new, m_new, err)
    };

    let (mut best_s, mut best_m, mut best_err) = eval_ls(s0, m0);
    for &frac in &[0.90f32, 0.80, 0.70] {
        let s_init = s0 * frac;
        let m_init = m0 * frac;
        if s_init <= 0.0 {
            continue;
        }
        let (sc, mc, err) = eval_ls(s_init, m_init);
        if err < best_err {
            best_err = err;
            best_s = sc;
            best_m = mc;
        }
    }
    for _ in 0..2 {
        if best_s <= 0.0 {
            break;
        }
        let (sc, mc, err) = eval_ls(best_s, best_m);
        if err + 1e-12 < best_err {
            best_err = err;
            best_s = sc;
            best_m = mc;
        } else {
            break;
        }
    }
    (best_s, best_m)
}

/// Quantize one F32 row of length `k` (multiple of 256) into lane-striped `Q2_K`
/// (`Q2K_BLK_BYTES = 84` bytes / 256 weights = 2.625 bpw) for ultra-compact draft LM heads:
/// - `blk[0..16]`: 16 sub-block scale/min bytes (`low nibble = sc 0..15`, `high nibble = m 0..15`).
/// - `blk[16..80]`: 64 bytes of 2-bit codes striped 4 sub-blocks per 16-byte NEON chunk.
/// - `blk[80..82]`: f16 superblock scale `d`.
/// - `blk[82..84]`: f16 superblock min `dmin`.
#[expect(clippy::manual_is_multiple_of)]
pub fn quantize_row_q2_k(src: &[f32], dst: &mut [u8]) {
    const QK: usize = 256;
    assert!(src.len() % QK == 0);
    let nb = src.len() / QK;
    assert_eq!(dst.len(), nb * Q2K_BLK_BYTES);

    for b in 0..nb {
        let x = &src[b * QK..(b + 1) * QK];
        let blk = &mut dst[b * Q2K_BLK_BYTES..(b + 1) * Q2K_BLK_BYTES];
        let mut scales = [0.0f32; 16];
        let mut mins = [0.0f32; 16];
        let mut max_scale = 0.0f32;
        let mut max_min = 0.0f32;

        for j in 0..16 {
            let sub: &[f32; 16] = x[j * 16..(j + 1) * 16].try_into().unwrap();
            let (sc, m) = fit_q2k_subblock_mse(sub);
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
            15.0 / max_scale
        } else {
            0.0
        };
        let inv_min = if max_min > 0.0 { 15.0 / max_min } else { 0.0 };
        let d_h = f32_to_f16_bits(max_scale / 15.0);
        let dmin_h = f32_to_f16_bits(max_min / 15.0);
        blk[80..82].copy_from_slice(&d_h.to_le_bytes());
        blk[82..84].copy_from_slice(&dmin_h.to_le_bytes());

        let d_eff = f16_bits_to_f32(d_h);
        let dmin_eff = f16_bits_to_f32(dmin_h);
        let mut ls = [0u8; 16];
        let mut lm = [0u8; 16];
        for j in 0..16 {
            ls[j] = (scales[j] * inv_scale).round().clamp(0.0, 15.0) as u8;
            lm[j] = (mins[j] * inv_min).round().clamp(0.0, 15.0) as u8;
            blk[j] = (ls[j] & 0x0f) | ((lm[j] & 0x0f) << 4);
        }

        let qs = &mut blk[16..80];
        for g in 0..4 {
            let j0 = g * 4;
            let mut inv_d = [0.0f32; 4];
            let mut off_m = [0.0f32; 4];
            for s in 0..4 {
                let d_s = d_eff * ls[j0 + s] as f32;
                inv_d[s] = if d_s > 0.0 { 1.0 / d_s } else { 0.0 };
                off_m[s] = dmin_eff * lm[j0 + s] as f32;
            }
            let base = g * 64;
            for l in 0..16 {
                let q0 = ((x[base + l] + off_m[0]) * inv_d[0])
                    .round()
                    .clamp(0.0, 3.0) as u8;
                let q1 = ((x[base + 16 + l] + off_m[1]) * inv_d[1])
                    .round()
                    .clamp(0.0, 3.0) as u8;
                let q2 = ((x[base + 32 + l] + off_m[2]) * inv_d[2])
                    .round()
                    .clamp(0.0, 3.0) as u8;
                let q3 = ((x[base + 48 + l] + off_m[3]) * inv_d[3])
                    .round()
                    .clamp(0.0, 3.0) as u8;
                qs[g * 16 + l] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
            }
        }
    }
}

/// Dequantize one `Q2_K` row back to F32 (used for accuracy & unit-test verification).
#[expect(clippy::manual_is_multiple_of)]
pub fn dequantize_row_q2_k(src: &[u8], dst: &mut [f32]) {
    const QK: usize = 256;
    assert!(dst.len() % QK == 0);
    let nb = dst.len() / QK;
    assert_eq!(src.len(), nb * Q2K_BLK_BYTES);
    for b in 0..nb {
        let blk = &src[b * Q2K_BLK_BYTES..(b + 1) * Q2K_BLK_BYTES];
        let out = &mut dst[b * QK..(b + 1) * QK];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
        let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
        let qs = &blk[16..80];
        for g in 0..4 {
            let j0 = g * 4;
            let mut ds = [0.0f32; 4];
            let mut ms = [0.0f32; 4];
            for s in 0..4 {
                let sb = blk[j0 + s];
                ds[s] = d * (sb & 0x0f) as f32;
                ms[s] = dmin * (sb >> 4) as f32;
            }
            let base = g * 64;
            for l in 0..16 {
                let byte = qs[g * 16 + l];
                out[base + l] = ds[0] * (byte & 3) as f32 - ms[0];
                out[base + 16 + l] = ds[1] * ((byte >> 2) & 3) as f32 - ms[1];
                out[base + 32 + l] = ds[2] * ((byte >> 4) & 3) as f32 - ms[2];
                out[base + 48 + l] = ds[3] * ((byte >> 6) & 3) as f32 - ms[3];
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
#[expect(clippy::needless_range_loop)]
unsafe fn q2k_q8k_rows_neon_sdot(
    w_base: *const u8,
    nb: usize,
    r0: usize,
    r1: usize,
    q8_ptrs: &[*const kernels_sys::BlockQ8K],
    n_slots: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    col_off: usize,
) {
    use std::arch::aarch64::*;
    let row_bytes = nb * Q2K_BLK_BYTES;
    let mask3 = vdupq_n_u8(0x03);
    let vz = vdupq_n_s32(0);

    for r in r0..r1 {
        let wp = w_base.add(r * row_bytes);
        let mut sumf = [0.0f32; MAX_LANES];
        for b in 0..nb {
            let blk = wp.add(b * Q2K_BLK_BYTES);
            let d = f16_bits_to_f32(u16::from_le_bytes([*blk.add(80), *blk.add(81)]));
            let dmin = f16_bits_to_f32(u16::from_le_bytes([*blk.add(82), *blk.add(83)]));
            let qs_ptr = blk.add(16);

            let mut acc_v = [vz; MAX_LANES];
            let mut msum = [0i32; MAX_LANES];

            // Min term: dot(m[0..16], bsums[0..16]) per slot.
            let mut m16 = [0i16; 16];
            for j in 0..16 {
                m16[j] = (*blk.add(j) >> 4) as i16;
            }
            let vm0 = vld1q_s16(m16.as_ptr());
            let vm1 = vld1q_s16(m16.as_ptr().add(8));
            for s in 0..n_slots {
                let q8 = &*q8_ptrs[s].add(b);
                let vb0 = vld1q_s16(q8.bsums.as_ptr());
                let vb1 = vld1q_s16(q8.bsums.as_ptr().add(8));
                let p0 = vmull_s16(vget_low_s16(vm0), vget_low_s16(vb0));
                let p0 = vmlal_s16(p0, vget_high_s16(vm0), vget_high_s16(vb0));
                let p0 = vmlal_s16(p0, vget_low_s16(vm1), vget_low_s16(vb1));
                let p0 = vmlal_s16(p0, vget_high_s16(vm1), vget_high_s16(vb1));
                msum[s] = vaddvq_s32(p0);
            }

            // Main 2-bit weight dot product: unpack 64 weights (4 sub-blocks) ONCE across all slots!
            for g in 0..4 {
                let raw = vld1q_u8(qs_ptr.add(g * 16));
                let w0 = vreinterpretq_s8_u8(vandq_u8(raw, mask3));
                let w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<2>(raw), mask3));
                let w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8::<4>(raw), mask3));
                let w3 = vreinterpretq_s8_u8(vshrq_n_u8::<6>(raw));
                let j0 = g * 4;
                let sc0 = vdupq_n_s32((*blk.add(j0) & 0x0f) as i32);
                let sc1 = vdupq_n_s32((*blk.add(j0 + 1) & 0x0f) as i32);
                let sc2 = vdupq_n_s32((*blk.add(j0 + 2) & 0x0f) as i32);
                let sc3 = vdupq_n_s32((*blk.add(j0 + 3) & 0x0f) as i32);
                let x_off = g * 64;
                for s in 0..n_slots {
                    let xp = (*q8_ptrs[s].add(b)).qs.as_ptr().add(x_off);
                    let d0 = vdotq_s32(vz, w0, vld1q_s8(xp));
                    let d1 = vdotq_s32(vz, w1, vld1q_s8(xp.add(16)));
                    let d2 = vdotq_s32(vz, w2, vld1q_s8(xp.add(32)));
                    let d3 = vdotq_s32(vz, w3, vld1q_s8(xp.add(48)));
                    let mut a = acc_v[s];
                    a = vmlaq_s32(a, sc0, d0);
                    a = vmlaq_s32(a, sc1, d1);
                    a = vmlaq_s32(a, sc2, d2);
                    a = vmlaq_s32(a, sc3, d3);
                    acc_v[s] = a;
                }
            }
            for s in 0..n_slots {
                let dx = (*q8_ptrs[s].add(b)).d;
                let isum = vaddvq_s32(acc_v[s]);
                sumf[s] += dx * (d * isum as f32 - dmin * msum[s] as f32);
            }
        }
        for s in 0..n_slots {
            *out_ptr.add(s * out_stride + col_off + r) = sumf[s];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[expect(clippy::needless_range_loop)]
unsafe fn q2k_q8k_rows_scalar(
    w_base: *const u8,
    nb: usize,
    r0: usize,
    r1: usize,
    q8_ptrs: &[*const kernels_sys::BlockQ8K],
    n_slots: usize,
    out_ptr: *mut f32,
    out_stride: usize,
    col_off: usize,
) {
    let row_bytes = nb * Q2K_BLK_BYTES;
    for r in r0..r1 {
        let wp = w_base.add(r * row_bytes);
        let mut sumf = [0.0f32; MAX_LANES];
        for b in 0..nb {
            let blk = std::slice::from_raw_parts(wp.add(b * Q2K_BLK_BYTES), Q2K_BLK_BYTES);
            let d = f16_bits_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
            let dmin = f16_bits_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
            let qs = &blk[16..80];
            for s in 0..n_slots {
                let q8 = &*q8_ptrs[s].add(b);
                let mut isum = 0i32;
                let mut msum = 0i32;
                for j in 0..16 {
                    msum += ((blk[j] >> 4) as i32) * (q8.bsums[j] as i32);
                }
                for g in 0..4 {
                    let j0 = g * 4;
                    let sc0 = (blk[j0] & 0x0f) as i32;
                    let sc1 = (blk[j0 + 1] & 0x0f) as i32;
                    let sc2 = (blk[j0 + 2] & 0x0f) as i32;
                    let sc3 = (blk[j0 + 3] & 0x0f) as i32;
                    let base = g * 64;
                    let (mut d0, mut d1, mut d2, mut d3) = (0i32, 0i32, 0i32, 0i32);
                    for l in 0..16 {
                        let byte = qs[g * 16 + l];
                        d0 += (byte & 3) as i32 * q8.qs[base + l] as i32;
                        d1 += ((byte >> 2) & 3) as i32 * q8.qs[base + 16 + l] as i32;
                        d2 += ((byte >> 4) & 3) as i32 * q8.qs[base + 32 + l] as i32;
                        d3 += ((byte >> 6) & 3) as i32 * q8.qs[base + 48 + l] as i32;
                    }
                    isum += sc0 * d0 + sc1 * d1 + sc2 * d2 + sc3 * d3;
                }
                sumf[s] += q8.d * (d * isum as f32 - dmin * msum as f32);
            }
        }
        for s in 0..n_slots {
            *out_ptr.add(s * out_stride + col_off + r) = sumf[s];
        }
    }
}

/// Parallel `Q2_K × Q8_K` multi-slot matvec inside an active `pool.run_job`.
/// Unpacks each 2-bit weight row ONCE across all `n_slots` (`1..=MAX_LANES`) draft slots!
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn matmul_q2k_q8k_in_job(
    tid: usize,
    nth: usize,
    w_base: *const u8,
    k: usize,
    rows: usize,
    act1_ptr: *const u8,
    out_ptr: *mut f32,
    out_stride: usize,
    col_off: usize,
    n_slots: usize,
) -> (usize, usize) {
    let r0 = tid * rows / nth;
    let r1 = (tid + 1) * rows / nth;
    if r0 >= r1 || n_slots == 0 {
        return (r0, r0);
    }
    let nb = k / 256;
    let act_rb = ActType::Q8K.bytes(k);
    let mut q8_ptrs = [std::ptr::null::<kernels_sys::BlockQ8K>(); MAX_LANES];
    let ns = n_slots.min(MAX_LANES);
    for (s, ptr) in q8_ptrs.iter_mut().enumerate().take(ns) {
        *ptr = act1_ptr.add(s * act_rb) as *const kernels_sys::BlockQ8K;
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            q2k_q8k_rows_neon_sdot(
                w_base,
                nb,
                r0,
                r1,
                &q8_ptrs[..ns],
                ns,
                out_ptr,
                out_stride,
                col_off,
            );
            return (r0, r1);
        }
    }
    q2k_q8k_rows_scalar(
        w_base,
        nb,
        r0,
        r1,
        &q8_ptrs[..ns],
        ns,
        out_ptr,
        out_stride,
        col_off,
    );
    (r0, r1)
}

#[inline]
pub(crate) fn f16_bits_to_f32(h: u16) -> f32 {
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

#[expect(clippy::chunks_exact_to_as_chunks)]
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

#[expect(clippy::chunks_exact_to_as_chunks)]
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

#[expect(clippy::manual_is_multiple_of)]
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
            let mut packed = ThpBytes::zeroed(rows * q.row_bytes(k));
            kernels_sys::repack(q, src, packed.as_mut_slice(), rows, k);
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

    let mut packed = ThpBytes::zeroed(rows * rb);
    kernels_sys::repack(target_q, &raw, packed.as_mut_slice(), rows, k);
    Ok(DsparkWeight::Packed {
        ty: target_q,
        data: packed,
        k,
        rows,
    })
}

/// Parallel dense weight loader into 2 MiB THP-backed `Q4_K_8x8` / `Q8_0_4x8` (or BF16).
#[expect(clippy::manual_is_multiple_of)]
fn load_dense_weight_par(
    g: &Gguf,
    ti: &TensorInfo,
    quant: DsparkQuant,
    nth: usize,
) -> Result<DsparkWeight, String> {
    if nth <= 1 || ti.shape.len() != 2 {
        return load_dense_weight(g, ti, quant);
    }
    let k = ti.shape[0] as usize;
    let rows = ti.shape[1] as usize;
    let src = g.tensor_data(ti);
    if qtype(ti.ty).is_some() || quant == DsparkQuant::Bf16 {
        return load_dense_weight(g, ti, quant);
    }
    let target_q = match quant {
        DsparkQuant::Q8_0 => QType::Q8_0,
        DsparkQuant::Q4K => QType::Q4K,
        DsparkQuant::Bf16 => unreachable!(),
    };
    if rows % target_q.nr() != 0 || k % target_q.qk() != 0 || rows < target_q.nr() * 4 {
        return load_dense_weight(g, ti, quant);
    }
    if target_q == QType::Q8_0 && !cfg!(target_arch = "aarch64") {
        return load_dense_weight(g, ti, quant);
    }
    if ti.ty != GgmlType(30) && ti.ty != GgmlType::F32 {
        return load_dense_weight(g, ti, quant);
    }

    let nr = target_q.nr();
    let rb = target_q.row_bytes(k);
    let n_groups = rows / nr;
    let mut packed = ThpBytes::zeroed(rows * rb);
    let p_ptr = packed.as_mut_slice().as_mut_ptr() as usize;
    let ty = ti.ty;
    let workers = nth.clamp(1, n_groups);
    std::thread::scope(|s| {
        for tid in 0..workers {
            let g0 = tid * n_groups / workers;
            let g1 = (tid + 1) * n_groups / workers;
            if g0 >= g1 {
                continue;
            }
            s.spawn(move || {
                let mut row_f32 = vec![0.0f32; k];
                let mut grp_raw = vec![0u8; nr * rb];
                for grp in g0..g1 {
                    let r_base = grp * nr;
                    for j in 0..nr {
                        let r = r_base + j;
                        match ty {
                            GgmlType(30) => {
                                let slice = &src[r * k * 2..(r + 1) * k * 2];
                                for c in 0..k {
                                    row_f32[c] = bf16_to_f32_scalar(u16::from_le_bytes([
                                        slice[2 * c],
                                        slice[2 * c + 1],
                                    ]));
                                }
                            }
                            GgmlType::F32 => {
                                let slice = &src[r * k * 4..(r + 1) * k * 4];
                                for c in 0..k {
                                    row_f32[c] = f32::from_le_bytes(
                                        slice[4 * c..4 * c + 4].try_into().unwrap(),
                                    );
                                }
                            }
                            _ => unreachable!(),
                        }
                        let dst = &mut grp_raw[j * rb..(j + 1) * rb];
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
                            }
                            QType::Q4K => quantize_row_q4_k(&row_f32, dst),
                            _ => unreachable!(),
                        }
                    }
                    // SAFETY: each worker owns disjoint `[g0..g1)` groups.
                    let dst_grp = unsafe {
                        std::slice::from_raw_parts_mut((p_ptr as *mut u8).add(r_base * rb), nr * rb)
                    };
                    kernels_sys::repack(target_q, &grp_raw, dst_grp, nr, k);
                }
            });
        }
    });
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

fn softmax_weights(logits: &[f32], temp: f32, p: &mut Vec<f32>) {
    let inv_t = 1.0 / temp;
    let max_v = kernels_sys::draft::scaled_max(logits, inv_t);
    p.clear();
    if max_v.is_finite() {
        p.extend(logits.iter().map(|&v| ((v * inv_t) - max_v).exp()));
    } else {
        // A positive subnormal temperature can overflow even 1 / temp.
        // Subtract first to preserve all ties at the maximum.
        let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        p.extend(logits.iter().map(|&v| ((v - peak) / temp).exp()));
    }
}

fn softmax_probs(logits: &[f32], temp: f32) -> Vec<f32> {
    let mut p = Vec::new();
    softmax_weights(logits, temp, &mut p);
    let sum: f64 = p.iter().map(|&w| f64::from(w)).sum();
    let inv = (1.0 / sum) as f32;
    kernels_sys::draft::normalize(&mut p, inv);
    p
}

fn sample_softmax(logits: &[f32], temp: f32, u: f32) -> u32 {
    let probs = softmax_probs(logits, temp);
    kernels_sys::draft::cdf(&probs, probs.len(), u) as u32
}

fn sample_residual(probs: &[f32], exclude: usize, u: f32) -> u32 {
    let rem = (1.0 - probs[exclude]).max(1e-12);
    let target = u * rem;
    kernels_sys::draft::cdf(probs, exclude, target) as u32
}

// ===========================================================================
// Unified DFlash2 Engine (Qwen4-35B-A3B-DFlash2: 2-Tap GroupedDynamicCausalConv
// + Causal SWA-2048 Fixed Ring KV + Rank-256 Top-16 Greedy Selector)
// ===========================================================================

/// Maximum draft tokens per DFlash2 block (`block_size - 1 = 7`, skipping anchor slot 0).
pub const DFLASH2_MAX_DRAFT: usize = 7;
/// Maximum block width for DFlash2 (`anchor + 7 masks = 8`).
pub const DFLASH2_MAX_BLOCK: usize = 8;
/// Fixed capacity of [`DFlash2TreeDraft`] (matches [`DFLASH2_MAX_BLOCK`]).
pub const DFLASH2_MAX_TREE: usize = DFLASH2_MAX_BLOCK;
/// Maximum selector top-K candidates per draft slot.
const DFLASH2_MAX_TOPK: usize = 32;
/// Default static core size for `DFlash2VocabHead` (`16,384` ASCII-first + `2,048` dynamic):
/// compact `Q4_K_8x8` (or `Q2_K`) hot vocab for large vocabularies (`n_vocab >= 100K`, e.g.
/// Qwen4 `248,320` -> `21.2 MiB` `Q4_K` or `12.4 MiB` `Q2_K`), with automatic fallback to full
/// vocab on CJK/multilingual sessions (`> 10%` miss EWMA).
pub const DEFAULT_DFLASH2_STATIC_VOCAB: usize = 36_864;

/// Quantization format for unquantized BF16/F16 DFlash2 dense backbone weights
/// (`OXE_DFLASH2_QUANT=q4_k|q8_0|bf16`). Default `q4_k` uses mixed-precision MSE-`Q4_K` for big
/// dense projections while keeping `fc`, `selector_hidden`, and `K/V` in `Q8_0` (`-37%` draft
/// traffic on BF16 GGUFs while leaving already-quantized disk GGUFs untouched); `q8_0` selects
/// uniform `Q8_0` for live A/B confirmation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DFlash2Quant {
    Q4K,
    Q8_0,
    Bf16,
}

impl DFlash2Quant {
    pub fn parse(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "bf16" | "f32" => DFlash2Quant::Bf16,
            "q8_0" | "q80" | "q8" => DFlash2Quant::Q8_0,
            _ => DFlash2Quant::Q4K,
        }
    }

    pub fn from_env() -> Self {
        Self::parse(&std::env::var("OXE_DFLASH2_QUANT").unwrap_or_default())
    }

    pub fn name(self) -> &'static str {
        match self {
            DFlash2Quant::Q4K => "q4_k",
            DFlash2Quant::Q8_0 => "q8_0",
            DFlash2Quant::Bf16 => "bf16",
        }
    }

    fn to_dspark_quant(self) -> DsparkQuant {
        match self {
            DFlash2Quant::Q4K => DsparkQuant::Q4K,
            DFlash2Quant::Q8_0 => DsparkQuant::Q8_0,
            DFlash2Quant::Bf16 => DsparkQuant::Bf16,
        }
    }
}

/// Draft LM head vocabulary mode for DFlash2 (`OXE_DFLASH2_VOCAB=auto|32768|16384|full`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DFlash2Vocab {
    /// 2-slice `Q8_0_4x8` (or `Q4_K_8x8` under `OXE_DFLASH2_QUANT=q4_k`) hot vocab
    /// (`static_rows` + `2,048` dynamic prompt/output union slice).
    Static(usize),
    /// Full target repacked `output.weight` (zero extra RAM).
    Full,
}

impl DFlash2Vocab {
    pub fn from_env() -> Self {
        match std::env::var("OXE_DFLASH2_VOCAB")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "" | "full" | "0" => DFlash2Vocab::Full,
            "auto" | "q2k" | "q2_k" => DFlash2Vocab::Static(DEFAULT_DFLASH2_STATIC_VOCAB),
            s => {
                let base = s
                    .strip_suffix(":q2k")
                    .or_else(|| s.strip_suffix(":q2_k"))
                    .unwrap_or(s);
                if let Ok(n) = base.parse::<usize>() {
                    if n == 0 {
                        DFlash2Vocab::Full
                    } else {
                        DFlash2Vocab::Static(n)
                    }
                } else {
                    DFlash2Vocab::Full
                }
            }
        }
    }

    /// Resolve `OXE_DFLASH2_VOCAB` for a target model with `target_n_vocab`: when unset or `"auto"`,
    /// automatically enables the `16K + 2K` `Q4_K` prompt-union hot-vocab head for large vocabularies
    /// (`target_n_vocab >= 100_000`, e.g. Qwen4 `248,320` -> `21.2 MiB` `Q4_K` vs `417 MiB` full head!)
    /// or when no external LM head is supplied.
    pub fn from_env_for_vocab(target_n_vocab: usize, has_external_lm_head: bool) -> Self {
        match std::env::var("OXE_DFLASH2_VOCAB") {
            Ok(raw) => {
                let s = raw.trim().to_ascii_lowercase();
                if s.is_empty() || s == "auto" {
                    if target_n_vocab >= 100_000 || !has_external_lm_head {
                        DFlash2Vocab::Static(DEFAULT_DFLASH2_STATIC_VOCAB)
                    } else {
                        DFlash2Vocab::Full
                    }
                } else if s == "q2k" || s == "q2_k" {
                    DFlash2Vocab::Static(DEFAULT_DFLASH2_STATIC_VOCAB)
                } else if s == "full" || s == "0" {
                    if has_external_lm_head {
                        DFlash2Vocab::Full
                    } else {
                        DFlash2Vocab::Static(DEFAULT_DFLASH2_STATIC_VOCAB)
                    }
                } else if let Ok(n) = s
                    .strip_suffix(":q2k")
                    .or_else(|| s.strip_suffix(":q2_k"))
                    .unwrap_or(&s)
                    .parse::<usize>()
                {
                    if n == 0 && has_external_lm_head {
                        DFlash2Vocab::Full
                    } else {
                        DFlash2Vocab::Static(if n == 0 {
                            DEFAULT_DFLASH2_STATIC_VOCAB
                        } else {
                            n
                        })
                    }
                } else if has_external_lm_head {
                    DFlash2Vocab::Full
                } else {
                    DFlash2Vocab::Static(DEFAULT_DFLASH2_STATIC_VOCAB)
                }
            }
            Err(_) => {
                if target_n_vocab >= 100_000 || !has_external_lm_head {
                    DFlash2Vocab::Static(DEFAULT_DFLASH2_STATIC_VOCAB)
                } else {
                    DFlash2Vocab::Full
                }
            }
        }
    }
}

/// Zero-copy handle to an externally owned repacked `output.weight` (e.g. `GraphModel`'s
/// `Q6_K_8x8` in 2 MiB THP `dense_arena`) for `DFlash2Vocab::Full`.
#[derive(Clone, Copy)]
pub struct ExternalLmHead {
    pub ty: QType,
    pub ptr: *const u8,
    pub k: usize,
    pub rows: usize,
}

// SAFETY: `ExternalLmHead` points to an immutable repacked weight table owned by the caller
// for the duration of `draft_block`.
unsafe impl Send for ExternalLmHead {}
unsafe impl Sync for ExternalLmHead {}

/// Metadata parsed from a DFlash2 GGUF file (e.g. `Qwen4-35B-A3B-DFlash2-BF16.gguf`).
#[derive(Clone, Debug)]
pub struct DFlash2Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ctx_train: usize,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub rope_neox: bool,
    pub causal: bool,
    pub sliding_window: usize,
    pub block_size: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    /// Layer IDs from `dflash.target_layers` (`[20, 24, 28, 32, 36]`).
    pub target_layers_raw: Vec<usize>,
    /// 0-based layer indices to tap on target:
    /// - `tap_hc_mixed == true`: pre-attention `attn_mix.cur` of layers `[20, 24, 28, 32, 36]` (`Qwen4-35B-A3B-DFlash2`).
    /// - `tap_hc_mixed == false`: post-FFN `hc_stream_mean` of layers `[19, 23, 27, 31, 35]`.
    pub tap_layers: Vec<usize>,
    pub tap_hc_mixed: bool,
    pub mask_token_id: u32,
    pub n_vocab: usize,
}

impl DFlash2Config {
    #[inline]
    pub fn max_draft_tokens(&self) -> usize {
        self.block_size.saturating_sub(1).min(DFLASH2_MAX_DRAFT)
    }

    #[inline]
    pub fn n_conv_groups(&self) -> usize {
        self.n_embd / self.conv_group_size
    }
}

/// Output of one `DFlash2Model::draft_block` call.
#[derive(Clone, Copy, Debug)]
pub struct DFlash2Draft {
    /// Drafted token IDs for positions `pos+1 ..= pos+len`.
    pub tokens: [u32; DFLASH2_MAX_DRAFT],
    /// Per-slot softmax survival probabilities `p_1 .. p_len` over the top-K selector candidates.
    pub probs: [f32; DFLASH2_MAX_DRAFT],
    /// Cumulative survival probabilities `[1.0, S_1, S_2, ..., S_len]` aligned to verify lanes `0..=len`.
    pub survivals: [f32; DFLASH2_MAX_BLOCK],
    /// Number of drafted tokens (`0..=7`).
    pub len: usize,
}

impl Default for DFlash2Draft {
    fn default() -> Self {
        let mut survivals = [0.0f32; DFLASH2_MAX_BLOCK];
        survivals[0] = 1.0;
        Self {
            tokens: [0; DFLASH2_MAX_DRAFT],
            probs: [0.0; DFLASH2_MAX_DRAFT],
            survivals,
            len: 0,
        }
    }
}

/// Output of one `DFlash2Model::draft_tree_block` call: a rooted verify tree of up to
/// `DFLASH2_MAX_TREE` (8) nodes emitted in strictly topological (`parents[i] < i`) and
/// strictly non-increasing survival (`survivals[0] >= survivals[1] >= ... >= survivals[len-1]`)
/// order. Every prefix `0..k` (`1 <= k <= len`) is a valid connected rooted subtree.
#[derive(Clone, Copy, Debug)]
pub struct DFlash2TreeDraft {
    /// Token IDs for nodes `0..len`, where `tokens[0] == x_anchor`.
    pub tokens: [u32; DFLASH2_MAX_TREE],
    /// Parent node indices for `0..len`: `parents[0] == -1`, `0 <= parents[i] < i` for `i >= 1`.
    pub parents: [i32; DFLASH2_MAX_TREE],
    /// Depth from root `0`: `depth[0] == 0`, `depth[i] == depth[parents[i]] + 1` (`1..=7`).
    pub depth: [u8; DFLASH2_MAX_TREE],
    /// Monotonically non-increasing un-bonused survival scores `[1.0, S_1, ..., S_{len-1}]`
    /// (keeps sibling cost bonus strictly internal to candidate ordering so EV pruning never
    /// overestimates sibling EV by +15%).
    pub survivals: [f32; DFLASH2_MAX_TREE],
    /// Exact un-bonused joint acceptance probabilities `prod_{e on root->node} p(e)`.
    pub raw_survivals: [f32; DFLASH2_MAX_TREE],
    /// Total number of nodes in the tree (`1..=8`, including root `0`).
    pub len: usize,
}

impl Default for DFlash2TreeDraft {
    fn default() -> Self {
        let mut survivals = [0.0f32; DFLASH2_MAX_TREE];
        let mut raw_survivals = [0.0f32; DFLASH2_MAX_TREE];
        survivals[0] = 1.0;
        raw_survivals[0] = 1.0;
        Self {
            tokens: [0; DFLASH2_MAX_TREE],
            parents: [-1; DFLASH2_MAX_TREE],
            depth: [0; DFLASH2_MAX_TREE],
            survivals,
            raw_survivals,
            len: 0,
        }
    }
}

impl DFlash2TreeDraft {
    /// Returns `true` if the tree branches (any node `i >= 1` has `parents[i] != i - 1`).
    #[inline]
    pub fn is_branching(&self) -> bool {
        (1..self.len).any(|i| self.parents[i] != (i as i32) - 1)
    }
}

/// 2-Slice `Q8_0_4x8` / `Q4_K_8x8` prompt-union hot vocabulary head for DFlash2
/// (static core + dynamic session slice). Unlike `DraftVocabHead`, does NOT copy
/// `selector_successor` rows (DFlash2 only probes `top_k=16` rows directly from the mmap GGUF).
struct DFlash2VocabHead {
    qtype: QType,
    is_q2k: bool,
    k: usize,
    row_bytes: usize,
    static_ids: Vec<u32>,
    static_prefix_len: usize,
    static_set: HashSet<u32>,
    fast_vocab_cap: usize,
    static_w: ThpBytes,
    max_dyn: usize,
    dyn_len: usize,
    dyn_rows_padded: usize,
    dyn_cursor: usize,
    dyn_ids: Vec<u32>,
    dyn_seen: HashSet<u32>,
    dyn_raw: Vec<u8>,
    dyn_w: ThpBytes,
    auto_widen_enabled: bool,
    high_id_ewma: f32,
    observed_tokens: u64,
    widened_to_full: bool,
    src: OutputWeightSource,
}

impl DFlash2VocabHead {
    fn build(
        target_gguf: &Path,
        qtype: QType,
        static_count: usize,
        max_dyn_in: usize,
        load_threads: usize,
    ) -> Result<Self, String> {
        Self::build_inner(
            target_gguf,
            qtype,
            false,
            static_count,
            max_dyn_in,
            load_threads,
        )
    }

    fn build_q2k(
        target_gguf: &Path,
        static_count: usize,
        max_dyn_in: usize,
        load_threads: usize,
    ) -> Result<Self, String> {
        Self::build_inner(
            target_gguf,
            QType::Q4K,
            true,
            static_count,
            max_dyn_in,
            load_threads,
        )
    }

    #[expect(clippy::manual_div_ceil)]
    fn build_inner(
        target_gguf: &Path,
        qtype: QType,
        is_q2k: bool,
        static_count: usize,
        max_dyn_in: usize,
        load_threads: usize,
    ) -> Result<Self, String> {
        let src = OutputWeightSource::open(target_gguf)?;
        let k = src.k;
        let n_vocab = src.n_vocab;
        if k % qtype.qk() != 0 {
            return Err(format!(
                "output.weight k={k} not divisible by {:?} block size {}",
                qtype,
                qtype.qk()
            ));
        }
        let nr = qtype.nr();
        let row_bytes = if is_q2k {
            (k / 256) * Q2K_BLK_BYTES
        } else {
            qtype.row_bytes(k)
        };
        let target_static = static_count.min(n_vocab).max(nr.min(n_vocab));
        let mut static_ids = select_ascii_first_vocab_ids(&src.gguf, n_vocab, target_static);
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
        let n_static = ((unique_static + nr - 1) / nr) * nr;
        while static_ids.len() < n_static {
            static_ids.push(*static_ids.last().unwrap());
        }
        let n_groups = n_static / nr;
        let mut static_w = ThpBytes::zeroed(n_static * row_bytes);

        let raw_src = src.gguf.tensor_data(&src.ti);
        let src_ty = src.ty;
        let src_rb = src.src_row_bytes;
        let nth = load_threads.clamp(1, n_groups.max(1));
        std::thread::scope(|s| {
            let sw_ptr = static_w.as_mut_slice().as_mut_ptr() as usize;
            let ids_ref = &static_ids;
            for tid in 0..nth {
                let g0 = tid * n_groups / nth;
                let g1 = (tid + 1) * n_groups / nth;
                if g0 >= g1 {
                    continue;
                }
                s.spawn(move || {
                    let mut f32_buf = vec![0.0f32; k];
                    let mut grp_raw = vec![0u8; nr * row_bytes];
                    for g in g0..g1 {
                        let r_base = g * nr;
                        for j in 0..nr {
                            let uid = ids_ref[r_base + j] as usize;
                            let dst_row = &mut grp_raw[j * row_bytes..(j + 1) * row_bytes];
                            if is_q2k {
                                quantize_output_row_q2k_raw(
                                    raw_src,
                                    src_ty,
                                    uid,
                                    k,
                                    src_rb,
                                    &mut f32_buf,
                                    dst_row,
                                );
                            } else {
                                match qtype {
                                    QType::Q8_0 => quantize_output_row_q80_raw(
                                        raw_src,
                                        src_ty,
                                        uid,
                                        k,
                                        src_rb,
                                        &mut f32_buf,
                                        dst_row,
                                    ),
                                    QType::Q4K => quantize_output_row_q4k_raw(
                                        raw_src,
                                        src_ty,
                                        uid,
                                        k,
                                        src_rb,
                                        &mut f32_buf,
                                        dst_row,
                                    ),
                                    other => panic!("unsupported hot-vocab qtype {other:?}"),
                                }
                            }
                        }
                        // SAFETY: disjoint group byte range per thread.
                        let dst_grp = unsafe {
                            std::slice::from_raw_parts_mut(
                                (sw_ptr as *mut u8).add(r_base * row_bytes),
                                nr * row_bytes,
                            )
                        };
                        if is_q2k {
                            dst_grp.copy_from_slice(&grp_raw);
                        } else {
                            kernels_sys::repack(qtype, &grp_raw, dst_grp, nr, k);
                        }
                    }
                });
            }
        });

        let remaining_vocab = n_vocab.saturating_sub(unique_static);
        let max_dyn = ((max_dyn_in.min(remaining_vocab.max(max_dyn_in)) + nr - 1) / nr) * nr;
        Ok(Self {
            qtype,
            is_q2k,
            k,
            row_bytes,
            static_ids,
            static_prefix_len,
            static_set,
            fast_vocab_cap: 0,
            static_w,
            max_dyn,
            dyn_len: 0,
            dyn_rows_padded: 0,
            dyn_cursor: 0,
            dyn_ids: vec![0u32; max_dyn],
            dyn_seen: HashSet::with_capacity(max_dyn.min(2048)),
            dyn_raw: vec![0u8; max_dyn * row_bytes],
            dyn_w: ThpBytes::zeroed(max_dyn * row_bytes),
            auto_widen_enabled: false,
            high_id_ewma: 0.0,
            observed_tokens: 0,
            widened_to_full: false,
            src,
        })
    }

    #[inline]
    fn static_rows(&self) -> usize {
        self.eff_static_rows()
    }

    #[inline]
    fn eff_static_rows(&self) -> usize {
        let full = self.static_ids.len();
        if self.fast_vocab_cap == 0 || self.fast_vocab_cap >= full {
            full
        } else {
            let nr = self.qtype.nr();
            ((self.fast_vocab_cap / nr) * nr).max(nr).min(full)
        }
    }

    #[inline]
    fn dyn_rows(&self) -> usize {
        self.dyn_rows_padded
    }

    #[inline]
    fn active_rows(&self) -> usize {
        self.eff_static_rows() + self.dyn_rows_padded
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
    fn in_active_static(&self, id: u32) -> bool {
        let eff = self.eff_static_rows();
        if eff >= self.static_ids.len() {
            self.in_static(id)
        } else if self.static_prefix_len > 0 {
            (id as usize) < eff
        } else {
            self.static_ids[..eff].binary_search(&id).is_ok()
        }
    }

    #[inline]
    fn row_to_token(&self, row: usize) -> u32 {
        let n_static = self.eff_static_rows();
        if row < n_static {
            self.static_ids[row]
        } else {
            self.dyn_ids[row - n_static]
        }
    }

    #[inline]
    fn is_widened_to_full(&self) -> bool {
        self.widened_to_full
    }

    #[inline]
    fn high_id_rate(&self) -> f32 {
        self.high_id_ewma
    }

    fn reset_dynamic(&mut self) {
        self.dyn_len = 0;
        self.dyn_rows_padded = 0;
        self.dyn_cursor = 0;
        self.dyn_seen.clear();
        self.high_id_ewma = 0.0;
        self.observed_tokens = 0;
        self.widened_to_full = false;
    }

    #[expect(clippy::manual_div_ceil)]
    fn observe_tokens(&mut self, toks: &[u32]) -> usize {
        if toks.is_empty() {
            return 0;
        }
        let nr = self.qtype.nr();
        let rb = self.row_bytes;
        let n_vocab = self.src.n_vocab;
        let n_max_groups = self.max_dyn / nr;
        let mut dirty_inline = [0u64; 8];
        let mut dirty_extra: Vec<bool> = if n_max_groups > 512 {
            vec![false; n_max_groups]
        } else {
            Vec::new()
        };
        let mut added = 0usize;

        for &tok in toks {
            if (tok as usize) >= n_vocab {
                continue;
            }
            let is_high = !self.in_static(tok);
            let is_miss = !self.in_active_static(tok);
            self.observed_tokens = self.observed_tokens.saturating_add(1);
            let alpha = 1.0f32 / (self.observed_tokens.min(20) as f32);
            let sample = if is_high { 1.0f32 } else { 0.0f32 };
            self.high_id_ewma += alpha * (sample - self.high_id_ewma);
            if self.auto_widen_enabled
                && !self.widened_to_full
                && self.observed_tokens >= DSPARK_HOT_VOCAB_MIN_OBS
                && self.high_id_ewma > DSPARK_HOT_VOCAB_WIDEN_THRESH
            {
                self.widened_to_full = true;
            }
            if self.widened_to_full || self.max_dyn == 0 || !is_miss || self.dyn_seen.contains(&tok)
            {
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
            if self.is_q2k {
                self.src.quantize_row_to_q2k(
                    tok as usize,
                    &mut self.dyn_raw[slot * rb..(slot + 1) * rb],
                );
            } else {
                self.src.quantize_row_to_qtype(
                    self.qtype,
                    tok as usize,
                    &mut self.dyn_raw[slot * rb..(slot + 1) * rb],
                );
            }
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
            for pad in self.dyn_len..self.dyn_rows_padded {
                self.dyn_ids[pad] = last_tok;
                self.dyn_raw
                    .copy_within(last_slot * rb..(last_slot + 1) * rb, pad * rb);
            }
            let lg = (self.dyn_rows_padded / nr) - 1;
            if lg < 512 {
                dirty_inline[lg / 64] |= 1u64 << (lg % 64);
            } else {
                dirty_extra[lg] = true;
            }
        }
        let active_groups = self.dyn_rows_padded / nr;
        let dyn_w_slice = self.dyn_w.as_mut_slice();
        for g in 0..active_groups {
            let is_dirty = if g < 512 {
                (dirty_inline[g / 64] & (1u64 << (g % 64))) != 0
            } else {
                dirty_extra[g]
            };
            if is_dirty {
                let off = g * nr * rb;
                if self.is_q2k {
                    dyn_w_slice[off..off + nr * rb]
                        .copy_from_slice(&self.dyn_raw[off..off + nr * rb]);
                } else {
                    kernels_sys::repack(
                        self.qtype,
                        &self.dyn_raw[off..off + nr * rb],
                        &mut dyn_w_slice[off..off + nr * rb],
                        nr,
                        self.k,
                    );
                }
            }
        }
        added
    }

    fn bytes(&self) -> usize {
        self.static_w.len() + self.dyn_w.len() + self.dyn_raw.len()
    }
}

/// Fixed-capacity FP16 SWA / full-context ring buffer KV cache (`cap = sliding_window` or
/// `n_ctx.min(OXE_DFLASH2_MAX_CTX)`). Logical position `pos` maps to physical slot `pos % cap`.
struct DFlash2KvRing {
    n_layer: usize,
    n_head_kv: usize,
    head_dim: usize,
    cap: usize,
    v_stride: usize,
    logical_len: usize,
    valid_start: usize,
    k: ThpBytes,
    vt: ThpBytes,
}

impl DFlash2KvRing {
    fn new(n_layer: usize, n_head_kv: usize, head_dim: usize, cap: usize) -> Self {
        let cap = cap.max(8);
        let v_stride = ((cap + 8 + 7) & !7).max(cap);
        let k_len = n_layer * n_head_kv * cap * head_dim;
        let v_len = n_layer * n_head_kv * head_dim * v_stride;
        Self {
            n_layer,
            n_head_kv,
            head_dim,
            cap,
            v_stride,
            logical_len: 0,
            valid_start: 0,
            k: ThpBytes::zeroed(k_len * 2),
            vt: ThpBytes::zeroed(v_len * 2),
        }
    }

    #[inline]
    fn row_bytes(&self) -> usize {
        self.n_layer * self.n_head_kv * self.head_dim * 4
    }

    fn bytes(&self) -> usize {
        self.k.len() + self.vt.len()
    }

    fn reset(&mut self) {
        self.logical_len = 0;
        self.valid_start = 0;
    }

    fn rewind(&mut self, pos: usize) {
        self.logical_len = pos;
        if self.valid_start > pos {
            self.valid_start = pos;
        }
    }

    fn invalidate_keep_pos(&mut self, pos: usize) {
        self.logical_len = pos;
        self.valid_start = pos;
    }

    /// Serialize ring KV rows for logical positions `[a, b)` (exact `row_bytes()` per pos).
    fn write_rows(&self, a: usize, b: usize, w: &mut dyn Write) -> std::io::Result<()> {
        if a > b {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "DFlash2 KV write_rows invalid range",
            ));
        }
        let hd = self.head_dim;
        let k_sl = self.k.as_u16_slice();
        let vt_sl = self.vt.as_u16_slice();
        let mut row_buf = vec![0u8; self.row_bytes()];
        for pos in a..b {
            let slot = pos % self.cap;
            let mut off = 0usize;
            for l in 0..self.n_layer {
                for kvh in 0..self.n_head_kv {
                    let k_off = (l * self.n_head_kv + kvh) * self.cap * hd + slot * hd;
                    for d in 0..hd {
                        let bytes = k_sl[k_off + d].to_le_bytes();
                        row_buf[off] = bytes[0];
                        row_buf[off + 1] = bytes[1];
                        off += 2;
                    }
                    let v_base = (l * self.n_head_kv + kvh) * hd * self.v_stride;
                    for d in 0..hd {
                        let bytes = vt_sl[v_base + d * self.v_stride + slot].to_le_bytes();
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

    /// Deserialize ring KV rows into logical positions `[a, b)` (`slot = pos % cap`).
    fn read_rows(&mut self, a: usize, b: usize, r: &mut dyn Read) -> std::io::Result<()> {
        if a > b {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "DFlash2 KV read_rows invalid range",
            ));
        }
        let hd = self.head_dim;
        let n_layer = self.n_layer;
        let n_head_kv = self.n_head_kv;
        let cap = self.cap;
        let v_stride = self.v_stride;
        let mut row_buf = vec![0u8; self.row_bytes()];
        let k_sl = self.k.as_u16_mut_slice();
        let vt_sl = self.vt.as_u16_mut_slice();
        for pos in a..b {
            r.read_exact(&mut row_buf)?;
            let slot = pos % cap;
            let mut off = 0usize;
            for l in 0..n_layer {
                for kvh in 0..n_head_kv {
                    let k_off = (l * n_head_kv + kvh) * cap * hd + slot * hd;
                    for d in 0..hd {
                        k_sl[k_off + d] = u16::from_le_bytes([row_buf[off], row_buf[off + 1]]);
                        off += 2;
                    }
                    let v_base = (l * n_head_kv + kvh) * hd * v_stride;
                    for d in 0..hd {
                        vt_sl[v_base + d * v_stride + slot] =
                            u16::from_le_bytes([row_buf[off], row_buf[off + 1]]);
                        off += 2;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn apple_draft_ffn(
    g: &Gguf,
    tensors: [&TensorInfo; 3],
    precision: oxe_ane::macos::Precision,
) -> Option<std::sync::Mutex<Option<oxe_ane::macos::Resident>>> {
    use oxe_ane::{f16, macos::Resident};
    let read = |ti: &TensorInfo, shape: [u64; 2]| -> Option<Vec<f16>> {
        if ti.ty != GgmlType(30) || ti.shape != shape {
            return None;
        }
        let data = g.tensor_data(ti);
        if data.len() != 2048 * 6144 * 2 {
            return None;
        }
        Some(
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|v| f16::from_f32(bf16_to_f32_scalar(u16::from_le_bytes([v[0], v[1]]))))
                .collect(),
        )
    };
    let gate = read(tensors[0], [2048, 6144])?;
    let up = read(tensors[1], [2048, 6144])?;
    let down = read(tensors[2], [6144, 2048])?;
    match Resident::draft_ffn([&gate, &up, &down], precision) {
        Ok(model) => Some(std::sync::Mutex::new(Some(model))),
        Err(e) => {
            eprintln!("DFlash2: {e}, keeping CPU draft FFN");
            None
        }
    }
}

struct DFlash2Layer {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    apple_ffn: Option<std::sync::Mutex<Option<oxe_ane::macos::Resident>>>,
    attn_norm: Box<[f32]>,
    attn_conv_base: Box<[f32]>, // [4 * de]: (side=0,tap=0), (0,1), (1,0), (1,1)
    attn_conv_proj: DsparkWeight,
    attn_q: DsparkWeight,
    attn_k: DsparkWeight,
    attn_v: DsparkWeight,
    attn_q_norm: Option<Box<[f32]>>,
    attn_k_norm: Option<Box<[f32]>>,
    attn_out: DsparkWeight,
    ffn_norm: Box<[f32]>,
    ffn_conv_base: Box<[f32]>, // [4 * de]
    ffn_conv_proj: DsparkWeight,
    ffn_gate: DsparkWeight,
    ffn_up: DsparkWeight,
    ffn_down: DsparkWeight,
}

struct DFlash2Scratch {
    h: Vec<f32>,
    norm: Vec<f32>,
    conv_d: Vec<f32>,  // [max_m_pad * 4 * n_groups]
    x_tilde: Vec<f32>, // [max_m_pad * de]
    q: Vec<f32>,
    k_blk: Vec<f32>,
    v_blk: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    swiglu: Vec<f32>,
    u_norm: Vec<f32>,     // [DFLASH2_MAX_DRAFT * de]
    sel_g: Vec<f32>,      // [DFLASH2_MAX_DRAFT * rank]
    logits: Vec<f32>,     // [DFLASH2_MAX_DRAFT * max_vocab_rows]
    rope_cache: Vec<f32>, // [DFLASH2_MAX_BLOCK * hd]
    act4: Vec<u8>,
    act1: Vec<u8>,
    // Injection chunk buffers
    inj_in: Vec<f32>,
    inj_fc: Vec<f32>,
    inj_g: Vec<f32>,
    inj_k: Vec<f32>,
    inj_v: Vec<f32>,
    inj_rope: Vec<f32>,
    inj_tmp16: Vec<u16>,
    // Attention + Top-K per-thread scratch
    attn: Vec<AttnThreadScratch>,
    topk_partials: Vec<(u32, f32)>,
    topk_global: Vec<(u32, f32)>,
    topk_counts: Vec<usize>,
    cond_f32: Vec<f32>,
}

impl DFlash2Scratch {
    const INJ_CHUNK_MAX: usize = 64;

    fn new(cfg: &DFlash2Config, fc_k: usize, max_vocab_rows: usize) -> Self {
        let max_m_pad = DFLASH2_MAX_BLOCK;
        let de = cfg.n_embd;
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let ff = cfg.n_ff;
        let hd = cfg.head_dim;
        let n_groups = cfg.n_conv_groups();
        let max_k = fc_k.max(ff).max(q_dim).max(de);
        let max_act_rb = ActType::Q8K.bytes(max_k).max(ActType::Q8_0.bytes(max_k));
        let act4_cap = Self::INJ_CHUNK_MAX * max_act_rb;
        let act1_cap = DFLASH2_MAX_BLOCK * max_act_rb;
        Self {
            h: vec![0.0; max_m_pad * de],
            norm: vec![0.0; max_m_pad * de],
            conv_d: vec![0.0; max_m_pad * 4 * n_groups],
            x_tilde: vec![0.0; max_m_pad * de],
            q: vec![0.0; max_m_pad * q_dim],
            k_blk: vec![0.0; max_m_pad * kv_dim],
            v_blk: vec![0.0; max_m_pad * kv_dim],
            attn_out: vec![0.0; max_m_pad * q_dim],
            proj_out: vec![0.0; max_m_pad * de],
            gate: vec![0.0; max_m_pad * ff],
            up: vec![0.0; max_m_pad * ff],
            swiglu: vec![0.0; max_m_pad * ff],
            u_norm: vec![0.0; DFLASH2_MAX_DRAFT * de],
            sel_g: vec![0.0; DFLASH2_MAX_DRAFT * cfg.selector_rank],
            logits: vec![0.0; DFLASH2_MAX_DRAFT * max_vocab_rows],
            rope_cache: vec![0.0; max_m_pad * hd],
            act4: vec![0u8; act4_cap],
            act1: vec![0u8; act1_cap],
            inj_in: vec![0.0; Self::INJ_CHUNK_MAX * fc_k],
            inj_fc: vec![0.0; Self::INJ_CHUNK_MAX * de],
            inj_g: vec![0.0; Self::INJ_CHUNK_MAX * de],
            inj_k: vec![0.0; Self::INJ_CHUNK_MAX * kv_dim],
            inj_v: vec![0.0; Self::INJ_CHUNK_MAX * kv_dim],
            inj_rope: vec![0.0; Self::INJ_CHUNK_MAX * hd],
            inj_tmp16: vec![0u16; Self::INJ_CHUNK_MAX * cfg.n_head_kv * hd],
            attn: Vec::new(),
            topk_partials: Vec::new(),
            topk_global: vec![(0, f32::NEG_INFINITY); DFLASH2_MAX_DRAFT * DFLASH2_MAX_TOPK],
            topk_counts: vec![0; DFLASH2_MAX_DRAFT],
            cond_f32: vec![0.0; cfg.selector_rank],
        }
    }

    fn ensure_threads(&mut self, nth: usize) {
        if self.attn.len() < nth {
            self.attn.resize_with(nth, AttnThreadScratch::default);
        }
        let need = nth * DFLASH2_MAX_DRAFT * DFLASH2_MAX_TOPK;
        if self.topk_partials.len() < need {
            self.topk_partials.resize(need, (0, f32::NEG_INFINITY));
        }
    }
}

/// Complete native DFlash2 speculative drafter (2-tap `GroupedDynamicCausalConv`, Causal SWA-2048
/// fixed ring KV cache, Rank-256 `top_k=16` greedy selector, 2 MiB THP backbone, mmap-backed
/// selector tables).
pub struct DFlash2Model {
    pub cfg: DFlash2Config,
    pub quant: DFlash2Quant,
    pub vocab_mode: DFlash2Vocab,
    /// Mmap-backed DFlash2 GGUF holding `selector_predecessor.weight` and `selector_successor.weight`
    /// with ZERO heap copy (~254 MiB RAM saved vs copying into Vec).
    draft_gguf: Gguf,
    pred_ti: TensorInfo,
    succ_ti: TensorInfo,
    pred_row_bytes: usize,
    succ_row_bytes: usize,
    fc: DsparkWeight,
    enc_output_norm: Box<[f32]>,
    layers: Vec<DFlash2Layer>,
    output_norm: Box<[f32]>,
    selector_hidden: DsparkWeight,
    mask_emb: Box<[f32]>,
    vocab_head: Option<DFlash2VocabHead>,
    kv: DFlash2KvRing,
    pending_taps: Vec<f32>,
    pending_count: usize,
    pending_start_pos: usize,
    tree_tau: f32,
    tree_cal_pred_ewma: f32,
    tree_cal_acc_ewma: f32,
    tree_cal_steps: u32,
    tree_tau_fast: f32,
    tree_cal_pred_ewma_fast: f32,
    tree_cal_acc_ewma_fast: f32,
    tree_cal_steps_fast: u32,
    scratch: DFlash2Scratch,
    /// Optional Hexagon v73 HMX drafter offload engine (`OXE_DFLASH_NPU`).
    #[cfg(feature = "npu-prefill")]
    npu: Option<crate::dflash_npu::DFlashNpuEngine>,
}

impl DFlash2Model {
    /// Release clean draft mappings while preserving the ring and pending taps.
    pub fn release_weight_pages(&self) {
        for tensor in &self.draft_gguf.header.tensors {
            self.draft_gguf
                .release_range(tensor, 0, tensor.bytes() as usize);
        }
    }

    /// Load a DFlash2 GGUF drafter (`Qwen4-35B-A3B-DFlash2-BF16.gguf` or
    /// `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf`).
    /// `embed_token` embeds a single target token ID into `out[0..target_n_embd]` (used once to
    /// cache `mask_token_id`'s embedding at load time).
    #[expect(clippy::too_many_arguments)]
    pub fn load(
        draft_path: &Path,
        target_gguf: &Path,
        target_n_layer: usize,
        target_n_embd: usize,
        target_n_vocab: usize,
        load_threads: usize,
        has_external_lm_head: bool,
        embed_token: impl FnMut(u32, &mut [f32]) -> Result<(), String>,
    ) -> Result<Self, String> {
        Self::load_with_ctx(
            draft_path,
            target_gguf,
            target_n_layer,
            target_n_embd,
            target_n_vocab,
            None,
            load_threads,
            has_external_lm_head,
            embed_token,
        )
    }

    /// As [`DFlash2Model::load`], with an optional `max_ctx` cap used when the DFlash2 GGUF omits
    /// `dflash.attention.sliding_window` (full-attention models like `Nanbeige4.3-3B-Dflash2`).
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_ctx(
        draft_path: &Path,
        target_gguf: &Path,
        target_n_layer: usize,
        target_n_embd: usize,
        target_n_vocab: usize,
        max_ctx: Option<usize>,
        load_threads: usize,
        has_external_lm_head: bool,
        mut embed_token: impl FnMut(u32, &mut [f32]) -> Result<(), String>,
    ) -> Result<Self, String> {
        let g = Gguf::open(draft_path).map_err(|e| format!("open DFlash2 GGUF: {e}"))?;
        let h = &g.header;
        if h.get("general.architecture").and_then(Value::as_str) != Some("dflash") {
            return Err("not a dflash GGUF".into());
        }
        let u_req = |k: &str| -> Result<usize, String> {
            h.get(k)
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .ok_or_else(|| format!("DFlash2 GGUF missing u64 key {k}"))
        };
        let f_req = |k: &str| -> Result<f32, String> {
            h.get(k)
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .ok_or_else(|| format!("DFlash2 GGUF missing f32 key {k}"))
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
            .unwrap_or(1_048_576);
        let rms_eps = f_req("dflash.attention.layer_norm_rms_epsilon")?;
        let rope_freq_base = h
            .get("dflash.rope.freq_base")
            .and_then(Value::as_f64)
            .map(|v| v as f32)
            .unwrap_or(10_000_000.0);
        let rope_neox = match std::env::var("OXE_DFLASH2_ROPE")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "norm" | "llama" | "interleaved" => false,
            "neox" | "split" => true,
            _ => true,
        };
        // DFlash2 uses causal block attention (with 2-tap GroupedDynamicCausalConv) by default,
        // matching both `Qwen4-35B-A3B-DFlash2` and `Nanbeige4.3-3B-Dflash2`.
        let causal_default = h
            .get("dflash.attention.causal")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let causal = match std::env::var("OXE_DFLASH2_CAUSAL")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "1" | "true" | "on" | "yes" => true,
            "0" | "false" | "off" | "no" => false,
            _ => causal_default,
        };
        let sliding_window = match h
            .get("dflash.attention.sliding_window")
            .and_then(Value::as_u64)
        {
            Some(sw) if sw > 0 => sw as usize,
            _ => {
                let cap = dflash2_max_ctx_from_env();
                max_ctx.unwrap_or(2048).min(cap).min(n_ctx_train).max(8)
            }
        };
        let block_size = h
            .get("dflash.block_size")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(8);
        let conv_kernel_size = h
            .get("dflash.conv_kernel_size")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(2);
        let conv_group_size = h
            .get("dflash.conv_group_size")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(16);
        let selector_rank = h
            .get("dflash.selector_rank")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(256);
        let selector_top_k = h
            .get("dflash.selector_top_k")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(16);
        let mask_token_id = h
            .get("tokenizer.ggml.mask_token_id")
            .and_then(Value::as_u64)
            .map(|v| v as u32)
            .ok_or("DFlash2 GGUF missing tokenizer.ggml.mask_token_id")?;

        if conv_kernel_size != 2 {
            return Err(format!(
                "DFlash2 unsupported conv_kernel_size={conv_kernel_size} (expected 2)"
            ));
        }
        if conv_group_size == 0 || n_embd % conv_group_size != 0 {
            return Err(format!(
                "DFlash2 invalid conv_group_size={conv_group_size} for n_embd={n_embd}"
            ));
        }
        if selector_top_k == 0 || selector_top_k > DFLASH2_MAX_TOPK {
            return Err(format!(
                "DFlash2 selector_top_k={selector_top_k} outside 1..={DFLASH2_MAX_TOPK}"
            ));
        }
        if !(2..=DFLASH2_MAX_BLOCK).contains(&block_size) {
            return Err(format!(
                "DFlash2 block_size={block_size} outside 2..={DFLASH2_MAX_BLOCK}"
            ));
        }
        if n_embd != target_n_embd {
            return Err(format!(
                "DFlash2 n_embd {n_embd} != target n_embd {target_n_embd}"
            ));
        }

        let target_layers_raw: Vec<usize> = match h.get("dflash.target_layers") {
            Some(Value::Array(items)) if !items.is_empty() => items
                .iter()
                .map(|v| {
                    v.as_u64()
                        .map(|x| x as usize)
                        .ok_or_else(|| "dflash.target_layers non-integer".to_string())
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => return Err("DFlash2 GGUF missing dflash.target_layers".into()),
        };
        let target_feature = h
            .get("dflash.target_feature")
            .and_then(Value::as_str)
            .unwrap_or("hc_stream_mean");
        // Qwen4-35B-A3B-DFlash2 (`dflash.target_feature = "hc_mixed"`, `draftReadsNextMix = true`)
        // taps `attn_mix.cur` entering 0-based layers `dflash.target_layers = [20, 24, 28, 32, 36]`.
        // Models with `hc_stream_mean` tap `0.25 * sum res_hc` after FFN of `lid - 1`.
        let tap_hc_mixed = match std::env::var("OXE_DFLASH2_TAP_FEATURE").as_deref() {
            Ok("hc_mixed") => true,
            Ok("hc_stream_mean") => false,
            _ => target_feature == "hc_mixed",
        };
        let mut tap_layers = Vec::with_capacity(target_layers_raw.len());
        for &lid in &target_layers_raw {
            if tap_hc_mixed {
                if lid >= target_n_layer {
                    return Err(format!(
                        "dflash.target_layers hc_mixed entry {lid} out of range 0..{target_n_layer}"
                    ));
                }
                tap_layers.push(lid);
            } else {
                if lid == 0 || lid > target_n_layer {
                    return Err(format!(
                        "dflash.target_layers entry {lid} out of range 1..={target_n_layer}"
                    ));
                }
                tap_layers.push(lid - 1);
            }
        }

        let tensor = |name: &str| -> Result<&TensorInfo, String> {
            h.tensor(name)
                .ok_or_else(|| format!("DFlash2 GGUF missing tensor {name}"))
        };

        let pred_ti = tensor("selector_predecessor.weight")?.clone();
        let succ_ti = tensor("selector_successor.weight")?.clone();
        let pred_row_bytes = output_src_row_bytes(pred_ti.ty, selector_rank).map_err(|e| {
            format!(
                "DFlash2 selector_predecessor.weight unsupported type {}: {e}",
                pred_ti.ty.name()
            )
        })?;
        let succ_row_bytes = output_src_row_bytes(succ_ti.ty, selector_rank).map_err(|e| {
            format!(
                "DFlash2 selector_successor.weight unsupported type {}: {e}",
                succ_ti.ty.name()
            )
        })?;
        if pred_ti.shape != vec![selector_rank as u64, target_n_vocab as u64]
            || succ_ti.shape != vec![selector_rank as u64, target_n_vocab as u64]
        {
            return Err(format!(
                "DFlash2 selector table shape mismatch: pred={:?} succ={:?} expected=[{selector_rank}, {target_n_vocab}]",
                pred_ti.shape, succ_ti.shape
            ));
        }

        let cfg = DFlash2Config {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            n_ctx_train,
            rms_eps,
            rope_freq_base,
            rope_neox,
            causal,
            sliding_window,
            block_size,
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            selector_top_k,
            target_layers_raw,
            tap_layers,
            tap_hc_mixed,
            mask_token_id,
            n_vocab: target_n_vocab,
        };

        let quant_env_set = std::env::var("OXE_DFLASH2_QUANT")
            .map(|v| !v.trim().is_empty())
            .unwrap_or(false);
        let quant = DFlash2Quant::from_env();
        let dsq = quant.to_dspark_quant();
        // Mixed-precision default `Q4K`: keep context projection `fc`, `selector_hidden`, and
        // `K/V` projections in `Q8_0` (<7% of backbone params) while quantizing the 5 layers'
        // big dense projections (`Q, O, Gate, Up, Down`, `conv_proj`) in MSE-`Q4_K`.
        let kv_fc_dsq = match dsq {
            DsparkQuant::Q4K => DsparkQuant::Q8_0,
            other => other,
        };
        let vocab_mode = DFlash2Vocab::from_env_for_vocab(target_n_vocab, has_external_lm_head);
        let nth = load_threads.max(1);

        let fc = load_dense_weight_par(&g, tensor("fc.weight")?, kv_fc_dsq, nth)?;
        let enc_output_norm = load_f32_vec(&g, tensor("enc.output_norm.weight")?)?;
        let output_norm = load_f32_vec(&g, tensor("output_norm.weight")?)?;
        let selector_hidden =
            load_dense_weight_par(&g, tensor("selector_hidden.weight")?, kv_fc_dsq, nth)?;
        // Default hot-vocab draft LM head to `Q4_K` (`16,384 + 2,048` dyn = ~21.2 MiB on Qwen4,
        // ~31.8 MiB on Nanbeige — cutting 54.6 / 81.7 MiB per draft step vs 32K `Q8_0` while
        // remaining 100% strictly lossless under target verification!), falling back to `Q8_0`
        // only when `OXE_DFLASH2_QUANT=bf16` or `n_embd` is not divisible by Q4_K's 256-block.
        let vocab_qtype =
            if n_embd % QType::Q4K.qk() != 0 || (quant_env_set && quant == DFlash2Quant::Bf16) {
                QType::Q8_0
            } else {
                QType::Q4K
            };

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let precision = if quant == DFlash2Quant::Bf16 {
            oxe_ane::macos::Precision::Fp16
        } else {
            oxe_ane::macos::Precision::W8
        };
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let mut use_ane = (n_layer, n_embd, n_ff, block_size) == (5, 2048, 6144, 8)
            && std::env::var("OXE_ANE").is_ok_and(|v| {
                match v.trim().to_ascii_lowercase().as_str() {
                    "1" => true,
                    "auto" => quant == DFlash2Quant::Bf16,
                    _ => false,
                }
            })
            // Leave room for the CPU fallback, five programs and transient compiler copies.
            && sched::available_memory().is_ok_and(|bytes| bytes >= 2 << 30)
            && oxe_ane::macos::available();
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let attn_conv_base = load_f32_vec(&g, tensor(&p("attn_conv_base"))?)?;
            let ffn_conv_base = load_f32_vec(&g, tensor(&p("ffn_conv_base"))?)?;
            if attn_conv_base.len() != 4 * n_embd || ffn_conv_base.len() != 4 * n_embd {
                return Err(format!(
                    "DFlash2 blk.{l} conv_base length mismatch (expected {})",
                    4 * n_embd
                ));
            }
            layers.push(DFlash2Layer {
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                apple_ffn: if use_ane {
                    let model = apple_draft_ffn(
                        &g,
                        [
                            tensor(&p("ffn_gate.weight"))?,
                            tensor(&p("ffn_up.weight"))?,
                            tensor(&p("ffn_down.weight"))?,
                        ],
                        precision,
                    );
                    use_ane = model.is_some();
                    model
                } else {
                    None
                },
                attn_norm: load_f32_vec(&g, tensor(&p("attn_norm.weight"))?)?,
                attn_conv_base,
                attn_conv_proj: load_dense_weight_par(
                    &g,
                    tensor(&p("attn_conv_proj.weight"))?,
                    dsq,
                    nth,
                )?,
                attn_q: load_dense_weight_par(&g, tensor(&p("attn_q.weight"))?, dsq, nth)?,
                attn_k: load_dense_weight_par(&g, tensor(&p("attn_k.weight"))?, kv_fc_dsq, nth)?,
                attn_v: load_dense_weight_par(&g, tensor(&p("attn_v.weight"))?, kv_fc_dsq, nth)?,
                attn_q_norm: h
                    .tensor(&p("attn_q_norm.weight"))
                    .map(|ti| load_f32_vec(&g, ti))
                    .transpose()?,
                attn_k_norm: h
                    .tensor(&p("attn_k_norm.weight"))
                    .map(|ti| load_f32_vec(&g, ti))
                    .transpose()?,
                attn_out: load_dense_weight_par(&g, tensor(&p("attn_output.weight"))?, dsq, nth)?,
                ffn_norm: load_f32_vec(&g, tensor(&p("ffn_norm.weight"))?)?,
                ffn_conv_base,
                ffn_conv_proj: load_dense_weight_par(
                    &g,
                    tensor(&p("ffn_conv_proj.weight"))?,
                    dsq,
                    nth,
                )?,
                ffn_gate: load_dense_weight_par(&g, tensor(&p("ffn_gate.weight"))?, dsq, nth)?,
                ffn_up: load_dense_weight_par(&g, tensor(&p("ffn_up.weight"))?, dsq, nth)?,
                ffn_down: load_dense_weight_par(&g, tensor(&p("ffn_down.weight"))?, dsq, nth)?,
            });
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if use_ane {
            eprintln!("DFlash2: five resident {precision:?} FFNs, Core ML plan prefers Apple Neural Engine");
        } else {
            // Avoid mixed placement when any layer failed to load.
            for layer in &mut layers {
                layer.apple_ffn = None;
            }
        }
        let mut mask_emb = vec![0.0f32; n_embd].into_boxed_slice();
        embed_token(mask_token_id, &mut mask_emb)?;

        let vocab_q2k_req = std::env::var("OXE_DFLASH2_VOCAB").ok().is_some_and(|raw| {
            let s = raw.trim().to_ascii_lowercase();
            s == "q2k" || s == "q2_k" || s.ends_with(":q2k") || s.ends_with(":q2_k")
        }) && n_embd % 256 == 0;
        let vocab_auto_widen = has_external_lm_head
            && match std::env::var("OXE_DFLASH2_VOCAB") {
                Ok(raw) => {
                    let s = raw.trim().to_ascii_lowercase();
                    s.is_empty() || s == "auto" || s == "q2k" || s == "q2_k"
                }
                Err(_) => true,
            };
        let vocab_head = match vocab_mode {
            DFlash2Vocab::Full => None,
            DFlash2Vocab::Static(n) if n >= target_n_vocab => None,
            DFlash2Vocab::Static(n) => {
                let mut vh = if vocab_q2k_req {
                    DFlash2VocabHead::build_q2k(target_gguf, n, DEFAULT_DYNAMIC_DRAFT_VOCAB, nth)?
                } else {
                    DFlash2VocabHead::build(
                        target_gguf,
                        vocab_qtype,
                        n,
                        DEFAULT_DYNAMIC_DRAFT_VOCAB,
                        nth,
                    )?
                };
                vh.auto_widen_enabled = vocab_auto_widen;
                Some(vh)
            }
        };
        let max_vocab_rows = vocab_head
            .as_ref()
            .map_or(target_n_vocab, DFlash2VocabHead::max_total_rows);
        let fc_k = fc.k();
        let kv = DFlash2KvRing::new(n_layer, n_head_kv, head_dim, sliding_window);
        let scratch = DFlash2Scratch::new(&cfg, fc_k, max_vocab_rows);

        let tree_tau = std::env::var("OXE_DFLASH2_TREE_TAU")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0)
            .clamp(0.25, 4.0);

        #[cfg(feature = "npu-prefill")]
        let npu: Option<crate::dflash_npu::DFlashNpuEngine> = {
            #[cfg(feature = "npu-device")]
            {
                let npu_cfg = crate::dflash_npu::DFlashNpuConfig::from_env();
                let shape = crate::dflash_npu::DFlashNpuShape {
                    n_layer: cfg.n_layer,
                    n_embd: cfg.n_embd,
                    n_ff: cfg.n_ff,
                    q_dim: cfg.n_head * cfg.head_dim,
                    kv_dim: cfg.n_head_kv * cfg.head_dim,
                    block_size: cfg.block_size,
                    cpu_is_bf16: quant == DFlash2Quant::Bf16,
                    target_holds_npu: false,
                };
                let want = match npu_cfg.mode {
                    crate::dflash_npu::DFlashNpuMode::Force => true,
                    crate::dflash_npu::DFlashNpuMode::Auto => {
                        crate::dflash_npu::should_auto_enable(&shape)
                    }
                    crate::dflash_npu::DFlashNpuMode::Off => false,
                };
                if want && probe_npu_device().is_some() {
                    let layer_q4k: Vec<crate::dflash_npu::DFlashLayerQ4kRefs<'_>> = layers
                        .iter()
                        .map(|l| crate::dflash_npu::DFlashLayerQ4kRefs {
                            q: l.attn_q.packed_q4k_slice(),
                            k: l.attn_k.packed_q4k_slice(),
                            v: l.attn_v.packed_q4k_slice(),
                            attn_out: l.attn_out.packed_q4k_slice(),
                            ffn_gate: l.ffn_gate.packed_q4k_slice(),
                            ffn_up: l.ffn_up.packed_q4k_slice(),
                            ffn_down: l.ffn_down.packed_q4k_slice(),
                        })
                        .collect();
                    match crate::dflash_npu::DFlashNpuEngine::open_device_gguf(
                        &g,
                        cfg.n_layer,
                        cfg.n_embd,
                        cfg.n_ff,
                        cfg.n_head * cfg.head_dim,
                        cfg.n_head_kv * cfg.head_dim,
                        npu_cfg,
                        fc.packed_q4k_slice(),
                        &layer_q4k,
                    ) {
                        Ok(eng) => Some(eng),
                        Err(e) => {
                            eprintln!("oxe dflash2: NPU offload unavailable ({e}); staying on CPU");
                            None
                        }
                    }
                } else {
                    None
                }
            }
            #[cfg(not(feature = "npu-device"))]
            {
                None
            }
        };

        Ok(Self {
            cfg,
            quant,
            vocab_mode,
            draft_gguf: g,
            pred_ti,
            succ_ti,
            pred_row_bytes,
            succ_row_bytes,
            fc,
            enc_output_norm,
            layers,
            output_norm,
            selector_hidden,
            mask_emb,
            vocab_head,
            kv,
            pending_taps: Vec::with_capacity(DFLASH2_MAX_BLOCK * fc_k),
            pending_count: 0,
            pending_start_pos: 0,
            tree_tau,
            tree_cal_pred_ewma: 0.75,
            tree_cal_acc_ewma: 0.75,
            tree_cal_steps: 0,
            tree_tau_fast: tree_tau,
            tree_cal_pred_ewma_fast: 0.75,
            tree_cal_acc_ewma_fast: 0.75,
            tree_cal_steps_fast: 0,
            scratch,
            #[cfg(feature = "npu-prefill")]
            npu,
        })
    }

    /// Attach a pre-built [`crate::dflash_npu::DFlashNpuEngine`] (e.g. emulator or live device).
    #[cfg(feature = "npu-prefill")]
    pub fn attach_npu_engine(&mut self, npu: crate::dflash_npu::DFlashNpuEngine) {
        self.npu = Some(npu);
    }

    /// Build and attach a [`crate::dflash_npu::DFlashNpuEngine`] on any `oxn::Backend` using this
    /// model's mmap-backed `draft_gguf` and repacked `Q4_K_8x8` weights.
    #[cfg(feature = "npu-prefill")]
    pub fn attach_npu_backend(
        &mut self,
        backend: Box<dyn oxn::Backend>,
        cfg: crate::dflash_npu::DFlashNpuConfig,
    ) -> Result<(), String> {
        let layer_q4k: Vec<crate::dflash_npu::DFlashLayerQ4kRefs<'_>> = self
            .layers
            .iter()
            .map(|l| crate::dflash_npu::DFlashLayerQ4kRefs {
                q: l.attn_q.packed_q4k_slice(),
                k: l.attn_k.packed_q4k_slice(),
                v: l.attn_v.packed_q4k_slice(),
                attn_out: l.attn_out.packed_q4k_slice(),
                ffn_gate: l.ffn_gate.packed_q4k_slice(),
                ffn_up: l.ffn_up.packed_q4k_slice(),
                ffn_down: l.ffn_down.packed_q4k_slice(),
            })
            .collect();
        let eng = crate::dflash_npu::DFlashNpuEngine::from_backend_gguf(
            backend,
            &self.draft_gguf,
            self.cfg.n_layer,
            self.cfg.n_embd,
            self.cfg.n_ff,
            self.cfg.n_head * self.cfg.head_dim,
            self.cfg.n_head_kv * self.cfg.head_dim,
            cfg,
            self.fc.packed_q4k_slice(),
            &layer_q4k,
        )?;
        self.npu = Some(eng);
        Ok(())
    }

    /// Detach any attached Hexagon HMX engine (returns to pure CPU execution).
    #[cfg(feature = "npu-prefill")]
    pub fn detach_npu_engine(&mut self) {
        self.npu = None;
    }

    /// True if an active (non-faulted) Hexagon HMX engine is attached.
    #[cfg(feature = "npu-prefill")]
    pub fn has_active_npu(&self) -> bool {
        self.npu.as_ref().is_some_and(|e| e.is_active())
    }

    /// Snapshot runtime telemetry from the attached Hexagon HMX engine, if any.
    #[cfg(feature = "npu-prefill")]
    pub fn npu_stats(&self) -> Option<crate::dflash_npu::DFlashNpuStats> {
        self.npu.as_ref().map(|e| e.stats())
    }

    /// Reset per-step telemetry counters on the attached Hexagon HMX engine, if any.
    #[cfg(feature = "npu-prefill")]
    pub fn reset_npu_stats(&self) {
        if let Some(e) = &self.npu {
            e.reset_step_stats();
        }
    }

    #[cfg(all(test, feature = "npu-prefill"))]
    pub(crate) fn last_logits(&self) -> &[f32] {
        &self.scratch.logits
    }

    #[inline]
    pub fn tree_tau(&self) -> f32 {
        self.tree_tau
    }

    #[inline]
    pub fn tree_tau_for(&self, fast: bool) -> f32 {
        if fast {
            self.tree_tau_fast
        } else {
            self.tree_tau
        }
    }

    /// Quantization type of the active 2-slice prompt-union hot-vocab draft LM head, if enabled.
    #[inline]
    pub fn vocab_head_qtype(&self) -> Option<QType> {
        self.vocab_head.as_ref().map(|vh| vh.qtype)
    }

    /// Enable or disable adaptive high-ID auto-widening on the active `DFlash2VocabHead`.
    #[inline]
    pub fn set_vocab_head_auto_widen(&mut self, enabled: bool) {
        if let Some(vh) = &mut self.vocab_head {
            vh.auto_widen_enabled = enabled;
        }
    }

    /// Whether the adaptive hot-vocab head has auto-widened to full vocab for the current session.
    #[inline]
    pub fn is_vocab_head_widened(&self) -> bool {
        self.vocab_head
            .as_ref()
            .is_some_and(DFlash2VocabHead::is_widened_to_full)
    }

    /// Current rolling high-ID miss rate (`!in_static(tok)`) tracked by `DFlash2VocabHead`.
    #[inline]
    pub fn vocab_head_high_id_rate(&self) -> f32 {
        self.vocab_head
            .as_ref()
            .map_or(0.0, DFlash2VocabHead::high_id_rate)
    }

    /// Build or replace the 2-slice `Q2_K` prompt-union hot-vocab draft LM head on demand
    /// (`static_count` static core rows + `2,048` dynamic prompt/output union rows).
    pub fn apply_hot_vocab_q2k(
        &mut self,
        target_gguf: &Path,
        static_count: usize,
        load_threads: usize,
    ) -> Result<usize, String> {
        if static_count == 0 || static_count >= self.cfg.n_vocab {
            self.vocab_head = None;
            self.vocab_mode = DFlash2Vocab::Full;
            return Ok(self.cfg.n_vocab);
        }
        let vh = DFlash2VocabHead::build_q2k(
            target_gguf,
            static_count,
            DEFAULT_DYNAMIC_DRAFT_VOCAB,
            load_threads.max(1),
        )?;
        let max_rows = vh.max_total_rows();
        if self.scratch.logits.len() < DFLASH2_MAX_DRAFT * max_rows {
            self.scratch
                .logits
                .resize(DFLASH2_MAX_DRAFT * max_rows, 0.0);
        }
        let active = vh.active_rows();
        self.vocab_head = Some(vh);
        self.vocab_mode = DFlash2Vocab::Static(static_count);
        Ok(active)
    }

    /// Set zero-RAM `:fast` prefix slice cap on the active `DFlash2VocabHead` (`0` = full static slice).
    #[inline]
    pub fn set_fast_vocab_cap(&mut self, cap: usize) {
        if let Some(vh) = &mut self.vocab_head {
            vh.fast_vocab_cap = cap;
        }
    }

    /// Build or replace the 2-slice `Q8_0_4x8` prompt-union hot-vocab draft LM head on demand
    /// (`static_count` static core rows + `2,048` dynamic prompt/output union rows).
    pub fn apply_hot_vocab_q80(
        &mut self,
        target_gguf: &Path,
        static_count: usize,
        load_threads: usize,
    ) -> Result<usize, String> {
        if static_count == 0 || static_count >= self.cfg.n_vocab {
            self.vocab_head = None;
            self.vocab_mode = DFlash2Vocab::Full;
            return Ok(self.cfg.n_vocab);
        }
        let vh = DFlash2VocabHead::build(
            target_gguf,
            QType::Q8_0,
            static_count,
            DEFAULT_DYNAMIC_DRAFT_VOCAB,
            load_threads.max(1),
        )?;
        let max_rows = vh.max_total_rows();
        if self.scratch.logits.len() < DFLASH2_MAX_DRAFT * max_rows {
            self.scratch
                .logits
                .resize(DFLASH2_MAX_DRAFT * max_rows, 0.0);
        }
        let active = vh.active_rows();
        self.vocab_head = Some(vh);
        self.vocab_mode = DFlash2Vocab::Static(static_count);
        Ok(active)
    }

    /// Gently calibrate pairwise softmax temperature `tree_tau` online from empirical depth-1
    /// acceptance vs predicted survival probability (starts at `1.0`).
    pub fn observe_tree_calibration(&mut self, predicted_p1: f32, accepted_d1: bool) {
        self.observe_tree_calibration_for(predicted_p1, accepted_d1, false);
    }

    /// Mode-separated variant of [`Self::observe_tree_calibration`] (`fast = false` strict, `true` fast).
    pub fn observe_tree_calibration_for(
        &mut self,
        predicted_p1: f32,
        accepted_d1: bool,
        fast: bool,
    ) {
        if !predicted_p1.is_finite() {
            return;
        }
        let p = predicted_p1.clamp(0.01, 0.99);
        let y = if accepted_d1 { 1.0f32 } else { 0.0f32 };
        let (pred_ewma, acc_ewma, steps, tau) = if fast {
            (
                &mut self.tree_cal_pred_ewma_fast,
                &mut self.tree_cal_acc_ewma_fast,
                &mut self.tree_cal_steps_fast,
                &mut self.tree_tau_fast,
            )
        } else {
            (
                &mut self.tree_cal_pred_ewma,
                &mut self.tree_cal_acc_ewma,
                &mut self.tree_cal_steps,
                &mut self.tree_tau,
            )
        };
        *pred_ewma = 0.92 * *pred_ewma + 0.08 * p;
        *acc_ewma = 0.92 * *acc_ewma + 0.08 * y;
        *steps = steps.saturating_add(1);
        if *steps >= 16 && *steps % 8 == 0 {
            let err = *pred_ewma - *acc_ewma;
            if err > 0.06 {
                // Over-confident: warm temperature slightly to encourage helpful siblings.
                *tau = (*tau * 1.03).clamp(0.70, 1.80);
            } else if err < -0.06 {
                // Under-confident: cool temperature slightly to focus on deeper chain.
                *tau = (*tau * 0.97).clamp(0.70, 1.80);
            }
        }
    }

    #[inline]
    pub fn kv_len(&self) -> usize {
        self.kv.logical_len + self.pending_count
    }

    #[inline]
    pub fn materialized_kv_len(&self) -> usize {
        self.kv.logical_len
    }

    #[inline]
    pub fn kv_row_bytes(&self) -> usize {
        self.kv.row_bytes()
    }

    #[inline]
    pub fn tap_dim(&self) -> usize {
        self.fc.k()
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
                    + l.attn_conv_proj.bytes()
                    + l.ffn_conv_proj.bytes()
                    + l.ffn_gate.bytes()
                    + l.ffn_up.bytes()
                    + l.ffn_down.bytes()
                    + (l.attn_norm.len()
                        + l.ffn_norm.len()
                        + l.attn_conv_base.len()
                        + l.ffn_conv_base.len())
                        * 4
            })
            .sum();
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let layer_b = layer_b
            + self.layers.iter().filter(|l| l.apple_ffn.is_some()).count()
                * 3
                * 2048
                * 6144
                * if self.quant == DFlash2Quant::Bf16 {
                    2
                } else {
                    1
                };
        self.fc.bytes()
            + self.selector_hidden.bytes()
            + layer_b
            + self.vocab_head.as_ref().map_or(0, DFlash2VocabHead::bytes)
            + self.kv.bytes()
    }

    pub fn vocab_desc(&self) -> String {
        match &self.vocab_head {
            Some(vh) => format!("{}+{}dyn", vh.static_rows(), vh.max_dyn),
            None => format!("full({})", self.cfg.n_vocab),
        }
    }

    pub fn reset(&mut self) {
        self.kv.reset();
        self.pending_taps.clear();
        self.pending_count = 0;
        self.pending_start_pos = 0;
        if let Some(vh) = &mut self.vocab_head {
            vh.reset_dynamic();
        }
    }

    pub fn rewind(&mut self, pos: usize) {
        if pos >= self.kv.logical_len && self.pending_count > 0 {
            let keep = (pos - self.kv.logical_len).min(self.pending_count);
            self.pending_count = keep;
            self.pending_taps.truncate(keep * self.fc.k());
        } else {
            self.pending_taps.clear();
            self.pending_count = 0;
            self.kv.rewind(pos);
        }
    }

    pub fn invalidate_kv_keep_pos(&mut self, pos: usize) {
        self.pending_taps.clear();
        self.pending_count = 0;
        self.pending_start_pos = pos;
        self.kv.invalidate_keep_pos(pos);
    }

    #[inline]
    pub fn observe_tokens(&mut self, toks: &[u32]) -> usize {
        if let Some(vh) = &mut self.vocab_head {
            vh.observe_tokens(toks)
        } else {
            0
        }
    }

    /// Queue tapped hidden states lazily (`~2 us` memcpy) so consecutive SAM bypass steps pay
    /// `0.00 ms` neural KV injection; flushed inline in `draft_block`.
    pub fn queue_target_features(&mut self, taps: &[f32], start_pos: usize, count: usize) {
        if count == 0 {
            return;
        }
        let in_dim = self.fc.k();
        assert_eq!(taps.len(), count * in_dim);
        if self.pending_count == 0 {
            if start_pos != self.kv.logical_len {
                self.kv.invalidate_keep_pos(start_pos);
            }
            self.pending_start_pos = start_pos;
            self.pending_taps.clear();
        } else if start_pos != self.pending_start_pos + self.pending_count {
            self.pending_taps.clear();
            self.pending_count = 0;
            self.kv.invalidate_keep_pos(start_pos);
            self.pending_start_pos = start_pos;
        }
        self.pending_taps.extend_from_slice(taps);
        self.pending_count += count;
        // Never keep more than sliding_window queued taps in RAM.
        let cap = self.kv.cap;
        if self.pending_count > cap {
            let drop_n = self.pending_count - cap;
            self.pending_taps.drain(..drop_n * in_dim);
            self.pending_start_pos += drop_n;
            self.pending_count = cap;
            self.kv.invalidate_keep_pos(self.pending_start_pos);
        }
    }

    pub fn flush_pending<P: Team + ?Sized>(&mut self, pool: &P) {
        if self.pending_count == 0 {
            return;
        }
        let count = self.pending_count;
        let start_pos = self.pending_start_pos;
        let taps = std::mem::take(&mut self.pending_taps);
        self.pending_count = 0;
        self.push_target_features(pool, &taps, start_pos, count);
        self.pending_taps = taps;
        self.pending_taps.clear();
    }

    /// Encode tapped hidden states `[count, n_taps * n_embd]` into the fixed 2048-slot ring KV.
    /// Automatically skips any prefix tokens outside the trailing `sliding_window` (`2048`)!
    #[cfg_attr(feature = "npu-prefill", expect(clippy::needless_range_loop))]
    pub fn push_target_features<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        taps: &[f32],
        start_pos: usize,
        count: usize,
    ) {
        if count == 0 {
            return;
        }
        let in_dim = self.fc.k();
        assert_eq!(taps.len(), count * in_dim);
        if self.pending_count > 0 {
            if start_pos == self.pending_start_pos + self.pending_count {
                self.flush_pending(pool);
            } else {
                self.pending_taps.clear();
                self.pending_count = 0;
            }
        }
        let cap = self.kv.cap;
        let (eff_taps, eff_start, eff_count) = if count > cap {
            let skip = count - cap;
            (&taps[skip * in_dim..], start_pos + skip, cap)
        } else {
            (taps, start_pos, count)
        };
        if eff_start > self.kv.logical_len || eff_start < self.kv.valid_start {
            self.kv.valid_start = eff_start;
        }

        let de = self.cfg.n_embd;
        let chunk_max = DFlash2Scratch::INJ_CHUNK_MAX;
        let nth = pool.nthreads();
        let mut off = 0usize;
        while off < eff_count {
            let n = (eff_count - off).min(chunk_max);
            let x_in = &eff_taps[off * in_dim..(off + n) * in_dim];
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
            let kv_k_ptr = self.kv.k.as_u16_mut_ptr() as usize;
            let kv_vt_ptr = self.kv.vt.as_u16_mut_ptr() as usize;
            let kv_cap = self.kv.cap;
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
            let chunk_start = eff_start + off;

            #[cfg(feature = "npu-prefill")]
            let mut npu_inj_done = false;
            #[cfg(feature = "npu-prefill")]
            if let Some(npu) = self.npu.as_ref().filter(|e| e.can_inject(n)) {
                let kv_dim = cfg.n_head_kv * cfg.head_dim;
                let n_layer = cfg.n_layer;
                let mut all_kv_buf = vec![0.0f32; n * n_layer * 2 * kv_dim];
                let ok = npu
                    .run_fc(
                        &self.scratch.inj_in[..n * in_dim],
                        n,
                        &mut self.scratch.inj_fc[..n * de],
                    )
                    .is_ok();
                if ok {
                    for t in 0..n {
                        rms_norm_mul_slice(
                            &self.scratch.inj_fc[t * de..(t + 1) * de],
                            enc_norm,
                            &mut self.scratch.inj_g[t * de..(t + 1) * de],
                            cfg.rms_eps,
                        );
                        rope_neox_cache_init(
                            chunk_start + t,
                            cfg.head_dim,
                            cfg.rope_freq_base,
                            cfg.n_ctx_train,
                            &mut self.scratch.inj_rope[t * cfg.head_dim..(t + 1) * cfg.head_dim],
                        );
                    }
                    if npu
                        .run_all_kv(&self.scratch.inj_g[..n * de], n, &mut all_kv_buf)
                        .is_ok()
                    {
                        let hd = cfg.head_dim;
                        let n_head_kv = cfg.n_head_kv;
                        let eps = cfg.rms_eps;
                        let rope_neox = cfg.rope_neox;
                        let row_stride = n_layer * 2 * kv_dim;
                        let all_kv_ptr = all_kv_buf.as_mut_ptr() as usize;
                        let total_items = n_layer * n * n_head_kv;
                        pool.run_job(&|ctx: &mut Ctx| {
                            let tid = ctx.tid;
                            let mut idx = tid;
                            while idx < total_items {
                                let l = idx / (n * n_head_kv);
                                let rem_i = idx % (n * n_head_kv);
                                let t = rem_i / n_head_kv;
                                let kvh = rem_i % n_head_kv;
                                let pos = chunk_start + t;
                                let slot = pos % kv_cap;
                                unsafe {
                                    let row_base = (all_kv_ptr as *mut f32).add(t * row_stride);
                                    let k_head = std::slice::from_raw_parts_mut(
                                        row_base.add((2 * l) * kv_dim + kvh * hd),
                                        hd,
                                    );
                                    let rc = std::slice::from_raw_parts(
                                        (inj_rope_ptr as *const f32).add(t * hd),
                                        hd,
                                    );
                                    draft_norm_rope(
                                        k_head,
                                        layers[l].attn_k_norm.as_deref(),
                                        eps,
                                        rc,
                                        rope_neox,
                                    );
                                    let k_off = (l * n_head_kv + kvh) * kv_cap * hd + slot * hd;
                                    let k_dst = std::slice::from_raw_parts_mut(
                                        (kv_k_ptr as *mut u16).add(k_off),
                                        hd,
                                    );
                                    f32_to_f16_slice(k_head, k_dst);

                                    let v_head = std::slice::from_raw_parts(
                                        row_base.add((2 * l + 1) * kv_dim + kvh * hd),
                                        hd,
                                    );
                                    let mut tmp16 = [0u16; 256];
                                    f32_to_f16_slice(v_head, &mut tmp16[..hd]);
                                    let v_base = (l * n_head_kv + kvh) * hd * kv_v_stride;
                                    for d in 0..hd {
                                        *(kv_vt_ptr as *mut u16)
                                            .add(v_base + d * kv_v_stride + slot) = tmp16[d];
                                    }
                                }
                                idx += nth;
                            }
                        });
                        npu_inj_done = true;
                    }
                }
            }
            #[cfg(not(feature = "npu-prefill"))]
            let npu_inj_done = false;

            if !npu_inj_done {
                pool.run_job(&|ctx: &mut Ctx| {
                    // SAFETY: all pointers remain live for `run_job`; phases write disjoint slices.
                    unsafe {
                        inject_dflash2_chunk_in_job(
                            ctx,
                            nth,
                            cfg,
                            fc,
                            enc_norm,
                            layers,
                            kv_k_ptr as *mut u16,
                            kv_vt_ptr as *mut u16,
                            kv_cap,
                            kv_v_stride,
                            chunk_start,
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
            }
            off += n;
        }
        self.kv.logical_len = eff_start + eff_count;
        let min_valid = self.kv.logical_len.saturating_sub(cap);
        if self.kv.valid_start < min_valid {
            self.kv.valid_start = min_valid;
        }
    }

    /// Return the last RMS-normalized DFlash2 hidden state vector for draft slot `slot_depth`
    /// (`0` = first drafted position), or `None` if unavailable. Zero-copy L1/L2-hot slice.
    #[inline]
    pub fn last_draft_hidden(&self, slot_depth: usize) -> Option<&[f32]> {
        let de = self.cfg.n_embd;
        let start = slot_depth.checked_mul(de)?;
        let end = start.checked_add(de)?;
        if end <= self.scratch.u_norm.len() {
            Some(&self.scratch.u_norm[start..end])
        } else {
            None
        }
    }

    /// Run ONE single-job zero-alloc DFlash2 draft block (`B = 1 + n_draft <= 8`) with linear
    /// sequential greedy selection:
    /// - Phase 0: inline lazy KV ring injection (`1..=8` pending taps)
    /// - Phase 1: embed `[anchor_emb, mask_emb * n_draft]` + NeoX RoPE cache
    /// - Phase 2: 5 layers with 2-tap `GroupedDynamicCausalConv` wrapping Causal SWA-2048 Attn & FFN
    /// - Phase 3: skip slot 0 -> `output_norm` + `selector_hidden` + single-pass `lm_head` + Top-16
    /// - Phase 4: Rank-256 `top_k=16` greedy sequential selector + survival probabilities `S_1..S_k`
    pub fn draft_block<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        x_anchor: u32,
        anchor_emb: &[f32],
        pos: usize,
        max_drafts: usize,
        external_lm_head: Option<ExternalLmHead>,
    ) -> DFlash2Draft {
        let mut out = DFlash2Draft::default();
        self.draft_block_impl(
            pool,
            x_anchor,
            anchor_emb,
            pos,
            max_drafts,
            external_lm_head,
            None,
            Some(&mut out),
            None,
            None,
            0,
            1.0,
            DEFAULT_DFLASH2_TREE_TAU_STOP,
            None,
        );
        out
    }

    /// Run ONE single-job zero-alloc DFlash2 draft block with best-first pairwise tree expansion
    /// over the Rank-256 `top_k = 16` transition lattice (zero heap allocs, `< 15 us` Phase 4).
    /// Emits up to `max_nodes` (`<= 8`, including root `0 = x_anchor`) in strictly topological
    /// (`parents[i] < i`) and strictly non-increasing un-bonused survival (`survivals[0] >= ...`)
    /// order, with exact un-bonused joint probabilities in `raw_survivals[]`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree_block<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        x_anchor: u32,
        anchor_emb: &[f32],
        pos: usize,
        max_nodes: usize,
        tau_stop: f32,
        external_lm_head: Option<ExternalLmHead>,
    ) -> DFlash2TreeDraft {
        self.draft_tree_block_seeded(
            pool,
            x_anchor,
            anchor_emb,
            pos,
            max_nodes,
            tau_stop,
            external_lm_head,
            None,
        )
    }

    /// Variant of [`draft_tree_block`](Self::draft_tree_block) supporting optional CoPyro prefix
    /// slot seeding (`seed_embs`: flat `[s * n_embd]` embeddings replacing `[MASK]` in slots `1..=s`).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree_block_seeded<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        x_anchor: u32,
        anchor_emb: &[f32],
        pos: usize,
        max_nodes: usize,
        tau_stop: f32,
        external_lm_head: Option<ExternalLmHead>,
        seed_embs: Option<&[f32]>,
    ) -> DFlash2TreeDraft {
        let max_nodes = max_nodes.clamp(1, DFLASH2_MAX_TREE);
        let max_drafts = max_nodes.saturating_sub(1);
        let mut out = DFlash2TreeDraft::default();
        out.tokens[0] = x_anchor;
        out.parents[0] = -1;
        out.depth[0] = 0;
        out.survivals[0] = 1.0;
        out.raw_survivals[0] = 1.0;
        out.len = 1;
        if max_drafts == 0 {
            return out;
        }
        let tau = self.tree_tau;
        self.draft_block_impl(
            pool,
            x_anchor,
            anchor_emb,
            pos,
            max_drafts,
            external_lm_head,
            seed_embs,
            None,
            Some(&mut out),
            None,
            max_nodes,
            tau,
            tau_stop,
            None,
        );
        out
    }

    /// Run ONE single-job zero-alloc DFlash2 draft block emitting a rich [`CandidateTree`]
    /// (`<= TREE_DP_MAX_CAND = 32` nodes) for exact Sequoia / OPT-Tree 2D Dynamic Programming.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_candidate_tree<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        x_anchor: u32,
        anchor_emb: &[f32],
        pos: usize,
        max_nodes: usize,
        tau_stop: f32,
        external_lm_head: Option<ExternalLmHead>,
    ) -> CandidateTree {
        self.draft_candidate_tree_seeded(
            pool,
            x_anchor,
            anchor_emb,
            pos,
            max_nodes,
            tau_stop,
            external_lm_head,
            None,
        )
    }

    /// Variant of [`draft_candidate_tree`](Self::draft_candidate_tree) supporting optional CoPyro
    /// prefix slot seeding (`seed_embs`: flat `[s * n_embd]` embeddings replacing `[MASK]` in slots `1..=s`).
    #[allow(clippy::too_many_arguments)]
    pub fn draft_candidate_tree_seeded<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        x_anchor: u32,
        anchor_emb: &[f32],
        pos: usize,
        max_nodes: usize,
        tau_stop: f32,
        external_lm_head: Option<ExternalLmHead>,
        seed_embs: Option<&[f32]>,
    ) -> CandidateTree {
        self.draft_candidate_tree_seeded_with_mode(
            pool,
            x_anchor,
            anchor_emb,
            pos,
            max_nodes,
            tau_stop,
            external_lm_head,
            seed_embs,
            false,
        )
    }

    /// Mode-separated variant of [`Self::draft_candidate_tree_seeded`] using strict or fast `tree_tau`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_candidate_tree_seeded_with_mode<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        x_anchor: u32,
        anchor_emb: &[f32],
        pos: usize,
        max_nodes: usize,
        tau_stop: f32,
        external_lm_head: Option<ExternalLmHead>,
        seed_embs: Option<&[f32]>,
        fast: bool,
    ) -> CandidateTree {
        self.draft_candidate_tree_seeded_with_episodic(
            pool,
            x_anchor,
            anchor_emb,
            pos,
            max_nodes,
            tau_stop,
            external_lm_head,
            seed_embs,
            fast,
            None,
        )
    }

    /// Variant of [`Self::draft_candidate_tree_seeded_with_mode`] applying optional bounded online
    /// episodic logit boosts (`EpisodicDraftMemory`) inside best-first tree expansion.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_candidate_tree_seeded_with_episodic<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        x_anchor: u32,
        anchor_emb: &[f32],
        pos: usize,
        max_nodes: usize,
        tau_stop: f32,
        external_lm_head: Option<ExternalLmHead>,
        seed_embs: Option<&[f32]>,
        fast: bool,
        episodic: Option<(&crate::episodic::EpisodicDraftMemory, &[u32])>,
    ) -> CandidateTree {
        let max_nodes = max_nodes.clamp(1, TREE_DP_MAX_CAND);
        let max_drafts = max_nodes.saturating_sub(1).min(self.cfg.max_draft_tokens());
        let mut out = CandidateTree::root_only(x_anchor);
        if max_drafts == 0 {
            return out;
        }
        let tau = self.tree_tau_for(fast);
        self.draft_block_impl(
            pool,
            x_anchor,
            anchor_emb,
            pos,
            max_drafts,
            external_lm_head,
            seed_embs,
            None,
            None,
            Some(&mut out),
            max_nodes,
            tau,
            tau_stop,
            episodic,
        );
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_block_impl<P: Team + ?Sized>(
        &mut self,
        pool: &P,
        x_anchor: u32,
        anchor_emb: &[f32],
        pos: usize,
        max_drafts: usize,
        external_lm_head: Option<ExternalLmHead>,
        seed_embs: Option<&[f32]>,
        linear_out: Option<&mut DFlash2Draft>,
        tree_out: Option<&mut DFlash2TreeDraft>,
        cand_out: Option<&mut CandidateTree>,
        tree_max_nodes: usize,
        tree_tau: f32,
        tree_tau_stop: f32,
        episodic: Option<(&crate::episodic::EpisodicDraftMemory, &[u32])>,
    ) {
        let n_draft = max_drafts
            .min(self.cfg.max_draft_tokens())
            .min(DFLASH2_MAX_DRAFT);
        if n_draft == 0 {
            return;
        }
        if self.pending_count > DFLASH2_MAX_BLOCK {
            self.flush_pending(pool);
        }
        let n_pend = self.pending_count;
        let pend_start_pos = self.pending_start_pos;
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

        let n_blk = n_draft + 1; // slot 0 = anchor, slots 1..=n_draft = masks
        let (m4, rem) = split_m_pad(n_blk);
        let de = self.cfg.n_embd;
        let q_dim = self.cfg.n_head * self.cfg.head_dim;
        let kv_dim = self.cfg.n_head_kv * self.cfg.head_dim;
        let ff = self.cfg.n_ff;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.rms_eps;
        let rank = self.cfg.selector_rank;
        let top_k = self.cfg.selector_top_k;
        let n_groups = self.cfg.n_conv_groups();
        let conv_d_dim = 4 * n_groups;
        let group_size = self.cfg.conv_group_size;
        let nth = pool.nthreads();
        self.scratch.ensure_threads(nth);

        // Determine active LM head (2-slice Q8_0/Q4_K hot vocab vs zero-copy external full output.weight;
        // automatically falls back to external full output.weight when auto-widened on high-ID sessions).
        let use_vocab_head = self
            .vocab_head
            .as_ref()
            .is_some_and(|vh| !(vh.is_widened_to_full() && external_lm_head.is_some()));
        let (n_rows, n_static, n_dyn, ext_lm) = if use_vocab_head {
            let vh = self.vocab_head.as_ref().unwrap();
            (
                vh.active_rows(),
                vh.static_rows(),
                vh.dyn_rows(),
                ExternalLmHead {
                    ty: QType::Q4K,
                    ptr: std::ptr::null(),
                    k: de,
                    rows: 0,
                },
            )
        } else {
            let ext = external_lm_head
                .expect("DFlash2Vocab::Full requires external repacked output.weight");
            (ext.rows, ext.rows, 0, ext)
        };
        if self.scratch.logits.len() < n_draft * n_rows {
            self.scratch.logits.resize(n_draft * n_rows, 0.0);
        }

        // Fill Phase 1 embeddings on caller thread before launching the single job (~3 us).
        // When CoPyro prefix seeding is active (`seed_embs = Some(...)`), slots `1..=n_seed`
        // receive the copied token embeddings instead of `[MASK]`.
        self.scratch.h[..de].copy_from_slice(&anchor_emb[..de]);
        let n_seed = seed_embs
            .map(|embs| {
                (embs.len() / de)
                    .min(n_blk.saturating_sub(1))
                    .min(COPYRO_MAX_SEED_SLOTS)
            })
            .unwrap_or(0);
        if let Some(embs) = seed_embs {
            for b in 0..n_seed {
                self.scratch.h[(b + 1) * de..(b + 2) * de]
                    .copy_from_slice(&embs[b * de..(b + 1) * de]);
            }
        }
        for b in (1 + n_seed)..n_blk {
            self.scratch.h[b * de..(b + 1) * de].copy_from_slice(&self.mask_emb[..de]);
        }

        let kv_end_after_pend = if n_pend > 0 {
            pend_start_pos + n_pend
        } else {
            self.kv.logical_len
        };
        let kv_valid_start = {
            let min_v = kv_end_after_pend.saturating_sub(self.kv.cap);
            self.kv.valid_start.max(min_v).min(kv_end_after_pend)
        };

        {
            let cfg = &self.cfg;
            let fc = &self.fc;
            let enc_norm = &self.enc_output_norm;
            let layers = &self.layers;
            let output_norm = &self.output_norm;
            let selector_hidden = &self.selector_hidden;
            let vocab_head = if use_vocab_head {
                self.vocab_head.as_ref()
            } else {
                None
            };
            #[cfg(feature = "npu-prefill")]
            let npu = self.npu.as_ref().filter(|e| e.is_active());
            #[cfg(feature = "npu-prefill")]
            let npu_step_ok = std::sync::atomic::AtomicBool::new(false);
            #[cfg(feature = "npu-prefill")]
            let npu_live = std::sync::atomic::AtomicBool::new(npu.is_some());
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let apple_ok = std::sync::atomic::AtomicBool::new(false);
            let pred_raw = self.draft_gguf.tensor_data(&self.pred_ti);
            let succ_raw = self.draft_gguf.tensor_data(&self.succ_ti);
            let pred_ty = self.pred_ti.ty;
            let succ_ty = self.succ_ti.ty;
            let pred_rb = self.pred_row_bytes;
            let succ_rb = self.succ_row_bytes;

            let kv_k_ptr = self.kv.k.as_u16_mut_ptr() as usize;
            let kv_vt_ptr = self.kv.vt.as_u16_mut_ptr() as usize;
            let kv_cap = self.kv.cap;
            let kv_v_stride = self.kv.v_stride;

            let h_ptr = self.scratch.h.as_mut_ptr() as usize;
            let norm_ptr = self.scratch.norm.as_mut_ptr() as usize;
            let conv_d_ptr = self.scratch.conv_d.as_mut_ptr() as usize;
            let x_tilde_ptr = self.scratch.x_tilde.as_mut_ptr() as usize;
            let q_ptr = self.scratch.q.as_mut_ptr() as usize;
            let k_blk_ptr = self.scratch.k_blk.as_mut_ptr() as usize;
            let v_blk_ptr = self.scratch.v_blk.as_mut_ptr() as usize;
            let attn_out_ptr = self.scratch.attn_out.as_mut_ptr() as usize;
            let proj_out_ptr = self.scratch.proj_out.as_mut_ptr() as usize;
            let gate_ptr = self.scratch.gate.as_mut_ptr() as usize;
            let up_ptr = self.scratch.up.as_mut_ptr() as usize;
            let swiglu_ptr = self.scratch.swiglu.as_mut_ptr() as usize;
            let u_norm_ptr = self.scratch.u_norm.as_mut_ptr() as usize;
            let sel_g_ptr = self.scratch.sel_g.as_mut_ptr() as usize;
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
            let topk_part_ptr = self.scratch.topk_partials.as_mut_ptr() as usize;
            let topk_glob_ptr = self.scratch.topk_global.as_mut_ptr() as usize;
            let topk_cnt_ptr = self.scratch.topk_counts.as_mut_ptr() as usize;
            let cond_ptr = self.scratch.cond_f32.as_mut_ptr() as usize;
            let linear_out_ptr = linear_out.map_or(0usize, |p| (p as *mut DFlash2Draft) as usize);
            let tree_out_ptr = tree_out.map_or(0usize, |p| (p as *mut DFlash2TreeDraft) as usize);
            let cand_out_ptr = cand_out.map_or(0usize, |p| (p as *mut CandidateTree) as usize);
            let ext_lm_ptr = ext_lm.ptr as usize;
            let ext_lm_ty = ext_lm.ty;
            let ext_lm_k = ext_lm.k;
            let ext_lm_rows = ext_lm.rows;

            pool.run_job(&|ctx: &mut Ctx| {
                let tid = ctx.tid;

                // Phase 0: inline lazy KV ring injection (1..=8 pending tokens)
                if n_pend > 0 {
                    unsafe {
                        inject_dflash2_chunk_in_job(
                            ctx,
                            nth,
                            cfg,
                            fc,
                            enc_norm,
                            layers,
                            kv_k_ptr as *mut u16,
                            kv_vt_ptr as *mut u16,
                            kv_cap,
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

                // Phase 1: NeoX RoPE cache for block positions `pos..pos+n_blk`
                let mut b = tid;
                while b < n_blk {
                    unsafe {
                        let rc =
                            std::slice::from_raw_parts_mut((rope_ptr as *mut f32).add(b * hd), hd);
                        rope_neox_cache_init(pos + b, hd, cfg.rope_freq_base, cfg.n_ctx_train, rc);
                    }
                    b += nth;
                }
                ctx.barrier();

                // Phase 2: 5 DFlash2 layers (GroupedDynamicCausalConv + Causal SWA-2048 Attn + FFN)
                for (l, layer) in layers.iter().enumerate() {
                    // 2a+2b. Pre-attention RMSNorm -> norm[0..n_blk], fused with L1-hot row-wise
                    // activation quantization into `act1` when `m4 == 0` (eliminates 1 barrier/layer).
                    let attn_conv_act = layer.attn_conv_proj.act_type();
                    let fuse_2ab = m4 == 0;
                    let mut b = tid;
                    while b < n_blk {
                        unsafe {
                            let h_row =
                                std::slice::from_raw_parts((h_ptr as *const f32).add(b * de), de);
                            let n_row = std::slice::from_raw_parts_mut(
                                (norm_ptr as *mut f32).add(b * de),
                                de,
                            );
                            rms_norm_mul_slice(h_row, &layer.attn_norm, n_row, eps);
                            if fuse_2ab {
                                if let Some(act) = attn_conv_act {
                                    let act_rb = act.bytes(de);
                                    kernels_sys::quantize_row_raw(
                                        act,
                                        n_row.as_ptr(),
                                        (act1_ptr as *mut u8).add(b * act_rb),
                                        de,
                                    );
                                }
                            }
                        }
                        b += nth;
                    }
                    ctx.barrier();

                    // 2b. Attn GroupedDynamicCausalConv projection: D = attn_conv_proj @ norm
                    if !fuse_2ab {
                        unsafe {
                            quantize_input_in_job(
                                tid,
                                nth,
                                attn_conv_act,
                                norm_ptr as *const f32,
                                de,
                                m4,
                                rem,
                                act4_ptr as *mut u8,
                                act1_ptr as *mut u8,
                            );
                        }
                        ctx.barrier();
                    }
                    unsafe {
                        matmul_dspark_in_job(
                            tid,
                            nth,
                            &layer.attn_conv_proj,
                            norm_ptr as *const f32,
                            act4_ptr as *const u8,
                            act1_ptr as *const u8,
                            conv_d_ptr as *mut f32,
                            conv_d_dim,
                            0,
                            n_blk,
                            m4,
                            rem,
                        );
                    }
                    ctx.barrier();

                    // 2c+2d. Pre-conv (side=0): x_tilde = conv_pre(norm, D, attn_conv_base), fused
                    // with L1-hot Q/K/V row quantization when `m4 == 0`:
                    // - uniform (`qkv_same`): quantizes once into `act1` (-1 barrier/layer)
                    // - mixed-precision (`Q` in Q4_K, `K/V` in Q8_0): dual-quantizes `xt_row` in L1
                    //   into `act1` (`q_act`) + unused `act4` (`k_act`) so Q/K/V run back-to-back
                    //   with ZERO intermediate barriers (-3 barriers/layer = -15 barriers/draft)!
                    let q_act = layer.attn_q.act_type();
                    let k_act = layer.attn_k.act_type();
                    let kv_same = k_act == layer.attn_v.act_type();
                    let qkv_same = q_act == k_act && kv_same;
                    #[cfg(feature = "npu-prefill")]
                    let try_npu_qkv = npu_live.load(std::sync::atomic::Ordering::Acquire);
                    #[cfg(not(feature = "npu-prefill"))]
                    let try_npu_qkv = false;
                    let fuse_2cd_uniform = !try_npu_qkv && m4 == 0 && qkv_same;
                    let fuse_2cd_mixed = !try_npu_qkv && m4 == 0 && !qkv_same && kv_same;
                    let mut b = tid;
                    while b < n_blk {
                        unsafe {
                            let xt_row = std::slice::from_raw_parts_mut(
                                (x_tilde_ptr as *mut f32).add(b * de),
                                de,
                            );
                            apply_grouped_dynamic_causal_conv_pre(
                                std::slice::from_raw_parts(norm_ptr as *const f32, n_blk * de),
                                std::slice::from_raw_parts(
                                    conv_d_ptr as *const f32,
                                    n_blk * conv_d_dim,
                                ),
                                &layer.attn_conv_base,
                                xt_row,
                                b,
                                de,
                                group_size,
                            );
                            if fuse_2cd_uniform || fuse_2cd_mixed {
                                if let Some(act) = q_act {
                                    let act_rb = act.bytes(de);
                                    kernels_sys::quantize_row_raw(
                                        act,
                                        xt_row.as_ptr(),
                                        (act1_ptr as *mut u8).add(b * act_rb),
                                        de,
                                    );
                                }
                                if fuse_2cd_mixed {
                                    if let Some(act) = k_act {
                                        let act_rb = act.bytes(de);
                                        kernels_sys::quantize_row_raw(
                                            act,
                                            xt_row.as_ptr(),
                                            (act4_ptr as *mut u8).add(b * act_rb),
                                            de,
                                        );
                                    }
                                }
                            }
                        }
                        b += nth;
                    }
                    ctx.barrier();

                    // 2d. Fused Q, K, V projections on x_tilde (HMX or CPU)
                    #[cfg(feature = "npu-prefill")]
                    let qkv_npu_done = if try_npu_qkv {
                        if tid == 0 {
                            let ok = unsafe {
                                npu.unwrap()
                                    .run_qkv(
                                        l,
                                        std::slice::from_raw_parts(
                                            x_tilde_ptr as *const f32,
                                            n_blk * de,
                                        ),
                                        n_blk,
                                        std::slice::from_raw_parts_mut(
                                            q_ptr as *mut f32,
                                            n_blk * q_dim,
                                        ),
                                        std::slice::from_raw_parts_mut(
                                            k_blk_ptr as *mut f32,
                                            n_blk * kv_dim,
                                        ),
                                        std::slice::from_raw_parts_mut(
                                            v_blk_ptr as *mut f32,
                                            n_blk * kv_dim,
                                        ),
                                    )
                                    .is_ok()
                            };
                            npu_step_ok.store(ok, std::sync::atomic::Ordering::Release);
                            npu_live.store(
                                npu.unwrap().is_active(),
                                std::sync::atomic::Ordering::Release,
                            );
                        }
                        ctx.barrier();
                        npu_step_ok.load(std::sync::atomic::Ordering::Acquire)
                    } else {
                        false
                    };
                    #[cfg(not(feature = "npu-prefill"))]
                    let qkv_npu_done = false;

                    if !qkv_npu_done && qkv_same {
                        if !fuse_2cd_uniform {
                            unsafe {
                                quantize_input_in_job(
                                    tid,
                                    nth,
                                    q_act,
                                    x_tilde_ptr as *const f32,
                                    de,
                                    m4,
                                    rem,
                                    act4_ptr as *mut u8,
                                    act1_ptr as *mut u8,
                                );
                            }
                            ctx.barrier();
                        }
                        unsafe {
                            matmul_dspark_in_job(
                                tid,
                                nth,
                                &layer.attn_q,
                                x_tilde_ptr as *const f32,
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
                                x_tilde_ptr as *const f32,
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
                                x_tilde_ptr as *const f32,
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
                    } else if !qkv_npu_done && fuse_2cd_mixed {
                        // Both `q_act` (`act1`) and `k_act` (`act4`) were quantized L1-hot in 2c:
                        // run Q, K, V back-to-back with ZERO intermediate barriers!
                        unsafe {
                            matmul_dspark_in_job(
                                tid,
                                nth,
                                &layer.attn_q,
                                x_tilde_ptr as *const f32,
                                act4_ptr as *const u8,
                                act1_ptr as *const u8,
                                q_ptr as *mut f32,
                                q_dim,
                                0,
                                n_blk,
                                0,
                                rem,
                            );
                            matmul_dspark_in_job(
                                tid,
                                nth,
                                &layer.attn_k,
                                x_tilde_ptr as *const f32,
                                act4_ptr as *const u8,
                                act4_ptr as *const u8,
                                k_blk_ptr as *mut f32,
                                kv_dim,
                                0,
                                n_blk,
                                0,
                                rem,
                            );
                            matmul_dspark_in_job(
                                tid,
                                nth,
                                &layer.attn_v,
                                x_tilde_ptr as *const f32,
                                act4_ptr as *const u8,
                                act4_ptr as *const u8,
                                v_blk_ptr as *mut f32,
                                kv_dim,
                                0,
                                n_blk,
                                0,
                                rem,
                            );
                        }
                        ctx.barrier();
                    } else if !qkv_npu_done && kv_same {
                        // Mixed-precision common case (`Q` in Q4_K, `K/V` both in Q8_0):
                        // quantize once for Q, then quantize once for K+V together (-2 barriers/layer).
                        unsafe {
                            quantize_input_in_job(
                                tid,
                                nth,
                                q_act,
                                x_tilde_ptr as *const f32,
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
                                x_tilde_ptr as *const f32,
                                act4_ptr as *const u8,
                                act1_ptr as *const u8,
                                q_ptr as *mut f32,
                                q_dim,
                                0,
                                n_blk,
                                m4,
                                rem,
                            );
                        }
                        ctx.barrier();
                        unsafe {
                            quantize_input_in_job(
                                tid,
                                nth,
                                layer.attn_k.act_type(),
                                x_tilde_ptr as *const f32,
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
                                &layer.attn_k,
                                x_tilde_ptr as *const f32,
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
                                x_tilde_ptr as *const f32,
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
                    } else if !qkv_npu_done {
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
                                    x_tilde_ptr as *const f32,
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
                                    x_tilde_ptr as *const f32,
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

                    // 2e. QK-norm + NeoX RoPE
                    let total_qk = n_blk * (cfg.n_head + cfg.n_head_kv);
                    let mut idx = tid;
                    while idx < total_qk {
                        let b = idx / (cfg.n_head + cfg.n_head_kv);
                        let rem_h = idx % (cfg.n_head + cfg.n_head_kv);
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
                                draft_norm_rope(
                                    qh,
                                    layer.attn_q_norm.as_deref(),
                                    eps,
                                    rc,
                                    cfg.rope_neox,
                                );
                            } else {
                                let kvh = rem_h - cfg.n_head;
                                let kh = std::slice::from_raw_parts_mut(
                                    (k_blk_ptr as *mut f32).add(b * kv_dim + kvh * hd),
                                    hd,
                                );
                                draft_norm_rope(
                                    kh,
                                    layer.attn_k_norm.as_deref(),
                                    eps,
                                    rc,
                                    cfg.rope_neox,
                                );
                            }
                        }
                        idx += nth;
                    }
                    ctx.barrier();

                    // 2f. Causal SWA-2048 / Full Ring Attention
                    unsafe {
                        let ts = &mut *(attn_scratch_ptr as *mut AttnThreadScratch).add(tid);
                        causal_swa_ring_attention_in_job(
                            tid,
                            nth,
                            cfg.n_head,
                            cfg.n_head_kv,
                            hd,
                            cfg.causal,
                            kv_k_ptr as *const u16,
                            kv_vt_ptr as *const u16,
                            kv_cap,
                            kv_v_stride,
                            l,
                            kv_valid_start,
                            kv_end_after_pend,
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

                    // 2g. Attention output projection -> proj_out
                    #[cfg(feature = "npu-prefill")]
                    let attn_out_npu_done = if npu_live.load(std::sync::atomic::Ordering::Acquire) {
                        if tid == 0 {
                            let ok = unsafe {
                                npu.unwrap()
                                    .run_attn_out(
                                        l,
                                        std::slice::from_raw_parts(
                                            attn_out_ptr as *const f32,
                                            n_blk * q_dim,
                                        ),
                                        n_blk,
                                        std::slice::from_raw_parts_mut(
                                            proj_out_ptr as *mut f32,
                                            n_blk * de,
                                        ),
                                    )
                                    .is_ok()
                            };
                            npu_step_ok.store(ok, std::sync::atomic::Ordering::Release);
                            npu_live.store(
                                npu.unwrap().is_active(),
                                std::sync::atomic::Ordering::Release,
                            );
                        }
                        ctx.barrier();
                        npu_step_ok.load(std::sync::atomic::Ordering::Acquire)
                    } else {
                        false
                    };
                    #[cfg(not(feature = "npu-prefill"))]
                    let attn_out_npu_done = false;
                    if !attn_out_npu_done {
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
                    }

                    // 2h+2i. Fused Post-conv (side=1, reusing D!) + Residual Add + Pre-FFN RMSNorm
                    // + L1-hot FFN conv_proj quantization when `m4 == 0` (-1 barrier/layer).
                    let ffn_conv_act = layer.ffn_conv_proj.act_type();
                    let fuse_2hi = m4 == 0;
                    let mut b = tid;
                    while b < n_blk {
                        unsafe {
                            let h_row =
                                std::slice::from_raw_parts_mut((h_ptr as *mut f32).add(b * de), de);
                            apply_grouped_dynamic_causal_conv_post_add(
                                std::slice::from_raw_parts(proj_out_ptr as *const f32, n_blk * de),
                                std::slice::from_raw_parts(
                                    conv_d_ptr as *const f32,
                                    n_blk * conv_d_dim,
                                ),
                                &layer.attn_conv_base,
                                h_row,
                                b,
                                de,
                                group_size,
                            );
                            let n_row = std::slice::from_raw_parts_mut(
                                (norm_ptr as *mut f32).add(b * de),
                                de,
                            );
                            rms_norm_mul_slice(h_row, &layer.ffn_norm, n_row, eps);
                            if fuse_2hi {
                                if let Some(act) = ffn_conv_act {
                                    let act_rb = act.bytes(de);
                                    kernels_sys::quantize_row_raw(
                                        act,
                                        n_row.as_ptr(),
                                        (act1_ptr as *mut u8).add(b * act_rb),
                                        de,
                                    );
                                }
                            }
                        }
                        b += nth;
                    }
                    ctx.barrier();

                    // 2i. FFN GroupedDynamicCausalConv projection: D = ffn_conv_proj @ norm
                    if !fuse_2hi {
                        unsafe {
                            quantize_input_in_job(
                                tid,
                                nth,
                                ffn_conv_act,
                                norm_ptr as *const f32,
                                de,
                                m4,
                                rem,
                                act4_ptr as *mut u8,
                                act1_ptr as *mut u8,
                            );
                        }
                        ctx.barrier();
                    }
                    unsafe {
                        matmul_dspark_in_job(
                            tid,
                            nth,
                            &layer.ffn_conv_proj,
                            norm_ptr as *const f32,
                            act4_ptr as *const u8,
                            act1_ptr as *const u8,
                            conv_d_ptr as *mut f32,
                            conv_d_dim,
                            0,
                            n_blk,
                            m4,
                            rem,
                        );
                    }
                    ctx.barrier();

                    // 2j+2k. FFN Pre-conv (side=0) -> x_tilde, fused with L1-hot Gate/Up row
                    // quantization when `m4 == 0 && gu_same` (-1 barrier/layer).
                    let g_act = layer.ffn_gate.act_type();
                    let gu_same = g_act == layer.ffn_up.act_type();
                    #[cfg(feature = "npu-prefill")]
                    let try_npu_ffn = npu_live.load(std::sync::atomic::Ordering::Acquire);
                    #[cfg(not(feature = "npu-prefill"))]
                    let try_npu_ffn = false;
                    let fuse_2jk = !try_npu_ffn && m4 == 0 && gu_same;
                    let mut b = tid;
                    while b < n_blk {
                        unsafe {
                            let xt_row = std::slice::from_raw_parts_mut(
                                (x_tilde_ptr as *mut f32).add(b * de),
                                de,
                            );
                            apply_grouped_dynamic_causal_conv_pre(
                                std::slice::from_raw_parts(norm_ptr as *const f32, n_blk * de),
                                std::slice::from_raw_parts(
                                    conv_d_ptr as *const f32,
                                    n_blk * conv_d_dim,
                                ),
                                &layer.ffn_conv_base,
                                xt_row,
                                b,
                                de,
                                group_size,
                            );
                            if fuse_2jk {
                                if let Some(act) = g_act {
                                    let act_rb = act.bytes(de);
                                    kernels_sys::quantize_row_raw(
                                        act,
                                        xt_row.as_ptr(),
                                        (act1_ptr as *mut u8).add(b * act_rb),
                                        de,
                                    );
                                }
                            }
                        }
                        b += nth;
                    }
                    ctx.barrier();

                    // 2k+2l. Fused Gate + Up + SwiGLU + Down on x_tilde (HMX single-ioctl or CPU)
                    #[cfg(feature = "npu-prefill")]
                    let ffn_npu_done = if try_npu_ffn {
                        if tid == 0 {
                            let ok = unsafe {
                                npu.unwrap()
                                    .run_ffn(
                                        l,
                                        std::slice::from_raw_parts(
                                            x_tilde_ptr as *const f32,
                                            n_blk * de,
                                        ),
                                        n_blk,
                                        std::slice::from_raw_parts_mut(
                                            proj_out_ptr as *mut f32,
                                            n_blk * de,
                                        ),
                                    )
                                    .is_ok()
                            };
                            npu_step_ok.store(ok, std::sync::atomic::Ordering::Release);
                            npu_live.store(
                                npu.unwrap().is_active(),
                                std::sync::atomic::Ordering::Release,
                            );
                        }
                        ctx.barrier();
                        npu_step_ok.load(std::sync::atomic::Ordering::Acquire)
                    } else {
                        false
                    };
                    #[cfg(not(feature = "npu-prefill"))]
                    let ffn_npu_done = false;

                    // All workers take the same barrier even if prediction fails.
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    let ffn_npu_done = if let Some(slot) = layer
                        .apple_ffn
                        .as_ref()
                        .filter(|_| !ffn_npu_done && n_blk == 8)
                    {
                        use std::sync::atomic::Ordering;
                        if tid == 0 {
                            let mut model = slot.lock().unwrap();
                            let ok = model.as_mut().is_some_and(|r| {
                                // SAFETY: the preceding barrier completed x_tilde. Only
                                // worker zero writes proj_out until the barrier below.
                                let (x, y) = unsafe {
                                    (
                                        std::slice::from_raw_parts(
                                            x_tilde_ptr as *const f32,
                                            n_blk * de,
                                        ),
                                        std::slice::from_raw_parts_mut(
                                            proj_out_ptr as *mut f32,
                                            n_blk * de,
                                        ),
                                    )
                                };
                                r.run(x, y).is_ok()
                            });
                            if !ok && model.take().is_some() {
                                eprintln!("DFlash2: ANE prediction failed, disabling layer {l}");
                            }
                            apple_ok.store(ok, Ordering::Release);
                        }
                        ctx.barrier();
                        apple_ok.load(Ordering::Acquire)
                    } else {
                        ffn_npu_done
                    };

                    if !ffn_npu_done {
                        let (g_range, u_range) = if gu_same {
                            if !fuse_2jk {
                                unsafe {
                                    quantize_input_in_job(
                                        tid,
                                        nth,
                                        g_act,
                                        x_tilde_ptr as *const f32,
                                        de,
                                        m4,
                                        rem,
                                        act4_ptr as *mut u8,
                                        act1_ptr as *mut u8,
                                    );
                                }
                                ctx.barrier();
                            }
                            unsafe {
                                let gr = matmul_dspark_in_job(
                                    tid,
                                    nth,
                                    &layer.ffn_gate,
                                    x_tilde_ptr as *const f32,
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
                                    x_tilde_ptr as *const f32,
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
                                    x_tilde_ptr as *const f32,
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
                                    x_tilde_ptr as *const f32,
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
                                    x_tilde_ptr as *const f32,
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
                                    x_tilde_ptr as *const f32,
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
                            let (r0, r1) = g_range;
                            if r1 > r0 {
                                for b in 0..n_blk {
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

                        // 2l. FFN Down projection -> proj_out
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
                        unsafe {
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
                            );
                        }
                        ctx.barrier();
                    } // !ffn_npu_done

                    // 2m. FFN Post-conv (side=1, reusing D!) + Residual Add (`h += y_tilde`)
                    let mut b = tid;
                    while b < n_blk {
                        unsafe {
                            let h_row =
                                std::slice::from_raw_parts_mut((h_ptr as *mut f32).add(b * de), de);
                            apply_grouped_dynamic_causal_conv_post_add(
                                std::slice::from_raw_parts(proj_out_ptr as *const f32, n_blk * de),
                                std::slice::from_raw_parts(
                                    conv_d_ptr as *const f32,
                                    n_blk * conv_d_dim,
                                ),
                                &layer.ffn_conv_base,
                                h_row,
                                b,
                                de,
                                group_size,
                            );
                        }
                        b += nth;
                    }
                    ctx.barrier();
                }

                // Phase 3: Skip slot 0 completely! Fuse output_norm + dual L1-hot selector/lm_head
                // quantization on draft slots `s = 0..n_draft` (block slots `b = s + 1`):
                // - `act1` always receives `lm_act` (ready immediately for `lm_head`)
                // - when `sel_act != lm_act`, `act4` (unused at `m4 = 0`) receives `sel_act` L1-hot,
                //   eliminating 2 barriers + 1 full DRAM read of `u_norm`!
                let lm_act = if let Some(vh) = vocab_head {
                    Some(vh.qtype.act())
                } else {
                    Some(ext_lm.ty.act())
                };
                let sel_act = selector_hidden.act_type();
                let mut s = tid;
                while s < n_draft {
                    unsafe {
                        let h_row =
                            std::slice::from_raw_parts((h_ptr as *const f32).add((s + 1) * de), de);
                        let u_row = std::slice::from_raw_parts_mut(
                            (u_norm_ptr as *mut f32).add(s * de),
                            de,
                        );
                        rms_norm_mul_slice(h_row, output_norm, u_row, eps);
                        if let Some(act) = lm_act {
                            let act_rb = act.bytes(de);
                            kernels_sys::quantize_row_raw(
                                act,
                                u_row.as_ptr(),
                                (act1_ptr as *mut u8).add(s * act_rb),
                                de,
                            );
                        }
                        if sel_act != lm_act {
                            if let Some(act) = sel_act {
                                let act_rb = act.bytes(de);
                                kernels_sys::quantize_row_raw(
                                    act,
                                    u_row.as_ptr(),
                                    (act4_ptr as *mut u8).add(s * act_rb),
                                    de,
                                );
                            }
                        }
                    }
                    s += nth;
                }
                ctx.barrier();

                // Single-pass `m4 = 0, rem = n_draft` (`<= 7`) hits `gemv_lanes_raw`, reading
                // `lm_head` and `selector_hidden` weights ONCE from DRAM across all 7 slots with
                // ZERO intermediate barriers even when `sel_act != lm_act`!
                let sel_act_ptr = if sel_act == lm_act {
                    act1_ptr as *const u8
                } else {
                    act4_ptr as *const u8
                };
                unsafe {
                    matmul_dspark_in_job(
                        tid,
                        nth,
                        selector_hidden,
                        u_norm_ptr as *const f32,
                        act4_ptr as *const u8,
                        sel_act_ptr,
                        sel_g_ptr as *mut f32,
                        rank,
                        0,
                        n_draft,
                        0,
                        n_draft,
                    );
                }

                let (s0, s1, d0, d1) = if let Some(vh) = vocab_head {
                    let (sr0, sr1) = if vh.is_q2k {
                        unsafe {
                            matmul_q2k_q8k_in_job(
                                tid,
                                nth,
                                vh.static_w.as_ptr(),
                                de,
                                n_static,
                                act1_ptr as *const u8,
                                logits_ptr as *mut f32,
                                n_rows,
                                0,
                                n_draft,
                            )
                        }
                    } else {
                        unsafe {
                            matmul_packed_in_job(
                                tid,
                                nth,
                                vh.qtype,
                                vh.static_w.as_ptr(),
                                de,
                                n_static,
                                act4_ptr as *const u8,
                                act1_ptr as *const u8,
                                logits_ptr as *mut f32,
                                n_rows,
                                0,
                                0,
                                n_draft,
                            )
                        }
                    };
                    let (dr0, dr1) = if n_dyn > 0 {
                        if vh.is_q2k {
                            unsafe {
                                matmul_q2k_q8k_in_job(
                                    tid,
                                    nth,
                                    vh.dyn_w.as_ptr(),
                                    de,
                                    n_dyn,
                                    act1_ptr as *const u8,
                                    logits_ptr as *mut f32,
                                    n_rows,
                                    n_static,
                                    n_draft,
                                )
                            }
                        } else {
                            unsafe {
                                matmul_packed_in_job(
                                    tid,
                                    nth,
                                    vh.qtype,
                                    vh.dyn_w.as_ptr(),
                                    de,
                                    n_dyn,
                                    act4_ptr as *const u8,
                                    act1_ptr as *const u8,
                                    logits_ptr as *mut f32,
                                    n_rows,
                                    n_static,
                                    0,
                                    n_draft,
                                )
                            }
                        }
                    } else {
                        (0, 0)
                    };
                    (sr0, sr1, n_static + dr0, n_static + dr1)
                } else {
                    let (r0, r1) = unsafe {
                        matmul_packed_in_job(
                            tid,
                            nth,
                            ext_lm_ty,
                            ext_lm_ptr as *const u8,
                            ext_lm_k,
                            ext_lm_rows,
                            act4_ptr as *const u8,
                            act1_ptr as *const u8,
                            logits_ptr as *mut f32,
                            n_rows,
                            0,
                            0,
                            n_draft,
                        )
                    };
                    (r0, r1, 0, 0)
                };

                // Parallel L1/L2-hot Top-K (`top_k = 16`) extraction across threads
                for slot in 0..n_draft {
                    let dst_off = (tid * DFLASH2_MAX_DRAFT + slot) * DFLASH2_MAX_TOPK;
                    unsafe {
                        let dst = std::slice::from_raw_parts_mut(
                            (topk_part_ptr as *mut (u32, f32)).add(dst_off),
                            top_k,
                        );
                        let row = std::slice::from_raw_parts(
                            (logits_ptr as *const f32).add(slot * n_rows),
                            n_rows,
                        );
                        extract_topk_two_ranges(row, s0..s1, d0..d1, dst);
                    }
                }
                ctx.barrier();

                // Parallel merge across slots `0..n_draft` (1 thread per slot!)
                let mut slot = tid;
                while slot < n_draft {
                    unsafe {
                        let g_dst = std::slice::from_raw_parts_mut(
                            (topk_glob_ptr as *mut (u32, f32)).add(slot * DFLASH2_MAX_TOPK),
                            top_k,
                        );
                        let cnt = merge_topk_partials(
                            topk_part_ptr as *const (u32, f32),
                            nth,
                            slot,
                            top_k,
                            g_dst,
                        );
                        *(topk_cnt_ptr as *mut usize).add(slot) = cnt;
                    }
                    slot += nth;
                }
                ctx.barrier();

                // Phase 4: Thread 0 runs Rank-256 `top_k=16` greedy sequential selector!
                if tid == 0 {
                    unsafe {
                        let g_all =
                            std::slice::from_raw_parts(sel_g_ptr as *const f32, n_draft * rank);
                        let cond = std::slice::from_raw_parts_mut(cond_ptr as *mut f32, rank);
                        let mut cand_toks = [[0u32; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT];
                        let mut cand_unary =
                            [[f32::NEG_INFINITY; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT];
                        let mut cand_lens = [0usize; DFLASH2_MAX_DRAFT];
                        for s_idx in 0..n_draft {
                            let raw_cnt = *(topk_cnt_ptr as *const usize).add(s_idx);
                            let g_slice = std::slice::from_raw_parts(
                                (topk_glob_ptr as *const (u32, f32)).add(s_idx * DFLASH2_MAX_TOPK),
                                raw_cnt,
                            );
                            let mut n_u = 0usize;
                            for &(row_id, val) in g_slice {
                                let tok = match vocab_head {
                                    Some(vh) => vh.row_to_token(row_id as usize),
                                    None => row_id,
                                };
                                // Deduplicate padded/dynamic alias rows if any.
                                if cand_toks[s_idx][..n_u].contains(&tok) {
                                    continue;
                                }
                                cand_toks[s_idx][n_u] = tok;
                                cand_unary[s_idx][n_u] = val;
                                n_u += 1;
                                if n_u >= top_k {
                                    break;
                                }
                            }
                            cand_lens[s_idx] = n_u;
                        }
                        let mut read_pred = |tok: u32, dst: &mut [f32]| {
                            read_selector_row_f32(pred_raw, pred_ty, pred_rb, rank, tok, dst);
                        };
                        let mut read_succ = |tok: u32, dst: &mut [f32]| {
                            read_selector_row_f32(succ_raw, succ_ty, succ_rb, rank, tok, dst);
                        };
                        if cand_out_ptr != 0 {
                            let cand = dflash2_select_candidate_tree(
                                x_anchor,
                                tree_max_nodes,
                                n_draft,
                                rank,
                                &cand_toks,
                                &cand_unary,
                                &cand_lens,
                                g_all,
                                cond,
                                tree_tau,
                                tree_tau_stop,
                                &mut read_pred,
                                &mut read_succ,
                                episodic,
                            );
                            *(cand_out_ptr as *mut CandidateTree) = cand;
                        } else if tree_out_ptr != 0 {
                            let tree = dflash2_select_tree(
                                x_anchor,
                                tree_max_nodes,
                                n_draft,
                                rank,
                                &cand_toks,
                                &cand_unary,
                                &cand_lens,
                                g_all,
                                cond,
                                tree_tau,
                                tree_tau_stop,
                                &mut read_pred,
                                &mut read_succ,
                            );
                            *(tree_out_ptr as *mut DFlash2TreeDraft) = tree;
                        } else if linear_out_ptr != 0 {
                            let draft = dflash2_select_greedy(
                                x_anchor,
                                n_draft,
                                rank,
                                &cand_toks,
                                &cand_unary,
                                &cand_lens,
                                g_all,
                                cond,
                                &mut read_pred,
                                &mut read_succ,
                            );
                            *(linear_out_ptr as *mut DFlash2Draft) = draft;
                        }
                    }
                }
            });
        }

        if n_pend > 0 {
            self.kv.logical_len = kv_end_after_pend;
            self.kv.valid_start = kv_valid_start;
            self.pending_count = 0;
            self.pending_taps.clear();
        }
    }
}

/// 2-tap `GroupedDynamicCausalConv` Pre-Conv (`side = 0`):
/// `W_0[b, tap, c] = base[tap * de + c] + D[b, 0, tap, c / group_size]`
/// `x_tilde[b, c] = W_0[b, 0, c] * x_in[b, c] + (b >= 1 ? W_0[b, 1, c] * x_in[b - 1, c] : 0)`
#[inline]
#[expect(clippy::needless_range_loop)]
fn apply_grouped_dynamic_causal_conv_pre(
    x_in_all: &[f32],
    d_all: &[f32],
    base: &[f32],
    x_tilde_row: &mut [f32],
    b: usize,
    de: usize,
    group_size: usize,
) {
    let n_groups = de / group_size;
    let d_base = b * 4 * n_groups;
    let d0 = &d_all[d_base..d_base + n_groups];
    let d1 = &d_all[d_base + n_groups..d_base + 2 * n_groups];
    let b0 = &base[0..de];
    let b1 = &base[de..2 * de];
    let x_cur = &x_in_all[b * de..(b + 1) * de];
    if b == 0 {
        for g in 0..n_groups {
            let dg0 = d0[g];
            let c0 = g * group_size;
            for j in 0..group_size {
                let c = c0 + j;
                x_tilde_row[c] = (b0[c] + dg0) * x_cur[c];
            }
        }
    } else {
        let x_prev = &x_in_all[(b - 1) * de..b * de];
        for g in 0..n_groups {
            let dg0 = d0[g];
            let dg1 = d1[g];
            let c0 = g * group_size;
            for j in 0..group_size {
                let c = c0 + j;
                x_tilde_row[c] = (b0[c] + dg0) * x_cur[c] + (b1[c] + dg1) * x_prev[c];
            }
        }
    }
}

/// 2-tap `GroupedDynamicCausalConv` Post-Conv (`side = 1`, reusing `D`) fused with residual add:
/// `W_1[b, tap, c] = base[(2 + tap) * de + c] + D[b, 1, tap, c / group_size]`
/// `h[b, c] += W_1[b, 0, c] * y_sub[b, c] + (b >= 1 ? W_1[b, 1, c] * y_sub[b - 1, c] : 0)`
#[inline]
#[expect(clippy::needless_range_loop)]
fn apply_grouped_dynamic_causal_conv_post_add(
    y_sub_all: &[f32],
    d_all: &[f32],
    base: &[f32],
    h_row: &mut [f32],
    b: usize,
    de: usize,
    group_size: usize,
) {
    let n_groups = de / group_size;
    let d_base = b * 4 * n_groups;
    let d0 = &d_all[d_base + 2 * n_groups..d_base + 3 * n_groups];
    let d1 = &d_all[d_base + 3 * n_groups..d_base + 4 * n_groups];
    let b0 = &base[2 * de..3 * de];
    let b1 = &base[3 * de..4 * de];
    let y_cur = &y_sub_all[b * de..(b + 1) * de];
    if b == 0 {
        for g in 0..n_groups {
            let dg0 = d0[g];
            let c0 = g * group_size;
            for j in 0..group_size {
                let c = c0 + j;
                h_row[c] += (b0[c] + dg0) * y_cur[c];
            }
        }
    } else {
        let y_prev = &y_sub_all[(b - 1) * de..b * de];
        for g in 0..n_groups {
            let dg0 = d0[g];
            let dg1 = d1[g];
            let c0 = g * group_size;
            for j in 0..group_size {
                let c = c0 + j;
                h_row[c] += (b0[c] + dg0) * y_cur[c] + (b1[c] + dg1) * y_prev[c];
            }
        }
    }
}

/// DFlash2 context KV injection into the fixed 2048-slot ring buffer inside an active `run_job`.
#[allow(clippy::too_many_arguments)]
#[expect(clippy::needless_range_loop)]
unsafe fn inject_dflash2_chunk_in_job(
    ctx: &mut Ctx,
    nth: usize,
    cfg: &DFlash2Config,
    fc: &DsparkWeight,
    enc_output_norm: &[f32],
    layers: &[DFlash2Layer],
    kv_k: *mut u16,
    kv_vt: *mut u16,
    kv_cap: usize,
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

    quantize_input_in_job(tid, nth, fc.act_type(), inj_in, in_dim, m4, rem, act4, act1);
    ctx.barrier();
    matmul_dspark_in_job(tid, nth, fc, inj_in, act4, act1, inj_fc, de, 0, n, m4, rem);
    ctx.barrier();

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

        let mut idx = tid;
        while idx < total_tk {
            let t = idx / n_head_kv;
            let kvh = idx % n_head_kv;
            let pos = start_pos + t;
            let slot = pos % kv_cap;
            let h_off = t * kv_dim + kvh * hd;
            let k_head = std::slice::from_raw_parts_mut(inj_k.add(h_off), hd);
            let rc = std::slice::from_raw_parts(inj_rope.add(t * hd), hd);
            draft_norm_rope(k_head, layer.attn_k_norm.as_deref(), eps, rc, cfg.rope_neox);

            let k_off = (l * n_head_kv + kvh) * kv_cap * hd + slot * hd;
            let k_dst = std::slice::from_raw_parts_mut(kv_k.add(k_off), hd);
            f32_to_f16_slice(k_head, k_dst);

            let v_head = std::slice::from_raw_parts(inj_v.add(h_off), hd);
            let tmp16 = std::slice::from_raw_parts_mut(inj_tmp16.add(idx * hd), hd);
            f32_to_f16_slice(v_head, tmp16);
            let v_base = (l * n_head_kv + kvh) * hd * kv_v_stride;
            for d in 0..hd {
                *kv_vt.add(v_base + d * kv_v_stride + slot) = tmp16[d];
            }
            idx += nth;
        }
        ctx.barrier();
    }
}

/// Zero-allocation Causal SWA Ring GQA Attention:
/// - Context keys live in a fixed `kv_cap`-slot ring buffer (`slot = pos % kv_cap`).
/// - Block slot `b` at logical pos `kv_end + b` attends context positions
///   `[max(kv_valid_start, kv_end + b + 1 - kv_cap) .. kv_end)` PLUS block slots `0..=b`
///   (if `causal`, else `0..n_blk`).
/// - Runs ONE `Q @ K^T` GEMM and ONE `V^T @ P` GEMM in both unwrapped and wrapped ring regimes!
#[allow(clippy::too_many_arguments)]
#[expect(clippy::needless_range_loop)]
unsafe fn causal_swa_ring_attention_in_job(
    tid: usize,
    nth: usize,
    n_head: usize,
    n_head_kv: usize,
    hd: usize,
    causal: bool,
    kv_k: *const u16,
    kv_vt: *const u16,
    kv_cap: usize,
    kv_v_stride: usize,
    layer: usize,
    kv_valid_start: usize,
    kv_end: usize,
    block_pos: usize,
    n_blk: usize,
    q: &[f32],
    k_blk: &[f32],
    v_blk: &[f32],
    out_ptr: *mut f32,
    ts: &mut AttnThreadScratch,
) {
    let group = n_head / n_head_kv;
    let q_dim = n_head * hd;
    let kv_dim = n_head_kv * hd;
    let scale = 1.0 / (hd as f32).sqrt();

    let wrapped = kv_end > kv_cap;
    let (phys_start, n_ctx_phys) = if kv_end <= kv_valid_start {
        (0, 0)
    } else if wrapped {
        (0, kv_cap)
    } else {
        (kv_valid_start, kv_end - kv_valid_start)
    };
    let p_mod = kv_end % kv_cap;
    let total_kv = n_ctx_phys + n_blk;
    let p_pad = (n_ctx_phys + 7) & !7;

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

        if n_ctx_phys > 0 {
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
            if ts.ctx_scores.len() < ncols * n_ctx_phys {
                ts.ctx_scores.resize(ncols * n_ctx_phys, 0.0);
            }
            let k_off = (layer * n_head_kv + kvh) * kv_cap * hd + phys_start * hd;
            let k_ctx = std::slice::from_raw_parts(kv_k.add(k_off), n_ctx_phys * hd);
            dot_f16_tile_f32_compat(
                hd,
                k_ctx,
                hd,
                n_ctx_phys,
                &ts.q16[..ncols * hd],
                hd,
                ncols,
                &mut ts.ctx_scores[..ncols * n_ctx_phys],
                1,
                n_ctx_phys,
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
                let p_b = block_pos + b;
                let win_start = (p_b + 1).saturating_sub(kv_cap).max(kv_valid_start);
                let blk_end = if causal { b + 1 } else { n_blk };
                let mut max_s = f32::NEG_INFINITY;

                if n_ctx_phys > 0 {
                    let cs = &ts.ctx_scores[col * n_ctx_phys..(col + 1) * n_ctx_phys];
                    if !wrapped {
                        let skip = win_start.saturating_sub(phys_start).min(n_ctx_phys);
                        for i in 0..skip {
                            ts.scores[i] = f32::NEG_INFINITY;
                        }
                        for i in skip..n_ctx_phys {
                            let s = cs[i] * scale;
                            ts.scores[i] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                    } else {
                        for s_idx in 0..n_ctx_phys {
                            let t_log = if s_idx < p_mod {
                                kv_end - p_mod + s_idx
                            } else {
                                kv_end - p_mod + s_idx - kv_cap
                            };
                            if t_log < win_start {
                                ts.scores[s_idx] = f32::NEG_INFINITY;
                            } else {
                                let sc = cs[s_idx] * scale;
                                ts.scores[s_idx] = sc;
                                if sc > max_s {
                                    max_s = sc;
                                }
                            }
                        }
                    }
                }
                for b2 in 0..blk_end {
                    let kb = &k_blk[b2 * kv_dim + kvh * hd..b2 * kv_dim + (kvh + 1) * hd];
                    let s = dot_f32_slice(q_src, kb) * scale;
                    ts.scores[n_ctx_phys + b2] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                for b2 in blk_end..n_blk {
                    ts.scores[n_ctx_phys + b2] = f32::NEG_INFINITY;
                }

                let mut sum = 0.0f32;
                for t in 0..n_ctx_phys {
                    let sc = ts.scores[t];
                    if sc == f32::NEG_INFINITY {
                        ts.probs[t] = 0.0;
                    } else {
                        let e = (sc - max_s).exp();
                        ts.probs[t] = e;
                        sum += e;
                    }
                }
                for b2 in 0..blk_end {
                    let e = (ts.scores[n_ctx_phys + b2] - max_s).exp();
                    ts.probs[n_ctx_phys + b2] = e;
                    sum += e;
                }
                for b2 in blk_end..n_blk {
                    ts.probs[n_ctx_phys + b2] = 0.0;
                }
                let inv = 1.0 / sum;
                for t in 0..total_kv {
                    ts.probs[t] *= inv;
                }
                if n_ctx_phys > 0 {
                    let p_row = &mut ts.p16[col * p_pad..(col + 1) * p_pad];
                    f32_to_f16_slice(&ts.probs[..n_ctx_phys], &mut p_row[..n_ctx_phys]);
                    for z in &mut p_row[n_ctx_phys..p_pad] {
                        *z = 0;
                    }
                }
                ts.blk_probs[col * n_blk..(col + 1) * n_blk]
                    .copy_from_slice(&ts.probs[n_ctx_phys..total_kv]);
            }
        }

        if ts.ctx_out.len() < ncols * hd {
            ts.ctx_out.resize(ncols * hd, 0.0);
        }
        if n_ctx_phys > 0 {
            let v_off = (layer * n_head_kv + kvh) * hd * kv_v_stride + phys_start;
            let vt_ctx =
                std::slice::from_raw_parts(kv_vt.add(v_off), hd * kv_v_stride - phys_start);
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
                let blk_end = if causal { b + 1 } else { n_blk };
                for b2 in 0..blk_end {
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

/// Extract top-`dst.len()` `(index, value)` pairs over up to two index ranges (static + dynamic).
#[expect(clippy::needless_range_loop)]
fn extract_topk_two_ranges(
    row: &[f32],
    r0: std::ops::Range<usize>,
    r1: std::ops::Range<usize>,
    dst: &mut [(u32, f32)],
) {
    if kernels_sys::draft::try_top16(row, [r0.clone(), r1.clone()], dst) {
        return;
    }
    let k = dst.len();
    dst.fill((u32::MAX, f32::NEG_INFINITY));
    if k == 0 {
        return;
    }
    let mut min_val = f32::NEG_INFINITY;
    let mut min_idx = 0usize;
    let mut scan = |range: std::ops::Range<usize>| {
        let mut idx = range.start;
        while idx < range.end {
            idx += kernels_sys::draft::above(&row[idx..range.end], min_val);
            if idx == range.end {
                break;
            }
            let v = row[idx];
            if v > min_val {
                dst[min_idx] = (idx as u32, v);
                let mut new_min = dst[0].1;
                let mut new_pos = 0usize;
                for j in 1..k {
                    if dst[j].1 < new_min {
                        new_min = dst[j].1;
                        new_pos = j;
                    }
                }
                min_val = new_min;
                min_idx = new_pos;
            }
            idx += 1;
        }
    };
    scan(r0);
    if r1.end > r1.start {
        scan(r1);
    }
}

#[expect(clippy::needless_range_loop)]
unsafe fn merge_topk_partials(
    partials: *const (u32, f32),
    nth: usize,
    slot: usize,
    top_k: usize,
    dst: &mut [(u32, f32)],
) -> usize {
    let mut n = 0usize;
    let mut min_val = f32::NEG_INFINITY;
    let mut min_pos = 0usize;
    for t in 0..nth {
        let base = (t * DFLASH2_MAX_DRAFT + slot) * DFLASH2_MAX_TOPK;
        let sl = std::slice::from_raw_parts(partials.add(base), top_k);
        for &(id, val) in sl {
            if id == u32::MAX || val == f32::NEG_INFINITY {
                continue;
            }
            if n < top_k {
                dst[n] = (id, val);
                n += 1;
                if n == top_k {
                    min_val = dst[0].1;
                    min_pos = 0;
                    for j in 1..top_k {
                        if dst[j].1 < min_val {
                            min_val = dst[j].1;
                            min_pos = j;
                        }
                    }
                }
            } else if val > min_val {
                dst[min_pos] = (id, val);
                min_val = dst[0].1;
                min_pos = 0;
                for j in 1..top_k {
                    if dst[j].1 < min_val {
                        min_val = dst[j].1;
                        min_pos = j;
                    }
                }
            }
        }
    }
    dst[..n].sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    n
}

/// Pure Rank-256 `top_k=16` sequential greedy selector + softmax survival probabilities `S_1..S_k`.
#[allow(clippy::too_many_arguments)]
#[expect(clippy::needless_range_loop)]
fn dflash2_select_greedy(
    x_anchor: u32,
    n_draft: usize,
    rank: usize,
    cand_toks: &[[u32; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT],
    cand_unary: &[[f32; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT],
    cand_lens: &[usize; DFLASH2_MAX_DRAFT],
    g_all: &[f32],
    cond: &mut [f32],
    mut pred_row_fn: impl FnMut(u32, &mut [f32]),
    mut succ_row_fn: impl FnMut(u32, &mut [f32]),
) -> DFlash2Draft {
    let mut out = DFlash2Draft::default();
    let mut prev = x_anchor;
    let mut survival = 1.0f32;
    let mut scores = [f32::NEG_INFINITY; DFLASH2_MAX_TOPK];
    let mut pred_buf = [0.0f32; 512];
    let mut succ_buf = [0.0f32; 512];
    let pred_sl = &mut pred_buf[..rank];
    let succ_sl = &mut succ_buf[..rank];
    for s in 0..n_draft {
        let n_c = cand_lens[s];
        if n_c == 0 {
            break;
        }
        let g_s = &g_all[s * rank..(s + 1) * rank];
        pred_row_fn(prev, pred_sl);
        for r in 0..rank {
            cond[r] = pred_sl[r] * g_s[r];
        }
        let mut best_k = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for k in 0..n_c {
            succ_row_fn(cand_toks[s][k], succ_sl);
            let sc = cand_unary[s][k] + dot_f32_slice(succ_sl, &cond[..rank]);
            scores[k] = sc;
            if sc > best_score {
                best_score = sc;
                best_k = k;
            }
        }
        let mut sum_exp = 0.0f32;
        for k in 0..n_c {
            sum_exp += (scores[k] - best_score).exp();
        }
        let p_s = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
        survival *= p_s;
        let tok = cand_toks[s][best_k];
        out.tokens[s] = tok;
        out.probs[s] = p_s;
        out.survivals[s + 1] = survival;
        out.len = s + 1;
        prev = tok;
    }
    out
}

/// Lossless best-first pairwise candidate tree expansion over DFlash2's Rank-256 `top_k = 16`
/// transition lattice (zero heap allocations, `< 15 us`, up to `TREE_DP_MAX_CAND = 32` nodes):
/// - Keeps `SIBLING_COST_BONUS = 1.15` strictly internal to frontier candidate ordering.
/// - Emits exact un-bonused joint survival probabilities `raw_survivals[i] = prod p(e)`.
#[allow(clippy::too_many_arguments)]
#[expect(clippy::needless_range_loop)]
fn dflash2_select_candidate_tree(
    x_anchor: u32,
    max_nodes: usize,
    n_draft: usize,
    rank: usize,
    cand_toks: &[[u32; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT],
    cand_unary: &[[f32; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT],
    cand_lens: &[usize; DFLASH2_MAX_DRAFT],
    g_all: &[f32],
    cond: &mut [f32],
    tau: f32,
    tau_stop: f32,
    mut pred_row_fn: impl FnMut(u32, &mut [f32]),
    mut succ_row_fn: impl FnMut(u32, &mut [f32]),
    episodic: Option<(&crate::episodic::EpisodicDraftMemory, &[u32])>,
) -> CandidateTree {
    const ROOT_BRANCH_K: usize = 4;
    const CHILD_BRANCH_K: usize = 3;
    // Siblings share parent context & MoE experts; kept strictly internal to frontier ordering!
    const SIBLING_COST_BONUS: f32 = 1.15;
    const FRONTIER_CAP: usize = 64;

    #[derive(Clone, Copy)]
    struct FrontierNode {
        tok: u32,
        parent: i32,
        depth: u8,
        raw_s: f32,
        prio: f32,
    }

    let max_nodes = max_nodes.clamp(1, TREE_DP_MAX_CAND);
    let n_draft = n_draft.min(DFLASH2_MAX_DRAFT);
    let inv_tau = 1.0f32 / tau.clamp(0.1, 10.0);

    let mut out = CandidateTree::root_only(x_anchor);
    if max_nodes <= 1 || n_draft == 0 {
        return out;
    }

    let mut frontier = [FrontierNode {
        tok: 0,
        parent: -1,
        depth: 0,
        raw_s: 0.0,
        prio: 0.0,
    }; FRONTIER_CAP];
    let mut f_len = 0usize;

    let mut pred_buf = [0.0f32; 512];
    let mut succ_buf = [0.0f32; 512];
    let mut scores = [f32::NEG_INFINITY; DFLASH2_MAX_TOPK];
    let mut probs = [0.0f32; DFLASH2_MAX_TOPK];

    let mut expand = |parent_idx: usize,
                      parent_tok: u32,
                      slot_depth: usize,
                      parent_raw_s: f32,
                      parent_prio: f32,
                      branch_k: usize,
                      out_tokens: &[u32],
                      out_parents: &[i32],
                      frontier: &mut [FrontierNode; FRONTIER_CAP],
                      f_len: &mut usize| {
        if slot_depth >= n_draft {
            return;
        }
        let n_c = cand_lens[slot_depth].min(DFLASH2_MAX_TOPK);
        if n_c == 0 {
            return;
        }
        let g_s = &g_all[slot_depth * rank..(slot_depth + 1) * rank];
        let pred_sl = &mut pred_buf[..rank];
        let succ_sl = &mut succ_buf[..rank];
        pred_row_fn(parent_tok, pred_sl);
        for r in 0..rank {
            cond[r] = pred_sl[r] * g_s[r];
        }
        let (ep_boosts, ep_n) = match episodic {
            Some((ep, hist)) if ep.is_enabled() => {
                let (p3, p2, p1) = crate::episodic::candidate_node_context(
                    out_tokens,
                    out_parents,
                    hist,
                    parent_idx,
                );
                ep.lookup_logit_boosts(p3, p2, p1)
            }
            _ => ([crate::episodic::EpisodicLogitBoost::default(); 2], 0),
        };
        let mut mx = f32::NEG_INFINITY;
        for k in 0..n_c {
            succ_row_fn(cand_toks[slot_depth][k], succ_sl);
            let mut sc = cand_unary[slot_depth][k] + dot_f32_slice(succ_sl, &cond[..rank]);
            if ep_n > 0 {
                let tok = cand_toks[slot_depth][k];
                for eb in &ep_boosts[..ep_n] {
                    if eb.token == tok {
                        sc += eb.delta;
                        break;
                    }
                }
            }
            scores[k] = sc;
            if sc > mx {
                mx = sc;
            }
        }
        let mut sum_exp = 0.0f32;
        for k in 0..n_c {
            let e = ((scores[k] - mx) * inv_tau).exp();
            probs[k] = e;
            sum_exp += e;
        }
        if sum_exp <= 0.0 || !sum_exp.is_finite() {
            return;
        }
        let inv_sum = 1.0f32 / sum_exp;
        for k in 0..n_c {
            probs[k] = (probs[k] * inv_sum).clamp(0.0, 1.0);
        }

        // Select top-`branch_k` distinct candidate tokens in descending probability order.
        let take = branch_k.min(n_c);
        let mut used_mask = 0u32;
        let mut pushed_toks = [0u32; 4];
        let mut n_pushed = 0usize;
        for _ in 0..take {
            let mut best_k = usize::MAX;
            let mut best_p = f32::NEG_INFINITY;
            for k in 0..n_c {
                if (used_mask & (1u32 << k)) != 0 {
                    continue;
                }
                let p = probs[k];
                if p > best_p {
                    best_p = p;
                    best_k = k;
                }
            }
            if best_k == usize::MAX {
                break;
            }
            used_mask |= 1u32 << best_k;
            let tok = cand_toks[slot_depth][best_k];
            if pushed_toks[..n_pushed].contains(&tok) {
                continue;
            }
            let raw_s = (parent_raw_s * best_p).clamp(0.0, parent_raw_s);
            let bonus = if n_pushed == 0 {
                1.0f32
            } else {
                SIBLING_COST_BONUS
            };
            let prio = (raw_s * bonus).min(parent_prio);
            if *f_len < FRONTIER_CAP {
                frontier[*f_len] = FrontierNode {
                    tok,
                    parent: parent_idx as i32,
                    depth: (slot_depth + 1) as u8,
                    raw_s,
                    prio,
                };
                *f_len += 1;
            }
            if n_pushed < pushed_toks.len() {
                pushed_toks[n_pushed] = tok;
            }
            n_pushed += 1;
        }
    };

    // Expand root 0 -> top-4 depth-1 children.
    expand(
        0,
        x_anchor,
        0,
        1.0,
        1.0,
        ROOT_BRANCH_K,
        &out.tokens[..out.len],
        &out.parents[..out.len],
        &mut frontier,
        &mut f_len,
    );

    while out.len < max_nodes && f_len > 0 {
        let mut best_i = 0usize;
        for i in 1..f_len {
            let a = frontier[i];
            let b = frontier[best_i];
            let better = if a.prio != b.prio {
                a.prio > b.prio
            } else if a.depth != b.depth {
                a.depth < b.depth
            } else if a.parent != b.parent {
                a.parent < b.parent
            } else {
                a.tok < b.tok
            };
            if better {
                best_i = i;
            }
        }
        let v = frontier[best_i];
        f_len -= 1;
        frontier[best_i] = frontier[f_len];

        if out.len > 1 && v.prio < tau_stop {
            break;
        }
        // Deduplicate under the same parent.
        if (1..out.len).any(|j| out.parents[j] == v.parent && out.tokens[j] == v.tok) {
            continue;
        }
        let idx = out.len;
        out.tokens[idx] = v.tok;
        out.parents[idx] = v.parent;
        out.depth[idx] = v.depth;
        out.raw_survivals[idx] = v.raw_s;
        out.len = idx + 1;

        if out.len < max_nodes && (v.depth as usize) < n_draft {
            expand(
                idx,
                v.tok,
                v.depth as usize,
                v.raw_s,
                v.prio,
                CHILD_BRANCH_K,
                &out.tokens[..out.len],
                &out.parents[..out.len],
                &mut frontier,
                &mut f_len,
            );
        }
    }
    out
}

/// Lossless best-first pairwise tree expansion over DFlash2's Rank-256 `top_k = 16` transition
/// lattice (zero heap allocations, `< 15 us`):
/// - Emits exact un-bonused `raw_survivals[]` AND monotonically non-increasing un-bonused
///   `survivals[]` (keeping `SIBLING_COST_BONUS = 1.15` strictly internal to candidate ordering so
///   EV pruning never overestimates sibling EV by +15%).
#[allow(clippy::too_many_arguments)]
fn dflash2_select_tree(
    x_anchor: u32,
    max_nodes: usize,
    n_draft: usize,
    rank: usize,
    cand_toks: &[[u32; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT],
    cand_unary: &[[f32; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT],
    cand_lens: &[usize; DFLASH2_MAX_DRAFT],
    g_all: &[f32],
    cond: &mut [f32],
    tau: f32,
    tau_stop: f32,
    pred_row_fn: impl FnMut(u32, &mut [f32]),
    succ_row_fn: impl FnMut(u32, &mut [f32]),
) -> DFlash2TreeDraft {
    let max_nodes = max_nodes.clamp(1, DFLASH2_MAX_TREE);
    let cand = dflash2_select_candidate_tree(
        x_anchor,
        max_nodes,
        n_draft,
        rank,
        cand_toks,
        cand_unary,
        cand_lens,
        g_all,
        cond,
        tau,
        tau_stop,
        pred_row_fn,
        succ_row_fn,
        None,
    );
    let mut out = DFlash2TreeDraft::default();
    let n = cand.len.min(max_nodes);
    out.tokens[0] = x_anchor;
    out.parents[0] = -1;
    out.depth[0] = 0;
    out.survivals[0] = 1.0;
    out.raw_survivals[0] = 1.0;
    out.len = n;
    for i in 1..n {
        out.tokens[i] = cand.tokens[i];
        out.parents[i] = cand.parents[i];
        out.depth[i] = cand.depth[i];
        out.raw_survivals[i] = cand.raw_survivals[i];
        out.survivals[i] = cand.raw_survivals[i].min(out.survivals[i - 1]);
    }
    out
}

// ---------------------------------------------------------------------------
// DFlash2Driver: Native Lossless DFlash2 Driver for `model::engine::Engine`
// (Nanbeige4.3-3B-Dflash2 + compatible pure-attention OxeEngine targets)
// ---------------------------------------------------------------------------

#[inline]
fn split_loop_lanes_mask(n: usize) -> u32 {
    if n >= 32 {
        u32::MAX
    } else {
        (1u32 << n) - 1
    }
}

/// Compute `(p_enter_b, expected_wave_b_lanes)` for splitting a tree or linear chain of `n` nodes
/// at causal prefix `0..m` (`1 <= m < n`).
///
/// Because `parents` is in topological order (`parents[ln] < ln`), every prefix `0..m` is a valid
/// rooted subtree closed under parent pointers. Any verified path crossing from `0..m` into `m..n`
/// enters through a unique crossing node `v >= m` whose parent is `< m`, and Wave B only executes
/// the subtree rooted at `v` (pruning all dead sibling subtrees in `m..n`).
pub fn split_loop_wave_b_stats(
    n: usize,
    parents: Option<&[i32]>,
    survivals: &[f32],
    m: usize,
) -> (f32, f32) {
    debug_assert!(m >= 1 && m < n && survivals.len() >= n);
    let Some(pars) = parents else {
        let p = survivals[m].clamp(0.0, 1.0);
        return (p, p * (n - m) as f32);
    };
    let mut sub_sz = [1u32; MAX_LANES];
    for ln in (m..n).rev() {
        let par = pars[ln];
        if par >= m as i32 {
            sub_sz[par as usize] += sub_sz[ln];
        }
    }
    let mut p_enter = 0.0f32;
    let mut exp_rem = 0.0f32;
    for ln in m..n {
        let par = pars[ln];
        if par >= 0 && (par as usize) < m {
            let s = survivals[ln].clamp(0.0, 1.0);
            p_enter += s;
            exp_rem += s * sub_sz[ln] as f32;
        }
    }
    (p_enter.min(1.0), exp_rem)
}

/// Select the optimal causal prefix width `m` (`Wave A = 0..m`) for **v0.5.17 Two-Wave Split-Loop
/// Strict Verify** (`Arch::Nanbeige`), or `None` to stay single-wave (e.g. high-survival copy edits).
///
/// Expected Loop-2 + Head gain (in per-lane compute units) over single-wave `n`:
/// `gain(m) = (n - m) - p_enter_b(m) * fixed_to_tok_ratio - expected_wave_b_lanes(m)`.
pub fn choose_split_loop_wave_a(
    n: usize,
    parents: Option<&[i32]>,
    survivals: &[f32],
    mode: NanbeigeSplitVerifyMode,
    fixed_to_tok_ratio: f32,
) -> Option<usize> {
    if survivals.len() < n {
        return None;
    }
    let r = fixed_to_tok_ratio.clamp(1.5, 4.0);
    match mode {
        NanbeigeSplitVerifyMode::Off => None,
        NanbeigeSplitVerifyMode::Auto => {
            if n < 5 {
                return None;
            }
            let min_m = 3usize;
            let max_m = n - 2;
            let mut best: Option<(usize, f32)> = None;
            for m in min_m..=max_m {
                let (p_enter, exp_rem) = split_loop_wave_b_stats(n, parents, survivals, m);
                if p_enter > 0.50 {
                    continue;
                }
                let gain = (n - m) as f32 - p_enter * r - exp_rem;
                if gain >= 0.50 && best.is_none_or(|(_, bg)| gain > bg + 1e-4) {
                    best = Some((m, gain));
                }
            }
            best.map(|(m, _)| m)
        }
        NanbeigeSplitVerifyMode::On => {
            if n < 4 {
                return None;
            }
            let min_m = 2usize;
            let max_m = n - 1;
            let mut best: Option<(usize, f32)> = None;
            for m in min_m..=max_m {
                let (p_enter, exp_rem) = split_loop_wave_b_stats(n, parents, survivals, m);
                let gain = (n - m) as f32 - p_enter * r - exp_rem;
                if best.is_none_or(|(_, bg)| gain > bg + 1e-4) {
                    best = Some((m, gain));
                }
            }
            best.filter(|&(_, g)| g > 0.0)
                .map(|(m, _)| m)
                .or_else(|| Some((n / 2).clamp(2, 5.min(n - 1))))
        }
    }
}

const DFLASH2_KV_MAGIC: &[u8; 8] = b"DF2KV001";

/// 100% lossless speculative decoding driver pairing a target [`Engine`] (e.g. `Nanbeige4.3-3B`
/// with 44 unrolled layers tapping `[1, 10, 22, 32, 40]`) with a native [`DFlash2Model`],
/// featuring O(1) SAM bypass, Hybrid SAM-in-Tree merge, exact Sequoia/OPT-Tree 2D Tree-DP,
/// and Conditional 2-Block Chaining (`OXE_SPEC_2BLOCK=1`).
pub struct DFlash2Driver {
    /// Defer the head until Loop 2, splitting its tail when the cost gate permits.
    pub loop1_deferred: bool,
    pub model: DFlash2Model,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub short_dense_verify: bool,
    pub depth: usize,
    pub sam_enabled: bool,
    pub sam_tree_min_match: usize,
    pub tree_enabled: bool,
    pub horizon: bool,
    pub spec_tree: horizon::TreeMode,
    pub tree_budget: horizon::AdaptiveTreeBudget,
    pub two_block_enabled: bool,
    two_block_explicit: bool,
    pub cost_model: SpecCostModel,
    #[cfg(test)]
    fixed_draft_ms: Option<f64>,
    /// Separate flat-tile Hexagon HMX dense verify cost model (`T = 6..16`) so `:fast`/`:turbo`
    /// HMX timings never pollute `:strict` CPU Tree-DP and vice versa.
    pub npu_cost_model: SpecCostModel,
    pub guard: DsparkGuard,
    pub copy_survivals: CopySurvivalEstimator,
    pub indent_table: IndentReanchorTable,
    pub sam: SuffixAutomaton,
    pub recycler: TokenRecycler,
    pub ouroboros: OuroborosPool,
    pub episodic: crate::episodic::EpisodicDraftMemory,
    pub copyro_bandit: CoPyroBandit,
    pub stats: DsparkStats,
    last: Option<(usize, usize)>,
    last_path: [usize; MAX_LANES],
    last_path_len: usize,
    commit_taps: Vec<f32>,
    sam_draft_buf: Vec<u32>,
    anchor_emb_buf: Vec<f32>,
    copyro_seed_buf: Vec<u32>,
    copyro_emb_buf: Vec<f32>,
    x_loop1_buf: Vec<f32>,
    surv_x_loop1_buf: Vec<f32>,
}

impl DFlash2Driver {
    pub fn new(eng: &mut Engine, model: DFlash2Model, depth: usize) -> Result<Self, String> {
        let max_d = model.cfg.max_draft_tokens();
        let depth = if depth == 0 { max_d } else { depth.min(max_d) };
        if depth + 1 > eng.verify_lanes() {
            return Err(format!(
                "DFlash2 depth {depth} needs {} verify lanes, engine has {}",
                depth + 1,
                eng.verify_lanes()
            ));
        }
        eng.set_hidden_tap(&model.cfg.tap_layers);
        let tap_dim = model.cfg.tap_layers.len() * model.cfg.n_embd;
        let de = model.cfg.n_embd;
        Ok(Self {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            short_dense_verify: false,
            loop1_deferred: false,
            model,
            depth,
            sam_enabled: sam_enabled_from_env(),
            sam_tree_min_match: sam_tree_min_match_from_env(),
            tree_enabled: dflash2_tree_enabled_from_env(),
            horizon: horizon::enabled(),
            spec_tree: horizon::TreeMode::from_env(),
            tree_budget: Default::default(),
            two_block_enabled: spec_2block_enabled_from_env(),
            two_block_explicit: spec_2block_explicit_from_env(),
            cost_model: SpecCostModel::for_desc(&eng.plan.desc),
            #[cfg(test)]
            fixed_draft_ms: None,
            npu_cost_model: SpecCostModel::for_dense_npu_verify(
                eng.plan.desc.n_layer,
                eng.plan.desc.n_embd,
                eng.plan.desc.ff_dense,
            ),
            guard: DsparkGuard::new_for_model(eng.plan.desc.n_expert > 0),
            copy_survivals: CopySurvivalEstimator::new(),
            indent_table: IndentReanchorTable::default(),
            sam: SuffixAutomaton::new(),
            recycler: TokenRecycler::new(),
            ouroboros: OuroborosPool::new(),
            episodic: crate::episodic::EpisodicDraftMemory::new(),
            copyro_bandit: CoPyroBandit::new(),
            stats: DsparkStats::default(),
            last: None,
            last_path: [0; MAX_LANES],
            last_path_len: 0,
            commit_taps: Vec::with_capacity(MAX_LANES * tap_dim),
            sam_draft_buf: Vec::with_capacity(MAX_LANES),
            anchor_emb_buf: vec![0.0f32; de],
            copyro_seed_buf: Vec::with_capacity(COPYRO_MAX_SEED_SLOTS),
            copyro_emb_buf: vec![0.0f32; COPYRO_MAX_SEED_SLOTS * de],
            x_loop1_buf: Vec::new(),
            surv_x_loop1_buf: Vec::new(),
        })
    }

    #[inline]
    fn external_lm_head(eng: &Engine) -> Option<ExternalLmHead> {
        let w = eng.weights().get(eng.plan.output);
        match w.layout {
            Layout::Packed(ty) => Some(ExternalLmHead {
                ty,
                ptr: w.ptr as *const u8,
                k: w.k,
                rows: w.rows,
            }),
            _ => None,
        }
    }

    #[inline]
    pub fn last_path(&self) -> &[usize] {
        &self.last_path[..self.last_path_len]
    }

    #[inline]
    #[expect(clippy::needless_range_loop)]
    fn set_linear_last_path(&mut self, len: usize) {
        let n = len.min(MAX_LANES);
        for i in 0..n {
            self.last_path[i] = i;
        }
        self.last_path_len = n;
    }

    pub fn reset(&mut self) {
        if std::env::var_os("OXE_DSPARK_LOG").is_some() && self.stats.steps > 0 {
            let es = self.episodic.stats();
            eprintln!(
                "oxe dflash2: steps={} drafted={} accepted={} alpha={:.3} sam_steps={} ep_enabled={} ep_hits={} ep_ovr={} ep_acc={} ep_rej={}",
                self.stats.steps,
                self.stats.drafted,
                self.stats.accepted,
                self.stats.mean_accept(),
                self.stats.sam_steps,
                self.episodic.is_enabled(),
                es.table_hits + es.proto_hits + es.logit_boost_hits,
                es.tree_nodes_injected + es.tree_nodes_replaced + es.tree_nodes_boosted,
                es.episodic_accepted,
                es.rejections_recorded,
            );
        }
        let ctx_drop = self.model.kv_len() > 256;
        self.model.reset();
        self.sam.reset();
        self.recycler.reset();
        self.ouroboros.reset();
        self.episodic.clear();
        self.copyro_bandit.reset();
        self.cost_model.reset_session(ctx_drop);
        self.npu_cost_model.reset_session(ctx_drop);
        self.tree_budget = Default::default();
        self.guard.reset();
        self.copy_survivals.reset();
        self.last = None;
    }

    pub fn sync(&mut self, pos: usize) {
        let prev = self.model.kv_len();
        self.model.rewind(pos);
        self.sam.rewind(pos);
        self.episodic.truncate(pos);
        let ctx_drop = prev > pos.saturating_add(256);
        if ctx_drop || pos < 64 {
            self.recycler.reset();
            self.ouroboros.reset();
            self.cost_model.reset_session(ctx_drop);
            self.npu_cost_model.reset_session(ctx_drop);
            self.tree_budget = Default::default();
            self.guard.reset();
        }
        self.last = None;
    }

    pub fn flush_pending<P: Team + ?Sized>(&mut self, pool: &P) {
        self.model.flush_pending(pool);
    }

    #[inline]
    pub fn kv_row_bytes(&self) -> usize {
        self.model.kv_row_bytes()
    }

    pub fn write_kv_rows(&self, a: usize, b: usize, w: &mut dyn Write) -> std::io::Result<()> {
        self.model.kv.write_rows(a, b, w)
    }

    pub fn read_kv_rows(&mut self, a: usize, b: usize, r: &mut dyn Read) -> std::io::Result<()> {
        self.model.kv.read_rows(a, b, r)
    }

    pub fn snapshot<P: Team + ?Sized>(&mut self, pool: &P) -> DsparkSnapshot {
        self.flush_pending(pool);
        DsparkSnapshot {
            kv_len: self.model.kv.logical_len,
            kv_start: self.model.kv.valid_start.min(self.model.kv.logical_len),
            sam_tokens: self.sam.tokens().to_vec(),
        }
    }

    pub fn restore_snapshot(&mut self, snap: &DsparkSnapshot) {
        let prev_len = self.model.kv_len();
        self.model.pending_taps.clear();
        self.model.pending_count = 0;
        self.model.kv.logical_len = snap.kv_len;
        self.model.kv.valid_start = snap
            .kv_start
            .max(snap.kv_len.saturating_sub(self.model.kv.cap))
            .min(snap.kv_len);
        self.sam.rebuild_from(&snap.sam_tokens);
        self.recycler.reset();
        self.ouroboros.reset();
        self.episodic.clear();
        self.episodic.observe_prefill(0, &snap.sam_tokens);
        self.copyro_bandit.reset();
        let ctx_drop = prev_len > snap.kv_len.saturating_add(256);
        if ctx_drop || snap.kv_len < 64 {
            self.cost_model.reset_session(ctx_drop);
            self.npu_cost_model.reset_session(ctx_drop);
            self.tree_budget = Default::default();
            self.guard.reset();
            if let Some(vh) = &mut self.model.vocab_head {
                vh.reset_dynamic();
            }
        }
        self.model.observe_tokens(&snap.sam_tokens);
        self.last = None;
    }

    pub fn save_kv(&self, w: &mut dyn Write) -> std::io::Result<()> {
        let kv_len = self.model.kv.logical_len;
        let valid_start = self.model.kv.valid_start.min(kv_len);
        w.write_all(DFLASH2_KV_MAGIC)?;
        w.write_all(&(kv_len as u64).to_le_bytes())?;
        w.write_all(&(valid_start as u64).to_le_bytes())?;
        w.write_all(&(self.model.cfg.n_layer as u32).to_le_bytes())?;
        w.write_all(&(self.model.cfg.n_head_kv as u32).to_le_bytes())?;
        w.write_all(&(self.model.cfg.head_dim as u32).to_le_bytes())?;
        let sam_toks = self.sam.tokens();
        w.write_all(&(sam_toks.len() as u64).to_le_bytes())?;
        self.model.kv.write_rows(valid_start, kv_len, w)?;
        for &t in sam_toks {
            w.write_all(&t.to_le_bytes())?;
        }
        Ok(())
    }

    #[expect(clippy::chunks_exact_to_as_chunks)]
    pub fn load_kv(&mut self, r: &mut dyn Read, expected_pos: usize) -> std::io::Result<()> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != DFLASH2_KV_MAGIC {
            return Err(std::io::Error::other("DFlash2 KV state bad magic"));
        }
        let mut u8b = [0u8; 8];
        let mut u4b = [0u8; 4];
        r.read_exact(&mut u8b)?;
        let kv_len = u64::from_le_bytes(u8b) as usize;
        r.read_exact(&mut u8b)?;
        let valid_start = u64::from_le_bytes(u8b) as usize;
        r.read_exact(&mut u4b)?;
        let n_layer = u32::from_le_bytes(u4b) as usize;
        r.read_exact(&mut u4b)?;
        let n_head_kv = u32::from_le_bytes(u4b) as usize;
        r.read_exact(&mut u4b)?;
        let head_dim = u32::from_le_bytes(u4b) as usize;
        r.read_exact(&mut u8b)?;
        let sam_len = u64::from_le_bytes(u8b) as usize;

        if kv_len != expected_pos
            || valid_start > kv_len
            || kv_len - valid_start > self.model.kv.cap
            || n_layer != self.model.cfg.n_layer
            || n_head_kv != self.model.cfg.n_head_kv
            || head_dim != self.model.cfg.head_dim
            || sam_len > expected_pos
        {
            return Err(std::io::Error::other(
                "DFlash2 KV state header does not match model or position",
            ));
        }

        self.model.kv.read_rows(valid_start, kv_len, r)?;
        let mut raw_sam = vec![0u8; sam_len * 4];
        r.read_exact(&mut raw_sam)?;
        let sam_tokens: Vec<u32> = raw_sam
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        let prev_len = self.model.kv_len();
        self.model.pending_taps.clear();
        self.model.pending_count = 0;
        self.model.kv.logical_len = kv_len;
        self.model.kv.valid_start = valid_start;
        self.sam.rebuild_from(&sam_tokens);
        self.recycler.reset();
        self.ouroboros.reset();
        self.episodic.clear();
        self.episodic.observe_prefill(0, &sam_tokens);
        self.copyro_bandit.reset();
        let ctx_drop = prev_len > kv_len.saturating_add(256);
        if ctx_drop || kv_len < 64 {
            self.cost_model.reset_session(ctx_drop);
            self.npu_cost_model.reset_session(ctx_drop);
            self.tree_budget = Default::default();
            self.guard.reset();
        }
        self.model.observe_tokens(&sam_tokens);
        self.last = None;
        Ok(())
    }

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
            .expect("non-empty DFlash2 prefill");
        let t1 = Instant::now();
        let tapped = eng.tapped_prefill();
        self.model
            .push_target_features(team, tapped, p0, toks.len());
        self.sam.extend_slice(toks);
        self.episodic.observe_prefill(p0, toks);
        self.model.observe_tokens(toks);
        self.model.observe_tokens(&[g]);
        let t2 = Instant::now();
        self.stats.prefill_s += (t1 - t0).as_secs_f64();
        self.stats.prefill_inject_s += (t2 - t1).as_secs_f64();
        self.stats.prefill_tokens += toks.len() as u64;
        self.last = None;
        g
    }

    #[inline]
    pub fn set_indent_table(&mut self, table: IndentReanchorTable) {
        self.indent_table = table;
    }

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
            .observe_verify_tree(1, 0, (t1 - t0).as_secs_f64() * 1e3);
        let tapped = eng.tapped_lane(0);
        if self.model.kv_len() == p {
            self.model.queue_target_features(tapped, p, 1);
        } else {
            self.model.push_target_features(pool, tapped, p, 1);
        }
        if self.sam.len() == p {
            let hist = self.sam.tokens();
            let h_len = hist.len();
            let p3 = if h_len >= 2 {
                Some(hist[h_len - 2])
            } else {
                None
            };
            let p2 = if h_len >= 1 {
                Some(hist[h_len - 1])
            } else {
                None
            };
            self.episodic.record_committed(p3, p2, x, g, p);
            self.sam.extend(x);
        }
        self.model.observe_tokens(&[x, g]);
        self.stats.inject_s += t1.elapsed().as_secs_f64();
        self.stats.plain_steps += 1;
        self.last = Some((p, 1));
        self.set_linear_last_path(1);
        out.push(g);
    }

    fn try_linear_copy_sam(
        &mut self,
        x: u32,
        p: usize,
        sam_min_match: usize,
        sam_k_max: usize,
        adaptive: bool,
    ) -> Option<(LinearCopySource, usize)> {
        if !self.sam_enabled || sam_k_max < SAM_MIN_AVAIL || self.sam.len() != p {
            return None;
        }
        let base_k_max = sam_k_max.min(SPEC_TREE_MAX_VERIFY - 1);
        if let Some(ml) = self.sam.try_draft_with_match_len(
            x,
            sam_min_match,
            SAM_MIN_AVAIL,
            sam_k_max,
            &mut self.sam_draft_buf,
        ) {
            let avail = self.sam_draft_buf.len();
            if !self.cost_model.is_moe()
                || !self
                    .copy_survivals
                    .allow_burst31(LinearCopySource::LiveSam, ml, avail)
            {
                self.sam_draft_buf.truncate(base_k_max);
            }
            return Some((LinearCopySource::LiveSam, ml));
        }
        if adaptive {
            if let Some(ml) =
                horizon::periodic_copy(self.sam.tokens(), x, base_k_max, &mut self.sam_draft_buf)
            {
                return Some((LinearCopySource::LiveSam, ml));
            }
        }
        let reanchor_min = sam_min_match.max(5);
        let reanchor_k_max = self.copy_survivals.reanchor_draft_cap(base_k_max);
        if !self.indent_table.is_empty() && reanchor_k_max >= SAM_MIN_AVAIL {
            let live_toks = self.sam.tokens();
            let mut tail = [0u32; 25];
            let keep = live_toks.len().min(24);
            tail[..keep].copy_from_slice(&live_toks[live_toks.len() - keep..]);
            tail[keep] = x;
            if let Some((ml, _, _)) = self.indent_table.try_reanchor_tail(
                &tail[..=keep],
                |alt, out| {
                    self.sam.try_draft_slice_with_match_len(
                        alt,
                        reanchor_min,
                        SAM_MIN_AVAIL,
                        reanchor_k_max,
                        out,
                    )
                },
                &mut self.sam_draft_buf,
            ) {
                return Some((LinearCopySource::ReanchoredSam, ml));
            }
        }
        // 1-token skip-anchor re-anchoring requires strong structural framing (`>= 3` left + `>= 2`
        // right, `>= 6` total) so it recovers code-edit renames without firing false prose matches.
        let skip_min_total = sam_min_match.max(6);
        if reanchor_k_max >= SAM_MIN_AVAIL {
            if let Some(ml) = self.sam.try_draft_reanchored(
                x,
                3,
                2,
                skip_min_total,
                SAM_MIN_AVAIL,
                reanchor_k_max,
                &mut self.sam_draft_buf,
            ) {
                return Some((LinearCopySource::ReanchoredSam, ml));
            }
        }
        None
    }

    fn build_cheap_candidate_tree(
        &self,
        x: u32,
        p: usize,
        prev_tok: Option<u32>,
        allow_branching: bool,
        cap: usize,
        extra_hints: &[(usize, &[u32])],
    ) -> CandidateTree {
        let mut cand = CandidateTree::root_only(x);
        if self.sam_enabled && self.sam.len() == p {
            merge_sam_into_candidate_tree(&self.sam, x, 2, cap, &mut cand);
        }
        if !extra_hints.is_empty() {
            merge_external_hints_into_candidate_tree(extra_hints, cap, &mut cand);
        }
        merge_recycled_into_candidate_tree(
            &self.ouroboros,
            &self.recycler,
            prev_tok,
            x,
            cap,
            &mut cand,
        );
        if self.episodic.is_enabled() {
            let hist_tail = if self.sam.len() == p {
                let st = self.sam.tokens();
                &st[st.len().saturating_sub(2)..]
            } else {
                &[]
            };
            let _ = crate::episodic::merge_episodic_into_candidate_tree(
                &self.episodic,
                hist_tail,
                None,
                cap,
                &mut cand,
            );
        }
        if !allow_branching && cand.len > 1 {
            restrict_candidate_to_linear(&cand)
        } else {
            cand
        }
    }

    // Single-wave verification visits siblings which split verification may
    // never evaluate. Feeding those extra rows into the next proposal changes
    // the sequence of Leviathan draws. Both schedules know the committed path.
    fn causal_harvest(&self, eng: &Engine) -> bool {
        self.horizon && !eng.is_fast_mode() && eng.plan.desc.num_loops >= 2
    }

    fn harvest_path(&mut self, anchor: u32, winners: &[u32]) {
        let mut inputs = [anchor; MAX_LANES];
        inputs[1..winners.len()].copy_from_slice(&winners[..winners.len() - 1]);
        self.recycler
            .observe_verify(&inputs[..winners.len()], winners);
        self.ouroboros
            .harvest_verify_linear(&inputs[..winners.len()], winners);
    }

    /// Decide whether v0.5.17 Two-Wave Split-Loop strict verify should run for `n` lanes at `pos0`,
    /// returning `Some(wave_a_m)` when 100% bit-exact and expected-faster (or forced via
    /// `OXE_NANBEIGE_SPLIT_VERIFY=1`).
    #[allow(clippy::too_many_arguments)]
    fn try_split_loop_wave_a(
        &self,
        eng: &Engine,
        pos0: usize,
        n: usize,
        max_depth: usize,
        parents: Option<&[i32]>,
        survivals: &[f32],
        npu_active: bool,
    ) -> Option<usize> {
        let mode = eng.nanbeige_split_verify();
        if mode == NanbeigeSplitVerifyMode::Off
            || eng.plan.desc.num_loops < 2
            || eng.plan.desc.n_recurrent() != 0
            || (!self.loop1_deferred && (eng.fast_loop1_cascade() || eng.relax_delta() > 0.0))
            || npu_active
            || !eng.split_loop_attn_invariant(pos0, max_depth, n)
        {
            return None;
        }
        choose_split_loop_wave_a(
            n,
            parents,
            survivals,
            mode,
            self.cost_model.split_loop_fixed_to_tok_ratio(),
        )
    }

    /// **v0.5.17 100% Bit-Exact Two-Wave Split-Loop Strict Verify (`Arch::Nanbeige`)**:
    /// - Stage 1: Loop 1 (`0..n_blocks`, NO `Head`) across all `n` lanes.
    /// - Stage 2 (Wave A): Loop 2 (`n_blocks..n_layer`) + `Head` on causal prefix `0..wave_a_m`.
    /// - Evaluates exact strict verification along `0..wave_a_m`:
    ///   - If the verified path terminates inside `0..wave_a_m`: commits immediately and skips
    ///     `n - wave_a_m` lanes of Loop 2 + `lm_head` with 0-ULP bit-exact parity!
    ///   - If the verified path matches a child `v_root >= wave_a_m`: compacts accepted `path_a` +
    ///     surviving subtree rooted at `v_root` (pruning dead sibling subtrees for free), runs
    ///     Stage 3 (Wave B) at `pos0 + path_a.len()` with `lane_offset = wave_a_m`, continues
    ///     exact verification, commits, and restores `pend` so `rewind()` works identically.
    ///
    /// Returns `(commit_m, active_loop2_lanes, active_sibs, wave_b_ran)` and populates
    /// `out`, `path[..commit_m]`, `orig_path[..commit_m]`.
    #[allow(clippy::too_many_arguments)]
    fn verify_split_loop_strict<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        verify_pool: Option<&P>,
        tokens: &[u32],
        parents: Option<&[i32]>,
        wave_a_m: usize,
        path: &mut [usize; MAX_LANES],
        orig_path: &mut [usize; MAX_LANES],
        out: &mut Vec<u32>,
    ) -> (usize, usize, usize, bool) {
        let n = tokens.len();
        let m = wave_a_m;
        debug_assert!(m >= 1 && m < n);
        let is_tree = parents.is_some_and(|p| (1..n).any(|i| p[i] != (i as i32) - 1));
        let tree_parents = is_tree.then(|| parents.unwrap());
        let pos0 = eng.pos();

        // Stage 1: Loop 1 (`0..n_blocks`, head_mask = 0) across all `n` lanes.
        let vpool1 = eng.select_verify_team_for(pool, verify_pool, n);
        eng.verify_loop1_no_head(vpool1, tokens, tree_parents, &mut self.x_loop1_buf);

        // Stage 2 (Wave A): Loop 2 (`n_blocks..n_layer`) + `Head` on causal prefix `0..m`.
        let ne = eng.plan.desc.n_embd;
        let is_tree_a = parents.is_some_and(|p| (1..m).any(|i| p[i] != (i as i32) - 1));
        let tree_parents_a = is_tree_a.then(|| &parents.unwrap()[..m]);
        let vpool_a = eng.select_verify_team_for(pool, verify_pool, m);
        let g_a = eng.verify_loop2_wave(
            vpool_a,
            &tokens[..m],
            &self.x_loop1_buf[..m * ne],
            tree_parents_a,
            split_loop_lanes_mask(m),
            None,
            0,
            Some(n),
        );
        if !self.causal_harvest(eng) {
            self.recycler.observe_verify(&tokens[..m], &g_a[..m]);
            if let Some(p) = parents {
                self.ouroboros
                    .harvest_verify_tree(&tokens[..m], &p[..m], &g_a[..m]);
            } else {
                self.ouroboros
                    .harvest_verify_linear(&tokens[..m], &g_a[..m]);
            }
        }

        // Exact strict verification walk inside Wave A (`0..m`).
        let mut commit_m = 1usize;
        path[0] = 0;
        orig_path[0] = 0;
        let mut cur = 0usize;
        let mut enter_wave_b_node: Option<usize> = None;
        loop {
            let pred_id = g_a[cur];
            let mut next_lane = None;
            if let Some(p) = parents {
                for ln in (cur + 1)..n {
                    if p[ln] == cur as i32 && tokens[ln] == pred_id {
                        next_lane = Some(ln);
                        break;
                    }
                }
            } else if cur + 1 < n && tokens[cur + 1] == pred_id {
                next_lane = Some(cur + 1);
            }
            match next_lane {
                Some(ln) if ln < m => {
                    out.push(tokens[ln]);
                    path[commit_m] = ln;
                    orig_path[commit_m] = ln;
                    commit_m += 1;
                    cur = ln;
                }
                Some(ln) => {
                    enter_wave_b_node = Some(ln);
                    break;
                }
                None => {
                    out.push(pred_id);
                    break;
                }
            }
        }

        // Early exit: verified path rejected inside Wave A -> skip Wave B completely!
        let Some(v_root) = enter_wave_b_node else {
            if is_tree_a {
                eng.commit_tree(&path[..commit_m]);
            } else {
                eng.commit(commit_m);
            }
            self.stats.split_loop_steps += 1;
            self.stats.split_loop_early_exits += 1;
            self.stats.split_loop_lanes_skipped += (n - m) as u64;
            let sibs = parents.map_or(0, |p| SpecCostModel::count_tree_siblings(&p[..m]));
            return (commit_m, m, sibs, false);
        };

        // Stage 3 (Wave B): extract surviving subtree rooted at `v_root` inside `m..n`
        // (automatically pruning all dead Wave-B sibling subtrees!).
        let mut sub_orig = [0usize; MAX_LANES];
        let mut sub_toks = [0u32; MAX_LANES];
        let mut sub_parents = [-1i32; MAX_LANES];
        let mut orig_to_sub = [usize::MAX; MAX_LANES];
        let mut rem = 0usize;
        self.surv_x_loop1_buf.clear();
        if let Some(p) = parents {
            for ln in v_root..n {
                let include = if ln == v_root {
                    true
                } else {
                    let par = p[ln];
                    par >= v_root as i32 && orig_to_sub[par as usize] != usize::MAX
                };
                if !include {
                    continue;
                }
                let s = rem;
                sub_orig[s] = ln;
                sub_toks[s] = tokens[ln];
                sub_parents[s] = if ln == v_root {
                    -1
                } else {
                    orig_to_sub[p[ln] as usize] as i32
                };
                orig_to_sub[ln] = s;
                self.surv_x_loop1_buf
                    .extend_from_slice(&self.x_loop1_buf[ln * ne..(ln + 1) * ne]);
                rem += 1;
            }
        } else {
            debug_assert_eq!(v_root, m);
            rem = n - m;
            for s in 0..rem {
                let ln = m + s;
                sub_orig[s] = ln;
                sub_toks[s] = tokens[ln];
                sub_parents[s] = if s == 0 { -1 } else { (s - 1) as i32 };
            }
            self.surv_x_loop1_buf
                .extend_from_slice(&self.x_loop1_buf[m * ne..n * ne]);
        }

        let k_a = commit_m;
        let pos_b0 = eng.prepare_loop2_wave_b(n, m, &path[..k_a], &sub_orig[..rem]);
        let is_tree_b = (1..rem).any(|i| sub_parents[i] != (i as i32) - 1);
        let vpool_b = eng.select_verify_team_for(pool, verify_pool, rem);
        let g_b = eng.verify_loop2_wave(
            vpool_b,
            &sub_toks[..rem],
            &self.surv_x_loop1_buf,
            is_tree_b.then_some(&sub_parents[..rem]),
            split_loop_lanes_mask(rem),
            Some(pos_b0),
            m,
            None,
        );
        if !self.causal_harvest(eng) {
            self.recycler.observe_verify(&sub_toks[..rem], &g_b[..rem]);
            if is_tree_b {
                self.ouroboros.harvest_verify_tree(
                    &sub_toks[..rem],
                    &sub_parents[..rem],
                    &g_b[..rem],
                );
            } else {
                self.ouroboros
                    .harvest_verify_linear(&sub_toks[..rem], &g_b[..rem]);
            }
        }

        // Continue exact strict walk inside Wave B (`sub_orig[0] == v_root` is already accepted).
        out.push(sub_toks[0]);
        path[commit_m] = m;
        orig_path[commit_m] = v_root;
        commit_m += 1;
        let mut path_b = [0usize; MAX_LANES];
        path_b[0] = 0;
        let mut k_b = 1usize;
        let mut cur_b = 0usize;
        loop {
            let pred_id = g_b[cur_b];
            let mut next_b = None;
            for s in (cur_b + 1)..rem {
                if sub_parents[s] == cur_b as i32 && sub_toks[s] == pred_id {
                    next_b = Some(s);
                    break;
                }
            }
            match next_b {
                Some(s) => {
                    out.push(sub_toks[s]);
                    path[commit_m] = m + s;
                    orig_path[commit_m] = sub_orig[s];
                    commit_m += 1;
                    path_b[k_b] = s;
                    k_b += 1;
                    cur_b = s;
                }
                None => {
                    out.push(pred_id);
                    break;
                }
            }
        }
        if is_tree_b {
            eng.commit_tree(&path_b[..k_b]);
        } else {
            eng.commit(k_b);
        }
        eng.finalize_split_loop_pend(pos0, n, commit_m);
        self.stats.split_loop_steps += 1;
        self.stats.split_loop_wave_b_runs += 1;
        self.stats.split_loop_lanes_skipped += (n - m - rem) as u64;
        let active_l2 = m + rem;
        let sibs = parents.map_or(0, |p| SpecCostModel::count_tree_siblings(&p[..m]))
            + SpecCostModel::count_tree_siblings(&sub_parents[..rem]);
        (commit_m, active_l2, sibs, true)
    }

    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::needless_range_loop)]
    fn execute_linear_copy<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        verify_pool: Option<&P>,
        x: u32,
        p: usize,
        source: LinearCopySource,
        match_len: usize,
        out: &mut Vec<u32>,
    ) {
        let k = self.sam_draft_buf.len();
        let n = k + 1;
        let t1 = Instant::now();
        let mut vt = [0u32; MAX_LANES];
        let mut surv = [1.0f32; MAX_LANES];
        vt[0] = x;
        vt[1..=k].copy_from_slice(&self.sam_draft_buf[..k]);
        self.copy_survivals
            .fill_survivals(source, match_len, k, &mut surv[..n]);
        let npu_active = eng.npu_dense_verify_active(n);
        let split_wave_a =
            self.try_split_loop_wave_a(eng, p, n, n - 1, None, &surv[..n], npu_active);
        let (a, active, drop_layer) = if let Some(wave_a_m) = split_wave_a {
            let mut path = [0usize; MAX_LANES];
            let mut orig_path = [0usize; MAX_LANES];
            let (commit_m, active_l2, _, _) = self.verify_split_loop_strict(
                eng,
                pool,
                verify_pool,
                &vt[..n],
                None,
                wave_a_m,
                &mut path,
                &mut orig_path,
                out,
            );
            let total_layers = eng.plan.desc.n_layer;
            let dl = if active_l2 < n {
                total_layers / eng.plan.desc.num_loops.max(1)
            } else {
                total_layers
            };
            (commit_m - 1, active_l2, dl)
        } else {
            let vpool = eng.select_verify_team_for(pool, verify_pool, n);
            let (g, active) = eng.verify_copy(vpool, &vt[..n], &surv[..n]);
            if !self.causal_harvest(eng) {
                self.recycler.observe_verify(&vt[..active], &g[..active]);
                self.ouroboros
                    .harvest_verify_linear(&vt[..active], &g[..active]);
            }
            let a = exact_copy_prefix(&vt[..n], &g[..active]);
            eng.commit(a + 1);
            out.extend_from_slice(&self.sam_draft_buf[..a]);
            out.push(g[a]);
            (a, active, eng.last_verify_drop_layer())
        };
        let t2 = Instant::now();
        let verify_ms = (t2 - t1).as_secs_f64() * 1e3;
        self.copy_survivals.observe(source, k, a);
        if npu_active {
            self.npu_cost_model.observe_verify_tree_with_drop(
                n,
                active,
                0,
                0,
                drop_layer,
                eng.plan.desc.n_layer,
                verify_ms,
            );
        } else {
            self.cost_model.observe_verify_tree_with_drop(
                n,
                active,
                0,
                0,
                drop_layer,
                eng.plan.desc.n_layer,
                verify_ms,
            );
        }

        if self.causal_harvest(eng) {
            self.harvest_path(x, &out[..=a]);
        }
        self.commit_taps.clear();
        for ln in 0..=a {
            self.commit_taps.extend_from_slice(eng.tapped_lane(ln));
        }
        self.model
            .queue_target_features(&self.commit_taps, p, a + 1);
        if self.sam.len() == p {
            let hist = self.sam.tokens();
            let hist_tail = &hist[hist.len().saturating_sub(2)..];
            if let Some(&bonus) = out.get(a) {
                let lim = active.min(n);
                self.episodic
                    .observe_verify_linear(hist_tail, &vt[..lim], a, bonus, p, None);
            }
            self.sam.extend(x);
            for i in 0..a {
                self.sam.extend(self.sam_draft_buf[i]);
            }
        }
        self.model.observe_tokens(out);
        let t3 = Instant::now();

        self.last = Some((p, a + 1));
        self.set_linear_last_path(a + 1);
        let s = &mut self.stats;
        s.steps += 1;
        s.drafted += k as u64;
        s.accepted += a as u64;
        s.sam_steps += 1;
        s.sam_drafted += k as u64;
        s.sam_accepted += a as u64;
        if source == LinearCopySource::ReanchoredSam {
            s.reanchor_steps += 1;
        }
        for i in 0..a {
            s.accepted_at[i] += 1;
        }
        s.tokens_out += a as u64 + 1;
        s.verify_s += (t2 - t1).as_secs_f64();
        s.inject_s += (t3 - t2).as_secs_f64();
    }

    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::needless_range_loop)]
    fn execute_cheap_tree<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        verify_pool: Option<&P>,
        x: u32,
        p: usize,
        tree: &DsparkTreeDraft,
        out: &mut Vec<u32>,
    ) {
        let n = tree.len;
        let is_tree = (1..n).any(|i| tree.parents[i] != (i as i32) - 1);
        let t1 = Instant::now();
        let max_depth = tree.depth[..n].iter().copied().max().unwrap_or(0) as usize;
        let npu_active = eng.npu_dense_verify_active(n);
        let split_wave_a = self.try_split_loop_wave_a(
            eng,
            p,
            n,
            max_depth,
            is_tree.then_some(&tree.parents[..n]),
            &tree.survivals[..n],
            npu_active,
        );
        let mut path = [0usize; MAX_LANES];
        let mut orig_path = [0usize; MAX_LANES];
        let (commit_m, active, active_sibs, drop_layer) = if let Some(wave_a_m) = split_wave_a {
            let (cm, act_l2, sibs, _) = self.verify_split_loop_strict(
                eng,
                pool,
                verify_pool,
                &tree.tokens[..n],
                is_tree.then_some(&tree.parents[..n]),
                wave_a_m,
                &mut path,
                &mut orig_path,
                out,
            );
            let total_layers = eng.plan.desc.n_layer;
            let dl = if act_l2 < n {
                total_layers / eng.plan.desc.num_loops.max(1)
            } else {
                total_layers
            };
            (cm, act_l2, sibs, dl)
        } else {
            let vpool = eng.select_verify_team_for(pool, verify_pool, n);
            let (g, active) = eng.verify_with_survivals(
                vpool,
                &tree.tokens[..n],
                is_tree.then_some(&tree.parents[..n]),
                &tree.survivals[..n],
            );
            if !self.causal_harvest(eng) {
                self.recycler
                    .observe_verify(&tree.tokens[..active], &g[..active]);
                self.ouroboros.harvest_verify_tree(
                    &tree.tokens[..active],
                    &tree.parents[..active],
                    &g[..active],
                );
            }

            let commit_m = tree.walk_path(&g[..active], &mut path, out, None);
            if is_tree {
                eng.commit_tree(&path[..commit_m]);
            } else {
                eng.commit(commit_m);
            }
            let sibs = SpecCostModel::count_tree_siblings(&tree.parents[..active]);
            (commit_m, active, sibs, eng.last_verify_drop_layer())
        };
        let a = commit_m - 1;
        let t2 = Instant::now();
        let verify_ms = (t2 - t1).as_secs_f64() * 1e3;
        let planned_sibs = SpecCostModel::count_tree_siblings(&tree.parents[..n]);
        self.cost_model.observe_verify_tree_with_drop(
            n,
            active,
            planned_sibs,
            active_sibs,
            drop_layer,
            eng.plan.desc.n_layer,
            verify_ms,
        );

        if self.causal_harvest(eng) {
            self.harvest_path(x, &out[..=a]);
        }
        self.commit_taps.clear();
        for &ln in &path[..commit_m] {
            self.commit_taps.extend_from_slice(eng.tapped_lane(ln));
        }
        self.model
            .queue_target_features(&self.commit_taps, p, commit_m);
        if self.sam.len() == p {
            let hist = self.sam.tokens();
            let hist_tail = &hist[hist.len().saturating_sub(2)..];
            self.episodic.observe_verify_tree(
                hist_tail,
                &tree.tokens[..active],
                &tree.parents[..active],
                active,
                &path[..commit_m],
                out[a],
                p,
                None,
            );
            self.sam.extend(x);
            for &tok in &out[..a] {
                self.sam.extend(tok);
            }
        }
        self.model.observe_tokens(out);
        let t3 = Instant::now();

        self.last = Some((p, commit_m));
        self.last_path[..commit_m].copy_from_slice(&path[..commit_m]);
        self.last_path_len = commit_m;

        let s = &mut self.stats;
        s.steps += 1;
        s.drafted += (n - 1) as u64;
        s.accepted += a as u64;
        s.cheap_tree_steps += 1;
        for i in 0..a {
            s.accepted_at[i] += 1;
        }
        s.tokens_out += commit_m as u64;
        s.verify_s += (t2 - t1).as_secs_f64();
        s.inject_s += (t3 - t2).as_secs_f64();
    }

    /// One 100% lossless greedy speculative step using the 4-arm draft controller:
    /// `LinearCopy` -> `CheapTree` (cooldown or high-EV fast bypass) -> `NeuralPlusHints` -> `Plain`.
    pub fn step<P: Team + ?Sized>(&mut self, eng: &Engine, pool: &P, x: u32, out: &mut Vec<u32>) {
        self.step_with_hints(eng, pool, x, &[], out);
    }

    /// Like [`Self::step`], also grafting external `(match_len, tokens)` hints (e.g. cross-turn
    /// `WorkspaceSam` branches from `OxeEngine`) into `CheapTree` and `NeuralPlusHints`.
    pub fn step_with_hints<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        x: u32,
        extra_hints: &[(usize, &[u32])],
        out: &mut Vec<u32>,
    ) {
        self.step_with_hints_and_verify_pool(eng, pool, None, x, extra_hints, out);
    }

    /// Like [`Self::step_with_hints`], automatically unclamping `T >= 4` speculative verify and
    /// wide DFlash2 drafting onto `verify_pool` (e.g. `prefill_pool`, 12c Yoga / 8c Mini) when
    /// wider than `pool`, and using flat-tile HMX Tree-DP whenever `eng.npu_dense_verify_ready()`.
    #[expect(clippy::needless_range_loop)]
    pub fn step_with_hints_and_verify_pool<P: Team + ?Sized>(
        &mut self,
        eng: &Engine,
        pool: &P,
        verify_pool: Option<&P>,
        x: u32,
        extra_hints: &[(usize, &[u32])],
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let p = eng.pos();
        let max_verify = eng
            .verify_lanes()
            .min(MAX_LANES)
            .min(eng.n_ctx.saturating_sub(p));
        // A short dense prompt provides little copy history. Avoid paying
        // for wide, mostly rejected trees until the history has grown.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let max_verify = if self.short_dense_verify
            && p < 512
            && !self.horizon
            && !self.spec_tree.enabled(false)
        {
            max_verify.min(6)
        } else {
            max_verify
        };
        let single_cap = self.model.cfg.max_draft_tokens();
        let sam_k_max = if self.depth >= single_cap {
            max_verify.saturating_sub(1)
        } else {
            self.depth.min(max_verify.saturating_sub(1))
        };
        let k_max = self.depth.min(single_cap).min(max_verify.saturating_sub(1));
        if k_max == 0 || self.model.kv_len() != p {
            self.step_plain(eng, pool, x, out);
            return;
        }

        // Sync zero-RAM `:fast` prefix slice cap (`0` = keep full/strict vocab; explicit `>0` caps prefix)
        // BEFORE `observe_tokens` so any misses outside an explicit cap land in `dyn_w`!
        let fast_cap = eng.fast_vocab_cap();
        self.model.set_fast_vocab_cap(fast_cap);
        self.model.observe_tokens(&[x]);

        // Arm 1: `LinearCopy` (0.00 ms SAM / indent-aware / skip-anchor copy with empirical survivals!).
        // Dense verification has no expert bandwidth savings to offset
        // a rejected short copy. Keep the strict evidence threshold.
        let sam_min_match = SAM_MIN_MATCH;
        let fusion = self.tree_enabled
            && eng.plan.desc.n_recurrent() == 0
            && self.spec_tree.enabled(self.horizon);
        let sam_k_max = if fusion || self.horizon {
            sam_k_max.min(SPEC_TREE_MAX_VERIFY - 1)
        } else {
            sam_k_max
        };
        let copy = self.try_linear_copy_sam(x, p, sam_min_match, sam_k_max, self.horizon);
        if copy.is_some() && self.horizon {
            self.episodic
                .filter_copy(self.sam.tokens(), x, &mut self.sam_draft_buf);
        }
        if let Some((src, match_len)) = copy.filter(|_| !self.sam_draft_buf.is_empty()) {
            self.execute_linear_copy(eng, pool, verify_pool, x, p, src, match_len, out);
            return;
        }

        let tree_max_verify = max_verify.min(SPEC_TREE_MAX_VERIFY);
        let budget = if self.depth >= single_cap {
            tree_max_verify
        } else {
            (k_max + 1).min(tree_max_verify)
        };
        let prev_tok = self.sam.tokens().last().copied();
        let use_tree = self.tree_enabled && eng.plan.desc.n_recurrent() == 0;
        let adaptive = self.horizon;
        let cand_cap = if fusion {
            horizon::FUSION_HINT_CAP
        } else if adaptive {
            horizon::capacity(budget, single_cap)
        } else {
            (budget * 2).clamp(16, TREE_DP_MAX_CAND)
        };
        let npu_ready = eng.npu_dense_verify_ready();
        let npu_min_t = eng.npu_dense_verify_min_t();

        // Guard decision + Arm 2 (`CheapTree`) vs Arm 4 (`Plain`).
        match if adaptive {
            self.guard.decide_horizon()
        } else {
            self.guard.decide()
        } {
            GuardDecision::CalibratePlain => {
                self.step_plain(eng, pool, x, out);
                return;
            }
            GuardDecision::Cooldown => {
                let mut cheap_cand = self.build_cheap_candidate_tree(
                    x,
                    p,
                    prev_tok,
                    use_tree,
                    cand_cap,
                    extra_hints,
                );
                if cheap_cand.len >= 3 {
                    let cheap_sel = if adaptive {
                        self.episodic
                            .filter_tree(self.sam.tokens(), &mut cheap_cand);
                        horizon::select(&cheap_cand, budget)
                    } else {
                        self.cost_model.select_optimal_subtree_2d_with_draft_ms(
                            &cheap_cand,
                            budget,
                            1.0,
                            0.0,
                        )
                    };
                    if (adaptive && cheap_sel.len >= 2)
                        || (!adaptive
                            && cheap_tree_beats_neural(&cheap_sel, &self.cost_model, &self.guard))
                    {
                        let tree = cheap_sel.to_dspark_tree();
                        self.execute_cheap_tree(eng, pool, verify_pool, x, p, &tree, out);
                        return;
                    }
                }
                self.step_plain(eng, pool, x, out);
                return;
            }
            GuardDecision::RunNeural => {
                // Cheap hints are grafted into Arm 3 (`NeuralPlusHints`) alongside DFlash2; never
                // bypass neural drafting with uncalibrated 2-token hint trees during `RunNeural`.
            }
        }

        // Arm 3: `NeuralPlusHints` (single-job DFlash2 draft + cheap hints + Sequoia 2D Tree-DP).
        let embd_ref = *eng.weights().get(eng.plan.embd);
        let ext_lm = Self::external_lm_head(eng);
        embed_token(eng, &embd_ref, x as usize, &mut self.anchor_emb_buf);
        let dpool = eng.select_verify_team_for(pool, verify_pool, self.model.cfg.block_size);

        let ep_hist_tail: &[u32] = if self.episodic.is_enabled() && self.sam.len() == p {
            let st = self.sam.tokens();
            &st[st.len().saturating_sub(2)..]
        } else {
            &[]
        };
        let mut sources = horizon::FusionSources::default();
        let neural_cap = if fusion {
            horizon::FUSION_NEURAL_CAP
        } else {
            cand_cap
        };
        let ep_ctx = self
            .episodic
            .is_enabled()
            .then_some((&self.episodic, ep_hist_tail));
        let mut ep_edges = [(0u32, 0u32); 8];
        let mut n_ep_edges = 0usize;
        let t0 = Instant::now();
        let mut copyro_arm: Option<CoPyroArm> = None;
        let mut cand = if use_tree {
            let de = self.model.cfg.n_embd;
            let seed_embs: Option<&[f32]> = if query_copyro_seed(
                &self.sam,
                self.sam_enabled && self.sam.len() == p,
                &self.ouroboros,
                prev_tok,
                x,
                k_max.saturating_sub(1).max(2).min(k_max),
                &mut self.copyro_seed_buf,
            ) {
                let arm = self.copyro_bandit.choose_arm();
                copyro_arm = Some(arm);
                if arm == CoPyroArm::Seeded {
                    let n_seed = self.copyro_seed_buf.len().min(COPYRO_MAX_SEED_SLOTS);
                    if self.copyro_emb_buf.len() < n_seed * de {
                        self.copyro_emb_buf.resize(n_seed * de, 0.0);
                    }
                    for (i, &stok) in self.copyro_seed_buf[..n_seed].iter().enumerate() {
                        embed_token(
                            eng,
                            &embd_ref,
                            stok as usize,
                            &mut self.copyro_emb_buf[i * de..(i + 1) * de],
                        );
                    }
                    Some(&self.copyro_emb_buf[..n_seed * de])
                } else {
                    None
                }
            } else {
                None
            };
            let fast = eng.relax_delta() > 0.0;
            let mut c = self.model.draft_candidate_tree_seeded_with_episodic(
                dpool,
                x,
                &self.anchor_emb_buf,
                p,
                neural_cap,
                DEFAULT_DFLASH2_TREE_TAU_STOP,
                ext_lm,
                seed_embs,
                fast,
                if fusion { None } else { ep_ctx },
            );
            if fusion {
                sources = horizon::FusionSources::neural(&c);
                sources.workspace(&mut c, extra_hints);
            }

            if self.sam_enabled && self.sam_tree_min_match >= 2 && self.sam.len() == p {
                merge_sam_into_candidate_tree(
                    &self.sam,
                    x,
                    self.sam_tree_min_match,
                    cand_cap,
                    &mut c,
                );
            }
            if !fusion && !extra_hints.is_empty() {
                merge_external_hints_into_candidate_tree(extra_hints, cand_cap, &mut c);
            }
            merge_recycled_into_candidate_tree(
                &self.ouroboros,
                &self.recycler,
                prev_tok,
                x,
                cand_cap,
                &mut c,
            );
            if self.episodic.is_enabled() {
                let ep_merge = crate::episodic::merge_episodic_into_candidate_tree(
                    &self.episodic,
                    ep_hist_tail,
                    self.model.last_draft_hidden(0),
                    if fusion { TREE_DP_MAX_CAND } else { cand_cap },
                    &mut c,
                );
                sources.episodic(ep_merge.touched_mask);
                let (e, ne) = crate::episodic::collect_episodic_edges(&c, ep_merge.touched_mask);
                ep_edges = e;
                n_ep_edges = ne;
            }
            c
        } else {
            let lin = self
                .model
                .draft_block(dpool, x, &self.anchor_emb_buf, p, k_max, ext_lm);
            let mut c = CandidateTree::root_only(x);
            let mut par = 0usize;
            for i in 0..lin.len {
                if let Some(idx) = c.push(par, lin.tokens[i], lin.survivals[i + 1]) {
                    par = idx;
                }
            }
            c
        };
        let b1_draft_ms = t0.elapsed().as_secs_f64() * 1e3;
        #[cfg(test)]
        let b1_draft_ms = self.fixed_draft_ms.unwrap_or(b1_draft_ms);
        self.cost_model.observe_draft(b1_draft_ms);
        self.npu_cost_model.observe_draft(b1_draft_ms);

        // 2b. Conditional 2-Block Chaining (`OXE_SPEC_2BLOCK`):
        // when SAM did not bypass, `budget >= 12`, Block 1 depth-7 survival `S_7 >= 0.55`
        // (`>= 0.35` in `:fast`/`:turbo`), AND the economic cost gate passes (priced on the
        // flat-tile HMX model when `npu_ready` so Block 2 rides the same 32-row HMX tile!),
        // chain a 2nd DFlash2 micro-pass anchored at `d_7` (`pos = p + 7`) for up to 14 drafts (`T <= 15`).
        let fast = eng.relax_delta() > 0.0;
        let cal = self.cost_model.calibration_factor_for(true, fast);
        let mut block2_ms = 0.0f64;
        let mut block2_ran = false;
        if adaptive {
            self.episodic.filter_tree(ep_hist_tail, &mut cand);
        }
        let b1_depth = single_cap.min(7) as u8;
        if let Some((d7_idx, d7_tok, s7)) = cand.best_node_at_depth(b1_depth) {
            let mut b1_exp_toks = 1.0f64;
            let mut walk = d7_idx;
            while walk > 0 {
                b1_exp_toks += (cand.raw_survivals[walk] as f64 * cal).clamp(0.0, 1.0);
                let par = cand.parents[walk];
                if par < 0 {
                    break;
                }
                walk = par as usize;
            }
            let b2_cost = if npu_ready {
                &self.npu_cost_model
            } else {
                &self.cost_model
            };
            let chain = if adaptive {
                self.two_block_enabled && horizon::chain(budget, s7)
            } else {
                b2_cost.should_chain_second_block_cost(
                    self.two_block_enabled,
                    self.two_block_explicit,
                    false,
                    budget,
                    s7,
                    b1_exp_toks,
                    b1_depth as usize + 1,
                    fast,
                )
            };
            if chain && p + (b1_depth as usize) + 1 < eng.n_ctx {
                let rem_drafts = (budget - 1)
                    .saturating_sub(b1_depth as usize)
                    .min(single_cap)
                    .min(eng.n_ctx.saturating_sub(p + b1_depth as usize + 1));
                if rem_drafts > 0 {
                    embed_token(eng, &embd_ref, d7_tok as usize, &mut self.anchor_emb_buf);
                    block2_ran = true;
                    let tb2 = Instant::now();
                    let b2 = self.model.draft_block(
                        dpool,
                        d7_tok,
                        &self.anchor_emb_buf,
                        p + b1_depth as usize,
                        rem_drafts,
                        ext_lm,
                    );
                    block2_ms = tb2.elapsed().as_secs_f64() * 1e3;
                    #[cfg(test)]
                    if let Some(ms) = self.fixed_draft_ms {
                        block2_ms = ms;
                    }
                    if cand.chain_block2(
                        d7_idx,
                        &b2.tokens[..b2.len],
                        &b2.survivals[1..=b2.len],
                        adaptive,
                    ) > 0
                    {
                        self.stats.two_block_steps += 1;
                    }
                }
            }
        }
        let t1 = Instant::now();
        let draft_ms = (t1 - t0).as_secs_f64() * 1e3;

        // 2c. Exact Sequoia / OPT-Tree 2D Tree-DP over calibrated verify cost model (with
        // piecewise flat-tile HMX pricing when `npu_ready` so Tree-DP jumps into `T = 6..16`).
        let sel = if adaptive || fusion {
            if adaptive && cand.block2_start < cand.len {
                self.episodic.filter_tree(ep_hist_tail, &mut cand);
            }
            if fusion {
                self.tree_budget.select(&cand, budget, &sources, |n, s| {
                    let cost = if npu_ready && n >= npu_min_t {
                        &self.npu_cost_model
                    } else {
                        &self.cost_model
                    };
                    cost.horizon_verify_ms(n, s)
                })
            } else {
                horizon::select(&cand, budget)
            }
        } else {
            self.cost_model.select_optimal_subtree_2d_with_npu(
                &cand,
                budget,
                cal,
                block2_ms,
                npu_ready.then_some((&self.npu_cost_model, npu_min_t)),
            )
        };
        let tree = sel.to_dspark_tree();

        if tree.len <= 1 {
            self.stats.draft_s += (t1 - t0).as_secs_f64();
            let tp0 = Instant::now();
            self.step_plain(eng, pool, x, out);
            let plain_ms = tp0.elapsed().as_secs_f64() * 1e3;
            let plain_tps = 1000.0 / self.cost_model.plain_verify_ms();
            self.guard.observe_neural_step_with_plain_obs(
                1,
                draft_ms + plain_ms,
                plain_tps,
                self.cost_model.has_plain_obs(),
            );
            return;
        }

        // 3. Target verification (tree or linear):
        //    - `:fast` / `:turbo` CPU-only: v0.5.11 cascaded split-loop verify (`use_loop1_cascade`)
        //    - Strict or deferred Nanbeige: v0.5.17 100% bit-exact Two-Wave Split-Loop strict verify
        //      (`split_wave_a = Some(m)`): runs Loop 1 (`head_mask=0`) on `0..n`, Wave A Loop 2 +
        //      Head on causal prefix `0..m`, early-exiting on Wave A rejection and running Wave B
        //      only on the surviving subtree when Wave A accepts into `m..n`!
        //    - HMX dense verify (`npu_active`) or single-wave fallback: `verify_with_survivals`.
        let n = tree.len;
        let is_tree = (1..n).any(|i| tree.parents[i] != (i as i32) - 1);
        let npu_active = eng.npu_dense_verify_active(n);
        let use_loop1_cascade = eng.plan.desc.num_loops >= 2
            && !self.loop1_deferred
            && eng.fast_loop1_cascade()
            && n >= 2
            && eng.plan.desc.n_recurrent() == 0
            && !npu_active;
        let max_depth = tree.depth[..n].iter().copied().max().unwrap_or(0) as usize;
        let split_wave_a = if !use_loop1_cascade {
            self.try_split_loop_wave_a(
                eng,
                p,
                n,
                max_depth,
                is_tree.then_some(&tree.parents[..n]),
                &tree.survivals[..n],
                npu_active,
            )
        } else {
            None
        };
        let use_split_loop_strict = split_wave_a.is_some();

        let mut path = [0usize; MAX_LANES];
        let mut orig_path = [0usize; MAX_LANES];
        let mut commit_m = 1usize;
        path[0] = 0;
        orig_path[0] = 0;
        let (active, active_sibs) = if use_loop1_cascade {
            // Stage 1: Loop 1 (`0..n_blocks`) + Loop-1 Head across all `n` lanes.
            let vpool1 = eng.select_verify_team_for(pool, verify_pool, n);
            let l1 = eng.verify_loop1_cached(
                vpool1,
                &tree.tokens[..n],
                is_tree.then_some(&tree.parents[..n]),
                &mut self.x_loop1_buf,
            );
            // Prune dead suffix lanes (`cand_val_L1 < max_val_L1 - loop1_prune_delta`).
            let prune_delta = eng.loop1_prune_delta();
            let mut alive = [false; MAX_LANES];
            alive[0] = true;
            for ln in 1..n {
                let par = tree.parents[ln] as usize;
                if !alive[par] {
                    continue;
                }
                let (l1_id, l1_max, _, _) = l1[par];
                let l1_cand = l1[ln].3;
                if tree.tokens[ln] == l1_id
                    || (l1_cand.is_finite()
                        && l1_max.is_finite()
                        && l1_cand >= l1_max - prune_delta)
                {
                    alive[ln] = true;
                }
            }
            let ne = eng.plan.desc.n_embd;
            let mut surv_orig = [0usize; MAX_LANES];
            let mut surv_toks = [0u32; MAX_LANES];
            let mut surv_parents = [-1i32; MAX_LANES];
            let mut orig_to_surv = [usize::MAX; MAX_LANES];
            let mut n_surv = 0usize;
            self.surv_x_loop1_buf.clear();
            for ln in 0..n {
                if !alive[ln] {
                    continue;
                }
                let s = n_surv;
                surv_orig[s] = ln;
                surv_toks[s] = tree.tokens[ln];
                surv_parents[s] = if ln == 0 {
                    -1
                } else {
                    orig_to_surv[tree.parents[ln] as usize] as i32
                };
                orig_to_surv[ln] = s;
                self.surv_x_loop1_buf
                    .extend_from_slice(&self.x_loop1_buf[ln * ne..(ln + 1) * ne]);
                n_surv += 1;
            }
            // Compact Loop-1 KV + Loop-1 hidden taps to `0..n_surv` and zero pruned V slots.
            eng.compact_loop1_kv(n, &surv_orig[..n_surv]);

            // Build selective `head_mask`: skip Loop-2 LM-head on high-confidence non-hard-locked
            // lanes (`gap12_L1 >= loop1_skip_head_gap`), while running ALL Loop-2 layers on every
            // surviving lane so Loop-2 KV + DFlash2 taps stay 100% populated with ZERO KV holes!
            let skip_gap = eng.loop1_skip_head_gap();
            let relaxed = eng.relax_delta() > 0.0;
            let mut head_mask = 0u32;
            if eng.cfg.logits || skip_gap <= 0.0 {
                head_mask = (1u32 << n_surv) - 1;
            } else {
                for s in 0..n_surv {
                    let orig = surv_orig[s];
                    let (l1_id, l1_max, l1_sec, _) = l1[orig];
                    let l1_gap = if l1_max.is_finite() && l1_sec.is_finite() {
                        (l1_max - l1_sec).max(0.0)
                    } else {
                        0.0
                    };
                    let l1_hard = eng.is_strict_token(l1_id)
                        || eng.token_lock_tier(l1_id) >= Engine::TOKEN_LOCK_HARD;
                    let mut child_needs_head = false;
                    for c in (s + 1)..n_surv {
                        if surv_parents[c] == s as i32 {
                            let ctok = surv_toks[c];
                            if (relaxed && ctok != l1_id)
                                || eng.is_strict_token(ctok)
                                || eng.token_lock_tier(ctok) >= Engine::TOKEN_LOCK_HARD
                            {
                                child_needs_head = true;
                                break;
                            }
                        }
                    }
                    if l1_gap < skip_gap || l1_hard || child_needs_head {
                        head_mask |= 1u32 << s;
                    }
                }
            }

            let surv_is_tree = (1..n_surv).any(|i| surv_parents[i] != (i as i32) - 1);
            let vpool2 = eng.select_verify_team_for(pool, verify_pool, n_surv);
            let mut g_surv = eng.verify_loop2_only(
                vpool2,
                &surv_toks[..n_surv],
                &self.surv_x_loop1_buf,
                surv_is_tree.then_some(&surv_parents[..n_surv]),
                head_mask,
            );
            for s in 0..n_surv {
                if head_mask & (1u32 << s) == 0 {
                    g_surv[s] = l1[surv_orig[s]].0;
                }
            }
            self.recycler
                .observe_verify(&surv_toks[..n_surv], &g_surv[..n_surv]);
            self.ouroboros.harvest_verify_tree(
                &surv_toks[..n_surv],
                &surv_parents[..n_surv],
                &g_surv[..n_surv],
            );

            let mut cur = 0usize;
            loop {
                let ran_head = (head_mask & (1u32 << cur)) != 0;
                let (pred_id, pred_val) = if relaxed && ran_head {
                    eng.gather_argmax_val(cur)
                } else {
                    (g_surv[cur], 0.0)
                };
                let mut next_lane = None;
                let mut best_relaxed = f32::NEG_INFINITY;
                for ln in (cur + 1)..n_surv {
                    if surv_parents[ln] == cur as i32 {
                        let tok = surv_toks[ln];
                        if tok == pred_id {
                            next_lane = Some(ln);
                            break;
                        }
                        if relaxed && ran_head {
                            if let Some(val) = eng.accepts_child(cur, ln, tok, pred_id, pred_val) {
                                if val > best_relaxed {
                                    best_relaxed = val;
                                    next_lane = Some(ln);
                                }
                            }
                        }
                    }
                }
                match next_lane {
                    Some(ln) => {
                        out.push(surv_toks[ln]);
                        path[commit_m] = ln;
                        orig_path[commit_m] = surv_orig[ln];
                        commit_m += 1;
                        cur = ln;
                    }
                    None => {
                        out.push(pred_id);
                        break;
                    }
                }
            }
            if surv_is_tree {
                eng.commit_tree(&path[..commit_m]);
            } else {
                eng.commit(commit_m);
            }
            let sibs = SpecCostModel::count_tree_siblings(&surv_parents[..n_surv]);
            (n_surv, sibs)
        } else if let Some(wave_a_m) = split_wave_a {
            let (cm, active_l2, sibs, _) = self.verify_split_loop_strict(
                eng,
                pool,
                verify_pool,
                &tree.tokens[..n],
                is_tree.then_some(&tree.parents[..n]),
                wave_a_m,
                &mut path,
                &mut orig_path,
                out,
            );
            commit_m = cm;
            (active_l2, sibs)
        } else {
            let vpool = eng.select_verify_team_for(pool, verify_pool, n);
            let (g, active) = eng.verify_with_survivals(
                vpool,
                &tree.tokens[..n],
                is_tree.then_some(&tree.parents[..n]),
                &tree.survivals[..n],
            );
            if !self.causal_harvest(eng) {
                self.recycler
                    .observe_verify(&tree.tokens[..active], &g[..active]);
                self.ouroboros.harvest_verify_tree(
                    &tree.tokens[..active],
                    &tree.parents[..active],
                    &g[..active],
                );
            }

            commit_m = tree.walk_verified(eng, &g[..active], &mut path, out);
            orig_path[..commit_m].copy_from_slice(&path[..commit_m]);
            if is_tree {
                eng.commit_tree(&path[..commit_m]);
            } else {
                eng.commit(commit_m);
            }
            let sibs = SpecCostModel::count_tree_siblings(&tree.parents[..active]);
            (active, sibs)
        };
        if fusion {
            self.tree_budget.observe(&sel, &orig_path[..commit_m]);
        }
        let a = commit_m - 1;
        if let Some(arm) = copyro_arm {
            self.copyro_bandit.observe(arm, a);
        }
        let t2 = Instant::now();
        let verify_ms = (t2 - t1).as_secs_f64() * 1e3;
        let planned_sibs = SpecCostModel::count_tree_siblings(&tree.parents[..n]);
        let total_layers = eng.plan.desc.n_layer;
        let drop_layer = if (use_loop1_cascade || use_split_loop_strict) && active < n {
            total_layers / eng.plan.desc.num_loops.max(1)
        } else {
            eng.last_verify_drop_layer()
        };
        if npu_active {
            self.npu_cost_model.observe_verify_tree_with_drop(
                n,
                active,
                planned_sibs,
                active_sibs,
                drop_layer,
                total_layers,
                verify_ms,
            );
        } else {
            self.cost_model.observe_verify_tree_with_drop(
                n,
                active,
                planned_sibs,
                active_sibs,
                drop_layer,
                total_layers,
                verify_ms,
            );
        }
        self.cost_model.observe_tree_acceptance_for(
            &tree,
            &orig_path[..commit_m],
            if use_loop1_cascade || use_split_loop_strict {
                n
            } else {
                active
            },
            true,
            fast,
        );
        if active >= 2 {
            let p1 = tree.raw_survivals[1];
            self.model.observe_tree_calibration_for(p1, a >= 1, fast);
        }
        let plain_tps = 1000.0 / self.cost_model.plain_verify_ms();
        self.guard.observe_neural_step_with_plain_obs(
            commit_m,
            draft_ms + verify_ms,
            plain_tps,
            self.cost_model.has_plain_obs(),
        );

        // Gather tapped hidden states STRICTLY along `path[0..commit_m]`!
        if self.causal_harvest(eng) {
            self.harvest_path(x, &out[..=a]);
        }
        self.commit_taps.clear();
        for &ln in &path[..commit_m] {
            self.commit_taps.extend_from_slice(eng.tapped_lane(ln));
        }
        self.model
            .queue_target_features(&self.commit_taps, p, commit_m);
        if self.sam.len() == p {
            let hist = self.sam.tokens();
            let hist_tail = &hist[hist.len().saturating_sub(2)..];
            let tree_lim = if use_loop1_cascade || use_split_loop_strict {
                n
            } else {
                active.min(n)
            };
            let div_orig = orig_path[commit_m - 1];
            let div_hidden = if !block2_ran && div_orig < n {
                self.model.last_draft_hidden(tree.depth[div_orig] as usize)
            } else {
                None
            };
            self.episodic.observe_verify_tree(
                hist_tail,
                &tree.tokens[..tree_lim],
                &tree.parents[..tree_lim],
                tree_lim,
                &orig_path[..commit_m],
                out[a],
                p,
                div_hidden,
            );
            let ep_acc = crate::episodic::count_accepted_episodic_edges(
                &tree.tokens[..tree_lim],
                &orig_path[..commit_m],
                &ep_edges[..n_ep_edges],
            );
            self.episodic.record_episodic_accepted(ep_acc);
            self.sam.extend(x);
            for &tok in &out[..a] {
                self.sam.extend(tok);
            }
        }
        self.model.observe_tokens(out);
        let t3 = Instant::now();

        self.last = Some((p, commit_m));
        self.last_path[..commit_m].copy_from_slice(&path[..commit_m]);
        self.last_path_len = commit_m;

        let ep_snap = self.episodic.stats();
        let s = &mut self.stats;
        s.steps += 1;
        s.drafted += (n - 1) as u64;
        s.accepted += a as u64;
        s.episodic_hits = ep_snap.table_hits + ep_snap.proto_hits + ep_snap.logit_boost_hits;
        s.episodic_overrides =
            ep_snap.tree_nodes_injected + ep_snap.tree_nodes_replaced + ep_snap.tree_nodes_boosted;
        s.episodic_accepted = ep_snap.episodic_accepted;
        for i in 0..a {
            s.accepted_at[i] += 1;
        }
        s.tokens_out += commit_m as u64;
        s.draft_s += (t1 - t0).as_secs_f64();
        s.verify_s += (t2 - t1).as_secs_f64();
        s.inject_s += (t3 - t2).as_secs_f64();
    }

    /// Keep only the first `m` (`>= 1`) tokens the last `step` committed (e.g. early EOG stop or
    /// sampler divergence). Valid until the next engine run.
    pub fn rewind(&mut self, eng: &Engine, m: usize) {
        let (p0, n) = self.last.expect("DFlash2 rewind without a step");
        assert!(m >= 1 && m <= n);
        if m == n {
            return;
        }
        // `commit_tree` already compacted the accepted path into contiguous slots `p0..p0 + n`
        // and recorded `prev = n`; shrinking to `m < n` is always a linear `commit(m)`.
        eng.commit(m);
        self.model.rewind(p0 + m);
        self.sam.rewind(p0 + m);
        self.episodic.truncate(p0 + m);
        self.last = Some((p0, m));
        self.last_path_len = m.min(self.last_path_len);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn copy_streak_stops_at_rejection_or_dropped_lane() {
        let block = [10, 20, 30, 40];
        assert_eq!(exact_copy_prefix(&block, &[20, 30, 40, 50]), 3);
        assert_eq!(exact_copy_prefix(&block, &[20, 31, 40, 50]), 1);
        assert_eq!(exact_copy_prefix(&block, &[20, 30]), 1);
        assert_eq!(exact_copy_prefix(&block, &[20]), 0);
    }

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
    fn spec_cost_model_tree_pruning_and_linear_preference() {
        let mut cm = SpecCostModel::new();
        cm.observe_draft(3.5);
        for m in 1..=8 {
            let v = 17.5 + 5.3 * (m - 1) as f64;
            cm.observe_verify(m, v);
            cm.observe_verify(m, v);
        }

        // 1) Hard low-acceptance Rust prompt (all nodes < 0.25): prune to root-only (keep = 1)
        let mut low = DsparkTreeDraft::root_only(1);
        low.len = 8;
        for i in 1..8 {
            low.tokens[i] = (i + 10) as u32;
            low.parents[i] = (i as i32) - 1;
            low.depth[i] = i as u8;
            low.raw_survivals[i] = 0.20 * (0.7f32).powi((i - 1) as i32);
            low.survivals[i] = low.raw_survivals[i];
        }
        assert_eq!(cm.prune_tree(&mut low, true), 1);
        assert_eq!(low.len, 1);

        // 2) High-acceptance edit chain (p = 0.92/tok): keeps all 8 nodes!
        let mut edit = DsparkTreeDraft::root_only(1);
        edit.len = 8;
        let mut s = 1.0f32;
        for i in 1..8 {
            s *= 0.92;
            edit.tokens[i] = (i + 20) as u32;
            edit.parents[i] = (i as i32) - 1;
            edit.depth[i] = i as u8;
            edit.raw_survivals[i] = s;
            edit.survivals[i] = s;
        }
        assert_eq!(cm.prune_tree(&mut edit, true), 8);
        assert_eq!(edit.len, 8);

        // 3) Genuine strong fork (root siblings 0.50 + 0.42, children 0.40 + 0.35, weak tail 0.10):
        // keeps the 5-node branching tree and prunes weak tail node 5!
        let mut fork = DsparkTreeDraft::root_only(1);
        fork.len = 6;
        fork.tokens[1..6].copy_from_slice(&[10, 11, 12, 13, 14]);
        fork.parents[1..6].copy_from_slice(&[0, 0, 1, 2, 3]);
        fork.depth[1..6].copy_from_slice(&[1, 1, 2, 2, 3]);
        fork.raw_survivals[1..6].copy_from_slice(&[0.50, 0.42, 0.40, 0.35, 0.10]);
        fork.survivals[1..6].copy_from_slice(&[0.50, 0.48, 0.40, 0.35, 0.10]);
        assert_eq!(cm.prune_tree(&mut fork, true), 5);
        assert_eq!(fork.len, 5);
        assert_eq!(&fork.parents[..5], &[-1, 0, 0, 1, 2]);

        // 4) Marginal sibling branch (primary chain 0.75 -> 0.60, weak sibling 0.18 at root):
        // collapses to the 3-node linear chain!
        let mut marg = DsparkTreeDraft::root_only(1);
        marg.len = 4;
        marg.tokens[1..4].copy_from_slice(&[30, 31, 32]);
        marg.parents[1..4].copy_from_slice(&[0, 1, 0]);
        marg.depth[1..4].copy_from_slice(&[1, 2, 1]);
        marg.raw_survivals[1..4].copy_from_slice(&[0.75, 0.60, 0.18]);
        marg.survivals[1..4].copy_from_slice(&[0.75, 0.60, 0.21]);
        assert_eq!(cm.prune_tree(&mut marg, true), 3);
        assert_eq!(&marg.parents[..3], &[-1, 0, 1]);
        assert_eq!(&marg.tokens[..3], &[1, 30, 31]);

        // 5) Online calibration adapts downward on repeated misses
        let pred_before = cm.cal_acc_sum / cm.cal_pred_sum;
        for _ in 0..20 {
            cm.observe_tree_acceptance(&fork, &[0], 5, true);
        }
        let pred_after = cm.cal_acc_sum / cm.cal_pred_sum;
        assert!(pred_after < pred_before);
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
        let base_eng = Engine::new(plan, ws, cfg.clone()).unwrap();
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
                plan,
                ws,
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
            let kv_k_before = driver.model.kv.k.as_u16_slice().to_vec();
            let kv_vt_before = driver.model.kv.vt.as_u16_slice().to_vec();
            driver.reset();
            assert_eq!(driver.model.kv_len(), 0);
            driver.load_kv(&mut &saved[..], snap_pos).unwrap();
            assert_eq!(driver.model.kv_len(), snap_pos);
            assert_eq!(driver.sam.len(), snap_pos);
            // Verify loaded positions `[0..snap_pos)` match bit-for-bit!
            let kv_k_after = driver.model.kv.k.as_u16_slice();
            let kv_vt_after = driver.model.kv.vt.as_u16_slice();
            for l in 0..driver.model.cfg.n_layer {
                for kvh in 0..driver.model.cfg.n_head_kv {
                    let hd = driver.model.cfg.head_dim;
                    let k_off = driver.model.kv.k_head_off(l, kvh);
                    assert_eq!(
                        &kv_k_after[k_off..k_off + snap_pos * hd],
                        &kv_k_before[k_off..k_off + snap_pos * hd]
                    );
                    let v_base = driver.model.kv.v_head_off(l, kvh);
                    for d in 0..hd {
                        let off = v_base + d * driver.model.kv.v_stride;
                        assert_eq!(
                            &kv_vt_after[off..off + snap_pos],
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

    #[test]
    fn dflash2_grouped_dynamic_causal_conv_exact() {
        let b_len = 8usize;
        let de = 64usize;
        let gs = 16usize;
        let ng = de / gs;
        let mut x_in = vec![0.0f32; b_len * de];
        let mut d_all = vec![0.0f32; b_len * 4 * ng];
        let mut base = vec![0.0f32; 4 * de];
        let mut y_sub = vec![0.0f32; b_len * de];
        let mut h_init = vec![0.0f32; b_len * de];
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut nxt = || -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
        };
        for v in &mut x_in {
            *v = nxt();
        }
        for v in &mut d_all {
            *v = nxt() * 0.25;
        }
        for v in &mut base {
            *v = nxt();
        }
        for v in &mut y_sub {
            *v = nxt();
        }
        for v in &mut h_init {
            *v = nxt();
        }

        for b in 0..b_len {
            let mut got_pre = vec![0.0f32; de];
            apply_grouped_dynamic_causal_conv_pre(&x_in, &d_all, &base, &mut got_pre, b, de, gs);
            for c in 0..de {
                let g = c / gs;
                let w0 = base[c] + d_all[((b * 2) * 2) * ng + g];
                let w1 = base[de + c] + d_all[((b * 2) * 2 + 1) * ng + g];
                let want = w0 * x_in[b * de + c]
                    + if b >= 1 {
                        w1 * x_in[(b - 1) * de + c]
                    } else {
                        0.0
                    };
                assert!((got_pre[c] - want).abs() < 1e-6, "pre mismatch b={b} c={c}");
            }

            let mut got_h = h_init[b * de..(b + 1) * de].to_vec();
            apply_grouped_dynamic_causal_conv_post_add(
                &y_sub, &d_all, &base, &mut got_h, b, de, gs,
            );
            for c in 0..de {
                let g = c / gs;
                let w0 = base[2 * de + c] + d_all[((b * 2 + 1) * 2) * ng + g];
                let w1 = base[3 * de + c] + d_all[((b * 2 + 1) * 2 + 1) * ng + g];
                let want = h_init[b * de + c]
                    + w0 * y_sub[b * de + c]
                    + if b >= 1 {
                        w1 * y_sub[(b - 1) * de + c]
                    } else {
                        0.0
                    };
                assert!((got_h[c] - want).abs() < 1e-6, "post mismatch b={b} c={c}");
            }
        }
    }

    #[test]
    fn dflash2_swa_ring_causal_attention_exact_and_wrap() {
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let hd = 16usize;
        let cap = 16usize;
        let n_blk = 8usize;
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut nxt = || -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 11) as f64 / (1u64 << 53) as f64) as f32 * 0.5 - 0.25
        };

        // Test BOTH unwrapped (kv_end = 10 < cap=16) and wrapped (kv_end = 25 > cap=16)!
        for &kv_end in &[10usize, 25usize] {
            let mut ring = DFlash2KvRing::new(1, n_head_kv, hd, cap);
            let mut k_hist = vec![0.0f32; kv_end * n_head_kv * hd];
            let mut v_hist = vec![0.0f32; kv_end * n_head_kv * hd];
            let v_stride = ring.v_stride;
            {
                let rk = ring.k.as_u16_mut_slice();
                let rvt = ring.vt.as_u16_mut_slice();
                for pos in 0..kv_end {
                    let slot = pos % cap;
                    for kvh in 0..n_head_kv {
                        for d in 0..hd {
                            let kv = f16_bits_to_f32(f32_to_f16_bits(nxt()));
                            let vv = f16_bits_to_f32(f32_to_f16_bits(nxt()));
                            k_hist[(pos * n_head_kv + kvh) * hd + d] = kv;
                            v_hist[(pos * n_head_kv + kvh) * hd + d] = vv;
                            rk[kvh * cap * hd + slot * hd + d] = f32_to_f16_bits(kv);
                            rvt[kvh * hd * v_stride + d * v_stride + slot] = f32_to_f16_bits(vv);
                        }
                    }
                }
            }
            ring.logical_len = kv_end;
            ring.valid_start = kv_end.saturating_sub(cap);

            let q: Vec<f32> = (0..n_blk * n_head * hd).map(|_| nxt()).collect();
            let k_blk: Vec<f32> = (0..n_blk * n_head_kv * hd).map(|_| nxt()).collect();
            let v_blk: Vec<f32> = (0..n_blk * n_head_kv * hd).map(|_| nxt()).collect();

            let mut got = vec![0.0f32; n_blk * n_head * hd];
            let mut ts = AttnThreadScratch::default();
            unsafe {
                causal_swa_ring_attention_in_job(
                    0,
                    1,
                    n_head,
                    n_head_kv,
                    hd,
                    true,
                    ring.k.as_u16_slice().as_ptr(),
                    ring.vt.as_u16_slice().as_ptr(),
                    cap,
                    ring.v_stride,
                    0,
                    ring.valid_start,
                    kv_end,
                    kv_end,
                    n_blk,
                    &q,
                    &k_blk,
                    &v_blk,
                    got.as_mut_ptr(),
                    &mut ts,
                );
            }

            // Scalar reference over exact causal SWA window `[max(0, kv_end+b+1-cap)..kv_end)` + `[0..=b]`
            let scale = 1.0 / (hd as f32).sqrt();
            let group = n_head / n_head_kv;
            for head in 0..n_head {
                let kvh = head / group;
                for b in 0..n_blk {
                    let qh = &q[b * n_head * hd + head * hd..b * n_head * hd + (head + 1) * hd];
                    let win_start = (kv_end + b + 1).saturating_sub(cap).max(ring.valid_start);
                    let mut sc = Vec::new();
                    for t in win_start..kv_end {
                        let kh =
                            &k_hist[(t * n_head_kv + kvh) * hd..(t * n_head_kv + kvh + 1) * hd];
                        sc.push(dot_f32_slice(qh, kh) * scale);
                    }
                    for b2 in 0..=b {
                        let kh = &k_blk
                            [b2 * n_head_kv * hd + kvh * hd..b2 * n_head_kv * hd + (kvh + 1) * hd];
                        sc.push(dot_f32_slice(qh, kh) * scale);
                    }
                    let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = sc.iter().map(|&v| (v - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    let mut want = vec![0.0f32; hd];
                    for (i, t) in (win_start..kv_end).enumerate() {
                        let p = exps[i] / sum;
                        let vh =
                            &v_hist[(t * n_head_kv + kvh) * hd..(t * n_head_kv + kvh + 1) * hd];
                        for d in 0..hd {
                            want[d] += p * vh[d];
                        }
                    }
                    let n_ctx_w = kv_end - win_start;
                    for b2 in 0..=b {
                        let p = exps[n_ctx_w + b2] / sum;
                        let vh = &v_blk
                            [b2 * n_head_kv * hd + kvh * hd..b2 * n_head_kv * hd + (kvh + 1) * hd];
                        for d in 0..hd {
                            want[d] += p * vh[d];
                        }
                    }
                    let got_h =
                        &got[b * n_head * hd + head * hd..b * n_head * hd + (head + 1) * hd];
                    for d in 0..hd {
                        assert!(
                            (got_h[d] - want[d]).abs() < 2e-3,
                            "SWA ring mismatch kv_end={kv_end} head={head} b={b} d={d}: got={} want={}",
                            got_h[d],
                            want[d]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn wave4_sampling_boundaries_and_topk_slots() {
        let mut row: Vec<_> = (0..1031).map(|i| ((i * 73) % 59) as f32 - 29.).collect();
        for n in [1, 3, 4, 7, 8, 9, 17, 257, 1031] {
            let logits = &row[..n];
            let temp = 0.83f32;
            let inv = 1. / temp;
            let max = logits
                .iter()
                .map(|&v| v * inv)
                .fold(f32::NEG_INFINITY, f32::max);
            let mut expected: Vec<_> = logits.iter().map(|&v| (v * inv - max).exp()).collect();
            let norm = (1. / expected.iter().map(|&v| v as f64).sum::<f64>()) as f32;
            for v in &mut expected {
                *v *= norm;
            }
            let p = softmax_probs(logits, temp);
            assert!(p
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            for skip in [0, n / 2, n - 1, n] {
                for u in [0., 0.125, 0.5, f32::from_bits(1f32.to_bits() - 1), 1.] {
                    let target = if skip == n {
                        u
                    } else {
                        u * (1. - p[skip]).max(1e-12)
                    };
                    let mut last = 0;
                    let mut acc = 0.;
                    for (i, &v) in p.iter().enumerate() {
                        if i == skip {
                            continue;
                        }
                        last = i;
                        acc += v;
                        if target < acc {
                            break;
                        }
                    }
                    let got = if skip == n {
                        sample_softmax(logits, temp, u)
                    } else {
                        sample_residual(&p, skip, u)
                    };
                    assert_eq!(got as usize, last);
                }
            }
        }
        row[7] = f32::NAN;
        row[13] = -0.;
        row[14] = 0.;
        for k in [1, 4, 15, 16, 17, 32] {
            for end in [0, 7, 16, 23, 1031] {
                let mut want = vec![(u32::MAX, f32::NEG_INFINITY); k];
                let mut got = want.clone();
                let (a, b) = (0..end / 2, end / 2 + 1..end);
                for i in a.clone().chain(b.clone()) {
                    let mut slot = 0;
                    for j in 1..k {
                        if want[j].1 < want[slot].1 {
                            slot = j;
                        }
                    }
                    if row[i] > want[slot].1 {
                        want[slot] = (i as u32, row[i]);
                    }
                }
                extract_topk_two_ranges(&row, a, b, &mut got);
                assert_eq!(got, want);
            }
        }
    }

    #[test]
    fn dflash2_rank256_top16_greedy_selector_exact() {
        let rank = 256usize;
        let n_vocab = 64usize;
        let n_draft = 7usize;
        let top_k = 16usize;
        let mut rng = 0x517c_c1b7_2722_0a95u64;
        let mut nxt = || -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 11) as f64 / (1u64 << 53) as f64) as f32 * 0.4 - 0.2
        };
        let pred_tbl: Vec<f32> = (0..n_vocab * rank)
            .map(|_| bf16_to_f32_scalar(f32_to_bf16(nxt())))
            .collect();
        let succ_tbl: Vec<f32> = (0..n_vocab * rank)
            .map(|_| bf16_to_f32_scalar(f32_to_bf16(nxt())))
            .collect();
        let g_all: Vec<f32> = (0..n_draft * rank).map(|_| nxt()).collect();
        let mut cand_toks = [[0u32; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT];
        let mut cand_unary = [[f32::NEG_INFINITY; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT];
        let cand_lens = [top_k; DFLASH2_MAX_DRAFT];
        for s in 0..n_draft {
            for k in 0..top_k {
                cand_toks[s][k] = ((s * 7 + k * 3) % n_vocab) as u32;
                cand_unary[s][k] = nxt() * 3.0;
            }
        }
        let mut cond = vec![0.0f32; rank];
        let got = dflash2_select_greedy(
            5,
            n_draft,
            rank,
            &cand_toks,
            &cand_unary,
            &cand_lens,
            &g_all,
            &mut cond,
            |t, dst| dst.copy_from_slice(&pred_tbl[t as usize * rank..(t as usize + 1) * rank]),
            |t, dst| dst.copy_from_slice(&succ_tbl[t as usize * rank..(t as usize + 1) * rank]),
        );
        assert_eq!(got.len, n_draft);
        assert_eq!(got.survivals[0], 1.0);

        let mut prev = 5u32;
        let mut surv = 1.0f32;
        for s in 0..n_draft {
            let mut sc = Vec::with_capacity(top_k);
            for k in 0..top_k {
                let mut dot = 0.0f32;
                for r in 0..rank {
                    let p = pred_tbl[prev as usize * rank + r];
                    let su = succ_tbl[cand_toks[s][k] as usize * rank + r];
                    dot += p * g_all[s * rank + r] * su;
                }
                sc.push(cand_unary[s][k] + dot);
            }
            let (bk, &mx) = sc
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            let sum: f32 = sc.iter().map(|&v| (v - mx).exp()).sum();
            let prob = 1.0 / sum;
            surv *= prob;
            assert_eq!(got.tokens[s], cand_toks[s][bk]);
            assert!((got.probs[s] - prob).abs() < 1e-5);
            assert!((got.survivals[s + 1] - surv).abs() < 1e-5);
            prev = cand_toks[s][bk];
        }
    }

    #[test]
    fn dspark_max_ctx_window_attention_exact() {
        let cfg = DsparkConfig {
            n_layer: 1,
            n_embd: 32,
            n_ff: 64,
            n_head: 2,
            n_head_kv: 1,
            head_dim: 16,
            n_ctx_train: 64,
            rms_eps: 1e-6,
            rope_freq_base: 10000.0,
            block_size: 4,
            target_layers_raw: vec![1],
            tap_layers: vec![0],
            sample_from_anchor: true,
            has_confidence_head: false,
            mask_token_id: 0,
            markov_rank: 4,
            n_vocab: 32,
        };
        let mut kv = DraftKvCache::new(1, 1, 16, 32);
        let kv_start = 8usize;
        let kv_end = 16usize;
        kv.start = kv_start;
        kv.len = kv_end;
        // Fill garbage in [0..kv_start) and valid values in [kv_start..kv_end).
        let v_stride = kv.v_stride;
        {
            let kk = kv.k.as_u16_mut_slice();
            let kvt = kv.vt.as_u16_mut_slice();
            for pos in 0..kv_start {
                for d in 0..16 {
                    kk[pos * 16 + d] = f32_to_f16_bits(100.0);
                    kvt[d * v_stride + pos] = f32_to_f16_bits(100.0);
                }
            }
            for pos in kv_start..kv_end {
                for d in 0..16 {
                    let v = ((pos - kv_start) as f32 + 1.0) * 0.05;
                    kk[pos * 16 + d] = f32_to_f16_bits(v);
                    kvt[d * v_stride + pos] = f32_to_f16_bits(0.25);
                }
            }
        }
        let q = vec![0.1f32; 4 * 32];
        let k_blk = vec![0.1f32; 4 * 16];
        let v_blk = vec![0.25f32; 4 * 16];
        let mut out = vec![0.0f32; 4 * 32];
        let mut ts = AttnThreadScratch::default();
        unsafe {
            bidirectional_attention_in_job(
                0,
                1,
                &cfg,
                kv.k.as_u16_slice().as_ptr(),
                kv.vt.as_u16_slice().as_ptr(),
                kv.n_ctx,
                kv.v_stride,
                0,
                kv_start,
                kv_end,
                4,
                &q,
                &k_blk,
                &v_blk,
                out.as_mut_ptr(),
                &mut ts,
            );
        }
        // Because all valid values in [kv_start..kv_end) and block are 0.25 (while skipped [0..8) are 100.0),
        // every output element MUST be ~0.25, proving skipped prefix positions were completely ignored!
        for &v in &out {
            assert!((v - 0.25).abs() < 2e-3, "leaked skipped prefix KV: got {v}");
        }
    }

    #[test]
    fn dflash2_tree_best_first_invariants_branching_and_unimodal_parity() {
        let rank = 256usize;
        let n_vocab = 64usize;
        let n_draft = 7usize;
        let top_k = 16usize;
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut nxt = || -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 11) as f64 / (1u64 << 53) as f64) as f32 * 0.4 - 0.2
        };
        let pred_tbl: Vec<f32> = (0..n_vocab * rank)
            .map(|_| bf16_to_f32_scalar(f32_to_bf16(nxt())))
            .collect();
        let succ_tbl: Vec<f32> = (0..n_vocab * rank)
            .map(|_| bf16_to_f32_scalar(f32_to_bf16(nxt())))
            .collect();
        let g_all: Vec<f32> = (0..n_draft * rank).map(|_| nxt()).collect();
        let mut cond = vec![0.0f32; rank];

        // Case 1: Ambiguous multi-modal candidates -> must branch AND preserve every invariant.
        for trial in 0..8usize {
            let mut cand_toks = [[0u32; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT];
            let mut cand_unary = [[f32::NEG_INFINITY; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT];
            let cand_lens = [top_k; DFLASH2_MAX_DRAFT];
            for s in 0..n_draft {
                for k in 0..top_k {
                    cand_toks[s][k] = ((trial * 5 + s * 7 + k * 3) % n_vocab) as u32;
                    cand_unary[s][k] = if k < 2 {
                        1.0 + nxt() * 0.3
                    } else {
                        nxt() * 0.5
                    };
                }
            }
            let tree = dflash2_select_tree(
                (trial % n_vocab) as u32,
                DFLASH2_MAX_BLOCK,
                n_draft,
                rank,
                &cand_toks,
                &cand_unary,
                &cand_lens,
                &g_all,
                &mut cond,
                1.0,
                0.01,
                |t, dst| dst.copy_from_slice(&pred_tbl[t as usize * rank..(t as usize + 1) * rank]),
                |t, dst| dst.copy_from_slice(&succ_tbl[t as usize * rank..(t as usize + 1) * rank]),
            );
            assert!((2..=DFLASH2_MAX_BLOCK).contains(&tree.len));
            assert_eq!(tree.tokens[0], (trial % n_vocab) as u32);
            assert_eq!(tree.parents[0], -1);
            assert_eq!(tree.depth[0], 0);
            assert_eq!(tree.survivals[0], 1.0);
            // Verify strict topological ordering, monotonic non-increasing survival, exact depths,
            // and sibling deduplication under every parent (so every prefix 0..k is a valid subtree).
            for i in 1..tree.len {
                let p = tree.parents[i];
                assert!(
                    p >= 0 && (p as usize) < i,
                    "non-topological parent at {i}: {p}"
                );
                assert_eq!(tree.depth[i], tree.depth[p as usize] + 1);
                assert!(
                    tree.survivals[i] <= tree.survivals[i - 1],
                    "non-monotonic survival at {i}: {} > {}",
                    tree.survivals[i],
                    tree.survivals[i - 1]
                );
                for j in 1..i {
                    if tree.parents[j] == p {
                        assert_ne!(
                            tree.tokens[j], tree.tokens[i],
                            "duplicate sibling token under parent {p}"
                        );
                    }
                }
            }
            assert!(
                tree.is_branching(),
                "expected branching tree on ambiguous candidates (trial {trial})"
            );
        }

        // Case 2: Sharp unimodal candidates -> must emit exact same chain as dflash2_select_greedy!
        let mut uni_toks = [[0u32; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT];
        let mut uni_unary = [[f32::NEG_INFINITY; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT];
        let uni_lens = [top_k; DFLASH2_MAX_DRAFT];
        for s in 0..n_draft {
            for k in 0..top_k {
                uni_toks[s][k] = ((s * 9 + k) % n_vocab) as u32;
                uni_unary[s][k] = if k == 0 { 12.0 } else { -4.0 };
            }
        }
        let lin = dflash2_select_greedy(
            3,
            n_draft,
            rank,
            &uni_toks,
            &uni_unary,
            &uni_lens,
            &g_all,
            &mut cond,
            |t, dst| dst.copy_from_slice(&pred_tbl[t as usize * rank..(t as usize + 1) * rank]),
            |t, dst| dst.copy_from_slice(&succ_tbl[t as usize * rank..(t as usize + 1) * rank]),
        );
        let tree = dflash2_select_tree(
            3,
            DFLASH2_MAX_BLOCK,
            n_draft,
            rank,
            &uni_toks,
            &uni_unary,
            &uni_lens,
            &g_all,
            &mut cond,
            1.0,
            DEFAULT_DFLASH2_TREE_TAU_STOP,
            |t, dst| dst.copy_from_slice(&pred_tbl[t as usize * rank..(t as usize + 1) * rank]),
            |t, dst| dst.copy_from_slice(&succ_tbl[t as usize * rank..(t as usize + 1) * rank]),
        );
        assert_eq!(tree.len, 1 + lin.len);
        assert!(!tree.is_branching());
        for s in 0..lin.len {
            assert_eq!(tree.tokens[1 + s], lin.tokens[s]);
            assert_eq!(tree.parents[1 + s], s as i32);
            assert!((tree.survivals[1 + s] - lin.survivals[1 + s]).abs() < 1e-5);
        }

        // Case 3: High tau_stop stops expansion after root + top-1 depth-1 child.
        let pruned = dflash2_select_tree(
            3,
            DFLASH2_MAX_BLOCK,
            n_draft,
            rank,
            &uni_toks,
            &uni_unary,
            &uni_lens,
            &g_all,
            &mut cond,
            1.0,
            0.999_999,
            |t, dst| dst.copy_from_slice(&pred_tbl[t as usize * rank..(t as usize + 1) * rank]),
            |t, dst| dst.copy_from_slice(&succ_tbl[t as usize * rank..(t as usize + 1) * rank]),
        );
        assert!(pruned.len >= 2 && pruned.len <= DFLASH2_MAX_BLOCK);
    }

    fn write_stub_dflash_gguf(path: &Path, is_dflash2: bool, n_embd: u32, n_vocab: u64) {
        let mut b = GgufWriter {
            kv: Vec::new(),
            n_kv: 0,
            tensors: Vec::new(),
        };
        b.str("general.architecture", "dflash");
        b.u32("dflash.embedding_length", n_embd);
        if is_dflash2 {
            b.tensors.push((
                "blk.0.attn_conv_base".into(),
                vec![4],
                GgmlType::F32,
                vec![0u8; 16],
            ));
            b.tensors.push((
                "selector_hidden.weight".into(),
                vec![4, 4],
                GgmlType::F32,
                vec![0u8; 64],
            ));
            b.tensors.push((
                "selector_predecessor.weight".into(),
                vec![4, n_vocab],
                GgmlType::F32,
                vec![0u8; 16 * (n_vocab as usize)],
            ));
        } else {
            b.tensors.push((
                "markov_w1.weight".into(),
                vec![4, n_vocab],
                GgmlType::F32,
                vec![0u8; 16 * (n_vocab as usize)],
            ));
        }
        b.write(path);
    }

    fn write_stub_qwen4_gguf(path: &Path) {
        let mut b = GgufWriter {
            kv: Vec::new(),
            n_kv: 0,
            tensors: Vec::new(),
        };
        b.str("general.architecture", "qwen4exp");
        b.u32("qwen4exp.embedding_length", 2048);
        b.u32("qwen4exp.block_count", 40);
        b.tensors.push((
            "token_embd.weight".into(),
            vec![2048, 64],
            GgmlType::F32,
            vec![0u8; 2048 * 64 * 4],
        ));
        b.write(path);
    }

    #[test]
    fn companion_draft_discovery_tiers_and_header_filtering() {
        let root =
            std::env::temp_dir().join(format!("oxe-companion-draft-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let target_dir = root.join("models").join("MiniCPM5-GGUF");
        std::fs::create_dir_all(&target_dir).unwrap();
        let target = target_dir.join("minicpm5.gguf");
        mini_minicpm5_model(&target); // n_embd = 256, n_vocab = 64

        // Initially no companion draft -> None.
        assert_eq!(find_companion_draft(&target), None);

        // Tier 1: explicit path wins; opt-out via "none" or spec_disabled returns None.
        let fake_explicit = root.join("explicit.gguf");
        assert_eq!(
            resolve_companion_draft(&target, Some(fake_explicit.to_str().unwrap()), false),
            Some(fake_explicit.clone())
        );
        assert_eq!(resolve_companion_draft(&target, Some("none"), false), None);
        assert_eq!(
            resolve_companion_draft(&target, Some(fake_explicit.to_str().unwrap()), true),
            None
        );

        // Tier 3 (parent/..): sibling `*DSpark*` with mismatched n_embd or n_vocab is rejected!
        let bad_sib = root.join("models").join("MiniCPM5-DSpark-Bad");
        std::fs::create_dir_all(&bad_sib).unwrap();
        write_stub_dflash_gguf(&bad_sib.join("wrong_embd.gguf"), false, 512, 64);
        write_stub_dflash_gguf(&bad_sib.join("wrong_vocab.gguf"), false, 256, 128);
        write_stub_dflash_gguf(&bad_sib.join("wrong_family_dflash2.gguf"), true, 256, 64);
        assert_eq!(find_companion_draft(&target), None);

        // Tier 3 (parent/..): matching `*DSpark*` draft is discovered!
        let good_sib = root.join("models").join("MiniCPM5-DSpark-Good");
        std::fs::create_dir_all(&good_sib).unwrap();
        let sib_draft = good_sib.join("dspark.gguf");
        write_stub_dflash_gguf(&sib_draft, false, 256, 64);
        assert_eq!(find_companion_draft(&target), Some(sib_draft.clone()));

        // Tier 2: same-directory draft takes priority over Tier 3 sibling directory!
        let same_draft = target_dir.join("same_dir_dspark.gguf");
        write_stub_dflash_gguf(&same_draft, false, 256, 64);
        assert_eq!(find_companion_draft(&target), Some(same_draft));

        // Tier 3 (parent/../..): Qwen4 nested quant subdir discovers `*DFlash2*` sibling two levels up!
        let q4_dir = root.join("q4root").join("Qwen4-35B").join("IQ3_S");
        let q4_df_dir = root.join("q4root").join("Qwen4-35B-DFlash2-GGUF");
        std::fs::create_dir_all(&q4_dir).unwrap();
        std::fs::create_dir_all(&q4_df_dir).unwrap();
        let q4_model = q4_dir.join("qwen4.gguf");
        write_stub_qwen4_gguf(&q4_model);
        let q4_draft = q4_df_dir.join("qwen4-dflash2.gguf");
        write_stub_dflash_gguf(&q4_draft, true, 2048, 64);
        assert_eq!(find_companion_draft(&q4_model), Some(q4_draft));

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn probe_npu_device_custom_prefix() {
        let root = std::env::temp_dir().join(format!("oxe-npu-prefix-{}", std::process::id()));
        let dsp = root.join("lib/oxe/dsp");
        let exe = root.join("bin/oxe-server");
        let dev = root.join("fastrpc-cdsp");
        let lib = root.join("libcdsprpc.so");
        std::fs::create_dir_all(&dsp).unwrap();
        std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
        for path in [
            &dev,
            &lib,
            &exe,
            &dsp.join("liboxn_skel_v73.so"),
            &dsp.join("fastrpc_shell_unsigned_3"),
        ] {
            std::fs::write(path, b"").unwrap();
        }
        let mut dirs = Vec::new();
        add_bundled_dsp_dirs(&exe, &mut dirs);
        let info = probe_npu_device_in(&dev, &[lib], &dirs).unwrap();
        assert_eq!(info.dsp_library_path, dsp.display().to_string());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn probe_npu_device_requires_all_artifacts() {
        let root = std::env::temp_dir().join(format!("oxe-npu-probe-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dsp_user = root.join("user_dsp");
        let dsp_sys = root.join("sys_dsp");
        std::fs::create_dir_all(&dsp_user).unwrap();
        std::fs::create_dir_all(&dsp_sys).unwrap();
        let dev = root.join("fastrpc-cdsp");
        let lib = root.join("libcdsprpc.so");

        // Missing device -> None
        assert_eq!(
            probe_npu_device_in(
                &dev,
                std::slice::from_ref(&lib),
                &[dsp_user.clone(), dsp_sys.clone()]
            ),
            None
        );

        // Device exists, lib missing -> None
        std::fs::write(&dev, b"").unwrap();
        assert_eq!(
            probe_npu_device_in(
                &dev,
                std::slice::from_ref(&lib),
                &[dsp_user.clone(), dsp_sys.clone()]
            ),
            None
        );

        // Lib exists, shell/skel missing -> None
        std::fs::write(&lib, b"").unwrap();
        assert_eq!(
            probe_npu_device_in(
                &dev,
                std::slice::from_ref(&lib),
                &[dsp_user.clone(), dsp_sys.clone()]
            ),
            None
        );

        // Shell in sys_dsp, skel in user_dsp -> Some!
        std::fs::write(dsp_sys.join("fastrpc_shell_unsigned_3"), b"").unwrap();
        assert_eq!(
            probe_npu_device_in(
                &dev,
                std::slice::from_ref(&lib),
                &[dsp_user.clone(), dsp_sys.clone()]
            ),
            None
        );
        std::fs::write(dsp_user.join("liboxn_skel_v73.so"), b"").unwrap();
        let info = probe_npu_device_in(
            &dev,
            std::slice::from_ref(&lib),
            &[dsp_user.clone(), dsp_sys.clone()],
        )
        .expect("all NPU artifacts present");
        assert_eq!(info.fastrpc_lib, lib);
        assert_eq!(
            info.dsp_library_path,
            format!("{};{}", dsp_user.display(), dsp_sys.display())
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn dspark_tree_selector_invariants_and_branching() {
        let de = 16usize;
        let rank = 16usize;
        let n_draft = 4usize;
        let vocab = 32usize;

        // Deterministic BF16 Markov embeddings: w1[tok] and w2[tok]
        let mut markov_w1 = vec![0u16; vocab * rank];
        let mut markov_w2 = vec![0u16; vocab * rank];
        for tok in 0..vocab {
            let v = det_vec(rank, 900 + tok as u64, 0.05);
            for r in 0..rank {
                markov_w1[tok * rank + r] = f32_to_bf16(v[r]);
                markov_w2[tok * rank + r] = f32_to_bf16(v[r]);
            }
        }

        // Slot 0 has two nearly tied candidates (tokens 10 & 11) so tree MUST branch at root!
        let mut top64_glob = vec![(u32::MAX, f32::NEG_INFINITY); n_draft * MARKOV_TOP_K];
        let mut top64_cnts = [4usize; 4];
        top64_glob[0] = (10, 4.0);
        top64_glob[1] = (11, 3.95);
        top64_glob[2] = (12, 1.0);
        top64_glob[3] = (13, 0.5);
        for s in 1..n_draft {
            top64_glob[s * MARKOV_TOP_K] = ((14 + s) as u32, 3.5);
            top64_glob[s * MARKOV_TOP_K + 1] = ((20 + s) as u32, 3.4);
            top64_glob[s * MARKOV_TOP_K + 2] = ((24 + s) as u32, 0.2);
            top64_glob[s * MARKOV_TOP_K + 3] = ((28 + s) as u32, 0.1);
        }
        let u_norm = vec![0.1f32; n_draft * de];
        let conf_w = vec![0.0f32; de + rank];
        let mut w1_f32 = vec![0.0f32; rank];

        // High confidence (sigmoid(2.0) ~= 0.88): should build branching tree up to max_nodes = 8!
        let (tree, evals) = dspark_select_tree(
            7,
            MAX_LANES,
            0,
            n_draft,
            de,
            rank,
            &top64_glob,
            &top64_cnts,
            &u_norm,
            &markov_w1,
            &markov_w2,
            None,
            Some(&conf_w),
            2.0,
            DEFAULT_DSPARK_TREE_TAU_STOP,
            &mut w1_f32,
        );
        assert!(evals > 0);
        assert_eq!(tree.tokens[0], 7);
        assert_eq!(tree.parents[0], -1);
        assert_eq!(tree.depth[0], 0);
        assert_eq!(tree.survivals[0], 1.0);
        assert!(tree.len >= 4 && tree.len <= MAX_LANES);

        // Verify strict topological order, valid depth, non-increasing survival, and parent dedup!
        let mut root_children = 0usize;
        for i in 1..tree.len {
            let p = tree.parents[i];
            assert!(p >= 0 && (p as usize) < i, "non-topological parent at {i}");
            assert_eq!(tree.depth[i], tree.depth[p as usize] + 1);
            assert!(
                tree.survivals[i] <= tree.survivals[i - 1],
                "survivals not non-increasing at {i}: {} > {}",
                tree.survivals[i],
                tree.survivals[i - 1]
            );
            if p == 0 {
                root_children += 1;
            }
            for j in 1..i {
                assert!(
                    !(tree.parents[j] == p && tree.tokens[j] == tree.tokens[i]),
                    "duplicate sibling token {} under parent {p}",
                    tree.tokens[i]
                );
            }
        }
        assert!(
            root_children >= 2,
            "expected bimodal slot 0 to branch at root, got {root_children} children"
        );

        // Very low confidence (sigmoid(-5.0) ~= 0.0067 < tau_stop=0.05): prunes to root + 1 child!
        let (pruned, _) = dspark_select_tree(
            7,
            MAX_LANES,
            0,
            n_draft,
            de,
            rank,
            &top64_glob,
            &top64_cnts,
            &u_norm,
            &markov_w1,
            &markov_w2,
            None,
            Some(&conf_w),
            -5.0,
            DEFAULT_DSPARK_TREE_TAU_STOP,
            &mut w1_f32,
        );
        assert_eq!(
            pruned.len, 2,
            "low conf_proj should prune tree after 1st child"
        );

        // Empty candidates -> root only
        top64_cnts[0] = 0;
        let (root_only, _) = dspark_select_tree(
            7,
            MAX_LANES,
            0,
            n_draft,
            de,
            rank,
            &top64_glob,
            &top64_cnts,
            &u_norm,
            &markov_w1,
            &markov_w2,
            None,
            None,
            0.0,
            DEFAULT_DSPARK_TREE_TAU_STOP,
            &mut w1_f32,
        );
        assert_eq!(root_only.len, 1);
    }

    #[cfg(target_arch = "aarch64")]
    mod sampled_tree;

    #[test]
    fn dspark_tree_lossless_parity_vs_plain_and_rewind() {
        let dir = std::env::temp_dir().join(format!("oxe-dspark-tree-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target_path = dir.join("target.gguf");
        let draft_path = dir.join("draft.gguf");
        mini_minicpm5_model(&target_path);
        write_synthetic_dspark(&draft_path);

        let opt = LoadOptions {
            cache_dir: Some(dir.join("cache")),
            progress: false,
            threads: 2,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&target_path, 2, 256, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let cfg = EngineConfig {
            n_ctx: 256,
            logits: true,
            trace: false,
            profile: false,
        };

        let prompt: Vec<u32> = vec![1, 7, 13, 19, 23, 31, 41, 11];
        let n_gen = 24usize;

        // Reference plain greedy decode (tokens + full logits at every step)
        let plain_eng = Engine::new(plan, ws, cfg.clone()).unwrap();
        let mut plain_toks = Vec::with_capacity(n_gen);
        let mut plain_logits = Vec::with_capacity(n_gen);
        let mut next = plain_eng.prefill(&pool, &prompt, 8).unwrap();
        plain_toks.push(next);
        plain_logits.push(plain_eng.logits().to_vec());
        while plain_toks.len() < n_gen {
            next = plain_eng.step(&pool, next);
            plain_toks.push(next);
            plain_logits.push(plain_eng.logits().to_vec());
        }

        // Tree-DSpark speculative decode
        let mut eng = Engine::with_options(
            plan,
            ws,
            cfg,
            EngineOptions {
                verify_lanes: MAX_LANES,
                ..Default::default()
            },
        )
        .unwrap();
        let draft = DsparkModel::load_with_quant(
            &draft_path,
            plan.desc.n_layer,
            plan.desc.n_embd,
            plan.desc.n_vocab,
            256,
            2,
            DsparkQuant::Q8_0,
        )
        .unwrap();
        // Verify THP-backed KV alignment (at least 64-byte aligned on Linux; 2 MiB for >=2 MiB)
        assert_eq!((draft.kv.k.as_ptr() as usize) % 64, 0);
        assert_eq!((draft.kv.vt.as_ptr() as usize) % 64, 0);

        let mut driver = DsparkDriver::new(&mut eng, draft, 7).unwrap();
        driver.tree_enabled = true;
        driver.sam_enabled = false; // Force neural Tree-DSpark on every step!

        let mut tree_toks = Vec::with_capacity(n_gen);
        let mut tree_logits = Vec::with_capacity(n_gen);
        let mut cur = driver.prefill_batched(&eng, &pool, &pool, &prompt, 8);
        tree_toks.push(cur);
        tree_logits.push(eng.logits().to_vec());
        let mut step_out = Vec::new();
        while tree_toks.len() < n_gen {
            driver.step_tree(&eng, &pool, cur, &mut step_out);
            let path = driver.last_path();
            assert_eq!(path.len(), step_out.len());
            assert_eq!(path[0], 0);
            for (i, &ln) in path.iter().enumerate() {
                if tree_toks.len() < n_gen {
                    tree_toks.push(step_out[i]);
                    tree_logits.push(eng.logits_lane(ln).to_vec());
                }
            }
            cur = *step_out.last().unwrap();
        }

        assert_eq!(
            tree_toks, plain_toks,
            "Tree-DSpark MUST be 100% bit-identical to plain greedy decode"
        );
        for i in 0..n_gen {
            assert_eq!(
                tree_logits[i], plain_logits[i],
                "Tree-DSpark logits_lane(path[i]) diverged at step {i}"
            );
        }

        // Verify rewind() after a tree step keeps engine, KV, SAM, and last_path consistent!
        let pos_before = eng.pos();
        driver.step_tree(&eng, &pool, cur, &mut step_out);
        driver.rewind(&eng, 1);
        assert_eq!(eng.pos(), pos_before + 1);
        assert_eq!(driver.model.kv_len(), pos_before + 1);
        assert_eq!(driver.sam.len(), pos_before + 1);
        assert_eq!(driver.last_path(), &[0]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v052_hybrid_sam_min2_unified_tree_and_q80_hot_vocab() {
        // 1. Unit-test SAM (min_match >= 2) branch extraction & unified tree invariants
        let mut sam = SuffixAutomaton::new();
        // Bigram (10, 20) appears twice with different continuations; trigram (30, 40, 50) appears once.
        sam.extend_slice(&[
            10, 20, 100, 101, 102, 30, 40, 50, 200, 201, 202, 10, 20, 110, 111,
        ]);

        // Miss: zero allocations, tree untouched
        let mut tree = DsparkTreeDraft::root_only(999);
        tree.tokens[1] = 77;
        tree.parents[1] = 0;
        tree.depth[1] = 1;
        tree.survivals[1] = 0.70;
        tree.raw_survivals[1] = 0.70;
        tree.len = 2;
        assert_eq!(merge_sam_into_dspark_tree(&sam, 999, 2, 8, &mut tree), 0);
        assert_eq!(tree.len, 2);
        assert_eq!(tree.tokens[1], 77);

        // Bigram match (min_match=2) on suffix ending with `10` followed by `x_anchor=20`:
        // should graft latest [110, 111] AND first [100, 101, 102] without displacing neural node 77!
        sam.extend(10);
        let branches = sam.query_tree_branches(20, 2, 2, 5);
        assert_eq!(branches.len(), 2, "expected 2 distinct bigram branches");
        assert_eq!(branches[0].0, 2);
        assert_eq!(branches[0].1[0], 110);
        assert_eq!(branches[1].1[0], 100);

        let mut dtree = DsparkTreeDraft::root_only(20);
        dtree.tokens[1] = 110; // agrees with SAM branch 0!
        dtree.parents[1] = 0;
        dtree.depth[1] = 1;
        dtree.survivals[1] = 0.55;
        dtree.raw_survivals[1] = 0.55;
        dtree.tokens[2] = 77; // neural-only sibling
        dtree.parents[2] = 0;
        dtree.depth[2] = 1;
        dtree.survivals[2] = 0.50;
        dtree.raw_survivals[2] = 0.50;
        dtree.len = 3;

        let hits = merge_sam_into_dspark_tree(&sam, 20, 2, 8, &mut dtree);
        assert!(hits >= 3);
        assert!(dtree.len >= 5 && dtree.len <= 8);
        assert_eq!(dtree.tokens[0], 20);
        assert_eq!(dtree.parents[0], -1);
        // Synergy boost: 110 agreed with SAM so its survival rose above 0.55!
        let pos_110 = (1..dtree.len)
            .find(|&i| dtree.parents[i] == 0 && dtree.tokens[i] == 110)
            .expect("node 110 preserved");
        assert!(dtree.survivals[pos_110] > 0.55);
        // Downstream SAM token 111 grafted under 110!
        assert!(
            (1..dtree.len).any(|i| dtree.parents[i] == pos_110 as i32 && dtree.tokens[i] == 111),
            "expected SAM continuation 111 grafted under 110"
        );
        // Strict topological + non-increasing survival + deduplicated sibling invariants
        for i in 1..dtree.len {
            assert!(dtree.parents[i] >= 0 && (dtree.parents[i] as usize) < i);
            assert!(dtree.survivals[i] <= dtree.survivals[i - 1] + 1e-6);
            assert_eq!(dtree.depth[i], dtree.depth[dtree.parents[i] as usize] + 1);
            for j in (i + 1)..dtree.len {
                assert!(
                    !(dtree.parents[i] == dtree.parents[j] && dtree.tokens[i] == dtree.tokens[j]),
                    "duplicate sibling in unified tree"
                );
            }
        }

        // Same invariants for DFlash2TreeDraft merger
        let mut f2tree = DFlash2TreeDraft::default();
        f2tree.tokens[0] = 20;
        f2tree.parents[0] = -1;
        f2tree.depth[0] = 0;
        f2tree.survivals[0] = 1.0;
        f2tree.len = 1;
        let f2_hits = merge_sam_into_dflash2_tree(&sam, 20, 2, 8, &mut f2tree);
        assert!(f2_hits >= 2);
        assert!(f2tree.len >= 3 && f2tree.len <= 8);
        for i in 1..f2tree.len {
            assert!(f2tree.parents[i] >= 0 && (f2tree.parents[i] as usize) < i);
            assert!(f2tree.survivals[i] <= f2tree.survivals[i - 1] + 1e-6);
        }

        // 2. End-to-end 100% lossless parity: Hybrid SAM (min>=2) + Tree-DSpark == Plain decode!
        let dir =
            std::env::temp_dir().join(format!("oxe-hybrid-sam-tree-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target_path = dir.join("target.gguf");
        let draft_path = dir.join("draft.gguf");
        mini_minicpm5_model(&target_path);
        write_synthetic_dspark(&draft_path);
        let opt = LoadOptions {
            cache_dir: Some(dir.join("cache")),
            progress: false,
            threads: 2,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&target_path, 2, 256, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let cfg = EngineConfig {
            n_ctx: 256,
            logits: true,
            trace: false,
            profile: false,
        };
        // Prompt with repeated bigrams/trigrams to trigger SAM min_match=2..4 inside step_tree
        let prompt: Vec<u32> = vec![1, 7, 13, 19, 7, 13, 23, 31, 7, 13, 19, 11];
        let n_gen = 24usize;

        let plain_eng = Engine::new(plan, ws, cfg.clone()).unwrap();
        let mut plain_toks = Vec::with_capacity(n_gen);
        let mut plain_logits = Vec::with_capacity(n_gen);
        let mut next = plain_eng.prefill(&pool, &prompt, 12).unwrap();
        plain_toks.push(next);
        plain_logits.push(plain_eng.logits().to_vec());
        while plain_toks.len() < n_gen {
            next = plain_eng.step(&pool, next);
            plain_toks.push(next);
            plain_logits.push(plain_eng.logits().to_vec());
        }

        let mut eng = Engine::with_options(
            plan,
            ws,
            cfg,
            EngineOptions {
                verify_lanes: MAX_LANES,
                ..Default::default()
            },
        )
        .unwrap();
        let draft = DsparkModel::load_with_quant(
            &draft_path,
            plan.desc.n_layer,
            plan.desc.n_embd,
            plan.desc.n_vocab,
            256,
            2,
            DsparkQuant::Q8_0,
        )
        .unwrap();
        let mut driver = DsparkDriver::new(&mut eng, draft, 7).unwrap();
        driver.tree_enabled = true;
        driver.sam_enabled = true;
        driver.sam_tree_min_match = 2;

        let mut tree_toks = Vec::with_capacity(n_gen);
        let mut tree_logits = Vec::with_capacity(n_gen);
        let mut cur = driver.prefill_batched(&eng, &pool, &pool, &prompt, 12);
        tree_toks.push(cur);
        tree_logits.push(eng.logits().to_vec());
        let mut step_out = Vec::new();
        while tree_toks.len() < n_gen {
            driver.step_tree(&eng, &pool, cur, &mut step_out);
            let path = driver.last_path();
            for (i, &ln) in path.iter().enumerate() {
                if tree_toks.len() < n_gen {
                    tree_toks.push(step_out[i]);
                    tree_logits.push(eng.logits_lane(ln).to_vec());
                }
            }
            cur = *step_out.last().unwrap();
        }
        assert_eq!(
            tree_toks, plain_toks,
            "Hybrid SAM(min>=2)+Tree-DSpark MUST be 100% bit-identical to plain greedy decode"
        );
        for i in 0..n_gen {
            assert_eq!(
                tree_logits[i], plain_logits[i],
                "Hybrid SAM(min>=2)+Tree-DSpark logits diverged at step {i}"
            );
        }

        // 3. Verify Q8_0 2-slice prompt-union hot-vocab head (`DFlash2VocabHead`)
        let mut vh = DFlash2VocabHead::build(&target_path, QType::Q8_0, 16, 16, 2).unwrap();
        assert_eq!(vh.qtype, QType::Q8_0);
        assert_eq!(vh.static_rows(), 16);
        assert_eq!(vh.dyn_rows(), 0);
        let added = vh.observe_tokens(&[1, 5, 20, 35, 50, 20]);
        assert_eq!(added, 3); // 20, 35, 50 are outside 0..16
        assert_eq!(vh.dyn_rows(), 4); // padded to Q8_0 nr=4
        assert_eq!(vh.active_rows(), 20);
        assert_eq!(vh.row_to_token(16), 20);
        assert_eq!(vh.row_to_token(17), 35);
        assert_eq!(vh.row_to_token(18), 50);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dflash2_raw_survivals_never_overestimated_by_sibling_bonus() {
        let rank = 64usize;
        let n_vocab = 32usize;
        let n_draft = 7usize;
        let top_k = 8usize;
        let pred_tbl = vec![0.0f32; n_vocab * rank];
        let succ_tbl = vec![0.0f32; n_vocab * rank];
        let g_all = vec![0.0f32; n_draft * rank];
        let mut cond = vec![0.0f32; rank];

        // Construct bimodal logits at depth 1 (top-2 tokens nearly equal: ~0.48 / ~0.48)
        // so sibling #2 would get 1.15x priority bonus (0.552 > 0.48) if leaked into survivals!
        let mut cand_toks = [[0u32; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT];
        let mut cand_unary = [[f32::NEG_INFINITY; DFLASH2_MAX_TOPK]; DFLASH2_MAX_DRAFT];
        let cand_lens = [top_k; DFLASH2_MAX_DRAFT];
        for s in 0..n_draft {
            for k in 0..top_k {
                cand_toks[s][k] = ((s * 4 + k + 1) % n_vocab) as u32;
                cand_unary[s][k] = match k {
                    0 => 4.0,
                    1 => 3.98,
                    _ => -2.0,
                };
            }
        }
        let tree = dflash2_select_tree(
            0,
            DFLASH2_MAX_TREE,
            n_draft,
            rank,
            &cand_toks,
            &cand_unary,
            &cand_lens,
            &g_all,
            &mut cond,
            1.0,
            0.01,
            |t, dst| dst.copy_from_slice(&pred_tbl[t as usize * rank..(t as usize + 1) * rank]),
            |t, dst| dst.copy_from_slice(&succ_tbl[t as usize * rank..(t as usize + 1) * rank]),
        );
        assert!(tree.is_branching());
        assert!((tree.raw_survivals[0] - 1.0).abs() < 1e-6);
        assert!((tree.survivals[0] - 1.0).abs() < 1e-6);
        for i in 1..tree.len {
            // Neither survivals[] nor raw_survivals[] may ever exceed true un-bonused probability!
            assert!(
                tree.survivals[i] <= tree.raw_survivals[i] + 1e-6,
                "sibling survival inflated at {i}: surv={} > raw={}",
                tree.survivals[i],
                tree.raw_survivals[i]
            );
            assert!(
                tree.survivals[i] <= tree.survivals[i - 1] + 1e-6,
                "non-monotonic survivals at {i}"
            );
        }
        // Sum of children raw_survivals under any parent u MUST NOT exceed raw_survivals[u]!
        for u in 0..tree.len {
            let child_sum: f32 = (u + 1..tree.len)
                .filter(|&c| tree.parents[c] == u as i32)
                .map(|c| tree.raw_survivals[c])
                .sum();
            assert!(
                child_sum <= tree.raw_survivals[u] + 1e-5,
                "parent {u} children sum {child_sum} > parent raw_survival {}",
                tree.raw_survivals[u]
            );
        }
    }

    #[test]
    fn concave_moe_160e_top16_cost_model_and_calibration() {
        let cm = SpecCostModel::new();
        assert_eq!(cm.n_expert(), 160);
        assert_eq!(cm.n_expert_used(), 16);
        assert!(cm.is_moe());

        // Cold-start MiniCPM5 160E/top-16 concave verify curve:
        // V(1) ≈ 17.50 ms, dV(2) ≈ 6.93 ms/tok, dV(16) ≈ 2.01 ms/tok (~3.4x concavity!).
        let v1 = cm.predict_verify_ms(1);
        let v2 = cm.predict_verify_ms(2);
        let v15 = cm.predict_verify_ms(15);
        let v16 = cm.predict_verify_ms(16);
        let dv2 = v2 - v1;
        let dv16 = v16 - v15;
        assert!((v1 - 17.50).abs() < 0.1, "V(1)={v1}");
        assert!((dv2 - 6.93).abs() < 0.05, "dV(2)={dv2}");
        assert!((dv16 - 2.01).abs() < 0.05, "dV(16)={dv16}");
        assert!(
            dv2 / dv16 > 3.2,
            "expected >3.2x concavity, got {}",
            dv2 / dv16
        );

        // Sibling branches are strictly cheaper than chain nodes on MoE (NO spurious branch penalty).
        let v6_chain = cm.predict_verify_tree_ms(6, 0);
        let v6_tree = cm.predict_verify_tree_ms(6, 2);
        assert!(
            v6_tree < v6_chain,
            "expected sibling discount: tree={v6_tree} >= chain={v6_chain}"
        );

        // Online 3-parameter calibration recovers ground-truth concave curve across M = 1..=16.
        let mut cal_cm = SpecCostModel::for_model(160, 16);
        let gt = |m: usize, s: usize, alpha: f64| -> f64 {
            let n_eff = (m - s) as f64 + alpha * (s as f64);
            let u = 160.0 * (1.0 - (1.0 - 16.0 / 160.0f64).powf(n_eff));
            14.0 + 0.60 * u + 0.80 * (m - 1) as f64
        };
        for m in [1usize, 2, 4, 8, 12, 16] {
            for _ in 0..8 {
                cal_cm.observe_verify_tree(m, 0, gt(m, 0, 0.55));
            }
        }
        for m in 1..=16 {
            let pred = cal_cm.predict_verify_ms(m);
            let want = gt(m, 0, 0.55);
            assert!(
                (pred - want).abs() < 0.5,
                "online concave refit mismatch at M={m}: pred={pred:.3} want={want:.3}"
            );
        }
        // Online sibling_alpha adapts downward when true sibling overlap is stronger (0.50 < 0.65).
        let alpha_before = cal_cm.sibling_alpha();
        for _ in 0..20 {
            cal_cm.observe_verify_tree(8, 3, gt(8, 3, 0.50));
        }
        assert!(
            cal_cm.sibling_alpha() < alpha_before,
            "expected sibling_alpha to adapt downward: before={alpha_before} after={}",
            cal_cm.sibling_alpha()
        );

        // Dense target (e.g. Nanbeige4.3-3B) has c_exp == 0 and sibling_alpha == 1.0.
        let dense = SpecCostModel::for_model(0, 0);
        assert!(!dense.is_moe());
        assert_eq!(dense.c_exp(), 0.0);
        assert_eq!(dense.sibling_alpha(), 1.0);
        assert!((dense.predict_verify_tree_ms(6, 2) - dense.predict_verify_ms(6)).abs() < 1e-6);
    }

    #[test]
    fn sequoia_2d_tree_dp_and_conditional_2block_chaining() {
        let cm = SpecCostModel::new(); // MiniCPM5 160E/top-16 concave model

        // 1. Bimodal fork: root splits 50/50 (0.49 vs 0.49), each branch has a strong chain (0.95^k).
        //    Exact 2D Tree-DP MUST beat the best greedy linear chain!
        let mut bimodal = CandidateTree::root_only(1);
        let b0 = bimodal.push(0, 10, 0.49).unwrap();
        let b1 = bimodal.push(0, 20, 0.49).unwrap();
        let mut p0 = b0;
        let mut p1 = b1;
        let mut s = 0.49f32;
        for step in 1..=6u32 {
            s *= 0.95;
            p0 = bimodal.push(p0, 10 + step, s).unwrap();
            p1 = bimodal.push(p1, 20 + step, s).unwrap();
        }
        let sel_bi = cm.select_optimal_subtree_2d(&bimodal, 12, 1.0, 0.0);
        assert!(
            sel_bi.is_branching(),
            "expected 2D Tree-DP to branch on bimodal fork"
        );
        assert!(sel_bi.n_siblings >= 1);
        // Compare against best linear chain (single branch, max 7 drafts = 8 nodes):
        let mut best_linear_tps = 0.0f64;
        let mut lin_exp = 1.0f64;
        let mut ls = 0.49f64;
        for k in 1..=7 {
            lin_exp += ls;
            ls *= 0.95;
            let tps = lin_exp / (cm.draft_ms + cm.predict_verify_tree_ms(k + 1, 0));
            best_linear_tps = best_linear_tps.max(tps);
        }
        assert!(
            sel_bi.tps > best_linear_tps * 1.05,
            "2D Tree-DP ({:.5}) should decisively beat greedy linear ({:.5}) on bimodal fork",
            sel_bi.tps,
            best_linear_tps
        );

        // 2. High entropy: 4 equal depth-1 siblings (0.25 each), weak depth-2 (0.04) ->
        //    2D Tree-DP MUST collapse to a shallow wide tree (max_depth == 1, >= 2 siblings)!
        let mut wide = CandidateTree::root_only(1);
        for k in 0..4u32 {
            let c = wide.push(0, 100 + k, 0.25).unwrap();
            let _ = wide.push(c, 200 + k, 0.04);
        }
        // Use low per-token verify slope (like Nanbeige dense or calibrated fast verify) so depth-1
        // siblings are positive EV while depth-2 (0.04) is negative EV.
        let mut fast_cm = SpecCostModel::for_model(0, 0);
        fast_cm.observe_draft(2.0);
        fast_cm.observe_verify(1, 50.0);
        fast_cm.observe_verify(8, 64.0);
        let sel_wide = fast_cm.select_optimal_subtree_2d(&wide, 8, 1.0, 0.0);
        assert_eq!(
            sel_wide.max_depth(),
            1,
            "expected shallow tree on high entropy, got depth {}",
            sel_wide.max_depth()
        );
        assert!(
            sel_wide.n_siblings >= 2,
            "expected wide branching tree (>=2 siblings), got {}",
            sel_wide.n_siblings
        );

        // 3. High confidence chain (0.95^k for k=1..14) with weak root sibling (0.03) ->
        //    2D Tree-DP MUST stretch to a pure deep chain (no siblings, full budget)!
        let mut deep = CandidateTree::root_only(1);
        let _ = deep.push(0, 999, 0.03); // weak sibling
        let mut cur = 0usize;
        let mut cs = 1.0f32;
        for step in 1..=14u32 {
            cs *= 0.95;
            cur = deep.push(cur, 300 + step, cs).unwrap();
        }
        let sel_deep = cm.select_optimal_subtree_2d(&deep, 15, 1.0, 0.0);
        assert!(
            !sel_deep.is_branching(),
            "expected pure deep chain on high confidence"
        );
        assert_eq!(sel_deep.n_siblings, 0);
        assert_eq!(sel_deep.len, 15);
        assert_eq!(sel_deep.max_depth(), 14);

        // 4. Conditional 2-Block Chaining gate (`OXE_SPEC_2BLOCK`):
        //    NEVER triggers when S_7 < 0.55, when SAM bypassed, when max_verify < 12, or disabled.
        assert!(!should_chain_second_block(true, false, 16, 0.549));
        assert!(!should_chain_second_block(true, false, 16, 0.20));
        assert!(!should_chain_second_block(true, true, 16, 0.95));
        assert!(!should_chain_second_block(true, false, 8, 0.95));
        assert!(!should_chain_second_block(true, false, 11, 0.95));
        assert!(!should_chain_second_block(false, false, 16, 0.95));
        assert!(should_chain_second_block(true, false, 12, 0.55));
        assert!(should_chain_second_block(true, false, 16, 0.72));

        // End-to-end 2-Block chaining onto CandidateTree produces 14 drafts (T = 15)!
        let mut b1 = CandidateTree::root_only(1);
        let mut cur = 0usize;
        let mut s1 = 1.0f32;
        for i in 1..=7u32 {
            s1 *= 0.94; // S_7 = 0.94^7 = 0.648 >= 0.55!
            cur = b1.push(cur, 10 + i, s1).unwrap();
        }
        let (d7_idx, _d7_tok, s7) = b1.best_node_at_depth(7).unwrap();
        assert!(should_chain_second_block(true, false, 15, s7));
        let b2_toks = [21u32, 22, 23, 24, 25, 26, 27];
        let b2_rel = [0.94f32, 0.88, 0.83, 0.78, 0.73, 0.69, 0.65];
        assert_eq!(b1.chain_linear_block2(d7_idx, &b2_toks, &b2_rel), 7);
        assert_eq!(b1.len, 15);
        let sel_2blk = cm.select_optimal_subtree_2d(&b1, 15, 1.0, cm.draft_ms);
        assert!(
            sel_2blk.len > 8 && sel_2blk.len <= 15,
            "expected 2-block chaining to select >8 nodes, got {}",
            sel_2blk.len
        );
    }

    fn write_synthetic_nanbeige_target(path: &Path) {
        // Synthetic looped Nanbeige target: n_blocks = 4, num_loops = 2 -> n_layer = 8 unrolled!
        let de = 256usize;
        let ff = 512usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let hd = 64usize;
        let n_blocks = 4usize;
        let num_loops = 2usize;
        let n_vocab = 64usize;

        let mut b = GgufWriter {
            kv: Vec::new(),
            n_kv: 0,
            tensors: Vec::new(),
        };
        b.str("general.architecture", "nanbeige");
        b.u32("nanbeige.block_count", n_blocks as u32);
        b.u32("nanbeige.num_loops", num_loops as u32);
        b.bool("nanbeige.skip_loop_final_norm", false);
        b.u32("nanbeige.context_length", 256);
        b.u32("nanbeige.embedding_length", de as u32);
        b.u32("nanbeige.feed_forward_length", ff as u32);
        b.u32("nanbeige.attention.head_count", n_head as u32);
        b.u32("nanbeige.attention.head_count_kv", n_head_kv as u32);
        b.u32("nanbeige.attention.key_length", hd as u32);
        b.u32("nanbeige.attention.value_length", hd as u32);
        b.u32("nanbeige.rope.dimension_count", hd as u32);
        b.f32("nanbeige.rope.freq_base", 10000.0);
        b.f32("nanbeige.attention.layer_norm_rms_epsilon", 1e-5);
        b.u32("nanbeige.vocab_size", n_vocab as u32);

        b.tensor(
            "token_embd.weight",
            &[de as u64, n_vocab as u64],
            GgmlType::Q8_0,
            101,
        );
        b.tensor("output_norm.weight", &[de as u64], GgmlType::F32, 102);
        b.tensor(
            "output.weight",
            &[de as u64, n_vocab as u64],
            GgmlType::Q4_K,
            103,
        );
        for il in 0..n_blocks {
            let s = (il + 1) as u64 * 17;
            b.tensor(
                &format!("blk.{il}.attn_norm.weight"),
                &[de as u64],
                GgmlType::F32,
                s,
            );
            b.tensor(
                &format!("blk.{il}.attn_q.weight"),
                &[de as u64, (n_head * hd) as u64],
                GgmlType::Q4_K,
                s + 1,
            );
            b.tensor(
                &format!("blk.{il}.attn_k.weight"),
                &[de as u64, (n_head_kv * hd) as u64],
                GgmlType::Q4_K,
                s + 2,
            );
            b.tensor(
                &format!("blk.{il}.attn_v.weight"),
                &[de as u64, (n_head_kv * hd) as u64],
                GgmlType::Q4_K,
                s + 3,
            );
            b.tensor(
                &format!("blk.{il}.attn_output.weight"),
                &[(n_head * hd) as u64, de as u64],
                GgmlType::Q4_K,
                s + 4,
            );
            b.tensor(
                &format!("blk.{il}.ffn_norm.weight"),
                &[de as u64],
                GgmlType::F32,
                s + 5,
            );
            b.tensor(
                &format!("blk.{il}.ffn_gate.weight"),
                &[de as u64, ff as u64],
                GgmlType::Q4_K,
                s + 6,
            );
            b.tensor(
                &format!("blk.{il}.ffn_up.weight"),
                &[de as u64, ff as u64],
                GgmlType::Q4_K,
                s + 7,
            );
            b.tensor(
                &format!("blk.{il}.ffn_down.weight"),
                &[ff as u64, de as u64],
                GgmlType::Q4_K,
                s + 8,
            );
        }
        b.write(path);
    }

    fn write_synthetic_nanbeige_dflash2(path: &Path) {
        let de = 256usize;
        let ff = 512usize;
        let n_head = 4usize;
        let n_head_kv = 2usize;
        let hd = 64usize;
        let n_layer = 2usize;
        let n_vocab = 64usize;
        let rank = 256usize;
        let group_size = 16usize;
        let conv_d = 4 * (de / group_size);
        // Unrolled tap targets [2, 6] -> 0-based [1, 5] spanning Loop 1 AND Loop 2!
        let n_taps = 2usize;

        let mut b = GgufWriter {
            kv: Vec::new(),
            n_kv: 0,
            tensors: Vec::new(),
        };
        b.str("general.architecture", "dflash");
        b.u32("dflash.block_count", n_layer as u32);
        b.u32("dflash.context_length", 256);
        b.u32("dflash.embedding_length", de as u32);
        b.u32("dflash.feed_forward_length", ff as u32);
        b.u32("dflash.attention.head_count", n_head as u32);
        b.u32("dflash.attention.head_count_kv", n_head_kv as u32);
        b.u32("dflash.attention.key_length", hd as u32);
        b.u32("dflash.attention.value_length", hd as u32);
        b.f32("dflash.rope.freq_base", 10000.0);
        b.f32("dflash.attention.layer_norm_rms_epsilon", 1e-5);
        b.u32("dflash.block_size", 8);
        b.u32("dflash.conv_kernel_size", 2);
        b.u32("dflash.conv_group_size", group_size as u32);
        b.u32("dflash.selector_rank", rank as u32);
        b.u32("dflash.selector_top_k", 16);
        b.arr_i32("dflash.target_layers", &[2, 6]);
        b.u32("tokenizer.ggml.mask_token_id", (n_vocab - 1) as u32);

        // Use Q4_K / Q6_K tensors mirroring real `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf`!
        b.tensor("enc.output_norm.weight", &[de as u64], GgmlType::F32, 200);
        b.tensor(
            "fc.weight",
            &[(n_taps * de) as u64, de as u64],
            GgmlType::Q4_K,
            201,
        );
        b.tensor("output_norm.weight", &[de as u64], GgmlType::F32, 202);
        b.tensor(
            "selector_hidden.weight",
            &[de as u64, rank as u64],
            GgmlType::Q4_K,
            203,
        );
        b.tensor(
            "selector_predecessor.weight",
            &[rank as u64, n_vocab as u64],
            GgmlType::Q4_K,
            204,
        );
        b.tensor(
            "selector_successor.weight",
            &[rank as u64, n_vocab as u64],
            GgmlType::Q4_K,
            205,
        );
        for il in 0..n_layer {
            let s = (il + 1) as u64 * 31 + 300;
            let v_ty = if il == 1 {
                GgmlType::Q6_K
            } else {
                GgmlType::Q4_K
            };
            b.tensor(
                &format!("blk.{il}.attn_norm.weight"),
                &[de as u64],
                GgmlType::F32,
                s,
            );
            b.tensor(
                &format!("blk.{il}.attn_conv_base"),
                &[de as u64, 2, 2],
                GgmlType::F32,
                s + 1,
            );
            b.tensor(
                &format!("blk.{il}.attn_conv_proj.weight"),
                &[de as u64, conv_d as u64],
                GgmlType::Q4_K,
                s + 2,
            );
            b.tensor(
                &format!("blk.{il}.attn_q.weight"),
                &[de as u64, (n_head * hd) as u64],
                GgmlType::Q4_K,
                s + 3,
            );
            b.tensor(
                &format!("blk.{il}.attn_k.weight"),
                &[de as u64, (n_head_kv * hd) as u64],
                GgmlType::Q4_K,
                s + 4,
            );
            b.tensor(
                &format!("blk.{il}.attn_v.weight"),
                &[de as u64, (n_head_kv * hd) as u64],
                v_ty,
                s + 5,
            );
            b.tensor(
                &format!("blk.{il}.attn_q_norm.weight"),
                &[hd as u64],
                GgmlType::F32,
                s + 6,
            );
            b.tensor(
                &format!("blk.{il}.attn_k_norm.weight"),
                &[hd as u64],
                GgmlType::F32,
                s + 7,
            );
            b.tensor(
                &format!("blk.{il}.attn_output.weight"),
                &[(n_head * hd) as u64, de as u64],
                GgmlType::Q4_K,
                s + 8,
            );
            b.tensor(
                &format!("blk.{il}.ffn_norm.weight"),
                &[de as u64],
                GgmlType::F32,
                s + 9,
            );
            b.tensor(
                &format!("blk.{il}.ffn_conv_base"),
                &[de as u64, 2, 2],
                GgmlType::F32,
                s + 10,
            );
            b.tensor(
                &format!("blk.{il}.ffn_conv_proj.weight"),
                &[de as u64, conv_d as u64],
                GgmlType::Q4_K,
                s + 11,
            );
            b.tensor(
                &format!("blk.{il}.ffn_gate.weight"),
                &[de as u64, ff as u64],
                GgmlType::Q4_K,
                s + 12,
            );
            b.tensor(
                &format!("blk.{il}.ffn_up.weight"),
                &[de as u64, ff as u64],
                GgmlType::Q4_K,
                s + 13,
            );
            b.tensor(
                &format!("blk.{il}.ffn_down.weight"),
                &[ff as u64, de as u64],
                v_ty,
                s + 14,
            );
        }
        b.write(path);
    }

    #[test]
    fn nanbeige_dflash2_synthetic_bit_exact_parity_and_discovery() {
        let dir = std::env::temp_dir().join(format!(
            "oxe-nanbeige-dflash2-parity-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target_path = dir.join("Nanbeige4.3-3B-Q6_K.gguf");
        let draft_path = dir.join("Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf");
        write_synthetic_nanbeige_target(&target_path);

        // Before draft exists: auto-discovery returns None (clean fallback to SAM-only!).
        assert_eq!(find_companion_draft(&target_path), None);

        // After draft exists: auto-discovery finds Nanbeige4.3-3B-Dflash2*.gguf deterministically!
        write_synthetic_nanbeige_dflash2(&draft_path);
        assert!(is_dflash2_gguf(&draft_path));
        assert_eq!(find_companion_draft(&target_path), Some(draft_path.clone()));

        let opt = LoadOptions {
            cache_dir: Some(dir.join("cache")),
            progress: false,
            threads: 2,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&target_path, 2, 256, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        assert_eq!(plan.desc.arch_kind(), crate::desc::Arch::Nanbeige);
        assert_eq!(plan.desc.n_blocks, 4);
        assert_eq!(plan.desc.num_loops, 2);
        assert_eq!(plan.desc.n_layer, 8); // unrolled layers 0..8

        let pool = Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let cfg = EngineConfig {
            n_ctx: 256,
            logits: true,
            trace: false,
            profile: false,
        };
        let prompt: Vec<u32> = vec![1, 5, 9, 13, 17, 5, 9, 13, 21, 25];
        let n_gen = 24usize;

        // 1. Plain baseline
        let plain_eng = Engine::new(plan, ws, cfg.clone()).unwrap();
        let mut plain_toks = Vec::with_capacity(n_gen);
        let mut plain_logits = Vec::with_capacity(n_gen);
        let mut next = plain_eng.prefill(&pool, &prompt, 10).unwrap();
        plain_toks.push(next);
        plain_logits.push(plain_eng.logits().to_vec());
        while plain_toks.len() < n_gen {
            next = plain_eng.step(&pool, next);
            plain_toks.push(next);
            plain_logits.push(plain_eng.logits().to_vec());
        }

        // 2. Native DFlash2Driver on looped Nanbeige (tree mode + linear mode)
        for (tree_mode, mode) in [
            (false, horizon::TreeMode::Off),
            (true, horizon::TreeMode::Off),
            (true, horizon::TreeMode::On),
        ] {
            let mut eng = Engine::with_options(
                plan,
                ws,
                cfg.clone(),
                EngineOptions {
                    verify_lanes: MAX_LANES,
                    ..Default::default()
                },
            )
            .unwrap();
            let dmodel = DFlash2Model::load_with_ctx(
                &draft_path,
                &target_path,
                plan.desc.n_layer,
                plan.desc.n_embd,
                plan.desc.n_vocab,
                Some(256),
                2,
                true,
                |tok, out| embed_token_from_weights(plan, ws, tok, out),
            )
            .unwrap();
            assert_eq!(dmodel.cfg.tap_layers, vec![1, 5]);
            assert!(dmodel.cfg.causal);
            let mut drv = DFlash2Driver::new(&mut eng, dmodel, 7).unwrap();
            drv.tree_enabled = tree_mode;
            drv.spec_tree = mode;
            drv.sam_enabled = true;

            let mut got_toks = Vec::with_capacity(n_gen);
            let mut got_logits = Vec::with_capacity(n_gen);
            let mut cur = drv.prefill_batched(&eng, &pool, &pool, &prompt, 10);
            got_toks.push(cur);
            got_logits.push(eng.logits().to_vec());
            let mut step_out = Vec::new();
            while got_toks.len() < n_gen {
                drv.step(&eng, &pool, cur, &mut step_out);
                let path = drv.last_path();
                assert_eq!(path.len(), step_out.len());
                for (i, &ln) in path.iter().enumerate() {
                    if got_toks.len() < n_gen {
                        got_toks.push(step_out[i]);
                        got_logits.push(eng.logits_lane(ln).to_vec());
                    }
                }
                cur = *step_out.last().unwrap();
            }
            assert_eq!(
                got_toks, plain_toks,
                "Nanbeige+DFlash2 (tree={tree_mode}) MUST be 100% bit-exact with Plain!"
            );
            for i in 0..n_gen {
                assert_eq!(
                    got_logits[i], plain_logits[i],
                    "Nanbeige+DFlash2 (tree={tree_mode}) logits diverged at step {i}"
                );
            }

            // Also verify save_kv / load_kv roundtrip
            let mut buf = Vec::new();
            drv.flush_pending(&pool);
            let cur_pos = eng.pos();
            drv.save_kv(&mut buf).unwrap();
            drv.reset();
            drv.load_kv(&mut &buf[..], cur_pos).unwrap();
            assert_eq!(drv.model.kv_len(), cur_pos);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "requires local Nanbeige4.3-3B-Q6_K and Nanbeige4.3-3B-Dflash2-Q4_K_M GGUFs"]
    fn real_nanbeige_dflash2_load_and_parity() {
        let target = Path::new("/mnt/data/models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Q6_K.gguf");
        let draft =
            Path::new("/mnt/data/models/Nanbeige4.3-3B-GGUF/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf");
        assert!(target.is_file(), "missing {}", target.display());
        assert!(draft.is_file(), "missing {}", draft.display());
        assert!(is_dflash2_gguf(draft));
        assert_eq!(find_companion_draft(target), Some(draft.to_path_buf()));

        let cpus: Vec<usize> = (0..4).collect();
        let opt = LoadOptions {
            threads: cpus.len(),
            progress: false,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(target, cpus.len(), 2048, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        assert_eq!(plan.desc.n_layer, 44);
        assert_eq!(plan.desc.n_embd, 3072);
        assert_eq!(plan.desc.n_vocab, 166_144);

        let dmodel = DFlash2Model::load_with_ctx(
            draft,
            target,
            plan.desc.n_layer,
            plan.desc.n_embd,
            plan.desc.n_vocab,
            Some(2048),
            cpus.len(),
            true,
            |tok, out| embed_token_from_weights(plan, ws, tok, out),
        )
        .unwrap();
        assert_eq!(dmodel.cfg.n_layer, 5);
        assert_eq!(dmodel.cfg.n_embd, 3072);
        assert_eq!(dmodel.cfg.n_head, 48);
        assert_eq!(dmodel.cfg.n_head_kv, 8);
        assert_eq!(dmodel.cfg.head_dim, 128);
        assert_eq!(dmodel.cfg.tap_layers, vec![1, 10, 22, 32, 40]);
        assert_eq!(dmodel.cfg.mask_token_id, 166_143);
        eprintln!(
            "Loaded real Nanbeige4.3-3B-Dflash2: causal={} rope_neox={} sw={} vocab={} bytes={:.1} MiB",
            dmodel.cfg.causal,
            dmodel.cfg.rope_neox,
            dmodel.cfg.sliding_window,
            dmodel.vocab_desc(),
            dmodel.weight_bytes() as f64 / (1024.0 * 1024.0),
        );

        let pool = Pool::new(&cpus, std::time::Duration::from_micros(200)).unwrap();
        let cfg = EngineConfig {
            n_ctx: 2048,
            logits: true,
            trace: false,
            profile: false,
        };
        // Real Nanbeige-tokenized coding prompt:
        // `<|im_start|>user\nWrite a Python function to compute the first Fibonacci numbers.<|im_end|>\n<|im_start|>assistant\n<think>\n`
        let prompt: Vec<u32> = vec![
            166100, 2714, 13, 8601, 261, 9120, 873, 298, 11706, 269, 865, 58625, 3615, 152361,
            166101, 13, 166100, 66354, 13, 166103, 13,
        ];
        let n_gen = 64usize;

        let plain_eng = Engine::new(plan, ws, cfg.clone()).unwrap();
        let mut plain_toks = Vec::with_capacity(n_gen);
        let mut next = plain_eng.prefill(&pool, &prompt, 64).unwrap();
        plain_toks.push(next);
        while plain_toks.len() < n_gen {
            next = plain_eng.step(&pool, next);
            plain_toks.push(next);
        }

        let mut spec_eng = Engine::with_options(
            plan,
            ws,
            cfg,
            EngineOptions {
                verify_lanes: MAX_LANES,
                ..Default::default()
            },
        )
        .unwrap();
        let mut drv = DFlash2Driver::new(&mut spec_eng, dmodel, 7).unwrap();
        let mut spec_toks = Vec::with_capacity(n_gen);
        let mut cur = drv.prefill_batched(&spec_eng, &pool, &pool, &prompt, 64);
        spec_toks.push(cur);
        let mut out = Vec::new();
        while spec_toks.len() < n_gen {
            drv.step(&spec_eng, &pool, cur, &mut out);
            for &t in &out {
                if spec_toks.len() < n_gen {
                    spec_toks.push(t);
                }
            }
            cur = *out.last().unwrap();
        }
        eprintln!(
            "Real Nanbeige+DFlash2: steps={} drafted={} accepted={} mean_acc={:.2} tok/step={:.2} draft_ms={:.2} verify_ms={:.2}",
            drv.stats.steps,
            drv.stats.drafted,
            drv.stats.accepted,
            drv.stats.mean_accept(),
            drv.stats.tokens_per_step(),
            drv.stats.draft_s * 1e3 / drv.stats.steps.max(1) as f64,
            drv.stats.verify_s * 1e3 / drv.stats.steps.max(1) as f64,
        );
        assert_eq!(
            spec_toks, plain_toks,
            "Real Nanbeige+DFlash2 parity mismatch!"
        );
    }

    #[test]
    fn split_m_pad_never_exceeds_vl_max_lanes() {
        for m in 1..=64 {
            let (m4, rem) = split_m_pad(m);
            assert!(
                rem <= kernels_sys::VL_MAX_LANES,
                "split_m_pad({m}) returned rem={rem} > VL_MAX_LANES ({})",
                kernels_sys::VL_MAX_LANES
            );
            assert!(
                rem <= DFLASH2_MAX_BLOCK,
                "split_m_pad({m}) returned rem={rem} > DFLASH2_MAX_BLOCK ({DFLASH2_MAX_BLOCK})"
            );
            assert_eq!(
                m4 % 4,
                0,
                "split_m_pad({m}) returned non-multiple-of-4 m4={m4}"
            );
            assert!(
                m4 + rem >= m,
                "split_m_pad({m}) under-covered: m4={m4} + rem={rem} < {m}"
            );
        }
    }

    #[test]
    fn token_recycler_lru_lookup_reset_and_footprint() {
        let mut rec = TokenRecycler::new();
        assert!(
            rec.memory_bytes() <= (21 * 1024 * 1024) / 10,
            "TokenRecycler footprint {} exceeds 2.1 MiB",
            rec.memory_bytes()
        );
        assert!(rec.lookup(42).is_empty());

        // Insert 10 distinct targets under token 42; only latest 8 survive in MRU order.
        for nxt in 100..110u32 {
            rec.observe(42, nxt);
        }
        assert_eq!(rec.lookup(42), &[109, 108, 107, 106, 105, 104, 103, 102]);

        // Re-observing an older entry promotes it to MRU slot 0 without duplicating.
        rec.observe(42, 104);
        assert_eq!(rec.lookup(42), &[104, 109, 108, 107, 106, 105, 103, 102]);

        // observe_verify harvests all active transitions and propose_chain follows MRU with cycle guard.
        rec.observe_verify(&[10, 20, 30, 40], &[20, 30, 40, 10]);
        let mut chain = Vec::new();
        assert_eq!(rec.propose_chain(10, 6, &mut chain), 3);
        assert_eq!(chain, vec![20, 30, 40]);

        // Reset via dirty-list fast path leaves zero stale entries.
        rec.reset();
        assert!(rec.lookup(42).is_empty());
        assert!(rec.lookup(10).is_empty());
        assert_eq!(rec.updates(), 0);

        // Overflow dirty tracking (> 8192 buckets) and verify bulk reset clears every bucket.
        for tok in 0..9_000u32 {
            rec.observe(tok, tok + 1);
        }
        assert!(rec.memory_bytes() <= (21 * 1024 * 1024) / 10);
        assert_eq!(rec.lookup(8_999), &[9_000]);
        rec.reset();
        assert!(rec.lookup(0).is_empty());
        assert!(rec.lookup(8_999).is_empty());
    }

    #[test]
    fn ouroboros_pool_harvests_rejected_subtree_chains_and_wraps_ring() {
        let mut pool = OuroborosPool::new();
        assert!(pool.memory_bytes() <= 256 * 1024);

        // Tree: root 0 (tok=10) has two children:
        //   - branch A (accepted): 1 (tok=11) -> 2 (tok=12)
        //   - branch B (REJECTED): 3 (tok=20) -> 4 (tok=21) -> 5 (tok=22)
        // Target argmaxes:
        //   lane 0 -> 11 (matches branch A, rejects branch B!)
        //   lane 1 -> 99 (stops branch A)
        //   lane 2 -> 88
        //   lane 3 -> 21 (matches lane 4 inside REJECTED branch B!)
        //   lane 4 -> 22 (matches lane 5 inside REJECTED branch B!)
        //   lane 5 -> 23 (verified tail of REJECTED branch B!)
        let vtoks = [10u32, 11, 12, 20, 21, 22];
        let parents = [-1i32, 0, 1, 0, 3, 4];
        let argmaxes = [11u32, 99, 88, 21, 22, 23];

        let n_phrases = pool.harvest_verify_tree(&vtoks, &parents, &argmaxes);
        assert_eq!(n_phrases, 2); // accepted [10, 11, 99] + rejected [20, 21, 22, 23]

        let mut out = Vec::new();
        // Bigram query inside the rejected subtree recalls [22, 23].
        assert_eq!(pool.query(Some(20), 21, 8, &mut out), 2);
        assert_eq!(out, vec![22, 23]);

        // Unigram query at the rejected branch root recalls [21, 22, 23].
        assert_eq!(pool.query(None, 20, 8, &mut out), 1);
        assert_eq!(out, vec![21, 22, 23]);

        // Linear rejected suffix harvesting: lane 0 diverges, lanes 1..4 agree internally.
        let lin_v = [50u32, 60, 61, 62, 63];
        let lin_am = [999u32, 61, 62, 63, 64];
        assert_eq!(pool.harvest_verify_linear(&lin_v, &lin_am), 1);
        assert_eq!(pool.query(Some(60), 61, 8, &mut out), 2);
        assert_eq!(out, vec![62, 63, 64]);

        // Wrap the 16K ring completely so the initial [20, 21, 22, 23] phrase is overwritten.
        for k in 0..5_000u32 {
            let base = 10_000 + k * 4;
            pool.push_phrase(&[base, base + 1, base + 2, base + 3]);
        }
        assert_eq!(
            pool.query(Some(20), 21, 8, &mut out),
            0,
            "evicted ring entry must not match after wrap"
        );
        let recent = 10_000 + 4_999 * 4;
        assert_eq!(pool.query(Some(recent), recent + 1, 8, &mut out), 2);
        assert_eq!(out, vec![recent + 2, recent + 3]);

        // Reset clears all harvested phrases cleanly.
        pool.reset();
        assert_eq!(pool.query(Some(recent), recent + 1, 8, &mut out), 0);
        assert_eq!(pool.phrases_harvested(), 0);
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn merge_recycled_into_candidate_tree_grafts_and_feeds_tree_dp() {
        let mut ouro = OuroborosPool::new();
        ouro.push_phrase(&[1, 2, 30, 31, 32]);
        let mut rec = TokenRecycler::new();
        rec.observe(2, 40);
        rec.observe(40, 41);
        rec.observe(2, 50);

        let mut cand = CandidateTree::root_only(2);
        let n1 = cand.push(0, 10, 0.85).unwrap();
        let _n2 = cand.push(n1, 11, 0.70).unwrap();

        let touched = merge_recycled_into_candidate_tree(&ouro, &rec, Some(1), 2, 16, &mut cand);
        assert!(touched >= 4, "expected Ouroboros + recycled nodes grafted");

        // Verify strict topological + duplicate-free + monotonic survival invariants.
        for i in 1..cand.len {
            let p = cand.parents[i];
            assert!(p >= 0 && (p as usize) < i, "non-topological parent at {i}");
            assert!(
                cand.raw_survivals[i] <= cand.raw_survivals[p as usize] + 1e-6,
                "survival increased at {i}"
            );
            for j in (i + 1)..cand.len {
                assert!(
                    !(cand.parents[j] == p && cand.tokens[j] == cand.tokens[i]),
                    "duplicate child under parent {p}"
                );
            }
        }
        // Ouroboros chain [30, 31, 32] must be present in the candidate tree.
        let idx30 = (1..cand.len)
            .find(|&i| cand.parents[i] == 0 && cand.tokens[i] == 30)
            .expect("Ouroboros root child 30 missing");
        let idx31 = (1..cand.len)
            .find(|&i| cand.parents[i] == idx30 as i32 && cand.tokens[i] == 31)
            .expect("Ouroboros chain child 31 missing");
        assert!(
            (1..cand.len).any(|i| cand.parents[i] == idx31 as i32 && cand.tokens[i] == 32),
            "Ouroboros chain child 32 missing"
        );

        // Must feed cleanly into exact Sequoia 2D Tree-DP.
        let cost = SpecCostModel::for_model(0, 0);
        let sel = cost.select_optimal_subtree_2d(&cand, 8, 1.0, 0.0);
        let tree = sel.to_dspark_tree();
        assert!(tree.len >= 2 && tree.len <= 8);
        assert_eq!(tree.tokens[0], 2);
        for i in 1..tree.len {
            assert!(tree.parents[i] >= 0 && (tree.parents[i] as usize) < i);
        }
    }

    #[test]
    fn copyro_bandit_explores_enables_and_auto_disables_on_regression() {
        // Case 1: CoPyro regresses during 16+16 exploration -> auto-disables immediately.
        let mut b_reg = CoPyroBandit::with_explore_per_arm(COPYRO_EXPLORE_PER_ARM);
        assert!(b_reg.is_exploring());
        assert!(!b_reg.is_disabled());
        for _ in 0..(COPYRO_EXPLORE_PER_ARM * 2) {
            let arm = b_reg.choose_arm();
            let acc = match arm {
                CoPyroArm::MaskOnly => 3,
                CoPyroArm::Seeded => 1,
            };
            b_reg.observe(arm, acc);
        }
        assert_eq!(b_reg.mask_steps(), COPYRO_EXPLORE_PER_ARM);
        assert_eq!(b_reg.seeded_steps(), COPYRO_EXPLORE_PER_ARM);
        assert!(
            b_reg.is_disabled(),
            "bandit must auto-disable when seeded acceptance regresses"
        );
        assert_eq!(b_reg.choose_arm(), CoPyroArm::MaskOnly);

        // Case 2: CoPyro improves acceptance during 16+16 exploration -> stays enabled,
        // then auto-disables if seeded acceptance later drops below pure-[MASK].
        let mut b_win = CoPyroBandit::with_explore_per_arm(COPYRO_EXPLORE_PER_ARM);
        for _ in 0..(COPYRO_EXPLORE_PER_ARM * 2) {
            let arm = b_win.choose_arm();
            let acc = match arm {
                CoPyroArm::MaskOnly => 2,
                CoPyroArm::Seeded => 4,
            };
            b_win.observe(arm, acc);
        }
        assert!(!b_win.is_exploring());
        assert!(!b_win.is_disabled());
        assert_eq!(b_win.choose_arm(), CoPyroArm::Seeded);

        // Simulate domain shift where CoPyro drops to 0 accepted tokens.
        for _ in 0..32 {
            let arm = b_win.choose_arm();
            if b_win.is_disabled() {
                break;
            }
            let acc = match arm {
                CoPyroArm::MaskOnly => 2,
                CoPyroArm::Seeded => 0,
            };
            b_win.observe(arm, acc);
        }
        assert!(
            b_win.is_disabled(),
            "bandit must auto-disable after post-exploration regression"
        );
        assert_eq!(b_win.choose_arm(), CoPyroArm::MaskOnly);

        // Reset restores clean exploration state.
        b_win.reset();
        assert!(b_win.is_exploring());
        assert!(!b_win.is_disabled());

        // Verify query_copyro_seed falls back cleanly to Ouroboros and respects COPYRO_MAX_SEED_SLOTS.
        let sam = SuffixAutomaton::new();
        let mut ouro = OuroborosPool::new();
        ouro.push_phrase(&[7, 8, 9, 10, 11, 12, 13]);
        let mut seed_buf = Vec::new();
        assert!(query_copyro_seed(
            &sam,
            false,
            &ouro,
            Some(7),
            8,
            6,
            &mut seed_buf
        ));
        assert_eq!(seed_buf, vec![9, 10, 11, 12]); // capped at COPYRO_MAX_SEED_SLOTS = 4
    }

    #[test]
    fn dspark_restore_snapshot_preserves_bos_kv_start_and_resets_cost_model() {
        let dir =
            std::env::temp_dir().join(format!("oxe-dspark-bos-kvstart-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target_path = dir.join("target.gguf");
        let draft_path = dir.join("draft.gguf");
        mini_minicpm5_model(&target_path);
        write_synthetic_dspark(&draft_path);

        let opt = LoadOptions {
            cache_dir: Some(dir.join("cache")),
            progress: false,
            threads: 2,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&target_path, 2, 256, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let cfg = EngineConfig {
            n_ctx: 256,
            logits: false,
            trace: false,
            profile: false,
        };
        let mut eng = Engine::with_options(
            plan,
            ws,
            cfg,
            EngineOptions {
                verify_lanes: MAX_LANES,
                ..Default::default()
            },
        )
        .unwrap();
        let draft = DsparkModel::load_with_quant(
            &draft_path,
            plan.desc.n_layer,
            plan.desc.n_embd,
            plan.desc.n_vocab,
            2560,
            2,
            DsparkQuant::Q8_0,
        )
        .unwrap();
        let mut driver = DsparkDriver::new(&mut eng, draft, 7).unwrap();

        // 1. Seed BOS token at pos = 0 -> kv.len = 1, kv.start = 0, and capture snapshot.
        let tap_dim = driver.model.fc.k();
        let one_tap = vec![0.05f32; tap_dim];
        driver.model.push_target_features(&pool, &one_tap, 0, 1);
        driver.sam.extend_slice(&[1]);
        assert_eq!(driver.model.kv.len, 1);
        assert_eq!(driver.model.kv.start, 0);
        let snap_bos = driver.snapshot(&pool);
        assert_eq!(snap_bos.kv_len, 1);
        assert_eq!(snap_bos.kv_start, 0);

        // 2. Simulate a 2117-token prompt with 512-token injection cap -> kv.start = 1605, kv.len = 2117.
        let long_taps = vec![0.02f32; 512 * tap_dim];
        driver
            .model
            .push_target_features(&pool, &long_taps, 1605, 512);
        assert_eq!(driver.model.kv.start, 1605);
        assert_eq!(driver.model.kv.len, 2117);

        // Poison cost_model with slow 2K-context verify timings (ms).
        let base_v8 =
            SpecCostModel::for_model(driver.cost_model.n_expert, driver.cost_model.n_expert_used)
                .predict_verify_ms(8);
        for _ in 0..8 {
            driver.cost_model.observe_verify(8, 250.0);
        }
        assert!(driver.cost_model.predict_verify_ms(8) > base_v8 * 2.0);

        // 3. Restoring snapshot at pos = 1 MUST restore kv.start = 0 (BOS sink visible!) and reset cost_model!
        driver.restore_snapshot(&snap_bos);
        assert_eq!(driver.model.kv.len, 1);
        assert_eq!(
            driver.model.kv.start, 0,
            "restore_snapshot must restore kv.start = 0 so BOS sink stays visible"
        );
        assert!(
            (driver.cost_model.predict_verify_ms(8) - base_v8).abs() < 1e-6,
            "restore_snapshot must reset poisoned 2K-context cost_model"
        );

        // 4. rewind(1) keeps kv.start == 0, and rewind(0) clamps kv.start == 0 even if kv.len == 0.
        driver.model.rewind(1);
        assert_eq!(driver.model.kv.start, 0);
        driver.model.kv.start = 1605;
        driver.model.kv.len = 0;
        driver.model.rewind(0);
        assert_eq!(driver.model.kv.start, 0);
        driver.model.kv.start = 1605;
        driver.model.kv.len = 2117;
        driver.model.rewind(1);
        assert_eq!(driver.model.kv.len, 1);
        assert_eq!(driver.model.kv.start, 1);

        // 5. Verify DsparkSnapshot wire round-trip (v0.5.6 kv_start + legacy v0.5.5 compatibility).
        let snap_window = DsparkSnapshot {
            kv_len: 2117,
            kv_start: 1605,
            sam_tokens: vec![1, 2, 3, 4],
        };
        let mut wire = Vec::new();
        snap_window.write(&mut wire).unwrap();
        let decoded = DsparkSnapshot::read(&mut &wire[..], 2117).unwrap();
        assert_eq!(decoded.kv_len, 2117);
        assert_eq!(decoded.kv_start, 1605);
        assert_eq!(decoded.sam_tokens, vec![1, 2, 3, 4]);

        // Legacy v0.5.5 bytes (without trailing 8-byte kv_start) decode with kv_start == 0.
        let legacy_decoded = DsparkSnapshot::read(&mut &wire[..wire.len() - 8], 2117).unwrap();
        assert_eq!(legacy_decoded.kv_len, 2117);
        assert_eq!(legacy_decoded.kv_start, 0);
        assert_eq!(legacy_decoded.sam_tokens, vec![1, 2, 3, 4]);

        // 6. Verify DFlash2 default static hot vocab is 36,864 (36K + 2K dynamic for large vocabs).
        assert_eq!(DEFAULT_DFLASH2_STATIC_VOCAB, 36_864);

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Reference naive min-max Q4_K quantizer for unit-test MSE comparison.
    fn quantize_row_q4_k_naive(src: &[f32], dst: &mut [u8]) {
        const QK: usize = 256;
        const BLK_BYTES: usize = 144;
        let nb = src.len() / QK;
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
                max_scale = max_scale.max(sc);
                max_min = max_min.max(m);
            }
            let inv_scale = if max_scale > 0.0 {
                63.0 / max_scale
            } else {
                0.0
            };
            let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };
            let d_h = f32_to_f16_bits(max_scale / 63.0);
            let dmin_h = f32_to_f16_bits(max_min / 63.0);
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
                let (j0, j1) = (2 * g, 2 * g + 1);
                let (d0, m0) = (d_eff * ls[j0] as f32, dmin_eff * lm[j0] as f32);
                let (d1, m1) = (d_eff * ls[j1] as f32, dmin_eff * lm[j1] as f32);
                let id0 = if d0 > 0.0 { 1.0 / d0 } else { 0.0 };
                let id1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
                for l in 0..32 {
                    let q0 = ((x[j0 * 32 + l] + m0) * id0).round().clamp(0.0, 15.0) as u8;
                    let q1 = ((x[j1 * 32 + l] + m1) * id1).round().clamp(0.0, 15.0) as u8;
                    qs[g * 32 + l] = q0 | (q1 << 4);
                }
            }
        }
    }

    #[test]
    fn mse_q4k_reduces_error_on_outliers_exact_on_constants_and_mixed_precision() {
        // 1. Outlier-heavy synthetic row: bulk in [-0.15, +0.15] + channel spike per sub-block.
        let k = 2048usize;
        let mut outlier_row = det_vec(k, 777, 0.15);
        for sub in 0..(k / 32) {
            outlier_row[sub * 32] = if sub % 2 == 0 { 2.5 } else { -2.5 };
        }
        let mut q_naive = vec![0u8; QType::Q4K.row_bytes(k)];
        let mut q_mse = vec![0u8; QType::Q4K.row_bytes(k)];
        quantize_row_q4_k_naive(&outlier_row, &mut q_naive);
        quantize_row_q4_k(&outlier_row, &mut q_mse);

        let mut r_naive = vec![0.0f32; k];
        let mut r_mse = vec![0.0f32; k];
        kernels_sys::dequantize_row(QType::Q4K, &q_naive, &mut r_naive);
        kernels_sys::dequantize_row(QType::Q4K, &q_mse, &mut r_mse);

        let mse_naive: f64 = outlier_row
            .iter()
            .zip(&r_naive)
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            / k as f64;
        let mse_opt: f64 = outlier_row
            .iter()
            .zip(&r_mse)
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum::<f64>()
            / k as f64;
        let reduction = 1.0 - mse_opt / mse_naive;
        assert!(
            reduction >= 0.25,
            "expected >= 25% MSE reduction on outlier row, got {:.1}% (naive={mse_naive:.6}, mse={mse_opt:.6})",
            reduction * 100.0
        );

        // 2. Exactness on zero, negative constant, and positive constant rows.
        for &val in &[0.0f32, -0.25f32, 0.375f32] {
            let row = vec![val; 512];
            let mut q = vec![0u8; QType::Q4K.row_bytes(512)];
            let mut recon = vec![0.0f32; 512];
            quantize_row_q4_k(&row, &mut q);
            kernels_sys::dequantize_row(QType::Q4K, &q, &mut recon);
            let max_err = row
                .iter()
                .zip(&recon)
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err <= 5e-4,
                "constant row val={val} should roundtrip accurately, got max_err={max_err}"
            );
            if val == 0.0 {
                assert_eq!(max_err, 0.0, "zero row must be bit-exact 0.0");
            }
        }

        // 3. Mixed-precision DsparkModel::load_with_quant(Q4K) keeps fc + K/V in Q8_0 (on aarch64)
        //    while Q, O, Gate, Up, Down are quantized in MSE-Q4_K!
        let dir = std::env::temp_dir().join(format!("oxe-dspark-mixed-q4k-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let draft_path = dir.join("dspark.gguf");
        write_synthetic_dspark(&draft_path);
        #[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))]
        let model = DsparkModel::load_with_quant(&draft_path, 4, 256, 64, 512, 2, DsparkQuant::Q4K)
            .unwrap();
        #[cfg(target_arch = "aarch64")]
        {
            assert!(matches!(
                model.fc,
                DsparkWeight::Packed {
                    ty: QType::Q8_0,
                    ..
                }
            ));
            for l in &model.layers {
                assert!(matches!(
                    l.attn_k,
                    DsparkWeight::Packed {
                        ty: QType::Q8_0,
                        ..
                    }
                ));
                assert!(matches!(
                    l.attn_v,
                    DsparkWeight::Packed {
                        ty: QType::Q8_0,
                        ..
                    }
                ));
                assert!(matches!(
                    l.attn_q,
                    DsparkWeight::Packed { ty: QType::Q4K, .. }
                ));
                assert!(matches!(
                    l.attn_out,
                    DsparkWeight::Packed { ty: QType::Q4K, .. }
                ));
                assert!(matches!(
                    l.ffn_gate,
                    DsparkWeight::Packed { ty: QType::Q4K, .. }
                ));
                assert!(matches!(
                    l.ffn_up,
                    DsparkWeight::Packed { ty: QType::Q4K, .. }
                ));
                assert!(matches!(
                    l.ffn_down,
                    DsparkWeight::Packed { ty: QType::Q4K, .. }
                ));
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn adaptive_dspark_hot_vocab_widens_on_high_id_and_resets() {
        assert_eq!(DEFAULT_STATIC_DRAFT_VOCAB, 24_576);
        assert_eq!(DEFAULT_DYNAMIC_DRAFT_VOCAB, 2_048);

        let dir =
            std::env::temp_dir().join(format!("oxe-dspark-adaptive-vocab-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target_path = dir.join("target.gguf");
        let draft_path = dir.join("draft.gguf");
        mini_minicpm5_model(&target_path);
        write_synthetic_dspark(&draft_path);

        let opt = LoadOptions {
            cache_dir: Some(dir.join("cache")),
            progress: false,
            threads: 2,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&target_path, 2, 256, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let cfg = EngineConfig {
            n_ctx: 256,
            logits: false,
            trace: false,
            profile: false,
        };

        let mut model = DsparkModel::load_with_quant(
            &draft_path,
            plan.desc.n_layer,
            plan.desc.n_embd,
            plan.desc.n_vocab,
            256,
            2,
            DsparkQuant::Q4K,
        )
        .unwrap();
        let static_ids: Vec<u32> = (0..16u32).collect();
        let n_static = model
            .set_draft_vocab_2slice(&target_path, &static_ids, 16)
            .unwrap();
        assert_eq!(n_static, 16);
        model.set_draft_vocab_auto_widen(true);
        assert_eq!(model.draft_vocab_shape(), Some((16, 0)));
        assert!(!model.is_draft_vocab_widened());

        // 1. Low high-ID rate (~3% < 10%, English/code): stays in hot-vocab & absorbs into dynamic ring.
        let mut english_toks: Vec<u32> = (0..31u32).map(|i| i % 16).collect();
        english_toks.push(42); // 1 high-ID token out of 32 = 3.1%
        model.observe_tokens(&english_toks);
        assert!(!model.is_draft_vocab_widened());
        assert!(model.draft_vocab_high_id_rate() < DSPARK_HOT_VOCAB_WIDEN_THRESH);
        assert_eq!(model.draft_vocab_shape(), Some((16, 8)));

        // 2. High-ID burst (CJK/multilingual, > 10%): automatically widens cleanly to full vocab!
        let cjk_toks: Vec<u32> = (20..44u32).collect();
        model.observe_tokens(&cjk_toks);
        assert!(
            model.is_draft_vocab_widened(),
            "expected hot vocab to auto-widen when high-ID rate ({:.3}) > 0.10",
            model.draft_vocab_high_id_rate()
        );
        assert_eq!(model.draft_vocab_shape(), None);

        // 3. Drafting while auto-widened uses full target output.weight and stays 100% lossless!
        let prompt = [2u32, 7, 13, 25, 33, 41, 51, 59];
        let base_eng = Engine::new(plan, ws, cfg.clone()).unwrap();
        let mut expected = Vec::new();
        let mut tok = base_eng.prefill(&pool, &prompt, 16).unwrap();
        expected.push(tok);
        while expected.len() < 16 {
            tok = base_eng.step(&pool, tok);
            expected.push(tok);
        }

        let mut eng = Engine::with_options(
            plan,
            ws,
            cfg,
            EngineOptions {
                verify_lanes: MAX_LANES,
                ..Default::default()
            },
        )
        .unwrap();
        let mut driver = DsparkDriver::new(&mut eng, model, 7).unwrap();
        // Re-trigger widening after prefill
        let mut got = Vec::new();
        let g0 = driver.prefill_batched(&eng, &pool, &pool, &prompt, 16);
        got.push(g0);
        driver.model.observe_tokens(&cjk_toks);
        assert!(driver.model.is_draft_vocab_widened());
        let mut cur = g0;
        let mut step_out = Vec::new();
        while got.len() < expected.len() {
            driver.step_tree(&eng, &pool, cur, &mut step_out);
            for &t in &step_out {
                if got.len() < expected.len() {
                    got.push(t);
                }
            }
            cur = *step_out.last().unwrap();
        }
        assert_eq!(got, expected, "auto-widened DSpark must stay 100% lossless");

        // 4. Session reset restores fast hot-vocab immediately without rebuilding weights!
        driver.model.reset();
        assert!(!driver.model.is_draft_vocab_widened());
        assert_eq!(driver.model.draft_vocab_shape(), Some((16, 0)));

        // 5. Pinned (auto_widen = false) never widens even on 100% high-ID tokens.
        driver.model.set_draft_vocab_auto_widen(false);
        driver.model.observe_tokens(&cjk_toks);
        assert!(!driver.model.is_draft_vocab_widened());
        assert!(driver.model.draft_vocab_shape().is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn spec_cost_model_branching_calibration_session_persistence_and_block2_attribution() {
        // 1. Branching-tree calibration (`s > 0` with ZERO linear-chain observations) must project
        //    wall_ms through `V_concave(m, 0) / V_concave(m, s)` and calibrate live (not stay frozen)!
        let mut cm = SpecCostModel::for_model(160, 16);
        let prior_v8 = cm.predict_verify_ms(8);
        // Simulate hardware that is ~1.8x slower than cold-start prior, observing ONLY branching trees.
        for _ in 0..8 {
            let tree_ms = cm.concave_verify_ms(8, 2);
            let _ = tree_ms;
            cm.observe_verify_tree(8, 2, 85.0);
        }
        let cal_v8 = cm.predict_verify_ms(8);
        assert!(
            cal_v8 > prior_v8 * 1.4,
            "branching-only observations must calibrate verify_ms live (prior={prior_v8:.2}, after={cal_v8:.2})"
        );
        assert!(cm.verify_obs[8] == 8 && cm.chain_obs[8] == 0);

        // Once direct linear-chain obs arrive at width 8, subsequent branching obs calibrate sibling_alpha.
        cm.observe_verify_tree(8, 0, 95.0);
        assert_eq!(cm.chain_obs[8], 1);
        let alpha_before = cm.sibling_alpha();
        for _ in 0..16 {
            cm.observe_verify_tree(8, 3, 72.0);
        }
        assert!(
            cm.sibling_alpha() < alpha_before,
            "sibling_alpha should adapt once chain_obs[8] > 0 (before={alpha_before:.3}, after={:.3})",
            cm.sibling_alpha()
        );

        // 2. reset_session(false) preserves ALL measured hardware timings while resetting acceptance cal!
        cm.observe_draft(7.6);
        cm.observe_draft(8.0);
        let saved_draft = cm.draft_ms;
        let saved_v8 = cm.predict_verify_ms(8);
        let saved_alpha = cm.sibling_alpha();
        for _ in 0..20 {
            cm.observe_acceptance(&[0.9, 0.9, 0.9], 0, true);
        }
        assert!(cm.calibration_factor(true) < 0.95);

        cm.reset_session(false);
        assert!((cm.draft_ms - saved_draft).abs() < 1e-9);
        assert!((cm.predict_verify_ms(8) - saved_v8).abs() < 1e-9);
        assert!((cm.sibling_alpha() - saved_alpha).abs() < 1e-9);
        assert!((cm.calibration_factor(true) - 1.0).abs() < 1e-9);

        // 3. reset_session(true) (context drop > 256) resets verify_ms to short-context prior while
        //    STILL preserving measured hardware `draft_ms` and `sibling_alpha`!
        cm.reset_session(true);
        assert!((cm.draft_ms - saved_draft).abs() < 1e-9);
        assert!((cm.sibling_alpha() - saved_alpha).abs() < 1e-9);
        assert!((cm.predict_verify_ms(8) - prior_v8).abs() < 1e-6);

        // 4. select_optimal_subtree_2d charges `extra_draft_ms` ONLY to Block-2 subtrees!
        let mut b1_only = CandidateTree::root_only(1);
        let mut cur = 0usize;
        let mut s = 1.0f32;
        for i in 1..=7u32 {
            s *= 0.94;
            cur = b1_only.push(cur, 10 + i, s).unwrap();
        }
        let mut with_weak_b2 = b1_only;
        assert_eq!(
            with_weak_b2.chain_linear_block2(cur, &[21, 22, 23, 24], &[0.12, 0.04, 0.01, 0.005]),
            4
        );
        assert_eq!(with_weak_b2.block2_start, 8);

        let dp_cm = SpecCostModel::new();
        let sel_b1_ref = dp_cm.select_optimal_subtree_2d(&b1_only, 15, 1.0, 0.0);
        let sel_weak_b2 = dp_cm.select_optimal_subtree_2d(&with_weak_b2, 15, 1.0, 25.0);
        assert_eq!(
            sel_weak_b2.len, sel_b1_ref.len,
            "weak Block 2 must fall back cleanly to Block-1-only subtree"
        );
        assert!(
            (sel_weak_b2.expected_ms - sel_b1_ref.expected_ms).abs() < 1e-6,
            "Block-1-only subtree must NOT be charged extra_draft_ms (got {:.3} vs {:.3})",
            sel_weak_b2.expected_ms,
            sel_b1_ref.expected_ms
        );

        // When Block 2 IS strong, 2D Tree-DP selects Block-2 nodes and charges extra_draft_ms!
        let mut with_strong_b2 = b1_only;
        assert_eq!(
            with_strong_b2.chain_linear_block2(
                cur,
                &[31, 32, 33, 34, 35, 36, 37],
                &[0.94, 0.88, 0.83, 0.78, 0.73, 0.69, 0.65]
            ),
            7
        );
        let sel_strong_b2 = dp_cm.select_optimal_subtree_2d(&with_strong_b2, 15, 1.0, 3.5);
        assert!(sel_strong_b2.len > 8);
        assert!(
            sel_strong_b2.expected_ms
                >= dp_cm.draft_ms + 3.5 + dp_cm.predict_verify_ms(sel_strong_b2.len) - 1e-3
        );

        // 5. MoE 2-block gate defaults OFF when draft_ms > 4.5 ms in strict (<= 8.0 ms in fast).
        let mut slow_moe = SpecCostModel::for_model(160, 16);
        slow_moe.observe_draft(8.0);
        assert!(
            !slow_moe.should_chain_second_block_cost(true, false, false, 15, 0.70, 6.5, 8, false)
        );
        assert!(slow_moe.should_chain_second_block_cost(true, false, false, 15, 0.70, 6.5, 8, true));
        let mut fast_moe = SpecCostModel::for_model(160, 16);
        fast_moe.observe_draft(3.5);
        assert!(
            fast_moe.should_chain_second_block_cost(true, false, false, 15, 0.70, 6.5, 8, false)
        );
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn resident_dspark_restores_neural_drafting_after_a_cooldown() {
        let mut guard = DsparkGuard::new();
        guard.prefer_plain_cooldown();
        assert!(!guard.should_bypass_neural());
        guard.observe_neural_step(1, 30.0, 80.0);
        for _ in 0..64 {
            assert!(guard.should_bypass_neural());
        }
        assert!(!guard.should_bypass_neural());
        guard.observe_neural_step(4, 25.0, 80.0);
        assert!(!guard.should_bypass_neural());
        guard.reset();
        assert_eq!(guard.cooldown_remaining(), 0);
        assert!(!guard.should_bypass_neural());
    }

    #[test]
    fn dspark_guard_skip_draft_hysteresis_backoff_and_reengagement() {
        let mut guard = DsparkGuard::new();
        let plain_tps = 1000.0 / 17.5; // ~57.14 tok/s

        // 1. High-yield neural steps never trigger bypass.
        for _ in 0..10 {
            assert!(!guard.should_bypass_neural());
            // 4 tokens in 40 ms = 100 tok/s >> 0.97 * 57.14
            guard.observe_neural_step(4, 40.0, plain_tps);
        }
        assert_eq!(guard.low_streak(), 0);
        assert_eq!(guard.cooldown_remaining(), 0);
        assert_eq!(guard.bypass_steps(), 0);

        // 2. Sustained low-yield hard-prose steps (< 0.985 * plain_tps) trigger 6-step cooldown
        //    after 3 consecutive low-EWMA steps.
        let mut steps_until_cooldown = 0u32;
        while guard.cooldown_remaining() == 0 && steps_until_cooldown < 30 {
            assert!(!guard.should_bypass_neural());
            // 1 token in 25 ms = 40 tok/s < 0.985 * 57.14
            guard.observe_neural_step(1, 25.0, plain_tps);
            steps_until_cooldown += 1;
        }
        assert_eq!(guard.cooldown_remaining(), 6);
        assert!(
            steps_until_cooldown >= DsparkGuard::LOW_STREAK_TRIGGER,
            "must require at least {} low-yield steps before triggering cooldown",
            DsparkGuard::LOW_STREAK_TRIGGER
        );

        // 3. Consume 6-step cooldown -> enters probe mode on next step!
        for _ in 0..6 {
            assert!(guard.should_bypass_neural());
        }
        assert_eq!(guard.bypass_steps(), 6);
        assert!(guard.is_probing());
        assert!(!guard.should_bypass_neural()); // allow 1 neural probe

        // 4. Failed probe escalates cooldown 6 -> 12 -> 24 (bounded at 24).
        guard.observe_neural_step(1, 24.0, plain_tps); // 41.7 < 56.3
        assert_eq!(guard.cooldown_remaining(), 12);
        assert_eq!(guard.cooldown_tier(), 1);
        for _ in 0..12 {
            assert!(guard.should_bypass_neural());
        }
        assert!(guard.is_probing());
        assert!(!guard.should_bypass_neural());

        guard.observe_neural_step(1, 24.0, plain_tps); // still hard prose
        assert_eq!(guard.cooldown_remaining(), 24);
        assert_eq!(guard.cooldown_tier(), 2);
        for _ in 0..24 {
            assert!(guard.should_bypass_neural());
        }
        assert!(guard.is_probing());
        assert!(!guard.should_bypass_neural());

        // Another failed probe stays capped at 24 steps.
        guard.observe_neural_step(1, 24.0, plain_tps);
        assert_eq!(guard.cooldown_remaining(), 24);
        assert_eq!(guard.cooldown_tier(), 2);
        for _ in 0..24 {
            assert!(guard.should_bypass_neural());
        }
        assert!(guard.is_probing());
        assert!(!guard.should_bypass_neural());

        // 5. Successful probe (entropy drops -> code/edit) re-engages immediately!
        guard.observe_neural_step(4, 38.0, plain_tps); // 105.3 tok/s >> 56.3
        assert!(!guard.is_probing());
        assert_eq!(guard.cooldown_remaining(), 0);
        assert_eq!(guard.cooldown_tier(), 0);
        assert_eq!(guard.low_streak(), 0);
        assert!(!guard.should_bypass_neural());
        assert_eq!(guard.bypass_steps(), 6 + 12 + 24 + 24);

        // 6. DFlash2Quant defaults to mixed MSE-Q4_K while keeping q8_0/bf16 explicitly selectable.
        assert_eq!(DFlash2Quant::parse(""), DFlash2Quant::Q4K);
        assert_eq!(DFlash2Quant::parse("q4_k"), DFlash2Quant::Q4K);
        assert_eq!(DFlash2Quant::parse("q8_0"), DFlash2Quant::Q8_0);
        assert_eq!(DFlash2Quant::parse("q8"), DFlash2Quant::Q8_0);
        assert_eq!(DFlash2Quant::parse("bf16"), DFlash2Quant::Bf16);
    }

    #[test]
    fn dspark_block2_kv_end_never_reads_unwritten_slots() {
        let dir = std::env::temp_dir().join(format!("oxe-dspark-b2-kv-end-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target_path = dir.join("target.gguf");
        let draft_path = dir.join("draft.gguf");
        mini_minicpm5_model(&target_path);
        write_synthetic_dspark(&draft_path);

        let opt = LoadOptions {
            cache_dir: Some(dir.join("cache")),
            progress: false,
            threads: 2,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&target_path, 2, 256, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let cfg = EngineConfig {
            n_ctx: 256,
            logits: false,
            trace: false,
            profile: false,
        };

        let mut eng = Engine::with_options(
            plan,
            ws,
            cfg.clone(),
            EngineOptions {
                verify_lanes: MAX_LANES,
                ..Default::default()
            },
        )
        .unwrap();
        let mut model = DsparkModel::load_with_quant(
            &draft_path,
            plan.desc.n_layer,
            plan.desc.n_embd,
            plan.desc.n_vocab,
            256,
            2,
            DsparkQuant::Q4K,
        )
        .unwrap();
        eng.set_hidden_tap(&model.cfg.tap_layers);

        // Prefill p = 8 prompt tokens and materialize DSpark KV strictly for [0..8).
        let prompt = [2u32, 7, 13, 25, 33, 41, 51, 59];
        let g0 = eng.prefill(&pool, &prompt, 16).unwrap();
        let tapped = eng.tapped_prefill().to_vec();
        model.push_target_features(&pool, &tapped, 0, prompt.len());
        let p = prompt.len();
        assert_eq!(model.kv.len, p);
        assert_eq!(model.pending_count, 0);

        let fill_unwritten_kv = |m: &mut DsparkModel, bits_a: u16, bits_b: u16| {
            let hd = m.kv.head_dim;
            let n_ctx = m.kv.n_ctx;
            let v_stride = m.kv.v_stride;
            let n_layer = m.kv.n_layer;
            let n_head_kv = m.kv.n_head_kv;
            let k_sl = m.kv.k.as_u16_mut_slice();
            let vt_sl = m.kv.vt.as_u16_mut_slice();
            for l in 0..n_layer {
                for kvh in 0..n_head_kv {
                    let k_base = (l * n_head_kv + kvh) * n_ctx * hd;
                    let v_base = (l * n_head_kv + kvh) * hd * v_stride;
                    for pos in p..(p + 16) {
                        let pat = if pos % 2 == 0 { bits_a } else { bits_b };
                        for d in 0..hd {
                            k_sl[k_base + pos * hd + d] = pat;
                            vt_sl[v_base + d * v_stride + pos] = pat;
                        }
                    }
                }
            }
        };

        // Run Block-2 draft (`pos = p + 7` while materialized `kv.len == p`) with zeroed unwritten
        // slots [p..p+16) vs poisoned huge finite FP16 values (+48.0 / -48.0) in [p..p+16).
        fill_unwritten_kv(&mut model, 0x0000, 0x0000);
        let (toks_zero, confs_zero) =
            model.draft_block(&pool, &eng, g0, p + 7, 7, 0.0, ConfMode::PerToken);
        let logits_zero = model.scratch.logits.clone();

        fill_unwritten_kv(&mut model, f32_to_f16_bits(48.0), f32_to_f16_bits(-48.0));
        let (toks_poison, confs_poison) =
            model.draft_block(&pool, &eng, g0, p + 7, 7, 0.0, ConfMode::PerToken);
        let logits_poison = model.scratch.logits.clone();

        assert_eq!(
            toks_zero, toks_poison,
            "Block-2 draft tokens must NEVER depend on unwritten KV slots [kv_end..pos)"
        );
        assert_eq!(
            confs_zero, confs_poison,
            "Block-2 draft confs must NEVER depend on unwritten KV slots [kv_end..pos)"
        );
        assert_eq!(
            logits_zero, logits_poison,
            "Block-2 raw logits must be bit-exact invariant to poison in unwritten KV slots [kv_end..pos)"
        );
        assert_eq!(model.kv.len, p, "Block-2 must remain read-only on KV");

        // Also verify full 2-block DsparkDriver decode preserves 100% bit-exact greedy parity!
        let base_eng = Engine::new(plan, ws, cfg.clone()).unwrap();
        let mut expected = Vec::new();
        let mut tok = base_eng.prefill(&pool, &prompt, 16).unwrap();
        expected.push(tok);
        while expected.len() < 16 {
            tok = base_eng.step(&pool, tok);
            expected.push(tok);
        }

        let mut eng2 = Engine::with_options(
            plan,
            ws,
            cfg,
            EngineOptions {
                verify_lanes: MAX_LANES,
                ..Default::default()
            },
        )
        .unwrap();
        model.reset();
        let mut driver = DsparkDriver::new(&mut eng2, model, 7).unwrap();
        driver.two_block_enabled = true;
        driver.two_block_explicit = true;
        let mut got = Vec::new();
        let mut cur = driver.prefill_batched(&eng2, &pool, &pool, &prompt, 16);
        got.push(cur);
        let mut step_out = Vec::new();
        while got.len() < expected.len() {
            driver.step_tree(&eng2, &pool, cur, &mut step_out);
            for &t in &step_out {
                if got.len() < expected.len() {
                    got.push(t);
                }
            }
            cur = *step_out.last().unwrap();
        }
        assert_eq!(
            got, expected,
            "2-block DSpark decode must stay 100% lossless"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn select_ascii_first_vocab_ids_prioritizes_ascii_and_bpe_markers() {
        let dir = std::env::temp_dir().join(format!("oxe-ascii-vocab-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. GGUF WITH tokenizer.ggml.tokens: low IDs are CJK/emoji/empty, high IDs are ASCII/BPE/SP!
        let tokens: Vec<&str> = vec![
            "中文",    // 0: non-ASCII
            "🚀",      // 1: emoji
            "",        // 2: empty (not ASCII core)
            "日本語",  // 3: non-ASCII
            "hello",   // 4: ASCII
            "Ġworld",  // 5: GPT-2 space marker + ASCII
            "Ċ",       // 6: GPT-2 newline marker
            "ĉindent", // 7: GPT-2 tab marker + ASCII
            "č",       // 8: GPT-2 CR marker
            "▁rust",   // 9: SentencePiece marker + ASCII
            "αβγ",     // 10: Greek non-ASCII
            "\t\n\r ", // 11: raw whitespace ASCII
            "fn->",    // 12: code ASCII
            "pub::",   // 13: code ASCII
            "한국어",  // 14: Korean non-ASCII
            "x_0=1;",  // 15: code ASCII
        ];
        let with_tok_path = dir.join("with_tokens.gguf");
        {
            let mut w = GgufWriter {
                kv: Vec::new(),
                n_kv: 0,
                tensors: Vec::new(),
            };
            w.str("general.architecture", "qwen35");
            w.key("tokenizer.ggml.tokens", 9);
            w.kv.extend(8u32.to_le_bytes()); // string element type
            w.kv.extend((tokens.len() as u64).to_le_bytes());
            for t in &tokens {
                w.kv.extend((t.len() as u64).to_le_bytes());
                w.kv.extend(t.as_bytes());
            }
            w.write(&with_tok_path);
        }
        let g = Gguf::open(&with_tok_path).unwrap();

        // All 10 ASCII/BPE/SP tokens are: [4, 5, 6, 7, 8, 9, 11, 12, 13, 15].
        let sel10 = select_ascii_first_vocab_ids(&g, tokens.len(), 10);
        assert_eq!(sel10, vec![4, 5, 6, 7, 8, 9, 11, 12, 13, 15]);

        // Target smaller than ASCII count (6) picks lowest-ID 6 ASCII/BPE tokens sorted ascending.
        let sel6 = select_ascii_first_vocab_ids(&g, tokens.len(), 6);
        assert_eq!(sel6, vec![4, 5, 6, 7, 8, 9]);

        // Target larger than ASCII count (12) picks ALL 10 ASCII tokens + 2 lowest-ID non-ASCII (0, 1), sorted!
        let sel12 = select_ascii_first_vocab_ids(&g, tokens.len(), 12);
        assert_eq!(sel12, vec![0, 1, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15]);

        // Verify helper classifications directly.
        assert!(is_ascii_code_core_token("Ġfunction"));
        assert!(is_ascii_code_core_token("Ċĉreturn 0;"));
        assert!(is_ascii_code_core_token("▁impl"));
        assert!(!is_ascii_code_core_token(""));
        assert!(!is_ascii_code_core_token("Ġ中文"));
        assert!(!is_ascii_code_core_token("hello🚀"));

        // 2. GGUF WITHOUT tokenizer.ggml.tokens: gracefully falls back to 0..target_count!
        let no_tok_path = dir.join("no_tokens.gguf");
        {
            let mut w = GgufWriter {
                kv: Vec::new(),
                n_kv: 0,
                tensors: Vec::new(),
            };
            w.str("general.architecture", "qwen35");
            w.write(&no_tok_path);
        }
        let g_no = Gguf::open(&no_tok_path).unwrap();
        assert_eq!(
            select_ascii_first_vocab_ids(&g_no, 64, 16),
            (0..16u32).collect::<Vec<_>>()
        );

        // 3. DFlash2VocabHead builds ASCII-first static core + auto-widens on CJK burst + resets cleanly!
        let target_path = dir.join("target_tok.gguf");
        {
            let mut w = GgufWriter {
                kv: Vec::new(),
                n_kv: 0,
                tensors: Vec::new(),
            };
            w.str("general.architecture", "qwen35");
            // 32 vocab rows: 0..16 are non-ASCII, 16..32 are ASCII!
            w.key("tokenizer.ggml.tokens", 9);
            w.kv.extend(8u32.to_le_bytes());
            w.kv.extend(32u64.to_le_bytes());
            for i in 0..16 {
                let s = format!("中{i}");
                w.kv.extend((s.len() as u64).to_le_bytes());
                w.kv.extend(s.as_bytes());
            }
            for i in 0..16 {
                let s = format!("Ġtok{i}");
                w.kv.extend((s.len() as u64).to_le_bytes());
                w.kv.extend(s.as_bytes());
            }
            w.tensor("output.weight", &[256, 32], GgmlType::F32, 42);
            w.write(&target_path);
        }
        let mut vh = DFlash2VocabHead::build(&target_path, QType::Q4K, 16, 8, 2).unwrap();
        vh.auto_widen_enabled = true;
        // Static core MUST contain IDs 16..32 (100% ASCII) and NOT 0..16 (non-ASCII)!
        for id in 16..32u32 {
            assert!(vh.in_static(id), "ASCII token {id} must be in static core");
        }
        for id in 0..16u32 {
            assert!(
                !vh.in_static(id),
                "CJK token {id} should not be in static core"
            );
        }
        // Observing 100% ASCII tokens keeps hot-vocab active (not widened).
        let ascii_stream: Vec<u32> = (16..32u32).collect();
        vh.observe_tokens(&ascii_stream);
        assert!(!vh.is_widened_to_full());
        // Burst of CJK tokens (`0..16`) exceeds 10% miss EWMA -> cleanly auto-widens to full vocab!
        let cjk_stream: Vec<u32> = (0..16u32).collect();
        vh.observe_tokens(&cjk_stream);
        assert!(
            vh.is_widened_to_full(),
            "DFlash2VocabHead must auto-widen on CJK burst (miss rate={:.3})",
            vh.high_id_rate()
        );
        vh.reset_dynamic();
        assert!(!vh.is_widened_to_full());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nanbeige_dense_cost_model_prior_realistic() {
        // 1. Nanbeige4.3-3B (44L x 3072 x 10752) dense prior matches live silicon (~52 / 16.9 / 15.0 ms).
        let nb = SpecCostModel::for_dense(44, 3072, 10_752);
        assert!(!nb.is_moe());
        assert_eq!(nb.c_exp(), 0.0);
        assert_eq!(nb.sibling_alpha(), 1.0);
        assert!(
            (nb.v_fixed() - 52.0).abs() < 0.5,
            "v_fixed={}",
            nb.v_fixed()
        );
        assert!((nb.c_tok() - 16.9).abs() < 0.2, "c_tok={}", nb.c_tok());
        assert!((nb.draft_ms - 15.0).abs() < 0.2, "draft_ms={}", nb.draft_ms);

        // 2. SpecCostModel::for_model(0, 0) also defaults to realistic Nanbeige dense prior (not 2.5 / 3.5!).
        let nb_def = SpecCostModel::for_model(0, 0);
        assert!((nb_def.c_tok() - 16.9).abs() < 0.2);
        assert!((nb_def.draft_ms - 15.0).abs() < 0.2);

        // 3. Small dense model (16L x 1024 x 2816) scales down proportionally.
        let small = SpecCostModel::for_dense(16, 1024, 2816);
        assert!(small.v_fixed() < 15.0 && small.v_fixed() >= 5.0);
        assert!(small.c_tok() < 5.0 && small.c_tok() >= 1.0);
        assert!(small.draft_ms < 5.0 && small.draft_ms >= 2.0);

        // 4. Realistic Nanbeige prior prunes low-probability (0.15) tail tokens instead of over-drafting!
        let mut cand = CandidateTree::root_only(1);
        let n1 = cand.push(0, 10, 0.85).unwrap();
        let n2 = cand.push(n1, 11, 0.70).unwrap();
        let n3 = cand.push(n2, 12, 0.15).unwrap(); // negative EV at c_tok = 16.9 ms/tok!
        let _n4 = cand.push(n3, 13, 0.08).unwrap();
        let sel = nb.select_optimal_subtree_2d(&cand, 8, 1.0, 0.0);
        assert_eq!(
            sel.len, 3,
            "Nanbeige dense prior should keep high-prob [root, 0.85, 0.70] and prune 0.15 tail (got len={})",
            sel.len
        );

        // 5. DsparkGuard true-V(1) calibration + 0.985 threshold protects prose against true 61 tok/s plain!
        assert!((DsparkGuard::RATIO_THRESH - 0.985).abs() < 1e-9);
        let mut cm = SpecCostModel::for_model(160, 16); // prior V(1) = 17.50 ms -> 57.14 tok/s
        assert!(!cm.has_plain_obs());
        let mut guard = DsparkGuard::new();

        // Fast workload (100 tok/s >> 1.08 * 57.14 = 61.7) NEVER triggers plain calibration.
        for _ in 0..5 {
            guard.observe_neural_step_with_plain_obs(
                4,
                40.0,
                1000.0 / cm.plain_verify_ms(),
                cm.has_plain_obs(),
            );
            assert!(!guard.cal_plain_pending());
        }

        // Borderline prose (58.0 tok/s: above stale 57.14 prior, BELOW true 61.0 plain!) triggers
        // 1 lightweight calibration plain step after CAL_PLAIN_AFTER_OBS steps!
        guard.reset();
        for _ in 0..DsparkGuard::CAL_PLAIN_AFTER_OBS {
            let plain_tps = 1000.0 / cm.plain_verify_ms();
            guard.observe_neural_step_with_plain_obs(2, 34.48, plain_tps, cm.has_plain_obs());
            // 58.0 tok/s
        }
        assert!(
            guard.cal_plain_pending(),
            "borderline prose (< 1.08 * prior_plain_tps) must schedule 1 V(1) calibration plain step"
        );
        assert!(guard.should_bypass_neural());
        assert_eq!(guard.cal_plain_steps(), 1);
        assert!(
            !guard.is_probing(),
            "calibration step must not enter cooldown probe mode"
        );

        // Record true live plain V(1) = 16.4 ms (60.98 tok/s): plain_verify_ms() anchors immediately!
        cm.observe_verify(1, 16.4);
        assert!(cm.has_plain_obs());
        assert!((cm.plain_verify_ms() - 16.4).abs() < 1e-6);

        // Now prose at 58.0 tok/s < 0.985 * 60.98 = 60.06 tok/s cleanly trips DsparkGuard cooldown!
        let mut tripped = false;
        for _ in 0..10 {
            let plain_tps = 1000.0 / cm.plain_verify_ms();
            guard.observe_neural_step_with_plain_obs(2, 34.48, plain_tps, cm.has_plain_obs());
            if guard.cooldown_remaining() > 0 {
                tripped = true;
                break;
            }
        }
        assert!(
            tripped,
            "anchored to true 61.0 tok/s V(1), DsparkGuard must trip cooldown on 58.0 tok/s prose"
        );
    }

    #[test]
    #[expect(clippy::field_reassign_with_default)]
    fn strict_and_fast_calibration_emas_are_isolated() {
        let mut cm = SpecCostModel::for_model(160, 16);
        let strict_cal0 = cm.calibration_factor_for(true, false);
        let fast_cal0 = cm.calibration_factor_for(true, true);
        assert_eq!(strict_cal0.to_bits(), fast_cal0.to_bits());

        // Feed many high-acceptance fast-mode tree observations: fast calibration rises while
        // strict calibration remains 100% bit-identical!
        let mut tree = DsparkTreeDraft::default();
        tree.len = 4;
        tree.parents[..4].copy_from_slice(&[-1, 0, 1, 2]);
        tree.raw_survivals[..4].copy_from_slice(&[1.0, 0.4, 0.16, 0.064]);
        tree.survivals[..4].copy_from_slice(&[1.0, 0.4, 0.16, 0.064]);
        for _ in 0..40 {
            cm.observe_tree_acceptance_for(&tree, &[0, 1, 2, 3], 4, true, true);
            cm.observe_acceptance_for(&[0.4, 0.4, 0.4], 3, true, true);
        }
        assert_eq!(
            cm.calibration_factor_for(true, false).to_bits(),
            strict_cal0.to_bits(),
            "fast-mode observations must never distort strict calibration EMA"
        );
        assert!(
            cm.calibration_factor_for(true, true) > 1.10,
            "fast-mode calibration should adapt upward on relaxed high acceptance, got {}",
            cm.calibration_factor_for(true, true)
        );
        assert_eq!(
            cm.choose_k_for(&[0.5, 0.5, 0.5, 0.5], false, false),
            SpecCostModel::for_model(160, 16).choose_k(&[0.5, 0.5, 0.5, 0.5], false),
            "fast-mode slot acceptance must never alter strict choose_k"
        );

        // Now feed low-acceptance strict observations: strict calibration drops while fast stays unchanged!
        let fast_cal_before_strict = cm.calibration_factor_for(true, true);
        for _ in 0..40 {
            cm.observe_tree_acceptance_for(&tree, &[0], 4, true, false);
        }
        assert_eq!(
            cm.calibration_factor_for(true, true).to_bits(),
            fast_cal_before_strict.to_bits(),
            "strict-mode observations must never distort fast calibration EMA"
        );
        assert!(cm.calibration_factor_for(true, false) < 0.95);
    }

    #[test]
    fn v0511_q2k_draft_lm_head_accuracy_bytes_and_strict_parity() {
        // Verify Q2_K draft LM head quantizer + NEON SDOT/scalar matvec accuracy & 1.71x byte reduction vs Q4_K.
        let k = 512usize;
        let rows = 64usize;
        let n_slots = 4usize;
        let q2_rb = (k / 256) * Q2K_BLK_BYTES;
        let q4_rb = QType::Q4K.row_bytes(k);
        assert_eq!(q2_rb, 168);
        assert_eq!(q4_rb, 288);
        assert!(
            q2_rb * 10 < q4_rb * 6,
            "Q2_K must be <60% of Q4_K DRAM bytes"
        );

        let mut seed = 0x2026_0511_cafe_babeu64;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
        };

        let mut w_f32 = vec![0.0f32; rows * k];
        for r in 0..rows {
            for j in 0..k {
                // Plant distinct dominant directions per row so argmax/top-5 is well-defined.
                let base = next_f32() * 0.35;
                let sig = if (j % rows) == r { 1.8 } else { 0.0 };
                w_f32[r * k + j] = base + sig;
            }
        }
        let mut w_q2 = vec![0u8; rows * q2_rb];
        let mut w_deq = vec![0.0f32; k];
        for r in 0..rows {
            quantize_row_q2_k(
                &w_f32[r * k..(r + 1) * k],
                &mut w_q2[r * q2_rb..(r + 1) * q2_rb],
            );
            dequantize_row_q2_k(&w_q2[r * q2_rb..(r + 1) * q2_rb], &mut w_deq);
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for j in 0..k {
                let a = w_f32[r * k + j] as f64;
                let b = w_deq[j] as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(cos > 0.90, "row {r} Q2_K dequant cosine too low: {cos:.4}");
        }

        // Quantize 4 activation slots to Q8_K and compare `matmul_q2k_q8k_in_job` vs f32 reference!
        let act_rb = ActType::Q8K.bytes(k);
        let mut x_f32 = vec![0.0f32; n_slots * k];
        let mut x_q8 = vec![0u8; n_slots * act_rb];
        for s in 0..n_slots {
            let target_row = (s * 13 + 5) % rows;
            for j in 0..k {
                x_f32[s * k + j] = w_f32[target_row * k + j] + next_f32() * 0.1;
            }
            kernels_sys::quantize_act(
                ActType::Q8K,
                &x_f32[s * k..(s + 1) * k],
                &mut x_q8[s * act_rb..(s + 1) * act_rb],
            );
        }

        let mut out_q2 = vec![0.0f32; n_slots * rows];
        for tid in 0..4 {
            unsafe {
                matmul_q2k_q8k_in_job(
                    tid,
                    4,
                    w_q2.as_ptr(),
                    k,
                    rows,
                    x_q8.as_ptr(),
                    out_q2.as_mut_ptr(),
                    rows,
                    0,
                    n_slots,
                );
            }
        }
        for s in 0..n_slots {
            let mut ref_logits = vec![0.0f32; rows];
            for r in 0..rows {
                let mut acc = 0.0f32;
                for j in 0..k {
                    acc += w_f32[r * k + j] * x_f32[s * k + j];
                }
                ref_logits[r] = acc;
            }
            let ref_best = ref_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let q2_best = out_q2[s * rows..(s + 1) * rows]
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(
                q2_best, ref_best,
                "slot {s}: Q2_K draft head argmax ({q2_best}) != f32 ref ({ref_best})"
            );
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for r in 0..rows {
                let a = ref_logits[r] as f64;
                let b = out_q2[s * rows + r] as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(cos > 0.94, "slot {s} Q2_K logit cosine too low: {cos:.4}");
        }
    }

    #[test]
    fn v0511_spec_cost_model_single_point_v1_anchor_and_moe_budget_cap() {
        // 1. Single-point (`n == 1`) refit must NOT inflate V(1) upward from a slow V(8) sample.
        let mut cm = SpecCostModel::for_model(160, 16);
        let prior_v1 = cm.predict_verify_ms(1);
        let slow_v8 = cm.predict_verify_ms(8) * 1.65;
        cm.observe_verify_tree(8, 0, slow_v8);
        assert!(
            (cm.predict_verify_ms(1) - prior_v1).abs() < 1e-6,
            "single slow V(8) must anchor V(1) at prior_v1 ({prior_v1:.2}), got {:.2}",
            cm.predict_verify_ms(1)
        );
        assert!(
            (cm.predict_verify_ms(8) - slow_v8).abs() < 0.25,
            "V(8) should still track the observed slow_v8 ({slow_v8:.2}), got {:.2}",
            cm.predict_verify_ms(8)
        );

        // 2. Concave 160E/top-16 MoE tree budget caps to `<= 6` when depth-4 survival sum `S_4 < 0.60`,
        //    and allows `> 6` when `S_4 >= 0.60`!
        let mut low_s4 = CandidateTree::root_only(1);
        let mut par = 0usize;
        for d in 1..=7 {
            let s = 0.80f32.powi(d); // S_4 = 0.80^4 = 0.4096 < 0.60
            par = low_s4.push(par, 10 + d as u32, s).unwrap();
        }
        let sel_low = cm.select_optimal_subtree_2d(&low_s4, 12, 1.0, 0.0);
        assert!(
            sel_low.len <= 6,
            "160E/top-16 MoE with S_4=0.41 < 0.60 must cap budget <= 6, got {}",
            sel_low.len
        );

        let mut high_s4 = CandidateTree::root_only(1);
        let mut par = 0usize;
        for d in 1..=8 {
            let s = 0.94f32.powi(d); // S_4 = 0.94^4 = 0.7807 >= 0.60
            par = high_s4.push(par, 20 + d as u32, s).unwrap();
        }
        let sel_high = cm.select_optimal_subtree_2d(&high_s4, 12, 1.0, 0.0);
        assert!(
            sel_high.len > 6,
            "160E/top-16 MoE with S_4=0.78 >= 0.60 should allow > 6 lanes, got {}",
            sel_high.len
        );
    }

    #[test]
    fn v0511_dspark_guard_dense_cooldown_and_2block_fast_unlock() {
        // 1. Dense model guard uses shorter cooldown [3, 5, 8] and higher LOW_STREAK_TRIGGER = 4.
        let mut dense_g = DsparkGuard::new_for_model(false);
        let plain_tps = 100.0;
        // 3 consecutive slow steps must NOT trip dense guard (trigger is 4).
        for _ in 0..3 {
            dense_g.observe_neural_step_with_plain_obs(1, 30.0, plain_tps, true);
        }
        assert_eq!(
            dense_g.cooldown_remaining(),
            0,
            "dense guard needs 4 slow steps"
        );
        // 4th slow step trips tier 0 -> cooldown = 3 (vs 6 on MoE).
        dense_g.observe_neural_step_with_plain_obs(1, 30.0, plain_tps, true);
        assert_eq!(dense_g.cooldown_remaining(), 3);
        // Drain cooldown (3 bypassed steps) and probe-fail again -> tier 1 -> cooldown = 5 (vs 12 on MoE).
        for _ in 0..3 {
            assert!(dense_g.should_bypass_neural());
        }
        assert!(!dense_g.should_bypass_neural());
        dense_g.observe_neural_step_with_plain_obs(1, 30.0, plain_tps, true);
        assert_eq!(dense_g.cooldown_remaining(), 5);

        // MoE guard keeps [6, 12, 24] and trigger = 3.
        let mut moe_g = DsparkGuard::new_for_model(true);
        for _ in 0..3 {
            moe_g.observe_neural_step_with_plain_obs(1, 30.0, plain_tps, true);
        }
        assert_eq!(moe_g.cooldown_remaining(), 6);

        // 2. 2-Block chaining unlocks in `:fast` on BOTH gates:
        //    (a) Dense model with S_7 = 0.38 (blocked in strict by S_7 < 0.55, unlocked in fast >= 0.35),
        //    (b) MoE model with draft_ms = 6.5 (blocked in strict by draft_ms > 4.5, unlocked in fast <= 8.0).
        let mut cm_dense = SpecCostModel::for_model(0, 0);
        cm_dense.observe_draft(2.0);
        cm_dense.observe_verify_tree(8, 0, 45.0);
        cm_dense.observe_verify_tree(15, 0, 55.0);
        assert!(
            !cm_dense.should_chain_second_block_cost(true, false, false, 15, 0.38, 4.0, 8, false),
            "strict mode must block 2-block chaining at S_7=0.38"
        );
        assert!(
            cm_dense.should_chain_second_block_cost(true, false, false, 15, 0.38, 4.0, 8, true),
            "fast mode must unlock 2-block chaining on dense at S_7=0.38"
        );
        let mut cm_moe = SpecCostModel::for_model(160, 16);
        cm_moe.observe_draft(6.5);
        assert!(
            !cm_moe.should_chain_second_block_cost(true, false, false, 15, 0.65, 4.0, 8, false),
            "strict mode must block MoE 2-block chaining when draft_ms=6.5 > 4.5"
        );
        assert!(
            cm_moe.should_chain_second_block_cost(true, false, false, 15, 0.65, 4.0, 8, true),
            "fast mode must unlock MoE 2-block chaining when draft_ms=6.5 <= 8.0"
        );
    }

    #[test]
    fn v0511_fast_vocab_cap_prefix_slicing_zero_ram() {
        let dir = std::env::temp_dir().join(format!("oxe-v0511-fast-vcap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mini.gguf");
        mini_minicpm5_model(&path);

        let all_ids: Vec<u32> = (0..64u32).collect();
        let rank = 4usize;
        let w2 = vec![0u16; 64 * rank];
        let w2n = vec![0.0f32; 64];
        let mut dh = DraftVocabHead::build_with_quant(
            &path,
            &w2,
            &w2n,
            rank,
            &all_ids,
            16,
            1,
            DraftHeadQuant::Q2K,
        )
        .unwrap();
        assert_eq!(dh.eff_static_rows(), 64);
        assert_eq!(dh.dyn_len, 0);

        // Apply zero-RAM fast prefix cap = 32: token 50 is now outside active static slice!
        dh.fast_vocab_cap = 32;
        assert_eq!(dh.eff_static_rows(), 32);
        assert!(dh.in_active_static(10));
        assert!(!dh.in_active_static(50));
        dh.observe_tokens(&[10, 50, 51], &w2, &w2n);
        assert!(
            dh.dyn_ids[..dh.dyn_len].contains(&50) && dh.dyn_ids[..dh.dyn_len].contains(&51),
            "tokens outside fast_vocab_cap prefix must be admitted into dyn_w"
        );
        assert!(
            !dh.dyn_ids[..dh.dyn_len].contains(&10),
            "tokens inside fast_vocab_cap prefix must NOT duplicate into dyn_w"
        );

        // Restoring cap = 0 returns to full static slice with zero reallocation!
        dh.fast_vocab_cap = 0;
        assert_eq!(dh.eff_static_rows(), 64);
        assert!(dh.in_active_static(50));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v0512_copy_survival_estimator_and_mid_verify_thresholds() {
        let mut est = CopySurvivalEstimator::new();
        let mut s_deep = [0.0f32; MAX_LANES];
        let mut s_short = [0.0f32; MAX_LANES];
        let n_deep = est.fill_survivals(LinearCopySource::LiveSam, 14, 15, &mut s_deep);
        let n_short = est.fill_survivals(LinearCopySource::LiveSam, 5, 15, &mut s_short);
        assert_eq!(n_deep, 16);
        assert_eq!(n_short, 16);
        assert_eq!(s_deep[0], 1.0);
        assert_eq!(s_short[0], 1.0);
        // Deep match stays well above Two-Wave Head threshold (0.35) at lane 8.
        assert!(s_deep[8] > 0.45, "deep SAM should stay wide: {}", s_deep[8]);
        // Short 5-token match drops into Two-Wave Head (<= 0.35 at lane 8) and Mid-Verify (< 0.25).
        assert!(
            s_short[8] <= 0.35,
            "short SAM must arm Two-Wave Head: {}",
            s_short[8]
        );
        assert!(
            s_short[11] < 0.25,
            "short SAM tail must arm Mid-Verify Lane Drop: {}",
            s_short[11]
        );
        // Strictly monotonically non-increasing.
        for i in 1..16 {
            assert!(s_deep[i] <= s_deep[i - 1] + 1e-6);
            assert!(s_short[i] <= s_short[i - 1] + 1e-6);
        }

        // Empirical adaptation: repeated early divergence lowers tail survivals further.
        let before = s_deep[8];
        for _ in 0..5 {
            est.observe(LinearCopySource::LiveSam, 15, 2);
        }
        let mut s_adapted = [0.0f32; MAX_LANES];
        est.fill_survivals(LinearCopySource::LiveSam, 14, 15, &mut s_adapted);
        assert!(
            s_adapted[8] < before - 0.15,
            "early divergence must pull survival down: before={before} after={}",
            s_adapted[8]
        );
    }

    #[test]
    fn v0512_spec_cost_model_effective_width_drop_calibration() {
        // Exact blend formula: (12 * 10 + 4 * 30) / 40 = 6.
        assert_eq!(SpecCostModel::effective_verify_width(12, 4, 10, 40), 6);
        // No drop -> exact active width.
        assert_eq!(SpecCostModel::effective_verify_width(8, 8, 20, 40), 8);
        // Dense target drop only happens at Two-Wave Head (~7/8 of trunk layers).
        let d_dense = SpecCostModel::estimate_drop_layer(12, 8, 0.20, false, 40);
        assert!(
            d_dense >= 32,
            "dense drop must weight trunk heavily: {d_dense}"
        );
        // MoE early router-dispersion drop (surv < 0.25) estimates early/mid checkpoint.
        let d_moe = SpecCostModel::estimate_drop_layer(12, 4, 0.15, true, 40);
        assert!((4..=16).contains(&d_moe), "MoE drop layer={d_moe}");

        // Charging a dropped 12->4 pass at layer 20/40 attributes to effective width 8, NOT 4!
        let mut cm = SpecCostModel::for_model(256, 8);
        cm.observe_verify_tree_with_drop(12, 4, 0, 0, 20, 40, 42.0);
        assert_eq!(
            cm.verify_obs[4], 0,
            "must NOT charge dropped 12->4 to width 4"
        );
        assert_eq!(cm.verify_obs[8], 1, "must charge blended width 8");
        assert!(
            !cm.has_plain_obs(),
            "dropped multi-lane pass must NEVER pollute V(1)"
        );

        // Even an extreme 4->1 drop at layer 0/40 must NEVER pollute plain decode V(1).
        cm.observe_verify_tree_with_drop(4, 1, 0, 0, 0, 40, 30.0);
        assert!(
            !cm.has_plain_obs(),
            "planned > 1 must never record into verify_obs[1]"
        );
        assert_eq!(cm.verify_obs[2], 1);
    }

    #[test]
    fn v0512_four_arm_guard_decision_and_cheap_tree_zero_draft_dp() {
        let mut guard = DsparkGuard::new();
        // Force calibration plain step after 2 borderline neural steps without V(1).
        for _ in 0..DsparkGuard::CAL_PLAIN_AFTER_OBS {
            guard.observe_neural_step_with_plain_obs(1, 35.0, 30.0, false);
        }
        assert_eq!(
            guard.decide(),
            GuardDecision::CalibratePlain,
            "missing V(1) must force CalibratePlain (Arm 4)"
        );

        // Trigger cooldown after repeated low-yield neural steps.
        let mut g2 = DsparkGuard::new();
        for _ in 0..DsparkGuard::LOW_STREAK_TRIGGER {
            g2.observe_neural_step_with_plain_obs(1, 50.0, 30.0, true);
        }
        assert_eq!(
            g2.decide(),
            GuardDecision::Cooldown,
            "cooldown must return Cooldown so Arm 2 CheapTree stays alive!"
        );

        // Zero-draft CheapTree Sequoia 2D DP selects a multi-token cheap tree that beats V(1).
        let mut cm = SpecCostModel::for_model(0, 0);
        cm.observe_verify(1, 20.0);
        cm.observe_verify(4, 24.0);
        cm.observe_draft(5.0);
        let mut cand = CandidateTree::root_only(10);
        let a = cand.push(0, 11, 0.85).unwrap();
        let b = cand.push(a, 12, 0.72).unwrap();
        cand.push(b, 13, 0.60).unwrap();
        let sel = cm.select_optimal_subtree_2d_with_draft_ms(&cand, 8, 1.0, 0.0);
        assert!(
            sel.len >= 3,
            "zero-draft CheapTree should keep strong chain: len={}",
            sel.len
        );
        assert!(
            cheap_tree_beats_neural(&sel, &cm, &g2),
            "strong 0ms CheapTree should beat plain & low-yield neural EWMA"
        );
    }

    #[test]
    fn v0512_indent_and_skip_anchor_copy_reanchoring() {
        // 1. Indentation-aware copy re-anchoring (`\n    ` -> `\n        `) with continuation remap.
        let tbl = IndentReanchorTable::from_encoder(|s| match s {
            "\n" => Some(10),
            "\n  " => Some(11),
            "\n    " => Some(12),
            "\n      " => Some(13),
            "\n        " => Some(14),
            "\n            " => Some(16),
            _ => None,
        });
        assert!(!tbl.is_empty());

        let mut sam = SuffixAutomaton::new();
        // Original function at 4-space indent (12) and inner 8-space indent (14):
        // `\n    let total = calc(x);\n    if total > 0 {\n        return total;\n    }`
        let orig = [
            12, 100, 101, 102, 103, 104, 12, 200, 101, 201, 202, 14, 300, 101, 104, 12, 301,
        ];
        sam.extend_slice(&orig);

        // User refactored the block to +4 spaces (`12 -> 14`, `14 -> 16`):
        // Current tail ends at `[14, 100, 101, 102]` (`\n        let total =`).
        let tail = [999, 14, 100, 101, 102];
        let mut out = Vec::new();
        // Exact SAM fails on `[14, 100, 101, 102]` with min_match=4 because `14 != 12`!
        assert!(sam
            .try_draft_slice_with_match_len(&tail, 4, 4, 12, &mut out)
            .is_none());
        // Indent-aware re-anchor shifts `14 -> 12` (`ds = -4`), matches `[12, 100, 101, 102]`,
        // and remaps continuation indents `12 -> 14` and `14 -> 16`!
        let hit = tbl.try_reanchor_tail(
            &tail,
            |alt, buf| sam.try_draft_slice_with_match_len(alt, 4, 4, 12, buf),
            &mut out,
        );
        assert!(
            hit.is_some(),
            "indent re-anchor must hit shifted code block"
        );
        assert_eq!(
            out,
            vec![103, 104, 14, 200, 101, 201, 202, 16, 300, 101, 104, 14],
            "continuation indent tokens must remap to the new indentation level!"
        );

        // 2. 1-token skip-anchor edit re-anchoring (substitution, insertion, deletion).
        let mut sam2 = SuffixAutomaton::new();
        let file = [
            50, 51, 52, 500, 53, 54, 55, 56, 57, 58, 59,
            60, // original: 50 51 52 <500> 53 54 -> 55..60
            900, 901, 50, 51, 52, 777, 53, // renamed 500 -> 777, anchor = 54
        ];
        sam2.extend_slice(&file);
        out.clear();
        // Exact min_match=5 misses (only `[53, 54]` matches at right).
        assert!(sam2
            .try_draft_with_match_len(54, 5, 4, 8, &mut out)
            .is_none());
        // 1-token skip-anchor sees left `[50, 51, 52]` + right `[53, 54]` = 5 tokens!
        let re = sam2.try_draft_reanchored(54, 2, 2, 4, 4, 6, &mut out);
        assert!(
            re.is_some_and(|ml| ml >= 5),
            "skip-anchor must recover rename: {re:?}"
        );
        assert_eq!(out, vec![55, 56, 57, 58, 59, 60]);
    }

    #[test]
    fn v0513_1a_step_tree_with_hints_no_cheaptree_hijack() {
        let dir =
            std::env::temp_dir().join(format!("oxe-v0513-1a-cheaptree-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target_path = dir.join("target.gguf");
        let draft_path = dir.join("draft.gguf");
        mini_minicpm5_model(&target_path);
        write_synthetic_dspark(&draft_path);

        let opt = LoadOptions {
            cache_dir: Some(dir.join("cache")),
            progress: false,
            threads: 2,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&target_path, 2, 256, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let cfg = EngineConfig {
            n_ctx: 256,
            logits: true,
            trace: false,
            profile: false,
        };

        let mut eng = Engine::with_options(
            plan,
            ws,
            cfg.clone(),
            EngineOptions {
                verify_lanes: MAX_LANES,
                ..Default::default()
            },
        )
        .unwrap();
        let draft = DsparkModel::load_with_quant(
            &draft_path,
            plan.desc.n_layer,
            plan.desc.n_embd,
            plan.desc.n_vocab,
            256,
            2,
            DsparkQuant::Q8_0,
        )
        .unwrap();
        let mut driver = DsparkDriver::new(&mut eng, draft, 7).unwrap();
        driver.tree_enabled = true;
        driver.sam_enabled = false; // isolate GuardDecision::RunNeural vs Cooldown

        let prompt = [1u32, 3, 5, 7, 9, 11, 13, 15];
        let mut cur = driver.prefill_batched(&eng, &pool, &pool, &prompt, prompt.len());

        // Seed cost model so strong external hints WOULD beat neural under `cheap_tree_beats_neural`.
        driver.cost_model.observe_verify(1, 20.0);
        driver.cost_model.observe_verify(4, 22.0);
        driver.cost_model.observe_draft(15.0);
        let seeded_cost = driver.cost_model.clone();
        let strong_hint = [11u32, 12, 13, 14];
        let mut step_out = Vec::new();

        // 1. During `RunNeural`, `step_tree_with_hints` MUST run neural DSpark (`draft_s > 0`)
        //    and graft hints into Arm 3 instead of hijacking with Arm 2 `CheapTree`!
        assert_eq!(driver.guard.decide(), GuardDecision::RunNeural);
        driver.step_tree_with_hints(&eng, &pool, cur, &[(6, &strong_hint)], &mut step_out);
        assert!(
            driver.stats.draft_s > 0.0,
            "RunNeural must NOT be hijacked by CheapTree (draft_s={})",
            driver.stats.draft_s
        );
        cur = *step_out.last().unwrap();

        // 2. Drive guard into `Cooldown`: weak 1-token hint (`cheap_cand.len == 2 < 3`) must fall
        //    back to `Plain` (`plain_steps` increments) rather than firing uncalibrated CheapTree!
        driver.guard.reset();
        for _ in 0..DsparkGuard::LOW_STREAK_TRIGGER {
            driver
                .guard
                .observe_neural_step_with_plain_obs(1, 50.0, 30.0, true);
        }
        assert!(driver.guard.cooldown_remaining > 0);
        let plain_before = driver.stats.plain_steps;
        let draft_before = driver.stats.draft_s;
        driver.step_tree_with_hints(&eng, &pool, cur, &[(2, &[11u32])], &mut step_out);
        assert_eq!(
            driver.stats.plain_steps,
            plain_before + 1,
            "Cooldown with weak 1-token hint must fall back to Plain"
        );
        assert_eq!(
            driver.stats.draft_s, draft_before,
            "Cooldown must skip neural draft"
        );
        cur = *step_out.last().unwrap();

        // 3. During `Cooldown` with strong multi-token hints clearing `cheap_tree_beats_neural`,
        //    Arm 2 `CheapTree` executes at 0.00 ms neural draft cost!
        assert!(driver.guard.cooldown_remaining > 0);
        // The preceding neural and plain steps recorded real timings. Restore
        // the seeded prices for this decision, preserving guard and KV state.
        driver.cost_model = seeded_cost;
        let plain_before2 = driver.stats.plain_steps;
        let steps_before2 = driver.stats.steps;
        driver.step_tree_with_hints(&eng, &pool, cur, &[(6, &strong_hint)], &mut step_out);
        assert_eq!(
            driver.stats.plain_steps, plain_before2,
            "Cooldown with strong hints clearing cheap_tree_beats_neural should run CheapTree"
        );
        assert_eq!(driver.stats.steps, steps_before2 + 1);
        assert_eq!(driver.stats.draft_s, draft_before);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v0513_1b_indent_reanchor_rejects_single_space_and_non_suffix_shift() {
        // 1. Single space `" "` must NOT be registered as an indent token, while `\n` indents
        //    and `n >= 2` pure-space indents remain registered.
        let tbl = IndentReanchorTable::from_encoder(|s| match s {
            " " => Some(5),
            "  " => Some(6),
            "    " => Some(7),
            "      " => Some(8),
            "\n" => Some(10),
            "\n    " => Some(12),
            "\n        " => Some(14),
            _ => None,
        });
        assert!(
            !tbl.is_indent(5),
            "single space token must be excluded from IndentReanchorTable"
        );
        assert!(tbl.is_indent(6));
        assert!(tbl.is_indent(7));
        assert!(tbl.is_indent(10));
        assert!(tbl.is_indent(12));
        assert!(tbl.is_indent(14));
        assert!(
            tbl.shift_token(6, -1, 0).is_none(),
            "pure-space indent must never shift down to single space"
        );

        // 2. Non-suffix shift must be rejected so `out` is NEVER falsely remapped!
        //    `win` has shifted indent `14` at index 0, followed by 5 unshifted tokens `[200..204]`.
        //    `sam` only contains `[999, 200, 201, 202, 203, 204, 12, 300, 301, 302, 303]`,
        //    so probing `alt` matches `ml = 5` (`[200..204]`), which contains ZERO shifted tokens!
        let mut sam = SuffixAutomaton::new();
        sam.extend_slice(&[999, 200, 201, 202, 203, 204, 12, 300, 301, 302, 303]);
        let tail = [14u32, 200, 201, 202, 203, 204];
        let mut out = Vec::new();
        let false_hit = tbl.try_reanchor_tail(
            &tail,
            |alt, buf| sam.try_draft_slice_with_match_len(alt, 5, 4, 8, buf),
            &mut out,
        );
        assert!(
            false_hit.is_none() && out.is_empty(),
            "match whose suffix contains no shifted indent token must be rejected: hit={false_hit:?} out={out:?}"
        );

        // 3. When the shifted indent token IS inside the matched suffix (`ml = 6`), re-anchor hits!
        let mut sam_ok = SuffixAutomaton::new();
        sam_ok.extend_slice(&[12, 200, 201, 202, 203, 204, 12, 300, 301, 302, 303]);
        let hit = tbl.try_reanchor_tail(
            &tail,
            |alt, buf| sam_ok.try_draft_slice_with_match_len(alt, 5, 4, 8, buf),
            &mut out,
        );
        assert!(hit.is_some(), "valid shifted suffix must re-anchor");
        assert_eq!(out, vec![14, 300, 301, 302, 303]);

        // 4. `ReanchoredSam` draft length caps to 8 until >= 2 observations with rate >= 0.80.
        let mut est = CopySurvivalEstimator::new();
        assert_eq!(est.reanchor_draft_cap(15), 8);
        est.observe(LinearCopySource::ReanchoredSam, 8, 8);
        assert_eq!(est.reanchor_draft_cap(15), 8, "1 obs still capped to 8");
        est.observe(LinearCopySource::ReanchoredSam, 8, 8);
        assert_eq!(
            est.reanchor_draft_cap(15),
            15,
            "2 high-rate obs unlocks full cap"
        );
        for _ in 0..5 {
            est.observe(LinearCopySource::ReanchoredSam, 8, 1);
        }
        assert_eq!(
            est.reanchor_draft_cap(15),
            8,
            "low empirical rate re-engages 8-token cap"
        );
    }

    #[test]
    fn v0513_1c_copy_survival_high_confidence_and_burst31_gate() {
        let mut est = CopySurvivalEstimator::new();
        let mut surv = [0.0f32; MAX_LANES];

        // 1. Exact `LiveSam` / `WorkspaceSam` / `ToolJump` with `match_len >= 8` keeps surv[15] >= 0.78!
        for src in [
            LinearCopySource::LiveSam,
            LinearCopySource::WorkspaceSam,
            LinearCopySource::ToolJump,
        ] {
            let n = est.fill_survivals(src, 8, 15, &mut surv);
            assert_eq!(n, 16);
            assert!(
                surv[15] >= 0.78,
                "{src:?} match_len=8 must keep surv[15] >= 0.78, got {}",
                surv[15]
            );
            assert!(est.is_high_confidence_exact(src, 8));
        }

        // 2. Short `match_len < 8` (cold) and `ReanchoredSam` keep full drop protection.
        assert!(!est.is_high_confidence_exact(LinearCopySource::LiveSam, 5));
        assert!(!est.is_high_confidence_exact(LinearCopySource::ReanchoredSam, 12));
        est.fill_survivals(LinearCopySource::ReanchoredSam, 12, 15, &mut surv);
        assert!(
            surv[15] < 0.25,
            "ReanchoredSam must retain tail drop protection, got {}",
            surv[15]
        );

        // 3. Burst-31 unlock requires ALL 4 gates: exact Live/WorkspaceSam, match_len >= 8,
        //    obs >= 2 && empirical_rate >= 0.90, and avail >= 24.
        assert!(!est.allow_burst31(LinearCopySource::LiveSam, 12, 31));
        est.observe(LinearCopySource::LiveSam, 15, 15);
        assert!(!est.allow_burst31(LinearCopySource::LiveSam, 12, 31));
        est.observe(LinearCopySource::LiveSam, 15, 15);
        assert!(est.empirical_rate(LinearCopySource::LiveSam) >= 0.99);
        assert!(est.allow_burst31(LinearCopySource::LiveSam, 8, 24));
        assert!(est.allow_burst31(LinearCopySource::LiveSam, 12, 31));
        assert!(!est.allow_burst31(LinearCopySource::LiveSam, 7, 31));
        assert!(!est.allow_burst31(LinearCopySource::LiveSam, 12, 23));
        assert!(!est.allow_burst31(LinearCopySource::ReanchoredSam, 12, 31));
        assert!(!est.allow_burst31(LinearCopySource::ToolJump, 12, 31));

        // Burst-31 survivals stay well above Mid-Verify (< 0.25) and Two-Wave Head (<= 0.35) all the way to lane 31!
        let n32 = est.fill_survivals(LinearCopySource::LiveSam, 12, 31, &mut surv);
        assert_eq!(n32, 32);
        assert!(surv[15] >= 0.78, "surv[15]={}", surv[15]);
        assert!(surv[31] > 0.55, "surv[31]={}", surv[31]);
    }

    #[test]
    fn v0513_1d_estimate_drop_layer_two_wave_head_and_burst31_no_pollute() {
        // Two-Wave Conditional `Head` skips Wave B at `active = 8` with `surv <= 0.35`:
        // MUST NOT be misclassified as a Layer-12 MoE drop (`>= 3/4 * tot = 30`).
        let d_tw = SpecCostModel::estimate_drop_layer(12, 8, 0.20, true, 40);
        assert!(
            d_tw >= 30,
            "MoE active=8 Two-Wave Head skip must charge >= 3/4*tot (30), got {d_tw}"
        );
        let d_tw16 = SpecCostModel::estimate_drop_layer(16, 8, 0.15, true, 40);
        assert!(
            d_tw16 >= 30,
            "MoE 16->8 Two-Wave Head skip must charge >= 3/4*tot (30), got {d_tw16}"
        );
        // True early MoE drop (`active < 8`, `surv < 0.25`) still maps to early/mid layer.
        let d_early = SpecCostModel::estimate_drop_layer(12, 4, 0.15, true, 40);
        assert!(
            (4..=16).contains(&d_early),
            "true early MoE drop active=4 expected in 4..=16, got {d_early}"
        );

        // Burst-31 verify (`planned_lanes = 32 > SPEC_TREE_MAX_VERIFY`) must NOT pollute verify_obs[16]!
        let mut cm = SpecCostModel::for_model(256, 8);
        cm.observe_verify_tree_with_drop(32, 32, 0, 0, 40, 40, 120.0);
        assert_eq!(
            cm.verify_obs[SPEC_TREE_MAX_VERIFY], 0,
            "Burst-31 latency must NOT be attributed to width 16"
        );
    }

    #[test]
    fn v0515_ecospec_online_unique_expert_calibration_and_expert_byte_tree_pricing() {
        // Qwen4-35B-A3B geometry: 256 routed experts, top-8 per token, ~1.85 MiB/expert.
        let expert_bytes = 1_940_000usize;
        let mut copy_cost = SpecCostModel::for_model(256, 8);
        copy_cost.set_expert_bytes(expert_bytes);
        let mut prose_cost = SpecCostModel::for_model(256, 8);
        prose_cost.set_expert_bytes(expert_bytes);
        for _ in 0..8 {
            copy_cost.observe_draft(2.5);
            prose_cost.observe_draft(2.5);
        }

        // Before online unique-expert observations, calibrated union matches static i.i.d. union.
        let iid_u8 = copy_cost.expected_expert_union(8.0);
        assert!((copy_cost.calibrated_expert_union(8, 0) - iid_u8).abs() < 1e-9);
        assert!(
            !copy_cost.should_chain_second_block_ecospec(16, 0.80, 6.8, 8, 2.5),
            "uncalibrated MoE model must NOT auto-chain Block 2 before observing expert overlap"
        );

        // Regime A: High-overlap copy/syntax chain (~31 unique experts/layer at T=8 vs 57.4 i.i.d.).
        for _ in 0..10 {
            copy_cost.observe_unique_experts(8, 0, 31.0);
            copy_cost.observe_unique_experts(8, 2, 27.0);
        }
        // Regime B: Novel-token prose (~61 unique experts/layer at T=8 vs 57.4 i.i.d., branches ~60).
        for _ in 0..10 {
            prose_cost.observe_unique_experts(8, 0, 61.0);
            prose_cost.observe_unique_experts(8, 2, 60.0);
        }

        assert!(
            copy_cost.chain_novel_ratio() < 0.60,
            "copy/syntax chain must calibrate low novel ratio, got {}",
            copy_cost.chain_novel_ratio()
        );
        assert!(
            prose_cost.chain_novel_ratio() > 1.0,
            "novel prose must calibrate high novel ratio, got {}",
            prose_cost.chain_novel_ratio()
        );
        assert!(
            copy_cost.expected_expert_dram_bytes(12, 0)
                < 0.65 * prose_cost.expected_expert_dram_bytes(12, 0),
            "high-overlap chain must price T=12 at much lower expert DRAM bytes"
        );
        assert!(
            copy_cost.expert_overlap_ratio(8, 0) > prose_cost.expert_overlap_ratio(8, 0) + 0.30,
            "copy/syntax overlap ratio ({}) must exceed prose ({})",
            copy_cost.expert_overlap_ratio(8, 0),
            prose_cost.expert_overlap_ratio(8, 0)
        );

        // Conditional 2-block chaining (`T = 9..12`):
        // - High-overlap copy chain with S_7 = 0.78 >= 0.65 -> UNLOCKED!
        assert!(
            copy_cost.should_chain_second_block_ecospec(16, 0.78, 6.8, 8, 2.5),
            "high-overlap copy chain with S_7=0.78 must unlock EcoSpec 2-block chaining"
        );
        // - High-overlap copy chain with S_7 = 0.60 < 0.65 -> BLOCKED!
        assert!(
            !copy_cost.should_chain_second_block_ecospec(16, 0.60, 5.8, 8, 2.5),
            "S_7 < 0.65 must NOT unlock EcoSpec 2-block chaining"
        );
        // - Novel-token prose even with S_7 = 0.80 -> BLOCKED by observed low expert overlap!
        assert!(
            !prose_cost.should_chain_second_block_ecospec(16, 0.80, 6.8, 8, 2.5),
            "novel-token prose with low expert overlap must NOT unlock EcoSpec 2-block chaining"
        );

        // Tree selection comparison against naive uniform-width pricing (c_exp = 0 linear cost):
        // Build a prose candidate tree with strong 4-token prefix (p=0.80/step) + weak tail (p=0.45)
        // + low-probability sibling branches (p=0.16..0.18).
        let mut cand = CandidateTree::root_only(10);
        let mut par = 0usize;
        let mut surv = 1.0f32;
        for (i, &p) in [0.82f32, 0.80, 0.78, 0.55, 0.45, 0.42, 0.40]
            .iter()
            .enumerate()
        {
            surv *= p;
            par = cand.push(par, 100 + i as u32, surv).unwrap();
        }
        // Add 4 sibling branches that cost many novel experts in prose.
        let _ = cand.push(0, 200, 0.16);
        let _ = cand.push(1, 201, 0.15);
        let _ = cand.push(2, 202, 0.14);
        let _ = cand.push(3, 203, 0.12);

        // Uniform width pricing (ignores MoE novel expert DRAM bytes: dense/linear slope only).
        let mut uniform_cost = SpecCostModel::for_dense(40, 2048, 8192);
        uniform_cost.observe_draft(2.5);
        // Give uniform cost the same V(1) ≈ 17.5 ms and flat per-token slope 1.8 ms/tok.
        uniform_cost.observe_verify(1, 17.5);
        uniform_cost.observe_verify(8, 17.5 + 7.0 * 1.8);

        let sel_uniform = uniform_cost.select_optimal_subtree_2d(&cand, 12, 1.0, 0.0);
        let sel_ecospec = prose_cost.select_optimal_subtree_2d(&cand, 12, 1.0, 0.0);

        // Under true prose MoE verify latency (`prose_cost.concave_verify_ms`), EcoSpec selects a
        // strictly higher tok/ms tree than uniform width pricing by pruning expensive novel-expert
        // tail/sibling nodes!
        let true_tps_uniform = sel_uniform.expected_tokens
            / (2.5 + prose_cost.concave_verify_ms(sel_uniform.len, sel_uniform.n_siblings));
        let true_tps_ecospec = sel_ecospec.expected_tokens
            / (2.5 + prose_cost.concave_verify_ms(sel_ecospec.len, sel_ecospec.n_siblings));
        assert!(
            sel_ecospec.len < sel_uniform.len,
            "EcoSpec prose pruner must pick a tighter tree ({}) than uniform width pricing ({})",
            sel_ecospec.len,
            sel_uniform.len
        );
        assert!(
            true_tps_ecospec > true_tps_uniform,
            "EcoSpec tree ({:.4} tok/ms, len={}) must beat uniform pricing ({:.4} tok/ms, len={}) under true expert-byte cost",
            true_tps_ecospec,
            sel_ecospec.len,
            true_tps_uniform,
            sel_uniform.len
        );

        // Conversely, on a high-overlap 12-token copy chain (Block 1 + Block 2), calibrated
        // `copy_cost` unlocks T=9..12 with higher tok/ms than static i.i.d. `SpecCostModel`!
        let mut chain12 = CandidateTree::root_only(10);
        let mut p = 0usize;
        let mut s = 1.0f32;
        for i in 0..7 {
            s *= 0.965;
            p = chain12.push(p, 300 + i as u32, s).unwrap();
        }
        let b2_toks = [400u32, 401, 402, 403];
        let b2_survs = [0.965f32, 0.965 * 0.965, 0.965f32.powi(3), 0.965f32.powi(4)];
        assert_eq!(chain12.chain_linear_block2(p, &b2_toks, &b2_survs), 4);
        let sel_copy = copy_cost.select_optimal_subtree_2d(&chain12, 12, 1.0, 2.5);
        let sel_prose = prose_cost.select_optimal_subtree_2d(&chain12, 12, 1.0, 2.5);
        assert!(
            sel_copy.len >= 9 && sel_copy.len <= 12,
            "high-overlap copy chain must select T in 9..=12, got {}",
            sel_copy.len
        );
        assert!(
            sel_prose.len <= 8,
            "high-dispersion prose must stay <= 8 nodes, got {}",
            sel_prose.len
        );
    }

    #[test]
    fn v0515_t4_npu_flat_tile_tree_dp_and_mode_isolation() {
        // Nanbeige4.3-3B dense geometry: 44L x 3072 x 10752.
        let cpu_cm = SpecCostModel::for_dense(44, 3072, 10_752);
        let mut npu_cm = SpecCostModel::for_dense_npu_verify(44, 3072, 10_752);

        // Moderate-confidence 15-node chain (Block 1 depth 7 + Block 2 depth 7):
        // Under steep linear CPU verify cost (V(1)=68.9ms, V(15)=305.5ms), CPU Tree-DP stops early
        // (T < 6) so HMX (min_t=6) would NEVER fire without piecewise HMX flat-tile pricing!
        let mut cand = CandidateTree::root_only(10);
        let mut p = 0usize;
        let mut s = 1.0f32;
        for i in 0..7 {
            s *= 0.87;
            p = cand.push(p, 100 + i as u32, s).unwrap();
        }
        let b2_toks = [200u32, 201, 202, 203, 204, 205, 206];
        let b2_survs = [
            0.87f32,
            0.87f32.powi(2),
            0.87f32.powi(3),
            0.87f32.powi(4),
            0.87f32.powi(5),
            0.87f32.powi(6),
            0.87f32.powi(7),
        ];
        assert_eq!(cand.chain_linear_block2(p, &b2_toks, &b2_survs), 7);

        let sel_cpu = cpu_cm.select_optimal_subtree_2d(&cand, 16, 1.0, 11.0);
        let sel_npu =
            cpu_cm.select_optimal_subtree_2d_with_npu(&cand, 16, 1.0, 11.0, Some((&npu_cm, 6)));
        assert!(
            sel_npu.len >= 6,
            "piecewise HMX Tree-DP must jump into the flat HMX tile regime (T >= 6), got {}",
            sel_npu.len
        );
        assert!(
            sel_npu.len > sel_cpu.len,
            "flat-tile HMX Tree-DP (len={}) must select wider tree than linear CPU model (len={})",
            sel_npu.len,
            sel_cpu.len
        );
        // Flat-tile HMX pricing unlocks 2-block chaining on Nanbeige :fast at S_7 >= 0.35.
        assert!(npu_cm.should_chain_second_block_cost(true, false, false, 16, 0.40, 4.5, 8, true));

        // Observing fast HMX timings on `npu_cm` never mutates `:strict` CPU `cpu_cm`.
        let cpu_v8_before = cpu_cm.predict_verify_ms(8);
        npu_cm.observe_verify_tree_with_drop(15, 15, 0, 0, 44, 44, 82.0);
        assert_eq!(cpu_cm.predict_verify_ms(8), cpu_v8_before);
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn v0517_split_loop_strict_causal_prefix_selection() {
        let ratio = 3.0f32;
        // 1. Low-survival prose chain (n=8): must split at causal prefix m in 3..=5.
        let prose8 = [1.0f32, 0.70, 0.45, 0.25, 0.14, 0.08, 0.04, 0.02];
        let m_prose =
            choose_split_loop_wave_a(8, None, &prose8, NanbeigeSplitVerifyMode::Auto, ratio);
        assert!(
            matches!(m_prose, Some(m) if (3..=5).contains(&m)),
            "expected prose8 causal prefix in 3..=5, got {m_prose:?}"
        );
        assert_eq!(
            choose_split_loop_wave_a(8, None, &prose8, NanbeigeSplitVerifyMode::Off, ratio),
            None,
            "Off mode must never split"
        );

        // 2. High-survival copy edit (n=12): must stay single-wave (None) in Auto mode!
        let copy12 = [
            1.0f32, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76, 0.72, 0.68, 0.64, 0.60, 0.56,
        ];
        assert_eq!(
            choose_split_loop_wave_a(12, None, &copy12, NanbeigeSplitVerifyMode::Auto, ratio),
            None,
            "high-survival copy edit must stay single-wave in Auto mode"
        );
        // Forced On mode still splits deterministically for A/B testing.
        assert!(
            choose_split_loop_wave_a(12, None, &copy12, NanbeigeSplitVerifyMode::On, ratio)
                .is_some(),
            "On mode must force split when n >= 4"
        );

        // 3. Branching tree (n=8): Wave-B dead-sibling pruning makes expected_rem strictly smaller
        //    than p_enter * (n - m), and Auto mode picks a valid topological prefix closed under parents!
        let tree_pars = [-1i32, 0, 0, 1, 1, 2, 3, 3];
        let tree_surv = [1.0f32, 0.55, 0.25, 0.35, 0.10, 0.12, 0.15, 0.06];
        let (p_enter, exp_rem) = split_loop_wave_b_stats(8, Some(&tree_pars), &tree_surv, 4);
        // Crossing edges out of 0..4 into 4..8 are 4(0.10, sz=1), 5(0.12, sz=1), 6(0.15, sz=1), 7(0.06, sz=1).
        assert!((p_enter - 0.43).abs() < 1e-5, "p_enter={p_enter}");
        assert!((exp_rem - 0.43).abs() < 1e-5, "exp_rem={exp_rem}");
        let m_tree = choose_split_loop_wave_a(
            8,
            Some(&tree_pars),
            &tree_surv,
            NanbeigeSplitVerifyMode::Auto,
            ratio,
        );
        assert!(
            matches!(m_tree, Some(m) if (3..=6).contains(&m)),
            "expected branching tree causal prefix in 3..=6, got {m_tree:?}"
        );
        // Every node in 0..m has parent < m (causal closure invariant).
        let m_val = m_tree.unwrap();
        for ln in 1..m_val {
            assert!(
                tree_pars[ln] >= 0 && (tree_pars[ln] as usize) < m_val,
                "prefix 0..{m_val} violated causal parent closure at ln={ln}"
            );
        }
    }

    #[test]
    fn v0517_dflash2_nanbeige_split_loop_strict_greedy_and_leviathan_parity() {
        let dir = std::env::temp_dir().join(format!(
            "oxe-v0517-dflash2-split-loop-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target_path = dir.join("split_loop_target.gguf");
        let draft_path = dir.join("split_loop_draft.gguf");
        write_synthetic_nanbeige_target(&target_path);
        write_synthetic_nanbeige_dflash2(&draft_path);

        let opt = LoadOptions {
            cache_dir: Some(dir.join("cache")),
            progress: false,
            threads: 2,
            ..LoadOptions::default()
        };
        let loaded = crate::load::open(&target_path, 2, 256, &opt).unwrap();
        let (plan, ws) = (&loaded.plan, &loaded.ws);
        let pool = Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let cfg = EngineConfig {
            n_ctx: 256,
            logits: true,
            trace: false,
            profile: false,
        };
        let prompt: Vec<u32> = vec![1, 5, 9, 13, 17, 5, 9, 13, 21, 25];
        let n_gen = 28usize;

        let make_driver = |mode: NanbeigeSplitVerifyMode, tree_mode: bool| {
            let mut eng = Engine::with_options(
                plan,
                ws,
                cfg.clone(),
                EngineOptions {
                    verify_lanes: MAX_LANES,
                    ..Default::default()
                },
            )
            .unwrap();
            eng.set_nanbeige_split_verify(mode);
            let dmodel = DFlash2Model::load_with_ctx(
                &draft_path,
                &target_path,
                plan.desc.n_layer,
                plan.desc.n_embd,
                plan.desc.n_vocab,
                Some(256),
                2,
                true,
                |tok, out| embed_token_from_weights(plan, ws, tok, out),
            )
            .unwrap();
            let mut drv = DFlash2Driver::new(&mut eng, dmodel, 7).unwrap();
            drv.tree_enabled = tree_mode;
            drv.sam_enabled = true;
            // Warm cost_model so Tree-DP drafts n >= 5 immediately instead of calibrating plain.
            drv.cost_model.observe_verify(1, 52.0);
            (eng, drv)
        };

        // ---- Part 1: T = 0 greedy 0-ULP parity (tree & linear, Off vs On vs Plain) ----
        let plain_eng = Engine::new(plan, ws, cfg.clone()).unwrap();
        let mut plain_toks = Vec::with_capacity(n_gen);
        let mut plain_logits = Vec::with_capacity(n_gen);
        let mut next = plain_eng.prefill(&pool, &prompt, 10).unwrap();
        plain_toks.push(next);
        plain_logits.push(plain_eng.logits().to_vec());
        while plain_toks.len() < n_gen {
            next = plain_eng.step(&pool, next);
            plain_toks.push(next);
            plain_logits.push(plain_eng.logits().to_vec());
        }

        for tree_mode in [true, false] {
            let (eng_off, mut drv_off) = make_driver(NanbeigeSplitVerifyMode::Off, tree_mode);
            let (eng_on, mut drv_on) = make_driver(NanbeigeSplitVerifyMode::On, tree_mode);

            let run_greedy = |eng: &Engine, drv: &mut DFlash2Driver| {
                let mut toks = Vec::with_capacity(n_gen);
                let mut lgs = Vec::with_capacity(n_gen);
                let mut cur = drv.prefill_batched(eng, &pool, &pool, &prompt, 10);
                toks.push(cur);
                lgs.push(eng.logits().to_vec());
                let mut step_out = Vec::new();
                while toks.len() < n_gen {
                    drv.step(eng, &pool, cur, &mut step_out);
                    let path = drv.last_path();
                    assert_eq!(path.len(), step_out.len());
                    for (i, &ln) in path.iter().enumerate() {
                        if toks.len() < n_gen {
                            toks.push(step_out[i]);
                            lgs.push(eng.logits_lane(ln).to_vec());
                        }
                    }
                    cur = *step_out.last().unwrap();
                }
                (toks, lgs)
            };

            let (toks_off, lgs_off) = run_greedy(&eng_off, &mut drv_off);
            let (toks_on, lgs_on) = run_greedy(&eng_on, &mut drv_on);
            assert_eq!(toks_off, plain_toks, "Off parity mismatch tree={tree_mode}");
            assert_eq!(toks_on, plain_toks, "On parity mismatch tree={tree_mode}");
            for i in 0..n_gen {
                assert_eq!(
                    lgs_on[i].len(),
                    plain_logits[i].len(),
                    "logits len mismatch step {i}"
                );
                assert!(
                    lgs_on[i]
                        .iter()
                        .zip(&plain_logits[i])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "0-ULP greedy logits mismatch vs Plain at step {i} (tree={tree_mode})"
                );
                assert!(
                    lgs_on[i]
                        .iter()
                        .zip(&lgs_off[i])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "0-ULP greedy logits mismatch vs Off at step {i} (tree={tree_mode})"
                );
            }
            assert_eq!(drv_off.stats.split_loop_steps, 0);
            assert!(
                drv_on.stats.split_loop_steps > 0,
                "expected split-loop strict verify to execute (tree={tree_mode})"
            );
            assert!(
                drv_on.stats.split_loop_early_exits > 0
                    && drv_on.stats.split_loop_lanes_skipped > 0,
                "expected Wave-A early exits & skipped lanes (tree={tree_mode}): {:?}",
                drv_on.stats
            );
        }

        // ---- Part 2: Direct Wave-A early-exit AND Wave-B continuation skip accounting ----
        {
            let (eng, mut drv) = make_driver(NanbeigeSplitVerifyMode::On, true);
            let first = drv.prefill_batched(&eng, &pool, &pool, &prompt, 10);
            assert_eq!(first, plain_toks[0]);

            // 2a. Branching tree where Wave A rejects inside 0..4 -> early exit skips 4 lanes!
            let pars = [-1i32, 0, 0, 1, 2, 3, 3, 6];
            let miss_toks = [
                plain_toks[0],
                (plain_toks[1] + 1) % 64,
                (plain_toks[1] + 2) % 64,
                7,
                8,
                9,
                10,
                11,
            ];
            let mut path = [0usize; MAX_LANES];
            let mut orig_path = [0usize; MAX_LANES];
            let mut out = Vec::new();
            let (cm1, act1, _, wave_b1) = drv.verify_split_loop_strict(
                &eng,
                &pool,
                None,
                &miss_toks,
                Some(&pars),
                4,
                &mut path,
                &mut orig_path,
                &mut out,
            );
            assert!(!wave_b1, "Wave B must be skipped on Wave-A rejection");
            assert_eq!(cm1, 1);
            assert_eq!(act1, 4);
            assert_eq!(out, vec![plain_toks[1]]);
            assert_eq!(drv.stats.split_loop_early_exits, 1);
            assert_eq!(drv.stats.split_loop_lanes_skipped, 4);

            // 2b. Next step: branching tree accepting `0 -> 1 -> 3 -> 6 -> 7` across Wave A into
            //     Wave B (`sub = [6, 7]`), pruning dead Wave-B siblings `4, 5` (skipping 2 lanes)!
            let hit_toks = [
                plain_toks[1],
                plain_toks[2],
                (plain_toks[2] + 1) % 64,
                plain_toks[3],
                42,
                (plain_toks[4] + 1) % 64,
                plain_toks[4],
                plain_toks[5],
            ];
            out.clear();
            let (cm2, act2, _, wave_b2) = drv.verify_split_loop_strict(
                &eng,
                &pool,
                None,
                &hit_toks,
                Some(&pars),
                4,
                &mut path,
                &mut orig_path,
                &mut out,
            );
            assert!(wave_b2, "Wave B must execute when Wave A accepts child v=6");
            assert_eq!(cm2, 5);
            assert_eq!(act2, 6); // 4 Wave A + 2 surviving Wave B (lanes 4, 5 pruned!)
            assert_eq!(orig_path[..5], [0, 1, 3, 6, 7]);
            assert_eq!(path[..5], [0, 1, 3, 4, 5]);
            assert_eq!(out, plain_toks[2..7].to_vec());
            assert_eq!(drv.stats.split_loop_wave_b_runs, 1);
            assert_eq!(drv.stats.split_loop_lanes_skipped, 4 + 2);
            for (i, &ln) in path[..5].iter().enumerate() {
                assert!(
                    eng.logits_lane(ln)
                        .iter()
                        .zip(&plain_logits[2 + i])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "Wave A+B tree logits mismatch at committed step {i} (ln={ln})"
                );
            }
        }

        // ---- Part 3: Seeded T > 0 Leviathan rejection sampling + rewind 0-ULP parity ----
        // Mirrors `crates/server/src/generate.rs::leviathan_verify_batch` + `DFlash2Driver::rewind`!
        let next_u01 = |state: &mut u64| -> f32 {
            *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            ((z >> 40) as f32) * (1.0 / 16_777_216.0)
        };
        let run_leviathan = |mode: NanbeigeSplitVerifyMode, horizon: bool| {
            let (eng, mut drv) = make_driver(mode, true);
            drv.horizon = horizon;
            drv.episodic.set_enabled(horizon);
            // Keep the proposal tree independent of measured draft latency.
            drv.fixed_draft_ms = Some(drv.cost_model.draft_ms);
            let mut rng = 0x5170_2026_u64;
            let temp = 0.8f32;
            let _ = drv.prefill_batched(&eng, &pool, &pool, &prompt, 10);
            let first_probs = softmax_probs(eng.logits(), temp);
            let mut cur = sample_softmax(eng.logits(), temp, next_u01(&mut rng));
            let mut toks = vec![cur];
            let mut lgs = vec![eng.logits().to_vec()];
            let _ = first_probs;
            let mut step_out = Vec::new();
            while toks.len() < 20 {
                // Pin cost_model timings so CI wall-clock jitter cannot alter draft tree
                // shape between Off and On in this RNG-coupled Leviathan parity check.
                drv.guard.reset();
                drv.cost_model = SpecCostModel::for_desc(&eng.plan.desc);
                drv.cost_model.observe_verify(1, 52.0);
                drv.step(&eng, &pool, cur, &mut step_out);
                let path = drv.last_path().to_vec();
                let mut accepted_in_step = 0usize;
                let mut rejected = false;
                for i in 0..path.len() {
                    let row = eng.logits_lane(path[i]);
                    let probs = softmax_probs(row, temp);
                    if i + 1 < path.len() {
                        let d_tok = step_out[i];
                        let p_d = probs[d_tok as usize];
                        if next_u01(&mut rng) < p_d {
                            toks.push(d_tok);
                            lgs.push(row.to_vec());
                            accepted_in_step += 1;
                            if toks.len() >= 20 {
                                drv.rewind(&eng, accepted_in_step);
                                rejected = true;
                                break;
                            }
                        } else {
                            let res_tok =
                                sample_residual(&probs, d_tok as usize, next_u01(&mut rng));
                            toks.push(res_tok);
                            lgs.push(row.to_vec());
                            drv.rewind(&eng, accepted_in_step + 1);
                            cur = res_tok;
                            rejected = true;
                            break;
                        }
                    } else {
                        let bonus = sample_softmax(row, temp, next_u01(&mut rng));
                        toks.push(bonus);
                        lgs.push(row.to_vec());
                        cur = bonus;
                    }
                }
                if !rejected && toks.len() < 20 {
                    // Bonus token already set `cur`.
                }
            }
            (toks, lgs, rng, eng.pos(), drv.stats.split_loop_steps)
        };

        // Split verification may skip a sibling whose prediction the single
        // wave sees. That must not change future proposals or RNG consumption.
        for horizon in [false, true] {
            let (lt_off, ll_off, rng_off, pos_off, steps_off) =
                run_leviathan(NanbeigeSplitVerifyMode::Off, horizon);
            let (lt_on, ll_on, rng_on, pos_on, steps_on) =
                run_leviathan(NanbeigeSplitVerifyMode::On, horizon);
            assert_eq!(lt_on, lt_off, "Leviathan T>0 sampled tokens diverged!");
            assert_eq!(
                rng_on, rng_off,
                "Leviathan T>0 RNG draw order/state diverged!"
            );
            assert_eq!(pos_on, pos_off, "Leviathan T>0 final engine pos diverged!");
            assert_eq!(steps_off, 0);
            assert!(
                steps_on > 0,
                "expected split-loop verify during Leviathan T>0"
            );
            for i in 0..lt_on.len() {
                assert!(
                    ll_on[i]
                        .iter()
                        .zip(&ll_off[i])
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "Leviathan T>0 0-ULP logits mismatch at step {i}"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dspark_episodic_strict_0ulp_parity_and_rewind() {
        let dir = std::env::temp_dir().join(format!("oxe-episodic-parity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target_path = dir.join("minicpm5_ep.gguf");
        let draft_path = dir.join("dspark_ep.gguf");
        mini_minicpm5_model(&target_path);
        write_synthetic_dspark(&draft_path);

        let g = gguf::Gguf::open(&target_path).unwrap();
        let desc = crate::desc::ModelDesc::from_header(&g.header).unwrap();
        let plan = crate::plan::Plan::build(&g.header, &desc, 2, 128).unwrap();
        let ws = crate::weights::WeightStore::load(
            g,
            &plan,
            &LoadOptions {
                backing: crate::weights::Backing::Anon,
                verify: crate::weights::Verify::None,
                threads: 2,
                cache_dir: None,
                progress: false,
                thp_collapse: false,
                mlock: false,
                sha_from_env: false,
                fault_in: None,
                cancel: None,
            },
        )
        .unwrap();
        let pool = Pool::new(&[0, 1], std::time::Duration::from_micros(50)).unwrap();
        let prompt = [3u32, 7, 11, 15, 19, 23, 27, 31];
        let n_gen = 24usize;

        // 1. Plain baseline reference
        let eng_plain = Engine::with_options(
            &plan,
            &ws,
            EngineConfig {
                n_ctx: 128,
                logits: true,
                trace: false,
                profile: false,
            },
            EngineOptions::default(),
        )
        .unwrap();
        let mut plain_toks = Vec::with_capacity(n_gen);
        let mut plain_logits = Vec::with_capacity(n_gen);
        let first = eng_plain.prefill(&pool, &prompt, 8).unwrap();
        plain_toks.push(first);
        plain_logits.push(eng_plain.logits().to_vec());
        let mut cur = first;
        while plain_toks.len() < n_gen {
            cur = eng_plain.step(&pool, cur);
            plain_toks.push(cur);
            plain_logits.push(eng_plain.logits().to_vec());
        }

        // 2. Run DsparkDriver with episodic OFF vs ON and assert 0-ULP bit-exact parity!
        let run_driver = |ep_on: bool, adaptive: bool, tree: bool| {
            let mut eng = Engine::with_options(
                &plan,
                &ws,
                EngineConfig {
                    n_ctx: 128,
                    logits: true,
                    trace: false,
                    profile: false,
                },
                EngineOptions {
                    verify_lanes: 16,
                    ..Default::default()
                },
            )
            .unwrap();
            let dmodel =
                DsparkModel::load(&draft_path, desc.n_layer, desc.n_embd, desc.n_vocab, 128, 2)
                    .unwrap();
            let mut drv = DsparkDriver::new(&mut eng, dmodel, 6).unwrap();
            drv.sam_enabled = false;
            drv.tree_enabled = tree;
            drv.horizon = adaptive;
            drv.spec_tree = horizon::TreeMode::Auto;
            drv.episodic.set_enabled(ep_on);

            let mut toks = Vec::with_capacity(n_gen);
            let mut lgs = Vec::with_capacity(n_gen);
            let g0 = drv.prefill_batched(&eng, &pool, &pool, &prompt, 8);
            toks.push(g0);
            lgs.push(eng.logits().to_vec());
            let mut cur_tok = g0;
            let mut out = Vec::new();
            while toks.len() < n_gen {
                drv.step(&eng, &pool, cur_tok, &mut out);
                let path = drv.last_path().to_vec();
                assert_eq!(out.len(), path.len());
                let take = out.len().min(n_gen - toks.len());
                for i in 0..take {
                    toks.push(out[i]);
                    lgs.push(eng.logits_lane(path[i]).to_vec());
                }
                if take < out.len() {
                    drv.rewind(&eng, take);
                    break;
                }
                cur_tok = *out.last().unwrap();
            }
            let counters = (
                drv.stats.steps,
                drv.stats.drafted,
                drv.stats.accepted,
                drv.stats.plain_steps,
            );
            eprintln!(
                "dspark ep={ep_on} horizon={adaptive} (steps,drafted,accepted,plain) {counters:?}"
            );
            let es = drv.episodic.stats();
            // Verify reset() clears episodic memory cleanly.
            drv.reset();
            let (_, n_after) = drv
                .episodic
                .lookup_candidates(Some(3), Some(7), 11, None, false);
            assert_eq!(n_after, 0, "reset() must wipe episodic fast-weights");
            (
                toks,
                lgs,
                es.committed_recorded + es.rejections_recorded,
                es.lookups,
                counters,
            )
        };

        let (t_off, l_off, rec_off, lk_off, _) = run_driver(false, false, true);
        let (t_on, l_on, rec_on, lk_on, _) = run_driver(true, false, true);
        let (tokens, rows, _, _, counts) = run_driver(true, true, true);
        assert_eq!(counts, run_driver(true, true, true).4);
        let (linear, logits, _, _, stats) = run_driver(true, true, false);
        assert_eq!(stats, run_driver(true, true, false).4);
        assert_eq!(linear, plain_toks);
        assert!(logits
            .iter()
            .flatten()
            .map(|x| x.to_bits())
            .eq(plain_logits.iter().flatten().map(|x| x.to_bits())));
        assert_eq!(tokens, plain_toks);
        for (row, reference) in rows.iter().zip(&plain_logits) {
            assert!(row
                .iter()
                .map(|v| v.to_bits())
                .eq(reference.iter().map(|v| v.to_bits())));
        }

        assert_eq!(
            t_off, plain_toks,
            "DSpark episodic=off diverged from Plain!"
        );
        assert_eq!(t_on, plain_toks, "DSpark episodic=on diverged from Plain!");
        assert_eq!(rec_off, 0);
        assert_eq!(lk_off, 0);
        assert!(
            rec_on > 0,
            "expected episodic memory to record verified transitions"
        );
        assert!(
            lk_on > 0,
            "expected episodic memory to be queried during drafting"
        );
        for i in 0..n_gen {
            assert!(
                l_off[i]
                    .iter()
                    .zip(&plain_logits[i])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "episodic=off logits not bit-exact at step {i}"
            );
            assert!(
                l_on[i]
                    .iter()
                    .zip(&plain_logits[i])
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "episodic=on logits not bit-exact at step {i}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
