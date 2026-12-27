//! M3.2: batched prefill, bit-identical to llama.cpp's own batched prefill (native-layout build,
//! KleidiAI off, repack on, FA off, f16 KV) with the same ubatch size.
//!
//! A prompt is processed in ubatches of `ubatch` tokens (production: 256). Per ubatch every op
//! mirrors what llama.cpp's graph computes for `n_tokens = N` (see archived docs/lab-notes/M3-PREFILL.md):
//!
//! - Dense projections (repack `forward_mul_mat`): the activation rows are quantised as
//!   4-row interleaved groups (`ggml_quantize_mat_t`) for the first N - N%4 rows, which go
//!   through the i8mm GEMM (`gemm<>`); the remaining rows are quantised with `from_float` and go
//!   through the GEMV. F32 weights use `ggml_vec_dot_f32` per element: ggml-cpu.c undefines
//!   GGML_USE_LLAMAFILE when i8mm is enabled, so llama.cpp never takes the tinyBLAS path here.
//! - Routed experts (repack `forward_mul_mat_id`): every row is quantised with `from_float`;
//!   per expert, the routed rows (token-major, then slot) go 4 at a time through the MUL_MAT_ID
//!   gemm (`gemm_mmid`, bitwise equal to the GEMV for every type used); llama.cpp sends the
//!   remaining cnt % 4 rows through the GEMV, oxe pads them into one more tile (same bits).
//! - Delta-net layers: causal conv and the fused gated delta rule run token by token (the fused
//!   `GDN_CH` op of llama.cpp is the same sequential recurrence as decode).
//! - Attention (FA off): K^T Q and V^T P are `ggml_vec_dot_f16` per element (no llamafile, see
//!   above), so each (token, head) is the decode computation over the ubatch's 256-padded n_kv
//!   with that token's causal mask.
//! - Last layer of the last ubatch: only the output row goes through the residual, the FFN and
//!   the head (llama.cpp's `crop_before_nextn` with logits for the last token only), so that
//!   row's FFN is the decode (N = 1) computation.
//!
//! Work split: one `run_job` per ubatch; each step is split over the team (statically by rows /
//! channels, dynamically by weight-column units and experts) and ends with a barrier. No
//! output element depends on how the work is split, so the result is thread-count invariant.

use super::kv8::{self, Kv8Scratch, KvType};
use super::pfattn;
use super::*;
#[cfg(feature = "npu-prefill")]
use crate::npu_prefill::WaveLaunch;
use crate::plan::{Ffn, Tid};
use kernels_sys::{
    gemm_mmid_raw, gemm_raw, interleave_rows4_raw, quantize_mat4_raw, quantize_row_raw,
};

/// moe-prefill kernel switches (bit mask; default [`PF_TILES_DEFAULT`]; 0 = the vendored llama.cpp kernels). Every bit
/// selects a kernel that is bitwise equal to the one it replaces, so the mask never changes a
/// result (gate: tools/run_prefill_verify.sh with `OXE_PF_TILES` set).
///   bit 0 (1): dense Q4_K projections through the multi-token tile GEMM (`gemm_tile_raw`)
///   bit 1 (2): tiled attention: V^T . p blocked by position (`oxe_dot_f16_tile_pb`,
///              `OXE_PF_ATTN_PB` positions per block, default 512)
///   bit 3 (8): routed experts: a single leftover row (and two for Q4_K) goes through the GEMV
///              instead of a padded 4-row tile (the GEMV is what llama.cpp runs for these rows;
///              one GEMV row costs ~2 tile rows, a padded tile 4: kernel timings in M3-MOEPF.md)
///   bit 4 (16): routed experts (Q3_K, Q4_K, Q5_K): an expert's rows packed in pairs and run in
///              tiles of up to 8 tokens x 4 weight rows with the weights decoded once per 64-row
///              chunk (`mmid_tile_raw`); per row count as `mmid_use_tile` decides (3-4 rows of
///              Q3_K / Q4_K stay on the 4-row tile, 1 row on the GEMV with bit 3)
///   bit 5 (32): tiled attention: 8 query tokens per unit (64 columns share every K / V^T row
///              pass) instead of 4; read when the prefill scratch is (re)built
///   bit 6 (64): delta-net recurrence through the fused 4-row step (`oxe_gated_delta_net_step_f32_x4`:
///              two passes over the 64 KB state per token instead of four, 16 dot chains at once)
///   bit 7 (128): F32 projections (the router; Qwen3.6's alpha / beta) in work units of 8 weight rows
///              instead of 64: the unit's weights (64 KB) stay in L1 while the tokens pass, and the
///              step gets 32 router units for the team instead of 4 slow ones (032 profile: this
///              step waits as long as it works). Scheduling only: same vec_dot per element
///   bit 8 (256): Q6_K through the tiles as well: dense projections (shared experts) with the
///              multi-token tile GEMM, routed Q6_K experts with the pair tiles when bit 4 (16) is set
///   bit 9 (512): barrier-wait diet in the delta-net layers (032 profile: 8.2 of 50.4 thread-ms per
///              token is waiting). (a) The z projection leaves the projection phase and becomes extra
///              work units of the delta-rule phase, whose 32 token-serial heads cannot be split
///              evenly over the team; the SiLU(z) gate is applied in the output-quantise phase.
///              (b) The causal conv runs in 64 dynamically scheduled units of 128 channels instead
///              of 32 static ones of 256. Scheduling only: every element sees the same operations
///   bit 10 (1024): the causal conv + SiLU of a delta-net layer runs inside the qkv projection's work
///              units (a unit is 64 weight rows = 64 conv channels; the conv of a channel needs only
///              that channel's projection over the tokens), so the conv phase and its barrier go
///              away and the unit's outputs are still in cache. Same operations per element
///   bit 11 (2048): the row-wise steps (norms, quantise, gates, routing, swiglu, sums, K / V writes)
///              hand out their rows in small chunks from a shared counter instead of one fixed
///              share per thread. Under sustained all-core load the three clusters run at 3.41 /
///              2.97 / 2.51 GHz (LEARNINGS T30-T33): with fixed shares every such step waits for the
///              cluster-2 cores. Same operations per row, whoever runs it
///   bit 2 (4): tiled attention: score / probability scratch columns `ATT_PAD` elements apart
///              from the n_ctx stride (the 32 column streams no longer share an L1 set)
/// Set by `OXE_PF_TILES=<mask>` in the environment (read once) or [`set_pf_tiles`].
static PF_TILES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
pub const PF_TILE_DENSE: u32 = 1;
pub const PF_ATTN_PB: u32 = 2;
pub const PF_ATTN_PAD: u32 = 4;
pub const PF_MMID_GEMV1: u32 = 8;
pub const PF_MMID_TILE: u32 = 16;
pub const PF_ATTN_TT8: u32 = 32;
pub const PF_GDN_X4: u32 = 64;
pub const PF_F32_CU8: u32 = 128;
pub const PF_Q6K_TILE: u32 = 256;
pub const PF_WAIT_DIET: u32 = 512;
pub const PF_CONV_FUSE: u32 = 1024;
pub const PF_DYN_SPLIT: u32 = 2048;
/// Extra elements between the attention scratch columns with `PF_ATTN_PAD` (13 cache lines of
/// f32, 6.5 of f16: an odd offset in lines for both).
const ATT_PAD: usize = 208;

/// v0.5.19 `:turbo`-only Skip-Token MoE prefill thresholds & protected token bands.
const TURBO_SKIP_MIN_PROMPT: usize = 4096;
const TURBO_SKIP_MIN_CHUNK: usize = 512;
const TURBO_SKIP_SINK_TOKENS: usize = 64;
const TURBO_SKIP_TAIL_TOKENS: usize = 256;
const TURBO_SKIP_EDGE_FIRST: usize = 4;
const TURBO_SKIP_EDGE_LAST: usize = 3;

#[inline]
fn token_l2_energy(row: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0usize;
    let n = row.len();
    while i + 4 <= n {
        let v0 = row[i];
        let v1 = row[i + 1];
        let v2 = row[i + 2];
        let v3 = row[i + 3];
        s0 += v0 * v0;
        s1 += v1 * v1;
        s2 += v2 * v2;
        s3 += v3 * v3;
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        let v = row[i];
        sum += v * v;
        i += 1;
    }
    if sum.is_finite() {
        sum
    } else {
        f32::INFINITY
    }
}

/// Mask a skipped token's routed expert slots (`ids[k_keep..]` -> `-1`, `w[k_keep..]` -> `0.0`).
/// When `k_keep > 0` (high-`top_k` / high-scale MoE models such as MiniCPM5 with `ku=16`,
/// `scale=3.66`), rescale `w[..k_keep]` by `sqrt(sum(w^2) / sum(w_kept^2))` so expected routed
/// FFN L2 energy is preserved without L1 variance blowup.
#[inline]
fn mask_turbo_skipped_token(ids: &mut [i32], w: &mut [f32], k_keep: usize) {
    if k_keep > 0 && k_keep < ids.len() {
        let orig_l2: f32 = w.iter().map(|&x| x * x).sum();
        let kept_l2: f32 = w[..k_keep].iter().map(|&x| x * x).sum();
        if kept_l2 > 1e-12 && orig_l2.is_finite() {
            let scale = (orig_l2 / kept_l2).sqrt();
            for x in &mut w[..k_keep] {
                *x *= scale;
            }
        }
        ids[k_keep..].fill(-1);
        w[k_keep..].fill(0.0);
    } else if k_keep == 0 {
        ids.fill(-1);
        w.fill(0.0);
    }
}

/// Select which tokens in `[t_off..t_off+n_sub)` skip routed MoE experts (`pf.ids` set to
/// `-1`, `pf.w` set to `0.0`) on middle MoE layers `L4..L-3` during `:turbo` long-prompt
/// prefill (`prompt_len >= 4096`, `n_sub >= 512`).
///
/// Always keeps:
/// - attention sinks (`gpos < 64`),
/// - tail/query tokens (`gpos + 256 >= prompt_len`), and
/// - top `keep_pct%` of remaining middle tokens ranked by post-norm FFN input activation L2
///   energy (`||pf.xn[t]||_2^2`), matching `qwen4exp::qwen4_experts`.
fn select_turbo_skip_tokens(
    n_sub: usize,
    global_pos0: usize,
    prompt_len: usize,
    keep_pct: usize,
    xn: &[f32],
    de: usize,
) -> Vec<usize> {
    if n_sub < TURBO_SKIP_MIN_CHUNK
        || prompt_len < TURBO_SKIP_MIN_PROMPT
        || keep_pct == 0
        || keep_pct >= 100
        || de == 0
    {
        return Vec::new();
    }
    let tail_start = prompt_len.saturating_sub(TURBO_SKIP_TAIL_TOKENS);
    let mut ranked: Vec<(f32, usize)> = Vec::with_capacity(n_sub);
    for tl in 0..n_sub {
        let gpos = global_pos0 + tl;
        if gpos < TURBO_SKIP_SINK_TOKENS || gpos >= tail_start {
            continue;
        }
        let score = token_l2_energy(&xn[tl * de..(tl + 1) * de]);
        ranked.push((score, tl));
    }
    let n_mid = ranked.len();
    if n_mid == 0 {
        return Vec::new();
    }
    let keep_mid = (n_mid * keep_pct).div_ceil(100).min(n_mid);
    let n_skip = n_mid - keep_mid;
    if n_skip == 0 {
        return Vec::new();
    }
    if n_skip < n_mid {
        ranked.select_nth_unstable_by(n_skip, |a, b| {
            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
        });
    }
    ranked[..n_skip].iter().map(|&(_, tl)| tl).collect()
}

/// Query tokens per tiled-attention unit under the current mask (at most 64 columns per unit:
/// the f16 tile kernel's column chunk and the `nf` array).
pub(super) fn att_tt_want(d: &ModelDesc, mask: u32) -> usize {
    let group = d.n_head / d.n_head_kv;
    if mask & PF_ATTN_TT8 != 0 && 8 * group <= 64 {
        8
    } else {
        ATT_TT
    }
}

/// Whether an expert with `cnt` routed rows goes through the pair tiles (`PF_MMID_TILE`). Kernel
/// timings 2026-11-10 15:40 (one thread, GMAC/s of real rows, pair tiles vs today's 4-row tiles):
/// 2 rows x1.2-1.4, 3-4 rows x0.92-0.95 (Q3_K, Q4_K) / x1.06 (Q5_K), 5-6 rows x1.4-1.7,
/// 8 rows x1.15-1.4, 16 rows x1.3-1.6, 64 rows x1.5-1.9. A single row is fastest through the GEMV
/// (`PF_MMID_GEMV1`), otherwise through a 1-pair tile. `OXE_PF_MMID_MIN=n` forces the tiles for
/// every expert with at least n rows (tests).
fn mmid_use_tile(q: kernels_sys::QType, cnt: usize, mask: u32) -> bool {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let o = *MIN.get_or_init(|| {
        std::env::var("OXE_PF_MMID_MIN")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0)
    });
    if o > 0 {
        return cnt >= o;
    }
    // Q6_K (16:36): the tiles win at every count, 1 row included (27 vs 24.7 GMAC/s GEMV), 3-4 rows x1.10
    match cnt {
        1 => mask & PF_MMID_GEMV1 == 0 || q == kernels_sys::QType::Q6K,
        3 | 4 => matches!(q, kernels_sys::QType::Q5K | kernels_sys::QType::Q6K),
        _ => true,
    }
}

fn attn_pb() -> usize {
    static PB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PB.get_or_init(|| {
        let v = std::env::var("OXE_PF_ATTN_PB")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(512);
        (v.max(32) / 32) * 32
    })
}

/// Selects the moe-prefill kernels (see `PF_TILES`); overrides the environment.
pub fn set_pf_tiles(mask: u32) {
    PF_TILES.store(mask & 0x7fff_ffff, Relaxed);
}

/// llama.cpp ubatches run through each layer together (`OXE_PF_GROUP`, default 0 = by size; [`set_pf_group`]).
/// Exact: per token nothing changes (every full ubatch is a multiple of 4 rows, so each dense row
/// keeps its 4-row GEMM group; the routed-expert kernels are per row; each token keeps its own
/// ubatch's padded n_kv and causal mask; conv and delta net run the tokens in order). It gives the
/// routed-expert tiles G times the rows per expert (their fixed decode cost per expert unit is
/// ~3 token rows: 8 rows -> 119 GMAC/s, 32 rows -> 146 for Q3_K) and 1/G of the per-step waits, at
/// G times the scratch (~60 MB per 256 tokens). Used only when the prefill starts on a multiple of
/// 256 with ubatch % 256 == 0 (so no token's n_kv covers a position a later ubatch of the group
/// has written: the V^T tail rule would see other values there), with the tiled attention and
/// without tracing; otherwise one ubatch at a time. Since F92 the start-alignment part is relaxed
/// when enabled ([`pf_group_unaligned`], opt-in): those tail values are causally masked and add exact zeros.
///
/// Setting 0 = by size (the default since MoE candidate 2; `OXE_PF_GROUP=0|auto` or unset): the
/// group of a prefill call follows its number of new tokens, see [`pf_group_for`]. 1..16 = fixed.
static PF_GROUP: AtomicUsize = AtomicUsize::new(usize::MAX);
pub fn set_pf_group(g: usize) {
    PF_GROUP.store(g.min(16), Relaxed);
}
/// F92: calls that start OFF a multiple of 256 (server turns continuing after a decoded reply) are
/// grouped too when `OXE_PF_GROUP_UNALIGNED=1` (release main: default OFF, as in production MoE
/// candidate 2 bbc2990, until QC-F92 completes its control arm; unset or 0 = the aligned-only rule). Exact: a
/// sub-ubatch's padded n_kv may now cover positions a later sub-ubatch of the same pass has
/// already written, but those positions are causally masked (probability exactly 0) for every
/// token of the earlier sub-ubatch, so finite values there add exact zeros, as the zeros or stale
/// rows they replace did. Model-free proof: `f92_unaligned_group_is_bit_identical` (logits, state,
/// decode rows; prefixes 37 / 129 / 300 / 511, 2-3 threads, masks 1021 / 4095, V pad 0 / 32).
static PF_GROUP_UNALIGNED: AtomicUsize = AtomicUsize::new(usize::MAX);
pub fn set_pf_group_unaligned(on: bool) {
    PF_GROUP_UNALIGNED.store(on as usize, Relaxed);
}
pub fn pf_group_unaligned() -> bool {
    let v = PF_GROUP_UNALIGNED.load(Relaxed);
    if v != usize::MAX {
        return v != 0;
    }
    let on = std::env::var("OXE_PF_GROUP_UNALIGNED")
        .map(|s| s.trim() != "0")
        .unwrap_or(false);
    PF_GROUP_UNALIGNED.store(on as usize, Relaxed);
    on
}
pub fn pf_group() -> usize {
    let v = PF_GROUP.load(Relaxed);
    if v != usize::MAX {
        return v;
    }
    let g = std::env::var("OXE_PF_GROUP")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .unwrap_or(0)
        .min(16);
    PF_GROUP.store(g, Relaxed);
    g
}

/// Thresholds of the by-size group (new tokens of one prefill call): below T1 group 1, from T1
/// group 2, from T2 group 4. Defaults T1 = 100 (provisional, G1 of batch 1), T2 = 0 = never
/// (`OXE_PF_GROUP_T1`, `OXE_PF_GROUP_T2`; [`set_pf_group_thresholds`]). Every setting gives the same
/// state (groups are exact). Note: a call of at most one ubatch runs as one pass whatever the group,
/// so thresholds at or below the ubatch size change nothing.
pub const PF_GROUP_T1_DEFAULT: usize = 100;
static PF_GROUP_T: [AtomicUsize; 2] = [AtomicUsize::new(usize::MAX), AtomicUsize::new(usize::MAX)];
pub fn set_pf_group_thresholds(t1: usize, t2: usize) {
    PF_GROUP_T[0].store(t1.min(usize::MAX - 1), Relaxed);
    PF_GROUP_T[1].store(t2.min(usize::MAX - 1), Relaxed);
}
pub fn pf_group_thresholds() -> (usize, usize) {
    let get = |i: usize, key: &str, def: usize| {
        let v = PF_GROUP_T[i].load(Relaxed);
        if v != usize::MAX {
            return v;
        }
        let t = std::env::var(key)
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(def)
            .min(usize::MAX - 1);
        PF_GROUP_T[i].store(t, Relaxed);
        t
    };
    (
        get(0, "OXE_PF_GROUP_T1", PF_GROUP_T1_DEFAULT),
        get(1, "OXE_PF_GROUP_T2", 0),
    )
}
/// The group a prefill call of `n_new` tokens asks for under the current setting (before the
/// alignment rule of [`set_pf_group`]'s doc, which can still turn it into 1).
pub fn pf_group_for(n_new: usize) -> usize {
    match pf_group() {
        0 => {
            let (t1, t2) = pf_group_thresholds();
            group_by_size(n_new, t1, t2)
        }
        g => g,
    }
}
/// The by-size rule itself (see [`pf_group_thresholds`]).
pub fn group_by_size(n_new: usize, t1: usize, t2: usize) -> usize {
    if t2 != 0 && n_new >= t2 {
        4
    } else if n_new >= t1 {
        2
    } else {
        1
    }
}

/// Rows-per-expert histogram of the routed MoE steps since the last reset (process-wide; MAGIC-PLAN
/// MP-3): `hist[c]` = number of (layer pass, expert) pairs that got c routed rows, c capped at 64;
/// index 0 = experts not used in a pass. Passes over fewer than 16 rows are not counted (the last
/// layer's single output row). Costs 256 increments per layer pass on thread 0.
static ROWS_HIST: [std::sync::atomic::AtomicU64; 65] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 65];
pub fn prefill_rows_hist() -> Vec<u64> {
    ROWS_HIST.iter().map(|c| c.load(Relaxed)).collect()
}
pub fn reset_prefill_rows_hist() {
    for c in &ROWS_HIST {
        c.store(0, Relaxed);
    }
}

/// The default kernel mask (MoE candidate 2; batch 1 G1 / G2: exact against the oracle on Ornith
/// and Qwen): every bit up to 512 except the position-blocked V^T.p (2). `OXE_PF_TILES=0` = the
/// reference kernels.
pub const PF_TILES_DEFAULT: u32 = 1021;

fn default_pf_tiles() -> u32 {
    #[cfg(target_os = "linux")]
    if sched::is_apple_silicon() {
        return PF_TILES_DEFAULT | PF_DYN_SPLIT;
    }
    PF_TILES_DEFAULT
}

/// The active moe-prefill kernel mask.
pub fn pf_tiles() -> u32 {
    let v = PF_TILES.load(Relaxed);
    if v != u32::MAX {
        return v;
    }
    let m = std::env::var("OXE_PF_TILES")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or_else(default_pf_tiles)
        & 0x7fff_ffff;
    PF_TILES.store(m, Relaxed);
    m
}

/// llama.cpp's production `--ubatch-size`.
pub const UBATCH: usize = 256;
/// Weight rows per dense GEMM work unit (a multiple of every row group).
const CU: usize = 64;
/// Columns per MUL_MAT_ID unit of the down projection (gate/up units take a whole expert).
const DOWN_CU: usize = 512;
const TAIL_CU: usize = 256;
/// Query tokens per attention work unit.
const ATT_TB: usize = 16;
/// Query tokens per tiled-attention work unit (x 8 heads of a KV head = 32 columns that share
/// every K / V^T row load; archived docs/lab-notes/M3-ATTN.md).
const ATT_TT: usize = 4;
/// Extra floats between the routed down-projection output rows (`dn`): with n_embd 2048 the 8
/// expert rows of a token would sit exactly 8 KB apart and share two L1 sets with the shared
/// expert, the residual and the output row in the weighted sum (aliasing sweep, hit 2). One
/// cache line per row moves each of them to its own set. Layout only.
const DN_PAD: usize = 16;
/// Columns of one MUL_MAT_ID gemm call (repack.cpp `chunk_cols`).
const MMID_COLS: usize = 256;

/// Profiled prefill phases (`cfg.profile`). Each id is the barrier that ends the phase's work:
/// the work of a phase is the time since the thread's previous barrier, its wait the time inside
/// the barrier. Shared steps (norm + quantise, mixer output) take their caller's id.
pub const PF_PHASES: &[&str] = &[
    "embed",                   // PH_EMBED: embedding rows, end of the embed step
    "hid_norm",                // PH_HID_NORM: output norm of every row (all_rows)
    "rec_norm_quant",          // PH_REC_NORM_QUANT (pf_norm_act of a delta-net layer)
    "rec_proj_dense",          // PH_REC_PROJ_DENSE: qkv / z / beta / alpha projections
    "rec_conv_silu",           // PH_REC_CONV_SILU: causal conv + SiLU
    "rec_l2_gates",            // PH_REC_L2_GATES: l2 norm of q / k, gates and beta
    "rec_delta_rule",          // PH_REC_DELTA_RULE: gated delta rule + gated RMSNorm with z
    "rec_out_quant",           // PH_REC_OUT_QUANT: quantise O (ssm_out)
    "rec_out_dense",           // PH_REC_OUT_DENSE: ssm_out projection + residual
    "att_norm_quant",          // PH_ATT_NORM_QUANT (pf_norm_act of an attention layer)
    "att_proj_dense",          // PH_ATT_PROJ_DENSE: Q(+gate), K, V projections
    "att_prep",                // PH_ATT_PREP: q/k norm, RoPE, K/V cache writes, f16 Q
    "att_core_tiled",          // PH_ATT_CORE_TILED: tiled attention (K^T Q, softmax, V^T P)
    "att_core",                // PH_ATT_CORE: per-(head, token block) attention
    "att_out_quant",           // PH_ATT_OUT_QUANT: quantise the gated attention output
    "att_out_dense",           // PH_ATT_OUT_DENSE: attn_output projection + residual
    "moe_norm_quant",          // PH_MOE_NORM_QUANT: post-attention norm + activations
    "moe_router_shared_dense", // PH_MOE_ROUTER_SHARED: router, shared gate/up, shared gate
    "moe_route_swiglu",        // PH_MOE_ROUTE_SWIGLU: routing per token, shared swiglu
    "moe_units_build",         // PH_MOE_UNITS_BUILD: expert row lists and work units (thread 0)
    "moe_gate_up",             // PH_MOE_GATE_UP: routed gate/up (MUL_MAT_ID) + shared down
    "moe_swiglu_quant",        // PH_MOE_SWIGLU_QUANT: routed swiglu + from_float of down rows
    "moe_down",                // PH_MOE_DOWN: routed down (MUL_MAT_ID)
    "moe_sum_residual",        // PH_MOE_SUM_RESIDUAL: expert sum, shared expert, residual
    "head_norm",               // PH_HEAD_NORM: output norm of the output row (thread 0)
    "head",                    // PH_HEAD: head GEMV + argmax (work after the last barrier)
    "trace",                   // PH_TRACE: trace-only barriers and snapshots
];
const PH_EMBED: usize = 0;
const PH_HID_NORM: usize = 1;
const PH_REC_NORM_QUANT: usize = 2;
const PH_REC_PROJ_DENSE: usize = 3;
const PH_REC_CONV_SILU: usize = 4;
const PH_REC_L2_GATES: usize = 5;
const PH_REC_DELTA_RULE: usize = 6;
const PH_REC_OUT_QUANT: usize = 7;
const PH_REC_OUT_DENSE: usize = 8;
const PH_ATT_NORM_QUANT: usize = 9;
const PH_ATT_PROJ_DENSE: usize = 10;
const PH_ATT_PREP: usize = 11;
const PH_ATT_CORE_TILED: usize = 12;
const PH_ATT_CORE: usize = 13;
const PH_ATT_OUT_QUANT: usize = 14;
const PH_ATT_OUT_DENSE: usize = 15;
const PH_MOE_NORM_QUANT: usize = 16;
const PH_MOE_ROUTER_SHARED: usize = 17;
const PH_MOE_ROUTE_SWIGLU: usize = 18;
const PH_MOE_UNITS_BUILD: usize = 19;
const PH_MOE_GATE_UP: usize = 20;
const PH_MOE_SWIGLU_QUANT: usize = 21;
const PH_MOE_DOWN: usize = 22;
const PH_MOE_SUM_RESIDUAL: usize = 23;
const PH_HEAD_NORM: usize = 24;
const PH_HEAD: usize = 25;
const PH_TRACE: usize = 26;
const PF_N: usize = 27;
const _: () = assert!(PF_PHASES.len() == PF_N);

/// Sub-accumulators of the MoE gate/up step (`PfProf::sub`): routed MUL_MAT_ID units and the
/// shared down units. Only the first `PF_SUBS.len()` entries of `PfProf::sub` are used.
pub const PF_SUBS: &[&str] = &["routed_gate_up", "shared_down"];
const SUB_GATE_UP: usize = 0;
const SUB_SHARED_DOWN: usize = 1;
const _: () = assert!(PF_SUBS.len() <= 4);

/// Per-thread prefill profile, summed over the profiled prefills since the last reset (ticks).
#[repr(align(128))]
#[derive(Clone, Copy, Default)]
struct PfProf {
    work: [u64; PF_N],
    wait: [u64; PF_N],
    sub: [u64; 4],
    /// tick at this thread's last barrier exit (or the start of pf_thread)
    last: u64,
}

/// Prefill profile (`Engine::prefill_profile`): per phase, the thread-seconds of work and of
/// barrier wait summed over all threads; `sub_s` likewise for `PF_SUBS`.
#[derive(Clone, Debug, Default)]
pub struct PfProfile {
    pub names: Vec<&'static str>,
    pub work_s: Vec<f64>,
    pub wait_s: Vec<f64>,
    pub sub_names: Vec<&'static str>,
    pub sub_s: Vec<f64>,
    pub threads: usize,
}

/// Shared scratch buffer: written in disjoint ranges by the workers (see the step comments).
struct Sb<T> {
    ptr: *mut T,
    len: usize,
    _v: Vec<T>,
}
// SAFETY: accesses follow the step ownership rules documented at each use.
unsafe impl<T> Send for Sb<T> {}
unsafe impl<T> Sync for Sb<T> {}
impl<T: Clone + Default> Sb<T> {
    fn new(n: usize) -> Sb<T> {
        let mut v = vec![T::default(); n.max(1)];
        Sb {
            ptr: v.as_mut_ptr(),
            len: n,
            _v: v,
        }
    }
}
impl<T> Sb<T> {
    /// SAFETY: the caller owns `r` for the current step (or only reads it).
    #[allow(clippy::mut_from_ref)]
    #[inline]
    unsafe fn s(&self, r: Range<usize>) -> &mut [T] {
        debug_assert!(
            r.start <= r.end && r.end <= self.len,
            "{r:?} of {}",
            self.len
        );
        std::slice::from_raw_parts_mut(self.ptr.add(r.start), r.end - r.start)
    }
    #[inline]
    fn p(&self, i: usize) -> *mut T {
        debug_assert!(i <= self.len);
        // SAFETY: within the allocation.
        unsafe { self.ptr.add(i) }
    }
}

#[repr(align(128))]
struct PfThread {
    /// tiled attention: scores / f16 probabilities of the unit's columns (col * n_ctx, lazily
    /// touched up to the prefix length) and the unit's outputs [dim][col]
    akq: Vec<f32>,
    ap16: Vec<u16>,
    aot: Vec<f32>,
    /// accumulators of the position-blocked V^T . p (`PF_ATTN_PB`): [dim][col][4] x 16 bytes
    ast: Vec<u128>,
    tile: Vec<u8>,
    tmp: Vec<f32>,
    /// routed-expert pair tiles (`PF_MMID_TILE`): packed pairs (u32 for the alignment), row and
    /// output pointers (as usize: the scratch must stay Send)
    xpack: Vec<u32>,
    xrows: Vec<usize>,
    xout: Vec<usize>,
    kq: Vec<f32>,
    p16: Vec<u16>,
    wp: Vec<f32>,
    mask: Vec<f32>,
    aout: Vec<f32>,
    gsig: Vec<f32>,
    delta: Vec<f32>,
    gout: Vec<f32>,
    tmpn: Vec<f32>,
    zs: Vec<f32>,
    iscr: Vec<i32>,
    /// int8 KV reads (O-13; empty in f16 mode)
    kv8s: Kv8Scratch,
    /// PREFILL-LONG fa2 unit scratch (O(chunk); empty unless the scratch was built for fa2)
    fa2: pfattn::Scratch,
    /// L1-hot per-token accumulator (`len == n_embd` on MoE models) for fused HMX MoE unpack +
    /// weighted residual accumulation (eliminating `64 MiB` `pf.dn` DRAM writes & reads).
    #[cfg(feature = "npu-prefill")]
    moe_acc: Vec<f32>,
    /// Exclusive local-token upper bound saved to `pf.g` during sparse MoE rollback unpack.
    #[cfg(feature = "npu-prefill")]
    moe_rollback_end: usize,
    step: usize,
    m2_weight: usize,
}

/// Prefill scratch (allocated on first use, ~60-80 MB at ubatch 256).
pub(super) struct Pf {
    ub: usize,
    nth: usize,
    /// query tokens per tiled-attention unit (`ATT_TT`, or 8 with `PF_ATTN_TT8`)
    att_tt: usize,
    /// the kernel mask of the prefill in flight, read once per `prefill` call: every worker must
    /// see the same mask (bit 128 changes the work-unit grid), whatever `set_pf_tiles` does meanwhile
    mask: std::sync::atomic::AtomicU32,
    /// llama.cpp's ubatch size of the prefill in flight (a run may hold several: `OXE_PF_GROUP`)
    lub: AtomicUsize,
    /// PF_DYN_SPLIT of the prefill in flight (off when tracing)
    dyn_split: std::sync::atomic::AtomicBool,
    /// positions the context-sized thread scratch (akq / ap16 tiles, kq / p16 / wp / mask rows)
    /// holds: the engine's n_ctx, or the fa2 cutoff (PFA_MIN_KV, or PREFILL-POLICY's auto cutoff;
    /// at most n_ctx) when built for fa2
    cap: usize,
    /// High-water position reached by prefill with this allocation. Zero-filled
    /// vectors can stay demand-paged beyond it, even after a KV reset.
    written_cap: usize,
    /// built for PREFILL-LONG fa2 (f16 KV, no trace / f32 reference): attention units whose last
    /// token's padded n_kv exceeds `cap` (the cutoff) run `pfattn::Tile`, the others the tiled kernel
    fa2: bool,
    /// APPEND-PREFILL: the fa2 units of the prefill in flight run the fa2x kernel: 0 = no (fa2),
    /// else `fold << 16 | ch` ([`pfattn::XParams`]); stored once per `prefill` call
    fa2x: AtomicUsize,
    /// v0.1.4 PFG: built for pfg units (the thread unit scratch is `Scratch::new_pfg`)
    pfg: bool,
    /// v0.1.4 PFG: the units beyond the cutoff of the prefill in flight run pfg: 0 = no, else
    /// [`pfattn::GParams::encode`]; stored once per `prefill` call
    pfgp: AtomicUsize,
    /// THREADS-BY-PHASE: threads (tid < this) that take attention-core units in the prefill in flight
    attn_nth: AtomicUsize,
    x: Sb<f32>,
    x1: Sb<f32>,
    xn: Sb<f32>,
    act_k: Sb<u8>,
    act_0: Sb<u8>,
    actr: Sb<u8>,
    qkv: Sb<f32>,
    conv: Sb<f32>,
    z: Sb<f32>,
    alpha: Sb<f32>,
    beta: Sb<f32>,
    gate: Sb<f32>,
    beta_s: Sb<f32>,
    o: Sb<f32>,
    kr: Sb<f32>,
    vr: Sb<f32>,
    qf: Sb<f32>,
    /// f16 q for the tiled attention, [kv head][token][head in group][dim]
    q16: Sb<u16>,
    /// fused int8 K: the same columns as Q8_0 rows (row_bytes(head_dim) each)
    q8: Sb<u8>,
    rope: Sb<f32>,
    router: Sb<f32>,
    probs: Sb<f32>,
    ids: Sb<i32>,
    w: Sb<f32>,
    sg: Sb<f32>,
    shg: Sb<f32>,
    shu: Sb<f32>,
    shh: Sb<f32>,
    sh_act: Sb<u8>,
    g: Sb<f32>,
    u: Sb<f32>,
    hq: Sb<u8>,
    #[cfg(feature = "f32-reference")]
    href: Sb<f32>,
    dn: Sb<f32>,
    sdn: Sb<f32>,
    off: Sb<u32>,
    order: Sb<u32>,
    units: Sb<(u32, u32, u32)>,
    n_units: [sched::Padded<AtomicUsize>; 2],
    /// Second microbatch routing scratch for DualPipe (`uB`) MoE overlap.
    off_b: Sb<u32>,
    order_b: Sb<u32>,
    #[cfg(feature = "npu-prefill")]
    units_b: Sb<(u32, u32, u32)>,
    #[cfg(feature = "npu-prefill")]
    n_units_b: [sched::Padded<AtomicUsize>; 2],
    #[cfg(feature = "npu-prefill")]
    npu_moe_plans: [UnsafeCell<Option<crate::npu_prefill::MoeMultiWavePlan>>; 2],
    #[cfg(feature = "npu-prefill")]
    npu_moe_pack_err: [sched::Padded<std::sync::atomic::AtomicBool>; 2],
    #[cfg(feature = "npu-prefill")]
    npu_moe_unpack_err: [sched::Padded<std::sync::atomic::AtomicBool>; 2],
    #[cfg(feature = "npu-prefill")]
    npu_moe_ok: [sched::Padded<std::sync::atomic::AtomicBool>; 2],
    /// Local row index `m` inside each expert's output buffer for routed row `tl * ku + j`
    /// (`order_pos` for slot 0 / `uA`, `order_pos_b` for slot 1 / `uB`).
    #[cfg(feature = "npu-prefill")]
    order_pos: Sb<u32>,
    #[cfg(feature = "npu-prefill")]
    order_pos_b: Sb<u32>,
    /// Per-expert `y_off_rel` lookup for the currently finishing HMX MoE wave (`u32::MAX` = absent).
    #[cfg(feature = "npu-prefill")]
    npu_moe_wave_yoff: [Sb<(u32, usize)>; 2],
    /// Marks routed experts (`1`) already accumulated directly into `pf.x` by an HMX wave (`0` = CPU/fallback in `pf.dn`).
    #[cfg(feature = "npu-prefill")]
    npu_moe_hmx_exp: [Sb<u8>; 2],
    /// True once at least one HMX MoE wave has initialized `pf.x[t_off..t_off+n_sub]`.
    #[cfg(feature = "npu-prefill")]
    npu_moe_x_inited: [sched::Padded<std::sync::atomic::AtomicBool>; 2],
    /// True once Wave 0's HMX shared expert has been accumulated directly into `pf.x`.
    #[cfg(feature = "npu-prefill")]
    npu_moe_shexp_acc: [sched::Padded<std::sync::atomic::AtomicBool>; 2],
    /// True once the final wave fused residual (`+ CPU experts + shexp + x1`) into `pf.x`.
    #[cfg(feature = "npu-prefill")]
    npu_moe_finalized: [sched::Padded<std::sync::atomic::AtomicBool>; 2],
    argmax: Sb<(f32, u32)>,
    /// output-normed hidden rows of the ubatch (prefill_nextn)
    hid: Sb<f32>,
    /// one counter per dynamic step, each on its own line pair (a fast thread starting step
    /// i + 1 must not invalidate the line the stragglers of step i still fetch_add on)
    ctrs: Vec<sched::Padded<AtomicUsize>>,
    th: Vec<UnsafeCell<PfThread>>,
    /// profile of each thread (`cfg.profile`; zero and unused otherwise)
    prof: Vec<UnsafeCell<PfProf>>,
    /// Optional lightweight Chrome-trace timeline recorder (`OXE_PF_TRACE=path`; `None` = zero overhead).
    /// Mutated solely on `tid == 0` (and between runs).
    pf_trace: UnsafeCell<Option<PfTracer>>,
    /// Largest prefill chunk size already flushed to `OXE_PF_TRACE` so trailing tail chunks
    /// (`n = 1` or `n = 81`) never overwrite the full `n = 2048` DualPipe trace.
    pf_trace_max_n: AtomicUsize,
    /// Broadcast flag set by `tid == 0` before a barrier so all worker threads agree on whether
    /// layer `l` may cross-layer pre-launch layer `l + 1`'s `uA` attention.
    #[cfg(feature = "npu-prefill")]
    dual_prefetch_next: std::sync::atomic::AtomicBool,
}
// SAFETY: PfThread cells are used only by their worker; shared buffers follow the step rules.
unsafe impl Sync for Pf {}

#[cfg(feature = "npu-prefill")]
type DualOverlapFn<'a> = &'a dyn Fn(&mut Ctx, &mut PfThread);

impl Drop for Pf {
    fn drop(&mut self) {
        // Evict any cached Vulkan `VK_EXT_external_memory_host` scratch imports (`qf`/`o`/`qkv`)
        // before these `Sb<f32>` backing vectors are freed.
        let evict_sb = |sb: &Sb<f32>| {
            if sb.len > 0 {
                let start = sb.p(0) as usize;
                let end = start.saturating_add(sb.len.saturating_mul(std::mem::size_of::<f32>()));
                // SAFETY: Pf is being dropped between runs.
                unsafe {
                    crate::vk_attn::evict_host_range(start, end);
                }
            }
        };
        evict_sb(&self.qf);
        evict_sb(&self.o);
        evict_sb(&self.qkv);
    }
}

/// Chrome Trace Event Format lane IDs for `OXE_PF_TRACE`.
const PF_TRACE_LANE_HMX: u32 = 1;
const PF_TRACE_LANE_GPU: u32 = 2;
const PF_TRACE_LANE_CPU: u32 = 3;
const PF_TRACE_LANE_HMX_RPC_GAP: u32 = 4;

/// Single timeline span recorded by `OXE_PF_TRACE` (Chrome Trace Event Format `"X"`).
#[derive(Clone, Debug)]
pub(crate) struct PfTraceEvent {
    pub name: &'static str,
    pub cat: &'static str,
    pub lane_tid: u32,
    pub layer: usize,
    pub start_us: f64,
    pub dur_us: f64,
    pub args_json: Option<String>,
}

/// Zero-overhead-when-off DualPipe timeline tracer (`OXE_PF_TRACE=path`).
/// Owned & mutated strictly on `tid == 0`, so worker threads incur zero lock contention.
pub(crate) struct PfTracer {
    path: std::path::PathBuf,
    t0: std::time::Instant,
    events: Vec<PfTraceEvent>,
    /// Start timestamp (us) of in-flight Adreno GPU slots `0` and `1` for async submit->wait spans.
    gpu_start_us: [Option<(usize, &'static str, f64)>; 2],
    /// Start timestamp (us) and cumulative DSP us at HMX dense launch.
    #[cfg(feature = "npu-prefill")]
    hmx_dense_start: Option<(usize, &'static str, f64, u64)>,
}

impl PfTracer {
    pub(crate) fn from_env() -> Option<Self> {
        let p = std::env::var_os("OXE_PF_TRACE")?;
        if p.is_empty() {
            return None;
        }
        Some(Self::new(std::path::PathBuf::from(p)))
    }

    pub(crate) fn new(path: std::path::PathBuf) -> Self {
        Self {
            path,
            t0: std::time::Instant::now(),
            events: Vec::with_capacity(4096),
            gpu_start_us: [None, None],
            #[cfg(feature = "npu-prefill")]
            hmx_dense_start: None,
        }
    }

    #[inline]
    pub(crate) fn now_us(&self) -> f64 {
        self.t0.elapsed().as_secs_f64() * 1e6
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_span(
        &mut self,
        name: &'static str,
        cat: &'static str,
        lane_tid: u32,
        layer: usize,
        start_us: f64,
        dur_us: f64,
        args_json: Option<String>,
    ) {
        self.events.push(PfTraceEvent {
            name,
            cat,
            lane_tid,
            layer,
            start_us,
            dur_us: dur_us.max(0.0),
            args_json,
        });
    }

    #[inline]
    pub(crate) fn mark_gpu_submit(&mut self, slot: usize, layer: usize, name: &'static str) {
        if slot < 2 {
            self.gpu_start_us[slot] = Some((layer, name, self.now_us()));
        }
    }

    #[inline]
    pub(crate) fn mark_gpu_wait(&mut self, slot: usize, args_json: Option<String>) {
        if slot < 2 {
            if let Some((layer, name, start_us)) = self.gpu_start_us[slot].take() {
                let dur = self.now_us() - start_us;
                self.record_span(
                    name,
                    "gpu",
                    PF_TRACE_LANE_GPU,
                    layer,
                    start_us,
                    dur,
                    args_json,
                );
            }
        }
    }

    #[inline]
    #[cfg(feature = "npu-prefill")]
    pub(crate) fn mark_hmx_dense_submit(
        &mut self,
        layer: usize,
        name: &'static str,
        dsp_us_before: u64,
    ) {
        self.hmx_dense_start = Some((layer, name, self.now_us(), dsp_us_before));
    }

    #[inline]
    #[cfg(feature = "npu-prefill")]
    pub(crate) fn mark_hmx_dense_wait(&mut self, dsp_us_after: u64) {
        if let Some((layer, name, start_us, dsp_before)) = self.hmx_dense_start.take() {
            let end_us = self.now_us();
            let wall_us = (end_us - start_us).max(0.0);
            let dsp_us = dsp_us_after.saturating_sub(dsp_before) as f64;
            let rpc_gap_us = (wall_us - dsp_us).max(0.0);
            self.record_span(
                name,
                "hmx",
                PF_TRACE_LANE_HMX,
                layer,
                start_us,
                wall_us,
                Some(format!(
                    "\"dsp_us\":{dsp_us:.1},\"rpc_gap_us\":{rpc_gap_us:.1}"
                )),
            );
            if rpc_gap_us > 1.0 {
                self.record_span(
                    "rpc_gap",
                    "hmx_rpc_gap",
                    PF_TRACE_LANE_HMX_RPC_GAP,
                    layer,
                    start_us,
                    rpc_gap_us,
                    Some(format!("\"op\":\"{name}\"")),
                );
            }
        }
    }

    /// Serialize recorded events to Chrome Trace Event Format JSON (`chrome://tracing` / Perfetto).
    pub(crate) fn to_chrome_trace_json(&self) -> String {
        use std::fmt::Write;
        let mut s = String::with_capacity(self.events.len() * 140 + 512);
        s.push_str("{\"traceEvents\":[\n");
        let lanes = [
            (PF_TRACE_LANE_HMX, "HMX (Hexagon)"),
            (PF_TRACE_LANE_GPU, "GPU (Adreno vk_attn)"),
            (PF_TRACE_LANE_CPU, "CPU (Oryon)"),
            (PF_TRACE_LANE_HMX_RPC_GAP, "HMX RPC Gap"),
        ];
        for (i, &(tid, label)) in lanes.iter().enumerate() {
            if i > 0 {
                s.push_str(",\n");
            }
            let _ = write!(
                s,
                "{{\"ph\":\"M\",\"pid\":1,\"tid\":{tid},\"name\":\"thread_name\",\"args\":{{\"name\":\"{label}\"}}}}"
            );
        }
        for ev in &self.events {
            s.push_str(",\n");
            if let Some(extra) = ev.args_json.as_deref() {
                let _ = write!(
                    s,
                    "{{\"ph\":\"X\",\"pid\":1,\"tid\":{},\"name\":\"{}\",\"cat\":\"{}\",\"ts\":{:.1},\"dur\":{:.1},\"args\":{{\"layer\":{},{}}}}}",
                    ev.lane_tid, ev.name, ev.cat, ev.start_us, ev.dur_us, ev.layer, extra
                );
            } else {
                let _ = write!(
                    s,
                    "{{\"ph\":\"X\",\"pid\":1,\"tid\":{},\"name\":\"{}\",\"cat\":\"{}\",\"ts\":{:.1},\"dur\":{:.1},\"args\":{{\"layer\":{}}}}}",
                    ev.lane_tid, ev.name, ev.cat, ev.start_us, ev.dur_us, ev.layer
                );
            }
        }
        s.push_str("\n]}\n");
        s
    }

    pub(crate) fn flush_to_file(&self) {
        if self.events.is_empty() {
            return;
        }
        let json = self.to_chrome_trace_json();
        if let Err(e) = std::fs::write(&self.path, json) {
            eprintln!(
                "oxe: OXE_PF_TRACE write '{}' failed: {e}",
                self.path.display()
            );
        }
    }
}

/// Borrow `PfTracer` on `tid == 0` (returns `None` on worker threads or when `OXE_PF_TRACE` is unset).
#[inline]
#[allow(clippy::mut_from_ref)]
fn pf_tracer_mut(pf: &Pf, tid: usize) -> Option<&mut PfTracer> {
    if tid != 0 {
        return None;
    }
    // SAFETY: mutated solely on `tid == 0`.
    unsafe { (*pf.pf_trace.get()).as_mut() }
}

/// Profile cell of thread `tid`.
#[allow(clippy::mut_from_ref)]
fn pf_prof(pf: &Pf, tid: usize) -> &mut PfProf {
    // SAFETY: cell `tid` is used only by worker `tid` during a run and by the owner between runs
    // (the engine's `pf` lock is held for both).
    unsafe { &mut *pf.prof[tid].get() }
}

/// The work counter of this thread's next dynamic step (every thread runs the same sequence
/// of steps, so step i means the same work list on every thread).
fn step_ctr<'p>(pf: &'p Pf, ts: &mut PfThread) -> &'p AtomicUsize {
    let c = &pf.ctrs[ts.step].0;
    ts.step += 1;
    c
}

/// This thread's indices of 0..n in one row-wise step: its fixed share, or (PF_DYN_SPLIT) chunks of
/// `grain` indices taken from the step's shared counter until none is left.
struct Share<'p> {
    ctr: Option<&'p AtomicUsize>,
    n: usize,
    grain: usize,
    cur: usize,
    end: usize,
}
impl Iterator for Share<'_> {
    type Item = usize;
    #[inline]
    fn next(&mut self) -> Option<usize> {
        if self.cur >= self.end {
            let c = self.ctr?.fetch_add(self.grain, Relaxed);
            if c >= self.n {
                self.ctr = None;
                return None;
            }
            self.cur = c;
            self.end = (c + self.grain).min(self.n);
        }
        self.cur += 1;
        Some(self.cur - 1)
    }
}
/// See [`Share`]. Takes one step counter in both modes (every thread calls it in the same order).
fn share<'p>(pf: &'p Pf, ts: &mut PfThread, n: usize, grain: usize, tid: usize) -> Share<'p> {
    let ctr = step_ctr(pf, ts);
    if pf.dyn_split.load(Relaxed) {
        Share {
            ctr: Some(ctr),
            n,
            grain: grain.max(1),
            cur: 0,
            end: 0,
        }
    } else {
        let r = split(n, tid, pf.nth);
        Share {
            ctr: None,
            n,
            grain: 1,
            cur: r.start,
            end: r.end,
        }
    }
}

fn split(n: usize, tid: usize, nth: usize) -> Range<usize> {
    n * tid / nth..n * (tid + 1) / nth
}

/// LONG-CTX: context-sized bytes of one prefill thread's scratch (`PfThread` akq / ap16 tiles
/// and kq / p16 / wp / mask rows) at capacity `n_ctx` (>= head_chunk, ff_exp, n_expert, as at
/// every real context); the same expressions as [`Pf::new`]. PREFILL-LONG: with fa2 units beyond
/// `cut` (PFA_MIN_KV, or the PREFILL-POLICY auto cutoff) the rows and tiles hold at most `cut`
/// positions and the fa2 unit scratch (O(chunk)) is added, so the result stops growing with the
/// context beyond the cutoff.
///
/// v0.1.4 PFG: with pfg units (`path.kernel` Pfg) the unit scratch is the pfg one
/// ([`pfattn::Scratch::bytes_pfg`], sized for the largest unit any parameters ask for).
pub(super) fn pf_ctx_bytes(
    d: &ModelDesc,
    n_ctx: usize,
    att_tt: usize,
    path: pfattn::PfPath,
) -> usize {
    let cut = path.cut_opt();
    let cap = pf_scratch_cap(n_ctx, cut);
    let group = d.n_head / d.n_head_kv;
    let tile = att_tt * group * (cap + ATT_PAD);
    let f = match path.kernel {
        pfattn::PfKernel::Tiled => 0,
        pfattn::PfKernel::Pfg => pfattn::Scratch::bytes_pfg(d.head_dim, group),
        pfattn::PfKernel::Fa2 | pfattn::PfKernel::Fa2x => {
            pfattn::Scratch::bytes(att_tt * group, d.head_dim)
        }
    };
    tile * (4 + 2) + cap * 4 + (cap + d.head_dim) * 2 + cap * 4 + cap * 4 + f
}

/// Positions of the context-sized prefill thread scratch (see `Pf::cap`).
/// Under fa2 (`cut` Some) the capacity is the cutoff (or n_ctx when that is smaller: then no unit
/// exceeds it):
/// `Pf::cap` is what the attention compares a unit's n_kv with.
pub(super) fn pf_scratch_cap(n_ctx: usize, cut: Option<usize>) -> usize {
    cut.map_or(n_ctx, |c| n_ctx.min(c))
}

fn max_act(k: usize) -> usize {
    ActType::Q8K
        .bytes(k.div_ceil(QK_K) * QK_K)
        .max(ActType::Q8_0.bytes(k.div_ceil(32) * 32))
}

impl Pf {
    #[cfg(feature = "npu-prefill")]
    pub(super) fn prepare_copy_verify(&mut self, nth: usize, n: usize) -> bool {
        if self.nth != nth || self.ub < n {
            return false;
        }
        // All counters beyond the last pass's high-water mark are still
        // zero. Clear only the cache lines that the preceding job used.
        let mut used = 0;
        for t in &mut self.th {
            let thread = t.get_mut();
            used = used.max(std::mem::take(&mut thread.step));
        }
        for c in &self.ctrs[..used] {
            c.store(0, Relaxed);
        }
        *self.pf_trace.get_mut() = None;
        true
    }

    pub(super) fn written_ctx_bytes(&self, d: &ModelDesc, path: pfattn::PfPath) -> usize {
        if self.written_cap == 0 {
            return 0;
        }
        self.nth
            .saturating_mul(pf_ctx_bytes(d, self.written_cap, self.att_tt, path))
    }

    /// `n_ctx`: positions of the context-sized thread scratch ([`pf_scratch_cap`]); `fa2`: also
    /// the fa2 unit scratch (the caller passes the capped size then).
    #[allow(clippy::too_many_arguments)]
    fn new(
        d: &ModelDesc,
        ub: usize,
        nth: usize,
        n_ctx: usize,
        head_chunk: usize,
        mask: u32,
        kv: KvType,
        reference: bool,
        fa2: bool,
        pfg: bool,
    ) -> Pf {
        #[cfg(not(feature = "f32-reference"))]
        let _ = reference;
        let att_tt = att_tt_want(d, mask);
        let att_w = d.n_head * d.head_dim;
        let nch = d.ssm_conv_channels();
        // Both scheduling paths share the primary table. The regular CPU
        // path uses at most two gate/up jobs per expert.
        let per_expert = if cfg!(feature = "npu-prefill") {
            d.ff_exp.div_ceil(TAIL_CU).max(2) + d.n_embd.div_ceil(TAIL_CU)
        } else {
            2 + d.n_embd.div_ceil(DOWN_CU)
        };
        let unit_capacity = d
            .n_expert
            .checked_mul(per_expert)
            .expect("MoE unit capacity");
        let ku = d.n_expert_used;
        // the shared expert's FFN row, or the dense FFN's (a model has one of the two)
        let ffs = d.ff_shexp.max(d.ff_dense);
        let wide = d
            .n_embd
            .max(d.ssm_d_inner)
            .max(att_w)
            .max(ffs)
            .max(d.ff_exp);
        let hv = d.ssm_head_v_dim();
        Pf {
            ub,
            nth,
            att_tt,
            mask: std::sync::atomic::AtomicU32::new(0),
            lub: AtomicUsize::new(UBATCH),
            dyn_split: std::sync::atomic::AtomicBool::new(false),
            cap: n_ctx,
            written_cap: 0,
            fa2,
            fa2x: AtomicUsize::new(0),
            pfg,
            pfgp: AtomicUsize::new(0),
            attn_nth: AtomicUsize::new(nth),
            x: Sb::new(ub * d.n_embd),
            x1: Sb::new(ub * d.n_embd),
            xn: Sb::new(ub * d.n_embd),
            act_k: Sb::new(ub * ActType::Q8K.bytes(wide)),
            act_0: Sb::new(ub * ActType::Q8_0.bytes(wide)),
            actr: Sb::new(ub * max_act(d.n_embd)),
            qkv: Sb::new(ub * nch.max(2 * att_w)),
            conv: Sb::new(ub * nch),
            z: Sb::new(ub * d.ssm_d_inner),
            alpha: Sb::new(ub * d.ssm_n_vheads),
            beta: Sb::new(ub * d.ssm_n_vheads),
            gate: Sb::new(ub * d.ssm_n_vheads),
            beta_s: Sb::new(ub * d.ssm_n_vheads),
            o: Sb::new(ub * d.ssm_d_inner.max(att_w)),
            kr: Sb::new(ub * d.n_head_kv * d.head_dim),
            vr: Sb::new(ub * d.n_head_kv * d.head_dim),
            qf: Sb::new(ub * att_w),
            q16: Sb::new(ub * att_w),
            q8: Sb::new(if kv.k8() {
                ub * d.n_head * kv8::row_bytes(d.head_dim)
            } else {
                0
            }),
            rope: Sb::new(ub * d.head_dim * (1 + usize::from(d.is_gemma()))),
            router: Sb::new(ub * d.n_expert),
            probs: Sb::new(ub * d.n_expert),
            ids: Sb::new(ub * ku),
            w: Sb::new(ub * ku),
            sg: Sb::new(ub),
            shg: Sb::new(ub * ffs),
            shu: Sb::new(ub * ffs),
            shh: Sb::new(ub * ffs),
            sh_act: Sb::new(ub * max_act(ffs)),
            g: Sb::new(ub * ku * d.ff_exp),
            u: Sb::new(ub * ku * d.ff_exp),
            hq: Sb::new(ub * ku * max_act(d.ff_exp)),
            #[cfg(feature = "f32-reference")]
            href: Sb::new(if reference { ub * ku * d.ff_exp } else { 0 }),
            dn: Sb::new(ub * ku * (d.n_embd + DN_PAD)),
            sdn: Sb::new(ub * d.n_embd),
            off: Sb::new(d.n_expert + 1),
            order: Sb::new(ub * ku),
            units: Sb::new(unit_capacity),
            n_units: [
                sched::Padded(AtomicUsize::new(0)),
                sched::Padded(AtomicUsize::new(0)),
            ],
            off_b: Sb::new(d.n_expert + 1),
            order_b: Sb::new(ub * ku),
            #[cfg(feature = "npu-prefill")]
            units_b: Sb::new(unit_capacity),
            #[cfg(feature = "npu-prefill")]
            n_units_b: [
                sched::Padded(AtomicUsize::new(0)),
                sched::Padded(AtomicUsize::new(0)),
            ],
            #[cfg(feature = "npu-prefill")]
            npu_moe_plans: [UnsafeCell::new(None), UnsafeCell::new(None)],
            #[cfg(feature = "npu-prefill")]
            npu_moe_pack_err: [sched::Padded::default(), sched::Padded::default()],
            #[cfg(feature = "npu-prefill")]
            npu_moe_unpack_err: [sched::Padded::default(), sched::Padded::default()],
            #[cfg(feature = "npu-prefill")]
            npu_moe_ok: [sched::Padded::default(), sched::Padded::default()],
            #[cfg(feature = "npu-prefill")]
            order_pos: Sb::new(ub * ku),
            #[cfg(feature = "npu-prefill")]
            order_pos_b: Sb::new(ub * ku),
            #[cfg(feature = "npu-prefill")]
            npu_moe_wave_yoff: [Sb::new(d.n_expert), Sb::new(d.n_expert)],
            #[cfg(feature = "npu-prefill")]
            npu_moe_hmx_exp: [Sb::new(d.n_expert), Sb::new(d.n_expert)],
            #[cfg(feature = "npu-prefill")]
            npu_moe_x_inited: [sched::Padded::default(), sched::Padded::default()],
            #[cfg(feature = "npu-prefill")]
            npu_moe_shexp_acc: [sched::Padded::default(), sched::Padded::default()],
            #[cfg(feature = "npu-prefill")]
            npu_moe_finalized: [sched::Padded::default(), sched::Padded::default()],
            argmax: Sb::new(nth * 16),
            hid: Sb::new(ub * d.n_embd),
            ctrs: (0..(d.n_layer * 512).max(16384))
                .map(|_| sched::Padded(AtomicUsize::new(0)))
                .collect(),
            th: (0..nth)
                .map(|_| {
                    UnsafeCell::new(PfThread {
                        akq: vec![0.0; att_tt * (d.n_head / d.n_head_kv) * (n_ctx + ATT_PAD)],
                        ap16: vec![0; att_tt * (d.n_head / d.n_head_kv) * (n_ctx + ATT_PAD)],
                        ast: vec![0; att_tt * (d.n_head / d.n_head_kv) * d.head_dim * 4],
                        aot: vec![0.0; att_tt * (d.n_head / d.n_head_kv) * d.head_dim],
                        tile: vec![0; 4 * max_act(wide)],
                        tmp: vec![0.0; 4 * MMID_COLS],
                        xpack: Vec::new(),
                        xrows: Vec::new(),
                        xout: Vec::new(),
                        kq: vec![0.0; n_ctx.max(head_chunk).max(d.ff_exp).max(QK_K)],
                        p16: vec![0; n_ctx + d.head_dim],
                        wp: vec![0.0; n_ctx.max(d.n_expert)],
                        mask: vec![0.0; n_ctx],
                        aout: vec![0.0; d.head_dim],
                        gsig: vec![0.0; d.head_dim],
                        delta: vec![0.0; hv],
                        gout: vec![0.0; hv],
                        tmpn: vec![0.0; hv.max(d.head_dim)],
                        zs: vec![0.0; hv],
                        iscr: vec![0; d.n_expert],
                        kv8s: if kv.any8() {
                            Kv8Scratch::new(kv, d.head_dim, att_tt * (d.n_head / d.n_head_kv))
                        } else {
                            Kv8Scratch::empty()
                        },
                        fa2: if pfg {
                            pfattn::Scratch::new_pfg(d.head_dim, d.n_head / d.n_head_kv)
                        } else if fa2 {
                            pfattn::Scratch::new(att_tt * (d.n_head / d.n_head_kv), d.head_dim)
                        } else {
                            pfattn::Scratch::empty()
                        },
                        #[cfg(feature = "npu-prefill")]
                        moe_acc: if d.has_moe_ffn() {
                            vec![0.0; d.n_embd]
                        } else {
                            Vec::new()
                        },
                        #[cfg(feature = "npu-prefill")]
                        moe_rollback_end: 0,
                        step: 0,
                        m2_weight: 0,
                    })
                })
                .collect(),
            prof: (0..nth)
                .map(|_| UnsafeCell::new(PfProf::default()))
                .collect(),
            pf_trace: UnsafeCell::new(None),
            pf_trace_max_n: AtomicUsize::new(0),
            #[cfg(feature = "npu-prefill")]
            dual_prefetch_next: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

/// A dense projection: out[t*os + c] = W[c] . x[t] (+ add[t*os + c]).
#[derive(Clone, Copy)]
struct Dense {
    w: WeightRef,
    #[cfg(feature = "npu-prefill")]
    npu: bool,
    /// f32 input rows (stride w.k) for F32 weights
    xin: *const f32,
    /// activation rows in the forward_mul_mat layout for quantised weights
    act: *const u8,
    out: *mut f32,
    os: usize,
    add: *const f32,
    /// full 4-row groups go through the multi-token tile GEMM (same bits; `PF_TILE_DENSE`)
    tile: bool,
    /// weight rows per work unit (`CU`; 8 for F32 weights with `PF_F32_CU8`)
    cu: usize,
}

#[cfg(feature = "npu-prefill")]
fn moe_tail_ranges(start: usize, rows: usize, triple: bool, min_rows: usize) -> [Rows; 2] {
    let split = (rows / 2) / 32 * 32;
    let first = if triple && split >= min_rows.max(32) {
        split
    } else {
        rows
    };
    [
        Rows {
            r0: start,
            n: first,
        },
        Rows {
            r0: start + first,
            n: rows - first,
        },
    ]
}

#[cfg(all(test, feature = "npu-prefill"))]
#[test]
fn triple_tail_preserves_rows_and_tile_boundaries() {
    for (rows, enabled, expected) in [
        (2048, true, 1024),
        (2049, true, 1024),
        (255, true, 255),
        (2048, false, 2048),
    ] {
        let [b, c] = moe_tail_ranges(2048, rows, enabled, 128);
        assert_eq!(
            (b.r0, b.n, c.r0, c.n),
            (2048, expected, 2048 + expected, rows - expected)
        );
    }
}

/// Compute microbatch `uA` token count for DualPipe prefill.
///
/// On fresh causal prefills (`p0 == 0 && n >= 1536`), `uB` attends to ~3x more KV tokens than `uA`
/// under a 50/50 split; biasing `uA` larger (5/8 for `nanbeige`, 9/16 for `minicpm5_moe`, aligned
/// to 64 when `vk_active` else 32) balances `uA` HMX FFN time against `uB` Adreno attention time.
/// Falls back to balanced 50/50 whenever `p0 > 0`, `n < 1536`, or the biased split exceeds staging.
#[cfg(feature = "npu-prefill")]
pub(crate) fn compute_dual_na(
    arch: &str,
    n: usize,
    p0: usize,
    vk_active: bool,
    npu: Option<&crate::npu_prefill::Prefill>,
) -> usize {
    let align = if vk_active && n >= 256 { 64 } else { 32 };
    let mask = !(align - 1);
    let mut balanced = (n / 2) & mask;
    // Prevent `n_b = n - balanced` from crossing a 2048-token HMX staging boundary (e.g.
    // `n = 4088` with 64-alignment: `1984 + 2104` -> `2048 + 2040`) when rounding up by one
    // alignment quantum keeps both halves `<= max_half`!
    if let Some(p) = npu {
        let max_half = if arch == "minicpm5_moe" {
            p.out_bytes() / 16384
        } else {
            p.max_rows() / 2
        };
        if max_half >= align && n.saturating_sub(balanced) > max_half {
            let up = (balanced + align).min(n.saturating_sub(p.min_rows()));
            if up <= max_half && n.saturating_sub(up) <= max_half {
                balanced = up;
            }
        }
    }
    if p0 == 0 && n >= 1536 {
        let biased = match arch {
            "nanbeige" => ((n * 5) / 8) & mask,
            "minicpm5_moe" => ((n * 9) / 16) & mask,
            _ => balanced,
        };
        if biased != balanced {
            let fits = npu.is_some_and(|p| {
                let nb = n.saturating_sub(biased);
                if arch == "nanbeige" {
                    p.dense_dual_fits(biased, nb)
                } else {
                    // Wave 10: MiniCPM5 gated `Q + Gate` (`biased * 32 * 128 * 2 * 2 = biased * 16384`)
                    // lives inside `act[0]` (`16 MiB` -> max `1024` tokens). Keep balanced `1024/1024`
                    // when `OXN_OP_ATTN` is enabled so zero-copy `Attn -> out_proj` fits `act[0]`.
                    let attn_q_ok =
                        !p.attn_enabled() || biased.saturating_mul(16384) <= p.act_bytes();
                    attn_q_ok && biased >= p.min_rows() && nb >= p.min_rows() && n <= p.max_rows()
                }
            });
            if fits {
                return biased;
            }
        }
    }
    balanced
}

/// Minimum total KV length (`p0 + n`) for single-batch hybrid Adreno GPU + Oryon CPU KV-head
/// split under `OXE_VK_ATTN=auto` (e.g. MiniCPM5 1K `n=983, H_kv=2` -> `1 GPU + 1 CPU`,
/// Nanbeige Pass-1 tail `n=352..1024, H_kv=8` -> `5 GPU + 3 CPU`).
const VK_HYBRID_AUTO_MIN_KV: usize = 512;
/// Minimum query token count (`n`) for hybrid GPU + CPU KV-head split so GPU dispatch overhead
/// is amortized across enough query tiles.
const VK_HYBRID_MIN_N: usize = 256;

/// Number of KV heads (`0..gpu_kvh`) assigned to Adreno GPU in strictly lossless hybrid GPU + CPU
/// KV-head split prefill; the remaining `gpu_kvh..h_kv` KV heads execute concurrently on all `nth`
/// Oryon CPU threads while Adreno computes `0..gpu_kvh`.
///
/// - `h_kv < 2`: returns `None` (cannot split a single KV head).
/// - `h_kv == 2` (`MiniCPM5`): `Some(1)` (`1 GPU + 1 CPU`).
/// - `h_kv == 8` (`Nanbeige`): `Some(5)` for X Plus, `Some(4)` for X Elite.
/// - General `h_kv >= 2`: `((h_kv * 5) / 8).clamp(1, h_kv - 1)` on X Plus else
///   `(h_kv / 2).clamp(1, h_kv - 1)`.
#[cfg(test)]
#[inline]
pub(crate) fn hybrid_gpu_kvh_split(h_kv: usize, elite: bool) -> Option<usize> {
    if h_kv < 2 {
        return None;
    }
    let gpu = if !elite {
        ((h_kv * 5) / 8).clamp(1, h_kv - 1)
    } else {
        (h_kv / 2).clamp(1, h_kv - 1)
    };
    Some(gpu)
}

/// Decide single-batch `pf_attention` Adreno Vulkan KV-head assignment:
/// - `None`: skip Vulkan and run CPU attention.
/// - `Some(k)` with `k == h_kv`: full GPU (`0..h_kv`).
/// - `Some(k)` with `1 <= k < h_kv`: hybrid GPU (`0..k`) || CPU (`k..h_kv`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn single_batch_vk_gpu_kvh(
    vk_mode: crate::vk_attn::VkAttnMode,
    vk_allow_auto: bool,
    can_cpu_tiled: bool,
    hd: usize,
    group: usize,
    h_kv: usize,
    n: usize,
    n_kv: usize,
    elite: bool,
) -> Option<usize> {
    if hd != crate::vk_attn::VK_ATTN_HD || !crate::vk_attn::is_supported_group(group) {
        return None;
    }
    let eligible_hybrid = can_cpu_tiled
        && n >= VK_HYBRID_MIN_N
        && n_kv >= VK_HYBRID_AUTO_MIN_KV
        && match vk_mode {
            crate::vk_attn::VkAttnMode::Off => false,
            crate::vk_attn::VkAttnMode::On => true,
            crate::vk_attn::VkAttnMode::Auto => vk_allow_auto,
        };
    if eligible_hybrid {
        if let Some(gpu_kvh) = hybrid_gpu_kvh_split(h_kv, elite) {
            return Some(gpu_kvh);
        }
    }
    if vk_mode.should_try(n_kv, hd, group, vk_allow_auto) {
        Some(h_kv)
    } else {
        None
    }
}

/// Strictly lossless Adreno GPU + Oryon CPU work-split plan for dense prefill attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VkSplitPlan {
    /// Full GPU for all query rows `[0..n)` and all KV heads `[0..h_kv)`.
    FullGpu,
    /// KV-head split (test-only harness override): Adreno GPU computes KV heads `[0..gpu_kvh)`,
    /// Oryon CPU computes `[gpu_kvh..h_kv)`.
    #[cfg(test)]
    HeadSplit { gpu_kvh: usize },
    /// Token-range (query-row) split: Adreno GPU computes query rows `[0..q_gpu)` (all KV heads,
    /// preserving full zero-copy `Q`/`Out`/`Gate` imports and persistent append-only Q8 KV!),
    /// and Oryon CPU computes `[q_gpu..n)` concurrently. Each query row's softmax is 100%
    /// independent (0-ULP bit-exact vs full GPU on `[0..q_gpu)` and full CPU on `[q_gpu..n)`).
    TokenSplit { q_gpu: usize },
}

/// Auto-tune bit-exact causal token-range split `q_gpu` in `[align..=n_q - align]` so Adreno GPU
/// (`[0..q_gpu)`) and Oryon CPU (`[q_gpu..n_q)`) finish at the same wall-clock instant.
///
/// Causal attention FLOPs for query row `t` at position `pos0 + t` scale with `(pos0 + t + 1)`, so:
///   `W_total = n_q * pos0 + n_q * (n_q + 1) / 2`
///   `W_gpu(q) = q * pos0 + q * (q + 1) / 2 = (gpu_permille / 1000) * W_total`.
/// Default `gpu_permille`: `625` on X Plus (Adreno X1-45 0.48 TF vs 8c Oryon 0.29 TF ->
/// 62.3% GPU) and `680` on X Elite (12c X Elite + Adreno X1-85).
#[inline]
pub(crate) fn hybrid_gpu_token_split(
    n_q: usize,
    pos0: usize,
    elite: bool,
    gpu_permille_override: Option<usize>,
) -> Option<usize> {
    let permille = gpu_permille_override
        .unwrap_or(if !elite { 625 } else { 680 })
        .clamp(100, 950);
    hybrid_gpu_token_split_aligned(n_q, pos0, permille, 16)
}

#[inline]
fn hybrid_gpu_token_split_aligned(
    n_q: usize,
    pos0: usize,
    permille: usize,
    req_align: usize,
) -> Option<usize> {
    if n_q < 64 {
        return None;
    }
    let align = if req_align >= 64 && n_q >= 128 {
        64
    } else if req_align >= 32 && n_q >= 128 {
        32
    } else {
        16
    };
    let permille = permille.clamp(1, 999);
    let n_f = n_q as f64;
    let p_f = pos0 as f64;
    let w_total = n_f * p_f + 0.5 * n_f * (n_f + 1.0);
    let w_target = w_total * (permille as f64 / 1000.0);
    // Solve q^2 + (2*pos0 + 1)*q - 2*w_target = 0
    let b = 2.0 * p_f + 1.0;
    let disc = (b * b + 8.0 * w_target).max(0.0);
    let q_exact = 0.5 * (-b + disc.sqrt());
    let mask = !(align - 1);
    let half_align = (align / 2) as f64;
    let q_aligned =
        (((q_exact + half_align) as usize) & mask).clamp(align, n_q.saturating_sub(align));
    if q_aligned == 0 || q_aligned >= n_q {
        None
    } else {
        Some(q_aligned)
    }
}

/// Decide single-batch `pf_attention` Adreno Vulkan split strategy:
/// - `None`: skip Vulkan and run CPU attention.
/// - `Some(VkSplitPlan::TokenSplit { q_gpu })`: causal FLOP-balanced query-row split (all KV heads
///   on GPU for `[0..q_gpu)` || CPU for `[q_gpu..n)` — works for `H_kv = 2` MiniCPM5 and `H_kv = 8`
///   Nanbeige while preserving full zero-copy `Q`/`Out`/`Gate` and persistent Q8 KV!).
/// - `Some(VkSplitPlan::FullGpu)`: full GPU for smaller `n` or non-tiled fallback.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn single_batch_vk_split(
    vk_mode: crate::vk_attn::VkAttnMode,
    vk_allow_auto: bool,
    can_cpu_tiled: bool,
    hd: usize,
    group: usize,
    _h_kv: usize,
    n: usize,
    pos0: usize,
    nth: usize,
) -> Option<VkSplitPlan> {
    let n_kv = pos0 + n;
    if hd != crate::vk_attn::VK_ATTN_HD || !crate::vk_attn::is_supported_group(group) {
        return None;
    }
    let eligible_hybrid = can_cpu_tiled
        && n >= VK_HYBRID_MIN_N
        && n_kv >= VK_HYBRID_AUTO_MIN_KV
        && match vk_mode {
            crate::vk_attn::VkAttnMode::Off => false,
            crate::vk_attn::VkAttnMode::On => true,
            crate::vk_attn::VkAttnMode::Auto => vk_allow_auto,
        };
    if eligible_hybrid {
        if let Some(q_gpu) = hybrid_gpu_token_split(n, pos0, is_adreno_x1_85_host(nth), None) {
            return Some(VkSplitPlan::TokenSplit { q_gpu });
        }
    }
    if vk_mode.should_try(n_kv, hd, group, vk_allow_auto) {
        Some(VkSplitPlan::FullGpu)
    } else {
        None
    }
}

#[cfg(feature = "npu-prefill")]
#[inline]
fn parse_dual_permille_env(key: &str) -> Option<usize> {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|v| v.min(1000))
}

#[cfg(any(test, feature = "npu-prefill"))]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dual_ub_gpu_token_split_with_override(
    n_b: usize,
    pos0_b: usize,
    elite: bool,
    is_dense_ffn: bool,
    group: usize,
    _is_q8: bool,
    force_vk_dual_cpu: bool,
    env_override: Option<usize>,
) -> Option<usize> {
    if force_vk_dual_cpu {
        return None;
    }
    if let Some(p) = env_override {
        if p == 0 {
            return Some(0);
        }
        if p >= 1000 {
            return None;
        }
        return hybrid_gpu_token_split_aligned(n_b, pos0_b, p, 16);
    }
    if n_b < VK_HYBRID_MIN_N || pos0_b + n_b < 1536 {
        return None;
    }
    // Calibrated per GQA/arch for 2-SP X1-45 (X Plus) vs 6-SP X1-85 (X Elite):
    // - MiniCPM5 (MoE / GQA=16): 850 (X Plus) / 900 (X Elite) — Oryon is busy with uA MoE, so keeping
    //   ~85% of uB attention on Adreno avoids adding serial CPU attention onto the critical path
    //   (empirically 451.2 tok/s / 531.1 tok/s 2K chunk vs 412.1 at 550!).
    // - Nanbeige (Dense GQA=6):  580 (X Plus) / 680 (X Elite) — empirical global optimum (334 / 427 2K).
    let permille = if !is_dense_ffn || group >= 16 {
        if !elite {
            850
        } else {
            900
        }
    } else if !elite {
        580
    } else {
        680
    };
    hybrid_gpu_token_split_aligned(n_b, pos0_b, permille, 16)
}

/// Decide DualPipe `uB` (`slot 1`) bit-exact token-range split (`0..q_gpu_b` on Adreno ||
/// `q_gpu_b..n_b` on Oryon CPU right after `uA FFN` completes) for long 2K+ chunks where Adreno
/// `uB` attention exceeds `uA FFN` time. Supports `OXE_VK_DUAL_UB_PERMILLE` (`0..=1000`).
/// Returns `None` for full-GPU (`q_gpu_b = n_b`), `Some(0)` for full-CPU override, or
/// `Some(q_gpu_b)` with `0 < q_gpu_b < n_b`.
#[cfg(feature = "npu-prefill")]
#[inline]
pub(crate) fn dual_ub_gpu_token_split(
    n_b: usize,
    pos0_b: usize,
    nth: usize,
    is_dense_ffn: bool,
    group: usize,
    is_q8: bool,
    force_vk_dual_cpu: bool,
) -> Option<usize> {
    dual_ub_gpu_token_split_with_override(
        n_b,
        pos0_b,
        is_adreno_x1_85_host(nth),
        is_dense_ffn,
        group,
        is_q8,
        force_vk_dual_cpu,
        parse_dual_permille_env("OXE_VK_DUAL_UB_PERMILLE"),
    )
}

/// Classify whether a Linux device-tree `compatible` string identifies a 6-SP+ high-throughput
/// Adreno GPU SoC (Snapdragon X Elite `qcom,x1e*` / X2 `qcom,x2*`, Adreno X1-85 / X2) versus
/// a 2-SP/3-SP Adreno X1-45 SoC (Snapdragon X Plus `qcom,x1p*`).
/// Returns `Some(true)` for X1-85/X2 class, `Some(false)` for X1-45 class, or `None` when
/// the device-tree string does not name a known Snapdragon X SKU.
#[cfg(any(test, target_os = "linux"))]
pub(crate) fn classify_adreno_x1_85_from_dt_compatible(compat: &str) -> Option<bool> {
    for entry in compat.split('\0') {
        let s = entry.trim().to_ascii_lowercase();
        if s.starts_with("qcom,x1e") || s.starts_with("qcom,x2") {
            return Some(true);
        }
        if s.starts_with("qcom,x1p") {
            return Some(false);
        }
    }
    None
}

/// Select the wide split only above eight workers, even on X1-85.
/// The eight-worker team uses the measured narrow split (Snapdragon X Elite
/// Adreno X1-85 or newer), detected once from `/proc/device-tree/compatible` (`qcom,x1e*` vs
/// `qcom,x1p*`) with fallback to `nth > 8` when device-tree metadata is unavailable.
#[cfg(target_os = "linux")]
#[inline]
pub fn is_adreno_x1_85_host(nth: usize) -> bool {
    static DT_X1_85: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let dt = *DT_X1_85.get_or_init(|| {
        let bytes = std::fs::read("/proc/device-tree/compatible").ok()?;
        let text = String::from_utf8_lossy(&bytes);
        classify_adreno_x1_85_from_dt_compatible(&text)
    });
    nth > 8 && dt.unwrap_or(true)
}

#[cfg(not(target_os = "linux"))]
pub fn is_adreno_x1_85_host(nth: usize) -> bool {
    nth > 8
}

/// Frontier C: Auto-tuned GPU/HMX DualPipe attention policy for `NpuAttnMode::Auto`.
///
/// Returns `true` when `DualAttnPlan::Legacy` (100% Adreno Vulkan GPU attention concurrent
/// with Hexagon HMX FFN) beats HMX attention for this layer & context length:
/// - Dense FFN (`group < 16`, e.g. Nanbeige4.3-3B): short context `< 2048` (W8A8) / `< 4096`
///   (strict) or Wave 10A (`!attn_v2`), where HMX is already saturated by `ffn_swiglu`.
/// - MoE / high-GQA (e.g. MiniCPM5-15B-A2.5B): on 12-core Snapdragon X Elite (6-SP Adreno
///   X1-85, 3x the shader throughput of 2-SP X1-45), offloading 100% of attention to Adreno
///   X1-85 up to `n_kv <= 4096` hides attention completely behind Wave 13A/13B HMX MoE
///   (`939.7 -> 978.2 tok/s`, `+4.1%` / `-284.7 ms` vs HMX attention). Beyond `4096` tokens,
///   quadratic attention outgrows linear MoE and transitions smoothly to 3-way `NpuHybrid`.
///   On 8-core Snapdragon X Plus (2-SP Adreno X1-45), `NpuHybrid` wins across all contexts.
#[cfg(any(test, feature = "npu-prefill"))]
#[inline]
pub(crate) const fn dual_attn_auto_prefers_legacy_gpu(
    is_x1_85: bool,
    is_dense_ffn: bool,
    gqa_group: usize,
    attn_v2: bool,
    w8a8_active: bool,
    n_kv: usize,
) -> bool {
    if is_dense_ffn && gqa_group < 16 {
        let v2_min_kv = if w8a8_active { 2048 } else { 4096 };
        !(attn_v2 && n_kv >= v2_min_kv)
    } else {
        // Keep MoE `NpuAttnMode::Auto` on `NpuHybrid` on both 12c X Elite and 8c X Plus:
        // live 12c X Elite verification showed `NpuHybrid` preserves 8/8 bit-exact Wave 13A
        // greedy parity and beats full Adreno offload at 4K (753.36 vs 734.63 tok/s).
        // Explicit Adreno offload remains available via `OXE_NPU_ATTN_HYBRID_GPU_PERMILLE=1000`.
        let _ = is_x1_85;
        false
    }
}

/// Wave 10 resolved attention execution plan for one layer of `pf_layer_dual`.
#[cfg(feature = "npu-prefill")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DualAttnPlan {
    /// Legacy Wave 4/9 path (Adreno `vk_attn` + Oryon CPU tail, or CPU-only when `!vk_dual`).
    Legacy,
    /// Mode 1 (`only`): 100% Hexagon HMX FlashAttention-2 with zero-copy single-ioctl
    /// `BatchOp::Attn(ATTN_F_OUT_HMX_TILES) -> BatchOp::Gemm(out_proj)`!
    NpuOnly,
    /// Mode 2 (`hybrid`): 3-way `HMX || Adreno || CPU` DualPipe.
    /// - `uA`: Adreno `[0..q_gpu_a)`, and either Oryon CPU `[q_gpu_a..n_a)` (`ua_use_cpu_tail`,
    ///   hidden inside `uB FFN` on Dense FFN models!) or Hexagon HMX `[q_gpu_a..n_a)`.
    /// - `uB`: Adreno `[0..q_gpu_b)` || Oryon CPU `[q_gpu_b..q_gpu_b + q_cpu_b)` (both hidden
    ///   inside `uA FFN`!), then Hexagon HMX `OXN_OP_ATTN` sweeps `[q_gpu_b + q_cpu_b..n_b)`!
    NpuHybrid {
        q_gpu_a: usize,
        q_gpu_b: usize,
        q_cpu_b: usize,
        ua_use_cpu_tail: bool,
    },
}

/// Compute `(q_gpu_a, q_gpu_b, q_cpu_b, ua_use_cpu_tail)` token-range splits for Wave 10 Mode 2
/// (`hybrid`: 3-way `Adreno || Oryon-CPU || Hexagon-HMX` DualPipe).
///
/// - On MoE (`MiniCPM5`), Oryon CPU is busy with `uA MoE` (`moe_tail` + staging), so `q_cpu_b = 0`:
///   - Wave 10A (`!attn_v2`): Adreno runs `70-75%` of `uB` during `uA MoE`, HMX sweeps `25-30%`.
///   - Wave 10B (`attn_v2`, `2.23x` faster gated HMX attention: `18.75 ms` for 2048): Adreno takes
///     `50%` (2-SP X1-45) / `60%` (6-SP X1-85) so GPU finishes strictly inside `uA MoE`
///     with zero wait while Wave 10B HMX sweeps the remaining `40-50%` in `~5-7 ms`!
/// - On Dense FFN (`Nanbeige`), Oryon CPU is completely free during `ffn_swiglu_uA` (`~28 ms`),
///   so Adreno AND Oryon CPU BOTH run in parallel with `ffn_swiglu_uA` for free, leaving the tail
///   for Hexagon HMX (`Wave 10B KV_Q8` `1.89x` faster -> larger HMX share `30-35%`).
#[cfg(feature = "npu-prefill")]
#[allow(clippy::too_many_arguments)]
#[inline]
#[expect(clippy::manual_is_multiple_of)]
fn dual_npu_hybrid_splits(
    n_a: usize,
    n_b: usize,
    p0: usize,
    elite: bool,
    is_dense_ffn: bool,
    group: usize,
    attn_v2: bool,
    ub_override: Option<usize>,
    ua_override: Option<usize>,
    cpu_override: Option<usize>,
) -> (usize, usize, usize, bool) {
    let is_moe_like = !is_dense_ffn || group >= 16;
    let default_ub_p = if is_moe_like {
        if attn_v2 {
            if !elite {
                500
            } else {
                600
            }
        } else if !elite {
            700
        } else {
            750
        }
    } else if attn_v2 {
        if !elite {
            350
        } else {
            450
        }
    } else if !elite {
        400
    } else {
        500
    };
    let ub_p = ub_override.unwrap_or(default_ub_p);
    let ub_align = if n_b >= 128 { 32 } else { 16 };
    let q_gpu_b = if ub_p == 0 {
        0
    } else if ub_p >= 1000 {
        n_b
    } else {
        hybrid_gpu_token_split_aligned(n_b, p0 + n_a, ub_p, ub_align).unwrap_or(0)
    };
    // Optional Oryon CPU middle slice `[q_gpu_b .. q_gpu_b + q_cpu_b)` hidden inside `ffn_swiglu_uA`.
    let default_cpu_p = if !is_moe_like && ua_override.is_none() && n_b >= 256 {
        if attn_v2 {
            300
        } else {
            350
        }
    } else {
        0
    };
    let cpu_p = cpu_override.unwrap_or(default_cpu_p);
    let q_cpu_b = if cpu_p > 0 && q_gpu_b < n_b && ub_p + cpu_p < 990 {
        let gpu_plus_cpu =
            hybrid_gpu_token_split_aligned(n_b, p0 + n_a, (ub_p + cpu_p).min(950), ub_align)
                .unwrap_or(q_gpu_b);
        if gpu_plus_cpu > q_gpu_b && gpu_plus_cpu < n_b {
            gpu_plus_cpu - q_gpu_b
        } else {
            0
        }
    } else {
        0
    };
    let ua_align = if p0 % 64 == 0 && n_a >= 128 { 64 } else { 16 };
    let (q_gpu_a, ua_use_cpu_tail) = if let Some(ua_p) = ua_override {
        let qa = if ua_p == 0 {
            0
        } else if ua_p >= 1000 {
            n_a
        } else {
            hybrid_gpu_token_split_aligned(n_a, p0, ua_p, ua_align).unwrap_or(0)
        };
        (qa, false)
    } else if ub_p == 0 {
        (0, false)
    } else if ub_p >= 1000 {
        (n_a, false)
    } else if !is_moe_like && q_cpu_b > 0 {
        // Dense FFN 3-way: run `[0..q_gpu_a)` on Adreno || `[q_gpu_a..n_a)` on Oryon CPU during
        // `ffn_swiglu_uB(l-1)` (100% hidden, zero HMX attention overhead on `uA`, zero GPU stall!).
        let ua_p = if p0 == 0 { 650 } else { 550 };
        let qa = hybrid_gpu_token_split_aligned(n_a, p0, ua_p, ua_align).unwrap_or(n_a);
        (qa, qa < n_a)
    } else {
        let w_a = (n_a as f64) * (p0 as f64) + 0.5 * (n_a as f64) * ((n_a + 1) as f64);
        let w_b = (n_b as f64) * ((p0 + n_a) as f64) + 0.5 * (n_b as f64) * ((n_b + 1) as f64);
        let ua_p = if w_a > 0.0 {
            ((ub_p as f64) * (w_b / w_a)).round() as usize
        } else {
            0
        };
        let qa = if ua_p >= 960 {
            n_a
        } else if ua_p == 0 {
            0
        } else {
            hybrid_gpu_token_split_aligned(n_a, p0, ua_p.min(950), ua_align).unwrap_or(0)
        };
        (qa, false)
    };
    (q_gpu_a, q_gpu_b, q_cpu_b, ua_use_cpu_tail)
}

#[cfg(any(test, feature = "npu-prefill"))]
#[allow(clippy::too_many_arguments)]
#[inline]
#[expect(clippy::manual_is_multiple_of)]
pub(crate) fn dual_ua_gpu_token_split_with_override(
    n_a: usize,
    p0: usize,
    elite: bool,
    is_dense_ffn: bool,
    group: usize,
    is_q8: bool,
    force_vk_dual_cpu: bool,
    env_override: Option<usize>,
) -> Option<usize> {
    if force_vk_dual_cpu {
        return None;
    }
    // Align `q_gpu_a` to 64 whenever `p0 % 64 == 0 && n_a >= 128` so `(p0 + q_gpu_a) % 64 == 0`,
    // preserving lock-free concurrent `slot 0 || slot 1` persistent Q8 KV append and F16 `share_kv`.
    let align = if p0 % 64 == 0 && n_a >= 128 { 64 } else { 16 };
    let _ = is_q8;
    if let Some(p) = env_override {
        if p == 0 {
            return Some(0);
        }
        if p >= 1000 {
            return None;
        }
        return hybrid_gpu_token_split_aligned(n_a, p0, p, align);
    }
    // On Dense FFN (Nanbeige), CPU is 100% idle during `ffn_swiglu_uB`, so 3-way HMX || GPU || CPU
    // overlap starts at `p0 + n_a >= 512`. On MoE (MiniCPM5), `uA` already hides under `uB MoE`
    // at 1K (`p0 + n_a < 1024`), so split `uA` once `p0 + n_a >= 1024`.
    let min_kv_a = if is_dense_ffn {
        VK_HYBRID_AUTO_MIN_KV
    } else {
        1024
    };
    if n_a < VK_HYBRID_MIN_N || p0 + n_a < min_kv_a {
        return None;
    }
    // Calibrated per GQA/arch for 2-SP X1-45 (X Plus) vs 6-SP X1-85 (X Elite):
    // - MiniCPM5 (MoE / GQA=16): 850 (X Plus) / 900 (X Elite)
    // - Nanbeige (Dense GQA=6):  600 (X Plus) / 720 (X Elite)
    let permille = if !is_dense_ffn || group >= 16 {
        if !elite {
            850
        } else {
            900
        }
    } else if is_dense_ffn && group == 6 {
        if !elite {
            600
        } else {
            720
        }
    } else if !elite {
        640
    } else {
        760
    };
    hybrid_gpu_token_split_aligned(n_a, p0, permille, align)
}

/// Decide DualPipe `uA` (`slot 0`) bit-exact token-range split (`[0..q_gpu_a)` on Adreno GPU,
/// all KV heads `0..nkv` preserving 100% zero-copy `Q`/`Out`/`Gate` and persistent Q8 KV, ||
/// `[q_gpu_a..n_a)` on Oryon CPU). Supports `OXE_VK_DUAL_UA_PERMILLE` (`0..=1000`).
/// Returns `None` for full-GPU (`q_gpu_a = n_a`), `Some(0)` for full-CPU override, or
/// `Some(q_gpu_a)` with `0 < q_gpu_a < n_a`.
#[cfg(feature = "npu-prefill")]
#[inline]
pub(crate) fn dual_ua_gpu_token_split(
    n_a: usize,
    p0: usize,
    nth: usize,
    is_dense_ffn: bool,
    group: usize,
    is_q8: bool,
    force_vk_dual_cpu: bool,
) -> Option<usize> {
    dual_ua_gpu_token_split_with_override(
        n_a,
        p0,
        is_adreno_x1_85_host(nth),
        is_dense_ffn,
        group,
        is_q8,
        force_vk_dual_cpu,
        parse_dual_permille_env("OXE_VK_DUAL_UA_PERMILLE"),
    )
}

#[cfg(test)]
static TEST_VK_OVERRIDE_ADDRS: [AtomicUsize; 8] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];
#[cfg(test)]
static TEST_VK_OVERRIDE_VALS: [AtomicUsize; 8] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];

/// Test-only per-`Engine` override for single-batch `pf_attention` Vulkan dispatch (avoids
/// mutating process-wide `OXE_VK_ATTN` under parallel tests).
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TestVkAttnOverride {
    Off,
    GpuKvh(usize),
    TokenSplit(usize),
}

#[cfg(test)]
const TEST_VK_TOKEN_SPLIT_TAG: usize = 1usize << 30;

#[cfg(test)]
struct TestVkAttnOverrideGuard(usize);

#[cfg(test)]
impl TestVkAttnOverrideGuard {
    fn new(eng: &Engine<'_>, ov: TestVkAttnOverride) -> Self {
        let addr = eng as *const Engine<'_> as usize;
        let enc = match ov {
            TestVkAttnOverride::Off => 1usize,
            TestVkAttnOverride::GpuKvh(g) => 2usize + g,
            TestVkAttnOverride::TokenSplit(q) => TEST_VK_TOKEN_SPLIT_TAG | q,
        };
        for (i, slot) in TEST_VK_OVERRIDE_ADDRS.iter().enumerate() {
            if slot
                .compare_exchange(
                    0,
                    addr,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
                .is_ok()
            {
                TEST_VK_OVERRIDE_VALS[i].store(enc, std::sync::atomic::Ordering::Release);
                return Self(i);
            }
        }
        panic!("TEST_VK_OVERRIDE_ADDRS full");
    }
}

#[cfg(test)]
impl Drop for TestVkAttnOverrideGuard {
    fn drop(&mut self) {
        TEST_VK_OVERRIDE_VALS[self.0].store(0, std::sync::atomic::Ordering::Release);
        TEST_VK_OVERRIDE_ADDRS[self.0].store(0, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(test)]
fn test_vk_attn_override(addr: usize) -> Option<TestVkAttnOverride> {
    for (i, slot) in TEST_VK_OVERRIDE_ADDRS.iter().enumerate() {
        if slot.load(std::sync::atomic::Ordering::Acquire) == addr {
            let enc = TEST_VK_OVERRIDE_VALS[i].load(std::sync::atomic::Ordering::Acquire);
            return match enc {
                0 => None,
                1 => Some(TestVkAttnOverride::Off),
                v if (v & TEST_VK_TOKEN_SPLIT_TAG) != 0 => {
                    Some(TestVkAttnOverride::TokenSplit(v & !TEST_VK_TOKEN_SPLIT_TAG))
                }
                v => Some(TestVkAttnOverride::GpuKvh(v - 2)),
            };
        }
    }
    None
}

#[cfg(all(test, feature = "npu-prefill"))]
static TEST_FORCE_VK_DUAL_ENGINES: [AtomicUsize; 8] = [
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
    AtomicUsize::new(0),
];

/// Test-only RAII guard forcing a specific `Engine` instance onto the `vk_dual` reordered
/// (`uB-Attn || uA-FFN`) pipeline path in `pf_layer_dual` using CPU attention fallback without
/// touching live Vulkan. Safe across `sched::Pool` worker threads and parallel tests.
#[cfg(all(test, feature = "npu-prefill"))]
struct TestForceVkDualGuard(usize);

#[cfg(all(test, feature = "npu-prefill"))]
impl TestForceVkDualGuard {
    fn new(eng: &Engine<'_>) -> Self {
        let addr = eng as *const Engine<'_> as usize;
        for (i, slot) in TEST_FORCE_VK_DUAL_ENGINES.iter().enumerate() {
            if slot
                .compare_exchange(
                    0,
                    addr,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
                .is_ok()
            {
                return Self(i);
            }
        }
        panic!("TEST_FORCE_VK_DUAL_ENGINES full");
    }
}

#[cfg(all(test, feature = "npu-prefill"))]
impl Drop for TestForceVkDualGuard {
    fn drop(&mut self) {
        TEST_FORCE_VK_DUAL_ENGINES[self.0].store(0, std::sync::atomic::Ordering::Release);
    }
}

#[cfg(all(test, feature = "npu-prefill"))]
fn is_test_force_vk_dual(addr: usize) -> bool {
    TEST_FORCE_VK_DUAL_ENGINES
        .iter()
        .any(|s| s.load(std::sync::atomic::Ordering::Acquire) == addr)
}

/// PF_CONV_FUSE needs the qkv projection in units that are multiples of 16 channels (the SiLU's
/// NEON path) and not F32-split differently: quantised weights in `CU`-row units.
fn d_qkv_units_ok(op: &Dense) -> bool {
    d_qkv_units_ok_w(&op.w)
}
#[expect(clippy::manual_is_multiple_of)]
fn d_qkv_units_ok_w(w: &WeightRef) -> bool {
    !w.is_f32() && CU % 16 == 0
}

fn m2_team(cpus: &[usize], nth: usize) -> bool {
    matches!(nth, 6 | 8) && cpus == &[4, 5, 6, 7, 0, 1, 2, 3][..nth]
}

// Keep big tiles in the body. The load is only a size hint. fetch_add
// assigns each group of eight packed rows to exactly one worker.
fn m2_columns(ctr: &AtomicUsize, rows: usize, weight: usize) -> Option<Range<usize>> {
    let remaining = rows.saturating_sub(ctr.load(Relaxed));
    let width = weight
        * match remaining {
            0 => return None,
            1..=128 => 8,
            129..=512 => 16,
            _ => 32,
        };
    let start = ctr.fetch_add(width, Relaxed);
    (start < rows).then(|| start..(start + width).min(rows))
}

impl Dense {
    /// A copy of the op descriptor (raw pointers and a weight reference; no data).
    fn clone_op(&self) -> Dense {
        *self
    }
    fn units(&self) -> usize {
        self.w.rows.div_ceil(self.cu)
    }
}

/// Which rows of the ubatch a step works on: rows r0..r0+n of the (x, x1) residual buffers.
#[derive(Clone, Copy)]
struct Rows {
    r0: usize,
    n: usize,
}

/// Cross-layer DualPipe half-step pipeline state carried across `for l in 0..nl` in `pf_thread`.
///
/// Overlaps `uB FFN(L)` on Hexagon HMX with `uA Attn(L+1)` on Adreno GPU (and `uB Out(L)` with
/// `uA norm/pack QKV(L+1)`, `uA QKV(L+1)` with `uB post_norm/router/pack(L)`) so Adreno GPU
/// attention is hidden underneath HMX on EVERY microbatch with zero extra buffers or slots!
#[cfg(feature = "npu-prefill")]
#[derive(Clone, Copy, Debug, Default)]
struct CrossLayerDualState {
    /// True when layer `l`'s `uA` (`0..n_a`) already completed `attn_norm -> QKV -> att_prep`
    /// and (when Vulkan is active) already submitted Adreno `slot 0` during layer `l - 1`'s `uB FFN`.
    ua_prelaunched: bool,
    /// True when pre-launched `uA` used Vulkan (`!force_vk_dual_cpu && ua_q_gpu > 0`) and may
    /// have `slot 0` in flight.
    ua_vk_submitted: bool,
    /// Number of `uA` query rows `[0..ua_q_gpu)` assigned to Adreno `slot 0` (`<= n_a`).
    ua_q_gpu: usize,
    /// True when layer `l`'s `uA` CPU tail `[ua_q_gpu..n_a)` already executed during layer
    /// `l - 1`'s `uB FFN` (3-way HMX || GPU || CPU overlap on dense FFN layers).
    ua_cpu_tail_done: bool,
    /// Wave 10: True when layer `l`'s `uA att_prep` already populated `attn_kv[0..p0+n_a)` and
    /// (when `ua_q_gpu < n_a`) staged FP16 `Q/(Gate)[ua_q_gpu..n_a)` into `act[0]`.
    ua_npu_staged: bool,
    /// True when layer `l`'s `uA` (`0..n_a`) QKV was pre-packed into `act[0]` (plus CPU K/V if
    /// `!use_batch_qkv`) during layer `l - 1`'s `uB` MoE waves in `pf_layer_dual_npu_only`.
    ua_npu_only_qkv_packed: bool,
    /// Worker-0 status of the cross-layer `qkv_uA(l)` submission launched immediately upon
    /// `uB` MoE last-wave HMX completion in `pf_layer_dual_npu_only`.
    ua_npu_only_qkv_sub: bool,
}

/// Zero-extra-pass Wave 10 `OXN_OP_ATTN` staging parameters passed into `pf_att_prep_range`.
#[cfg(feature = "npu-prefill")]
#[derive(Clone, Copy)]
struct NpuAttnPrepStage {
    staging: crate::npu_prefill::NpuAttnStaging,
    /// Relative start token inside `0..n_sub` where NPU `Q` (+ `Gate`) staging starts
    /// (`0` for full HMX; `q_gpu` for hybrid tail; `n_sub` for KV-only staging).
    q_start_rel: usize,
    /// Separate attention gate base pointer (`pf.qkv.p(pf.ub * att_w)`), or null if ungated.
    gate_base: *const f32,
}

/// Transpose a block of `n_toks` positions × `hd` dims of one KV head from `V^T` FP16
/// (`vt_base[d * v_stride + p_start + tl]`) into row-major `V` FP16 (`dst_base[tl * hd + d]`).
/// Uses 8×8 NEON `vtrn` on aarch64 for `< 0.05 ms` 2K prefix transpose.
#[cfg(feature = "npu-prefill")]
#[inline]
unsafe fn vt_f16_to_v_f16_block(
    vt_base: *const u16,
    v_stride: usize,
    p_start: usize,
    n_toks: usize,
    hd: usize,
    dst_base: *mut u16,
) {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let n8 = n_toks & !7;
        let d8 = hd & !7;
        let mut t0 = 0usize;
        while t0 < n8 {
            let mut d0 = 0usize;
            while d0 < d8 {
                let r0 = vld1q_u16(vt_base.add((d0) * v_stride + p_start + t0));
                let r1 = vld1q_u16(vt_base.add((d0 + 1) * v_stride + p_start + t0));
                let r2 = vld1q_u16(vt_base.add((d0 + 2) * v_stride + p_start + t0));
                let r3 = vld1q_u16(vt_base.add((d0 + 3) * v_stride + p_start + t0));
                let r4 = vld1q_u16(vt_base.add((d0 + 4) * v_stride + p_start + t0));
                let r5 = vld1q_u16(vt_base.add((d0 + 5) * v_stride + p_start + t0));
                let r6 = vld1q_u16(vt_base.add((d0 + 6) * v_stride + p_start + t0));
                let r7 = vld1q_u16(vt_base.add((d0 + 7) * v_stride + p_start + t0));

                let t_0 = vtrn1q_u16(r0, r1);
                let t_1 = vtrn2q_u16(r0, r1);
                let t_2 = vtrn1q_u16(r2, r3);
                let t_3 = vtrn2q_u16(r2, r3);
                let t_4 = vtrn1q_u16(r4, r5);
                let t_5 = vtrn2q_u16(r4, r5);
                let t_6 = vtrn1q_u16(r6, r7);
                let t_7 = vtrn2q_u16(r6, r7);

                let u0 = vreinterpretq_u64_u32(vtrn1q_u32(
                    vreinterpretq_u32_u16(t_0),
                    vreinterpretq_u32_u16(t_2),
                ));
                let u1 = vreinterpretq_u64_u32(vtrn2q_u32(
                    vreinterpretq_u32_u16(t_0),
                    vreinterpretq_u32_u16(t_2),
                ));
                let u2 = vreinterpretq_u64_u32(vtrn1q_u32(
                    vreinterpretq_u32_u16(t_1),
                    vreinterpretq_u32_u16(t_3),
                ));
                let u3 = vreinterpretq_u64_u32(vtrn2q_u32(
                    vreinterpretq_u32_u16(t_1),
                    vreinterpretq_u32_u16(t_3),
                ));
                let u4 = vreinterpretq_u64_u32(vtrn1q_u32(
                    vreinterpretq_u32_u16(t_4),
                    vreinterpretq_u32_u16(t_6),
                ));
                let u5 = vreinterpretq_u64_u32(vtrn2q_u32(
                    vreinterpretq_u32_u16(t_4),
                    vreinterpretq_u32_u16(t_6),
                ));
                let u6 = vreinterpretq_u64_u32(vtrn1q_u32(
                    vreinterpretq_u32_u16(t_5),
                    vreinterpretq_u32_u16(t_7),
                ));
                let u7 = vreinterpretq_u64_u32(vtrn2q_u32(
                    vreinterpretq_u32_u16(t_5),
                    vreinterpretq_u32_u16(t_7),
                ));

                vst1q_u16(
                    dst_base.add((t0) * hd + d0),
                    vreinterpretq_u16_u64(vtrn1q_u64(u0, u4)),
                );
                vst1q_u16(
                    dst_base.add((t0 + 4) * hd + d0),
                    vreinterpretq_u16_u64(vtrn2q_u64(u0, u4)),
                );
                vst1q_u16(
                    dst_base.add((t0 + 2) * hd + d0),
                    vreinterpretq_u16_u64(vtrn1q_u64(u1, u5)),
                );
                vst1q_u16(
                    dst_base.add((t0 + 6) * hd + d0),
                    vreinterpretq_u16_u64(vtrn2q_u64(u1, u5)),
                );
                vst1q_u16(
                    dst_base.add((t0 + 1) * hd + d0),
                    vreinterpretq_u16_u64(vtrn1q_u64(u2, u6)),
                );
                vst1q_u16(
                    dst_base.add((t0 + 5) * hd + d0),
                    vreinterpretq_u16_u64(vtrn2q_u64(u2, u6)),
                );
                vst1q_u16(
                    dst_base.add((t0 + 3) * hd + d0),
                    vreinterpretq_u16_u64(vtrn1q_u64(u3, u7)),
                );
                vst1q_u16(
                    dst_base.add((t0 + 7) * hd + d0),
                    vreinterpretq_u16_u64(vtrn2q_u64(u3, u7)),
                );
                d0 += 8;
            }
            for d in d8..hd {
                for dt in 0..8 {
                    *dst_base.add((t0 + dt) * hd + d) =
                        *vt_base.add(d * v_stride + p_start + t0 + dt);
                }
            }
            t0 += 8;
        }
        for tl in n8..n_toks {
            let p = p_start + tl;
            let dst_row = dst_base.add(tl * hd);
            for d in 0..hd {
                *dst_row.add(d) = *vt_base.add(d * v_stride + p);
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for tl in 0..n_toks {
            let p = p_start + tl;
            let dst_row = dst_base.add(tl * hd);
            for d in 0..hd {
                *dst_row.add(d) = *vt_base.add(d * v_stride + p);
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f32x4x2_to_f16x8(
    lo: core::arch::aarch64::float32x4_t,
    hi: core::arch::aarch64::float32x4_t,
) -> core::arch::aarch64::uint16x8_t {
    let out: core::arch::aarch64::uint16x8_t;
    core::arch::asm!(
        "fcvtn  {0:v}.4h, {1:v}.4s",
        "fcvtn2 {0:v}.8h, {2:v}.4s",
        out(vreg) out,
        in(vreg) lo,
        in(vreg) hi,
        options(pure, nomem, nostack),
    );
    out
}

/// Transpose & convert a block of `n_toks` tokens × `kvw` dims from row-major `f32`
/// (`vr_base[tl * kvw + r]`) into `V^T` FP16 (`vcache_base[r * v_stride + p_start + tl]`).
///
/// On `aarch64`, processes 8 tokens × 8 dims (two 8×4 tiles) using NEON `vtrn` + hardware
/// `fcvtn`/`fcvtn2` + contiguous 128-bit `vst1q_u16` stores (0-ULP bit-identical to scalar
/// `ops::fp32_to_fp16`), with a clean batched tail for non-multiples of 8 tokens or 4 dims.
#[inline]
unsafe fn vt_fp32_to_fp16_block(
    vr_base: *const f32,
    kvw: usize,
    vcache_base: *mut u16,
    v_stride: usize,
    p_start: usize,
    n_toks: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::{
            vld1q_f32, vreinterpretq_f32_f64, vreinterpretq_f64_f32, vst1q_u16, vtrn1q_f32,
            vtrn1q_f64, vtrn2q_f32, vtrn2q_f64,
        };
        #[inline(always)]
        unsafe fn tile_8x4(vr: *const f32, kvw: usize, vc: *mut u16, v_stride: usize) {
            let a0 = vld1q_f32(vr);
            let a1 = vld1q_f32(vr.add(kvw));
            let a2 = vld1q_f32(vr.add(2 * kvw));
            let a3 = vld1q_f32(vr.add(3 * kvw));
            let t0 = vtrn1q_f32(a0, a1);
            let t1 = vtrn2q_f32(a0, a1);
            let t2 = vtrn1q_f32(a2, a3);
            let t3 = vtrn2q_f32(a2, a3);
            let lo0 = vreinterpretq_f32_f64(vtrn1q_f64(
                vreinterpretq_f64_f32(t0),
                vreinterpretq_f64_f32(t2),
            ));
            let lo1 = vreinterpretq_f32_f64(vtrn1q_f64(
                vreinterpretq_f64_f32(t1),
                vreinterpretq_f64_f32(t3),
            ));
            let lo2 = vreinterpretq_f32_f64(vtrn2q_f64(
                vreinterpretq_f64_f32(t0),
                vreinterpretq_f64_f32(t2),
            ));
            let lo3 = vreinterpretq_f32_f64(vtrn2q_f64(
                vreinterpretq_f64_f32(t1),
                vreinterpretq_f64_f32(t3),
            ));

            let b0 = vld1q_f32(vr.add(4 * kvw));
            let b1 = vld1q_f32(vr.add(5 * kvw));
            let b2 = vld1q_f32(vr.add(6 * kvw));
            let b3 = vld1q_f32(vr.add(7 * kvw));
            let u0 = vtrn1q_f32(b0, b1);
            let u1 = vtrn2q_f32(b0, b1);
            let u2 = vtrn1q_f32(b2, b3);
            let u3 = vtrn2q_f32(b2, b3);
            let hi0 = vreinterpretq_f32_f64(vtrn1q_f64(
                vreinterpretq_f64_f32(u0),
                vreinterpretq_f64_f32(u2),
            ));
            let hi1 = vreinterpretq_f32_f64(vtrn1q_f64(
                vreinterpretq_f64_f32(u1),
                vreinterpretq_f64_f32(u3),
            ));
            let hi2 = vreinterpretq_f32_f64(vtrn2q_f64(
                vreinterpretq_f64_f32(u0),
                vreinterpretq_f64_f32(u2),
            ));
            let hi3 = vreinterpretq_f32_f64(vtrn2q_f64(
                vreinterpretq_f64_f32(u1),
                vreinterpretq_f64_f32(u3),
            ));

            vst1q_u16(vc, f32x4x2_to_f16x8(lo0, hi0));
            vst1q_u16(vc.add(v_stride), f32x4x2_to_f16x8(lo1, hi1));
            vst1q_u16(vc.add(2 * v_stride), f32x4x2_to_f16x8(lo2, hi2));
            vst1q_u16(vc.add(3 * v_stride), f32x4x2_to_f16x8(lo3, hi3));
        }

        let n_full = n_toks & !7;
        let kvw_8 = kvw & !7;
        let kvw_4 = kvw & !3;
        let mut r = 0usize;
        while r < kvw_8 {
            let mut tl = 0usize;
            while tl < n_full {
                let vr = vr_base.add(tl * kvw + r);
                let vc = vcache_base.add(r * v_stride + p_start + tl);
                tile_8x4(vr, kvw, vc, v_stride);
                tile_8x4(vr.add(4), kvw, vc.add(4 * v_stride), v_stride);
                tl += 8;
            }
            r += 8;
        }
        while r < kvw_4 {
            let mut tl = 0usize;
            while tl < n_full {
                let vr = vr_base.add(tl * kvw + r);
                let vc = vcache_base.add(r * v_stride + p_start + tl);
                tile_8x4(vr, kvw, vc, v_stride);
                tl += 8;
            }
            r += 4;
        }
        let rem_t = n_toks - n_full;
        if rem_t > 0 {
            let mut tmp = [0.0f32; 8];
            for rr in 0..kvw_4 {
                for (i, slot) in tmp.iter_mut().take(rem_t).enumerate() {
                    *slot = *vr_base.add((n_full + i) * kvw + rr);
                }
                let dst = std::slice::from_raw_parts_mut(
                    vcache_base.add(rr * v_stride + p_start + n_full),
                    rem_t,
                );
                ops::fp32_to_fp16(&tmp[..rem_t], dst);
            }
        }
        if kvw_4 < kvw {
            let mut tmp = [0.0f32; 32];
            for rr in kvw_4..kvw {
                let mut tl = 0usize;
                while tl < n_toks {
                    let c = (n_toks - tl).min(32);
                    for (i, slot) in tmp.iter_mut().take(c).enumerate() {
                        *slot = *vr_base.add((tl + i) * kvw + rr);
                    }
                    let dst = std::slice::from_raw_parts_mut(
                        vcache_base.add(rr * v_stride + p_start + tl),
                        c,
                    );
                    ops::fp32_to_fp16(&tmp[..c], dst);
                    tl += c;
                }
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut tmp = [0.0f32; 32];
        for r in 0..kvw {
            let mut tl = 0usize;
            while tl < n_toks {
                let c = (n_toks - tl).min(32);
                for (i, slot) in tmp.iter_mut().take(c).enumerate() {
                    *slot = *vr_base.add((tl + i) * kvw + r);
                }
                let dst =
                    std::slice::from_raw_parts_mut(vcache_base.add(r * v_stride + p_start + tl), c);
                ops::fp32_to_fp16(&tmp[..c], dst);
                tl += c;
            }
        }
    }
}

/// Load interleaved `(cos, sin)` from `pf.rope[t * hd .. (t + 1) * hd]` into planar `cos[0..half]`
/// and `sin[0..half]` via 4-wide NEON `vld2q_f32` (`half` must be a multiple of 4).
#[cfg(all(target_arch = "aarch64", any(test, feature = "npu-prefill")))]
#[inline(always)]
unsafe fn rope_load_cs_neon(rope_ptr: *const f32, cos: *mut f32, sin: *mut f32, half: usize) {
    use core::arch::aarch64::{vld2q_f32, vst1q_f32};
    let mut ic = 0usize;
    while ic < half {
        let cs = vld2q_f32(rope_ptr.add(2 * ic));
        vst1q_f32(cos.add(ic), cs.0);
        vst1q_f32(sin.add(ic), cs.1);
        ic += 4;
    }
}

/// Fused 4-wide NEON NeoX split-half RoPE (`[ic, half + ic]`), writing directly to `dst_f32`
/// and/or `dst_f16` (`half` must be a multiple of 8).
#[cfg(all(target_arch = "aarch64", any(test, feature = "npu-prefill")))]
#[inline(always)]
unsafe fn rope_neox_neon_head<const WRITE_F32: bool, const WRITE_F16: bool>(
    src: *const f32,
    dst_f32: *mut f32,
    dst_f16: *mut u16,
    cos: *const f32,
    sin: *const f32,
    half: usize,
) {
    use core::arch::aarch64::{vfmaq_f32, vfmsq_f32, vld1q_f32, vmulq_f32, vst1q_f32, vst1q_u16};
    let mut ic = 0usize;
    while ic < half {
        let x0a = vld1q_f32(src.add(ic));
        let x1a = vld1q_f32(src.add(half + ic));
        let ca = vld1q_f32(cos.add(ic));
        let sa = vld1q_f32(sin.add(ic));
        let y0a = vfmsq_f32(vmulq_f32(x0a, ca), sa, x1a);
        let y1a = vfmaq_f32(vmulq_f32(x1a, ca), x0a, sa);

        let x0b = vld1q_f32(src.add(ic + 4));
        let x1b = vld1q_f32(src.add(half + ic + 4));
        let cb = vld1q_f32(cos.add(ic + 4));
        let sb = vld1q_f32(sin.add(ic + 4));
        let y0b = vfmsq_f32(vmulq_f32(x0b, cb), sb, x1b);
        let y1b = vfmaq_f32(vmulq_f32(x1b, cb), x0b, sb);

        if WRITE_F32 {
            vst1q_f32(dst_f32.add(ic), y0a);
            vst1q_f32(dst_f32.add(ic + 4), y0b);
            vst1q_f32(dst_f32.add(half + ic), y1a);
            vst1q_f32(dst_f32.add(half + ic + 4), y1b);
        }
        if WRITE_F16 {
            vst1q_u16(dst_f16.add(ic), f32x4x2_to_f16x8(y0a, y0b));
            vst1q_u16(dst_f16.add(half + ic), f32x4x2_to_f16x8(y1a, y1b));
        }
        ic += 8;
    }
}

/// Fused 4-wide NEON Llama interleaved-pair RoPE (`[2*ic, 2*ic + 1]`), writing directly to `dst_f32`
/// and/or `dst_f16` (`half` must be a multiple of 4).
#[cfg(all(target_arch = "aarch64", any(test, feature = "npu-prefill")))]
#[inline(always)]
unsafe fn rope_llama_neon_head<const WRITE_F32: bool, const WRITE_F16: bool>(
    src: *const f32,
    dst_f32: *mut f32,
    dst_f16: *mut u16,
    cos: *const f32,
    sin: *const f32,
    half: usize,
) {
    use core::arch::aarch64::{
        float32x4x2_t, vaddq_f32, vld1q_f32, vld2q_f32, vmulq_f32, vst1q_u16, vst2q_f32, vsubq_f32,
        vzip1q_f32, vzip2q_f32,
    };
    let mut ic = 0usize;
    while ic < half {
        let pair = vld2q_f32(src.add(2 * ic));
        let c = vld1q_f32(cos.add(ic));
        let s = vld1q_f32(sin.add(ic));
        let y0 = vsubq_f32(vmulq_f32(pair.0, c), vmulq_f32(pair.1, s));
        let y1 = vaddq_f32(vmulq_f32(pair.0, s), vmulq_f32(pair.1, c));
        if WRITE_F32 {
            vst2q_f32(dst_f32.add(2 * ic), float32x4x2_t(y0, y1));
        }
        if WRITE_F16 {
            let lo = vzip1q_f32(y0, y1);
            let hi = vzip2q_f32(y0, y1);
            vst1q_u16(dst_f16.add(2 * ic), f32x4x2_to_f16x8(lo, hi));
        }
        ic += 4;
    }
}

impl<'a> Engine<'a> {
    #[cfg(all(test, feature = "npu-prefill"))]
    pub(crate) fn compute_dual_na_for_test(
        arch: &str,
        n: usize,
        p0: usize,
        vk_active: bool,
        npu: Option<&crate::npu_prefill::Prefill>,
    ) -> usize {
        compute_dual_na(arch, n, p0, vk_active, npu)
    }

    #[cfg(all(test, feature = "npu-prefill"))]
    pub(crate) fn npu_prefill_ref_for_test(&self) -> Option<&crate::npu_prefill::Prefill> {
        self.npu_prefill.as_ref()
    }

    #[cfg(all(test, feature = "npu-prefill"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dual_attn_plan_uses_npu_for_test(
        &self,
        npu: &crate::npu_prefill::Prefill,
        l: usize,
        n: usize,
        n_a: usize,
        p0: usize,
        nth: usize,
        vk_dual: bool,
    ) -> bool {
        !matches!(
            self.pf_dual_resolve_attn_plan(npu, l, n, n_a, p0, nth, vk_dual),
            DualAttnPlan::Legacy
        )
    }

    #[cfg(all(test, feature = "npu-prefill"))]
    pub(crate) fn test_force_vk_dual(&self) -> impl Drop {
        TestForceVkDualGuard::new(self)
    }

    /// Batched prefill of `tokens` at the current position, in ubatches of `ubatch` tokens.
    /// Leaves the KV cache and the recurrent state as llama.cpp's batched prefill does and
    /// returns the greedy argmax of the last token's logits (the full row is in
    /// [`Engine::logits`] when `cfg.logits`). `None` for an empty prompt.
    pub fn prefill<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        ubatch: usize,
    ) -> Option<u32> {
        self.prefill_ext(pool, tokens, ubatch, None)
    }

    /// [`Engine::prefill`] that also returns, in `hidden` (resized to tokens.len() * n_embd),
    /// the output-normed hidden state of every prompt position (llama.cpp's `h_nextn`, the
    /// MTP seed). This is llama.cpp's `embeddings_nextn` (unmasked) graph: the last layer's
    /// residual and FFN run on every row (`crop_after_nextn`) instead of the output row only,
    /// so the last layer of the last token is computed as in a llama-server with MTP drafting,
    /// and its logits can differ from [`Engine::prefill`]'s in the last bits. KV and recurrent
    /// state are the same either way.
    pub fn prefill_ext<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        ubatch: usize,
        hidden: Option<&mut Vec<f32>>,
    ) -> Option<u32> {
        self.prefill_impl(pool, tokens, ubatch, hidden, false, false, tokens.len())
    }

    /// M3.1 (MTP seeding): `hidden` as [`Engine::prefill_ext`], but the last token's logits
    /// are [`Engine::prefill`]'s bit for bit: after the all-rows last layer has produced the
    /// h_nextn rows, the last layer's MoE of the output row is recomputed on its own
    /// (crop_before_nextn, from the unchanged x1 row), so MTP on gives the same greedy output
    /// as MTP off. Only the last row's h_nextn is the all-rows one (an MTP input: drafts only).
    pub fn prefill_nextn<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        ubatch: usize,
        hidden: &mut Vec<f32>,
    ) -> Option<u32> {
        self.prefill_impl(
            pool,
            tokens,
            ubatch,
            Some(hidden),
            true,
            false,
            tokens.len(),
        )
    }

    /// Per-phase prefill profile (`cfg.profile`), summed over the threads and the prefills since
    /// the last [`Engine::reset_prefill_profile`]. `None` without profiling or before a prefill.
    pub fn prefill_profile(&self) -> Option<PfProfile> {
        if !self.cfg.profile {
            return None;
        }
        let mut work = [0u64; PF_N];
        let mut wait = [0u64; PF_N];
        let mut sub = [0u64; 4];
        let mut threads = 0;
        for slot in &self.pf {
            let guard = slot.lock().unwrap();
            let Some(pf) = guard.as_ref() else { continue };
            threads = threads.max(pf.nth);
            for tid in 0..pf.nth {
                let p = pf_prof(pf, tid);
                for i in 0..PF_N {
                    work[i] += p.work[i];
                    wait[i] += p.wait[i];
                }
                for i in 0..4 {
                    sub[i] += p.sub[i];
                }
            }
        }
        if threads == 0 {
            return None;
        }
        let hz = tick_hz() as f64;
        Some(PfProfile {
            names: PF_PHASES.to_vec(),
            work_s: work.iter().map(|&v| v as f64 / hz).collect(),
            wait_s: wait.iter().map(|&v| v as f64 / hz).collect(),
            sub_names: PF_SUBS.to_vec(),
            sub_s: sub[..PF_SUBS.len()]
                .iter()
                .map(|&v| v as f64 / hz)
                .collect(),
            threads,
        })
    }

    /// Clears the prefill profile (see [`Engine::prefill_profile`]).
    /// Token rows of the prefill scratch in use (the largest pass so far: ubatch x group, capped at
    /// the call length); tests read it to see that a group really applied.
    pub fn prefill_scratch_rows(&self) -> usize {
        self.pf
            .iter()
            .filter_map(|slot| slot.lock().unwrap().as_ref().map(|p| p.ub))
            .max()
            .unwrap_or(0)
    }

    /// At a turn boundary, discard idle large MoE workspaces before evicting
    /// accelerator weights. The next pass rebuilds scratch to its actual size.
    #[cfg(feature = "npu-device")]
    pub fn trim_prefill_scratch(&mut self) -> bool {
        let mut trimmed = false;
        for slot in &mut self.pf {
            let scratch = slot.get_mut().unwrap();
            if scratch.as_ref().is_some_and(|pf| pf.ub >= 1024) {
                *scratch = None;
                trimmed = true;
            }
        }
        trimmed
    }

    /// PREFILL-LONG: whether batched prefill builds its scratch for fa2 ([`pfattn`]): the
    /// engine's mode (`OXE_PF_ATTN`, [`Engine::set_pf_attn`]) selects fa2 at this n_ctx, f16 KV
    /// (int8 KV keeps its own kernels), no trace and no f32 reference (both read whole score rows).
    pub(super) fn pf_fa2(&self) -> bool {
        self.pf_path().fa2()
    }

    /// PREFILL-POLICY: the resolved path (see [`Engine::pf_attn_path`]).
    pub(super) fn pf_path(&self) -> pfattn::PfPath {
        #[cfg(feature = "f32-reference")]
        if self.f32_reference.is_some() {
            return pfattn::PfPath::TILED;
        }
        if self.kv.any8() || self.trace.is_some() {
            return pfattn::PfPath::TILED;
        }
        pfattn::resolve_for_desc(&self.plan.desc, self.n_ctx, self.pf_attn, self.pf_auto)
    }

    /// APPEND-PREFILL: the fa2x kernel parameters when the fa2 units run fa2x
    /// (`OXE_PF_ATTN=fa2x` / [`Engine::set_pf_attn`] with [`PfAttn::Fa2x`], and [`Engine::pf_fa2`]).
    pub(super) fn pf_fa2x(&self) -> Option<pfattn::XParams> {
        (self.pf_path().kernel == pfattn::PfKernel::Fa2x).then_some(self.pf_xparams)
    }

    /// v0.1.4 PFG: the pfg kernel parameters when the units beyond the cutoff run pfg
    /// (`OXE_PF_ATTN=pfg` / [`Engine::set_pf_attn`] with [`PfAttn::Pfg`], or auto resolving to it).
    pub(super) fn pf_pfg(&self) -> Option<pfattn::GParams> {
        (self.pf_path().kernel == pfattn::PfKernel::Pfg).then_some(self.pf_gparams)
    }

    /// v0.1.4 PFG: count one attention unit of `kind` (PFK_*) for thread `tid` (always on).
    #[inline]
    fn pf_kunit(&self, tid: usize, kind: usize) {
        self.pf_kunits[tid % PF_KUNIT_SLOTS].0[kind].fetch_add(1, Relaxed);
    }

    /// Context-dependent bytes one thread of the prefill scratch holds right now (the buffers
    /// `CtxMem::prefill_per_thread` accounts for), largest over the two scratch slots; None before
    /// the first batched prefill. Tests hold it equal to [`Engine::ctx_mem`].
    pub fn prefill_ctx_bytes_allocated(&self) -> Option<usize> {
        self.pf
            .iter()
            .filter_map(|slot| {
                let g = slot.lock().unwrap();
                let pf = g.as_ref()?;
                // SAFETY: the `pf` lock is held and no run is in flight; lengths only.
                let t = unsafe { &*pf.th[0].get() };
                Some(
                    t.akq.len() * 4
                        + t.ap16.len() * 2
                        + t.kq.len() * 4
                        + t.p16.len() * 2
                        + t.wp.len() * 4
                        + t.mask.len() * 4
                        + t.fa2.bytes_allocated(),
                )
            })
            .max()
    }

    pub fn reset_prefill_profile(&self) {
        for slot in &self.pf {
            let mut guard = slot.lock().unwrap();
            if let Some(pf) = guard.as_mut() {
                for c in &pf.prof {
                    // SAFETY: the `pf` lock is held and no run is in flight.
                    unsafe { *c.get() = PfProf::default() };
                }
            }
        }
    }

    /// [`Engine::prefill`] for a prompt segment whose logits nobody reads (the server's anchor /
    /// query / head segments: the last prompt token is decoded separately afterwards). KV cache
    /// and recurrent state end up exactly as with `prefill`; the last layer's FFN for the output
    /// row, the output norm and the vocabulary head (one 0.3 G multiply-accumulate GEMV per call)
    /// are skipped, and [`Engine::logits`] is left as it was.
    pub fn prefill_state_only<P: Team + ?Sized>(&self, pool: &P, tokens: &[u32], ubatch: usize) {
        self.prefill_impl(pool, tokens, ubatch, None, false, true, tokens.len());
    }

    /// Capture only the suffix the drafter will consume. All target rows still
    /// run with the same ubatch boundaries, layer schedule and full KV history.
    pub(crate) fn prefill_tap_suffix<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        ubatch: usize,
        state_only: bool,
        window: usize,
    ) -> Option<u32> {
        self.prefill_impl(pool, tokens, ubatch, None, false, state_only, window)
    }

    #[expect(clippy::manual_is_multiple_of)]
    #[allow(clippy::too_many_arguments)]
    fn prefill_impl<P: Team + ?Sized>(
        &self,
        pool: &P,
        tokens: &[u32],
        ubatch: usize,
        mut hidden: Option<&mut Vec<f32>>,
        redo_last: bool,
        state_only: bool,
        tap_window: usize,
    ) -> Option<u32> {
        if tokens.is_empty() {
            return None;
        }
        self.ws.select_streaming(false);
        let ubatch = ubatch.max(1);
        let nth = pool.nthreads();
        let pos0 = self.pos.load(Relaxed);
        assert!(
            pos0 + tokens.len() <= self.n_ctx,
            "context full ({} positions)",
            self.n_ctx
        );
        self.note_kv(pos0 + tokens.len());
        let mut guard = self.pf[(nth != self.plan.nthreads) as usize]
            .lock()
            .unwrap();
        // several llama.cpp ubatches per pass (see PF_GROUP for why this is exact and when it applies)
        let turbo_skip = self.turbo_skip_moe_cfg().is_some();
        let aligned = ubatch % 256 == 0 && (pos0 % 256 == 0 || pf_group_unaligned() || turbo_skip);
        let group = if aligned && self.attn_tiled && self.trace.is_none() {
            // With 16 active experts the second 1,024-row microbatch
            // displaces mapped weights on a 16 GiB M2. Keep the same
            // cancellation grid and respect fixed groups and tuned thresholds.
            if ubatch == 1024
                && nth == 8
                && self.plan.desc.arch == "minicpm5_moe"
                && sched::is_linux_m2()
                && pf_group() == 0
                && pf_group_thresholds() == (PF_GROUP_T1_DEFAULT, 0)
            {
                1
            } else {
                pf_group_for(tokens.len())
            }
        } else {
            1
        };
        #[cfg(feature = "npu-prefill")]
        let group = if let Some(npu) = &self.npu_prefill {
            if !npu.is_failed() {
                let max_g = (npu.max_rows() / ubatch.max(1)).max(1);
                // When `OXE_PF_GROUP` is unset (`pf_group() == 0`):
                // - DualPipe NPU MoE prefills default to group >= 4 (`ub = 1024`), and with Wave 12
                //   W4A8 + `act_bytes >= 32 MiB` lift up to `4096` (`uA = 2048, uB = 2048`, `R = 3..4`,
                //   `R64 = 2` -> ~10.5 TOPS HMX!) on >=3K prompts (or `2048` on >=1.5K prompts).
                // - Pure-dense Nanbeige with W8A8 lifts up to `4096` (`uA = 2048, uB = 2048`) inside
                //   existing `out_bytes = 64 MiB`.
                let base_g = if aligned
                    && self.attn_tiled
                    && self.trace.is_none()
                    && pf_group() == 0
                    && tokens.len() >= ubatch * 2
                {
                    if npu.moe_enabled() && self.plan.desc.arch == "minicpm5_moe" {
                        let g_min = if npu.moe_w4a8_active() && npu.act_bytes() >= (32 << 20) {
                            let target_rows = if tokens.len() >= 3072 {
                                4096usize
                            } else if tokens.len() >= 1536 {
                                2048usize
                            } else {
                                1024usize
                            };
                            (target_rows / ubatch.max(1)).clamp(4, 16)
                        } else {
                            4
                        };
                        group.max(g_min)
                    } else if self.plan.desc.arch == "nanbeige" && npu.w8a8_active() {
                        let target_rows = if tokens.len() >= 3072 {
                            4096usize
                        } else if tokens.len() >= 1536 {
                            2048usize
                        } else {
                            ubatch * group
                        };
                        group.max((target_rows / ubatch.max(1)).clamp(1, 16))
                    } else {
                        group
                    }
                } else {
                    group
                };
                base_g.min(max_g)
            } else {
                group
            }
        } else {
            group
        };
        let gsz = ubatch * group;
        let ub_cap = gsz.min(tokens.len());
        let mask = pf_tiles(); // one sample for the whole call
        let path = self.pf_path();
        let fa2 = path.fa2();
        let pfg = path.kernel == pfattn::PfKernel::Pfg;
        let cap = pf_scratch_cap(self.n_ctx, path.cut_opt());
        let fits = matches!(&*guard, Some(p) if p.ub >= ub_cap && p.nth == nth && p.att_tt == att_tt_want(&self.plan.desc, mask) && p.fa2 == fa2 && p.pfg == pfg && p.cap == cap);
        if !fits {
            #[cfg(feature = "f32-reference")]
            let reference = self.f32_reference.is_some();
            #[cfg(not(feature = "f32-reference"))]
            let reference = false;
            // drop the old scratch first: at 256K two of them would not fit side by side
            *guard = None;
            *guard = Some(Box::new(Pf::new(
                &self.plan.desc,
                ub_cap,
                nth,
                cap,
                self.plan.head_chunk,
                mask,
                self.kv,
                reference,
                fa2,
                pfg,
            )));
        }
        let pf = guard.as_deref_mut().unwrap();
        pf.mask.store(mask, Relaxed);
        pf.fa2x.store(
            self.pf_fa2x().map_or(0, |xp| xp.fold << 16 | xp.ch),
            Relaxed,
        );
        pf.pfgp
            .store(self.pf_pfg().map_or(0, |gp| gp.encode()), Relaxed);
        pf.attn_nth.store(
            if self.pf_attn_threads == 0 {
                nth
            } else {
                self.pf_attn_threads.min(nth)
            },
            Relaxed,
        );
        pf.lub.store(ubatch, Relaxed);
        pf.dyn_split
            .store(mask & PF_DYN_SPLIT != 0 && self.trace.is_none(), Relaxed);
        let de = self.plan.desc.n_embd;
        if let Some(h) = hidden.as_mut() {
            h.clear();
            h.resize(tokens.len() * de, 0.0);
        }
        let all_rows = hidden.is_some();
        let tap_start = pos0 + tokens.len().saturating_sub(tap_window);
        if self.hidden_tap.is_active() {
            // SAFETY: pf mutex is held and no run is in flight.
            unsafe { self.hidden_tap.resize_prefill(tokens.len().min(tap_window)) };
        }
        let mut best = None;
        let mut p = pos0;
        // Split at the last representable causal prefix. At exactly 64K only
        // the final query needs the host path. It must see all 65,536 keys.
        #[cfg(feature = "npu-prefill")]
        let split = self.npu_prefill.as_ref().map_or(tokens.len(), |npu| {
            let d = &self.plan.desc;
            npu.attn_prefix_len(
                pos0,
                tokens.len(),
                d.n_head_kv,
                d.head_dim,
                self.npu_attn_kv_q8(npu),
            )
        });
        #[cfg(not(feature = "npu-prefill"))]
        let split = tokens.len();
        let (prefix, tail) = tokens.split_at(split);
        for chunk in prefix.chunks(gsz).chain(tail.chunks(gsz)) {
            // state_only: no output row at all (as a non-final ubatch)
            let last = p + chunk.len() == pos0 + tokens.len() && !state_only;
            best = self.prefill_ubatch(pool, pf, chunk, p, tap_start, last, all_rows, redo_last);
            if let Some(h) = hidden.as_mut() {
                let o = (p - pos0) * de;
                // SAFETY: run finished; hid rows 0..chunk.len() complete.
                h[o..o + chunk.len() * de]
                    .copy_from_slice(unsafe { pf.hid.s(0..chunk.len() * de) });
            }
            p += chunk.len();
            self.pos.store(p, Relaxed);
        }
        pf.written_cap = pf.written_cap.max(p.min(pf.cap));
        self.pend[2].store(0, Relaxed); // M3.1: no verify to commit after a prefill
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_ubatch<P: Team + ?Sized>(
        &self,
        pool: &P,
        pf: &Pf,
        toks: &[u32],
        p0: usize,
        tap_start: usize,
        last: bool,
        all_rows: bool,
        redo_last: bool,
    ) -> Option<u32> {
        let d = &self.plan.desc;
        let n = toks.len();
        // rope caches of the ubatch positions; dynamic-step counters
        // SAFETY: no run in flight.
        unsafe {
            for t in 0..n {
                if d.transformer.is_some() {
                    let hd = d.head_dim;
                    self.transformer_rope(p0 + t, false, pf.rope.s(t * hd..(t + 1) * hd));
                    if d.is_gemma() {
                        self.transformer_rope(
                            p0 + t,
                            true,
                            pf.rope.s((pf.ub + t) * hd..(pf.ub + t + 1) * hd),
                        );
                    }
                    continue;
                }
                ffi::oxe_mrope_cache_init(
                    (p0 + t) as i64,
                    d.rope_sections.as_ptr(),
                    d.is_imrope as i32,
                    d.n_rot as i32,
                    d.n_rot as i64,
                    d.rope_freq_base,
                    1.0,
                    0.0,
                    d.rope_attn_factor,
                    32.0,
                    1.0,
                    d.n_ctx_train as i32,
                    0,
                    pf.rope.p(t * d.head_dim),
                );
            }
        }
        for c in &pf.ctrs {
            c.store(0, Relaxed);
        }
        let mixed = n >= 128
            && d.arch == "nanbeige"
            && sched::is_linux_m2()
            && m2_team(pool.pinned_cpus(), pf.nth);
        for (tid, t) in pf.th.iter().enumerate() {
            // SAFETY: no run in flight.
            let thread = unsafe { &mut *t.get() };
            thread.step = 0;
            thread.m2_weight = if mixed { 1 + usize::from(tid < 4) } else { 0 };
        }
        #[cfg(any(test, feature = "f32-reference"))]
        self.pf_count_pass(n);
        // SAFETY: no run in flight; initialize optional `OXE_PF_TRACE` Chrome-trace recorder.
        unsafe { *pf.pf_trace.get() = PfTracer::from_env() };
        #[cfg(feature = "npu-prefill")]
        let _hmx_lease = self
            .npu_prefill
            .as_ref()
            .map(|p| p.begin_prefill_lease(&d.arch, n));
        pool.run_job(&|ctx: &mut Ctx| {
            self.pf_thread(ctx, pf, toks, p0, tap_start, last, all_rows, redo_last)
        });
        #[cfg(feature = "npu-prefill")]
        drop(_hmx_lease);
        // SAFETY: all worker threads have joined.
        if let Some(tr) = unsafe { (*pf.pf_trace.get()).take() } {
            let prev_max = pf.pf_trace_max_n.load(std::sync::atomic::Ordering::Relaxed);
            if !tr.events.is_empty() && n >= prev_max {
                pf.pf_trace_max_n
                    .store(n, std::sync::atomic::Ordering::Relaxed);
                tr.flush_to_file();
            }
        }
        if !last {
            return None;
        }
        // SAFETY: all writers finished (join barrier).
        let am = unsafe { pf.argmax.s(0..pf.nth * 16) };
        let mut best = (f32::NEG_INFINITY, u32::MAX);
        for t in 0..pf.nth {
            let v = am[t * 16];
            if v.1 != u32::MAX && (v.0 > best.0 || best.1 == u32::MAX) {
                best = v;
            }
        }
        Some(best.1)
    }

    #[allow(clippy::too_many_arguments)]
    fn pf_thread(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        toks: &[u32],
        p0: usize,
        tap_start: usize,
        last: bool,
        all_rows: bool,
        redo_last: bool,
    ) {
        let d = &self.plan.desc;
        let tid = ctx.tid;
        // SAFETY: PfThread `tid` is used only by this worker.
        let ts = unsafe { &mut *pf.th[tid].get() };
        let n = toks.len();
        let de = d.n_embd;
        if self.cfg.profile {
            pf_prof(pf, tid).last = ticks();
        }
        // embeddings (rows split by thread)
        for t in share(pf, ts, n, 4, tid) {
            let r = self.ws.get(self.plan.embd);
            let row = self.ws.embedding_row(self.plan, toks[t] as usize);
            // SAFETY: row t of x is owned by this thread in this step.
            let x = unsafe { pf.x.s(t * de..(t + 1) * de) };
            kernels_sys::dequantize_row(r.qtype(), row, x);
            d.scale_embedding(x);
        }
        self.bar(ctx, pf, PH_EMBED);
        let nl = d.n_layer;
        let tap_last = self.hidden_tap.has_layer(nl - 1);
        #[cfg(feature = "npu-prefill")]
        let vk_active = !matches!(
            crate::vk_attn::VkAttnMode::from_env(),
            crate::vk_attn::VkAttnMode::Off
        );
        #[cfg(feature = "npu-prefill")]
        let npu_attn_active = self.npu_prefill.as_ref().is_some_and(|p| p.attn_enabled());
        #[cfg(feature = "npu-prefill")]
        let dual_na = (|| {
            if !self.hetero_prefill || !vk_active {
                return None;
            }
            let p = self.npu_prefill.as_ref()?;
            let dense = d.arch == "nanbeige";
            let slots = sched::hetero::plan(n, p0, dense)?;
            let (a, b) = (slots.first, slots.second);
            let fits = if dense {
                p.dense_dual_fits(a, b)
            } else {
                d.arch == "minicpm5_moe"
                    && p.moe_enabled()
                    && n <= p.max_rows()
                    && a.min(b) >= p.min_rows()
                    && a.max(b) <= p.out_bytes() / 16384
                    && (!p.attn_enabled() || a.max(b) <= p.act_bytes() / 16384)
            };
            fits.then_some(a)
        })()
        .unwrap_or_else(|| compute_dual_na(&d.arch, n, p0, vk_active, self.npu_prefill.as_ref()));
        #[cfg(feature = "npu-prefill")]
        let dual_ok = {
            let env_on = self.dual_microbatch.unwrap_or_else(|| {
                std::env::var("OXE_DUAL_MICROBATCH")
                    .map(|v| v.trim() != "0")
                    .unwrap_or(true)
            });
            let minicpm5_dual = d.arch == "minicpm5_moe"
                && (n >= 512 || (self.dual_microbatch == Some(true) && n >= 256))
                && self.npu_prefill.as_ref().is_some_and(|p| {
                    let n_a = dual_na;
                    let n_b = n - n_a;
                    p.moe_enabled()
                        && n <= p.max_rows()
                        && n_a >= p.min_rows()
                        && n_b >= p.min_rows()
                });
            let nanbeige_dual = d.arch == "nanbeige"
                && !d.has_attn_gate
                && (((vk_active || npu_attn_active) && n >= 512)
                    || (self.dual_microbatch == Some(true) && n >= 256))
                && self.npu_prefill.as_ref().is_some_and(|p| {
                    let n_a = dual_na;
                    let n_b = n - n_a;
                    p.dense_dual_fits(n_a, n_b)
                });
            env_on && self.trace.is_none() && self.attn_tiled && (minicpm5_dual || nanbeige_dual)
        };
        #[cfg(not(feature = "npu-prefill"))]
        let _dual_ok = false;
        #[cfg(feature = "npu-prefill")]
        let mut cross_dual = CrossLayerDualState::default();
        for l in 0..nl {
            #[cfg(feature = "npu-prefill")]
            let ran_dual = if dual_ok && self.npu_prefill.as_ref().is_some_and(|p| !p.is_failed()) {
                let n_a = dual_na;
                let run_full_ffn = l + 1 < nl || all_rows || tap_last;
                let can_prefetch_next = run_full_ffn
                    && l + 1 < nl
                    && !d.inter_loop_norm_after(l)
                    && self.hidden_tap.slot(l).is_none()
                    && self.npu_prefill.as_ref().is_none_or(|p| {
                        p.moe_session_for_layer(l) == p.moe_session_for_layer(l + 1)
                    })
                    && matches!(
                        self.plan.layers[l + 1].mixer,
                        Mixer::Attention { gate, .. } if !(gate.is_none() && d.has_attn_gate)
                    );
                self.pf_layer_dual(
                    ctx,
                    pf,
                    ts,
                    l,
                    n,
                    n_a,
                    p0,
                    run_full_ffn,
                    last,
                    can_prefetch_next,
                    &mut cross_dual,
                );
                true
            } else {
                // If layer `l-1` pre-launched layer `l`'s Adreno `uA` slot 0 or NPU-only `qkv_uA`
                // before an NPU fault, cleanly drain it before falling back to single-batch CPU.
                if cross_dual.ua_prelaunched {
                    if tid == 0 && cross_dual.ua_vk_submitted && crate::vk_attn::mt_slot_ok(0) {
                        unsafe {
                            crate::vk_attn::mt_wait(0);
                        }
                    }
                    ctx.barrier();
                    cross_dual = CrossLayerDualState::default();
                } else if cross_dual.ua_npu_only_qkv_packed {
                    if tid == 0 && cross_dual.ua_npu_only_qkv_sub {
                        if let Some(npu) = self.npu_prefill.as_ref() {
                            unsafe {
                                npu.wait_dense_begin_unpack();
                            }
                            let _ = unsafe { npu.finish_unpack_dense(0) };
                        }
                    }
                    ctx.barrier();
                    cross_dual = CrossLayerDualState::default();
                }
                false
            };
            #[cfg(not(feature = "npu-prefill"))]
            let ran_dual = false;
            if !ran_dual {
                let lt = &self.plan.layers[l];
                match lt.mixer {
                    Mixer::Recurrent { .. } => self.pf_recurrent(ctx, pf, ts, l, n),
                    Mixer::Attention { .. } => self.pf_attention(ctx, pf, ts, l, n, p0),
                }
                if l + 1 < nl || all_rows || tap_last {
                    self.pf_ffn(ctx, pf, ts, l, Rows { r0: 0, n });
                } else if last {
                    // crop_before_nextn: only the output row continues (logits for the last token)
                    self.pf_ffn(ctx, pf, ts, l, Rows { r0: n - 1, n: 1 });
                }
            }
            if d.inter_loop_norm_after(l) {
                let w = self.ws.get(self.plan.out_norm).f32_slice();
                let tap_slot = self.hidden_tap.slot(l);
                for t in share(pf, ts, n, 4, tid) {
                    // SAFETY: row t of pf.x/pf.xn is exclusively owned by this thread via `share()`.
                    // Capture the pre-inter-loop-norm tap before mutating `pf.x` in place so there
                    // is zero data race and zero extra barrier.
                    unsafe {
                        let src = pf.x.s(t * de..(t + 1) * de);
                        if let Some(slot) = tap_slot.filter(|_| p0 + t >= tap_start) {
                            self.hidden_tap
                                .write_prefill_tok(p0 + t - tap_start, slot, src);
                        }
                        let tmp = pf.xn.s(t * de..(t + 1) * de);
                        ops::rms_norm_mul(src, w, tmp, d.rms_eps);
                        src.copy_from_slice(tmp);
                    }
                }
                self.bar(ctx, pf, PH_HID_NORM);
            } else if let Some(slot) = self.hidden_tap.slot(l) {
                let t0 = (tid * n / pf.nth).max(tap_start.saturating_sub(p0));
                let t1 = (tid + 1) * n / pf.nth;
                for t in t0..t1 {
                    // SAFETY: pf_ffn ended with PH_MOE_SUM_RESIDUAL barrier; pf.x is read-only
                    // until the next layer's pf_ffn (after multiple barriers) or job end; each
                    // thread writes disjoint token rows [t0..t1).
                    unsafe {
                        let x = pf.x.s(t * de..(t + 1) * de);
                        self.hidden_tap
                            .write_prefill_tok(p0 + t - tap_start, slot, x);
                    }
                }
            }
        }
        if all_rows {
            // h_nextn: output norm of every row
            let w = self.ws.get(self.plan.out_norm).f32_slice();
            for t in share(pf, ts, n, 4, tid) {
                // SAFETY: row t of hid owned; x read-only.
                unsafe {
                    ops::rms_norm_mul(
                        pf.x.s(t * de..(t + 1) * de),
                        w,
                        pf.hid.s(t * de..(t + 1) * de),
                        d.rms_eps,
                    )
                };
            }
            self.bar(ctx, pf, PH_HID_NORM);
            if last && redo_last {
                // M3.1: the output row's last-layer MoE as Engine::prefill computes it
                self.pf_ffn(ctx, pf, ts, nl - 1, Rows { r0: n - 1, n: 1 });
            }
        }
        if last {
            self.pf_head(ctx, pf, ts, n - 1);
        }
        if self.cfg.profile {
            // work after the last barrier of this run (the head GEMV)
            let t = ticks();
            let p = pf_prof(pf, tid);
            p.work[PH_HEAD] += t - p.last;
        }
    }

    #[inline]
    fn ptr(&self, l: usize, name: &str, total: usize, off: usize, data: &[f32]) {
        if let Some(t) = &self.trace {
            t.put(name, Some(l), total, off, data);
        }
    }

    /// The barrier that ends prefill phase `ph`. Without profiling it is `ctx.barrier()`; with it,
    /// the time since this thread's previous barrier is work of `ph` and the time inside the
    /// barrier is its wait.
    #[inline]
    fn bar(&self, ctx: &mut Ctx, pf: &Pf, ph: usize) {
        if !self.cfg.profile {
            ctx.barrier();
            return;
        }
        let p = pf_prof(pf, ctx.tid);
        let t1 = ticks();
        p.work[ph] += t1 - p.last;
        ctx.barrier();
        let t2 = ticks();
        p.wait[ph] += t2 - t1;
        p.last = t2;
    }

    /// SAFETY: caller owns rows a..b of sh_act, gate/up complete.
    unsafe fn pf_gate_pack(pf: &Pf, tile: &mut [f32], a: usize, b: usize, ff: usize) {
        let rb = ActType::Q8K.bytes(ff);
        // SAFETY: complete rows in this worker's group, distinct buffers.
        unsafe {
            kernels_sys::fused::gate_group(
                pf.shg.s(a * ff..b * ff),
                pf.shu.s(a * ff..b * ff),
                pf.sh_act.s(a * rb..b * rb),
                tile,
                b - a,
            );
        }
    }

    // ------------------------------------------------------------ shared building blocks

    #[inline]
    fn pf_dense_npu(&self, w: &WeightRef, n: usize) -> bool {
        #[cfg(feature = "npu-prefill")]
        {
            self.npu_prefill
                .as_ref()
                .is_some_and(|p| p.selected(w.ptr, n))
        }
        #[cfg(not(feature = "npu-prefill"))]
        {
            let _ = (w, n);
            false
        }
    }

    // Mixed prompt projections stage float rows before choosing a device
    // split. CPU-only tails can still use the prefill-only F32 override.
    #[inline]
    fn pf_only_q8k(&self, w: &WeightRef, device_projection: bool) -> bool {
        #[cfg(feature = "npu-prefill")]
        if self
            .npu_prefill
            .as_ref()
            .is_some_and(|p| device_projection || p.cpu_f32_selected(w.ptr, false))
        {
            return false;
        }
        #[cfg(not(feature = "npu-prefill"))]
        let _ = device_projection;
        self.only_q8k(w)
    }

    // For complete, non-final dense layers the CPU mixer and FFN always run
    // consecutively over the same rows. Move the residual into the ordered
    // sum-of-squares pass. Final-layer cropping/replay must see finalized x1.
    fn defer_residual(&self, l: usize, n: usize) -> bool {
        #[cfg(feature = "llm-vulkan")]
        if self.comparison_ffn(l).is_some() {
            return false;
        }
        let d = &self.plan.desc;
        !d.is_gemma()
            && kernels_sys::fused::enabled()
            && l + 1 < d.n_layer
            && n.is_multiple_of(4)
            && matches!(&self.plan.layers[l].ffn,Ffn::Dense(f)
                if self.pf_only_q8k(self.ws.get(f.gate), true) && self.pf_only_q8k(self.ws.get(f.up), true))
    }

    /// RMS-norm rows of `src` (x or x1) into xn and quantise them for the activation types in
    /// `weights` (forward_mul_mat layout) and, if `routed`, per row with `from_float` into actr.
    /// Work split by 4-row groups. Ends with a barrier of phase `ph`.
    #[allow(clippy::too_many_arguments)]
    fn pf_norm_act(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        src: &Sb<f32>,
        rows: Rows,
        wnorm: Tid,
        weights: &[Tid],
        routed: Option<ActType>,
        l: usize,
        name: &str,
        ph: usize,
    ) {
        let d = &self.plan.desc;
        let de = d.n_embd;
        let w = self.ws.get(wnorm).f32_slice();
        let ats = self.acts_of(weights);
        // Routed layers also need xn for the float router.
        let packed_only = routed.is_none()
            && !weights.is_empty()
            && weights
                .iter()
                .all(|&id| self.pf_only_q8k(self.ws.get(id), true));
        let fuse4 = packed_only && kernels_sys::fused::enabled();
        let add = std::ptr::eq(src, &pf.x1) && self.defer_residual(l, rows.n);
        let ng = rows.n.div_ceil(4);
        let full = rows.n - rows.n % 4;
        for g in share(pf, ts, ng, 1, ctx.tid) {
            let (a, b) = (4 * g, (4 * g + 4).min(rows.n));
            if fuse4 && b <= full {
                let rb = ActType::Q8K.bytes(de);
                let span = (rows.r0 + a) * de..(rows.r0 + b) * de;
                // SAFETY: this group owns four complete rows, including the
                // residual destination. No other worker reads x1 until the barrier.
                unsafe {
                    let residual = add.then(|| &*pf.x.s(span.clone()));
                    assert!(kernels_sys::fused::rms4(
                        src.s(span),
                        w,
                        pf.act_k.s(a * rb..b * rb),
                        &mut ts.kq,
                        residual,
                        d.rms_eps
                    ));
                }
                continue;
            }
            for i in a..b {
                // SAFETY: rows a..b of xn are owned by this thread; src rows are read-only here.
                unsafe {
                    let s = src.s((rows.r0 + i) * de..(rows.r0 + i + 1) * de);
                    let xn = pf.xn.s(i * de..(i + 1) * de);
                    if packed_only && a == full {
                        let rb = ActType::Q8K.bytes(de);
                        let dst = pf.act_k.s(i * rb..(i + 1) * rb);
                        ops::rms_norm_mul_q8k(
                            s,
                            w,
                            dst,
                            (&mut xn[..QK_K]).try_into().unwrap(),
                            d.rms_eps,
                        );
                    } else {
                        ops::rms_norm_mul(s, w, xn, d.rms_eps);
                    }
                }
            }
            if packed_only && a == full {
                continue;
            }
            for &at in &ats {
                let buf = if at == ActType::Q8K {
                    &pf.act_k
                } else {
                    &pf.act_0
                };
                let rb = at.bytes(de);
                // SAFETY: activation rows a..b are owned by this thread.
                unsafe {
                    if b - a == 4 && b <= full {
                        quantize_mat4_raw(at, pf.xn.p(a * de), buf.p(a * rb), de);
                    } else {
                        for i in a..b {
                            quantize_row_raw(at, pf.xn.p(i * de), buf.p(i * rb), de);
                        }
                    }
                }
            }
            if let Some(at) = routed {
                let rb = at.bytes(de);
                for i in a..b {
                    // SAFETY: as above.
                    unsafe { quantize_row_raw(at, pf.xn.p(i * de), pf.actr.p(i * rb), de) };
                }
            }
            if self.trace.is_some() {
                // SAFETY: own rows.
                let v = unsafe { pf.xn.s(a * de..b * de) }.to_vec();
                self.ptr(l, name, rows.n * de, a * de, &v);
            }
        }
        self.bar(ctx, pf, ph);
    }

    /// Generalized RMS-norm + activation quantization for token range `r0..r0+n` of `src`, writing
    /// to `dst0..dst0+n` of `pf.xn`, `pf.act_k`/`pf.act_0`, and `pf.actr`.
    /// Skips `ats` (forward_mul_mat) quantization for local rows `[0..q_skip)` (multiple of 4)
    /// when those rows are computed directly from f32 on Hexagon HMX!
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_norm_act_sub(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        src: &Sb<f32>,
        r0: usize,
        dst0: usize,
        n: usize,
        wnorm: Tid,
        ats: &[ActType],
        q_skip: usize,
        routed: Option<ActType>,
        tid: usize,
    ) {
        let d = &self.plan.desc;
        let de = d.n_embd;
        let w = self.ws.get(wnorm).f32_slice();
        let ng = n.div_ceil(4);
        let full = n - n % 4;
        for g in share(pf, ts, ng, 1, tid) {
            let (a, b) = (4 * g, (4 * g + 4).min(n));
            for i in a..b {
                // SAFETY: rows dst0+a..dst0+b of xn are owned by this thread; src rows read-only.
                unsafe {
                    let s = src.s((r0 + i) * de..(r0 + i + 1) * de);
                    ops::rms_norm_mul(
                        s,
                        w,
                        pf.xn.s((dst0 + i) * de..(dst0 + i + 1) * de),
                        d.rms_eps,
                    );
                }
            }
            if a >= q_skip {
                for &at in ats {
                    let buf = if at == ActType::Q8K {
                        &pf.act_k
                    } else {
                        &pf.act_0
                    };
                    let rb = at.bytes(de);
                    // SAFETY: activation rows dst0+a..dst0+b are owned by this thread.
                    unsafe {
                        if b - a == 4 && b <= full {
                            quantize_mat4_raw(
                                at,
                                pf.xn.p((dst0 + a) * de),
                                buf.p((dst0 + a) * rb),
                                de,
                            );
                        } else {
                            for i in a..b {
                                quantize_row_raw(
                                    at,
                                    pf.xn.p((dst0 + i) * de),
                                    buf.p((dst0 + i) * rb),
                                    de,
                                );
                            }
                        }
                    }
                }
            }
            if let Some(at) = routed {
                let rb = at.bytes(de);
                for i in a..b {
                    // SAFETY: as above.
                    unsafe {
                        quantize_row_raw(
                            at,
                            pf.xn.p((dst0 + i) * de),
                            pf.actr.p((dst0 + i) * rb),
                            de,
                        )
                    };
                }
            }
        }
    }

    /// Quantize f32 rows `[t0..t0+n)` (width `width`, stride `width`) into `dst_act[t0..t0+n)` in
    /// `forward_mul_mat` 4-row layout. No barrier.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_quant_mat_range(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        at: ActType,
        src: *const f32,
        dst_act: *mut u8,
        t0: usize,
        n: usize,
        width: usize,
        tid: usize,
    ) {
        let rb = at.bytes(width);
        let full = n - n % 4;
        for g in share(pf, ts, n.div_ceil(4), 1, tid) {
            let (a, b) = (4 * g, (4 * g + 4).min(n));
            // SAFETY: rows t0+a..t0+b of dst_act are owned by this thread; src rows read-only.
            unsafe {
                if b - a == 4 && b <= full {
                    quantize_mat4_raw(
                        at,
                        src.add((t0 + a) * width),
                        dst_act.add((t0 + a) * rb),
                        width,
                    );
                } else {
                    for i in a..b {
                        quantize_row_raw(
                            at,
                            src.add((t0 + i) * width),
                            dst_act.add((t0 + i) * rb),
                            width,
                        );
                    }
                }
            }
        }
    }

    /// Build a CPU-only `Dense` op descriptor for token sub-range `[t0..)` (bypassing NPU).
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn dense_cpu_at(
        &self,
        pf: &Pf,
        w_id: Tid,
        t0: usize,
        xin_base: *const f32,
        act_base_opt: Option<*const u8>,
        out_base: *mut f32,
        os: usize,
        add_base: *const f32,
    ) -> Dense {
        let w = *self.ws.get(w_id);
        let act = if w.is_f32() {
            std::ptr::null()
        } else {
            let rb = w.qtype().act().bytes(w.k);
            let base =
                act_base_opt.unwrap_or_else(|| self.act_buf(pf, w.qtype().act()).p(0) as *const u8);
            // SAFETY: t0 * rb is within the activation buffer.
            unsafe { base.add(t0 * rb) }
        };
        let mask = pf.mask.load(Relaxed);
        let tile = !w.is_f32()
            && kernels_sys::gemm_tile_has(w.qtype())
            && if w.qtype() == kernels_sys::QType::Q6K {
                mask & PF_Q6K_TILE != 0
            } else {
                mask & PF_TILE_DENSE != 0
            };
        let cu = if w.is_f32()
            && (mask & PF_F32_CU8 != 0
                || (kernels_sys::glue::ENABLED && w.rows == self.plan.desc.n_expert))
        {
            8
        } else {
            CU
        };
        // SAFETY: t0 is within the buffer row count.
        unsafe {
            Dense {
                w,
                npu: false,
                xin: xin_base.add(t0 * w.k),
                act,
                out: out_base.add(t0 * os),
                os,
                add: if add_base.is_null() {
                    std::ptr::null()
                } else {
                    add_base.add(t0 * os)
                },
                tile,
                cu,
            }
        }
    }

    /// Activation types the quantised weights in `ws` consume.
    fn acts_of(&self, ws: &[Tid]) -> Vec<ActType> {
        let mut v = Vec::new();
        for &id in ws {
            let w = self.ws.get(id);
            if !w.is_f32() {
                let at = w.qtype().act();
                if !v.contains(&at) {
                    v.push(at);
                }
            }
        }
        v
    }

    fn act_buf<'p>(&self, pf: &'p Pf, at: ActType) -> &'p Sb<u8> {
        if at == ActType::Q8K {
            &pf.act_k
        } else {
            &pf.act_0
        }
    }

    /// One unit (weight rows c0..c1) of a dense projection over `n` activation rows.
    fn dense_unit(&self, op: &Dense, n: usize, c0: usize, c1: usize) {
        let w = &op.w;
        let k = w.k;
        #[cfg(feature = "npu-prefill")]
        if self.npu_prefill.as_ref().is_some_and(|p| unsafe {
            p.cpu_f32(
                w.ptr,
                false,
                n,
                c0,
                c1,
                op.xin,
                op.out.add(c0),
                op.os,
                if op.add.is_null() {
                    op.add
                } else {
                    op.add.add(c0)
                },
            )
        }) {
            return;
        }
        #[cfg(feature = "f32-reference")]
        if let Some(reference) = &self.f32_reference {
            if !w.is_f32() {
                for c in c0..c1 {
                    reference.with_row(w.ptr, 0, c, |row| {
                        for t in 0..n {
                            // SAFETY: the unit owns these complete output columns;
                            // inputs are f32 and immutable after the norm barrier.
                            unsafe {
                                let mut y =
                                    ffi::oxe_vec_dot_f32(k as i32, row.as_ptr(), op.xin.add(t * k));
                                if !op.add.is_null() {
                                    y += *op.add.add(t * op.os + c);
                                }
                                *op.out.add(t * op.os + c) = y;
                            }
                        }
                    });
                }
                return;
            }
        }
        #[cfg(feature = "npu-prefill")]
        if op.npu {
            debug_assert!(c0 == 0 && c1 == w.rows);
            // SAFETY: this op is one indivisible work unit; complete inputs are
            // read-only until the phase barrier, and it alone owns all outputs.
            if unsafe {
                self.npu_prefill
                    .as_ref()
                    .expect("prepared registry")
                    .run(w.ptr, n, op.xin, op.out, op.os, op.add)
            } {
                return;
            }
            // A latched/failed accelerator keeps this SAME one-unit shape.
            // The CPU overwrites the entire projection before any consumer.
        }
        // SAFETY: the unit owns out columns c0..c1 of all n rows; inputs are read-only.
        unsafe {
            if w.is_f32() {
                // FMOPA keeps the sixteen independent FMA chains and
                // NEON reduction order. The tail stays on vec_dot.
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                let start = if n >= 64
                    && c1 - c0 >= 32
                    && kernels_sys::sme_router(
                        op.xin,
                        w.f32().add(c0 * k),
                        op.out.add(c0),
                        op.os,
                        n - n % 16,
                        c1 - c0,
                        k,
                    ) {
                    n - n % 16
                } else {
                    0
                };
                #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
                let start = 0;
                let start = if start == 0
                    && kernels_sys::glue::ENABLED
                    && w.rows == self.plan.desc.n_expert
                    && kernels_sys::glue::project(
                        w.f32().add(c0 * k),
                        self.router_high.get(&w.ptr).map(|v| &v[c0 * k..]),
                        op.xin,
                        op.out.add(c0),
                        k,
                        n,
                        c1 - c0,
                        op.os,
                    ) {
                    n
                } else {
                    start
                };
                for t in start..n {
                    for c in c0..c1 {
                        *op.out.add(t * op.os + c) =
                            ffi::oxe_vec_dot_f32(k as i32, w.f32().add(c * k), op.xin.add(t * k));
                    }
                }
            } else {
                let q = w.qtype();
                let rb = q.act().bytes(k);
                let full = n - n % 4;
                #[cfg(feature = "hyperdrive")]
                let skip = if self.gpu.enabled && n < 128 && c0 == 0 && !op.npu {
                    self.gpu.dense(w, full, c1, op.act, op.out, op.os)
                } else {
                    0
                };
                #[cfg(not(feature = "hyperdrive"))]
                let skip = 0;
                if full > skip {
                    if op.tile {
                        kernels_sys::gemm_tile_raw(
                            q,
                            k,
                            op.out.add(skip * op.os + c0),
                            op.os,
                            w.rows_ptr(0, c0),
                            op.act.add(skip * rb),
                            full - skip,
                            c1 - c0,
                        );
                    } else {
                        gemm_raw(
                            q,
                            k,
                            op.out.add(skip * op.os + c0),
                            op.os,
                            w.rows_ptr(0, c0),
                            op.act.add(skip * rb),
                            full - skip,
                            c1 - c0,
                        );
                    }
                }
                for t in full..n {
                    gemv_raw(
                        q,
                        k,
                        op.out.add(t * op.os + c0),
                        w.rows_ptr(0, c0),
                        op.act.add(t * rb),
                        c1 - c0,
                    );
                }
            }
            if !op.add.is_null() {
                for t in 0..n {
                    for c in c0..c1 {
                        let o = op.out.add(t * op.os + c);
                        *o += *op.add.add(t * op.os + c);
                    }
                }
            }
        }
    }

    /// Batch the busiest expert down projections. Each projection owns one
    /// column panel, with route positions kept in their original slot order.
    #[cfg(all(
        target_os = "macos",
        target_arch = "aarch64",
        not(feature = "f32-reference")
    ))]
    fn metal_experts(pf: &Pf, w: &WeightRef, first: usize, count: usize, stride: usize) -> bool {
        use kernels_sys::metal::{execute, Projection};
        let crate::weights::Layout::Packed(q) = w.layout else {
            return false;
        };
        if w.k > 4096 || count == 0 || count > 8 {
            return false;
        }
        // SAFETY: the normal units and route arrays are frozen at the
        // layer barrier. The first ticket exclusively owns these units,
        // including all CPU fallbacks. No device state survives the call.
        unsafe {
            let units = std::slice::from_raw_parts(pf.units.p(first), count);
            let mut slots = Vec::with_capacity(count);
            for &(e, c0, c1) in units {
                let e = e as usize;
                if e >= w.n_expert || c0 != 0 || c1 as usize != DOWN_CU || w.rows < DOWN_CU {
                    return false;
                }
                let start = *pf.off.p(e) as usize;
                let end = *pf.off.p(e + 1) as usize;
                if start >= end || end > pf.order.len || end - start > 128 {
                    return false;
                }
                slots.push(std::slice::from_raw_parts(pf.order.p(start), end - start));
            }
            let m = slots
                .iter()
                .map(|s| s.len())
                .max()
                .unwrap()
                .next_multiple_of(4);
            let rb = q.act().bytes(w.k);
            let mut inputs = vec![0u8; count * m * rb];
            let mut results = vec![0f32; count * m * DOWN_CU];
            let mut group = Vec::with_capacity(count);
            for (((&(e, _, _), list), a), y) in units
                .iter()
                .zip(&slots)
                .zip(inputs.chunks_exact_mut(m * rb))
                .zip(results.chunks_exact_mut(m * DOWN_CU))
            {
                for t in (0..m).step_by(4) {
                    let src = std::array::from_fn(|j| {
                        pf.hq
                            .p(list[(t + j).min(list.len() - 1)] as usize * rb)
                            .cast_const()
                    });
                    interleave_rows4_raw(q.act(), &src, a.as_mut_ptr().add(t * rb), w.k);
                }
                group.push(Projection {
                    q,
                    k: w.k,
                    weights: std::slice::from_raw_parts(
                        w.rows_ptr(e as usize, 0),
                        q.row_bytes(w.k) * DOWN_CU,
                    ),
                    activations: a,
                    output: y,
                });
            }
            if !execute(m, true, &mut group) {
                return false;
            }
            for (list, y) in slots.iter().zip(results.chunks_exact(m * DOWN_CU)) {
                for (&s, row) in list.iter().zip(y.as_chunks::<DOWN_CU>().0) {
                    std::ptr::copy_nonoverlapping(
                        row.as_ptr(),
                        pf.dn.p(s as usize * stride),
                        DOWN_CU,
                    );
                }
            }
        }
        true
    }

    #[cfg(all(
        target_os = "macos",
        target_arch = "aarch64",
        not(feature = "f32-reference")
    ))]
    fn metal_dense(ops: &[Dense], n: usize, cols: usize) -> bool {
        use kernels_sys::metal::{execute, Projection};
        let full = n - n % 4;
        let mut outputs: Vec<_> = ops
            .iter()
            .map(|op| vec![0f32; full * cols.min(op.w.rows)])
            .collect();
        // SAFETY: same live packed rows and activation ranges as dense_unit.
        // Ticket zero exclusively owns the reserved prefixes. Staging
        // preserves strided destinations and possible residual aliases.
        unsafe {
            let mut group: Vec<_> = ops
                .iter()
                .zip(&mut outputs)
                .map(|(op, y)| {
                    let w = &op.w;
                    let cols = cols.min(w.rows);
                    let q = w.qtype();
                    Projection {
                        q,
                        k: w.k,
                        weights: std::slice::from_raw_parts(
                            w.rows_ptr(0, 0),
                            q.row_bytes(w.k) * cols,
                        ),
                        activations: std::slice::from_raw_parts(op.act, q.act().bytes(w.k) * full),
                        output: y,
                    }
                })
                .collect();
            let run = if kernels_sys::sme::forced() {
                kernels_sys::sme::execute
            } else {
                execute
            };
            if !run(full, false, &mut group) {
                return false;
            }
            for (op, y) in ops.iter().zip(outputs) {
                let w = &op.w;
                let cols = cols.min(w.rows);
                let q = w.qtype();
                for t in 0..n {
                    let dst = op.out.add(t * op.os);
                    if t < full {
                        std::ptr::copy_nonoverlapping(y.as_ptr().add(t * cols), dst, cols);
                    } else {
                        gemv_raw(
                            q,
                            w.k,
                            dst,
                            w.rows_ptr(0, 0),
                            op.act.add(t * q.act().bytes(w.k)),
                            cols,
                        );
                    }
                    if !op.add.is_null() {
                        for c in 0..cols {
                            *dst.add(c) += *op.add.add(t * op.os + c);
                        }
                    }
                }
            }
        }
        true
    }

    /// Run the dense projections `ops` (dynamic units of CU weight rows) over n rows. No barrier.
    fn pf_dense(&self, pf: &Pf, ts: &mut PfThread, ops: &[Dense], n: usize) {
        let ctr = step_ctr(pf, ts);
        let next = || ctr.fetch_add(1, Relaxed);
        #[cfg(all(
            test,
            target_os = "macos",
            target_arch = "aarch64",
            not(feature = "f32-reference")
        ))]
        let probe = self.test_metal.is_some() && (4..=512).contains(&n);
        #[cfg(all(
            not(test),
            target_os = "macos",
            target_arch = "aarch64",
            not(feature = "f32-reference")
        ))]
        let probe = false;
        // All projections of a conventional transformer group can use Metal
        // when the complete group fits the executor's staging budget. Keep
        // normalization, KV writes and residuals on the normal CPU schedule.
        #[cfg(all(
            target_os = "macos",
            target_arch = "aarch64",
            not(feature = "f32-reference")
        ))]
        let whole = probe
            || (self.plan.desc.transformer.is_some()
                && kernels_sys::metal::prefill()
                && (128..=4096).contains(&n));
        // Ticket zero owns a column prefix of each projection in the group.
        // Peers compute disjoint suffixes while Metal runs. All workers
        // advance step_ctr and meet at the caller's normal phase barrier.
        #[cfg(all(
            target_os = "macos",
            target_arch = "aarch64",
            not(feature = "f32-reference")
        ))]
        if (whole
            || ((kernels_sys::metal::forced() || kernels_sys::sme::forced())
                && (64..=512).contains(&n))
            || (kernels_sys::metal::prefill()
                && (128..=4096).contains(&n)
                && ops.iter().any(|op| op.w.rows >= 2048)
                && ops.len() <= 3))
            && !ops.is_empty()
            && ops.len() <= 8
            && ops.iter().all(|op| {
                #[cfg(feature = "npu-prefill")]
                if op.npu {
                    return false;
                }
                matches!(
                    op.w.layout,
                    crate::weights::Layout::Packed(
                        kernels_sys::QType::Q4K
                            | kernels_sys::QType::Q6K
                            | kernels_sys::QType::Q8_0
                    )
                ) && op.w.n_expert == 1
                    && op.w.k <= 16384
                    && op.cu == CU
                    && (op.w.rows >= CU || whole)
                    && op.w.rows <= 16384
            })
        {
            let units = ops.iter().map(|op| op.units()).sum::<usize>();
            if whole
                && ops
                    .iter()
                    .map(|op| (op.w.qtype().act().bytes(op.w.k) + 4 * op.w.rows) * n)
                    .sum::<usize>()
                    <= 64 << 20
            {
                if next() == 0 {
                    let cols = ops.iter().map(|op| op.w.rows).max().unwrap();
                    if Self::metal_dense(ops, n, cols) {
                        #[cfg(test)]
                        if let Some(count) = &self.test_metal {
                            count.fetch_add(1, Relaxed);
                        }
                    } else {
                        for op in ops {
                            for start in (0..op.w.rows).step_by(CU) {
                                self.dense_unit(op, n, start, (start + CU).min(op.w.rows));
                            }
                        }
                    }
                }
                return;
            }
            let prefix = if kernels_sys::sme::forced() {
                1
            } else if kernels_sys::metal::prefill() {
                // Q4_K needs a second accumulator for the minimum correction.
                // Limit the whole group, including packed activations, to
                // the encoder budget before allocating output staging.
                let divisor = if ops.iter().any(|op| op.w.qtype() == kernels_sys::QType::Q4K) {
                    6
                } else {
                    3
                };
                let inputs = ops
                    .iter()
                    .map(|op| op.w.qtype().act().bytes(op.w.k))
                    .sum::<usize>();
                let available = ((64 << 20) / n).saturating_sub(inputs);
                (units / (divisor * ops.len()))
                    .max(1)
                    .min(available / (4 * CU * ops.len()))
                    .min(ops.iter().map(|op| op.w.rows / CU).min().unwrap())
            } else {
                (units / (16 * ops.len()))
                    .clamp(1, 4)
                    .min(ops.iter().map(|op| op.w.rows / CU).min().unwrap())
            };
            let cols = prefix * CU;
            let mut ticket = next();
            if ticket == 0 {
                if cols != 0 && !Self::metal_dense(ops, n, cols) {
                    for op in ops {
                        self.dense_unit(op, n, 0, cols);
                    }
                }
                ticket = next();
            }
            while ticket <= units - prefix * ops.len() {
                let mut u = ticket - 1;
                for op in ops {
                    let count = op.units() - prefix;
                    if u < count {
                        let c0 = cols + u * CU;
                        self.dense_unit(op, n, c0, (c0 + CU).min(op.w.rows));
                        break;
                    }
                    u -= count;
                }
                ticket = next();
            }
            return;
        }
        let total: usize = ops.iter().map(|o| o.units()).sum();
        #[cfg(feature = "hyperdrive")]
        let reserved = if self.gpu.enabled
            && (128..=2048).contains(&n)
            && self.npu_prefill.is_none()
            && !cfg!(feature = "f32-reference")
            && ops.first().is_some_and(|op| {
                op.cu == CU
                    && !op.npu
                    && op.w.rows >= 1024
                    && op.w.k <= 4096
                    && op.w.n_expert == 1
                    && matches!(
                        op.w.layout,
                        crate::weights::Layout::Packed(
                            kernels_sys::QType::Q4K | kernels_sys::QType::Q6K
                        )
                    )
                    && !self.ws.streams(&op.w, self.n_slots)
            }) {
            (ops[0].w.rows / 8 / CU).min(4)
        } else {
            0
        };
        #[cfg(not(feature = "hyperdrive"))]
        let reserved = 0;
        // All peers agree on the row grid even if the pool was reused
        // with a different CPU mask. Restrict this to CPU tile projections.
        if ts.m2_weight != 0
            && reserved == 0
            && n >= 128
            && ops.iter().all(|op| {
                #[cfg(feature = "npu-prefill")]
                if op.npu {
                    return false;
                }
                op.tile && op.w.rows.is_multiple_of(8)
            })
        {
            let rows: usize = ops.iter().map(|op| op.w.rows).sum();
            while let Some(range) = m2_columns(ctr, rows, ts.m2_weight) {
                let mut base = 0;
                for op in ops {
                    let start = range.start.saturating_sub(base);
                    let end = range.end.saturating_sub(base).min(op.w.rows);
                    if start < end {
                        self.dense_unit(op, n, start, end);
                    }
                    base += op.w.rows;
                    if base >= range.end {
                        break;
                    }
                }
            }
            return;
        }
        let drain = |mut u: usize| {
            while u < total {
                if u >= reserved {
                    for op in ops {
                        if u < op.units() {
                            let c0 = u * op.cu;
                            self.dense_unit(op, n, c0, (c0 + op.cu).min(op.w.rows));
                            break;
                        }
                        u -= op.units();
                    }
                }
                u = next();
            }
        };
        let first = next();
        #[cfg(feature = "hyperdrive")]
        if first == 0 && reserved != 0 {
            let op = &ops[0];
            let rows = reserved * CU;
            // SAFETY: only ticket zero owns the prefix. Every other worker
            // skips it, including when submission or parity checks fail.
            if !unsafe {
                self.gpu
                    .overlap(&op.w, rows, n, op.act, op.out, op.os, op.add, || {
                        drain(next())
                    })
            } {
                self.dense_unit(op, n, 0, rows);
                drain(next());
            }
            return;
        }
        drain(first);
    }

    #[expect(clippy::too_many_arguments)]
    fn dense(
        &self,
        pf: &Pf,
        n: usize,
        w: Tid,
        xin: *const f32,
        out: *mut f32,
        os: usize,
        add: *const f32,
    ) -> Dense {
        let w = *self.ws.get(w);
        let act = if w.is_f32() {
            std::ptr::null()
        } else {
            self.act_buf(pf, w.qtype().act()).p(0) as *const u8
        };
        let mask = pf.mask.load(Relaxed);
        let tile = !w.is_f32()
            && kernels_sys::gemm_tile_has(w.qtype())
            && if w.qtype() == kernels_sys::QType::Q6K {
                mask & PF_Q6K_TILE != 0
            } else {
                mask & PF_TILE_DENSE != 0
            };
        let cu = if w.is_f32()
            && (mask & PF_F32_CU8 != 0
                || (kernels_sys::glue::ENABLED && w.rows == self.plan.desc.n_expert))
        {
            8
        } else {
            CU
        };
        // Limit the last outstanding unit on a mixed-speed M2 team.
        // Keep four complete 8-row groups and the same per-row dot order.
        let cu = if pf.nth > 4
            && n >= 128
            && w.rows <= 4096
            && tile
            && self.plan.desc.arch == "nanbeige"
            && sched::is_linux_m2()
        {
            32
        } else {
            cu
        };
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let cu = if w.is_f32()
            && (64..=512).contains(&n)
            && (256..=4096).contains(&w.k)
            && (32..=256).contains(&w.rows)
            && (w.rows | w.k).is_multiple_of(16)
            && kernels_sys::sme_enabled()
        {
            // Give a single worker the router while peers run shared
            // projections. Splitting it creates contention on shared ZA.
            w.rows
        } else {
            cu
        };
        #[cfg(feature = "npu-prefill")]
        let npu = self
            .npu_prefill
            .as_ref()
            .is_some_and(|p| p.selected(w.ptr, n));
        #[cfg(feature = "npu-prefill")]
        let cu = if npu { w.rows } else { cu };
        #[cfg(not(feature = "npu-prefill"))]
        let _ = n;
        Dense {
            w,
            xin,
            act,
            out,
            os,
            add,
            tile,
            cu,
            #[cfg(feature = "npu-prefill")]
            npu,
        }
    }

    // ------------------------------------------------------------ delta-net layer

    fn pf_recurrent(&self, ctx: &mut Ctx, pf: &Pf, ts: &mut PfThread, l: usize, n: usize) {
        let d = &self.plan.desc;
        let lt = &self.plan.layers[l];
        let Mixer::Recurrent {
            qkv,
            z,
            beta,
            alpha,
            conv1d,
            a,
            dt_bias,
            norm,
            out,
        } = lt.mixer
        else {
            unreachable!()
        };
        let (tid, nth) = (ctx.tid, pf.nth);
        let (ds, nk, nv, hv) = (
            d.ssm_d_state,
            d.ssm_n_kheads,
            d.ssm_n_vheads,
            d.ssm_head_v_dim(),
        );
        let nch = d.ssm_conv_channels();
        let di = d.ssm_d_inner;
        let eps = d.rms_eps;
        let trace = self.trace.is_some();

        // [1] attn_norm + activations of qkv / z / beta / alpha
        self.pf_norm_act(
            ctx,
            pf,
            ts,
            &pf.x,
            Rows { r0: 0, n },
            lt.attn_norm,
            &[qkv, z, beta, alpha],
            None,
            l,
            "attn_norm",
            PH_REC_NORM_QUANT,
        );

        // [2] projections (with PF_WAIT_DIET the z projection moves to phase [5])
        let pmask = pf.mask.load(Relaxed);
        let diet = pmask & PF_WAIT_DIET != 0 && !trace;
        let fuse_conv = pmask & PF_CONV_FUSE != 0 && !trace;
        let xn = pf.xn.p(0) as *const f32;
        let zop = self.dense(pf, n, z, xn, pf.z.p(0), di, std::ptr::null());
        // causal conv (+ state) and SiLU of channels c0..c1 over the n tokens (phase [3], or inside
        // the qkv units with PF_CONV_FUSE)
        let ri = self.rec_index[l];
        // M3.1: recurrent state of the current slot (MTP verify slots)
        let cur = self.cur_slot.load(Relaxed);
        let (cb, sb) = (cur * self.conv_len_all, cur * self.ssm_len_all);
        let kc = d.ssm_conv_kernel;
        let conv_len = (kc - 1) * nch;
        let wconv = self.ws.get(conv1d).f32_slice();
        let conv_chunk = |c0: usize, c1: usize| {
            // SAFETY: conv-state rows and conv output columns c0..c1 are owned by the caller's unit;
            // the qkv columns c0..c1 of all tokens are complete (same unit, or the barrier).
            unsafe {
                let cs = self
                    .conv_state
                    .at(cb + ri * conv_len + c0 * (kc - 1)..cb + ri * conv_len + c1 * (kc - 1));
                for t in 0..n {
                    ffi::oxe_ssm_conv_step_f32(
                        cs.as_mut_ptr(),
                        pf.qkv.p(t * nch + c0),
                        wconv[c0 * kc..].as_ptr(),
                        (c1 - c0) as i32,
                        kc as i32,
                        pf.conv.p(t * nch + c0),
                    );
                    // SiLU in place (ggml_vec_silu_f32 is element-wise; chunks that are multiples of
                    // 16 channels keep every element on the same NEON path as llama.cpp's full row)
                    let row = pf.conv.s(t * nch + c0..t * nch + c1);
                    ffi::oxe_silu_f32((c1 - c0) as i32, row.as_mut_ptr(), row.as_ptr());
                }
            }
        };
        {
            let d_qkv = self.dense(pf, n, qkv, xn, pf.qkv.p(0), nch, std::ptr::null());
            let d_beta = self.dense(pf, n, beta, xn, pf.beta.p(0), nv, std::ptr::null());
            let d_alpha = self.dense(pf, n, alpha, xn, pf.alpha.p(0), nv, std::ptr::null());
            let d_z = self.dense(pf, n, z, xn, pf.z.p(0), di, std::ptr::null());
            let with_z = [d_qkv, d_z, d_beta, d_alpha];
            let ops: &[Dense] = if diet { &with_z[..1] } else { &with_z[..2] };
            // (order: qkv first, then z unless it moved, then beta, alpha)
            let tail = [with_z[2].clone_op(), with_z[3].clone_op()];
            if fuse_conv && d_qkv_units_ok(&with_z[0]) {
                // PF_CONV_FUSE: the pf_dense loop with the conv of a qkv unit's channels right after it
                let all: Vec<&Dense> = ops.iter().chain(tail.iter()).collect();
                let ctr = step_ctr(pf, ts);
                let total: usize = all.iter().map(|o| o.units()).sum();
                loop {
                    let mut u = ctr.fetch_add(1, Relaxed);
                    if u >= total {
                        break;
                    }
                    for (oi, op) in all.iter().enumerate() {
                        if u < op.units() {
                            let c0 = u * op.cu;
                            let c1 = (c0 + op.cu).min(op.w.rows);
                            self.dense_unit(op, n, c0, c1);
                            if oi == 0 {
                                conv_chunk(c0, c1);
                            }
                            break;
                        }
                        u -= op.units();
                    }
                }
            } else {
                let all: Vec<Dense> = ops
                    .iter()
                    .chain(tail.iter())
                    .map(|o| o.clone_op())
                    .collect();
                self.pf_dense(pf, ts, &all, n);
            }
        }
        self.bar(ctx, pf, PH_REC_PROJ_DENSE);
        if trace && tid == 0 {
            // SAFETY: complete and read-only after the barrier.
            unsafe {
                self.ptr(l, "linear_attn_qkv_mixed", n * nch, 0, pf.qkv.s(0..n * nch));
                self.ptr(l, "z", n * di, 0, pf.z.s(0..n * di));
                self.ptr(l, "beta", n * nv, 0, pf.beta.s(0..n * nv));
                self.ptr(l, "alpha", n * nv, 0, pf.alpha.s(0..n * nv));
            }
        }
        if self.trace.is_some() {
            self.bar(ctx, pf, PH_TRACE); // trace snapshots must not race with the next step
        }

        // [3] causal conv (+ state) and SiLU, by channel chunks, token by token (done inside the qkv
        //     units with PF_CONV_FUSE: no work and no barrier here then)
        // (chunks are multiples of 16 channels, so ggml_vec_silu_f32 takes the same NEON path for
        // every element as on llama.cpp's full row; PF_WAIT_DIET: 128-channel units, dynamic)
        let conv_fused = fuse_conv && d_qkv_units_ok_w(self.ws.get(qkv));
        if !conv_fused {
            let cc = if diet { 128 } else { 256 };
            let conv_ctr = step_ctr(pf, ts);
            let conv_units = nch.div_ceil(cc);
            let mut conv_static = split(conv_units, tid, nth);
            loop {
                let u = if diet {
                    conv_ctr.fetch_add(1, Relaxed)
                } else {
                    match conv_static.next() {
                        Some(u) => u,
                        None => break,
                    }
                };
                if u >= conv_units {
                    break;
                }
                conv_chunk(u * cc, ((u + 1) * cc).min(nch));
            }
            self.bar(ctx, pf, PH_REC_CONV_SILU);
        }
        if trace && tid == 0 {
            // SAFETY: complete after the barrier.
            unsafe { self.ptr(l, "conv_output_silu", n * nch, 0, pf.conv.s(0..n * nch)) };
        }
        if self.trace.is_some() {
            self.bar(ctx, pf, PH_TRACE); // trace snapshots must not race with the next step
        }

        // [4] l2 norm of q, k (per token, key head); gates and beta (per token, value head)
        let (wa, wdt) = (self.ws.get(a).f32_slice(), self.ws.get(dt_bias).f32_slice());
        for t in share(pf, ts, n, 2, tid) {
            // SAFETY: token t's rows are owned by this thread in this step.
            unsafe {
                for g in 0..nk {
                    ops::gdn_l2_norm(pf.conv.s(t * nch + g * ds..t * nch + (g + 1) * ds), eps);
                    ops::gdn_l2_norm(
                        pf.conv
                            .s(t * nch + nk * ds + g * ds..t * nch + nk * ds + (g + 1) * ds),
                        eps,
                    );
                }
                for vh in 0..nv {
                    let ab = [*pf.alpha.p(t * nv + vh) + wdt[vh]];
                    let mut sp = [0f32];
                    ops::softplus(&ab, &mut sp);
                    *pf.gate.p(t * nv + vh) = sp[0] * wa[vh];
                    *pf.beta_s.p(t * nv + vh) = ops::sigmoid1(*pf.beta.p(t * nv + vh));
                }
            }
        }
        self.bar(ctx, pf, PH_REC_L2_GATES);
        if trace && tid == 0 {
            // SAFETY: complete after the barrier.
            unsafe {
                let mut q = Vec::with_capacity(n * nk * ds);
                let mut k = Vec::with_capacity(n * nk * ds);
                for t in 0..n {
                    q.extend_from_slice(pf.conv.s(t * nch..t * nch + nk * ds));
                    k.extend_from_slice(pf.conv.s(t * nch + nk * ds..t * nch + 2 * nk * ds));
                }
                self.ptr(l, "q_conv_predelta", q.len(), 0, &q);
                self.ptr(l, "k_conv_predelta", k.len(), 0, &k);
                self.ptr(l, "gate", n * nv, 0, pf.gate.s(0..n * nv));
                self.ptr(l, "beta_sigmoid", n * nv, 0, pf.beta_s.s(0..n * nv));
            }
        }
        if self.trace.is_some() {
            self.bar(ctx, pf, PH_TRACE); // trace snapshots must not race with the next step
        }

        // [5] gated delta rule per value head over the tokens, then the gated RMSNorm with z
        let ssm_len = nv * hv * hv;
        let wn = self.ws.get(norm).f32_slice();
        let ctr = step_ctr(pf, ts);
        let next = || ctr.fetch_add(1, Relaxed);
        let gdn_x4 = pf.mask.load(Relaxed) & PF_GDN_X4 != 0;
        let z_units = if diet { zop.units() } else { 0 };
        loop {
            let vh = next();
            if vh >= nv + z_units {
                break;
            }
            if vh >= nv {
                // PF_WAIT_DIET: a unit of the z projection (threads that got fewer heads take these)
                let c0 = (vh - nv) * zop.cu;
                self.dense_unit(&zop, n, c0, (c0 + zop.cu).min(zop.w.rows));
                continue;
            }
            let kh = vh % nk;
            // SAFETY: the state of value head vh and O columns of vh are owned by this unit.
            unsafe {
                let s = self
                    .ssm_state
                    .at(sb + ri * ssm_len + vh * hv * hv..sb + ri * ssm_len + (vh + 1) * hv * hv);
                for t in 0..n {
                    let base = t * nch;
                    let step = if gdn_x4 {
                        ffi::oxe_gated_delta_net_step_f32_x4
                    } else {
                        ffi::oxe_gated_delta_net_step_f32
                    };
                    step(
                        s.as_mut_ptr(),
                        pf.conv.p(base + kh * ds),
                        pf.conv.p(base + nk * ds + kh * ds),
                        pf.conv.p(base + 2 * nk * ds + vh * hv),
                        *pf.gate.p(t * nv + vh),
                        *pf.beta_s.p(t * nv + vh),
                        hv as i64,
                        ts.delta.as_mut_ptr(),
                        ts.gout.as_mut_ptr(),
                    );
                    if trace {
                        self.ptr(l, "attn_output", n * nv * hv, (t * nv + vh) * hv, &ts.gout);
                    }
                    let o = pf.o.s(t * di + vh * hv..t * di + (vh + 1) * hv);
                    if diet {
                        // z is still being computed in this phase: the gate is applied in [6]
                        ops::rms_norm_mul(&ts.gout, wn, o, eps);
                    } else {
                        if kernels_sys::fused::gdn_gate(
                            &ts.gout,
                            wn,
                            pf.z.s(t * di + vh * hv..t * di + (vh + 1) * hv),
                            o,
                            eps,
                        ) {
                            continue;
                        }
                        ops::rms_norm_mul(&ts.gout, wn, &mut ts.tmpn[..hv], eps);
                        ops::silu(pf.z.s(t * di + vh * hv..t * di + (vh + 1) * hv), &mut ts.zs);
                        for j in 0..hv {
                            o[j] = ts.tmpn[j] * ts.zs[j];
                        }
                    }
                }
            }
        }
        self.bar(ctx, pf, PH_REC_DELTA_RULE);

        // [6] ssm_out (+ residual) -> x1
        // (with PF_WAIT_DIET the SiLU(z) gate of [5] is applied there, row group by row group, before the quantise)
        self.pf_mixer_out(
            ctx,
            pf,
            ts,
            l,
            n,
            out,
            di,
            "linear_attn_out",
            PH_REC_OUT_QUANT,
            PH_REC_OUT_DENSE,
            if diet { Some((nv, hv)) } else { None },
        );
    }

    /// Quantise O, project with `wout`, add the layer input: x1 = W.o + x (all n rows). The
    /// quantise and the projection end with barriers of phases `phq` and `phd`.
    /// Cooperative chunked HMX single-linear projection over `[0..t_npu)` in staging-safe chunks
    /// of `chunk_n` rows, overlapping chunk 0 with `on_chunk0_cpu` on all CPU workers.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_npu_dense_chunks(
        &self,
        ctx: &mut Ctx,
        npu: &crate::npu_prefill::Prefill,
        key: usize,
        t_npu: usize,
        chunk_n: usize,
        k: usize,
        x_base: *const f32,
        out_base: *mut f32,
        os: usize,
        add_base: *const f32,
        nth: usize,
        mut on_chunk0_cpu: impl FnMut(&mut Ctx),
    ) -> bool {
        let tid = ctx.tid;
        let mut row0 = 0usize;
        while row0 < t_npu {
            let cn = chunk_n.min(t_npu - row0);
            if tid == 0 {
                // SAFETY: tid == 0 owns act[0] setup before barrier.
                unsafe { npu.dense_begin_pack(key, 0, cn) };
            }
            ctx.barrier();
            // SAFETY: disjoint 32-row tiles across threads.
            unsafe { npu.pack_active_slice(0, x_base.add(row0 * k), tid, nth) };
            ctx.barrier();
            let submitted = if tid == 0 {
                // SAFETY: pack barrier complete.
                unsafe { npu.submit_active_dense(0) }
            } else {
                false
            };
            if row0 == 0 {
                on_chunk0_cpu(ctx);
            }
            if tid == 0 {
                if submitted {
                    // SAFETY: tid == 0 awaits the single in-flight dense job.
                    unsafe { npu.wait_dense_begin_unpack() };
                } else {
                    // SAFETY: prevent stale unpack_slot.ok from an earlier chunk.
                    unsafe { npu.clear_unpack_slot() };
                }
            }
            ctx.barrier();
            let add_ptr = if add_base.is_null() {
                std::ptr::null()
            } else {
                unsafe { add_base.add(row0 * os) }
            };
            // SAFETY: out_base != add_base; disjoint tiles across threads.
            unsafe { npu.unpack_active_single(out_base.add(row0 * os), os, add_ptr, tid, nth) };
            ctx.barrier();
            if !unsafe { npu.finish_unpack_dense(tid) } {
                return false;
            }
            row0 += cn;
        }
        true
    }

    /// Cooperative chunked HMX fused two-output projection over `[0..t_npu)` in staging-safe
    /// chunks of `chunk_n` rows, overlapping chunk 0 with `on_chunk0_cpu` on all CPU workers.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_npu_fused_chunks(
        &self,
        ctx: &mut Ctx,
        npu: &crate::npu_prefill::Prefill,
        key_a: usize,
        key_b: usize,
        t_npu: usize,
        chunk_n: usize,
        k: usize,
        x_base: *const f32,
        out_a: *mut f32,
        o_a: usize,
        out_b: *mut f32,
        o_b: usize,
        nth: usize,
        mut on_chunk0_cpu: impl FnMut(&mut Ctx),
    ) -> bool {
        let tid = ctx.tid;
        let mut row0 = 0usize;
        while row0 < t_npu {
            let cn = chunk_n.min(t_npu - row0);
            if tid == 0 {
                // SAFETY: tid == 0 owns act[0] setup before barrier.
                unsafe { npu.fused_begin_pack(key_a, key_b, 0, cn) };
            }
            ctx.barrier();
            // SAFETY: disjoint 32-row tiles across threads.
            unsafe { npu.pack_active_slice(0, x_base.add(row0 * k), tid, nth) };
            ctx.barrier();
            let submitted = if tid == 0 {
                // SAFETY: pack barrier complete.
                unsafe { npu.submit_active_dense(0) }
            } else {
                false
            };
            if row0 == 0 {
                on_chunk0_cpu(ctx);
            }
            if tid == 0 {
                if submitted {
                    // SAFETY: tid == 0 awaits the single in-flight dense job.
                    unsafe { npu.wait_dense_begin_unpack() };
                } else {
                    // SAFETY: prevent stale unpack_slot.ok from an earlier chunk.
                    unsafe { npu.clear_unpack_slot() };
                }
            }
            ctx.barrier();
            // SAFETY: disjoint tiles across threads; zero extra copy.
            unsafe {
                npu.unpack_active_fused(out_a.add(row0 * o_a), out_b.add(row0 * o_b), tid, nth);
            }
            ctx.barrier();
            if !unsafe { npu.finish_unpack_dense(tid) } {
                return false;
            }
            row0 += cn;
        }
        true
    }

    /// Cooperative chunked W9-3 chained `OXN_GF_SWIGLU -> down` (`run_swiglu_and_down`) over
    /// `[0..t_npu)` in staging-safe chunks of `chunk_n` rows, overlapping chunk 0 with
    /// `on_chunk0_cpu` on all CPU workers (zero host SwiGLU round-trip).
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_npu_swiglu_down_chunks(
        &self,
        ctx: &mut Ctx,
        npu: &crate::npu_prefill::Prefill,
        g_key: usize,
        u_key: usize,
        d_key: usize,
        t_npu: usize,
        chunk_n: usize,
        k: usize,
        x_base: *const f32,
        out_base: *mut f32,
        os: usize,
        add_base: *const f32,
        nth: usize,
        mut on_chunk0_cpu: impl FnMut(&mut Ctx),
    ) -> bool {
        let tid = ctx.tid;
        let mut row0 = 0usize;
        while row0 < t_npu {
            let cn = chunk_n.min(t_npu - row0);
            if tid == 0 {
                // SAFETY: tid == 0 owns act[0] setup before barrier.
                unsafe { npu.swiglu_down_begin_pack(g_key, u_key, d_key, 0, cn) };
            }
            ctx.barrier();
            // SAFETY: disjoint 32-row tiles across threads.
            unsafe { npu.pack_active_slice(0, x_base.add(row0 * k), tid, nth) };
            ctx.barrier();
            let submitted = if tid == 0 {
                // SAFETY: pack barrier complete.
                unsafe { npu.submit_active_dense(0) }
            } else {
                false
            };
            if row0 == 0 {
                on_chunk0_cpu(ctx);
            }
            if tid == 0 {
                if submitted {
                    // SAFETY: tid == 0 awaits the single in-flight dense job.
                    unsafe { npu.wait_dense_begin_unpack() };
                } else {
                    // SAFETY: prevent stale unpack_slot.ok from an earlier chunk.
                    unsafe { npu.clear_unpack_slot() };
                }
            }
            ctx.barrier();
            let add_ptr = if add_base.is_null() {
                std::ptr::null()
            } else {
                unsafe { add_base.add(row0 * os) }
            };
            // SAFETY: out_base != add_base; disjoint tiles across threads.
            unsafe { npu.unpack_active_single(out_base.add(row0 * os), os, add_ptr, tid, nth) };
            ctx.barrier();
            if !unsafe { npu.finish_unpack_dense(tid) } {
                return false;
            }
            row0 += cn;
        }
        true
    }

    /// Cooperative CPU dense FFN (`gate+up -> SwiGLU + quant_down -> down + residual`) over
    /// `[t_off .. t_off + n_sub)`. When `quant_gu` is true, also quantizes `pf.xn[t_off..]` for
    /// `gate`/`up` first (used for NPU fault fallback when Q8 quant was skipped).
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_dense_ffn_cpu_range(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        f: &crate::plan::DenseFfn,
        t_off: usize,
        n_sub: usize,
        quant_gu: bool,
    ) {
        if n_sub == 0 {
            return;
        }
        let d = &self.plan.desc;
        let (de, ff) = (d.n_embd, d.ff_dense);
        let tid = ctx.tid;
        let xn = pf.xn.p(0) as *const f32;
        if quant_gu {
            let ats = self.acts_of(&[f.gate, f.up]);
            for &at in &ats {
                let buf = self.act_buf(pf, at);
                self.pf_quant_mat_range(pf, ts, at, xn, buf.p(0), t_off, n_sub, de, tid);
            }
            ctx.barrier();
        }
        let op_g = self.dense_cpu_at(
            pf,
            f.gate,
            t_off,
            xn,
            None,
            pf.shg.p(0),
            ff,
            std::ptr::null(),
        );
        let op_u = self.dense_cpu_at(pf, f.up, t_off, xn, None, pf.shu.p(0), ff, std::ptr::null());
        self.pf_dense(pf, ts, &[op_g, op_u], n_sub);
        ctx.barrier();
        let wd = *self.ws.get(f.down);
        let at_down = if wd.is_f32() {
            None
        } else {
            Some(wd.qtype().act())
        };
        let end = t_off + n_sub;
        let full = end - n_sub % 4;
        for g in share(pf, ts, n_sub.div_ceil(4), 1, tid) {
            let (a, b) = (t_off + 4 * g, (t_off + 4 * g + 4).min(end));
            // SAFETY: rows a..b of shh / sh_act are owned by this thread; shg / shu read-only.
            unsafe {
                for t in a..b {
                    ops::swiglu(
                        pf.shg.s(t * ff..(t + 1) * ff),
                        pf.shu.s(t * ff..(t + 1) * ff),
                        pf.shh.s(t * ff..(t + 1) * ff),
                    );
                }
                if let Some(at) = at_down {
                    let rb = at.bytes(ff);
                    if b - a == 4 && b <= full {
                        quantize_mat4_raw(at, pf.shh.p(a * ff), pf.sh_act.p(a * rb), ff);
                    } else {
                        for i in a..b {
                            quantize_row_raw(at, pf.shh.p(i * ff), pf.sh_act.p(i * rb), ff);
                        }
                    }
                }
            }
        }
        ctx.barrier();
        let op_d = self.dense_cpu_at(
            pf,
            f.down,
            t_off,
            pf.shh.p(0),
            at_down.map(|_| pf.sh_act.p(0) as *const u8),
            pf.x.p(0),
            de,
            pf.x1.p(0),
        );
        self.pf_dense(pf, ts, &[op_d], n_sub);
        ctx.barrier();
    }

    /// Cooperative chunked HMX 3-output `OXN_OP_BATCH` (`[attn_q, attn_k, attn_v]`) over
    /// `[0..t_npu)`, overlapping chunk 0 with `on_chunk0_cpu` on all CPU workers.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_npu_batch_qkv_chunks(
        &self,
        ctx: &mut Ctx,
        npu: &crate::npu_prefill::Prefill,
        q_key: usize,
        k_key: usize,
        v_key: usize,
        t_npu: usize,
        chunk_n: usize,
        k: usize,
        x_base: *const f32,
        out_q: *mut f32,
        q_stride: usize,
        out_k: *mut f32,
        k_stride: usize,
        out_v: *mut f32,
        v_stride: usize,
        nth: usize,
        mut on_chunk0_cpu: impl FnMut(&mut Ctx),
    ) -> bool {
        let tid = ctx.tid;
        let mut row0 = 0usize;
        while row0 < t_npu {
            let cn = chunk_n.min(t_npu - row0);
            if tid == 0 {
                // SAFETY: tid == 0 owns act[0] setup before barrier.
                unsafe { npu.batch_qkv_begin_pack(q_key, k_key, v_key, 0, cn) };
            }
            ctx.barrier();
            // SAFETY: disjoint 32-row tiles across threads.
            unsafe { npu.pack_active_slice(0, x_base.add(row0 * k), tid, nth) };
            ctx.barrier();
            let submitted = if tid == 0 {
                // SAFETY: pack barrier complete.
                unsafe { npu.submit_active_dense(0) }
            } else {
                false
            };
            if row0 == 0 {
                on_chunk0_cpu(ctx);
            }
            if tid == 0 {
                if submitted {
                    // SAFETY: tid == 0 awaits the single in-flight batched dense job.
                    unsafe { npu.wait_dense_begin_unpack() };
                } else {
                    // SAFETY: prevent stale unpack_slot.ok from an earlier chunk.
                    unsafe { npu.clear_unpack_slot() };
                }
            }
            ctx.barrier();
            // SAFETY: disjoint tiles across threads; zero extra copy.
            unsafe {
                npu.unpack_active_batch3(
                    out_q.add(row0 * q_stride),
                    q_stride,
                    out_k.add(row0 * k_stride),
                    k_stride,
                    out_v.add(row0 * v_stride),
                    v_stride,
                    tid,
                    nth,
                );
            }
            ctx.barrier();
            if !unsafe { npu.finish_unpack_dense(tid) } {
                return false;
            }
            row0 += cn;
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn pf_mixer_out(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        n: usize,
        wout: Tid,
        width: usize,
        name: &str,
        phq: usize,
        phd: usize,
        zgate: Option<(usize, usize)>,
    ) {
        let de = self.plan.desc.n_embd;
        let w = *self.ws.get(wout);
        #[cfg(feature = "npu-prefill")]
        {
            if self.trace.is_none() && !w.is_f32() {
                if let Some(npu) = self.npu_prefill.as_ref() {
                    let t_npu =
                        crate::npu_prefill::dense_split_n(n, pf.nth, false, npu.w8a8_active());
                    let chunk_n = if !npu.is_failed() && !npu.cpu_f32_selected(w.ptr, false) {
                        npu.dense_chunk_n(w.ptr, t_npu)
                    } else {
                        0
                    };
                    if chunk_n > 0 {
                        let tid = ctx.tid;
                        let nth = pf.nth;
                        let at = w.qtype().act();
                        if let Some((nv, hv)) = zgate {
                            for g in share(pf, ts, n.div_ceil(4), 1, tid) {
                                let (a, b) = (4 * g, (4 * g + 4).min(n));
                                unsafe {
                                    for t in a..b {
                                        for vh in 0..nv {
                                            ops::silu(
                                                pf.z.s(
                                                    t * width + vh * hv..t * width + (vh + 1) * hv
                                                ),
                                                &mut ts.zs,
                                            );
                                            let o = pf
                                                .o
                                                .s(t * width + vh * hv..t * width + (vh + 1) * hv);
                                            for j in 0..hv {
                                                o[j] *= ts.zs[j];
                                            }
                                        }
                                    }
                                }
                            }
                            self.bar(ctx, pf, phq);
                        }
                        let ok = self.pf_npu_dense_chunks(
                            ctx,
                            npu,
                            w.ptr,
                            t_npu,
                            chunk_n,
                            width,
                            pf.o.p(0),
                            pf.x1.p(0),
                            de,
                            pf.x.p(0),
                            nth,
                            |ctx| {
                                // Overlap HMX chunk 0 with CPU quantize + GEMM on [t_npu..n)!
                                if t_npu < n {
                                    let n_cpu = n - t_npu;
                                    let buf = self.act_buf(pf, at);
                                    self.pf_quant_mat_range(
                                        pf,
                                        ts,
                                        at,
                                        pf.o.p(0),
                                        buf.p(0),
                                        t_npu,
                                        n_cpu,
                                        width,
                                        tid,
                                    );
                                    self.bar(ctx, pf, phq);
                                    let cpu_op = self.dense_cpu_at(
                                        pf,
                                        wout,
                                        t_npu,
                                        pf.o.p(0),
                                        None,
                                        pf.x1.p(0),
                                        de,
                                        pf.x.p(0),
                                    );
                                    self.pf_dense(pf, ts, &[cpu_op], n_cpu);
                                } else if zgate.is_none() {
                                    self.bar(ctx, pf, phq);
                                }
                            },
                        );
                        if !ok {
                            sched::forbid_fallback("HMX prefill retry");
                            // Sticky fault fallback: quantize [0..t_npu) and overwrite on CPU.
                            let buf = self.act_buf(pf, at);
                            self.pf_quant_mat_range(
                                pf,
                                ts,
                                at,
                                pf.o.p(0),
                                buf.p(0),
                                0,
                                t_npu,
                                width,
                                tid,
                            );
                            ctx.barrier();
                            let fb = self.dense_cpu_at(
                                pf,
                                wout,
                                0,
                                pf.o.p(0),
                                None,
                                pf.x1.p(0),
                                de,
                                pf.x.p(0),
                            );
                            self.pf_dense(pf, ts, &[fb], t_npu);
                        }
                        self.bar(ctx, pf, phd);
                        let _ = name;
                        return;
                    }
                }
            }
        }
        if !w.is_f32() || zgate.is_some() {
            // per 4-row group: (PF_WAIT_DIET) o *= SiLU(z) per (token, value head) exactly as phase [5]
            // does it, then the forward_mul_mat quantise of the group
            let at = if w.is_f32() {
                None
            } else {
                Some(w.qtype().act())
            };
            let full = n - n % 4;
            for g in share(pf, ts, n.div_ceil(4), 1, ctx.tid) {
                let (a, b) = (4 * g, (4 * g + 4).min(n));
                // SAFETY: rows a..b of o and of the activation buffer are owned by this unit; z complete (barrier).
                unsafe {
                    if let Some((nv, hv)) = zgate {
                        if hv.is_multiple_of(4)
                            && self.pf_only_q8k(&w, self.pf_dense_npu(&w, n))
                            && kernels_sys::fused::enabled()
                        {
                            let rb = ActType::Q8K.bytes(width);
                            kernels_sys::fused::gate_group(
                                pf.z.s(a * width..b * width),
                                pf.o.s(a * width..b * width),
                                pf.act_k.s(a * rb..b * rb),
                                &mut ts.kq,
                                b - a,
                            );
                            continue;
                        }
                        for t in a..b {
                            for vh in 0..nv {
                                ops::silu(
                                    pf.z.s(t * width + vh * hv..t * width + (vh + 1) * hv),
                                    &mut ts.zs,
                                );
                                let o = pf.o.s(t * width + vh * hv..t * width + (vh + 1) * hv);
                                for j in 0..hv {
                                    o[j] *= ts.zs[j];
                                }
                            }
                        }
                    }
                    if let Some(at) = at {
                        let buf = self.act_buf(pf, at);
                        let rb = at.bytes(width);
                        if b - a == 4 && b <= full {
                            quantize_mat4_raw(at, pf.o.p(a * width), buf.p(a * rb), width);
                        } else {
                            for i in a..b {
                                quantize_row_raw(at, pf.o.p(i * width), buf.p(i * rb), width);
                            }
                        }
                    }
                }
            }
        }
        self.bar(ctx, pf, phq);
        let residual = if self.plan.residual_norms[l][0].is_some() || self.defer_residual(l, n) {
            std::ptr::null()
        } else {
            pf.x.p(0)
        };
        let op = self.dense(pf, n, wout, pf.o.p(0), pf.x1.p(0), de, residual);
        self.pf_dense(pf, ts, &[op], n);
        self.bar(ctx, pf, phd);
        if let Some(id) = self.plan.residual_norms[l][0] {
            for t in share(pf, ts, n, 1, ctx.tid) {
                // SAFETY: projections complete, each worker owns whole rows.
                unsafe {
                    let r = t * de..(t + 1) * de;
                    let y = pf.x1.s(r.clone());
                    let norm = pf.xn.s(r.clone());
                    ops::rms_norm_mul(y, self.w(id).f32_slice(), norm, self.plan.desc.rms_eps);
                    for ((v, x), skip) in y.iter_mut().zip(norm).zip(pf.x.s(r)) {
                        *v = *x + *skip;
                    }
                }
            }
            self.bar(ctx, pf, phd);
        }
        if self.trace.is_some() && ctx.tid == 0 {
            // SAFETY: complete after the barrier.
            unsafe { self.ptr(l, "attn_residual", n * de, 0, pf.x1.s(0..n * de)) };
            let _ = name; // the projection output itself is not kept (fused with the residual)
        }
        if self.trace.is_some() {
            self.bar(ctx, pf, PH_TRACE); // trace snapshots must not race with the next step
        }
    }

    // ------------------------------------------------------------ attention layer

    /// Gate slice (length `head_dim`) for token `t`, query head `h` in `pf.qkv`.
    /// For interleaved `[Q, gate]` (`qwen35moe`/`qwen35`), sits at `t * 2*att_w + h * 2*hd + hd`.
    /// For separate `attn_gate.weight` (`minicpm5_moe`), sits in the second half `pf.ub * att_w + t * att_w + h * hd`.
    #[inline]
    unsafe fn pf_gate<'p>(&self, pf: &'p Pf, t: usize, h: usize) -> &'p [f32] {
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let att_w = d.n_head * hd;
        if d.attn_gate_separate {
            let off = pf.ub * att_w + t * att_w + h * hd;
            pf.qkv.s(off..off + hd)
        } else {
            let off = t * 2 * att_w + h * 2 * hd + hd;
            pf.qkv.s(off..off + hd)
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn pf_attention(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        n: usize,
        p0: usize,
    ) {
        let d = &self.plan.desc;
        let lt = &self.plan.layers[l];
        let Mixer::Attention {
            q,
            gate,
            k,
            v,
            q_norm,
            k_norm,
            out,
        } = lt.mixer
        else {
            unreachable!()
        };
        let tid = ctx.tid;
        let hd = d.head_dim;
        let nh = d.n_head;
        let nkv = d.n_head_kv;
        let group = nh / nkv;
        let att_w = nh * hd;
        let kvw = nkv * hd;
        let eps = d.rms_eps;
        let trace = self.trace.is_some();

        // [1] norm + activations
        let projections = [q, k, v, gate.unwrap_or(q)];
        self.pf_norm_act(
            ctx,
            pf,
            ts,
            &pf.x,
            Rows { r0: 0, n },
            lt.attn_norm,
            &projections[..3 + usize::from(gate.is_some())],
            None,
            l,
            "attn_norm",
            PH_ATT_NORM_QUANT,
        );

        // [2] Q(+gate), K, V projections
        let xn = pf.xn.p(0) as *const f32;
        #[cfg(feature = "npu-prefill")]
        let fused_qg_done = if let Some(g) = gate {
            let wq_ptr = self.ws.get(q).ptr;
            let wg_ptr = self.ws.get(g).ptr;
            let de = d.n_embd;
            if !trace {
                if let Some(npu) = self.npu_prefill.as_ref() {
                    let t_npu =
                        crate::npu_prefill::dense_split_n(n, pf.nth, false, npu.w8a8_active());
                    let chunk_n = if !npu.is_failed() {
                        npu.fused_chunk_n(wq_ptr, wg_ptr, t_npu)
                    } else {
                        0
                    };
                    if chunk_n > 0 {
                        let nth = pf.nth;
                        let ok = self.pf_npu_fused_chunks(
                            ctx,
                            npu,
                            wq_ptr,
                            wg_ptr,
                            t_npu,
                            chunk_n,
                            de,
                            xn,
                            pf.qkv.p(0),
                            att_w,
                            pf.qkv.p(pf.ub * att_w),
                            att_w,
                            nth,
                            |_ctx| {
                                // Overlap HMX fused `attn_q+gate` chunk 0 with CPU `attn_k`, `attn_v` [0..n)
                                // AND CPU tail `attn_q`, `attn_gate` [t_npu..n)!
                                let op_k = self.dense_cpu_at(
                                    pf,
                                    k,
                                    0,
                                    xn,
                                    None,
                                    pf.kr.p(0),
                                    kvw,
                                    std::ptr::null(),
                                );
                                let op_v = self.dense_cpu_at(
                                    pf,
                                    v,
                                    0,
                                    xn,
                                    None,
                                    pf.vr.p(0),
                                    kvw,
                                    std::ptr::null(),
                                );
                                self.pf_dense(pf, ts, &[op_k, op_v], n);
                                if t_npu < n {
                                    let n_cpu = n - t_npu;
                                    let op_q = self.dense_cpu_at(
                                        pf,
                                        q,
                                        t_npu,
                                        xn,
                                        None,
                                        pf.qkv.p(0),
                                        att_w,
                                        std::ptr::null(),
                                    );
                                    let op_g = self.dense_cpu_at(
                                        pf,
                                        g,
                                        t_npu,
                                        xn,
                                        None,
                                        pf.qkv.p(pf.ub * att_w),
                                        att_w,
                                        std::ptr::null(),
                                    );
                                    self.pf_dense(pf, ts, &[op_q, op_g], n_cpu);
                                }
                            },
                        );
                        if !ok {
                            let fb_q = self.dense_cpu_at(
                                pf,
                                q,
                                0,
                                xn,
                                None,
                                pf.qkv.p(0),
                                att_w,
                                std::ptr::null(),
                            );
                            let fb_g = self.dense_cpu_at(
                                pf,
                                g,
                                0,
                                xn,
                                None,
                                pf.qkv.p(pf.ub * att_w),
                                att_w,
                                std::ptr::null(),
                            );
                            self.pf_dense(pf, ts, &[fb_q, fb_g], t_npu);
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            // Ungated cooperative HMX attention (e.g. `Arch::Nanbeige` and `Qwen3.5` when
            // `gate == None`): when `OXN_OP_BATCH` + native quant placed `[attn_q, attn_k, attn_v]`
            // together, run all 3 in ONE `OXN_OP_BATCH` ioctl for `[0..t_npu)` while CPU computes
            // `[t_npu..n)`; otherwise overlap HMX `attn_q` `[0..t_npu)` with CPU `attn_k,v` `[0..n)`.
            let wq_ptr = self.ws.get(q).ptr;
            let wk_ptr = self.ws.get(k).ptr;
            let wv_ptr = self.ws.get(v).ptr;
            let de = d.n_embd;
            if !trace {
                if let Some(npu) = self.npu_prefill.as_ref() {
                    let q_stride = if d.has_attn_gate { 2 * att_w } else { att_w };
                    let t_npu =
                        crate::npu_prefill::dense_split_n(n, pf.nth, false, npu.w8a8_active());
                    let batch_chunk = if !npu.is_failed() {
                        npu.batch_qkv_chunk_n(wq_ptr, wk_ptr, wv_ptr, t_npu)
                    } else {
                        0
                    };
                    if batch_chunk > 0 {
                        let nth = pf.nth;
                        let ok = self.pf_npu_batch_qkv_chunks(
                            ctx,
                            npu,
                            wq_ptr,
                            wk_ptr,
                            wv_ptr,
                            t_npu,
                            batch_chunk,
                            de,
                            xn,
                            pf.qkv.p(0),
                            q_stride,
                            pf.kr.p(0),
                            kvw,
                            pf.vr.p(0),
                            kvw,
                            nth,
                            |_ctx| {
                                if t_npu < n {
                                    let n_cpu = n - t_npu;
                                    let op_q = self.dense_cpu_at(
                                        pf,
                                        q,
                                        t_npu,
                                        xn,
                                        None,
                                        pf.qkv.p(0),
                                        q_stride,
                                        std::ptr::null(),
                                    );
                                    let op_k = self.dense_cpu_at(
                                        pf,
                                        k,
                                        t_npu,
                                        xn,
                                        None,
                                        pf.kr.p(0),
                                        kvw,
                                        std::ptr::null(),
                                    );
                                    let op_v = self.dense_cpu_at(
                                        pf,
                                        v,
                                        t_npu,
                                        xn,
                                        None,
                                        pf.vr.p(0),
                                        kvw,
                                        std::ptr::null(),
                                    );
                                    self.pf_dense(pf, ts, &[op_q, op_k, op_v], n_cpu);
                                }
                            },
                        );
                        if !ok {
                            let fb_q = self.dense_cpu_at(
                                pf,
                                q,
                                0,
                                xn,
                                None,
                                pf.qkv.p(0),
                                q_stride,
                                std::ptr::null(),
                            );
                            let fb_k = self.dense_cpu_at(
                                pf,
                                k,
                                0,
                                xn,
                                None,
                                pf.kr.p(0),
                                kvw,
                                std::ptr::null(),
                            );
                            let fb_v = self.dense_cpu_at(
                                pf,
                                v,
                                0,
                                xn,
                                None,
                                pf.vr.p(0),
                                kvw,
                                std::ptr::null(),
                            );
                            self.pf_dense(pf, ts, &[fb_q, fb_k, fb_v], t_npu);
                        }
                        true
                    } else {
                        let chunk_n = if !npu.is_failed() {
                            npu.dense_chunk_n(wq_ptr, t_npu)
                        } else {
                            0
                        };
                        if chunk_n > 0 {
                            let nth = pf.nth;
                            let ok = self.pf_npu_dense_chunks(
                                ctx,
                                npu,
                                wq_ptr,
                                t_npu,
                                chunk_n,
                                de,
                                xn,
                                pf.qkv.p(0),
                                q_stride,
                                std::ptr::null(),
                                nth,
                                |_ctx| {
                                    let op_k = self.dense_cpu_at(
                                        pf,
                                        k,
                                        0,
                                        xn,
                                        None,
                                        pf.kr.p(0),
                                        kvw,
                                        std::ptr::null(),
                                    );
                                    let op_v = self.dense_cpu_at(
                                        pf,
                                        v,
                                        0,
                                        xn,
                                        None,
                                        pf.vr.p(0),
                                        kvw,
                                        std::ptr::null(),
                                    );
                                    self.pf_dense(pf, ts, &[op_k, op_v], n);
                                    if t_npu < n {
                                        let n_cpu = n - t_npu;
                                        let op_q = self.dense_cpu_at(
                                            pf,
                                            q,
                                            t_npu,
                                            xn,
                                            None,
                                            pf.qkv.p(0),
                                            q_stride,
                                            std::ptr::null(),
                                        );
                                        self.pf_dense(pf, ts, &[op_q], n_cpu);
                                    }
                                },
                            );
                            if !ok {
                                let fb_q = self.dense_cpu_at(
                                    pf,
                                    q,
                                    0,
                                    xn,
                                    None,
                                    pf.qkv.p(0),
                                    q_stride,
                                    std::ptr::null(),
                                );
                                self.pf_dense(pf, ts, &[fb_q], t_npu);
                            }
                            true
                        } else {
                            false
                        }
                    }
                } else {
                    false
                }
            } else {
                false
            }
        };
        #[cfg(not(feature = "npu-prefill"))]
        let fused_qg_done = false;
        if !fused_qg_done {
            if let Some(g) = gate {
                let ops = [
                    self.dense(pf, n, q, xn, pf.qkv.p(0), att_w, std::ptr::null()),
                    self.dense(
                        pf,
                        n,
                        g,
                        xn,
                        pf.qkv.p(pf.ub * att_w),
                        att_w,
                        std::ptr::null(),
                    ),
                    self.dense(pf, n, k, xn, pf.kr.p(0), kvw, std::ptr::null()),
                    self.dense(pf, n, v, xn, pf.vr.p(0), kvw, std::ptr::null()),
                ];
                self.pf_dense(pf, ts, &ops, n);
            } else {
                let q_stride = if d.has_attn_gate { 2 * att_w } else { att_w };
                let ops = [
                    self.dense(pf, n, q, xn, pf.qkv.p(0), q_stride, std::ptr::null()),
                    self.dense(pf, n, k, xn, pf.kr.p(0), kvw, std::ptr::null()),
                    self.dense(pf, n, v, xn, pf.vr.p(0), kvw, std::ptr::null()),
                ];
                self.pf_dense(pf, ts, &ops, n);
            }
        }
        self.bar(ctx, pf, PH_ATT_PROJ_DENSE);

        // [3] q/k norm (optional), RoPE, K/V cache writes, f16 Q (head-major) per token
        let ai = self.att_index[l];
        let kv_len = nkv * self.n_ctx * hd;
        let wqn = q_norm.map(|id| self.ws.get(id).f32_slice());
        let wkn = k_norm.map(|id| self.ws.get(id).f32_slice());
        for t in share(pf, ts, n, 2, tid) {
            let pos = p0 + t;
            // SAFETY: token t's rows (q16, K/V cache at pos) are owned by this thread; the rope
            // cache is read-only during the run.
            unsafe {
                let r = if d.is_gemma() && d.window(l) > 0 {
                    pf.ub + t
                } else {
                    t
                };
                let cache = pf.rope.s(r * hd..(r + 1) * hd);
                if d.transformer.is_some() {
                    self.add_bias(l, 0, 0, pf.qkv.s(t * att_w..(t + 1) * att_w));
                    self.add_bias(l, 1, 0, pf.kr.s(t * kvw..(t + 1) * kvw));
                    self.add_bias(l, 2, 0, pf.vr.s(t * kvw..(t + 1) * kvw));
                }
                for h in 0..nh {
                    let src = if gate.is_some() || !d.has_attn_gate {
                        pf.qkv.s(t * att_w + h * hd..t * att_w + (h + 1) * hd)
                    } else {
                        pf.qkv
                            .s(t * 2 * att_w + h * 2 * hd..t * 2 * att_w + h * 2 * hd + hd)
                    };
                    let qn = &mut ts.tmpn[..hd];
                    if let Some(wqn) = wqn {
                        ops::rms_norm_mul(src, wqn, qn, eps);
                        if trace {
                            self.ptr(l, "Qcur_normed", n * att_w, t * att_w + h * hd, qn);
                        }
                    }
                    let c = ((h / group) * pf.ub + t) * group + h % group;
                    if !trace
                        && kernels_sys::fused::rope_f16(
                            if wqn.is_some() { qn } else { src },
                            cache,
                            d.n_rot,
                            d.rope_neox,
                            pf.q16.s(c * hd..(c + 1) * hd),
                            Some(pf.qf.s(t * att_w + h * hd..t * att_w + (h + 1) * hd)),
                        )
                    {
                        if self.kv.k8() {
                            let rb = kv8::row_bytes(hd);
                            kv8::quant_row(
                                pf.qf.s(t * att_w + h * hd..t * att_w + (h + 1) * hd),
                                pf.q8.s(c * rb..(c + 1) * rb),
                            );
                        }
                        continue;
                    }
                    if wqn.is_none() {
                        qn.copy_from_slice(src);
                    }
                    super::apply_rope_inplace(qn, d.n_rot, cache, d.rope_neox);
                    if trace {
                        self.ptr(l, "Qcur", n * att_w, t * att_w + h * hd, qn);
                    }
                    pf.qf
                        .s(t * att_w + h * hd..t * att_w + (h + 1) * hd)
                        .copy_from_slice(qn);
                    ops::fp32_to_fp16(qn, pf.q16.s(c * hd..(c + 1) * hd));
                    if self.kv.k8() {
                        let rb = kv8::row_bytes(hd);
                        kv8::quant_row(qn, pf.q8.s(c * rb..(c + 1) * rb));
                    }
                }
                for kvh in 0..nkv {
                    let src = pf.kr.s(t * kvw + kvh * hd..t * kvw + (kvh + 1) * hd);
                    let kn = &mut ts.tmpn[..hd];
                    if let Some(wkn) = wkn {
                        ops::rms_norm_mul(src, wkn, kn, eps);
                        if trace {
                            self.ptr(l, "Kcur_normed", n * kvw, t * kvw + kvh * hd, kn);
                        }
                    }
                    #[cfg(feature = "f32-reference")]
                    let keep_float = trace || self.f32_reference.is_some();
                    #[cfg(not(feature = "f32-reference"))]
                    let keep_float = trace;
                    if !keep_float {
                        let input = if wkn.is_some() { &*kn } else { &*src };
                        let packed = if self.kv.k8() {
                            let at = self.k8row(ai, kvh, pos);
                            kernels_sys::fused::rope_q80(
                                input,
                                cache,
                                d.n_rot,
                                d.rope_neox,
                                self.kcache8.at(at..at + kv8::row_bytes(hd)),
                            )
                        } else {
                            let at = ai * kv_len + (kvh * self.n_ctx + pos) * hd;
                            kernels_sys::fused::rope_f16(
                                input,
                                cache,
                                d.n_rot,
                                d.rope_neox,
                                self.kcache.at(at..at + hd),
                                None,
                            )
                        };
                        if packed {
                            continue;
                        }
                    }
                    if wkn.is_none() {
                        kn.copy_from_slice(src);
                    }
                    super::apply_rope_inplace(kn, d.n_rot, cache, d.rope_neox);
                    #[cfg(feature = "f32-reference")]
                    if let Some(reference) = &self.f32_reference {
                        reference.kv.put_k(ai, kvh, pos, kn);
                    }
                    if trace {
                        self.ptr(l, "Kcur", n * kvw, t * kvw + kvh * hd, kn);
                    }
                    if self.kv.k8() {
                        // int8 K: the same quantisation of the same f32 row as decode's writer
                        let at = self.k8row(ai, kvh, pos);
                        kv8::quant_row(kn, self.kcache8.at(at..at + kv8::row_bytes(hd)));
                    } else {
                        let at = ai * kv_len + (kvh * self.n_ctx + pos) * hd;
                        ops::fp32_to_fp16(kn, self.kcache.at(at..at + hd));
                    }
                }
                if self.kv.packed_v() {
                    // Packed V: one quantized row per (KV head, position), from the f32 projection
                    for kvh in 0..nkv {
                        let at = self.v8row(ai, kvh, pos);
                        self.kv.pack_v(
                            pf.vr.s(t * kvw + kvh * hd..t * kvw + (kvh + 1) * hd),
                            self.vcache8.at(at..at + self.kv.packed_v_bytes(hd)),
                        );
                    }
                }
            }
        }
        // V bias is applied by token owners above. Publish it before the transpose repartitions rows.
        if self.plan.biases[l][2].is_some() && !self.kv.packed_v() {
            self.bar(ctx, pf, PH_ATT_PROJ_DENSE);
        }
        // V^T cache write in 32-position cache-line blocks (NEON 8×8 FP32->FP16 transpose on aarch64).
        if !self.kv.packed_v() {
            #[cfg(feature = "f32-reference")]
            let has_ref = self.f32_reference.is_some();
            #[cfg(not(feature = "f32-reference"))]
            let has_ref = false;
            for blk in share(pf, ts, n.div_ceil(32), 1, tid) {
                let tr = blk * 32..((blk + 1) * 32).min(n);
                if !has_ref {
                    // SAFETY: positions `p0 + tr` of every V^T row are owned by this thread; vr read-only.
                    unsafe {
                        vt_fp32_to_fp16_block(
                            pf.vr.p(tr.start * kvw),
                            kvw,
                            self.vcache.ptr_at(self.vrow(ai, 0)),
                            self.v_stride,
                            p0 + tr.start,
                            tr.len(),
                        );
                    }
                } else {
                    let mut h16 = [0u16; 1];
                    for r in 0..kvw {
                        // SAFETY: positions p0 + tr of every V^T row are owned by this thread; vr read-only.
                        unsafe {
                            let row = self.vcache.ptr_at(self.vrow(ai, r) + p0 + tr.start);
                            for (i, t) in tr.clone().enumerate() {
                                #[cfg(feature = "f32-reference")]
                                if let Some(reference) = &self.f32_reference {
                                    reference.kv.put_v(ai, r, p0 + t, *pf.vr.p(t * kvw + r));
                                }
                                ops::fp32_to_fp16(&[*pf.vr.p(t * kvw + r)], &mut h16);
                                *row.add(i) = h16[0];
                            }
                        }
                    }
                }
            }
        }
        self.bar(ctx, pf, PH_ATT_PREP);
        if trace && tid == 0 {
            // SAFETY: complete after the barrier.
            unsafe {
                if gate.is_some() {
                    self.ptr(
                        l,
                        "attn_gate_proj",
                        n * att_w,
                        0,
                        pf.qkv.s(pf.ub * att_w..pf.ub * att_w + n * att_w),
                    );
                } else if d.has_attn_gate {
                    self.ptr(l, "Qcur_full", n * 2 * att_w, 0, pf.qkv.s(0..n * 2 * att_w));
                }
                self.ptr(l, "Vcur", n * kvw, 0, pf.vr.s(0..n * kvw));
            }
        }
        if self.trace.is_some() {
            self.bar(ctx, pf, PH_TRACE); // trace snapshots must not race with the next step
        }

        // [4] attention per (query head, token block): per token the decode kernel
        //     (vec_dot_f16 K^T q over positions <= pos, softmax over n_kv with the mask,
        //     probabilities to f16, vec_dot_f16 with V^T over n_kv)
        let n_kv = padded_n_kv(p0 + n - 1, self.n_ctx);
        let scale = d
            .transformer
            .as_ref()
            .map_or_else(|| 1.0 / (hd as f32).sqrt(), |t| t.attention_scale);
        #[cfg(feature = "f32-reference")]
        if let Some(reference) = &self.f32_reference {
            // Full f32 K/Q/V/probabilities. qf already holds normalized, roped
            // f32 queries; do not read q16, p16 or either f16 KV cache here.
            let ctr = step_ctr(pf, ts);
            loop {
                let u = ctr.fetch_add(1, Relaxed);
                if u >= n * nh {
                    break;
                }
                let (t, h) = (u / nh, u % nh);
                let positions = p0 + t + 1;
                let kvh = h / group;
                unsafe {
                    for pos in 0..positions {
                        ts.kq[pos] = ffi::oxe_vec_dot_f32(
                            hd as i32,
                            reference.kv.krow(ai, kvh, pos),
                            pf.qf.p(t * att_w + h * hd),
                        ) * scale;
                    }
                    ops::soft_max(
                        &ts.kq[..positions],
                        &mut ts.wp[..positions],
                        &mut ts.mask[..positions],
                    );
                    for dd in 0..hd {
                        ts.aout[dd] = ffi::oxe_vec_dot_f32(
                            positions as i32,
                            reference.kv.vcol(ai, kvh, dd),
                            ts.wp.as_ptr(),
                        );
                    }
                    let out = pf.o.s(t * att_w + h * hd..t * att_w + (h + 1) * hd);
                    if d.has_attn_gate {
                        let gsrc = self.pf_gate(pf, t, h);
                        ops::sigmoid(gsrc, &mut ts.gsig);
                        for dd in 0..hd {
                            out[dd] = ts.aout[dd] * ts.gsig[dd];
                        }
                    } else {
                        out.copy_from_slice(&ts.aout[..hd]);
                    }
                }
            }
            self.bar(ctx, pf, PH_ATT_CORE);
            return self.pf_mixer_out(
                ctx,
                pf,
                ts,
                l,
                n,
                out,
                att_w,
                "attn_output",
                PH_ATT_OUT_QUANT,
                PH_ATT_OUT_DENSE,
                None,
            );
        }
        // O-117 quality runner (bench / tests): the f32-attention reference for every row
        #[cfg(any(test, feature = "f32-reference"))]
        if self.pf_ref {
            self.pf_attention_ref(pf, ts, l, n, p0);
            self.bar(ctx, pf, PH_ATT_CORE);
            return self.pf_mixer_out(
                ctx,
                pf,
                ts,
                l,
                n,
                out,
                att_w,
                "attn_output",
                PH_ATT_OUT_QUANT,
                PH_ATT_OUT_DENSE,
                None,
            );
        }
        // Wave 10 Hexagon v73 HMX FlashAttention-2 (`OXN_OP_ATTN = 19`) for single-batch chunks
        // (both trailing tail chunks `n = 32..511` AND full 2K chunks when DualPipe isn't active):
        // stages K/V ONCE into `attn_kv`, then loops query tiles (`<= attn_max_nq`, e.g. 1024 on
        // gated MiniCPM5) executing single-ioctl `Attn(OUT_HMX_TILES) -> out_proj` (or standalone
        // `Attn` + `pf_mixer_out`). Cleanly falls through on failure or tiny/decode chunks.
        #[cfg(feature = "npu-prefill")]
        if !trace
            && n >= 32
            && p0 + n >= 128
            && matches!(self.kv, KvType::F16 | KvType::KV8)
            && !(gate.is_none() && d.has_attn_gate)
        {
            if let Some(npu) = self.npu_prefill.as_ref() {
                let vk_mode_s = crate::vk_attn::VkAttnMode::from_env();
                let vk_allow_s = !d.has_qk_norm && self.pf_attn == pfattn::PfAttn::Auto;
                let vk_active_s = vk_mode_s.should_try(p0 + n, hd, group, vk_allow_s);
                let allow_single_npu = match npu.attn_mode() {
                    crate::npu_prefill::NpuAttnMode::Off => false,
                    crate::npu_prefill::NpuAttnMode::Only
                    | crate::npu_prefill::NpuAttnMode::Hybrid => true,
                    crate::npu_prefill::NpuAttnMode::Auto => {
                        !vk_active_s
                            || npu.supports_attn_v2()
                            || group >= 16
                            || !matches!(self.plan.layers[l].ffn, Ffn::Dense(_))
                    }
                };
                let wout_ptr = self.ws.get(out).ptr;
                let gated = gate.is_some();
                let use_kv_q8 = self.npu_attn_kv_q8(npu);
                let q_tile = if allow_single_npu {
                    npu.attn_max_nq(wout_ptr, 0, nh, hd, gated)
                } else {
                    0
                };
                if q_tile >= 32 {
                    if let Some(kv_st) =
                        npu.attn_kv_only_staging_for(wout_ptr, p0 + n, nh, nkv, hd, use_kv_q8)
                    {
                        let nth = pf.nth;
                        let de = d.n_embd;
                        let scale = 1.0 / (hd as f32).sqrt();
                        let k8 = self.kv.k8();
                        let rb = kv8::row_bytes(hd);
                        let gate_base = if gated {
                            pf.qkv.p(pf.ub * att_w)
                        } else {
                            std::ptr::null()
                        };
                        // Stage K/V ONCE for all `[0..p0+n)`.
                        // Wave 10B `ATTN_F_KV_Q8`: raw `block_q8_0` memcpy directly from `kcache8`/`vcache8`!
                        if kv_st.kv_q8 {
                            self.pf_npu_attn_stage_prefix_kv(pf, ts, l, p0 + n, kv_st, tid);
                        } else {
                            for t in share(pf, ts, n, 4, tid) {
                                unsafe {
                                    let pos = p0 + t;
                                    for kvh in 0..nkv {
                                        let k_dst = kv_st
                                            .k_ptr
                                            .add(kvh * kv_st.kv_stride_elems as usize + pos * hd);
                                        let v_dst = kv_st
                                            .v_ptr
                                            .add(kvh * kv_st.kv_stride_elems as usize + pos * hd);
                                        if k8 {
                                            let at = self.k8row(ai, kvh, pos);
                                            kv8::deq_f16(
                                                self.kcache8.at(at..at + rb),
                                                hd,
                                                &mut ts.tmpn[..hd],
                                                std::slice::from_raw_parts_mut(k_dst, hd),
                                            );
                                        } else {
                                            let at = ai * kv_len + (kvh * self.n_ctx + pos) * hd;
                                            std::ptr::copy_nonoverlapping(
                                                self.kcache.ptr_at(at),
                                                k_dst,
                                                hd,
                                            );
                                        }
                                        ops::fp32_to_fp16(
                                            pf.vr.s(t * kvw + kvh * hd..t * kvw + (kvh + 1) * hd),
                                            std::slice::from_raw_parts_mut(v_dst, hd),
                                        );
                                    }
                                }
                            }
                            if p0 > 0 {
                                self.pf_npu_attn_stage_prefix_kv(pf, ts, l, p0, kv_st, tid);
                            }
                        }
                        let chain_all = npu.attn_out_proj_fits(wout_ptr, n.min(q_tile), nh, hd);
                        let mut all_ok = true;
                        let mut q0 = 0usize;
                        while q0 < n {
                            let nq_sub = (n - q0).min(q_tile);
                            let Some(st) = npu.attn_staging_for(
                                wout_ptr,
                                0,
                                nq_sub,
                                p0 + n,
                                nh,
                                nkv,
                                hd,
                                gated,
                                use_kv_q8,
                            ) else {
                                all_ok = false;
                                break;
                            };
                            for t_rel in share(pf, ts, nq_sub, 4, tid) {
                                let t = q0 + t_rel;
                                unsafe {
                                    let q_src_base = pf.qf.p(t * att_w);
                                    for h in 0..nh {
                                        let kvh = h / group;
                                        let g = h % group;
                                        let q_idx = ((kvh * nq_sub + t_rel) * group + g) * hd;
                                        ops::fp32_to_fp16(
                                            std::slice::from_raw_parts(q_src_base.add(h * hd), hd),
                                            std::slice::from_raw_parts_mut(st.q_ptr.add(q_idx), hd),
                                        );
                                        if gated {
                                            ops::fp32_to_fp16(
                                                std::slice::from_raw_parts(
                                                    gate_base.add(t * att_w + h * hd),
                                                    hd,
                                                ),
                                                std::slice::from_raw_parts_mut(
                                                    st.gate_ptr.add(q_idx),
                                                    hd,
                                                ),
                                            );
                                        }
                                    }
                                }
                            }
                            ctx.barrier();
                            if chain_all {
                                if tid == 0 {
                                    let dsp0 = npu.dsp_us_total();
                                    let ok = unsafe {
                                        npu.submit_attn_and_out_proj(
                                            wout_ptr,
                                            st,
                                            p0 + q0 + nq_sub,
                                            p0 + q0,
                                            scale,
                                            true,
                                            gated,
                                        )
                                    };
                                    if ok {
                                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                                            tr.mark_hmx_dense_submit(
                                                l,
                                                "npu_attn_out_single",
                                                dsp0,
                                            );
                                        }
                                        unsafe { npu.wait_dense_begin_unpack() };
                                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                                            tr.mark_hmx_dense_wait(npu.dsp_us_total());
                                        }
                                    } else {
                                        unsafe { npu.clear_unpack_slot() };
                                    }
                                }
                                ctx.barrier();
                                unsafe {
                                    npu.unpack_active_single(
                                        pf.x1.p(q0 * de),
                                        de,
                                        pf.x.p(q0 * de),
                                        tid,
                                        nth,
                                    );
                                }
                                ctx.barrier();
                                if !unsafe { npu.finish_unpack_dense(tid) } {
                                    all_ok = false;
                                    break;
                                }
                            } else {
                                if tid == 0 {
                                    let dsp0 = npu.dsp_us_total();
                                    let ok = unsafe {
                                        npu.submit_attn(
                                            st,
                                            p0 + q0 + nq_sub,
                                            p0 + q0,
                                            scale,
                                            true,
                                            gated,
                                        )
                                    };
                                    if ok {
                                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                                            tr.mark_hmx_dense_submit(l, "npu_attn_single", dsp0);
                                        }
                                        unsafe { npu.wait_dense_begin_unpack() };
                                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                                            tr.mark_hmx_dense_wait(npu.dsp_us_total());
                                        }
                                    } else {
                                        unsafe { npu.clear_unpack_slot() };
                                    }
                                }
                                ctx.barrier();
                                unsafe { npu.unpack_active_attn_f16(pf.o.p(q0 * att_w), tid, nth) };
                                ctx.barrier();
                                if !unsafe { npu.finish_unpack_dense(tid) } {
                                    all_ok = false;
                                    break;
                                }
                            }
                            q0 += nq_sub;
                        }
                        if all_ok {
                            if chain_all {
                                return;
                            }
                            self.bar(ctx, pf, PH_ATT_CORE);
                            return self.pf_mixer_out(
                                ctx,
                                pf,
                                ts,
                                l,
                                n,
                                out,
                                att_w,
                                "attn_output",
                                PH_ATT_OUT_QUANT,
                                PH_ATT_OUT_DENSE,
                                None,
                            );
                        }
                    }
                }
            }
        }

        // PREFILL-LONG: fa2 units exist only when a token of this pass reaches beyond the cutoff
        // (`pf.cap` under fa2: PFA_MIN_KV or the auto cutoff; pf.fa2 implies f16 KV, no trace, no
        // f32 reference); the rest stays on today's kernels
        let fa2 = pf.fa2 && padded_n_kv(p0 + n - 1, self.n_ctx) > pf.cap;
        let can_cpu_tiled =
            !d.custom_attention() && (fa2 || (self.attn_tiled && !trace) || self.kv.any8());
        // Adreno Vulkan Dense GQA FlashAttention-2 (`OXE_VK_ATTN=1|auto|0`) with cooperative
        // multi-threaded staging, fused `attn_gate * sigmoid` epilogue, and strictly lossless
        // hybrid Adreno GPU (`0..gpu_kvh`) + Oryon CPU (`gpu_kvh..nkv`) KV-head split when
        // `nkv >= 2`, `n >= 256`, and `p0 + n >= 512` (auto-falling back to CPU if unavailable).
        let vk_mode = crate::vk_attn::VkAttnMode::from_env();
        let vk_allow_auto = !d.has_qk_norm && self.pf_attn == pfattn::PfAttn::Auto;
        #[cfg(test)]
        let test_vk_ov = test_vk_attn_override(self as *const Self as usize);
        #[cfg(not(test))]
        let test_vk_ov: Option<()> = None;
        let vk_split =
            if !d.custom_attention() && !trace && matches!(self.kv, KvType::F16 | KvType::KV8) {
                #[cfg(test)]
                let resolved = match test_vk_ov {
                    Some(TestVkAttnOverride::Off) => None,
                    Some(TestVkAttnOverride::GpuKvh(g)) => {
                        if g == nkv {
                            Some(VkSplitPlan::FullGpu)
                        } else if g > 0 && g < nkv && can_cpu_tiled {
                            Some(VkSplitPlan::HeadSplit { gpu_kvh: g })
                        } else {
                            None
                        }
                    }
                    Some(TestVkAttnOverride::TokenSplit(q_gpu)) => {
                        if q_gpu == n {
                            Some(VkSplitPlan::FullGpu)
                        } else if q_gpu > 0 && q_gpu < n && can_cpu_tiled {
                            Some(VkSplitPlan::TokenSplit { q_gpu })
                        } else {
                            None
                        }
                    }
                    None => single_batch_vk_split(
                        vk_mode,
                        vk_allow_auto,
                        can_cpu_tiled,
                        hd,
                        group,
                        nkv,
                        n,
                        p0,
                        pf.nth,
                    ),
                };
                #[cfg(not(test))]
                let resolved = {
                    let _ = test_vk_ov;
                    single_batch_vk_split(
                        vk_mode,
                        vk_allow_auto,
                        can_cpu_tiled,
                        hd,
                        group,
                        nkv,
                        n,
                        p0,
                        pf.nth,
                    )
                };
                resolved
            } else {
                None
            };
        if let Some(split_plan) = vk_split {
            let is_q8 = matches!(self.kv, KvType::KV8);
            let (q_gpu, gpu_kvh) = match split_plan {
                VkSplitPlan::FullGpu => (n, nkv),
                #[cfg(test)]
                VkSplitPlan::HeadSplit { gpu_kvh } => (n, gpu_kvh),
                VkSplitPlan::TokenSplit { q_gpu } => (q_gpu, nkv),
            };
            let is_head_split = gpu_kvh < nkv;
            let is_token_split = q_gpu < n;
            let n_kv_gpu = p0 + q_gpu;
            let scale = 1.0 / (hd as f32).sqrt();
            let kv_gen = self.kv_gen.load(Acquire);
            let gate_in = if d.has_attn_gate {
                Some(if d.attn_gate_separate {
                    crate::vk_attn::VkGateInput::contiguous(pf.qkv.p(pf.ub * att_w), nh)
                } else {
                    crate::vk_attn::VkGateInput::interleaved(pf.qkv.p(hd), nh)
                })
            } else {
                None
            };
            if tid == 0 {
                let zc_hints = Some(crate::vk_attn::VkMtZeroCopyHints {
                    q_f32: pf.qf.p(0),
                    k_f16: if !is_q8 {
                        self.kcache.ptr_at(ai * kv_len)
                    } else {
                        std::ptr::null()
                    },
                    k_head_stride: self.n_ctx * hd,
                    vt_f16: if !is_q8 {
                        self.vcache.ptr_at(self.vrow(ai, 0))
                    } else {
                        std::ptr::null()
                    },
                    v_stride: self.v_stride,
                    gate: gate_in,
                    out_f32: pf.o.p(0),
                    k8_base: if is_q8 {
                        self.kcache8.ptr_at(self.k8row(ai, 0, 0))
                    } else {
                        std::ptr::null()
                    },
                    v8_base: if is_q8 {
                        self.vcache8.ptr_at(self.v8row(ai, 0, 0))
                    } else {
                        std::ptr::null()
                    },
                    kv_gen,
                });
                unsafe {
                    crate::vk_attn::mt_prepare_head_range(
                        0,
                        is_q8,
                        q_gpu,
                        nh,
                        nkv,
                        0,
                        gpu_kvh,
                        n_kv_gpu,
                        n_kv_gpu,
                        p0,
                        scale,
                        d.has_attn_gate,
                        false,
                        zc_hints,
                    );
                }
            }
            self.bar(ctx, pf, PH_ATT_CORE_TILED);
            if crate::vk_attn::mt_slot_ok(0) {
                let stage_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
                unsafe {
                    if !is_q8 {
                        crate::vk_attn::mt_stage_f16_vt_heads(
                            0,
                            q_gpu,
                            nh,
                            nkv,
                            0,
                            gpu_kvh,
                            0,
                            n_kv_gpu,
                            pf.qf.p(0),
                            self.kcache.ptr_at(ai * kv_len),
                            self.n_ctx * hd,
                            self.vcache.ptr_at(self.vrow(ai, 0)),
                            self.v_stride,
                            gate_in,
                            tid,
                            pf.nth,
                        );
                    } else {
                        let rb = kv8::row_bytes(hd);
                        crate::vk_attn::mt_stage_q8_heads(
                            0,
                            q_gpu,
                            nh,
                            nkv,
                            0,
                            gpu_kvh,
                            0,
                            n_kv_gpu,
                            pf.qf.p(0),
                            self.kcache8.ptr_at(self.k8row(ai, 0, 0)),
                            self.n_ctx * rb,
                            self.vcache8.ptr_at(self.v8row(ai, 0, 0)),
                            self.n_ctx * rb,
                            gate_in,
                            tid,
                            pf.nth,
                        );
                    }
                }
                ctx.barrier();
                if let (Some(tr), Some(s0)) = (pf_tracer_mut(pf, tid), stage_t0) {
                    let dur = tr.now_us() - s0;
                    tr.record_span(
                        "vk_stage_single",
                        "cpu",
                        PF_TRACE_LANE_CPU,
                        l,
                        s0,
                        dur,
                        Some(format!("\"q_gpu\":{q_gpu},\"n_kv\":{n_kv_gpu}")),
                    );
                }
                let submitted = if tid == 0 {
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_gpu_submit(0, l, "vk_attn_single");
                    }
                    unsafe { crate::vk_attn::mt_submit(0) }
                } else {
                    false
                };
                if is_token_split {
                    // Wave 9 (W9-4a): Run CPU query rows `[q_gpu..n)` on all `nth` Oryon threads
                    // concurrently while Adreno computes `[0..q_gpu)` (all KV heads, strictly
                    // row-disjoint writes to `pf.o`, 0-ULP bit-exact!).
                    let cpu_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
                    let lub = pf.lub.load(Relaxed).max(1);
                    let n_ctx = self.n_ctx;
                    let n_cpu = n - q_gpu;
                    self.pf_attention_tiled_range(
                        pf,
                        ts,
                        l,
                        q_gpu,
                        n_cpu,
                        p0 + q_gpu,
                        tid,
                        fa2,
                        |t| padded_n_kv(p0 + (((q_gpu + t) / lub + 1) * lub).min(n) - 1, n_ctx),
                    );
                    if let (Some(tr), Some(c0)) = (pf_tracer_mut(pf, tid), cpu_t0) {
                        let dur = tr.now_us() - c0;
                        tr.record_span(
                            "cpu_attn_token_tail",
                            "cpu",
                            PF_TRACE_LANE_CPU,
                            l,
                            c0,
                            dur,
                            Some(format!("\"q_cpu\":{n_cpu}")),
                        );
                    }
                } else if is_head_split {
                    // Run CPU KV heads `gpu_kvh..nkv` on all `nth` Oryon threads concurrently
                    // while Adreno computes GPU KV heads `0..gpu_kvh` (strictly head-disjoint
                    // writes to `pf.o`, zero data race).
                    let lub = pf.lub.load(Relaxed).max(1);
                    let n_ctx = self.n_ctx;
                    self.pf_attention_tiled_head_range(
                        pf,
                        ts,
                        l,
                        0,
                        n,
                        p0,
                        tid,
                        fa2,
                        gpu_kvh..nkv,
                        |t| padded_n_kv(p0 + ((t / lub + 1) * lub).min(n) - 1, n_ctx),
                    );
                }
                if tid == 0 {
                    unsafe {
                        let ok = submitted && crate::vk_attn::mt_wait(0);
                        crate::vk_attn::set_last_ok(ok);
                    }
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_gpu_wait(
                            0,
                            Some(format!("\"q_gpu\":{q_gpu},\"gpu_kvh\":{gpu_kvh}")),
                        );
                    }
                }
                self.bar(ctx, pf, PH_ATT_CORE_TILED);
                if crate::vk_attn::mt_slot_ok(0) {
                    unsafe {
                        crate::vk_attn::mt_copy_out_heads(
                            0,
                            q_gpu,
                            nh,
                            nkv,
                            0,
                            gpu_kvh,
                            pf.o.p(0),
                            tid,
                            pf.nth,
                        );
                    }
                    self.bar(ctx, pf, PH_ATT_CORE_TILED);
                    #[cfg(any(test, feature = "f32-reference"))]
                    self.pf_attn_check(ctx, pf, ts, l, n, p0);
                    return self.pf_mixer_out(
                        ctx,
                        pf,
                        ts,
                        l,
                        n,
                        out,
                        att_w,
                        "attn_output",
                        PH_ATT_OUT_QUANT,
                        PH_ATT_OUT_DENSE,
                        None,
                    );
                } else if is_token_split {
                    sched::forbid_fallback("Vulkan prefill retry");
                    // GPU submit/wait failed mid-flight: CPU rows `[q_gpu..n)` are already in
                    // `pf.o`, so compute only the missing `[0..q_gpu)` rows on CPU.
                    let lub = pf.lub.load(Relaxed).max(1);
                    let n_ctx = self.n_ctx;
                    let fa2_gpu = pf.fa2 && padded_n_kv(p0 + q_gpu - 1, n_ctx) > pf.cap;
                    self.pf_attention_tiled_range(pf, ts, l, 0, q_gpu, p0, tid, fa2_gpu, |t| {
                        padded_n_kv(p0 + ((t / lub + 1) * lub).min(n) - 1, n_ctx)
                    });
                    self.bar(ctx, pf, PH_ATT_CORE_TILED);
                    #[cfg(any(test, feature = "f32-reference"))]
                    self.pf_attn_check(ctx, pf, ts, l, n, p0);
                    return self.pf_mixer_out(
                        ctx,
                        pf,
                        ts,
                        l,
                        n,
                        out,
                        att_w,
                        "attn_output",
                        PH_ATT_OUT_QUANT,
                        PH_ATT_OUT_DENSE,
                        None,
                    );
                } else if is_head_split {
                    sched::forbid_fallback("Vulkan prefill retry");
                    // GPU submit/wait failed mid-flight: CPU heads `gpu_kvh..nkv` are already in
                    // `pf.o`, so compute only the missing `0..gpu_kvh` heads on CPU.
                    let lub = pf.lub.load(Relaxed).max(1);
                    let n_ctx = self.n_ctx;
                    self.pf_attention_tiled_head_range(
                        pf,
                        ts,
                        l,
                        0,
                        n,
                        p0,
                        tid,
                        fa2,
                        0..gpu_kvh,
                        |t| padded_n_kv(p0 + ((t / lub + 1) * lub).min(n) - 1, n_ctx),
                    );
                    self.bar(ctx, pf, PH_ATT_CORE_TILED);
                    #[cfg(any(test, feature = "f32-reference"))]
                    self.pf_attn_check(ctx, pf, ts, l, n, p0);
                    return self.pf_mixer_out(
                        ctx,
                        pf,
                        ts,
                        l,
                        n,
                        out,
                        att_w,
                        "attn_output",
                        PH_ATT_OUT_QUANT,
                        PH_ATT_OUT_DENSE,
                        None,
                    );
                } else {
                    sched::forbid_fallback("Vulkan prefill retry");
                }
            }
        }
        if can_cpu_tiled {
            // n_kv of the llama.cpp ubatch (of `lub` tokens, from p0) that holds token t
            let lub = pf.lub.load(Relaxed).max(1);
            let n_ctx = self.n_ctx;
            self.pf_attention_tiled_range(pf, ts, l, 0, n, p0, tid, fa2, |t| {
                padded_n_kv(p0 + ((t / lub + 1) * lub).min(n) - 1, n_ctx)
            });
            self.bar(ctx, pf, PH_ATT_CORE_TILED);
            #[cfg(any(test, feature = "f32-reference"))]
            self.pf_attn_check(ctx, pf, ts, l, n, p0);
            return self.pf_mixer_out(
                ctx,
                pf,
                ts,
                l,
                n,
                out,
                att_w,
                "attn_output",
                PH_ATT_OUT_QUANT,
                PH_ATT_OUT_DENSE,
                None,
            );
        }
        let nb = n.div_ceil(ATT_TB);
        let ctr = step_ctr(pf, ts);
        // THREADS-BY-PHASE: only the first attn_nth threads take units (same bits: dynamic units)
        let mine = tid < pf.attn_nth.load(Relaxed);
        loop {
            let u = if mine {
                ctr.fetch_add(1, Relaxed)
            } else {
                usize::MAX
            };
            if u >= nh * nb {
                break;
            }
            let (h, b) = (u / nb, u % nb);
            let (t0, t1) = (b * ATT_TB, ((b + 1) * ATT_TB).min(n));
            #[cfg(any(test, feature = "f32-reference"))]
            self.pf_count_unit(PFU_PER_HEAD);
            let kvh = h / group;
            let kbase = ai * kv_len + kvh * self.n_ctx * hd;
            let vbase = self.vrow(ai, kvh * hd);
            for t in t0..t1 {
                let pos = p0 + t;
                // SAFETY: K/V cache rows < p0 + n are complete (step [3]) and read-only here;
                // q rows read-only; scratch is this thread's; O columns of head h, row t owned.
                let head_fn = if d.has_qk_norm {
                    ffi::oxe_attn_head_f16
                } else {
                    ffi::oxe_attn_head_f16_f32
                };
                unsafe {
                    head_fn(
                        pf.qf.p(t * att_w + h * hd),
                        self.kcache.ptr_at(kbase),
                        hd as i64,
                        self.kcache.ptr_at(kbase + pos * hd),
                        self.vcache.ptr_at(vbase),
                        self.v_stride as i64,
                        n_kv as i32,
                        pos as i32,
                        hd as i32,
                        scale,
                        ts.p16.as_mut_ptr().add(n_kv),
                        ts.kq.as_mut_ptr(),
                        ts.mask.as_mut_ptr(),
                        ts.wp.as_mut_ptr(),
                        ts.p16.as_mut_ptr(),
                        ts.aout.as_mut_ptr(),
                        d.window(l).min(i32::MAX as usize) as i32,
                        d.transformer.as_ref().map_or(0., |t| t.attention_cap),
                    );
                    if trace {
                        self.ptr(
                            l,
                            "kq_soft_max",
                            nh * n * n_kv,
                            (h * n + t) * n_kv,
                            &ts.kq[..n_kv],
                        );
                    }
                    let o = pf.o.s(t * att_w + h * hd..t * att_w + (h + 1) * hd);
                    if d.has_attn_gate {
                        let gsrc = self.pf_gate(pf, t, h);
                        ops::sigmoid(gsrc, &mut ts.gsig);
                        for dd in 0..hd {
                            o[dd] = ts.aout[dd] * ts.gsig[dd];
                        }
                    } else {
                        o.copy_from_slice(&ts.aout[..hd]);
                    }
                    if trace {
                        self.ptr(
                            l,
                            "attn_pregate",
                            n * att_w,
                            t * att_w + h * hd,
                            &ts.aout[..hd],
                        );
                        self.ptr(l, "attn_gated", n * att_w, t * att_w + h * hd, o);
                    }
                }
            }
        }
        self.bar(ctx, pf, PH_ATT_CORE);
        #[cfg(any(test, feature = "f32-reference"))]
        self.pf_attn_check(ctx, pf, ts, l, n, p0);

        // [5] attn_output (+ residual)
        self.pf_mixer_out(
            ctx,
            pf,
            ts,
            l,
            n,
            out,
            att_w,
            "attn_output",
            PH_ATT_OUT_QUANT,
            PH_ATT_OUT_DENSE,
            None,
        );
    }

    /// Tiled prefill attention (archived docs/lab-notes/M3-ATTN.md). Units = (KV head, block of ATT_TT tokens),
    /// dynamically scheduled; per unit the 8 x ATT_TT query columns share every K row (scores)
    /// and every V^T row (outputs). Each score / output is one `ggml_vec_dot_f16` with the
    /// reference's arithmetic, each softmax row is `soft_max_f32` over the token's padded n_kv
    /// (`n_kv_of(t)`), so the result is bitwise the per-(token, head) path. No barrier.
    ///
    /// PREFILL-LONG (`fa2`): a unit whose last token's padded n_kv exceeds the cutoff (`pf.cap`) runs the
    /// fa2 kernel ([`pfattn::Tile`], O(chunk) scratch) instead; the others are unchanged. Only
    /// threads with tid < `attn_nth` take units (THREADS-BY-PHASE; any value gives the same bits).
    #[allow(clippy::too_many_arguments)]
    fn pf_attention_tiled_range(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        t_off: usize,
        n: usize,
        p0: usize,
        tid: usize,
        fa2: bool,
        n_kv_of: impl Fn(usize) -> usize,
    ) {
        self.pf_attention_tiled_head_range(
            pf,
            ts,
            l,
            t_off,
            n,
            p0,
            tid,
            fa2,
            0..self.plan.desc.n_head_kv,
            n_kv_of,
        );
    }

    /// Tiled prefill attention over a contiguous KV-head range `kvh_range` (`0..nkv` for full CPU
    /// attention, or `gpu_kvh..nkv` when executing concurrently with Adreno GPU on `0..gpu_kvh`).
    /// Writes strictly to `pf.o` query-head columns `[kvh_range.start * group .. kvh_range.end * group)`.
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::needless_range_loop)]
    fn pf_attention_tiled_head_range(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        t_off: usize,
        n: usize,
        p0: usize,
        tid: usize,
        fa2: bool,
        kvh_range: std::ops::Range<usize>,
        n_kv_of: impl Fn(usize) -> usize,
    ) {
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let nh = d.n_head;
        let nkv = d.n_head_kv;
        let kvh_start = kvh_range.start;
        let kvh_count = kvh_range.len();
        debug_assert!(kvh_range.end <= nkv);
        if kvh_count == 0 {
            return;
        }
        let group = nh / nkv;
        let att_w = nh * hd;
        let n_ctx = self.n_ctx;
        let ai = self.att_index[l];
        let kv_len = nkv * n_ctx * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        // PF_WAIT_DIET: a short ubatch gets smaller token blocks until every thread has a unit
        let mut tt = pf.att_tt;
        if pf.mask.load(Relaxed) & PF_WAIT_DIET != 0 {
            while tt > 1 && n.div_ceil(tt) * kvh_count < pf.nth {
                tt /= 2;
            }
        }
        let nb = n.div_ceil(tt);
        // v0.1.4 PFG: the tokens whose tiled block would reach beyond the cutoff (exactly the
        // tokens fa2 / fa2x would take) run as pfg units of `gt` tokens; the tiled blocks before
        // them stay as they are. pfg units are handed out first (the long ones), then the tiled
        // ones fill in. A column's pfg result does not depend on its unit: same bits for any grid.
        let gp = if fa2 {
            pfattn::GParams::decode(pf.pfgp.load(Relaxed))
        } else {
            None
        };
        let (nbt, tp, gt, nbg) = match gp {
            Some(g) => {
                let nbt = (0..nb)
                    .take_while(|&b| n_kv_of(((b + 1) * tt).min(n) - 1) <= pf.cap)
                    .count();
                let tp = (nbt * tt).min(n);
                let gt = g.tokens_per_unit(group);
                (nbt, tp, gt, (n - tp).div_ceil(gt))
            }
            None => (nb, n, 1, 0),
        };
        let ng = kvh_count * nbg;
        let ctr = step_ctr(pf, ts);
        let mine = tid < pf.attn_nth.load(Relaxed);
        // Q8 PV produces one contiguous vector per query. Preserve this layout
        // through the ordered partial sums to avoid transposing every chunk
        // and then gathering the same columns again for ungated output.
        let contiguous_pv = pf.nth > 4
            && self.kv.v8()
            && self.kv8_fused
            && !d.has_attn_gate
            && d.arch == "nanbeige"
            && sched::is_linux_m2();
        let softmax = ffi::oxe_attn_softmax_row_f16;
        #[cfg(target_os = "linux")]
        let softmax = if contiguous_pv {
            ffi::oxe_m2_softmax_row_f16
        } else {
            softmax
        };
        let mut nf = [0i32; 64];
        // moe-prefill switches (same bits either way): scratch column stride, V^T . p blocking.
        // The stride is the scratch capacity (n_ctx, or PFA_MIN_KV under fa2: tiled units then
        // never reach beyond it); only addresses depend on it.
        let mask = pf.mask.load(Relaxed);
        let cs = if mask & PF_ATTN_PAD != 0 {
            pf.cap + ATT_PAD
        } else {
            pf.cap
        };
        let pb = if mask & PF_ATTN_PB != 0 { attn_pb() } else { 0 };
        loop {
            let u = if mine {
                ctr.fetch_add(1, Relaxed)
            } else {
                usize::MAX
            };
            if u >= ng + kvh_count * nbt {
                break;
            }
            if u < ng {
                let (kvh_rel, b) = (u / nbg, u % nbg);
                let kvh = kvh_start + kvh_rel;
                let (t0, t1) = (tp + b * gt, (tp + (b + 1) * gt).min(n));
                #[cfg(any(test, feature = "f32-reference"))]
                self.pf_count_unit(PFU_PFG);
                self.pf_kunit(tid, PFK_PFG);
                self.pf_fa2_unit(pf, ts, ai, kvh, t_off, t0, t1, p0, gp);
                continue;
            }
            let u = u - ng;
            let (kvh_rel, b) = (u / nbt, u % nbt);
            let kvh = kvh_start + kvh_rel;
            let (t0, t1) = (b * tt, ((b + 1) * tt).min(n));
            let ncol = (t1 - t0) * group;
            if fa2 && n_kv_of(t1 - 1) > pf.cap {
                let x = pf.fa2x.load(Relaxed) != 0;
                #[cfg(any(test, feature = "f32-reference"))]
                self.pf_count_unit(if x { PFU_FA2X } else { PFU_FA2 });
                self.pf_kunit(tid, if x { PFK_FA2X } else { PFK_FA2 });
                self.pf_fa2_unit(pf, ts, ai, kvh, t_off, t0, t1, p0, None);
                continue;
            }
            #[cfg(any(test, feature = "f32-reference"))]
            self.pf_count_unit(PFU_TILED);
            self.pf_kunit(tid, PFK_TILED);
            debug_assert!(
                n_kv_of(t1 - 1) <= pf.cap && p0 + t1 <= pf.cap,
                "tiled unit beyond the prefill scratch"
            );
            let rows = p0 + t1; // K rows 0..=p0+t1-1 (rows beyond a token's pos are masked)
            let n32 = rows.div_ceil(32) * 32;
            let kbase = ai * kv_len + kvh * n_ctx * hd;
            let vbase = self.vrow(ai, kvh * hd);
            let c0 = (kvh * pf.ub + t_off + t0) * group;
            // SAFETY: K/V cache rows < p0 + n complete (step [3]) and read-only; q16 complete;
            // V^T rows read beyond n32 only by the tail rule (finite cache entries); the unit's
            // scratch is this thread's; O elements (t0..t1, heads of kvh) are owned by the unit.
            unsafe {
                if self.kv.k8() && self.kv8_fused {
                    let rb = kv8::row_bytes(hd);
                    ffi::oxe_dot_q8_tile(
                        hd as i32,
                        self.kcache8.ptr_at(self.k8row(ai, kvh, 0)),
                        rb as i64,
                        rows as i32,
                        pf.q8.p(c0 * rb),
                        rb as i64,
                        ncol as i32,
                        ts.akq.as_mut_ptr(),
                        1,
                        cs as i64,
                    );
                } else if self.kv.k8() {
                    kv8::scores_q8(
                        self.kcache8.ptr_at(self.k8row(ai, kvh, 0)),
                        hd,
                        0,
                        rows,
                        pf.q16.p(c0 * hd),
                        hd,
                        ncol,
                        ts.akq.as_mut_ptr(),
                        cs,
                        &mut ts.kv8s,
                        !d.has_qk_norm,
                    );
                } else if d.has_qk_norm {
                    ffi::oxe_dot_f16_tile(
                        hd as i32,
                        self.kcache.ptr_at(kbase),
                        hd as i64,
                        rows as i32,
                        pf.q16.p(c0 * hd),
                        hd as i64,
                        ncol as i32,
                        ts.akq.as_mut_ptr(),
                        1,
                        cs as i64,
                        std::ptr::null(),
                    );
                } else {
                    ffi::oxe_dot_f16_tile_f32(
                        hd as i32,
                        self.kcache.ptr_at(kbase),
                        hd as i64,
                        rows as i32,
                        pf.q16.p(c0 * hd),
                        hd as i64,
                        ncol as i32,
                        ts.akq.as_mut_ptr(),
                        1,
                        cs as i64,
                        std::ptr::null(),
                    );
                }
                for col in 0..ncol {
                    let t = t0 + col / group;
                    nf[col] = n_kv_of(t) as i32;
                    softmax(
                        ts.akq.as_ptr().add(col * cs),
                        (p0 + t) as i32,
                        nf[col],
                        scale,
                        ts.wp.as_mut_ptr(),
                        ts.mask.as_mut_ptr(),
                        ts.ap16.as_mut_ptr().add(col * cs),
                        n32 as i32,
                    );
                }
                if self.kv.v8() && self.kv8_fused {
                    // fused int8 V: 256-position chunk partials summed in chunk order, as decode
                    let aot = &mut ts.aot[..hd * ncol];
                    aot.fill(0.0);
                    let mut q0 = 0;
                    while q0 < n32 {
                        let q1 = (q0 + kv8::PV_CHUNK).min(n32);
                        let pacc = ts.kv8s.pacc.as_mut_ptr();
                        kv8::pv_chunk(
                            self.kv8_pv,
                            self.vcache8.ptr_at(self.v8row(ai, kvh, 0)),
                            hd,
                            q0,
                            q1,
                            ts.ap16.as_ptr(),
                            cs,
                            ncol,
                            pacc,
                            &mut ts.kv8s,
                        );
                        if contiguous_pv {
                            for (sum, part) in aot.iter_mut().zip(&ts.kv8s.pacc[..hd * ncol]) {
                                *sum += part;
                            }
                        } else {
                            for c in 0..ncol {
                                for dd in 0..hd {
                                    aot[dd * ncol + c] += ts.kv8s.pacc[c * hd + dd];
                                }
                            }
                        }
                        q0 = q1;
                    }
                } else if self.kv.packed_v() {
                    // Packed V rows of positions [0, n32): all head dims, one 32-value block at a time
                    for bi in 0..hd / kv8::QK {
                        let (r0, r1) = (bi * kv8::QK, (bi + 1) * kv8::QK);
                        kv8::outputs_packed(
                            self.kv,
                            self.vcache8.ptr_at(self.v8row(ai, kvh, 0)),
                            hd,
                            r0,
                            r1,
                            n32,
                            ts.ap16.as_ptr(),
                            cs,
                            ncol,
                            ts.aot.as_mut_ptr().add(r0 * ncol),
                            &mut ts.kv8s,
                        );
                    }
                } else if pb > 0 && n32 > pb {
                    ffi::oxe_dot_f16_tile_pb(
                        n32 as i32,
                        self.vcache.ptr_at(vbase),
                        self.v_stride as i64,
                        hd as i32,
                        ts.ap16.as_ptr(),
                        cs as i64,
                        ncol as i32,
                        ts.aot.as_mut_ptr(),
                        ncol as i64,
                        1,
                        nf.as_ptr(),
                        pb as i32,
                        ts.ast.as_mut_ptr() as *mut u8,
                    );
                } else {
                    ffi::oxe_dot_f16_tile(
                        n32 as i32,
                        self.vcache.ptr_at(vbase),
                        self.v_stride as i64,
                        hd as i32,
                        ts.ap16.as_ptr(),
                        cs as i64,
                        ncol as i32,
                        ts.aot.as_mut_ptr(),
                        ncol as i64,
                        1,
                        nf.as_ptr(),
                    );
                }
                for col in 0..ncol {
                    let (t, h) = (t_off + t0 + col / group, kvh * group + col % group);
                    let o = pf.o.s(t * att_w + h * hd..t * att_w + (h + 1) * hd);
                    if d.has_attn_gate {
                        let gsrc = self.pf_gate(pf, t, h);
                        ops::sigmoid(gsrc, &mut ts.gsig);
                        for dd in 0..hd {
                            o[dd] = ts.aot[dd * ncol + col] * ts.gsig[dd];
                        }
                    } else if contiguous_pv {
                        o.copy_from_slice(&ts.aot[col * hd..(col + 1) * hd]);
                    } else {
                        for dd in 0..hd {
                            o[dd] = ts.aot[dd * ncol + col];
                        }
                    }
                }
            }
        }
    }

    /// PREFILL-LONG: one fa2 unit (KV head `kvh`, tokens t0..t1 of the pass at p0): the
    /// [`pfattn::Tile`] kernel over K / V^T of the cache (rows < p0 + t1 complete after step [3]),
    /// then the sigmoid gate as in the tiled path. v0.1.4 PFG: `gp` Some runs the pfg kernel
    /// (`Tile::run_g`) instead of fa2 / fa2x.
    #[allow(clippy::too_many_arguments)]
    fn pf_fa2_unit(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        ai: usize,
        kvh: usize,
        t_off: usize,
        t0: usize,
        t1: usize,
        p0: usize,
        gp: Option<pfattn::GParams>,
    ) {
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let nkv = d.n_head_kv;
        let group = d.n_head / nkv;
        let att_w = d.n_head * hd;
        let n_ctx = self.n_ctx;
        let ncol = (t1 - t0) * group;
        let c0 = (kvh * pf.ub + t_off + t0) * group;
        let tile = pfattn::Tile {
            hd,
            ncol,
            group,
            pos0: p0 + t0,
            scale: 1.0 / (hd as f32).sqrt(),
            k: self.kcache.ptr_at(ai * nkv * n_ctx * hd + kvh * n_ctx * hd),
            vt: self.vcache.ptr_at(self.vrow(ai, kvh * hd)),
            v_stride: self.v_stride,
            n_ctx,
            q16: pf.q16.p(c0 * hd),
        };
        let x = pf.fa2x.load(Relaxed);
        // SAFETY: K / V^T cache rows < p0 + t1 complete (step [3]) and read-only; V^T rows beyond
        // them finite up to n_ctx (zero pages or earlier rows); q16 columns of the unit complete;
        // the fa2 scratch is this thread's; O elements (t0..t1, heads of kvh) owned by the unit.
        unsafe {
            if let Some(g) = gp {
                tile.run_g_kq_f32(&mut ts.fa2, g, None, !d.has_qk_norm);
            } else if x == 0 {
                tile.run_kq_f32(&mut ts.fa2, !d.has_qk_norm);
            } else {
                tile.run_x(
                    &mut ts.fa2,
                    pfattn::XParams {
                        fold: x >> 16,
                        ch: x & 0xffff,
                    },
                );
            }
            for col in 0..ncol {
                let (t, h) = (t_off + t0 + col / group, kvh * group + col % group);
                let o = pf.o.s(t * att_w + h * hd..t * att_w + (h + 1) * hd);
                if d.has_attn_gate {
                    let gsrc = self.pf_gate(pf, t, h);
                    ops::sigmoid(gsrc, &mut ts.gsig);
                    for (dd, x) in ts.fa2.out(col).iter().enumerate() {
                        o[dd] = x * ts.gsig[dd];
                    }
                } else {
                    o.copy_from_slice(&ts.fa2.out(col)[..hd]);
                }
                #[cfg(test)]
                if self.pf_degrade != 0.0 {
                    o.iter_mut().for_each(|x| *x *= 1.0 + self.pf_degrade);
                }
            }
        }
    }

    // ------------------------------------------------------------ MoE FFN

    /// The FFN of layer `l` over `rows`: the MoE, or the dense FFN of a `qwen35` model.
    #[inline]
    fn pf_ffn(&self, ctx: &mut Ctx, pf: &Pf, ts: &mut PfThread, l: usize, rows: Rows) {
        match self.plan.layers[l].ffn {
            Ffn::Moe(_) => self.pf_moe(ctx, pf, ts, l, rows),
            Ffn::Dense(_) => self.pf_dense_ffn(ctx, pf, ts, l, rows),
        }
    }

    /// Dense FFN (`qwen35`) over `rows`: llama.cpp's build_ffn (SiLU, parallel gate/up), i.e.
    /// the MoE's shared-expert steps without the router and the sigmoid gate. [1] post-attention
    /// norm + activations, [2] gate/up projections, [3] SwiGLU + down activations, [4] down
    /// projection + residual into x. The f32 reference and the NPU path see plain dense ops.
    fn pf_dense_ffn(&self, ctx: &mut Ctx, pf: &Pf, ts: &mut PfThread, l: usize, rows: Rows) {
        let d = &self.plan.desc;
        let lt = &self.plan.layers[l];
        let Ffn::Dense(f) = &lt.ffn else {
            panic!("dense FFN step on a MoE layer")
        };
        let tid = ctx.tid;
        let n = rows.n;
        let de = d.n_embd;
        let ff = d.ff_dense;

        #[cfg(feature = "llm-vulkan")]
        if let Some(v) = self.comparison_ffn(l).filter(|_| n <= 512) {
            self.pf_norm_act(
                ctx,
                pf,
                ts,
                &pf.x1,
                rows,
                lt.post_norm,
                &[],
                None,
                l,
                "attn_post_norm",
                PH_MOE_NORM_QUANT,
            );
            if tid == 0 {
                // SAFETY: xn and x1 are complete, only worker zero writes x.
                unsafe {
                    let span = rows.r0 * de..(rows.r0 + n) * de;
                    let out = pf.x.s(span.clone());
                    let ok = v.project(l, pf.xn.s(0..n * de), out, n);
                    if ok {
                        for (y, a) in out.iter_mut().zip(pf.x1.s(span)) {
                            *y += *a;
                        }
                    }
                    v.success().store(ok, std::sync::atomic::Ordering::Release);
                }
            }
            self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
            if v.success().load(std::sync::atomic::Ordering::Acquire) {
                return;
            }
        }

        // Native Q6_K dense FFN via `OXN_OP_MOE_FFN` (`MOE_KIND_Q6K_8X8`, E slices of FF_slice):
        // fuses gate + up + HVX SwiGLU + down in CDSP VTCM with zero host SwiGLU traffic and fits
        // all 22 Nanbeige4.3-3B blocks into 1 single `OXN_RES_HOLD` CDSP session.
        #[cfg(feature = "npu-prefill")]
        if self.trace.is_none() && rows.r0 == 0 {
            let wg_ptr = self.ws.get(f.gate).ptr;
            let wu_ptr = self.ws.get(f.up).ptr;
            let wd = *self.ws.get(f.down);
            if let Some(npu) = self.npu_prefill.as_ref() {
                if let Some((q6l, stg)) = npu
                    .dense_q6k_layer(wg_ptr, wu_ptr, wd.ptr)
                    .and_then(|l| npu.dense_q6k_staging_for(l.session).map(|s| (l, s)))
                {
                    let t_npu =
                        crate::npu_prefill::dense_split_n(n, pf.nth, false, npu.w8a8_active());
                    if t_npu >= npu.min_rows() {
                        let ats = self.acts_of(&[f.gate, f.up]);
                        let at_down = if wd.is_f32() {
                            None
                        } else {
                            Some(wd.qtype().act())
                        };
                        self.pf_norm_act_sub(
                            pf,
                            ts,
                            &pf.x1,
                            rows.r0,
                            0,
                            n,
                            lt.post_norm,
                            &ats,
                            t_npu,
                            None,
                            tid,
                        );
                        self.bar(ctx, pf, PH_MOE_NORM_QUANT);

                        let xn = pf.xn.p(0) as *const f32;
                        let nth = pf.nth;
                        let chunk_rows = stg.max_r_tiles * 32;
                        let nkt = de / 32;
                        let mut row0 = 0usize;
                        let mut all_ok = true;
                        while row0 < t_npu {
                            let cn = chunk_rows.min(t_npu - row0);
                            let r_tiles = cn.div_ceil(32);
                            let y_slice_bytes = r_tiles * nkt * 2048;
                            let y_slice_u16 = y_slice_bytes / 2;
                            if tid == 0 {
                                npu.dense_q6k_reset_err();
                            }
                            ctx.barrier();
                            let mut rt = tid;
                            while rt < r_tiles {
                                let ok = unsafe {
                                    crate::npu_prefill::pack_moe_x_tile(
                                        xn,
                                        de,
                                        cn,
                                        rt,
                                        |m| row0 + m,
                                        stg.x.ptr as *mut u16,
                                    )
                                };
                                if !ok {
                                    npu.dense_q6k_mark_err();
                                }
                                rt += nth;
                            }
                            ctx.barrier();
                            let launched = if tid == 0 {
                                if npu.dense_q6k_has_err() {
                                    npu.latch_fault(
                                        "npu prefill: nonfinite/fp16-range Q6_K FFN input".into(),
                                    );
                                    false
                                } else {
                                    let descs = stg.d.ptr as *mut oxn::MoeDesc;
                                    for (s, &(w_slot, w_off)) in q6l.slices.iter().enumerate() {
                                        let desc = oxn::MoeDesc::with_wslot(
                                            0,
                                            w_slot,
                                            w_off,
                                            (s * y_slice_bytes) as u32,
                                            r_tiles as u32,
                                        );
                                        unsafe { std::ptr::write_unaligned(descs.add(s), desc) };
                                    }
                                    unsafe {
                                        oxn::cache::dcache_clean(
                                            stg.d.ptr,
                                            q6l.slices.len() * std::mem::size_of::<oxn::MoeDesc>(),
                                        );
                                    }
                                    let args = oxn::MoeFfnArgs {
                                        x_slot: stg.x.slot,
                                        x_off: 0,
                                        w_slot: stg.x.slot,
                                        w_off: 0,
                                        y_slot: stg.y.slot,
                                        y_off: 0,
                                        d_slot: stg.d.slot,
                                        d_off: 0,
                                        k: de as u32,
                                        ff: q6l.ff_slice as u32,
                                        experts: q6l.e_slices as u32,
                                        gate_kind: oxn::MOE_KIND_Q6K_8X8,
                                        down_kind: oxn::MOE_KIND_Q6K_8X8,
                                        flags: oxn::MOE_F_PER_EXPERT_WSLOT,
                                    };
                                    match npu.launch_moe_ffn_on(q6l.session, args) {
                                        Ok(()) => true,
                                        Err(e) => {
                                            npu.latch_fault(e);
                                            npu.dense_q6k_mark_err();
                                            false
                                        }
                                    }
                                }
                            } else {
                                false
                            };
                            // Overlap HMX chunk 0 with full CPU FFN on [t_npu..n)!
                            if row0 == 0 && t_npu < n {
                                let n_cpu = n - t_npu;
                                let op_g = self.dense_cpu_at(
                                    pf,
                                    f.gate,
                                    t_npu,
                                    xn,
                                    None,
                                    pf.shg.p(0),
                                    ff,
                                    std::ptr::null(),
                                );
                                let op_u = self.dense_cpu_at(
                                    pf,
                                    f.up,
                                    t_npu,
                                    xn,
                                    None,
                                    pf.shu.p(0),
                                    ff,
                                    std::ptr::null(),
                                );
                                self.pf_dense(pf, ts, &[op_g, op_u], n_cpu);
                                self.bar(ctx, pf, PH_MOE_ROUTER_SHARED);
                                let full = n - n % 4;
                                for g in share(pf, ts, n_cpu.div_ceil(4), 1, tid) {
                                    let (a, b) = (t_npu + 4 * g, (t_npu + 4 * g + 4).min(n));
                                    unsafe {
                                        for t in a..b {
                                            d.activate(
                                                pf.shg.s(t * ff..(t + 1) * ff),
                                                pf.shu.s(t * ff..(t + 1) * ff),
                                                pf.shh.s(t * ff..(t + 1) * ff),
                                            );
                                        }
                                        if let Some(at) = at_down {
                                            let rb = at.bytes(ff);
                                            if b - a == 4 && b <= full {
                                                quantize_mat4_raw(
                                                    at,
                                                    pf.shh.p(a * ff),
                                                    pf.sh_act.p(a * rb),
                                                    ff,
                                                );
                                            } else {
                                                for i in a..b {
                                                    quantize_row_raw(
                                                        at,
                                                        pf.shh.p(i * ff),
                                                        pf.sh_act.p(i * rb),
                                                        ff,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                                self.bar(ctx, pf, PH_MOE_ROUTE_SWIGLU);
                                let op_d = self.dense_cpu_at(
                                    pf,
                                    f.down,
                                    t_npu,
                                    pf.shh.p(0),
                                    at_down.map(|_| pf.sh_act.p(0) as *const u8),
                                    pf.x.p(0),
                                    de,
                                    pf.x1.p(0),
                                );
                                self.pf_dense(pf, ts, &[op_d], n_cpu);
                            }
                            if tid == 0 && launched && npu.wait_moe_ffn().is_err() {
                                npu.dense_q6k_mark_err();
                            }
                            ctx.barrier();
                            if npu.dense_q6k_has_err() {
                                all_ok = false;
                                break;
                            }
                            let mut rt = tid;
                            while rt < r_tiles {
                                let ok = unsafe {
                                    crate::npu_prefill::unpack_moe_y_tile_sum_add(
                                        stg.y.ptr as *const u16,
                                        y_slice_u16,
                                        q6l.e_slices,
                                        de,
                                        cn,
                                        rt,
                                        pf.x1.p(row0 * de),
                                        pf.x.p(row0 * de),
                                    )
                                };
                                if !ok {
                                    npu.dense_q6k_mark_err();
                                }
                                rt += nth;
                            }
                            ctx.barrier();
                            if npu.dense_q6k_has_err() {
                                if tid == 0 {
                                    npu.latch_fault(
                                        "npu prefill: nonfinite Q6_K FFN output".into(),
                                    );
                                }
                                all_ok = false;
                                break;
                            }
                            if tid == 0 {
                                npu.record_dense_q6k_chunk(cn, de, ff, q6l.e_slices);
                            }
                            row0 += cn;
                        }
                        if !all_ok {
                            sched::forbid_fallback("HMX prefill retry");
                            // Sticky fault fallback: compute [0..t_npu) exactly on CPU.
                            for &at in &ats {
                                let buf = self.act_buf(pf, at);
                                self.pf_quant_mat_range(
                                    pf,
                                    ts,
                                    at,
                                    xn,
                                    buf.p(0),
                                    0,
                                    t_npu,
                                    de,
                                    tid,
                                );
                            }
                            ctx.barrier();
                            let fb_g = self.dense_cpu_at(
                                pf,
                                f.gate,
                                0,
                                xn,
                                None,
                                pf.shg.p(0),
                                ff,
                                std::ptr::null(),
                            );
                            let fb_u = self.dense_cpu_at(
                                pf,
                                f.up,
                                0,
                                xn,
                                None,
                                pf.shu.p(0),
                                ff,
                                std::ptr::null(),
                            );
                            self.pf_dense(pf, ts, &[fb_g, fb_u], t_npu);
                            ctx.barrier();
                            let full = t_npu - t_npu % 4;
                            for g in share(pf, ts, t_npu.div_ceil(4), 1, tid) {
                                let (a, b) = (4 * g, (4 * g + 4).min(t_npu));
                                unsafe {
                                    for t in a..b {
                                        d.activate(
                                            pf.shg.s(t * ff..(t + 1) * ff),
                                            pf.shu.s(t * ff..(t + 1) * ff),
                                            pf.shh.s(t * ff..(t + 1) * ff),
                                        );
                                    }
                                    if let Some(at) = at_down {
                                        let rb = at.bytes(ff);
                                        if b - a == 4 && b <= full {
                                            quantize_mat4_raw(
                                                at,
                                                pf.shh.p(a * ff),
                                                pf.sh_act.p(a * rb),
                                                ff,
                                            );
                                        } else {
                                            for i in a..b {
                                                quantize_row_raw(
                                                    at,
                                                    pf.shh.p(i * ff),
                                                    pf.sh_act.p(i * rb),
                                                    ff,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            ctx.barrier();
                            let fb_d = self.dense_cpu_at(
                                pf,
                                f.down,
                                0,
                                pf.shh.p(0),
                                at_down.map(|_| pf.sh_act.p(0) as *const u8),
                                pf.x.p(0),
                                de,
                                pf.x1.p(0),
                            );
                            self.pf_dense(pf, ts, &[fb_d], t_npu);
                        }
                        self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
                        return;
                    }
                }
            }
        }

        // Wave 9 (W9-3): Single-ioctl chained `OXN_GF_SWIGLU -> down` (`run_swiglu_and_down`)
        // eliminating the 66 MB/µb host SwiGLU round-trip and double-packing!
        #[cfg(feature = "npu-prefill")]
        if self.trace.is_none() && rows.r0 == 0 {
            let wg_ptr = self.ws.get(f.gate).ptr;
            let wu_ptr = self.ws.get(f.up).ptr;
            let wd_ptr = self.ws.get(f.down).ptr;
            if let Some(npu) = self.npu_prefill.as_ref() {
                let t_npu = crate::npu_prefill::dense_split_n(n, pf.nth, false, npu.w8a8_active());
                let chunk_sd = npu.swiglu_down_chunk_n(wg_ptr, wu_ptr, wd_ptr, t_npu);
                if chunk_sd > 0 {
                    let ats = self.acts_of(&[f.gate, f.up]);
                    self.pf_norm_act_sub(
                        pf,
                        ts,
                        &pf.x1,
                        rows.r0,
                        0,
                        n,
                        lt.post_norm,
                        &ats,
                        t_npu,
                        None,
                        tid,
                    );
                    self.bar(ctx, pf, PH_MOE_NORM_QUANT);
                    let xn = pf.xn.p(0) as *const f32;
                    let nth = pf.nth;
                    let ok = self.pf_npu_swiglu_down_chunks(
                        ctx,
                        npu,
                        wg_ptr,
                        wu_ptr,
                        wd_ptr,
                        t_npu,
                        chunk_sd,
                        de,
                        xn,
                        pf.x.p(0),
                        de,
                        pf.x1.p(0),
                        nth,
                        |ctx| {
                            if t_npu < n {
                                self.pf_dense_ffn_cpu_range(
                                    ctx,
                                    pf,
                                    ts,
                                    f,
                                    t_npu,
                                    n - t_npu,
                                    false,
                                );
                            }
                        },
                    );
                    if !ok {
                        self.pf_dense_ffn_cpu_range(ctx, pf, ts, f, 0, t_npu, true);
                    }
                    self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
                    return;
                }
            }
        }

        #[cfg(feature = "npu-prefill")]
        let (npu_gu, t_npu_gu, chunk_gu) = {
            let wg_ptr = self.ws.get(f.gate).ptr;
            let wu_ptr = self.ws.get(f.up).ptr;
            if self.trace.is_none() && rows.r0 == 0 {
                if let Some(npu) = self.npu_prefill.as_ref() {
                    let t = crate::npu_prefill::dense_split_n(n, pf.nth, false, npu.w8a8_active());
                    let cn = if !npu.is_failed() {
                        npu.fused_chunk_n(wg_ptr, wu_ptr, t)
                    } else {
                        0
                    };
                    if cn > 0 {
                        (true, t, cn)
                    } else {
                        (false, 0, 0)
                    }
                } else {
                    (false, 0, 0)
                }
            } else {
                (false, 0, 0)
            }
        };
        #[cfg(not(feature = "npu-prefill"))]
        let (_npu_gu, _t_npu_gu, _chunk_gu) = (false, 0usize, 0usize);

        // [1] post-attention norm (+ skip Q8_K quant for [0..t_npu_gu) when HMX handles them!)
        #[cfg(feature = "npu-prefill")]
        if npu_gu {
            let ats = self.acts_of(&[f.gate, f.up]);
            self.pf_norm_act_sub(
                pf,
                ts,
                &pf.x1,
                rows.r0,
                0,
                n,
                lt.post_norm,
                &ats,
                t_npu_gu,
                None,
                tid,
            );
            self.bar(ctx, pf, PH_MOE_NORM_QUANT);
        } else {
            self.pf_norm_act(
                ctx,
                pf,
                ts,
                &pf.x1,
                rows,
                lt.post_norm,
                &[f.gate, f.up],
                None,
                l,
                "attn_post_norm",
                PH_MOE_NORM_QUANT,
            );
        }
        #[cfg(not(feature = "npu-prefill"))]
        self.pf_norm_act(
            ctx,
            pf,
            ts,
            &pf.x1,
            rows,
            lt.post_norm,
            &[f.gate, f.up],
            None,
            l,
            "attn_post_norm",
            PH_MOE_NORM_QUANT,
        );

        // [2] gate/up projections (fused on HMX for [0..t_npu_gu), CPU for [t_npu_gu..n))
        let xn = pf.xn.p(0) as *const f32;
        #[cfg(feature = "npu-prefill")]
        if npu_gu {
            let npu = self.npu_prefill.as_ref().unwrap();
            let wg_ptr = self.ws.get(f.gate).ptr;
            let wu_ptr = self.ws.get(f.up).ptr;
            let nth = pf.nth;
            let ok = self.pf_npu_fused_chunks(
                ctx,
                npu,
                wg_ptr,
                wu_ptr,
                t_npu_gu,
                chunk_gu,
                de,
                xn,
                pf.shg.p(0),
                ff,
                pf.shu.p(0),
                ff,
                nth,
                |_ctx| {
                    if t_npu_gu < n {
                        let n_cpu = n - t_npu_gu;
                        let op_g = self.dense_cpu_at(
                            pf,
                            f.gate,
                            t_npu_gu,
                            xn,
                            None,
                            pf.shg.p(0),
                            ff,
                            std::ptr::null(),
                        );
                        let op_u = self.dense_cpu_at(
                            pf,
                            f.up,
                            t_npu_gu,
                            xn,
                            None,
                            pf.shu.p(0),
                            ff,
                            std::ptr::null(),
                        );
                        self.pf_dense(pf, ts, &[op_g, op_u], n_cpu);
                    }
                },
            );
            if !ok {
                for at in self.acts_of(&[f.gate, f.up]) {
                    let buf = self.act_buf(pf, at);
                    self.pf_quant_mat_range(pf, ts, at, xn, buf.p(0), 0, t_npu_gu, de, tid);
                }
                ctx.barrier();
                let fb_g =
                    self.dense_cpu_at(pf, f.gate, 0, xn, None, pf.shg.p(0), ff, std::ptr::null());
                let fb_u =
                    self.dense_cpu_at(pf, f.up, 0, xn, None, pf.shu.p(0), ff, std::ptr::null());
                self.pf_dense(pf, ts, &[fb_g, fb_u], t_npu_gu);
            }
            self.bar(ctx, pf, PH_MOE_ROUTER_SHARED);
        } else {
            let gate_up = [
                self.dense(pf, n, f.gate, xn, pf.shg.p(0), ff, std::ptr::null()),
                self.dense(pf, n, f.up, xn, pf.shu.p(0), ff, std::ptr::null()),
            ];
            self.pf_dense(pf, ts, &gate_up, n);
            self.bar(ctx, pf, PH_MOE_ROUTER_SHARED);
        }
        #[cfg(not(feature = "npu-prefill"))]
        {
            let gate_up = [
                self.dense(pf, n, f.gate, xn, pf.shg.p(0), ff, std::ptr::null()),
                self.dense(pf, n, f.up, xn, pf.shu.p(0), ff, std::ptr::null()),
            ];
            self.pf_dense(pf, ts, &gate_up, n);
            self.bar(ctx, pf, PH_MOE_ROUTER_SHARED);
        }

        // [3] by 4-row groups: SwiGLU rows, then down activations (skipping [0..t_npu_d) on HMX)
        let wd = *self.ws.get(f.down);
        let at = if wd.is_f32() {
            None
        } else {
            Some(wd.qtype().act())
        };
        #[cfg(feature = "npu-prefill")]
        let (npu_down, t_npu_d, chunk_d) = if self.trace.is_none() && rows.r0 == 0 && !wd.is_f32() {
            if let Some(npu) = self.npu_prefill.as_ref() {
                let t = crate::npu_prefill::dense_split_n(n, pf.nth, false, npu.w8a8_active());
                let cn = if !npu.is_failed() {
                    npu.dense_chunk_n(wd.ptr, t)
                } else {
                    0
                };
                if cn > 0 {
                    (true, t, cn)
                } else {
                    (false, 0, 0)
                }
            } else {
                (false, 0, 0)
            }
        } else {
            (false, 0, 0)
        };
        #[cfg(not(feature = "npu-prefill"))]
        let (npu_down, t_npu_d, _chunk_d) = (false, 0usize, 0usize);

        let pack_down = !d.is_gemma()
            && self.pf_only_q8k(&wd, npu_down || self.pf_dense_npu(&wd, n))
            && kernels_sys::fused::enabled();
        let full = n - n % 4;
        for g in share(pf, ts, n.div_ceil(4), 1, tid) {
            let (a, b) = (4 * g, (4 * g + 4).min(n));
            // SAFETY: rows a..b of shh / sh_act are owned by this thread; shg / shu read-only.
            unsafe {
                if pack_down {
                    Self::pf_gate_pack(pf, &mut ts.kq, a, b, ff);
                    continue;
                }
                for t in a..b {
                    d.activate(
                        pf.shg.s(t * ff..(t + 1) * ff),
                        pf.shu.s(t * ff..(t + 1) * ff),
                        pf.shh.s(t * ff..(t + 1) * ff),
                    );
                }
                if !npu_down || a >= t_npu_d {
                    if let Some(at) = at {
                        let rb = at.bytes(ff);
                        if b - a == 4 && b <= full {
                            quantize_mat4_raw(at, pf.shh.p(a * ff), pf.sh_act.p(a * rb), ff);
                        } else {
                            for i in a..b {
                                quantize_row_raw(at, pf.shh.p(i * ff), pf.sh_act.p(i * rb), ff);
                            }
                        }
                    }
                }
            }
        }
        self.bar(ctx, pf, PH_MOE_ROUTE_SWIGLU);
        // [4] x = down . h + x1 (ffn_out, then the residual add)
        #[cfg(feature = "npu-prefill")]
        if npu_down {
            let npu = self.npu_prefill.as_ref().unwrap();
            let nth = pf.nth;
            let ok = self.pf_npu_dense_chunks(
                ctx,
                npu,
                wd.ptr,
                t_npu_d,
                chunk_d,
                ff,
                pf.shh.p(0),
                pf.x.p(0),
                de,
                pf.x1.p(0),
                nth,
                |_ctx| {
                    if t_npu_d < n {
                        let n_cpu = n - t_npu_d;
                        let op_d = self.dense_cpu_at(
                            pf,
                            f.down,
                            t_npu_d,
                            pf.shh.p(0),
                            at.map(|_| pf.sh_act.p(0) as *const u8),
                            pf.x.p(0),
                            de,
                            pf.x1.p(0),
                        );
                        self.pf_dense(pf, ts, &[op_d], n_cpu);
                    }
                },
            );
            if !ok {
                if let Some(at) = at {
                    self.pf_quant_mat_range(
                        pf,
                        ts,
                        at,
                        pf.shh.p(0),
                        pf.sh_act.p(0),
                        0,
                        t_npu_d,
                        ff,
                        tid,
                    );
                    ctx.barrier();
                }
                let fb_d = self.dense_cpu_at(
                    pf,
                    f.down,
                    0,
                    pf.shh.p(0),
                    at.map(|_| pf.sh_act.p(0) as *const u8),
                    pf.x.p(0),
                    de,
                    pf.x1.p(0),
                );
                self.pf_dense(pf, ts, &[fb_d], t_npu_d);
            }
            self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
        } else {
            let down = self.dense(
                pf,
                n,
                f.down,
                pf.shh.p(0),
                pf.x.p(rows.r0 * de),
                de,
                if self.plan.residual_norms[l][1].is_some() {
                    std::ptr::null()
                } else {
                    pf.x1.p(rows.r0 * de)
                },
            );
            let down = Dense {
                act: if at.is_some() {
                    pf.sh_act.p(0) as *const u8
                } else {
                    std::ptr::null()
                },
                ..down
            };
            self.pf_dense(pf, ts, &[down], n);
            self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
        }
        #[cfg(not(feature = "npu-prefill"))]
        {
            let down = self.dense(
                pf,
                n,
                f.down,
                pf.shh.p(0),
                pf.x.p(rows.r0 * de),
                de,
                if self.plan.residual_norms[l][1].is_some() {
                    std::ptr::null()
                } else {
                    pf.x1.p(rows.r0 * de)
                },
            );
            let down = Dense {
                act: if at.is_some() {
                    pf.sh_act.p(0) as *const u8
                } else {
                    std::ptr::null()
                },
                ..down
            };
            self.pf_dense(pf, ts, &[down], n);
            self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
        }
        if let Some(id) = self.plan.residual_norms[l][1] {
            for t in share(pf, ts, n, 1, tid) {
                // SAFETY: the down projection is complete and rows are disjoint.
                unsafe {
                    let r = (rows.r0 + t) * de..(rows.r0 + t + 1) * de;
                    let y = pf.x.s(r.clone());
                    let norm = pf.xn.s(t * de..(t + 1) * de);
                    ops::rms_norm_mul(y, self.w(id).f32_slice(), norm, d.rms_eps);
                    for ((v, x), skip) in y.iter_mut().zip(norm).zip(pf.x1.s(r)) {
                        *v = *x + *skip;
                    }
                }
            }
            self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
        }
        if self.trace.is_some() {
            if tid == 0 {
                // SAFETY: complete after the barrier; the next writer of x is the next layer.
                let x = unsafe { pf.x.s(rows.r0 * de..(rows.r0 + n) * de) }.to_vec();
                self.ptr(l, "l_out", n * de, 0, &x);
            }
            self.bar(ctx, pf, PH_TRACE); // trace snapshots must not race with the next step
        }
    }

    /// Returns `Some((prompt_len, keep_pct))` ONLY when `:turbo` Skip-Token MoE prefill is
    /// explicitly armed by `server::generate` via a dedicated prefill-only `FastConfig`
    /// (`relax_delta == 0`, `moe_prune_tau == 0`, `moe_tau_solo == 0`, `fast_max_mid_chunks == 0`,
    /// `moe_min_k = keep_pct in 1..=99`, `gap_lock = prompt_len >= 4096`). Never fires on
    /// `:strict`, `:fast`, or decode/verify.
    #[inline]
    fn turbo_skip_moe_cfg(&self) -> Option<(usize, usize)> {
        if self.relax_delta == 0.0
            && self.moe_prune_tau == 0.0
            && self.moe_tau_solo == 0.0
            && self.fast_max_mid_chunks == 0
            && self.moe_min_k > 0
            && self.moe_min_k < 100
            && self.gap_lock >= TURBO_SKIP_MIN_PROMPT as f32
            && self.gap_lock.is_finite()
        {
            Some((self.gap_lock as usize, self.moe_min_k))
        } else {
            None
        }
    }

    /// Apply `:turbo` Skip-Token MoE masking (`pf.ids[t*ku..] = -1`, `pf.w[t*ku..] = 0.0`)
    /// on middle MoE layers `L4..L-3` for `tid == 0` before building `pf.off` / `pf.order`.
    unsafe fn apply_turbo_skip_moe(
        &self,
        pf: &Pf,
        l: usize,
        t_off: usize,
        n_sub: usize,
        ku: usize,
    ) -> usize {
        let Some((prompt_len, keep_pct)) = self.turbo_skip_moe_cfg() else {
            return 0;
        };
        let n_layer = self.plan.desc.n_layer;
        let edge_first = if self.moe_edge_first > 0 {
            self.moe_edge_first
        } else {
            TURBO_SKIP_EDGE_FIRST
        };
        let edge_last = if self.moe_edge_last > 0 {
            self.moe_edge_last
        } else {
            TURBO_SKIP_EDGE_LAST
        };
        if n_sub < TURBO_SKIP_MIN_CHUNK
            || l < edge_first
            || l + edge_last >= n_layer
            || self.trace.is_some()
        {
            return 0;
        }
        let global_pos0 = self.pos.load(Relaxed) + t_off;
        let de = self.plan.desc.n_embd;
        let xn = pf.xn.s(t_off * de..(t_off + n_sub) * de);
        let skipped = select_turbo_skip_tokens(n_sub, global_pos0, prompt_len, keep_pct, xn, de);
        // High-top_k / high-scale MoE models (e.g. MiniCPM5: ku=16, scale=3.66 vs 1 shared
        // expert) put ~80% of FFN energy in routed experts; dropping all 16 slots causes an 80%
        // magnitude cliff on skipped tokens, whereas naive L1 renorm explodes L2 variance by
        // sqrt(ku / k_keep). Retaining top-4 experts with L2-energy-preserving renorm
        // (`sqrt(sum(w^2) / sum(w_kept^2))`) cuts 75% of routed compute on skipped tokens while
        // preserving exact FFN L2 scale & 100% NIAH accuracy!
        let k_keep = if ku >= 12 && self.plan.desc.expert_weights_scale > 2.0 {
            4usize.min(ku)
        } else {
            0usize
        };
        for &tl in &skipped {
            let t = t_off + tl;
            let ids = pf.ids.s(t * ku..(t + 1) * ku);
            let w = pf.w.s(t * ku..(t + 1) * ku);
            mask_turbo_skipped_token(ids, w, k_keep);
        }
        skipped.len()
    }

    #[expect(
        clippy::excessive_precision,
        clippy::manual_clamp,
        clippy::manual_is_multiple_of,
        reason = "keep routing arithmetic and NaN handling identical to decode"
    )]
    fn pf_moe(&self, ctx: &mut Ctx, pf: &Pf, ts: &mut PfThread, l: usize, rows: Rows) {
        let d = &self.plan.desc;
        let layer = &self.plan.layers[l];
        let lt = layer.moe();
        let tid = ctx.tid;
        let n = rows.n;
        let de = d.n_embd;
        let ne = d.n_expert;
        let ku = d.n_expert_used;
        let ffe = d.ff_exp;
        let ffs = d.ff_shexp;
        let trace = self.trace.is_some();
        let prof = self.cfg.profile;
        let wge = *self.ws.get(lt.gate_exps);
        let wue = *self.ws.get(lt.up_exps);
        let wde = *self.ws.get(lt.down_exps);
        let rat = wge.qtype().act();
        assert_eq!(
            rat,
            wue.qtype().act(),
            "gate/up experts with different activation types"
        );

        #[cfg(feature = "npu-prefill")]
        if !trace && rows.r0 == 0 {
            if let Some(npu) = self.npu_prefill.as_ref() {
                let shared_ov = ffs > 0
                    && npu.shared_overlap(
                        [
                            self.ws.get(lt.gate_shexp).ptr,
                            self.ws.get(lt.up_shexp).ptr,
                            self.ws.get(lt.down_shexp).ptr,
                        ],
                        n,
                    );
                if !shared_ov && n >= npu.min_rows() && n <= npu.max_rows() {
                    if let Some(meta) = npu.moe_layer_meta(l) {
                        self.pf_moe_npu_single(ctx, pf, ts, l, n, meta, false);
                        return;
                    }
                }
            }
        }

        // [1] post-attention norm; activations for the shared expert (forward_mul_mat layout)
        //     and per row for the routed experts (forward_mul_mat_id: from_float)
        self.pf_norm_act(
            ctx,
            pf,
            ts,
            &pf.x1,
            rows,
            layer.post_norm,
            &[lt.gate_shexp, lt.up_shexp, lt.router],
            Some(rat),
            l,
            "attn_post_norm",
            PH_MOE_NORM_QUANT,
        );

        // [2] router logits, shared expert gate (vec_dot: 1 row), shared gate/up projections
        let xn = pf.xn.p(0) as *const f32;
        let ops = [
            self.dense(pf, n, lt.router, xn, pf.router.p(0), ne, std::ptr::null()),
            self.dense(pf, n, lt.gate_shexp, xn, pf.shg.p(0), ffs, std::ptr::null()),
            self.dense(pf, n, lt.up_shexp, xn, pf.shu.p(0), ffs, std::ptr::null()),
        ];
        #[cfg(feature = "npu-prefill")]
        let shared_overlap = ffs > 0
            && !trace
            && self.npu_prefill.as_ref().is_some_and(|p| {
                p.shared_overlap(
                    [
                        self.ws.get(lt.gate_shexp).ptr,
                        self.ws.get(lt.up_shexp).ptr,
                        self.ws.get(lt.down_shexp).ptr,
                    ],
                    n,
                )
            });
        #[cfg(not(feature = "npu-prefill"))]
        let shared_overlap = false;
        self.pf_dense(
            pf,
            ts,
            if ffs == 0 || shared_overlap {
                &ops[..1]
            } else {
                &ops
            },
            n,
        );
        if let Some(sg_tid) = lt.shexp_gate {
            let gs = self.ws.get(sg_tid).f32_slice();
            for t in share(pf, ts, n, 8, tid) {
                // SAFETY: row t of xn read-only; sg[t] owned.
                unsafe {
                    let sgv = ops::dot_f32(&gs[..de], pf.xn.s(t * de..(t + 1) * de));
                    *pf.sg.p(t) = ops::sigmoid1(sgv);
                }
            }
        } else {
            for t in share(pf, ts, n, 8, tid) {
                // SAFETY: sg[t] owned.
                unsafe {
                    *pf.sg.p(t) = 1.0;
                }
            }
        }
        self.bar(ctx, pf, PH_MOE_ROUTER_SHARED);

        let wds = self.ws.get(lt.down_shexp);
        let pack_shared = ffs > 0
            && !shared_overlap
            && self.pf_only_q8k(wds, self.pf_dense_npu(wds, n))
            && kernels_sys::fused::enabled();
        // [3] routing per token; shared expert swiglu + its down activations
        let exp_bias = lt.exp_probs_b.map(|id| self.ws.get(id).f32_slice());
        for t in share(pf, ts, n, 4, tid) {
            // SAFETY: token t's routing rows are owned by this thread.
            unsafe {
                let lg = pf.router.s(t * ne..(t + 1) * ne);
                let probs = pf.probs.s(t * ne..(t + 1) * ne);
                let ids = pf.ids.s(t * ku..(t + 1) * ku);
                let w = pf.w.s(t * ku..(t + 1) * ku);
                if !(self.trace.is_none()
                    && exp_bias.is_none()
                    && d.expert_weights_norm
                    && matches!(d.expert_gating, ExpertGating::Softmax)
                    && kernels_sys::fused::router(lg, &mut ts.wp, ids, w))
                {
                    match d.expert_gating {
                        ExpertGating::Softmax => {
                            ops::soft_max(lg, probs, &mut ts.wp[..ne]);
                        }
                        ExpertGating::Sigmoid => {
                            ops::sigmoid(lg, probs);
                        }
                    }
                    if let Some(bias) = exp_bias {
                        for i in 0..ne {
                            ts.wp[i] = probs[i] + bias[i];
                        }
                        ops::argsort_top_k(&ts.wp[..ne], ku, ids, &mut ts.iscr);
                    } else {
                        ops::argsort_top_k(probs, ku, ids, &mut ts.iscr);
                    }
                    for j in 0..ku {
                        w[j] = probs[ids[j] as usize];
                    }
                    if d.expert_weights_norm {
                        let s = ops::sum(w);
                        let s = s.min(f32::INFINITY).max(6.103515625e-5);
                        for x in w.iter_mut() {
                            *x /= s;
                        }
                    }
                }
                if d.expert_weights_scale != 0.0 && d.expert_weights_scale != 1.0 {
                    let sc = d.expert_weights_scale;
                    for x in w.iter_mut() {
                        *x *= sc;
                    }
                }
                if ffs > 0 && !shared_overlap && !pack_shared {
                    ops::swiglu(
                        pf.shg.s(t * ffs..(t + 1) * ffs),
                        pf.shu.s(t * ffs..(t + 1) * ffs),
                        pf.shh.s(t * ffs..(t + 1) * ffs),
                    );
                }
            }
        }
        self.bar(ctx, pf, PH_MOE_ROUTE_SWIGLU);
        let wds = *self.ws.get(lt.down_shexp);
        let sh_at = if wds.is_f32() {
            None
        } else {
            Some(wds.qtype().act())
        };
        if let Some(at) = sh_at.filter(|_| ffs > 0 && !shared_overlap) {
            // shared down activations: forward_mul_mat layout over the n rows of shh
            let rb = at.bytes(ffs);
            let full = n - n % 4;
            for g in share(pf, ts, n.div_ceil(4), 1, tid) {
                let (a, b) = (4 * g, (4 * g + 4).min(n));
                // SAFETY: rows a..b owned by this thread.
                unsafe {
                    if pack_shared {
                        Self::pf_gate_pack(pf, &mut ts.kq, a, b, ffs);
                        continue;
                    }
                    if b - a == 4 && b <= full {
                        quantize_mat4_raw(at, pf.shh.p(a * ffs), pf.sh_act.p(a * rb), ffs);
                    } else {
                        for i in a..b {
                            quantize_row_raw(at, pf.shh.p(i * ffs), pf.sh_act.p(i * rb), ffs);
                        }
                    }
                }
            }
        }
        if tid == 0 {
            // group the routed rows by expert, token-major then slot (forward_mul_mat_id order),
            // and the work units, largest experts first
            // SAFETY: only thread 0 writes these; the others read them after the barrier.
            unsafe {
                if rows.r0 == 0 {
                    let _ = self.apply_turbo_skip_moe(pf, l, 0, n, ku);
                }
                let off = pf.off.s(0..ne + 1);
                off.fill(0);
                let ids = pf.ids.s(0..n * ku);
                for &e in ids.iter() {
                    if e < 0 || (e as usize) >= ne {
                        continue;
                    }
                    off[e as usize + 1] += 1;
                }
                if n >= 16 {
                    for e in 0..ne {
                        ROWS_HIST[(off[e + 1] as usize).min(64)].fetch_add(1, Relaxed);
                    }
                }
                for e in 0..ne {
                    off[e + 1] += off[e];
                }
                let mut fill: Vec<u32> = off[..ne].to_vec();
                let order = pf.order.s(0..n * ku);
                for (s, &e) in ids.iter().enumerate() {
                    if e < 0 || (e as usize) >= ne {
                        continue;
                    }
                    order[fill[e as usize] as usize] = s as u32;
                    fill[e as usize] += 1;
                }
                let mut ex: Vec<(u32, u32)> = (0..ne)
                    .filter(|&e| off[e + 1] > off[e])
                    .map(|e| (off[e + 1] - off[e], e as u32))
                    .collect();
                ex.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                let units = pf.units.s(0..pf.units.len);
                let mut nu = 0;
                // experts with many routed rows are split by columns so they do not finish last
                for &(cnt, e) in &ex {
                    if cnt >= 16 && ffe % 16 == 0 {
                        units[nu] = (e, 0, (ffe / 2) as u32);
                        units[nu + 1] = (e, (ffe / 2) as u32, ffe as u32);
                        nu += 2;
                    } else {
                        units[nu] = (e, 0, ffe as u32);
                        nu += 1;
                    }
                }
                pf.n_units[0].store(nu, Relaxed);
                let mut nd = 0;
                for c0 in (0..de).step_by(DOWN_CU) {
                    for &(_, e) in &ex {
                        units[nu + nd] = (e, c0 as u32, (c0 + DOWN_CU).min(de) as u32);
                        nd += 1;
                    }
                }
                pf.n_units[1].store(nd, Relaxed);
            }
        }
        self.bar(ctx, pf, PH_MOE_UNITS_BUILD);
        if trace && tid == 0 {
            // SAFETY: complete after the barrier.
            unsafe {
                self.ptr(l, "ffn_moe_logits", n * ne, 0, pf.router.s(0..n * ne));
                self.ptr(l, "ffn_moe_probs", n * ne, 0, pf.probs.s(0..n * ne));
                let ids: Vec<f32> = pf.ids.s(0..n * ku).iter().map(|&i| i as f32).collect();
                self.ptr(l, "ffn_moe_topk", n * ku, 0, &ids);
                self.ptr(l, "ffn_moe_weights_norm", n * ku, 0, pf.w.s(0..n * ku));
                let sg = pf.sg.s(0..n).to_vec();
                self.ptr(l, "shared_expert_gate_sigmoid", n, 0, &sg);
            }
        }
        if self.trace.is_some() {
            self.bar(ctx, pf, PH_TRACE); // trace snapshots must not race with the next step
        }

        #[cfg(feature = "llm-vulkan")]
        let gpu_routed = if let Some(v) = self
            .vk_layer(l)
            .filter(|_| !shared_overlap && n * ku <= 8192)
        {
            if tid == 0 {
                // SAFETY: completed route table and normalized rows, exclusive
                // ownership of dn until the following barrier.
                unsafe {
                    let routes = pf
                        .ids
                        .s(0..n * ku)
                        .iter()
                        .enumerate()
                        .filter_map(|(s, &e)| ((e as usize) < ne).then_some((e as usize, s)))
                        .collect();
                    let xn = pf.xn.s(0..n * de);
                    let ok = v.routed(
                        l,
                        de,
                        routes,
                        |s| &xn[s / ku * de..(s / ku + 1) * de],
                        |s, y| {
                            let offset = s * (de + DN_PAD);
                            pf.dn.s(offset..offset + de).copy_from_slice(y);
                        },
                    );
                    v.ok.store(ok, std::sync::atomic::Ordering::Release);
                }
            }
            self.bar(ctx, pf, PH_MOE_DOWN);
            v.ok.load(std::sync::atomic::Ordering::Acquire)
        } else {
            false
        };
        #[cfg(not(feature = "llm-vulkan"))]
        let gpu_routed = false;
        // [4] routed gate/up (MUL_MAT_ID), shared down projection
        let nu = if gpu_routed {
            0
        } else {
            pf.n_units[0].load(Relaxed)
        };
        // With a streaming target, overlap reads for the routed experts
        // with the shared projection and the first gate/up units. Each
        // split expert has exactly one unit starting at column zero.
        #[cfg(target_os = "linux")]
        if self.streams_experts() {
            for i in (tid..nu).step_by(pf.nth) {
                // SAFETY: PH_MOE_UNITS_BUILD published nu initialized units.
                // The table stays read-only until the gate/up barrier.
                let (e, c0, _) = unsafe { *pf.units.p(i) };
                if c0 == 0 {
                    self.hint_routed_expert(l, e as usize);
                }
            }
        }
        let sd = self.dense(
            pf,
            n,
            lt.down_shexp,
            pf.shh.p(0),
            pf.sdn.p(0),
            de,
            std::ptr::null(),
        );
        let sd = Dense {
            act: if sh_at.is_some() {
                pf.sh_act.p(0) as *const u8
            } else {
                std::ptr::null()
            },
            ..sd
        };
        {
            let ctr = step_ctr(pf, ts);
            let next = || ctr.fetch_add(1, Relaxed);
            let shared_units = if ffs == 0 {
                0
            } else if shared_overlap {
                1
            } else {
                sd.units()
            };
            let total = nu + shared_units;
            loop {
                let u = next();
                if u >= total {
                    break;
                }
                if shared_overlap && u == 0 {
                    #[cfg(feature = "npu-prefill")]
                    self.pf_shared_overlap(pf, n, &ops[1..], &sd, ffs, sh_at);
                } else if u < nu + usize::from(shared_overlap) {
                    #[cfg(feature = "npu-prefill")]
                    if shared_overlap {
                        self.npu_prefill.as_ref().unwrap().note_expert_unit();
                    }
                    // SAFETY: units read-only after the barrier.
                    let ei = u - usize::from(shared_overlap);
                    let (e, c0, c1) = unsafe { *pf.units.p(ei) };
                    let rb = rat.bytes(de);
                    let t0 = if prof { ticks() } else { 0 };
                    self.mmid_unit(
                        pf,
                        ts,
                        &[(&wge, pf.g.p(0)), (&wue, pf.u.p(0))],
                        e as usize,
                        c0 as usize,
                        c1 as usize,
                        pf.actr.p(0),
                        rb,
                        ffe,
                        ku,
                        false,
                    );
                    if prof {
                        let t1 = ticks();
                        pf_prof(pf, tid).sub[SUB_GATE_UP] += t1 - t0;
                    }
                } else {
                    let c0 = (u - nu) * sd.cu;
                    let t0 = if prof { ticks() } else { 0 };
                    self.dense_unit(&sd, n, c0, (c0 + sd.cu).min(sd.w.rows));
                    if prof {
                        let t1 = ticks();
                        pf_prof(pf, tid).sub[SUB_SHARED_DOWN] += t1 - t0;
                    }
                }
            }
        }
        self.bar(ctx, pf, PH_MOE_GATE_UP);

        // [5] swiglu + from_float of every routed row (down activations)
        let dat = wde.qtype().act();
        let hrb = dat.bytes(ffe);
        for s in share(pf, ts, if gpu_routed { 0 } else { n * ku }, 16, tid) {
            // SAFETY: routed row s is owned by this thread.
            unsafe {
                let e0 = *pf.ids.p(s);
                if e0 < 0 || (e0 as usize) >= ne {
                    continue;
                }
                let h = &mut ts.kq[..ffe];
                if self.pf_only_q8k(&wde, false)
                    && kernels_sys::fused::gate(
                        pf.g.s(s * ffe..(s + 1) * ffe),
                        pf.u.s(s * ffe..(s + 1) * ffe),
                        pf.hq.s(s * hrb..(s + 1) * hrb),
                        h,
                        false,
                    )
                {
                    continue;
                }
                ops::swiglu(
                    pf.g.s(s * ffe..(s + 1) * ffe),
                    pf.u.s(s * ffe..(s + 1) * ffe),
                    h,
                );
                #[cfg(feature = "f32-reference")]
                if self.f32_reference.is_some() {
                    pf.href.s(s * ffe..(s + 1) * ffe).copy_from_slice(h);
                }
                quantize_row_raw(dat, h.as_ptr(), pf.hq.p(s * hrb), ffe);
            }
        }
        self.bar(ctx, pf, PH_MOE_SWIGLU_QUANT);

        // [6] routed down (MUL_MAT_ID)
        let nd = if gpu_routed {
            0
        } else {
            pf.n_units[1].load(Relaxed)
        };
        {
            let ctr = step_ctr(pf, ts);
            let next = || ctr.fetch_add(1, Relaxed);
            loop {
                let u = next();
                if u >= nd {
                    break;
                }
                #[cfg(all(
                    target_os = "macos",
                    target_arch = "aarch64",
                    not(feature = "f32-reference")
                ))]
                if n >= 64 && nd >= 8 && u < 8 && kernels_sys::metal::forced() {
                    if u == 0 && !Self::metal_experts(pf, &wde, nu, 8, de + DN_PAD) {
                        for j in 0..8 {
                            // SAFETY: ticket zero owns the eight reserved units.
                            let (e, c0, c1) = unsafe { *pf.units.p(nu + j) };
                            self.mmid_unit(
                                pf,
                                ts,
                                &[(&wde, pf.dn.p(0))],
                                e as usize,
                                c0 as usize,
                                c1 as usize,
                                pf.hq.p(0),
                                hrb,
                                de + DN_PAD,
                                1,
                                true,
                            );
                        }
                    }
                    continue;
                }
                // SAFETY: units read-only after the barrier.
                let (e, c0, c1) = unsafe { *pf.units.p(nu + u) };
                self.mmid_unit(
                    pf,
                    ts,
                    &[(&wde, pf.dn.p(0))],
                    e as usize,
                    c0 as usize,
                    c1 as usize,
                    pf.hq.p(0),
                    hrb,
                    de + DN_PAD,
                    1,
                    true,
                );
            }
        }
        self.bar(ctx, pf, PH_MOE_DOWN);

        // [7] weighted expert sum (ggml_add chain in slot order) + gated shared expert + residual
        for t in share(pf, ts, n, 4, tid) {
            // SAFETY: row t of x (the next layer input) is owned by this thread; the rest read-only.
            unsafe {
                let w = pf.w.s(t * ku..(t + 1) * ku);
                let sg = *pf.sg.p(t);
                let x1 = pf.x1.s((rows.r0 + t) * de..(rows.r0 + t + 1) * de);
                let sdn = pf.sdn.s(t * de..(t + 1) * de);
                let ds = de + DN_PAD;
                let dn = pf.dn.s(t * ku * ds..(t + 1) * ku * ds);
                let x = pf.x.s((rows.r0 + t) * de..(rows.r0 + t + 1) * de);
                let ids = pf.ids.s(t * ku..(t + 1) * ku);
                let active_k = ids
                    .iter()
                    .take_while(|&&e| e >= 0 && (e as usize) < ne)
                    .count();
                if active_k == 0 {
                    for c in 0..de {
                        let s = if ffs == 0 {
                            0.
                        } else if lt.shexp_gate.is_some() {
                            sdn[c] * sg
                        } else {
                            sdn[c]
                        };
                        x[c] = s + x1[c];
                    }
                } else {
                    for c in 0..de {
                        let mut m = dn[c] * w[0];
                        for j in 1..active_k {
                            let p = dn[j * ds + c] * w[j];
                            m += p;
                        }
                        let s = if ffs == 0 {
                            0.
                        } else if lt.shexp_gate.is_some() {
                            sdn[c] * sg
                        } else {
                            sdn[c]
                        };
                        let f = m + s;
                        x[c] = f + x1[c];
                    }
                }
                if trace {
                    let mut moe = vec![0f32; de];
                    for c in 0..de {
                        let mut m = dn[c] * w[0];
                        for j in 1..ku {
                            m += dn[j * ds + c] * w[j];
                        }
                        moe[c] = m;
                    }
                    self.ptr(l, "ffn_moe_out", n * de, t * de, &moe);
                    self.ptr(l, "ffn_shexp", n * de, t * de, sdn);
                    self.ptr(l, "l_out", n * de, t * de, x);
                }
            }
        }
        self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
    }

    /// Independent shared FFN branch, owned by one existing worker while the
    /// rest compute routed experts. All output consumers follow PH_MOE_GATE_UP.
    #[cfg(feature = "npu-prefill")]
    fn pf_shared_overlap(
        &self,
        pf: &Pf,
        n: usize,
        gate_up: &[Dense],
        down: &Dense,
        ffs: usize,
        at: Option<ActType>,
    ) {
        let _activity = self.npu_prefill.as_ref().unwrap().begin_shared_overlap();
        for op in gate_up {
            self.dense_unit(op, n, 0, op.w.rows);
        }
        // SAFETY: this indivisible unit exclusively owns shared scratch. xn and
        // original dense activation buffers remain immutable through this layer.
        unsafe {
            for t in 0..n {
                ops::swiglu(
                    pf.shg.s(t * ffs..(t + 1) * ffs),
                    pf.shu.s(t * ffs..(t + 1) * ffs),
                    pf.shh.s(t * ffs..(t + 1) * ffs),
                );
            }
            // Keep the exact native activation layout for a latched CPU fallback.
            // Experts use actr/hq, never this private shared-down buffer.
            if let Some(at) = at {
                let rb = at.bytes(ffs);
                let full = n - n % 4;
                for a in (0..full).step_by(4) {
                    quantize_mat4_raw(at, pf.shh.p(a * ffs), pf.sh_act.p(a * rb), ffs);
                }
                for a in full..n {
                    quantize_row_raw(at, pf.shh.p(a * ffs), pf.sh_act.p(a * rb), ffs);
                }
            }
        }
        self.dense_unit(down, n, 0, down.w.rows);
    }

    // ------------------------------------------------------------ Stage 2 & 3 NPU MoE + DualPipe

    /// Lazily populate head-major `pf.q16` (and `pf.q8` when `kv.k8()`) from `pf.qf` for token
    /// range `[t_off .. t_off + n_sub)`. Invoked ONLY on the rare Adreno Vulkan GPU fault fallback
    /// path when `pf_att_prep_range` skipped `q16`/`q8` writes for GPU-owned tokens `tl < cpu_q_start`.
    #[cfg(any(test, feature = "npu-prefill"))]
    fn pf_materialize_cpu_q_range(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        t_off: usize,
        n_sub: usize,
        tid: usize,
    ) {
        if n_sub == 0 {
            return;
        }
        let d = &self.plan.desc;
        let (hd, nh, nkv) = (d.head_dim, d.n_head, d.n_head_kv);
        let (group, att_w) = (nh / nkv, nh * hd);
        let k8 = self.kv.k8();
        let rb = kv8::row_bytes(hd);
        for tl in share(pf, ts, n_sub, 4, tid) {
            let t = t_off + tl;
            // SAFETY: `pf.qf` is read-only and token `t`'s `pf.q16`/`pf.q8` rows are owned by this thread.
            unsafe {
                for h in 0..nh {
                    let qf = pf.qf.s(t * att_w + h * hd..t * att_w + (h + 1) * hd);
                    let c = ((h / group) * pf.ub + t) * group + h % group;
                    ops::fp32_to_fp16(qf, pf.q16.s(c * hd..(c + 1) * hd));
                    if k8 {
                        kv8::quant_row(qf, pf.q8.s(c * rb..(c + 1) * rb));
                    }
                }
            }
        }
    }

    /// True when Wave 10B zero-dequant `ATTN_F_KV_Q8` staging is active for this engine + NPU.
    #[cfg(feature = "npu-prefill")]
    #[inline]
    fn npu_attn_kv_q8(&self, npu: &crate::npu_prefill::Prefill) -> bool {
        self.kv == KvType::KV8 && npu.supports_attn_v2()
    }

    /// Cooperatively populate prefix KV positions `[0..p0)` into Wave 10 `attn_kv` staging:
    /// - Wave 10B `ATTN_F_KV_Q8` (`st.kv_q8`): direct contiguous `memcpy` of raw `block_q8_0`
    ///   rows from `kcache8` and `vcache8` (zero CPU dequantization!).
    /// - `F16` KV (`MiniCPM5`): `memcpy` contiguous `K` rows + NEON 8×8 transpose `V^T -> V`.
    /// - Wave 10A `KV8` fallback (`!st.kv_q8`): 8T parallel Q8_0 -> FP16 dequantization.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_npu_attn_stage_prefix_kv(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        p0: usize,
        st: crate::npu_prefill::NpuAttnStaging,
        tid: usize,
    ) {
        if p0 == 0 {
            return;
        }
        let d = &self.plan.desc;
        let (hd, nkv) = (d.head_dim, d.n_head_kv);
        let ai = self.att_index[l];
        let kv_len = nkv * self.n_ctx * hd;
        let k8 = self.kv.k8();
        assert_ne!(self.kv, KvType::K8V4, "mixed KV uses CPU attention");
        let v8 = self.kv.packed_v();
        let rb = kv8::row_bytes(hd);
        const PBLK: usize = 32;
        let n_pblk = p0.div_ceil(PBLK);
        let total_units = nkv * n_pblk;
        let kv_stride = st.kv_stride_elems as usize;
        for u in share(pf, ts, total_units, 1, tid) {
            let kvh = u / n_pblk;
            let pb = u % n_pblk;
            let p_start = pb * PBLK;
            let p_end = (p_start + PBLK).min(p0);
            let count = p_end - p_start;
            unsafe {
                if st.kv_q8 {
                    let k_head_dst = (st.k_ptr as *mut u8).add(kvh * kv_stride + p_start * rb);
                    let v_head_dst = (st.v_ptr as *mut u8).add(kvh * kv_stride + p_start * rb);
                    let kat = self.k8row(ai, kvh, p_start);
                    let vat = self.v8row(ai, kvh, p_start);
                    std::ptr::copy_nonoverlapping(self.kcache8.ptr_at(kat), k_head_dst, count * rb);
                    std::ptr::copy_nonoverlapping(self.vcache8.ptr_at(vat), v_head_dst, count * rb);
                    continue;
                }
                let k_head_dst = st.k_ptr.add(kvh * kv_stride + p_start * hd);
                let v_head_dst = st.v_ptr.add(kvh * kv_stride + p_start * hd);
                if k8 {
                    for i in 0..count {
                        let pos = p_start + i;
                        let at = self.k8row(ai, kvh, pos);
                        kv8::deq_f16(
                            self.kcache8.at(at..at + rb),
                            hd,
                            &mut ts.tmpn[..hd],
                            std::slice::from_raw_parts_mut(k_head_dst.add(i * hd), hd),
                        );
                    }
                } else {
                    let at = ai * kv_len + (kvh * self.n_ctx + p_start) * hd;
                    std::ptr::copy_nonoverlapping(self.kcache.ptr_at(at), k_head_dst, count * hd);
                }
                if v8 {
                    for i in 0..count {
                        let pos = p_start + i;
                        let at = self.v8row(ai, kvh, pos);
                        kv8::deq_f16(
                            self.vcache8.at(at..at + rb),
                            hd,
                            &mut ts.tmpn[..hd],
                            std::slice::from_raw_parts_mut(v_head_dst.add(i * hd), hd),
                        );
                    }
                } else {
                    vt_f16_to_v_f16_block(
                        self.vcache.ptr_at(self.vrow(ai, kvh * hd)),
                        self.v_stride,
                        p_start,
                        count,
                        hd,
                        v_head_dst,
                    );
                }
            }
        }
    }

    #[cfg(any(test, feature = "npu-prefill"))]
    #[allow(clippy::too_many_arguments)]
    fn pf_att_prep_range(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        t_off: usize,
        n_sub: usize,
        p0_sub: usize,
        tid: usize,
        cpu_q_start: usize,
    ) {
        self.pf_att_prep_range_impl(
            pf,
            ts,
            l,
            t_off,
            n_sub,
            p0_sub,
            tid,
            cpu_q_start..n_sub,
            #[cfg(feature = "npu-prefill")]
            None,
        );
    }

    #[cfg(any(test, feature = "npu-prefill"))]
    #[allow(clippy::too_many_arguments)]
    fn pf_att_prep_range_impl(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        t_off: usize,
        n_sub: usize,
        p0_sub: usize,
        tid: usize,
        cpu_q_range: std::ops::Range<usize>,
        #[cfg(feature = "npu-prefill")] npu_stage: Option<NpuAttnPrepStage>,
    ) {
        let d = &self.plan.desc;
        let lt = &self.plan.layers[l];
        let Mixer::Attention {
            gate,
            q_norm,
            k_norm,
            ..
        } = lt.mixer
        else {
            unreachable!()
        };
        let (hd, nh, nkv) = (d.head_dim, d.n_head, d.n_head_kv);
        let (group, att_w, kvw, eps) = (nh / nkv, nh * hd, nkv * hd, d.rms_eps);
        let ai = self.att_index[l];
        let kv_len = nkv * self.n_ctx * hd;
        let k8 = self.kv.k8();
        #[cfg(feature = "npu-prefill")]
        assert!(npu_stage.is_none() || self.kv != KvType::K8V4);
        let v8 = self.kv.packed_v();
        let rb = kv8::row_bytes(hd);
        let wqn = q_norm.map(|id| self.ws.get(id).f32_slice());
        let wkn = k_norm.map(|id| self.ws.get(id).f32_slice());

        #[cfg(target_arch = "aarch64")]
        let fast_neon_rope = wqn.is_none()
            && wkn.is_none()
            && d.n_rot == hd
            && hd % 16 == 0
            && hd <= 256
            && d.rope_sections[3] == 0
            && (gate.is_some() || !d.has_attn_gate);
        #[cfg(not(target_arch = "aarch64"))]
        let fast_neon_rope = false;

        #[cfg(target_arch = "aarch64")]
        if fast_neon_rope {
            const ROPE_CHUNK: usize = 32;
            let half = hd / 2;
            let chunk = if n_sub >= pf.nth * ROPE_CHUNK {
                ROPE_CHUNK
            } else {
                ROPE_CHUNK.min((n_sub / pf.nth.max(1)).max(8))
            };
            let n_chunks = n_sub.div_ceil(chunk);
            for cidx in share(pf, ts, n_chunks, 1, tid) {
                let tl_start = cidx * chunk;
                let tl_end = (tl_start + chunk).min(n_sub);
                let mut cos_v = [0.0f32; 128];
                let mut sin_v = [0.0f32; 128];
                // SAFETY: chunk tokens `[tl_start..tl_end)` are owned exclusively by this thread;
                // `pf.rope` is read-only and holds `hd` interleaved `(cos, sin)` floats per token.
                unsafe {
                    for tl in tl_start..tl_end {
                        let t = t_off + tl;
                        let pos = p0_sub + tl;
                        let need_cpu_q = tl >= cpu_q_range.start && tl < cpu_q_range.end;
                        rope_load_cs_neon(
                            pf.rope.p(t * hd),
                            cos_v.as_mut_ptr(),
                            sin_v.as_mut_ptr(),
                            half,
                        );
                        let q_src_base = pf.qkv.p(t * att_w);
                        let q_dst_base = pf.qf.p(t * att_w);
                        #[cfg(feature = "npu-prefill")]
                        let want_npu_q = npu_stage
                            .is_some_and(|s| !s.staging.q_ptr.is_null() && tl >= s.q_start_rel);
                        #[cfg(not(feature = "npu-prefill"))]
                        let want_npu_q = false;
                        for h in 0..nh {
                            let src = q_src_base.add(h * hd);
                            let dst = q_dst_base.add(h * hd);
                            if need_cpu_q {
                                let c = ((h / group) * pf.ub + t) * group + h % group;
                                let q16_ptr = pf.q16.p(c * hd);
                                if d.rope_neox {
                                    rope_neox_neon_head::<true, true>(
                                        src,
                                        dst,
                                        q16_ptr,
                                        cos_v.as_ptr(),
                                        sin_v.as_ptr(),
                                        half,
                                    );
                                } else {
                                    rope_llama_neon_head::<true, true>(
                                        src,
                                        dst,
                                        q16_ptr,
                                        cos_v.as_ptr(),
                                        sin_v.as_ptr(),
                                        half,
                                    );
                                }
                                if k8 {
                                    let qf_s = std::slice::from_raw_parts(dst, hd);
                                    kv8::quant_row(qf_s, pf.q8.s(c * rb..(c + 1) * rb));
                                }
                                #[cfg(feature = "npu-prefill")]
                                if want_npu_q {
                                    let ns = npu_stage.unwrap();
                                    let tq = tl - ns.q_start_rel;
                                    let q_idx = (((h / group) * ns.staging.nq + tq) * group
                                        + h % group)
                                        * hd;
                                    std::ptr::copy_nonoverlapping(
                                        q16_ptr,
                                        ns.staging.q_ptr.add(q_idx),
                                        hd,
                                    );
                                    if !ns.staging.gate_ptr.is_null() {
                                        ops::fp32_to_fp16(
                                            std::slice::from_raw_parts(
                                                ns.gate_base.add(t * att_w + h * hd),
                                                hd,
                                            ),
                                            std::slice::from_raw_parts_mut(
                                                ns.staging.gate_ptr.add(q_idx),
                                                hd,
                                            ),
                                        );
                                    }
                                }
                            } else if want_npu_q {
                                #[cfg(feature = "npu-prefill")]
                                {
                                    let ns = npu_stage.unwrap();
                                    let tq = tl - ns.q_start_rel;
                                    let q_idx = (((h / group) * ns.staging.nq + tq) * group
                                        + h % group)
                                        * hd;
                                    let npu_q_ptr = ns.staging.q_ptr.add(q_idx);
                                    if d.rope_neox {
                                        rope_neox_neon_head::<true, true>(
                                            src,
                                            dst,
                                            npu_q_ptr,
                                            cos_v.as_ptr(),
                                            sin_v.as_ptr(),
                                            half,
                                        );
                                    } else {
                                        rope_llama_neon_head::<true, true>(
                                            src,
                                            dst,
                                            npu_q_ptr,
                                            cos_v.as_ptr(),
                                            sin_v.as_ptr(),
                                            half,
                                        );
                                    }
                                    if !ns.staging.gate_ptr.is_null() {
                                        ops::fp32_to_fp16(
                                            std::slice::from_raw_parts(
                                                ns.gate_base.add(t * att_w + h * hd),
                                                hd,
                                            ),
                                            std::slice::from_raw_parts_mut(
                                                ns.staging.gate_ptr.add(q_idx),
                                                hd,
                                            ),
                                        );
                                    }
                                }
                            } else if d.rope_neox {
                                rope_neox_neon_head::<true, false>(
                                    src,
                                    dst,
                                    std::ptr::null_mut(),
                                    cos_v.as_ptr(),
                                    sin_v.as_ptr(),
                                    half,
                                );
                            } else {
                                rope_llama_neon_head::<true, false>(
                                    src,
                                    dst,
                                    std::ptr::null_mut(),
                                    cos_v.as_ptr(),
                                    sin_v.as_ptr(),
                                    half,
                                );
                            }
                        }
                        let k_src_base = pf.kr.p(t * kvw);
                        for kvh in 0..nkv {
                            let src = k_src_base.add(kvh * hd);
                            if k8 {
                                let kn_ptr = ts.tmpn.as_mut_ptr();
                                if d.rope_neox {
                                    rope_neox_neon_head::<true, false>(
                                        src,
                                        kn_ptr,
                                        std::ptr::null_mut(),
                                        cos_v.as_ptr(),
                                        sin_v.as_ptr(),
                                        half,
                                    );
                                } else {
                                    rope_llama_neon_head::<true, false>(
                                        src,
                                        kn_ptr,
                                        std::ptr::null_mut(),
                                        cos_v.as_ptr(),
                                        sin_v.as_ptr(),
                                        half,
                                    );
                                }
                                let at = self.k8row(ai, kvh, pos);
                                kv8::quant_row(&ts.tmpn[..hd], self.kcache8.at(at..at + rb));
                                #[cfg(feature = "npu-prefill")]
                                if let Some(ns) = npu_stage {
                                    if ns.staging.kv_q8 {
                                        let k_dst = (ns.staging.k_ptr as *mut u8).add(
                                            kvh * ns.staging.kv_stride_elems as usize + pos * rb,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            self.kcache8.ptr_at(at),
                                            k_dst,
                                            rb,
                                        );
                                    } else {
                                        let k_dst = ns.staging.k_ptr.add(
                                            kvh * ns.staging.kv_stride_elems as usize + pos * hd,
                                        );
                                        ops::fp32_to_fp16(
                                            &ts.tmpn[..hd],
                                            std::slice::from_raw_parts_mut(k_dst, hd),
                                        );
                                    }
                                }
                            } else {
                                let at = ai * kv_len + (kvh * self.n_ctx + pos) * hd;
                                let k16_ptr = self.kcache.ptr_at(at);
                                if d.rope_neox {
                                    rope_neox_neon_head::<false, true>(
                                        src,
                                        std::ptr::null_mut(),
                                        k16_ptr,
                                        cos_v.as_ptr(),
                                        sin_v.as_ptr(),
                                        half,
                                    );
                                } else {
                                    rope_llama_neon_head::<false, true>(
                                        src,
                                        std::ptr::null_mut(),
                                        k16_ptr,
                                        cos_v.as_ptr(),
                                        sin_v.as_ptr(),
                                        half,
                                    );
                                }
                                #[cfg(feature = "npu-prefill")]
                                if let Some(ns) = npu_stage {
                                    let k_dst = ns
                                        .staging
                                        .k_ptr
                                        .add(kvh * ns.staging.kv_stride_elems as usize + pos * hd);
                                    std::ptr::copy_nonoverlapping(k16_ptr, k_dst, hd);
                                }
                            }
                        }
                        if v8 {
                            for kvh in 0..nkv {
                                let v_src = pf.vr.s(t * kvw + kvh * hd..t * kvw + (kvh + 1) * hd);
                                let at = self.v8row(ai, kvh, pos);
                                self.kv.pack_v(
                                    v_src,
                                    self.vcache8.at(at..at + self.kv.packed_v_bytes(hd)),
                                );
                                #[cfg(feature = "npu-prefill")]
                                if let Some(ns) = npu_stage {
                                    if ns.staging.kv_q8 {
                                        let v_dst = (ns.staging.v_ptr as *mut u8).add(
                                            kvh * ns.staging.kv_stride_elems as usize + pos * rb,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            self.vcache8.ptr_at(at),
                                            v_dst,
                                            rb,
                                        );
                                    } else {
                                        let v_dst = ns.staging.v_ptr.add(
                                            kvh * ns.staging.kv_stride_elems as usize + pos * hd,
                                        );
                                        ops::fp32_to_fp16(
                                            v_src,
                                            std::slice::from_raw_parts_mut(v_dst, hd),
                                        );
                                    }
                                }
                            }
                        } else {
                            #[cfg(feature = "npu-prefill")]
                            if let Some(ns) = npu_stage {
                                for kvh in 0..nkv {
                                    let v_src =
                                        pf.vr.s(t * kvw + kvh * hd..t * kvw + (kvh + 1) * hd);
                                    let v_dst = ns
                                        .staging
                                        .v_ptr
                                        .add(kvh * ns.staging.kv_stride_elems as usize + pos * hd);
                                    ops::fp32_to_fp16(
                                        v_src,
                                        std::slice::from_raw_parts_mut(v_dst, hd),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        if !fast_neon_rope {
            for tl in share(pf, ts, n_sub, 2, tid) {
                let t = t_off + tl;
                let pos = p0_sub + tl;
                let need_cpu_q = tl >= cpu_q_range.start && tl < cpu_q_range.end;
                // SAFETY: token `t` / position `pos` rows are owned by this thread.
                unsafe {
                    let cache = pf.rope.s(t * hd..(t + 1) * hd);
                    #[cfg(feature = "npu-prefill")]
                    let want_npu_q = npu_stage
                        .is_some_and(|s| !s.staging.q_ptr.is_null() && tl >= s.q_start_rel);
                    for h in 0..nh {
                        let src = if gate.is_some() || !d.has_attn_gate {
                            pf.qkv.s(t * att_w + h * hd..t * att_w + (h + 1) * hd)
                        } else {
                            pf.qkv
                                .s(t * 2 * att_w + h * 2 * hd..t * 2 * att_w + h * 2 * hd + hd)
                        };
                        let qn = &mut ts.tmpn[..hd];
                        if let Some(wqn) = wqn {
                            ops::rms_norm_mul(src, wqn, qn, eps);
                        } else {
                            qn.copy_from_slice(src);
                        }
                        super::apply_rope_inplace(qn, d.n_rot, cache, d.rope_neox);
                        pf.qf
                            .s(t * att_w + h * hd..t * att_w + (h + 1) * hd)
                            .copy_from_slice(qn);
                        if need_cpu_q {
                            let c = ((h / group) * pf.ub + t) * group + h % group;
                            ops::fp32_to_fp16(qn, pf.q16.s(c * hd..(c + 1) * hd));
                            if k8 {
                                kv8::quant_row(qn, pf.q8.s(c * rb..(c + 1) * rb));
                            }
                        }
                        #[cfg(feature = "npu-prefill")]
                        if want_npu_q {
                            let ns = npu_stage.unwrap();
                            let tq = tl - ns.q_start_rel;
                            let q_idx =
                                (((h / group) * ns.staging.nq + tq) * group + h % group) * hd;
                            ops::fp32_to_fp16(
                                qn,
                                std::slice::from_raw_parts_mut(ns.staging.q_ptr.add(q_idx), hd),
                            );
                            if !ns.staging.gate_ptr.is_null() {
                                ops::fp32_to_fp16(
                                    std::slice::from_raw_parts(
                                        ns.gate_base.add(t * att_w + h * hd),
                                        hd,
                                    ),
                                    std::slice::from_raw_parts_mut(
                                        ns.staging.gate_ptr.add(q_idx),
                                        hd,
                                    ),
                                );
                            }
                        }
                    }
                    for kvh in 0..nkv {
                        let src = pf.kr.s(t * kvw + kvh * hd..t * kvw + (kvh + 1) * hd);
                        let kn = &mut ts.tmpn[..hd];
                        if let Some(wkn) = wkn {
                            ops::rms_norm_mul(src, wkn, kn, eps);
                        } else {
                            kn.copy_from_slice(src);
                        }
                        super::apply_rope_inplace(kn, d.n_rot, cache, d.rope_neox);
                        if k8 {
                            let at = self.k8row(ai, kvh, pos);
                            kv8::quant_row(kn, self.kcache8.at(at..at + rb));
                            #[cfg(feature = "npu-prefill")]
                            if let Some(ns) = npu_stage {
                                if ns.staging.kv_q8 {
                                    let k_dst = (ns.staging.k_ptr as *mut u8)
                                        .add(kvh * ns.staging.kv_stride_elems as usize + pos * rb);
                                    std::ptr::copy_nonoverlapping(
                                        self.kcache8.ptr_at(at),
                                        k_dst,
                                        rb,
                                    );
                                } else {
                                    let k_dst = ns
                                        .staging
                                        .k_ptr
                                        .add(kvh * ns.staging.kv_stride_elems as usize + pos * hd);
                                    ops::fp32_to_fp16(
                                        kn,
                                        std::slice::from_raw_parts_mut(k_dst, hd),
                                    );
                                }
                            }
                        } else {
                            let at = ai * kv_len + (kvh * self.n_ctx + pos) * hd;
                            ops::fp32_to_fp16(kn, self.kcache.at(at..at + hd));
                            #[cfg(feature = "npu-prefill")]
                            if let Some(ns) = npu_stage {
                                let k_dst = ns
                                    .staging
                                    .k_ptr
                                    .add(kvh * ns.staging.kv_stride_elems as usize + pos * hd);
                                std::ptr::copy_nonoverlapping(self.kcache.ptr_at(at), k_dst, hd);
                            }
                        }
                    }
                    if v8 {
                        for kvh in 0..nkv {
                            let v_src = pf.vr.s(t * kvw + kvh * hd..t * kvw + (kvh + 1) * hd);
                            let at = self.v8row(ai, kvh, pos);
                            self.kv.pack_v(
                                v_src,
                                self.vcache8.at(at..at + self.kv.packed_v_bytes(hd)),
                            );
                            #[cfg(feature = "npu-prefill")]
                            if let Some(ns) = npu_stage {
                                if ns.staging.kv_q8 {
                                    let v_dst = (ns.staging.v_ptr as *mut u8)
                                        .add(kvh * ns.staging.kv_stride_elems as usize + pos * rb);
                                    std::ptr::copy_nonoverlapping(
                                        self.vcache8.ptr_at(at),
                                        v_dst,
                                        rb,
                                    );
                                } else {
                                    let v_dst = ns
                                        .staging
                                        .v_ptr
                                        .add(kvh * ns.staging.kv_stride_elems as usize + pos * hd);
                                    ops::fp32_to_fp16(
                                        v_src,
                                        std::slice::from_raw_parts_mut(v_dst, hd),
                                    );
                                }
                            }
                        }
                    } else {
                        #[cfg(feature = "npu-prefill")]
                        if let Some(ns) = npu_stage {
                            for kvh in 0..nkv {
                                let v_src = pf.vr.s(t * kvw + kvh * hd..t * kvw + (kvh + 1) * hd);
                                let v_dst = ns
                                    .staging
                                    .v_ptr
                                    .add(kvh * ns.staging.kv_stride_elems as usize + pos * hd);
                                ops::fp32_to_fp16(v_src, std::slice::from_raw_parts_mut(v_dst, hd));
                            }
                        }
                    }
                }
            }
        }

        // V^T cache write in 32-position cache-line blocks using NEON 8×8 FP32->FP16 transpose (FP16 V only).
        if !v8 {
            for blk in share(pf, ts, n_sub.div_ceil(32), 1, tid) {
                let tr = blk * 32..((blk + 1) * 32).min(n_sub);
                // SAFETY: positions `p0_sub + tr` of every V^T row are owned by this thread.
                unsafe {
                    vt_fp32_to_fp16_block(
                        pf.vr.p((t_off + tr.start) * kvw),
                        kvw,
                        self.vcache.ptr_at(self.vrow(ai, 0)),
                        self.v_stride,
                        p0_sub + tr.start,
                        tr.len(),
                    );
                }
            }
        }

        // Wave 10: Populate prefix KV `[0..p0)` ONCE per layer (during `uA`, `t_off == 0 && p0_sub > 0`).
        #[cfg(feature = "npu-prefill")]
        if let Some(ns) = npu_stage {
            if t_off == 0 && p0_sub > 0 {
                self.pf_npu_attn_stage_prefix_kv(pf, ts, l, p0_sub, ns.staging, tid);
            }
        }
    }

    #[cfg(feature = "npu-prefill")]
    fn pf_moe_route_range(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        t_off: usize,
        n_sub: usize,
        tid: usize,
    ) {
        self.pf_moe_route_range_with_prune(pf, ts, l, t_off, n_sub, tid, false);
    }

    #[cfg(feature = "npu-prefill")]
    #[expect(
        clippy::excessive_precision,
        clippy::manual_clamp,
        clippy::needless_range_loop,
        clippy::too_many_arguments,
        reason = "preserve min/max NaN handling and the exact rounding constants"
    )]
    fn pf_moe_route_range_with_prune(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        t_off: usize,
        n_sub: usize,
        tid: usize,
        prune_verify: bool,
    ) {
        let d = &self.plan.desc;
        let lt = self.plan.layers[l].moe();
        let (de, ne, ku) = (d.n_embd, d.n_expert, d.n_expert_used);
        let exp_bias = lt.exp_probs_b.map(|id| self.ws.get(id).f32_slice());
        let sg_w = lt.shexp_gate.map(|id| self.ws.get(id).f32_slice());
        let do_prune = prune_verify
            && (4..=64).contains(&ku)
            && !self.is_moe_edge_layer(l)
            && (self.moe_k_mid > 0 || self.moe_tau_solo > 0.0);
        for tl in share(pf, ts, n_sub, 4, tid) {
            let t = t_off + tl;
            // SAFETY: token `t` routing rows are owned by this thread.
            unsafe {
                let lg = pf.router.s(t * ne..(t + 1) * ne);
                let probs = pf.probs.s(t * ne..(t + 1) * ne);
                match d.expert_gating {
                    ExpertGating::Softmax => ops::soft_max(lg, probs, &mut ts.wp[..ne]),
                    ExpertGating::Sigmoid => ops::sigmoid(lg, probs),
                }
                let ids = pf.ids.s(t * ku..(t + 1) * ku);
                if let Some(bias) = exp_bias {
                    for i in 0..ne {
                        ts.wp[i] = probs[i] + bias[i];
                    }
                    ops::argsort_top_k(&ts.wp[..ne], ku, ids, &mut ts.iscr);
                } else {
                    ops::argsort_top_k(probs, ku, ids, &mut ts.iscr);
                }
                let w = pf.w.s(t * ku..(t + 1) * ku);
                for j in 0..ku {
                    w[j] = probs[ids[j] as usize];
                }
                let orig_sum = if d.expert_weights_norm {
                    let s = ops::sum(w).min(f32::INFINITY).max(6.103515625e-5);
                    for x in w.iter_mut() {
                        *x /= s;
                    }
                    1.0
                } else {
                    ops::sum(w)
                };
                let mut k_eff = ku;
                if do_prune {
                    // Match `route_prune_lane(..., None)` + `route_finalize` exactly so
                    // resident W4A8 copy verify uses the identical middle-layer fixed-K
                    // routing and renormalization as CPU decode/verify.
                    let mut order = [0usize; 64];
                    for j in 0..ku {
                        order[j] = j;
                    }
                    for i in 1..ku {
                        let cur = order[i];
                        let w_cur = w[cur];
                        let mut p = i;
                        while p > 0 && w[order[p - 1]] < w_cur {
                            order[p] = order[p - 1];
                            p -= 1;
                        }
                        order[p] = cur;
                    }
                    let mut dropped = [false; 64];
                    let k_floor = if self.moe_k_floor > 0 {
                        self.moe_k_floor
                    } else if self.moe_min_k > 0 {
                        self.moe_min_k
                    } else {
                        6
                    }
                    .clamp(1, ku);
                    let k_mid = if self.moe_k_mid > 0 {
                        self.moe_k_mid.clamp(k_floor, ku)
                    } else {
                        ku
                    };
                    let tau_shared = self.moe_prune_tau;
                    for rank in (0..ku).rev() {
                        if k_eff <= k_floor {
                            break;
                        }
                        let idx = order[rank];
                        if k_eff > k_mid || (tau_shared > 0.0 && w[idx] < tau_shared) {
                            dropped[idx] = true;
                            k_eff -= 1;
                        }
                    }
                    if k_eff < ku {
                        let mut dst = 0usize;
                        for j in 0..ku {
                            if !dropped[j] {
                                ids[dst] = ids[j];
                                w[dst] = w[j];
                                dst += 1;
                            }
                        }
                        for j in k_eff..ku {
                            ids[j] = -1;
                            w[j] = 0.0;
                        }
                        let s = ops::sum(&w[..k_eff]).min(f32::INFINITY).max(6.103515625e-5);
                        if d.expert_weights_norm {
                            for x in &mut w[..k_eff] {
                                *x /= s;
                            }
                        } else {
                            let ratio = orig_sum / s;
                            let scale = if ku >= 16 && orig_sum > s {
                                ratio.sqrt()
                            } else {
                                ratio
                            };
                            for x in &mut w[..k_eff] {
                                *x *= scale;
                            }
                        }
                    }
                }
                if d.expert_weights_scale != 0.0 && d.expert_weights_scale != 1.0 {
                    let sc = d.expert_weights_scale;
                    for x in &mut w[..k_eff] {
                        *x *= sc;
                    }
                }
                if let Some(gs) = sg_w {
                    let sgv = ops::dot_f32(&gs[..de], pf.xn.s(t * de..(t + 1) * de));
                    *pf.sg.p(t) = ops::sigmoid1(sgv);
                } else {
                    *pf.sg.p(t) = 1.0;
                }
            }
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_moe_build_order(
        &self,
        pf: &Pf,
        l: usize,
        t_off: usize,
        n_sub: usize,
        slot_idx: usize,
        ku: usize,
        ne: usize,
    ) -> Vec<(u32, u32)> {
        // SAFETY: called solely on `tid == 0` before barrier.
        unsafe {
            let _ = self.apply_turbo_skip_moe(pf, l, t_off, n_sub, ku);
            let (off_sb, order_sb, order_pos_sb) = if slot_idx == 0 {
                (&pf.off, &pf.order, &pf.order_pos)
            } else {
                (&pf.off_b, &pf.order_b, &pf.order_pos_b)
            };
            pf.npu_moe_hmx_exp[slot_idx].s(0..ne).fill(0);
            pf.npu_moe_x_inited[slot_idx].store(false, Relaxed);
            pf.npu_moe_shexp_acc[slot_idx].store(false, Relaxed);
            pf.npu_moe_finalized[slot_idx].store(false, Relaxed);
            let off = off_sb.s(0..ne + 1);
            off.fill(0);
            let s0 = t_off * ku;
            let ids = pf.ids.s(s0..s0 + n_sub * ku);
            for &e in ids.iter() {
                if e < 0 || (e as usize) >= ne {
                    continue;
                }
                off[e as usize + 1] += 1;
            }
            if n_sub >= 16 {
                for e in 0..ne {
                    ROWS_HIST[(off[e + 1] as usize).min(64)].fetch_add(1, Relaxed);
                }
            }
            for e in 0..ne {
                off[e + 1] += off[e];
            }
            let mut fill: Vec<u32> = off[..ne].to_vec();
            let order = order_sb.s(0..n_sub * ku);
            let order_pos = order_pos_sb.s(0..n_sub * ku);
            for (local_s, &e) in ids.iter().enumerate() {
                if e < 0 || (e as usize) >= ne {
                    order_pos[local_s] = 0;
                    continue;
                }
                let pos = fill[e as usize];
                order[pos as usize] = (s0 + local_s) as u32;
                order_pos[local_s] = pos - off[e as usize];
                fill[e as usize] = pos + 1;
            }
            let mut ex: Vec<(u32, u32)> = (0..ne)
                .filter(|&e| off[e + 1] > off[e])
                .map(|e| (off[e + 1] - off[e], e as u32))
                .collect();
            ex.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            ex
        }
    }

    /// Cooperatively convert `pf.xn[t_off .. t_off + n_sub]` from f32 to row-major fp16 ONCE
    /// per micro-batch into `dst_x` for W9-1 `OXN_MOE_F_GATHER_ROWS`.
    /// Returns `true` iff every element is finite and within fp16 range.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_moe_pack_shared_x(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        l: usize,
        dst_x: *mut u16,
        slot_idx: usize,
        t_off: usize,
        n_sub: usize,
        k: usize,
    ) -> bool {
        let tid = ctx.tid;
        let t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
        if tid == 0 {
            pf.npu_moe_pack_err[slot_idx].store(false, Relaxed);
        }
        ctx.barrier();
        for loc in split(n_sub, tid, pf.nth) {
            // SAFETY: disjoint token rows across threads; `pf.xn` read-only; `dst_x` sized >= `n_sub * k`.
            let ok = unsafe {
                crate::npu_prefill::pack_moe_x_rowmajor_row(
                    pf.xn.p((t_off + loc) * k),
                    k,
                    dst_x.add(loc * k),
                )
            };
            if !ok {
                pf.npu_moe_pack_err[slot_idx].store(true, Release);
                break;
            }
        }
        ctx.barrier();
        if let (Some(tr), Some(s0)) = (pf_tracer_mut(pf, tid), t0) {
            let dur = tr.now_us() - s0;
            tr.record_span(
                "moe_x_fp16",
                "cpu",
                PF_TRACE_LANE_CPU,
                l,
                s0,
                dur,
                Some(format!("\"tokens\":{n_sub}")),
            );
        }
        !pf.npu_moe_pack_err[slot_idx].load(Acquire)
    }

    /// Thread-0 helper: copy descriptors `desc_range` (and when `wave.gather_rows` is true,
    /// populate their 64B-aligned `u16 tok_idx[R_e * 32]` tables with `MOE_GATHER_PAD` sentinel)
    /// into `view.d_ptr + d_rel`.
    ///
    /// # Safety
    /// Called only on `tid == 0` while `view.d_ptr` is not read by an in-flight HMX wave.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn pf_moe_write_wave_descs(
        &self,
        pf: &Pf,
        view: crate::npu_prefill::MoeStagingView,
        wave: &crate::npu_prefill::MoeBatchPlan,
        slot_idx: usize,
        t_off: usize,
        ku: usize,
        desc_range: Range<usize>,
        d_rel: usize,
    ) {
        let slice = &wave.descs[desc_range.clone()];
        if slice.is_empty() {
            return;
        }
        let d_ptr = view.d_ptr.add(d_rel);
        std::ptr::copy_nonoverlapping(
            slice.as_ptr() as *const u8,
            d_ptr,
            std::mem::size_of_val(slice),
        );
        if !wave.gather_rows {
            return;
        }
        let (off_sb, order_sb) = if slot_idx == 0 {
            (&pf.off, &pf.order)
        } else {
            (&pf.off_b, &pf.order_b)
        };
        let off = off_sb.s(0..off_sb.len);
        let flags = wave.args_a.flags;
        for (di, desc) in slice.iter().enumerate() {
            let (entry_idx, row0) = wave.desc_meta[desc_range.start + di];
            let (is_shexp, e, np, _re, _y_off) = wave.entries[entry_idx as usize];
            let r_c = desc.r_tiles_val(flags) as usize;
            let n_rows = r_c * 32;
            let idx_dst =
                std::slice::from_raw_parts_mut(d_ptr.add(desc.x_off as usize) as *mut u16, n_rows);
            let row0 = row0 as usize;
            if is_shexp {
                for (r, slot) in idx_dst.iter_mut().enumerate() {
                    let m = row0 + r;
                    *slot = if m < np {
                        debug_assert!(m < oxn::MOE_GATHER_PAD as usize);
                        m as u16
                    } else {
                        oxn::MOE_GATHER_PAD
                    };
                }
            } else {
                let list = order_sb.s(off[e as usize] as usize..off[e as usize + 1] as usize);
                for (r, slot) in idx_dst.iter_mut().enumerate() {
                    let m = row0 + r;
                    *slot = if m < np {
                        let tok = (list[m] as usize / ku) - t_off;
                        debug_assert!(tok < oxn::MOE_GATHER_PAD as usize);
                        tok as u16
                    } else {
                        oxn::MOE_GATHER_PAD
                    };
                }
            }
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_moe_pack_range(
        &self,
        pf: &Pf,
        tid: usize,
        view: crate::npu_prefill::MoeStagingView,
        plan: &crate::npu_prefill::MoeBatchPlan,
        slot_idx: usize,
        t_off: usize,
        k: usize,
        ku: usize,
        tile_r: Range<usize>,
        stage_r: Range<usize>,
        win_stage_r: Range<usize>,
        wge: WeightRef,
        wue: WeightRef,
        wde: WeightRef,
    ) {
        let (off_sb, order_sb) = if slot_idx == 0 {
            (&pf.off, &pf.order)
        } else {
            (&pf.off_b, &pf.order_b)
        };
        if !plan.gather_rows {
            let n_tiles = tile_r.end.saturating_sub(tile_r.start);
            for u in split(n_tiles, tid, pf.nth) {
                let ti = tile_r.start + u;
                let (entry_idx, rt) = plan.tiles[ti];
                let (is_shexp, e, np, _re, x_off_rel) = plan.entries[entry_idx as usize];
                // SAFETY: disjoint `(entry_idx, rt)` tiles across threads; `pf.xn` read-only.
                let ok = unsafe {
                    let dst_x = view.x_ptr.add(x_off_rel as usize) as *mut u16;
                    if is_shexp {
                        crate::npu_prefill::pack_moe_x_tile(
                            pf.xn.p(0),
                            k,
                            np,
                            rt as usize,
                            |m| t_off + m,
                            dst_x,
                        )
                    } else {
                        let off = off_sb.s(0..off_sb.len);
                        let list =
                            order_sb.s(off[e as usize] as usize..off[e as usize + 1] as usize);
                        crate::npu_prefill::pack_moe_x_tile(
                            pf.xn.p(0),
                            k,
                            np,
                            rt as usize,
                            |m| list[m] as usize / ku,
                            dst_x,
                        )
                    }
                };
                if !ok {
                    pf.npu_moe_pack_err[slot_idx].store(true, Release);
                    return;
                }
            }
        }
        let is_w4a8 = plan.args_a.gate_kind == oxn::MOE_KIND_W4A8;
        let w4a8_host = if is_w4a8 {
            self.npu_prefill
                .as_ref()
                .and_then(|npu| npu.w4a8_host_layer_by_wge(wge))
        } else {
            None
        };
        let n_st = stage_r.end.saturating_sub(stage_r.start);
        for u in split(n_st, tid, pf.nth) {
            let si = stage_r.start + u;
            let (e, w_off_rel) = plan.stage_list[si];
            let ei = e as usize;
            // SAFETY: disjoint weight staging slots across threads.
            unsafe {
                let dst = view.w_ptr.add(w_off_rel as usize);
                if let Some((bank, stride, ne)) = w4a8_host {
                    debug_assert!(ei < ne);
                    kernels_sys::glue::stage(bank.as_ptr().add(ei * stride), dst, stride);
                } else {
                    crate::npu_prefill::stage_expert_weights(wge, wue, wde, ei, dst, is_w4a8);
                }
            }
        }
        let n_win = win_stage_r.end.saturating_sub(win_stage_r.start);
        for u in split(n_win, tid, pf.nth) {
            let wi = win_stage_r.start + u;
            let item = plan.window_stage_list[wi];
            let ei = item.expert as usize;
            // SAFETY: disjoint layer-window slots across threads; copied ONCE per layer & shared by uA/uB.
            unsafe {
                if let Some((bank, stride, ne)) = w4a8_host {
                    debug_assert!(ei < ne);
                    kernels_sys::glue::stage(bank.as_ptr().add(ei * stride), item.dst_ptr, stride);
                } else {
                    crate::npu_prefill::stage_expert_weights(
                        wge,
                        wue,
                        wde,
                        ei,
                        item.dst_ptr,
                        is_w4a8,
                    );
                }
            }
        }
    }

    /// Fused token-centric HMX MoE unpack + weighted residual accumulation (`pf.x`), eliminating
    /// writing `64 MiB` F32 into `pf.dn` and reading it back in `pf_moe_sum_residual_range`
    /// (`-128 MiB/microbatch = -256 MiB/layer` DRAM traffic, plus `-16 MiB/microbatch` when `shexp`
    /// is fused!).
    ///
    /// - Single-wave (`!x_inited && is_last_wave`): iterates `j = 0..ku` in exact order with
    ///   separate `mul + add` (no FMA contraction), matching 2-pass `unpack + sum_residual`
    ///   100% 0-ULP bit-for-bit!
    /// - Multi-wave (`!is_last_wave` or `x_inited`): accumulates HMX experts (+ HMX `shexp`)
    ///   directly into L2-hot `pf.x[t]` (and on `is_last_wave` fuses the remaining CPU experts from
    ///   `pf.dn` + CPU `sdn` + `x1` in the same pass). For later waves the caller saves
    ///   the partial sums in dead gate scratch or prescans if that buffer is too small.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_moe_unpack_fused_range(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        view: crate::npu_prefill::MoeStagingView,
        shexp_y_off: Option<(u32, usize)>,
        slot_idx: usize,
        t_off: usize,
        n_sub: usize,
        de: usize,
        ne: usize,
        ku: usize,
        x_inited: bool,
        is_last_wave: bool,
        rollback: bool,
        tid: usize,
    ) {
        let lt = self.plan.layers[l].moe();
        let has_shexp_gate = lt.shexp_gate.is_some();
        let ds = de + DN_PAD;
        let order_pos_sb = if slot_idx == 0 {
            &pf.order_pos
        } else {
            &pf.order_pos_b
        };
        let shexp_acc = pf.npu_moe_shexp_acc[slot_idx].load(Acquire);
        let tok_iter = split(n_sub, tid, pf.nth);
        ts.moe_rollback_end = tok_iter.start;
        let acc_buf = &mut ts.moe_acc[..de];
        for tl in tok_iter {
            let t = t_off + tl;
            // SAFETY: thread owns disjoint token row `t` of `pf.x` and its thread-local `moe_acc`;
            // `pf.ids`, `pf.w`, `pf.sg`, `pf.x1`, `pf.dn`, `pf.sdn`, `order_pos`, `wave_yoff`,
            // `hmx_exp`, and `view.y_ptr` are read-only during this step.
            unsafe {
                let ids = pf.ids.s(t * ku..(t + 1) * ku);
                let w = pf.w.s(t * ku..(t + 1) * ku);
                let sg = *pf.sg.p(t);
                let x1 = pf.x1.s(t * de..(t + 1) * de);
                let x = pf.x.s(t * de..(t + 1) * de);
                let wave_yoff = pf.npu_moe_wave_yoff[slot_idx].s(0..ne);
                let hmx_exp = pf.npu_moe_hmx_exp[slot_idx].s(0..ne);
                let order_pos = order_pos_sb.s(tl * ku..(tl + 1) * ku);
                let acc_ptr = acc_buf.as_mut_ptr();
                let tok_skipped = ids[0] < 0 || (ids[0] as usize) >= ne;

                if !x_inited && is_last_wave {
                    if tok_skipped {
                        // `:turbo` skipped token: routed contribution is 0, keep 100% exact shexp + x1.
                        if let Some((sh_off, rows)) = shexp_y_off {
                            let src_y = view.y_ptr.add(sh_off as usize) as *const u16;
                            let sw = if has_shexp_gate { sg } else { 1.0f32 };
                            if !crate::npu_prefill::unpack_moe_y_row_weighted(
                                src_y, de, tl, rows, sw, true, acc_ptr,
                            ) {
                                pf.npu_moe_unpack_err[slot_idx].store(true, Release);
                                return;
                            }
                        } else {
                            let sdn = pf.sdn.s(t * de..(t + 1) * de);
                            if has_shexp_gate {
                                for c in 0..de {
                                    acc_buf[c] = sdn[c] * sg;
                                }
                            } else {
                                acc_buf.copy_from_slice(sdn);
                            }
                        }
                        for c in 0..de {
                            x[c] = acc_buf[c] + x1[c];
                        }
                    } else {
                        // Single-wave 1-pass exact `j = 0..ku` order -> 100% 0-ULP bit-exact!
                        let mut ok = true;
                        let mut first_j = true;
                        for j in 0..ku {
                            let e_raw = ids[j];
                            if e_raw < 0 || (e_raw as usize) >= ne {
                                continue;
                            }
                            let e = e_raw as usize;
                            let wj = w[j];
                            let (yoff, rows) = wave_yoff[e];
                            if yoff != u32::MAX {
                                let src_y = view.y_ptr.add(yoff as usize) as *const u16;
                                let m = order_pos[j] as usize;
                                if !crate::npu_prefill::unpack_moe_y_row_weighted(
                                    src_y, de, m, rows, wj, first_j, acc_ptr,
                                ) {
                                    ok = false;
                                    break;
                                }
                            } else {
                                let dn = pf.dn.s((t * ku + j) * ds..(t * ku + j) * ds + de);
                                kernels_sys::glue::weighted(dn, acc_buf, wj, first_j);
                            }
                            first_j = false;
                        }
                        if !ok {
                            pf.npu_moe_unpack_err[slot_idx].store(true, Release);
                            return;
                        }
                        if let Some((sh_off, rows)) = shexp_y_off {
                            let src_y = view.y_ptr.add(sh_off as usize) as *const u16;
                            let sw = if has_shexp_gate { sg } else { 1.0f32 };
                            if !crate::npu_prefill::unpack_moe_y_row_weighted(
                                src_y, de, tl, rows, sw, false, acc_ptr,
                            ) {
                                pf.npu_moe_unpack_err[slot_idx].store(true, Release);
                                return;
                            }
                        } else {
                            let sdn = pf.sdn.s(t * de..(t + 1) * de);
                            if has_shexp_gate {
                                kernels_sys::glue::weighted(sdn, acc_buf, sg, false);
                            } else {
                                for c in 0..de {
                                    acc_buf[c] += sdn[c];
                                }
                            }
                        }
                        for c in 0..de {
                            x[c] = acc_buf[c] + x1[c];
                        }
                    }
                } else if !x_inited {
                    // First successful wave of a multi-wave pass: initialize `pf.x[t]`.
                    let mut inited_t = false;
                    let mut ok = true;
                    if !tok_skipped {
                        for j in 0..ku {
                            let e_raw = ids[j];
                            if e_raw < 0 || (e_raw as usize) >= ne {
                                continue;
                            }
                            let e = e_raw as usize;
                            let (yoff, rows) = wave_yoff[e];
                            if yoff != u32::MAX {
                                let src_y = view.y_ptr.add(yoff as usize) as *const u16;
                                let m = order_pos[j] as usize;
                                if !crate::npu_prefill::unpack_moe_y_row_weighted(
                                    src_y, de, m, rows, w[j], !inited_t, acc_ptr,
                                ) {
                                    ok = false;
                                    break;
                                }
                                inited_t = true;
                            }
                        }
                    }
                    if !ok {
                        pf.npu_moe_unpack_err[slot_idx].store(true, Release);
                        return;
                    }
                    if let Some((sh_off, rows)) = shexp_y_off {
                        let src_y = view.y_ptr.add(sh_off as usize) as *const u16;
                        let sw = if has_shexp_gate { sg } else { 1.0f32 };
                        if !crate::npu_prefill::unpack_moe_y_row_weighted(
                            src_y, de, tl, rows, sw, !inited_t, acc_ptr,
                        ) {
                            pf.npu_moe_unpack_err[slot_idx].store(true, Release);
                            return;
                        }
                        inited_t = true;
                    }
                    if inited_t {
                        x.copy_from_slice(acc_buf);
                    } else {
                        x.fill(0.0);
                    }
                } else if !is_last_wave {
                    // Middle wave (`x_inited == true`):
                    // skip tokens untouched by this wave completely (zero `pf.x` read and zero
                    // `pf.g` rollback copy)! For touched tokens, save `pf.x[t]` -> `pf.g[t]`
                    // right before mutating `pf.x[t]` so `pf.x[t]` stays L1D-hot for unpack.
                    let mut touched = shexp_y_off.is_some();
                    if !touched && !tok_skipped {
                        for &e_raw in &ids[..ku] {
                            if e_raw >= 0
                                && (e_raw as usize) < ne
                                && wave_yoff[e_raw as usize].0 != u32::MAX
                            {
                                touched = true;
                                break;
                            }
                        }
                    }
                    if !touched {
                        continue;
                    }
                    if rollback {
                        pf.g.s(t * de..(t + 1) * de).copy_from_slice(x);
                        ts.moe_rollback_end = tl + 1;
                    }
                    let x_ptr = x.as_mut_ptr();
                    if !tok_skipped {
                        for j in 0..ku {
                            let e_raw = ids[j];
                            if e_raw < 0 || (e_raw as usize) >= ne {
                                continue;
                            }
                            let e = e_raw as usize;
                            let (yoff, rows) = wave_yoff[e];
                            if yoff != u32::MAX {
                                let src_y = view.y_ptr.add(yoff as usize) as *const u16;
                                let m = order_pos[j] as usize;
                                if !crate::npu_prefill::unpack_moe_y_row_weighted(
                                    src_y, de, m, rows, w[j], false, x_ptr,
                                ) {
                                    pf.npu_moe_unpack_err[slot_idx].store(true, Release);
                                    return;
                                }
                            }
                        }
                    }
                    if let Some((sh_off, rows)) = shexp_y_off {
                        let src_y = view.y_ptr.add(sh_off as usize) as *const u16;
                        let sw = if has_shexp_gate { sg } else { 1.0f32 };
                        if !crate::npu_prefill::unpack_moe_y_row_weighted(
                            src_y, de, tl, rows, sw, false, x_ptr,
                        ) {
                            pf.npu_moe_unpack_err[slot_idx].store(true, Release);
                            return;
                        }
                    }
                } else {
                    // Final wave of a multi-wave pass (`x_inited == true`):
                    // fuse final HMX wave + CPU tail experts (`hmx_exp[e] == 0`) + CPU `sdn` + `x1`!
                    if rollback {
                        pf.g.s(t * de..(t + 1) * de).copy_from_slice(x);
                        ts.moe_rollback_end = tl + 1;
                    }
                    let x_ptr = x.as_mut_ptr();
                    if !tok_skipped {
                        for j in 0..ku {
                            let e_raw = ids[j];
                            if e_raw < 0 || (e_raw as usize) >= ne {
                                continue;
                            }
                            let e = e_raw as usize;
                            let (yoff, rows) = wave_yoff[e];
                            if yoff != u32::MAX {
                                let src_y = view.y_ptr.add(yoff as usize) as *const u16;
                                let m = order_pos[j] as usize;
                                if !crate::npu_prefill::unpack_moe_y_row_weighted(
                                    src_y, de, m, rows, w[j], false, x_ptr,
                                ) {
                                    pf.npu_moe_unpack_err[slot_idx].store(true, Release);
                                    return;
                                }
                            } else if hmx_exp[e] == 0 {
                                let dn = pf.dn.s((t * ku + j) * ds..(t * ku + j) * ds + de);
                                let wj = w[j];
                                kernels_sys::glue::weighted(dn, x, wj, false);
                            }
                        }
                    }
                    if let Some((sh_off, rows)) = shexp_y_off {
                        let src_y = view.y_ptr.add(sh_off as usize) as *const u16;
                        let sw = if has_shexp_gate { sg } else { 1.0f32 };
                        if !crate::npu_prefill::unpack_moe_y_row_weighted(
                            src_y, de, tl, rows, sw, false, x_ptr,
                        ) {
                            pf.npu_moe_unpack_err[slot_idx].store(true, Release);
                            return;
                        }
                    } else if !shexp_acc {
                        let sdn = pf.sdn.s(t * de..(t + 1) * de);
                        if has_shexp_gate {
                            kernels_sys::glue::weighted(sdn, x, sg, false);
                        } else {
                            for c in 0..de {
                                x[c] += sdn[c];
                            }
                        }
                    }
                    for c in 0..de {
                        x[c] += x1[c];
                    }
                }
            }
        }
    }

    /// Pack all tiles + staged weights of one HMX MoE wave into `view`, copy descriptors, and
    /// queue its descriptor tables on `npu-rpc`. Returns FIFO completions or pack status
    /// (meaningful on `tid == 0`).
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_moe_pack_and_launch_wave(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        l: usize,
        npu: &crate::npu_prefill::Prefill,
        view: crate::npu_prefill::MoeStagingView,
        wave: &crate::npu_prefill::MoeBatchPlan,
        slot_idx: usize,
        t_off: usize,
        k: usize,
        ku: usize,
        wge: WeightRef,
        wue: WeightRef,
        wde: WeightRef,
        split_ab: bool,
        join_previous: bool,
        stage_only: bool,
    ) -> WaveLaunch {
        let tid = ctx.tid;
        let pack_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
        if tid == 0 {
            pf.npu_moe_pack_err[slot_idx].store(false, Relaxed);
        }
        ctx.barrier();
        let moe_sess = npu.moe_session_for_layer(l);
        let mut n_rpc = 0usize;
        let mut staged = false;
        // Every worker must select the same barrier schedule. For a resident
        // pass, stage both tables in this bank and let launch_staged_wave
        // enqueue one job. Keep the split pipeline for legacy mappings.
        let split_ab = split_ab && !(npu.resident_moe && npu.moe_pass_enabled(moe_sess));
        if split_ab && wave.args_b.is_some() {
            self.pf_moe_pack_range(
                pf,
                tid,
                view,
                wave,
                slot_idx,
                t_off,
                k,
                ku,
                0..wave.ta,
                0..wave.stage_a,
                0..wave.window_stage_a,
                wge,
                wue,
                wde,
            );
            if tid == 0 {
                unsafe {
                    self.pf_moe_write_wave_descs(
                        pf,
                        view,
                        wave,
                        slot_idx,
                        t_off,
                        ku,
                        0..wave.da,
                        0,
                    );
                }
            }
            ctx.barrier();
            if tid == 0 {
                if pf.npu_moe_pack_err[slot_idx].load(Acquire) {
                    if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                        wb.invalidate();
                    }
                } else if npu.launch_moe_ffn_on(moe_sess, wave.args_a).is_ok() {
                    n_rpc += 1;
                }
            }
            self.pf_moe_pack_range(
                pf,
                tid,
                view,
                wave,
                slot_idx,
                t_off,
                k,
                ku,
                wave.ta..wave.tiles.len(),
                wave.stage_a..wave.stage_list.len(),
                wave.window_stage_a..wave.window_stage_list.len(),
                wge,
                wue,
                wde,
            );
            if tid == 0 {
                unsafe {
                    self.pf_moe_write_wave_descs(
                        pf,
                        view,
                        wave,
                        slot_idx,
                        t_off,
                        ku,
                        wave.da..wave.descs.len(),
                        wave.d_off_b_rel as usize,
                    );
                }
            }
            ctx.barrier();
            if tid == 0 {
                if pf.npu_moe_pack_err[slot_idx].load(Acquire) {
                    if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                        wb.invalidate();
                    }
                } else if n_rpc > 0 {
                    if let Some(args_b) = wave.args_b {
                        if npu.launch_moe_ffn_on(moe_sess, args_b).is_ok() {
                            n_rpc += 1;
                        }
                    }
                }
            }
        } else {
            self.pf_moe_pack_range(
                pf,
                tid,
                view,
                wave,
                slot_idx,
                t_off,
                k,
                ku,
                0..wave.tiles.len(),
                0..wave.stage_list.len(),
                0..wave.window_stage_list.len(),
                wge,
                wue,
                wde,
            );
            if tid == 0 {
                unsafe {
                    self.pf_moe_write_wave_descs(
                        pf,
                        view,
                        wave,
                        slot_idx,
                        t_off,
                        ku,
                        0..wave.da,
                        0,
                    );
                    if wave.args_b.is_some() {
                        self.pf_moe_write_wave_descs(
                            pf,
                            view,
                            wave,
                            slot_idx,
                            t_off,
                            ku,
                            wave.da..wave.descs.len(),
                            wave.d_off_b_rel as usize,
                        );
                    }
                }
            }
            ctx.barrier();
            if tid == 0 {
                if pf.npu_moe_pack_err[slot_idx].load(Acquire) {
                    if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                        wb.invalidate();
                    }
                } else if stage_only {
                    // No completion owed yet. The caller submits both banks
                    // after the second pack, or falls back for both on fault.
                    debug_assert!(!join_previous && !split_ab);
                    staged = true;
                } else if join_previous {
                    // Bank A was already submitted. Join only if the worker
                    // has not taken it yet, otherwise queue B independently.
                    n_rpc = npu.launch_next_bank(moe_sess, wave.args_a);
                } else {
                    n_rpc = npu.launch_staged_wave(moe_sess, wave).pending;
                }
            }
        }
        if let (Some(tr), Some(p0)) = (pf_tracer_mut(pf, tid), pack_t0) {
            let dur = tr.now_us() - p0;
            tr.record_span(
                "moe_pack_cold_copy",
                "cpu",
                PF_TRACE_LANE_CPU,
                l,
                p0,
                dur,
                Some(format!(
                    "\"tiles\":{},\"cold_stage\":{},\"win_stage\":{},\"win_hits\":{},\"gather\":{}",
                    wave.tiles.len(),
                    wave.stage_list.len(),
                    wave.window_stage_list.len(),
                    wave.window_hits,
                    wave.gather_rows
                )),
            );
        }
        if staged {
            return WaveLaunch::new(0, 0);
        }
        let separate = split_ab || !npu.moe_pass_enabled(moe_sess);
        WaveLaunch::new(n_rpc, 1 + usize::from(separate && wave.args_b.is_some()))
    }

    /// Await pending completions for `wave`, unpack its Y tiles directly into weighted residual
    /// `pf.x` (zero `pf.dn` DRAM traffic!), and fall back to CPU strictly for `wave`'s assigned
    /// experts (+ shexp if fused) on any fault.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_moe_finish_wave(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        npu: &crate::npu_prefill::Prefill,
        view: crate::npu_prefill::MoeStagingView,
        wave: &crate::npu_prefill::MoeBatchPlan,
        slot_idx: usize,
        t_off: usize,
        n_sub: usize,
        de: usize,
        ne: usize,
        launch: WaveLaunch,
        is_last_wave: bool,
    ) {
        let _ = self.pf_moe_finish_wave_impl(
            ctx,
            pf,
            ts,
            l,
            npu,
            view,
            wave,
            slot_idx,
            t_off,
            n_sub,
            de,
            ne,
            launch,
            is_last_wave,
            None,
            None,
        );
    }

    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_moe_finish_wave_impl(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        npu: &crate::npu_prefill::Prefill,
        view: crate::npu_prefill::MoeStagingView,
        wave: &crate::npu_prefill::MoeBatchPlan,
        slot_idx: usize,
        t_off: usize,
        n_sub: usize,
        de: usize,
        ne: usize,
        launch: WaveLaunch,
        is_last_wave: bool,
        next_qkv_l: Option<usize>,
        next_moe_wave: Option<(usize, &crate::npu_prefill::MoeBatchPlan)>,
    ) -> (bool, WaveLaunch) {
        let tid = ctx.tid;
        let ku = self.plan.desc.n_expert_used;
        let ycol = wave.args_a.flags & oxn::MOE_F_YCOL != 0;
        let shexp_y_off = if wave.has_shexp {
            wave.entries.first().and_then(|&(is_sh, _, _, re, yoff)| {
                is_sh.then_some((yoff, if ycol { re } else { 0 }))
            })
        } else {
            None
        };
        let mut sub_next_qkv = false;
        let mut next_moe_launch = WaveLaunch::default();
        if tid == 0 {
            pf.npu_moe_unpack_err[slot_idx].store(false, Relaxed);
            let mut ok = launch.complete;
            let wait_start = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
            let mut sum_cycles = 0u64;
            let mut sum_dsp_us = 0u64;
            let mut sum_wall_us = 0.0f64;
            let mut sum_deq = 0u64;
            let mut sum_hmx = 0u64;
            let mut sum_wait = 0u64;
            for _ in 0..launch.pending {
                match npu.wait_moe_ffn() {
                    Ok(st) => {
                        sum_cycles += st.pcycles;
                        sum_dsp_us += st.dsp_us as u64;
                        sum_wall_us += st.wall_s * 1e6;
                        sum_deq += st.deq_pcycles;
                        sum_hmx += st.hmx_pcycles;
                        sum_wait += st.wait_pcycles;
                    }
                    Err(_) => {
                        ok = false;
                    }
                }
            }
            let wait_us = wait_start
                .and_then(|start| pf_tracer_mut(pf, tid).map(|tr| tr.now_us() - start))
                .unwrap_or_default();
            if !ok {
                if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                    wb.invalidate();
                }
            } else {
                // Immediately kick off pre-packed `qkv_uA(next_l)` OR pre-packed `uB` Wave 0
                // on HMX BEFORE CPU unpacks this final wave!
                if let Some(next_l) = next_qkv_l.filter(|_| is_last_wave && !npu.is_failed()) {
                    let dsp0 = npu.dsp_us_total();
                    let ok_next = unsafe { npu.submit_active_dense(0) };
                    if ok_next {
                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                            tr.mark_hmx_dense_submit(next_l, "qkv_uA", dsp0);
                        }
                    }
                    sub_next_qkv = ok_next;
                } else if let Some((sess, w0)) =
                    next_moe_wave.filter(|_| is_last_wave && !npu.is_failed())
                {
                    if !pf.npu_moe_pack_err[1].load(Acquire) {
                        next_moe_launch = npu.launch_staged_wave(sess, w0);
                    }
                }
                // Populate per-expert `y_off_rel` lookup for token-centric fused unpack (`O(ne)`).
                unsafe {
                    let wave_yoff = pf.npu_moe_wave_yoff[slot_idx].s(0..ne);
                    wave_yoff.fill((u32::MAX, 0));
                    for &(is_sh, e, _np, re, y_off_rel) in &wave.entries {
                        if !is_sh {
                            wave_yoff[e as usize] = (y_off_rel, if ycol { re } else { 0 });
                        }
                    }
                }
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    let end_us = tr.now_us();
                    let dur = sum_wall_us.max(sum_dsp_us as f64);
                    let start_us = (end_us - dur).max(0.0);
                    let rpc_gap_us = (sum_wall_us - sum_dsp_us as f64).max(0.0);
                    tr.record_span(
                        if slot_idx == 0 {
                            "moe_wave_uA"
                        } else {
                            "moe_wave_uB"
                        },
                        "hmx",
                        PF_TRACE_LANE_HMX,
                        l,
                        start_us,
                        dur,
                        Some(format!(
                            "\"dsp_us\":{sum_dsp_us},\"rpc_gap_us\":{rpc_gap_us:.1},\"experts\":{},\"zc\":{},\"win_hits\":{},\"pcycles\":{sum_cycles},\"host_wait_us\":{wait_us:.1},\"deq_pcycles\":{sum_deq},\"hmx_pcycles\":{sum_hmx},\"wait_pcycles\":{sum_wait}",
                            wave.entries.len(),
                            wave.zc_experts,
                            wave.window_hits
                        )),
                    );
                }
            }
            pf.npu_moe_ok[slot_idx].store(ok, Release);
        }
        ctx.barrier();
        let unp_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
        let x_inited = pf.npu_moe_x_inited[slot_idx].load(Acquire);
        // Gate scratch is dead after CPU SwiGLU. Save only touched rows there
        // right before mutating `pf.x[t]` inside `pf_moe_unpack_fused_range`
        // (skipping untouched tokens with zero `pf.x` read and zero `pf.g` write).
        // A fault rolls back only saved touched rows before CPU fallback.
        let rollback = x_inited && ku.saturating_mul(self.plan.desc.ff_exp) >= de;
        let owned = split(n_sub, tid, pf.nth);
        ts.moe_rollback_end = owned.start;
        let launched = pf.npu_moe_ok[slot_idx].load(Acquire);
        if launched {
            if !rollback && x_inited {
                let r_tile_bytes = (de / 32) * 2048;
                let y_end_u16 = wave.entries.last().map_or(0, |&(_, _, _, r_e, y_off_rel)| {
                    (y_off_rel as usize + r_e * r_tile_bytes) / 2
                });
                const CHUNK_U16: usize = 32768;
                let n_chunks = y_end_u16.div_ceil(CHUNK_U16);
                for ci in share(pf, ts, n_chunks, 1, tid) {
                    let lo = ci * CHUNK_U16;
                    let len = (y_end_u16 - lo).min(CHUNK_U16);
                    // SAFETY: `[lo..lo+len)` lies inside `view.y_ptr` for this wave's output.
                    let fin = unsafe {
                        crate::npu_prefill::check_moe_y_u16_finite(
                            (view.y_ptr as *const u16).add(lo),
                            len,
                        )
                    };
                    if !fin {
                        pf.npu_moe_unpack_err[slot_idx].store(true, Release);
                        break;
                    }
                }
                ctx.barrier();
            }
            // Checked unpack already accumulates the half exponent masks.
            if rollback || !x_inited || !pf.npu_moe_unpack_err[slot_idx].load(Acquire) {
                self.pf_moe_unpack_fused_range(
                    pf,
                    ts,
                    l,
                    view,
                    shexp_y_off,
                    slot_idx,
                    t_off,
                    n_sub,
                    de,
                    ne,
                    ku,
                    x_inited,
                    is_last_wave,
                    rollback,
                    tid,
                );
            }
        }
        ctx.barrier();
        if let (Some(tr), Some(u0)) = (pf_tracer_mut(pf, tid), unp_t0) {
            let dur = tr.now_us() - u0;
            tr.record_span(
                "moe_gather_unpack",
                "cpu",
                PF_TRACE_LANE_CPU,
                l,
                u0,
                dur,
                Some(format!("\"tiles\":{}", wave.tiles.len())),
            );
        }
        if pf.npu_moe_ok[slot_idx].load(Acquire) && !pf.npu_moe_unpack_err[slot_idx].load(Acquire) {
            if tid == 0 {
                if wave.args_a.gate_kind == oxn::MOE_KIND_W4A8 && !wave.routed_experts.is_empty() {
                    self.w4a8_coverage[l].store(true, Relaxed);
                }
                npu.record_moe_experts(wave.entries.len() as u64, wave.zc_experts);
                unsafe {
                    let hmx_exp = pf.npu_moe_hmx_exp[slot_idx].s(0..ne);
                    for &e in &wave.routed_experts {
                        hmx_exp[e as usize] = 1;
                    }
                }
                if wave.has_shexp {
                    pf.npu_moe_shexp_acc[slot_idx].store(true, Release);
                }
                pf.npu_moe_x_inited[slot_idx].store(true, Release);
                if is_last_wave {
                    pf.npu_moe_finalized[slot_idx].store(true, Release);
                }
            }
            ctx.barrier();
        } else {
            sched::forbid_fallback("HMX expert wave retry");
            // Count once per failed wave, including non-finite output that
            // passes RPC status checks. Planned CPU experts are independent.
            if tid == 0 {
                npu.record_moe_cpu_retry();
            }
            if launched && rollback {
                // SAFETY: restore only rows whose `pf.g[t]` snapshot was written in this wave.
                for tl in owned.start..ts.moe_rollback_end {
                    let t = t_off + tl;
                    // SAFETY: this token owns one complete row of routing IDs.
                    let ids = unsafe { pf.ids.s(t * ku..(t + 1) * ku) };
                    let tok_skipped = ids[0] < 0 || (ids[0] as usize) >= ne;
                    let mut saved = is_last_wave || shexp_y_off.is_some();
                    if !saved && !tok_skipped {
                        unsafe {
                            let wave_yoff = pf.npu_moe_wave_yoff[slot_idx].s(0..ne);
                            for &e_raw in &ids[..ku] {
                                if e_raw >= 0
                                    && (e_raw as usize) < ne
                                    && wave_yoff[e_raw as usize].0 != u32::MAX
                                {
                                    saved = true;
                                    break;
                                }
                            }
                        }
                    }
                    if saved {
                        unsafe {
                            pf.x.s(t * de..(t + 1) * de)
                                .copy_from_slice(pf.g.s(t * de..(t + 1) * de));
                        }
                    }
                }
                ctx.barrier();
            }
            let off_sb = if slot_idx == 0 { &pf.off } else { &pf.off_b };
            let fb: Vec<(u32, u32)> = wave
                .routed_experts
                .iter()
                .map(|&e| {
                    let cnt = unsafe {
                        let off = off_sb.s(0..ne + 1);
                        off[e as usize + 1] - off[e as usize]
                    };
                    (cnt, e)
                })
                .collect();
            self.pf_moe_run_cpu_subset(ctx, pf, ts, l, slot_idx, &fb);
            ctx.barrier();
            if wave.has_shexp {
                self.pf_moe_run_cpu_shexp_range(ctx, pf, ts, l, t_off, n_sub);
                ctx.barrier();
            }
        }
        (sub_next_qkv, next_moe_launch)
    }

    /// Run CPU routed MoE (gate/up -> SwiGLU + quant -> down) ONLY for the specified `experts`
    /// subset using routing table `slot_idx` (`0` or `1`).
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_moe_run_cpu_subset(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        slot_idx: usize,
        experts: &[(u32, u32)],
    ) {
        if experts.is_empty() {
            return;
        }
        let d = &self.plan.desc;
        let lt = self.plan.layers[l].moe();
        let (de, ku, ffe) = (d.n_embd, d.n_expert_used, d.ff_exp);
        let wge = *self.ws.get(lt.gate_exps);
        let wue = *self.ws.get(lt.up_exps);
        let wde = *self.ws.get(lt.down_exps);
        let rat = wge.qtype().act();
        let dat = wde.qtype().act();
        let rb = rat.bytes(de);
        let hrb = dat.bytes(ffe);
        let (off_sb, order_sb, units_sb, n_units_arr) = if slot_idx == 0 {
            (&pf.off, &pf.order, &pf.units, &pf.n_units)
        } else {
            (&pf.off_b, &pf.order_b, &pf.units_b, &pf.n_units_b)
        };
        if ctx.tid == 0 {
            // SAFETY: tid == 0 builds units before barrier.
            unsafe {
                let units = units_sb.s(0..units_sb.len);
                let mut nu = 0usize;
                for &(cnt, e) in experts {
                    let chunk = if cnt >= 4 { TAIL_CU } else { ffe };
                    for c0 in (0..ffe).step_by(chunk) {
                        units[nu] = (e, c0 as u32, (c0 + chunk).min(ffe) as u32);
                        nu += 1;
                    }
                }
                n_units_arr[0].store(nu, Relaxed);
                let mut nd = 0usize;
                let down = if experts.len() < 8 { TAIL_CU } else { DOWN_CU };
                for c0 in (0..de).step_by(down) {
                    for &(_, e) in experts {
                        units[nu + nd] = (e, c0 as u32, (c0 + down).min(de) as u32);
                        nd += 1;
                    }
                }
                n_units_arr[1].store(nd, Relaxed);
            }
        }
        ctx.barrier();
        let nu = n_units_arr[0].load(Relaxed);
        let ctr_gu = step_ctr(pf, ts);
        loop {
            let u = ctr_gu.fetch_add(1, Relaxed);
            if u >= nu {
                break;
            }
            let (e, c0, c1) = unsafe { *units_sb.p(u) };
            self.mmid_unit_slot(
                pf,
                ts,
                slot_idx,
                &[(&wge, pf.g.p(0)), (&wue, pf.u.p(0))],
                e as usize,
                c0 as usize,
                c1 as usize,
                pf.actr.p(0),
                rb,
                ffe,
                ku,
                false,
                false,
            );
        }
        ctx.barrier();
        // SwiGLU + quant ONLY on routed rows belonging to `experts`!
        let ctr_sw = step_ctr(pf, ts);
        loop {
            let ei = ctr_sw.fetch_add(1, Relaxed);
            if ei >= experts.len() {
                break;
            }
            let e = experts[ei].1 as usize;
            unsafe {
                let off = off_sb.s(0..off_sb.len);
                let list = order_sb.s(off[e] as usize..off[e + 1] as usize);
                let h = &mut ts.kq[..ffe];
                for &s in list.iter() {
                    let si = s as usize;
                    ops::swiglu(
                        pf.g.s(si * ffe..(si + 1) * ffe),
                        pf.u.s(si * ffe..(si + 1) * ffe),
                        h,
                    );
                    quantize_row_raw(dat, h.as_ptr(), pf.hq.p(si * hrb), ffe);
                }
            }
        }
        ctx.barrier();
        let nd = n_units_arr[1].load(Relaxed);
        let ctr_dn = step_ctr(pf, ts);
        loop {
            let u = ctr_dn.fetch_add(1, Relaxed);
            if u >= nd {
                break;
            }
            let (e, c0, c1) = unsafe { *units_sb.p(nu + u) };
            self.mmid_unit_slot(
                pf,
                ts,
                slot_idx,
                &[(&wde, pf.dn.p(0))],
                e as usize,
                c0 as usize,
                c1 as usize,
                pf.hq.p(0),
                hrb,
                de + DN_PAD,
                1,
                u == 0,
                true,
            );
        }
        // Finish all readers before a subsequent fallback can rebuild the unit table.
        ctx.barrier();
    }

    /// Run CPU shared expert on token range `[t_off..t_off+n_sub)` -> `pf.sdn[t_off..t_off+n_sub]`.
    #[cfg(feature = "npu-prefill")]
    fn pf_moe_run_cpu_shexp_range(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        t_off: usize,
        n_sub: usize,
    ) {
        let d = &self.plan.desc;
        let lt = self.plan.layers[l].moe();
        let (de, ffs, tid) = (d.n_embd, d.ff_shexp, ctx.tid);
        if ffs == 0 {
            // The combination kernel consumes a shared contribution on every
            // row, including when the routed waves fall back to CPU.
            for i in split(n_sub, tid, pf.nth) {
                let start = (t_off + i) * de;
                // SAFETY: disjoint rows, published at the caller's barrier.
                unsafe {
                    pf.sdn.s(start..start + de).fill(0.);
                }
            }
            return;
        }
        let ats = self.acts_of(&[lt.gate_shexp, lt.up_shexp]);
        for &at in &ats {
            let buf = self.act_buf(pf, at);
            self.pf_quant_mat_range(pf, ts, at, pf.xn.p(0), buf.p(0), t_off, n_sub, de, tid);
        }
        ctx.barrier();
        let op_g = self.dense_cpu_at(
            pf,
            lt.gate_shexp,
            t_off,
            pf.xn.p(0),
            None,
            pf.shg.p(0),
            ffs,
            std::ptr::null(),
        );
        let op_u = self.dense_cpu_at(
            pf,
            lt.up_shexp,
            t_off,
            pf.xn.p(0),
            None,
            pf.shu.p(0),
            ffs,
            std::ptr::null(),
        );
        self.pf_dense(pf, ts, &[op_g, op_u], n_sub);
        ctx.barrier();
        let wds = *self.ws.get(lt.down_shexp);
        let sh_at = if wds.is_f32() {
            None
        } else {
            Some(wds.qtype().act())
        };
        let full = n_sub - n_sub % 4;
        for g in share(pf, ts, n_sub.div_ceil(4), 1, tid) {
            let (a, b) = (4 * g, (4 * g + 4).min(n_sub));
            unsafe {
                for tl in a..b {
                    let t = t_off + tl;
                    ops::swiglu(
                        pf.shg.s(t * ffs..(t + 1) * ffs),
                        pf.shu.s(t * ffs..(t + 1) * ffs),
                        pf.shh.s(t * ffs..(t + 1) * ffs),
                    );
                }
                if let Some(at) = sh_at {
                    let rb = at.bytes(ffs);
                    if b - a == 4 && b <= full {
                        quantize_mat4_raw(
                            at,
                            pf.shh.p((t_off + a) * ffs),
                            pf.sh_act.p((t_off + a) * rb),
                            ffs,
                        );
                    } else {
                        for tl in a..b {
                            quantize_row_raw(
                                at,
                                pf.shh.p((t_off + tl) * ffs),
                                pf.sh_act.p((t_off + tl) * rb),
                                ffs,
                            );
                        }
                    }
                }
            }
        }
        ctx.barrier();
        let op_d = self.dense_cpu_at(
            pf,
            lt.down_shexp,
            t_off,
            pf.shh.p(0),
            sh_at.map(|_| pf.sh_act.p(0) as *const u8),
            pf.sdn.p(0),
            de,
            std::ptr::null(),
        );
        self.pf_dense(pf, ts, &[op_d], n_sub);
    }

    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_moe_sum_residual_range(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        slot_idx: usize,
        t_off: usize,
        n_sub: usize,
        tid: usize,
    ) {
        if pf.npu_moe_finalized[slot_idx].load(Acquire) {
            return;
        }
        let d = &self.plan.desc;
        let lt = self.plan.layers[l].moe();
        let (de, ne, ku) = (d.n_embd, d.n_expert, d.n_expert_used);
        let ds = de + DN_PAD;
        let x_inited = pf.npu_moe_x_inited[slot_idx].load(Acquire);
        let shexp_acc = pf.npu_moe_shexp_acc[slot_idx].load(Acquire);
        for tl in share(pf, ts, n_sub, 4, tid) {
            let t = t_off + tl;
            // SAFETY: row `t` of `x` is owned by this thread; `dn`/`sdn`/`x1`/`ids`/`hmx_exp` read-only.
            unsafe {
                let w = pf.w.s(t * ku..(t + 1) * ku);
                let sg = *pf.sg.p(t);
                let x1 = pf.x1.s(t * de..(t + 1) * de);
                let sdn = pf.sdn.s(t * de..(t + 1) * de);
                let dn = pf.dn.s(t * ku * ds..(t + 1) * ku * ds);
                let x = pf.x.s(t * de..(t + 1) * de);
                let ids = pf.ids.s(t * ku..(t + 1) * ku);
                let active_k = ids
                    .iter()
                    .take_while(|&&e| e >= 0 && (e as usize) < ne)
                    .count();
                if x_inited {
                    if active_k > 0 {
                        let hmx_exp = pf.npu_moe_hmx_exp[slot_idx].s(0..ne);
                        for j in 0..active_k {
                            if hmx_exp[ids[j] as usize] == 0 {
                                let wj = w[j];
                                let dnj = &dn[j * ds..j * ds + de];
                                kernels_sys::glue::weighted(dnj, x, wj, false);
                            }
                        }
                    }
                    if !shexp_acc {
                        if lt.shexp_gate.is_some() {
                            kernels_sys::glue::weighted(sdn, x, sg, false);
                        } else {
                            for c in 0..de {
                                x[c] += sdn[c];
                            }
                        }
                    }
                    for c in 0..de {
                        x[c] += x1[c];
                    }
                } else if active_k == 0 {
                    for c in 0..de {
                        let s = if lt.shexp_gate.is_some() {
                            sdn[c] * sg
                        } else {
                            sdn[c]
                        };
                        x[c] = s + x1[c];
                    }
                } else {
                    for c in 0..de {
                        let mut m = dn[c] * w[0];
                        for j in 1..active_k {
                            m += dn[j * ds + c] * w[j];
                        }
                        let s = if lt.shexp_gate.is_some() {
                            sdn[c] * sg
                        } else {
                            sdn[c]
                        };
                        x[c] = m + s + x1[c];
                    }
                }
            }
        }
    }

    #[cfg(feature = "npu-prefill")]
    pub(super) fn copy_verify_scratch<'scratch>(
        &self,
        arena: &'scratch mut Option<Box<Pf>>,
        nth: usize,
        n: usize,
    ) -> &'scratch Pf {
        if arena.as_ref().is_none_or(|pf| pf.nth != nth || pf.ub < n) {
            // The verify graph uses this arena only for MoE. One context
            // position suffices and prefill can reclaim this slot on demand.
            *arena = None;
            *arena = Some(Box::new(Pf::new(
                &self.plan.desc,
                MAX_LANES,
                nth,
                1,
                self.plan.head_chunk,
                0,
                self.kv,
                false,
                false,
                false,
            )));
        }
        let pf = arena.as_deref_mut().unwrap();
        assert!(pf.prepare_copy_verify(nth, n));
        pf
    }

    #[cfg(feature = "npu-prefill")]
    pub(super) fn resident_copy_moe(&self, ctx: &mut Ctx, pf: &Pf, l: usize, n: usize) {
        let de = self.plan.desc.n_embd;
        let lanes = split(n, ctx.tid, pf.nth);
        // SAFETY: the mixer barrier published x1. Each worker owns
        // disjoint lanes and its PfThread under the prefill arena lock.
        let ts = unsafe {
            for ln in lanes.clone() {
                pf.x1
                    .s(ln * de..(ln + 1) * de)
                    .copy_from_slice(self.scratch.x1.at(ln, 0..de));
            }
            &mut *pf.th[ctx.tid].get()
        };
        ctx.barrier();
        if let Some(meta) = self.npu_prefill.as_ref().unwrap().moe_layer_meta(l) {
            self.pf_moe_npu_single(ctx, pf, ts, l, n, meta, true);
        } else {
            self.pf_moe(ctx, pf, ts, l, Rows { r0: 0, n });
        }
        // SAFETY: the final prefill barrier published all residuals.
        // Lane offset is zero and workers write disjoint x2 and tap rows.
        for ln in lanes {
            unsafe {
                let x = pf.x.s(ln * de..(ln + 1) * de);
                self.scratch.x2.at(ln, 0..de).copy_from_slice(x);
                if let Some(slot) = self.hidden_tap.slot(l) {
                    self.hidden_tap.write_lane_rows(ln, slot, 0, x);
                }
            }
        }
        ctx.barrier();
    }

    /// Stage 2: 2-batch pipelined concurrent CPU + HMX MoE (`OXN_OP_MOE_FFN`) with zero-copy
    /// `rpcmem` hot tier and slot-0 shared-expert fusion (single-batch mode).
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_moe_npu_single(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        n: usize,
        mut meta: crate::npu_prefill::MoeLayerMeta,
        verify: bool,
    ) {
        let d = &self.plan.desc;
        let layer = &self.plan.layers[l];
        let lt = layer.moe();
        let (tid, nth) = (ctx.tid, pf.nth);
        let (de, ne, ku, ffe) = (d.n_embd, d.n_expert, d.n_expert_used, d.ff_exp);
        let wge = *self.ws.get(lt.gate_exps);
        let wue = *self.ws.get(lt.up_exps);
        let wde = *self.ws.get(lt.down_exps);
        let rat = wge.qtype().act();
        let npu = self.npu_prefill.as_ref().unwrap();
        let Some(staging) = npu.moe_staging_for_layer(l) else {
            return;
        };
        let banks = [staging.half_view(0), staging.half_view(1)];
        let use_multi_wave = n >= 512;
        if verify {
            meta.shexp_in_slot0 = false;
        }

        // [1] post-attention norm + routed activations (skip dense shexp Q8_K quant if slot 0!)
        self.pf_norm_act_sub(
            pf,
            ts,
            &pf.x1,
            0,
            0,
            n,
            layer.post_norm,
            &self.acts_of(&[lt.router]),
            0,
            Some(rat),
            tid,
        );
        self.bar(ctx, pf, PH_MOE_NORM_QUANT);

        // [2] router logits (CPU F32)
        let router_op = self.dense_cpu_at(
            pf,
            lt.router,
            0,
            pf.xn.p(0),
            None,
            pf.router.p(0),
            ne,
            std::ptr::null(),
        );
        self.pf_dense(pf, ts, &[router_op], n);
        self.bar(ctx, pf, PH_MOE_ROUTER_SHARED);

        // [3] per-token routing (honor fixed-K copy pruning ONLY on verify, never prompt prefill)
        self.pf_moe_route_range_with_prune(pf, ts, l, 0, n, tid, verify && self.pruned_copy());
        self.bar(ctx, pf, PH_MOE_ROUTE_SWIGLU);

        const MAX_MOE_WAVES: usize = 24;

        // [3b] thread 0: build routing table, dynamically promote hot experts, plan 1..=24 wave MoE
        if tid == 0 {
            pf.npu_moe_pack_err[0].store(false, Relaxed);
            pf.npu_moe_unpack_err[0].store(false, Relaxed);
            pf.npu_moe_ok[0].store(false, Relaxed);
            let active_ex = self.pf_moe_build_order(pf, l, 0, n, 0, ku, ne);
            // SAFETY: tid == 0 and no in-flight HMX call reads layer `l`.
            unsafe {
                if let Some(hc) = npu.hot_cache_mut(l) {
                    hc.update_and_promote(&active_ex, wge, wue, wde, npu.w4a8_host_bank());
                }
            }
            let hot_ref = unsafe { npu.hot_cache_ref(l) };
            let win_ref = unsafe {
                let mut w = npu.layer_window_mut(l);
                if let Some(wb) = w.as_deref_mut() {
                    wb.prepare_layer(l);
                }
                w
            };
            let ctx_pos = self.pos.load(Relaxed) + n;
            let full_v = [staging.full_view()];
            let (views, max_waves): (&[crate::npu_prefill::MoeStagingView], usize) =
                if use_multi_wave {
                    (&banks, MAX_MOE_WAVES)
                } else {
                    (&full_v, 1)
                };
            let gather_x = npu.moe_gather_x_for(n, de, ffe, meta, staging.x.slot, 0, staging.x.len);
            let plan = crate::npu_prefill::plan_moe_waves_with_window(
                n,
                de,
                ffe,
                &active_ex,
                meta,
                views,
                hot_ref,
                win_ref,
                npu.moe_slab_supported(),
                gather_x,
                nth,
                ctx_pos,
                false,
                max_waves,
            );
            // SAFETY: only tid == 0 writes `npu_moe_plans[0]` before barrier.
            unsafe { *pf.npu_moe_plans[0].get() = plan };
        }
        self.bar(ctx, pf, PH_MOE_UNITS_BUILD);

        // SAFETY: read-only until after layer finishes.
        let plan_opt = unsafe { &*pf.npu_moe_plans[0].get() };
        let shared_x_ok = if let Some(plan) = plan_opt.as_ref() {
            if plan.waves[0].gather_rows {
                let ok =
                    self.pf_moe_pack_shared_x(ctx, pf, l, staging.x.ptr as *mut u16, 0, 0, n, de);
                if !ok && tid == 0 {
                    npu.latch_fault("npu prefill: nonfinite/fp16-range MoE input".into());
                    if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                        wb.invalidate();
                    }
                }
                ok
            } else {
                true
            }
        } else {
            false
        };
        let Some(plan) = plan_opt.as_ref().filter(|_| shared_x_ok) else {
            // Fallback to full CPU MoE if no experts selected.
            let active_ex: Vec<(u32, u32)> = unsafe {
                let off = pf.off.s(0..ne + 1);
                (0..ne)
                    .filter(|&e| off[e + 1] > off[e])
                    .map(|e| (off[e + 1] - off[e], e as u32))
                    .collect()
            };
            self.pf_moe_run_cpu_subset(ctx, pf, ts, l, 0, &active_ex);
            ctx.barrier();
            self.pf_moe_run_cpu_shexp_range(ctx, pf, ts, l, 0, n);
            ctx.barrier();
            self.pf_moe_sum_residual_range(pf, ts, l, 0, 0, n, tid);
            self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
            return;
        };

        // [4..6] Ping-pong waves across the 2 staging banks (or single full_view for n < 512):
        let wave_view = |w: usize| {
            if use_multi_wave {
                banks[w % 2]
            } else {
                staging.full_view()
            }
        };
        let n_waves = plan.waves.len();
        let mut wave_rpcs = [WaveLaunch::default(); MAX_MOE_WAVES];
        for (w, wave) in plan.waves.iter().enumerate() {
            if w >= 2 {
                // Reclaim bank `w % 2` from wave `w - 2` before writing wave `w` into it.
                let prev_w = w - 2;
                self.pf_moe_finish_wave(
                    ctx,
                    pf,
                    ts,
                    l,
                    npu,
                    wave_view(prev_w),
                    &plan.waves[prev_w],
                    0,
                    0,
                    n,
                    de,
                    ne,
                    wave_rpcs[prev_w],
                    false,
                );
            }
            // Only the second single-table wave in a local pair can
            // join a successful predecessor. Only T0 consumes this flag.
            let join_previous = ctx.tid == 0
                && w % 2 == 1
                && wave_rpcs[w - 1].complete
                && plan.waves[w].args_b.is_none()
                && npu.moe_pass_enabled(npu.moe_session_for_layer(l));
            wave_rpcs[w] = self.pf_moe_pack_and_launch_wave(
                ctx,
                pf,
                l,
                npu,
                wave_view(w),
                wave,
                0,
                0,
                de,
                ku,
                wge,
                wue,
                wde,
                w == 0 && !verify,
                join_previous,
                false,
            );
            // One pass after launching the first one or two banks.
            if w == 1 || n_waves == 1 {
                self.pf_moe_run_cpu_subset(ctx, pf, ts, l, 0, &plan.cpu_experts);
            }
        }
        if !plan.has_shexp {
            ctx.barrier();
            self.pf_moe_run_cpu_shexp_range(ctx, pf, ts, l, 0, n);
        }

        // Wait & unpack the remaining in-flight wave(s) in FIFO order.
        let first_unfin = n_waves.saturating_sub(2);
        for w in first_unfin..n_waves {
            self.pf_moe_finish_wave(
                ctx,
                pf,
                ts,
                l,
                npu,
                wave_view(w),
                &plan.waves[w],
                0,
                0,
                n,
                de,
                ne,
                wave_rpcs[w],
                w + 1 == n_waves,
            );
        }

        // [7] weighted sum + shared expert + residual (no-op when final wave fused residual!)
        self.pf_moe_sum_residual_range(pf, ts, l, 0, 0, n, tid);
        self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
    }

    /// Wave 9 (W9-2): Cross-layer helper — compute layer `l_target`'s `uA` (`[0..n_a)`) `attn_norm`,
    /// pack `act[0]` for HMX `uA Q(+gate/+K+V)`, and (if `!use_batch_qkv`) compute CPU `uA K,V`.
    /// Called concurrently while HMX executes layer `l_target - 1`'s `uB attn_output` on `act[1]`.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_dual_prep_ua_qkv_pack(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        npu: &crate::npu_prefill::Prefill,
        l_target: usize,
        n: usize,
        n_a: usize,
    ) {
        let d = &self.plan.desc;
        let lt = &self.plan.layers[l_target];
        let Mixer::Attention { q, gate, k, v, .. } = lt.mixer else {
            return;
        };
        let (tid, nth) = (ctx.tid, pf.nth);
        let n_b = n - n_a;
        let (hd, nkv) = (d.head_dim, d.n_head_kv);
        let kvw = nkv * hd;
        let wq_ptr = self.ws.get(q).ptr;
        let wk_ptr = self.ws.get(k).ptr;
        let wv_ptr = self.ws.get(v).ptr;
        let wg_ptr = gate.map(|g| self.ws.get(g).ptr);
        let use_batch_qkv = gate.is_none()
            && npu.batch_qkv_chunk_n(wq_ptr, wk_ptr, wv_ptr, n_a) == n_a
            && npu.batch_qkv_chunk_n(wq_ptr, wk_ptr, wv_ptr, n_b) == n_b;
        let ats_kv = if let Some(g) = gate {
            self.acts_of(&[q, g, k, v])
        } else if use_batch_qkv {
            Vec::new()
        } else {
            self.acts_of(&[q, k, v])
        };
        self.pf_norm_act_sub(
            pf,
            ts,
            &pf.x,
            0,
            0,
            n_a,
            lt.attn_norm,
            &ats_kv,
            0,
            None,
            tid,
        );
        if tid == 0 {
            if let Some(wg) = wg_ptr {
                unsafe { npu.fused_begin_pack(wq_ptr, wg, 0, n_a) };
            } else if use_batch_qkv {
                unsafe { npu.batch_qkv_begin_pack(wq_ptr, wk_ptr, wv_ptr, 0, n_a) };
            } else {
                unsafe { npu.dense_begin_pack(wq_ptr, 0, n_a) };
            }
        }
        ctx.barrier();
        unsafe { npu.pack_active_slice(0, pf.xn.p(0), tid, nth) };
        if !use_batch_qkv {
            let op_ka = self.dense_cpu_at(
                pf,
                k,
                0,
                pf.xn.p(0),
                None,
                pf.kr.p(0),
                kvw,
                std::ptr::null(),
            );
            let op_va = self.dense_cpu_at(
                pf,
                v,
                0,
                pf.xn.p(0),
                None,
                pf.vr.p(0),
                kvw,
                std::ptr::null(),
            );
            self.pf_dense(pf, ts, &[op_ka, op_va], n_a);
        }
    }

    /// Wave 9 (W9-2): Cross-layer helper — await & unpack HMX `uA Q(+gate/+K+V)` for `l_target`
    /// with full CPU fallback on fault.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_dual_unpack_ua_qkv(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        npu: &crate::npu_prefill::Prefill,
        l_target: usize,
        n: usize,
        n_a: usize,
        sub_a_qg: bool,
    ) {
        let d = &self.plan.desc;
        let lt = &self.plan.layers[l_target];
        let Mixer::Attention { q, gate, k, v, .. } = lt.mixer else {
            return;
        };
        let (tid, nth) = (ctx.tid, pf.nth);
        let n_b = n - n_a;
        let (de, hd, nh, nkv) = (d.n_embd, d.head_dim, d.n_head, d.n_head_kv);
        let (att_w, kvw) = (nh * hd, nkv * hd);
        let wq_ptr = self.ws.get(q).ptr;
        let wk_ptr = self.ws.get(k).ptr;
        let wv_ptr = self.ws.get(v).ptr;
        let use_batch_qkv = gate.is_none()
            && npu.batch_qkv_chunk_n(wq_ptr, wk_ptr, wv_ptr, n_a) == n_a
            && npu.batch_qkv_chunk_n(wq_ptr, wk_ptr, wv_ptr, n_b) == n_b;
        if tid == 0 {
            if sub_a_qg {
                unsafe { npu.wait_dense_begin_unpack() };
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    tr.mark_hmx_dense_wait(npu.dsp_us_total());
                }
            } else {
                unsafe { npu.clear_unpack_slot() };
            }
        }
        ctx.barrier();
        if gate.is_some() {
            unsafe { npu.unpack_active_fused(pf.qkv.p(0), pf.qkv.p(pf.ub * att_w), tid, nth) };
        } else if use_batch_qkv {
            unsafe {
                npu.unpack_active_batch3(
                    pf.qkv.p(0),
                    att_w,
                    pf.kr.p(0),
                    kvw,
                    pf.vr.p(0),
                    kvw,
                    tid,
                    nth,
                );
            }
        } else {
            unsafe { npu.unpack_active_single(pf.qkv.p(0), att_w, std::ptr::null(), tid, nth) };
        }
        ctx.barrier();
        if !unsafe { npu.finish_unpack_dense(tid) } {
            if let Some(g) = gate {
                let fb_q = self.dense_cpu_at(
                    pf,
                    q,
                    0,
                    pf.xn.p(0),
                    None,
                    pf.qkv.p(0),
                    att_w,
                    std::ptr::null(),
                );
                let fb_g = self.dense_cpu_at(
                    pf,
                    g,
                    0,
                    pf.xn.p(0),
                    None,
                    pf.qkv.p(pf.ub * att_w),
                    att_w,
                    std::ptr::null(),
                );
                self.pf_dense(pf, ts, &[fb_q, fb_g], n_a);
            } else if use_batch_qkv {
                let ats_fb = self.acts_of(&[q, k, v]);
                for &at in &ats_fb {
                    let buf = self.act_buf(pf, at);
                    self.pf_quant_mat_range(pf, ts, at, pf.xn.p(0), buf.p(0), 0, n_a, de, tid);
                }
                ctx.barrier();
                let fb_q = self.dense_cpu_at(
                    pf,
                    q,
                    0,
                    pf.xn.p(0),
                    None,
                    pf.qkv.p(0),
                    att_w,
                    std::ptr::null(),
                );
                let fb_k = self.dense_cpu_at(
                    pf,
                    k,
                    0,
                    pf.xn.p(0),
                    None,
                    pf.kr.p(0),
                    kvw,
                    std::ptr::null(),
                );
                let fb_v = self.dense_cpu_at(
                    pf,
                    v,
                    0,
                    pf.xn.p(0),
                    None,
                    pf.vr.p(0),
                    kvw,
                    std::ptr::null(),
                );
                self.pf_dense(pf, ts, &[fb_q, fb_k, fb_v], n_a);
            } else {
                let fb_q = self.dense_cpu_at(
                    pf,
                    q,
                    0,
                    pf.xn.p(0),
                    None,
                    pf.qkv.p(0),
                    att_w,
                    std::ptr::null(),
                );
                self.pf_dense(pf, ts, &[fb_q], n_a);
            }
            ctx.barrier();
        }
    }

    /// Wave 10: Resolve whether layer `l` in `pf_layer_dual` should execute:
    /// - `DualAttnPlan::NpuOnly` (Mode 1: 100% HMX `Attn(OUT_HMX_TILES) -> out_proj`),
    /// - `DualAttnPlan::NpuHybrid { q_gpu_a, q_gpu_b }` (Mode 2: 3-way `HMX || Adreno || CPU`),
    /// - `DualAttnPlan::Legacy` (Wave 4/9 Adreno + Oryon CPU, or CPU-only).
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_dual_resolve_attn_plan(
        &self,
        npu: &crate::npu_prefill::Prefill,
        l: usize,
        n: usize,
        n_a: usize,
        p0: usize,
        nth: usize,
        vk_dual: bool,
    ) -> DualAttnPlan {
        let d = &self.plan.desc;
        let lt = &self.plan.layers[l];
        let Mixer::Attention { gate, out, .. } = lt.mixer else {
            return DualAttnPlan::Legacy;
        };
        if gate.is_none() && d.has_attn_gate {
            return DualAttnPlan::Legacy;
        }
        let (hd, nh, nkv) = (d.head_dim, d.n_head, d.n_head_kv);
        let n_b = n - n_a;
        if !npu.attn_enabled()
            || !npu.attn_head_dim_ok(hd)
            || p0 + n > crate::npu_prefill::ATTN_MAX_KV
            || n_a < 32
            || n_b < 32
            || !matches!(self.kv, KvType::F16 | KvType::KV8)
        {
            return DualAttnPlan::Legacy;
        }
        let wout_ptr = self.ws.get(out).ptr;
        let gated = gate.is_some();
        let use_kv_q8 = self.npu_attn_kv_q8(npu);
        let kv_stride_tok = p0 + n;
        let only_fits = npu
            .attn_staging_for(
                wout_ptr,
                0,
                n_a,
                kv_stride_tok,
                nh,
                nkv,
                hd,
                gated,
                use_kv_q8,
            )
            .is_some()
            && npu
                .attn_staging_for(
                    wout_ptr,
                    1,
                    n_b,
                    kv_stride_tok,
                    nh,
                    nkv,
                    hd,
                    gated,
                    use_kv_q8,
                )
                .is_some();

        let is_dense_ffn = matches!(lt.ffn, Ffn::Dense(_));
        let attn_v2 = npu.supports_attn_v2();
        let mode = npu.attn_mode();
        // Reserve HMX for projection/FFN and keep attention on Vulkan
        // plus the Oryon tail. Explicit backend choices take precedence.
        if self.hetero_prefill && vk_dual && mode == crate::npu_prefill::NpuAttnMode::Auto {
            return DualAttnPlan::Legacy;
        }
        let want_hybrid = match mode {
            crate::npu_prefill::NpuAttnMode::Off => return DualAttnPlan::Legacy,
            crate::npu_prefill::NpuAttnMode::Only => false,
            crate::npu_prefill::NpuAttnMode::Hybrid => vk_dual,
            crate::npu_prefill::NpuAttnMode::Auto => {
                // Avoid splitting long GQA-16 prefixes across three devices on
                // X Plus. Preserve explicit hybrid and the X Elite split.
                let hmx_only = only_fits
                    && ((npu.minicpm5_w4a8 && (1024..=4096).contains(&(p0 + n)))
                        || (p0 + n > 4096
                            && nh / nkv == 16
                            && d.arch == "minicpm5_moe"
                            && sched::calibrated_x_plus()));
                if !vk_dual || hmx_only {
                    false
                } else if dual_attn_auto_prefers_legacy_gpu(
                    is_adreno_x1_85_host(nth),
                    is_dense_ffn,
                    nh / nkv,
                    attn_v2,
                    npu.w8a8_active(),
                    p0 + n,
                ) {
                    return DualAttnPlan::Legacy;
                } else {
                    // 2-SP Adreno X1-45 (X Plus) MoE, >4K context on 6-SP X1-85, or long-context
                    // Dense FFN: 3-way `Adreno || Oryon || HMX` Hybrid overlaps GPU with HMX FFN!
                    true
                }
            }
        };

        if want_hybrid {
            let (q_gpu_a, q_gpu_b, q_cpu_b, ua_use_cpu_tail) = dual_npu_hybrid_splits(
                n_a,
                n_b,
                p0,
                is_adreno_x1_85_host(nth),
                is_dense_ffn,
                nh / nkv,
                attn_v2,
                npu.attn_hybrid_gpu_permille(),
                npu.attn_hybrid_ua_gpu_permille(),
                npu.attn_hybrid_cpu_permille(),
            );
            let hmx_start_b = q_gpu_b + q_cpu_b;
            if q_gpu_a == 0 && hmx_start_b == 0 {
                return if only_fits {
                    DualAttnPlan::NpuOnly
                } else {
                    DualAttnPlan::Legacy
                };
            }
            if (q_gpu_a == n_a || ua_use_cpu_tail) && hmx_start_b >= n_b {
                return DualAttnPlan::Legacy;
            }
            let kv_ok = npu
                .attn_kv_only_staging_for(wout_ptr, kv_stride_tok, nh, nkv, hd, use_kv_q8)
                .is_some();
            let a_ok = if !ua_use_cpu_tail && q_gpu_a < n_a {
                let n_hmx_a = n_a - q_gpu_a;
                npu.attn_staging_for(
                    wout_ptr,
                    0,
                    n_hmx_a,
                    kv_stride_tok,
                    nh,
                    nkv,
                    hd,
                    gated,
                    use_kv_q8,
                )
                .is_some()
            } else {
                true
            };
            let b_ok = if hmx_start_b < n_b {
                let n_hmx_b = n_b - hmx_start_b;
                npu.attn_staging_for(
                    wout_ptr,
                    1,
                    n_hmx_b,
                    kv_stride_tok,
                    nh,
                    nkv,
                    hd,
                    gated,
                    use_kv_q8,
                )
                .is_some()
            } else {
                true
            };
            if kv_ok && a_ok && b_ok {
                return DualAttnPlan::NpuHybrid {
                    q_gpu_a,
                    q_gpu_b,
                    q_cpu_b,
                    ua_use_cpu_tail,
                };
            }
        }

        if only_fits {
            DualAttnPlan::NpuOnly
        } else {
            DualAttnPlan::Legacy
        }
    }

    /// Wave 9 (W9-2) + v0.5.13 Track 1B + Wave 10: Run `uA att_prep` for `l_target` (skipping
    /// `q16`/`q8` for GPU/NPU-owned rows, and in Wave 10 `NpuHybrid` staging `attn_kv[0..p0+n_a)`
    /// + optional `Q/(Gate)[q_gpu_a..n_a)` in the SAME NEON RoPE pass!) and async-launch Adreno
    ///   `slot 0` (`0..nkv`, `[0..q_gpu_a)`).
    ///   Returns `(q_gpu_a, ua_prepared, ua_npu_staged, ua_use_cpu_tail)` — identical across all worker threads.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_dual_launch_ua_vk_slot0(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        l_target: usize,
        n: usize,
        n_a: usize,
        p0: usize,
        force_vk_dual_cpu: bool,
    ) -> (usize, bool, bool, bool) {
        let d = &self.plan.desc;
        let (tid, nth) = (ctx.tid, pf.nth);
        let (hd, nh, nkv) = (d.head_dim, d.n_head, d.n_head_kv);
        let att_w = nh * hd;
        let n_ctx = self.n_ctx;
        let is_q8 = matches!(self.kv, KvType::KV8);
        let scale = 1.0 / (hd as f32).sqrt();
        let ai = self.att_index[l_target];
        let kv_len = nkv * n_ctx * hd;
        let rb = kv8::row_bytes(hd);
        let kv_gen = self.kv_gen.load(Acquire);
        let is_dense_target = matches!(self.plan.layers[l_target].ffn, Ffn::Dense(_));
        let vk_mode = crate::vk_attn::VkAttnMode::from_env();
        let vk_allow_auto = !d.has_qk_norm && self.pf_attn == pfattn::PfAttn::Auto;
        let vk_dual_target = force_vk_dual_cpu
            || (matches!(self.kv, KvType::F16 | KvType::KV8)
                && vk_mode.should_try(p0 + n, hd, nh / nkv, vk_allow_auto));
        let npu_plan_target = self
            .npu_prefill
            .as_ref()
            .map(|npu| {
                self.pf_dual_resolve_attn_plan(npu, l_target, n, n_a, p0, nth, vk_dual_target)
            })
            .unwrap_or(DualAttnPlan::Legacy);
        let (q_gpu_a, npu_stage_a, ua_use_cpu_tail) = match npu_plan_target {
            DualAttnPlan::NpuHybrid {
                q_gpu_a,
                ua_use_cpu_tail,
                ..
            } => {
                let npu = self.npu_prefill.as_ref().unwrap();
                let Mixer::Attention { gate, out, .. } = self.plan.layers[l_target].mixer else {
                    unreachable!()
                };
                let wout_ptr = self.ws.get(out).ptr;
                let gated = gate.is_some();
                let use_kv_q8 = self.npu_attn_kv_q8(npu);
                let gate_base = if gated {
                    pf.qkv.p(pf.ub * att_w)
                } else {
                    std::ptr::null()
                };
                let st_opt = if !ua_use_cpu_tail && q_gpu_a < n_a {
                    npu.attn_staging_for(
                        wout_ptr,
                        0,
                        n_a - q_gpu_a,
                        p0 + n,
                        nh,
                        nkv,
                        hd,
                        gated,
                        use_kv_q8,
                    )
                    .map(|staging| NpuAttnPrepStage {
                        staging,
                        q_start_rel: q_gpu_a,
                        gate_base,
                    })
                } else {
                    npu.attn_kv_only_staging_for(wout_ptr, p0 + n, nh, nkv, hd, use_kv_q8)
                        .map(|staging| NpuAttnPrepStage {
                            staging,
                            q_start_rel: n_a,
                            gate_base,
                        })
                };
                (q_gpu_a, st_opt, ua_use_cpu_tail)
            }
            _ => (
                dual_ua_gpu_token_split(
                    n_a,
                    p0,
                    nth,
                    is_dense_target,
                    nh / nkv,
                    is_q8,
                    force_vk_dual_cpu,
                )
                .unwrap_or(n_a),
                None,
                false,
            ),
        };
        let ua_npu_staged = npu_stage_a.is_some();
        let use_vk_a = !force_vk_dual_cpu && q_gpu_a > 0;
        let cpu_q_range = if ua_npu_staged {
            if ua_use_cpu_tail {
                q_gpu_a..n_a
            } else {
                n_a..n_a
            }
        } else if use_vk_a {
            q_gpu_a..n_a
        } else {
            0..n_a
        };
        let gate_a = if d.has_attn_gate {
            Some(crate::vk_attn::VkGateInput::contiguous(
                pf.qkv.p(pf.ub * att_w),
                nh,
            ))
        } else {
            None
        };
        let prep_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
        self.pf_att_prep_range_impl(pf, ts, l_target, 0, n_a, p0, tid, cpu_q_range, npu_stage_a);
        if use_vk_a && tid == 0 {
            let zc_hints_a = Some(crate::vk_attn::VkMtZeroCopyHints {
                q_f32: pf.qf.p(0),
                k_f16: if !is_q8 {
                    self.kcache.ptr_at(ai * kv_len)
                } else {
                    std::ptr::null()
                },
                k_head_stride: n_ctx * hd,
                vt_f16: if !is_q8 {
                    self.vcache.ptr_at(self.vrow(ai, 0))
                } else {
                    std::ptr::null()
                },
                v_stride: self.v_stride,
                gate: gate_a,
                out_f32: pf.o.p(0),
                k8_base: if is_q8 {
                    self.kcache8.ptr_at(self.k8row(ai, 0, 0))
                } else {
                    std::ptr::null()
                },
                v8_base: if is_q8 {
                    self.vcache8.ptr_at(self.v8row(ai, 0, 0))
                } else {
                    std::ptr::null()
                },
                kv_gen,
            });
            unsafe {
                crate::vk_attn::mt_prepare(
                    0,
                    is_q8,
                    q_gpu_a,
                    nh,
                    nkv,
                    p0 + q_gpu_a,
                    p0 + n,
                    p0,
                    scale,
                    d.has_attn_gate,
                    false,
                    zc_hints_a,
                );
            }
        }
        ctx.barrier();
        if let (Some(tr), Some(p_t0)) = (pf_tracer_mut(pf, tid), prep_t0) {
            let dur = tr.now_us() - p_t0;
            tr.record_span(
                "att_prep_uA",
                "cpu",
                PF_TRACE_LANE_CPU,
                l_target,
                p_t0,
                dur,
                None,
            );
        }
        let ua_prepared = use_vk_a && crate::vk_attn::mt_slot_ok(0);
        if ua_prepared {
            let st_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
            unsafe {
                if !is_q8 {
                    crate::vk_attn::mt_stage_f16_vt(
                        0,
                        q_gpu_a,
                        nh,
                        nkv,
                        0,
                        p0 + q_gpu_a,
                        pf.qf.p(0),
                        self.kcache.ptr_at(ai * kv_len),
                        n_ctx * hd,
                        self.vcache.ptr_at(self.vrow(ai, 0)),
                        self.v_stride,
                        gate_a,
                        tid,
                        nth,
                    );
                } else {
                    crate::vk_attn::mt_stage_q8(
                        0,
                        q_gpu_a,
                        nh,
                        nkv,
                        0,
                        p0 + q_gpu_a,
                        pf.qf.p(0),
                        self.kcache8.ptr_at(self.k8row(ai, 0, 0)),
                        n_ctx * rb,
                        self.vcache8.ptr_at(self.v8row(ai, 0, 0)),
                        n_ctx * rb,
                        gate_a,
                        tid,
                        nth,
                    );
                }
            }
            ctx.barrier();
            if let (Some(tr), Some(s0)) = (pf_tracer_mut(pf, tid), st_t0) {
                let dur = tr.now_us() - s0;
                tr.record_span(
                    "vk_stage_uA",
                    "cpu",
                    PF_TRACE_LANE_CPU,
                    l_target,
                    s0,
                    dur,
                    Some(format!("\"q_gpu_a\":{q_gpu_a}")),
                );
            }
            if tid == 0 {
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    tr.mark_gpu_submit(0, l_target, "vk_attn_uA");
                }
                unsafe {
                    crate::vk_attn::mt_submit(0);
                }
            }
        }
        (q_gpu_a, ua_prepared, ua_npu_staged, ua_use_cpu_tail)
    }

    /// Run Oryon CPU attention tail `[q_gpu_a..n_a)` for DualPipe `uA` of `l_target` and record
    /// the `cpu_attn_uA_tail` span in `OXE_PF_TRACE`.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_dual_run_ua_cpu_tail(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        l_target: usize,
        q_gpu_a: usize,
        n_a: usize,
        p0: usize,
        fa2_a: bool,
        lub: usize,
        tid: usize,
    ) {
        let n_cpu_a = n_a - q_gpu_a;
        if n_cpu_a == 0 {
            return;
        }
        let n_ctx = self.n_ctx;
        let cpu_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
        self.pf_attention_tiled_range(
            pf,
            ts,
            l_target,
            q_gpu_a,
            n_cpu_a,
            p0 + q_gpu_a,
            tid,
            fa2_a,
            |t| padded_n_kv(p0 + (((q_gpu_a + t) / lub + 1) * lub).min(n_a) - 1, n_ctx),
        );
        if let (Some(tr), Some(c0)) = (pf_tracer_mut(pf, tid), cpu_t0) {
            let dur = tr.now_us() - c0;
            tr.record_span(
                "cpu_attn_uA_tail",
                "cpu",
                PF_TRACE_LANE_CPU,
                l_target,
                c0,
                dur,
                Some(format!("\"q_cpu_a\":{n_cpu_a}")),
            );
        }
    }

    /// DualPipe helper: await & unpack HMX `ffn_gate+up` (with CPU fallback) after it was
    /// already packed and submitted on `act_buf_id`.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_dual_dense_gate_up_finish(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        npu: &crate::npu_prefill::Prefill,
        f: &crate::plan::DenseFfn,
        t_off: usize,
        n_sub: usize,
        sub_gu: bool,
    ) {
        let d = &self.plan.desc;
        let (de, ff) = (d.n_embd, d.ff_dense);
        let (tid, nth) = (ctx.tid, pf.nth);
        if tid == 0 {
            if sub_gu {
                unsafe { npu.wait_dense_begin_unpack() };
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    tr.mark_hmx_dense_wait(npu.dsp_us_total());
                }
            } else {
                unsafe { npu.clear_unpack_slot() };
            }
        }
        ctx.barrier();
        unsafe {
            npu.unpack_active_fused(pf.shg.p(t_off * ff), pf.shu.p(t_off * ff), tid, nth);
        }
        ctx.barrier();
        if !unsafe { npu.finish_unpack_dense(tid) } {
            let ats = self.acts_of(&[f.gate, f.up]);
            for &at in &ats {
                let buf = self.act_buf(pf, at);
                self.pf_quant_mat_range(pf, ts, at, pf.xn.p(0), buf.p(0), t_off, n_sub, de, tid);
            }
            ctx.barrier();
            let fb_g = self.dense_cpu_at(
                pf,
                f.gate,
                t_off,
                pf.xn.p(0),
                None,
                pf.shg.p(0),
                ff,
                std::ptr::null(),
            );
            let fb_u = self.dense_cpu_at(
                pf,
                f.up,
                t_off,
                pf.xn.p(0),
                None,
                pf.shu.p(0),
                ff,
                std::ptr::null(),
            );
            self.pf_dense(pf, ts, &[fb_g, fb_u], n_sub);
            ctx.barrier();
        }
    }

    /// Route the next disjoint range while the last expert wave is in flight.
    /// Descriptor and gather storage remains owned by the previous range until drain.
    #[cfg(feature = "npu-prefill")]
    fn pf_route_tail(&self, ctx: &mut Ctx, pf: &Pf, ts: &mut PfThread, l: usize, range: Rows) {
        let Rows { r0: start, n: rows } = range;
        let layer = &self.plan.layers[l];
        let m = layer.moe();
        let tid = ctx.tid;
        let ne = self.plan.desc.n_expert;
        let rat = self.ws.get(m.gate_exps).qtype().act();
        self.pf_norm_act_sub(
            pf,
            ts,
            &pf.x1,
            start,
            start,
            rows,
            layer.post_norm,
            &self.acts_of(&[m.router]),
            0,
            Some(rat),
            tid,
        );
        ctx.barrier();
        let router_b = self.dense_cpu_at(
            pf,
            m.router,
            start,
            pf.xn.p(0),
            None,
            pf.router.p(0),
            ne,
            std::ptr::null(),
        );
        self.pf_dense(pf, ts, &[router_b], rows);
        ctx.barrier();
        self.pf_moe_route_range(pf, ts, l, start, rows, tid);
        ctx.barrier();
    }

    /// Wave 10 Mode 1 (`only`): 100% Hexagon v73 HMX FlashAttention-2 with zero-copy single-ioctl
    /// `BatchOp::Attn(ATTN_F_OUT_HMX_TILES) -> BatchOp::Gemm(out_proj)` for both `uA` and `uB`.
    /// Eliminates Adreno GPU contention AND `out_proj` host tile repacking while overlapping
    /// `att_prep_uA || qkv_uB`, `att_prep_uB || npu_attn_out_uA`, and `uA FFN prep || npu_attn_out_uB`!
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_layer_dual_npu_only(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        n: usize,
        n_a: usize,
        p0: usize,
        run_full_ffn: bool,
        last: bool,
        vk_dual: bool,
        cross: &mut CrossLayerDualState,
    ) {
        let ua_prepacked = cross.ua_npu_only_qkv_packed;
        let ua_presubmitted = cross.ua_npu_only_qkv_sub;
        cross.ua_npu_only_qkv_packed = false;
        cross.ua_npu_only_qkv_sub = false;
        let d = &self.plan.desc;
        let lt = &self.plan.layers[l];
        let Mixer::Attention {
            q, gate, k, v, out, ..
        } = lt.mixer
        else {
            unreachable!()
        };
        let (tid, nth) = (ctx.tid, pf.nth);
        let n_b = n - n_a;
        let (de, hd, nh, nkv) = (d.n_embd, d.head_dim, d.n_head, d.n_head_kv);
        let (att_w, kvw) = (nh * hd, nkv * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        let npu = self.npu_prefill.as_ref().unwrap();
        let wq_ptr = self.ws.get(q).ptr;
        let wk_ptr = self.ws.get(k).ptr;
        let wv_ptr = self.ws.get(v).ptr;
        let wg_ptr = gate.map(|g| self.ws.get(g).ptr);
        let wout = *self.ws.get(out);
        let gated = gate.is_some();
        let use_kv_q8 = self.npu_attn_kv_q8(npu);
        let gate_base = if gated {
            pf.qkv.p(pf.ub * att_w)
        } else {
            std::ptr::null()
        };
        let Some(st_a) =
            npu.attn_staging_for(wout.ptr, 0, n_a, p0 + n, nh, nkv, hd, gated, use_kv_q8)
        else {
            if ua_prepacked && ua_presubmitted && tid == 0 {
                unsafe { npu.wait_dense_begin_unpack() };
                let _ = unsafe { npu.finish_unpack_dense(0) };
            }
            if ua_prepacked {
                ctx.barrier();
            }
            self.pf_attention(ctx, pf, ts, l, n, p0);
            if run_full_ffn {
                self.pf_ffn(ctx, pf, ts, l, Rows { r0: 0, n });
            } else if last {
                self.pf_ffn(ctx, pf, ts, l, Rows { r0: n - 1, n: 1 });
            }
            return;
        };
        let Some(st_b) =
            npu.attn_staging_for(wout.ptr, 1, n_b, p0 + n, nh, nkv, hd, gated, use_kv_q8)
        else {
            if ua_prepacked && ua_presubmitted && tid == 0 {
                unsafe { npu.wait_dense_begin_unpack() };
                let _ = unsafe { npu.finish_unpack_dense(0) };
            }
            if ua_prepacked {
                ctx.barrier();
            }
            self.pf_attention(ctx, pf, ts, l, n, p0);
            if run_full_ffn {
                self.pf_ffn(ctx, pf, ts, l, Rows { r0: 0, n });
            } else if last {
                self.pf_ffn(ctx, pf, ts, l, Rows { r0: n - 1, n: 1 });
            }
            return;
        };
        let chain_out_a = npu.attn_out_proj_fits(wout.ptr, n_a, nh, hd);
        let chain_out_b = npu.attn_out_proj_fits(wout.ptr, n_b, nh, hd);
        let use_batch_qkv = gate.is_none()
            && npu.batch_qkv_chunk_n(wq_ptr, wk_ptr, wv_ptr, n_a) == n_a
            && npu.batch_qkv_chunk_n(wq_ptr, wk_ptr, wv_ptr, n_b) == n_b;
        let ats_kv = if let Some(g) = gate {
            self.acts_of(&[q, g, k, v])
        } else if use_batch_qkv {
            Vec::new()
        } else {
            self.acts_of(&[q, k, v])
        };
        let lub = pf.lub.load(Relaxed).max(1);
        let n_ctx = self.n_ctx;
        let fa2_a = pf.fa2 && padded_n_kv(p0 + n_a - 1, n_ctx) > pf.cap;
        let fa2_b = pf.fa2 && padded_n_kv(p0 + n - 1, n_ctx) > pf.cap;

        // ---- Step 0: uA attn_norm + pack & submit HMX uA QKV (`act[0]`) ----
        // Skipped when layer `l - 1`'s `uB` MoE waves already pre-packed `act[0]` (+ CPU uA K/V)
        // and launched `qkv_uA(l)` on HMX immediately upon `uB` last-wave completion!
        let sub_a_qg = if ua_prepacked {
            if ua_presubmitted {
                true
            } else if tid == 0 {
                let dsp0 = npu.dsp_us_total();
                let ok = unsafe { npu.submit_active_dense(0) };
                if ok {
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_hmx_dense_submit(l, "qkv_uA", dsp0);
                    }
                }
                ok
            } else {
                false
            }
        } else {
            self.pf_norm_act_sub(
                pf,
                ts,
                &pf.x,
                0,
                0,
                n_a,
                lt.attn_norm,
                &ats_kv,
                0,
                None,
                tid,
            );
            if tid == 0 {
                if let Some(wg) = wg_ptr {
                    unsafe { npu.fused_begin_pack(wq_ptr, wg, 0, n_a) };
                } else if use_batch_qkv {
                    unsafe { npu.batch_qkv_begin_pack(wq_ptr, wk_ptr, wv_ptr, 0, n_a) };
                } else {
                    unsafe { npu.dense_begin_pack(wq_ptr, 0, n_a) };
                }
            }
            ctx.barrier();
            unsafe { npu.pack_active_slice(0, pf.xn.p(0), tid, nth) };
            ctx.barrier();
            if tid == 0 {
                let dsp0 = npu.dsp_us_total();
                let ok = unsafe { npu.submit_active_dense(0) };
                if ok {
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_hmx_dense_submit(l, "qkv_uA", dsp0);
                    }
                }
                ok
            } else {
                false
            }
        };

        // ---- Overlap 1: HMX qkv_uA || CPU (uA K,V if !batch_qkv && !ua_prepacked) + uB attn_norm + pack qkv_uB (`act[1]`) ----
        if !use_batch_qkv && !ua_prepacked {
            let op_ka = self.dense_cpu_at(
                pf,
                k,
                0,
                pf.xn.p(0),
                None,
                pf.kr.p(0),
                kvw,
                std::ptr::null(),
            );
            let op_va = self.dense_cpu_at(
                pf,
                v,
                0,
                pf.xn.p(0),
                None,
                pf.vr.p(0),
                kvw,
                std::ptr::null(),
            );
            self.pf_dense(pf, ts, &[op_ka, op_va], n_a);
        }
        self.pf_norm_act_sub(
            pf,
            ts,
            &pf.x,
            n_a,
            n_a,
            n_b,
            lt.attn_norm,
            &ats_kv,
            0,
            None,
            tid,
        );
        if tid == 0 {
            if let Some(wg) = wg_ptr {
                unsafe { npu.fused_begin_pack(wq_ptr, wg, 1, n_b) };
            } else if use_batch_qkv {
                unsafe { npu.batch_qkv_begin_pack(wq_ptr, wk_ptr, wv_ptr, 1, n_b) };
            } else {
                unsafe { npu.dense_begin_pack(wq_ptr, 1, n_b) };
            }
        }
        ctx.barrier();
        unsafe { npu.pack_active_slice(1, pf.xn.p(n_a * de), tid, nth) };
        ctx.barrier();

        // Wait & unpack qkv_uA -> submit HMX qkv_uB (`act[1]`)
        self.pf_dual_unpack_ua_qkv(ctx, pf, ts, npu, l, n, n_a, sub_a_qg);
        let sub_b_qg = if tid == 0 {
            let dsp0 = npu.dsp_us_total();
            let ok = unsafe { npu.submit_active_dense(1) };
            if ok {
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    tr.mark_hmx_dense_submit(l, "qkv_uB", dsp0);
                }
            }
            ok
        } else {
            false
        };

        // ---- Overlap 2: HMX qkv_uB (`act[1]` -> `out`) || CPU uA att_prep (direct stage `act[0]` + `attn_kv`) + uB K,V ----
        let prep_a_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
        self.pf_att_prep_range_impl(
            pf,
            ts,
            l,
            0,
            n_a,
            p0,
            tid,
            n_a..n_a,
            Some(NpuAttnPrepStage {
                staging: st_a,
                q_start_rel: 0,
                gate_base,
            }),
        );
        if let (Some(tr), Some(p0_t)) = (pf_tracer_mut(pf, tid), prep_a_t0) {
            let dur = tr.now_us() - p0_t;
            tr.record_span("att_prep_uA", "cpu", PF_TRACE_LANE_CPU, l, p0_t, dur, None);
        }
        if !use_batch_qkv {
            let op_kb = self.dense_cpu_at(
                pf,
                k,
                n_a,
                pf.xn.p(0),
                None,
                pf.kr.p(0),
                kvw,
                std::ptr::null(),
            );
            let op_vb = self.dense_cpu_at(
                pf,
                v,
                n_a,
                pf.xn.p(0),
                None,
                pf.vr.p(0),
                kvw,
                std::ptr::null(),
            );
            self.pf_dense(pf, ts, &[op_kb, op_vb], n_b);
        }
        if tid == 0 {
            if sub_b_qg {
                unsafe { npu.wait_dense_begin_unpack() };
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    tr.mark_hmx_dense_wait(npu.dsp_us_total());
                }
            } else {
                unsafe { npu.clear_unpack_slot() };
            }
        }
        ctx.barrier(); // syncs `uA` K/V + `act[0]` staging AND `qkv_uB` wait!
        if gate.is_some() {
            unsafe {
                npu.unpack_active_fused(
                    pf.qkv.p(n_a * att_w),
                    pf.qkv.p((pf.ub + n_a) * att_w),
                    tid,
                    nth,
                );
            }
        } else if use_batch_qkv {
            unsafe {
                npu.unpack_active_batch3(
                    pf.qkv.p(n_a * att_w),
                    att_w,
                    pf.kr.p(n_a * kvw),
                    kvw,
                    pf.vr.p(n_a * kvw),
                    kvw,
                    tid,
                    nth,
                );
            }
        } else {
            unsafe {
                npu.unpack_active_single(pf.qkv.p(n_a * att_w), att_w, std::ptr::null(), tid, nth);
            }
        }
        ctx.barrier();
        if !unsafe { npu.finish_unpack_dense(tid) } {
            if let Some(g) = gate {
                let fb_q = self.dense_cpu_at(
                    pf,
                    q,
                    n_a,
                    pf.xn.p(0),
                    None,
                    pf.qkv.p(0),
                    att_w,
                    std::ptr::null(),
                );
                let fb_g = self.dense_cpu_at(
                    pf,
                    g,
                    n_a,
                    pf.xn.p(0),
                    None,
                    pf.qkv.p(pf.ub * att_w),
                    att_w,
                    std::ptr::null(),
                );
                self.pf_dense(pf, ts, &[fb_q, fb_g], n_b);
            } else if use_batch_qkv {
                let ats_fb = self.acts_of(&[q, k, v]);
                for &at in &ats_fb {
                    let buf = self.act_buf(pf, at);
                    self.pf_quant_mat_range(pf, ts, at, pf.xn.p(0), buf.p(0), n_a, n_b, de, tid);
                }
                ctx.barrier();
                let fb_q = self.dense_cpu_at(
                    pf,
                    q,
                    n_a,
                    pf.xn.p(0),
                    None,
                    pf.qkv.p(0),
                    att_w,
                    std::ptr::null(),
                );
                let fb_k = self.dense_cpu_at(
                    pf,
                    k,
                    n_a,
                    pf.xn.p(0),
                    None,
                    pf.kr.p(0),
                    kvw,
                    std::ptr::null(),
                );
                let fb_v = self.dense_cpu_at(
                    pf,
                    v,
                    n_a,
                    pf.xn.p(0),
                    None,
                    pf.vr.p(0),
                    kvw,
                    std::ptr::null(),
                );
                self.pf_dense(pf, ts, &[fb_q, fb_k, fb_v], n_b);
            } else {
                let fb_q = self.dense_cpu_at(
                    pf,
                    q,
                    n_a,
                    pf.xn.p(0),
                    None,
                    pf.qkv.p(0),
                    att_w,
                    std::ptr::null(),
                );
                self.pf_dense(pf, ts, &[fb_q], n_b);
            }
            ctx.barrier();
        }

        // ---- Overlap 3: HMX `uA Attn` (chained `-> out_proj` when `k == kc`, else standalone) || CPU `uB att_prep` ----
        let sub_a_attn = if tid == 0 {
            let dsp0 = npu.dsp_us_total();
            let ok = if chain_out_a {
                unsafe {
                    npu.submit_attn_and_out_proj(wout.ptr, st_a, p0 + n_a, p0, scale, true, gated)
                }
            } else {
                unsafe { npu.submit_attn(st_a, p0 + n_a, p0, scale, true, gated) }
            };
            if ok {
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    tr.mark_hmx_dense_submit(
                        l,
                        if chain_out_a {
                            "npu_attn_out_uA"
                        } else {
                            "npu_attn_uA"
                        },
                        dsp0,
                    );
                }
            }
            ok
        } else {
            false
        };
        let prep_b_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
        self.pf_att_prep_range_impl(
            pf,
            ts,
            l,
            n_a,
            n_b,
            p0 + n_a,
            tid,
            n_b..n_b,
            Some(NpuAttnPrepStage {
                staging: st_b,
                q_start_rel: 0,
                gate_base,
            }),
        );
        if let (Some(tr), Some(pb0)) = (pf_tracer_mut(pf, tid), prep_b_t0) {
            let dur = tr.now_us() - pb0;
            tr.record_span("att_prep_uB", "cpu", PF_TRACE_LANE_CPU, l, pb0, dur, None);
        }
        if tid == 0 {
            if sub_a_attn {
                unsafe { npu.wait_dense_begin_unpack() };
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    tr.mark_hmx_dense_wait(npu.dsp_us_total());
                }
            } else {
                unsafe { npu.clear_unpack_slot() };
            }
        }
        ctx.barrier(); // syncs `uB` staging (`act[1]` + `attn_kv[p0+n_a..p0+n)`) AND `uA Attn`!
        if chain_out_a {
            unsafe { npu.unpack_active_single(pf.x1.p(0), de, pf.x.p(0), tid, nth) };
            ctx.barrier();
            if !unsafe { npu.finish_unpack_dense(tid) } {
                self.pf_materialize_cpu_q_range(pf, ts, 0, n_a, tid);
                ctx.barrier();
                self.pf_attention_tiled_range(pf, ts, l, 0, n_a, p0, tid, fa2_a, |t| {
                    padded_n_kv(p0 + ((t / lub + 1) * lub).min(n_a) - 1, n_ctx)
                });
                ctx.barrier();
                if !wout.is_f32() {
                    let at = wout.qtype().act();
                    let buf = self.act_buf(pf, at);
                    self.pf_quant_mat_range(pf, ts, at, pf.o.p(0), buf.p(0), 0, n_a, att_w, tid);
                    ctx.barrier();
                }
                let fb = self.dense_cpu_at(pf, out, 0, pf.o.p(0), None, pf.x1.p(0), de, pf.x.p(0));
                self.pf_dense(pf, ts, &[fb], n_a);
                ctx.barrier();
            }
        } else {
            // Standalone `npu_attn_uA` -> unpack FP16 -> pack & run K-chunked `out_uA` on HMX!
            unsafe { npu.unpack_active_attn_f16(pf.o.p(0), tid, nth) };
            ctx.barrier();
            if !unsafe { npu.finish_unpack_dense(tid) } {
                self.pf_materialize_cpu_q_range(pf, ts, 0, n_a, tid);
                ctx.barrier();
                self.pf_attention_tiled_range(pf, ts, l, 0, n_a, p0, tid, fa2_a, |t| {
                    padded_n_kv(p0 + ((t / lub + 1) * lub).min(n_a) - 1, n_ctx)
                });
                ctx.barrier();
            }
            if tid == 0 {
                unsafe { npu.dense_begin_pack(wout.ptr, 0, n_a) };
            }
            ctx.barrier();
            unsafe { npu.pack_active_slice(0, pf.o.p(0), tid, nth) };
            ctx.barrier();
            let sub_a_out = if tid == 0 {
                let dsp0 = npu.dsp_us_total();
                let ok = unsafe { npu.submit_active_dense(0) };
                if ok {
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_hmx_dense_submit(l, "out_uA", dsp0);
                    }
                    unsafe { npu.wait_dense_begin_unpack() };
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_hmx_dense_wait(npu.dsp_us_total());
                    }
                } else {
                    unsafe { npu.clear_unpack_slot() };
                }
                ok
            } else {
                false
            };
            let _ = sub_a_out;
            ctx.barrier();
            unsafe { npu.unpack_active_single(pf.x1.p(0), de, pf.x.p(0), tid, nth) };
            ctx.barrier();
            if !unsafe { npu.finish_unpack_dense(tid) } {
                if !wout.is_f32() {
                    let at = wout.qtype().act();
                    let buf = self.act_buf(pf, at);
                    self.pf_quant_mat_range(pf, ts, at, pf.o.p(0), buf.p(0), 0, n_a, att_w, tid);
                    ctx.barrier();
                }
                let fb = self.dense_cpu_at(pf, out, 0, pf.o.p(0), None, pf.x1.p(0), de, pf.x.p(0));
                self.pf_dense(pf, ts, &[fb], n_a);
                ctx.barrier();
            }
        }

        // ---- Overlap 4: HMX `uB Attn` (chained `-> out_proj` when `k == kc`, else standalone) || CPU `uA FFN` prep! ----
        let sub_b_attn_out = if tid == 0 {
            let dsp0 = npu.dsp_us_total();
            let ok = if chain_out_b {
                unsafe {
                    npu.submit_attn_and_out_proj(
                        wout.ptr,
                        st_b,
                        p0 + n,
                        p0 + n_a,
                        scale,
                        true,
                        gated,
                    )
                }
            } else {
                unsafe { npu.submit_attn(st_b, p0 + n, p0 + n_a, scale, true, gated) }
            };
            if ok {
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    tr.mark_hmx_dense_submit(
                        l,
                        if chain_out_b {
                            "npu_attn_out_uB"
                        } else {
                            "npu_attn_uB"
                        },
                        dsp0,
                    );
                }
            }
            ok
        } else {
            false
        };

        let finish_b_attn_out = |ctx: &mut Ctx, ts: &mut PfThread, sub_ok: bool| {
            if tid == 0 {
                if sub_ok {
                    unsafe { npu.wait_dense_begin_unpack() };
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_hmx_dense_wait(npu.dsp_us_total());
                    }
                } else {
                    unsafe { npu.clear_unpack_slot() };
                }
            }
            ctx.barrier();
            if chain_out_b {
                unsafe {
                    npu.unpack_active_single(pf.x1.p(n_a * de), de, pf.x.p(n_a * de), tid, nth);
                }
                ctx.barrier();
                if !unsafe { npu.finish_unpack_dense(tid) } {
                    self.pf_materialize_cpu_q_range(pf, ts, n_a, n_b, tid);
                    ctx.barrier();
                    self.pf_attention_tiled_range(pf, ts, l, n_a, n_b, p0 + n_a, tid, fa2_b, |t| {
                        padded_n_kv(p0 + n_a + ((t / lub + 1) * lub).min(n_b) - 1, n_ctx)
                    });
                    ctx.barrier();
                    if !wout.is_f32() {
                        let at = wout.qtype().act();
                        let buf = self.act_buf(pf, at);
                        self.pf_quant_mat_range(
                            pf,
                            ts,
                            at,
                            pf.o.p(0),
                            buf.p(0),
                            n_a,
                            n_b,
                            att_w,
                            tid,
                        );
                        ctx.barrier();
                    }
                    let fb =
                        self.dense_cpu_at(pf, out, n_a, pf.o.p(0), None, pf.x1.p(0), de, pf.x.p(0));
                    self.pf_dense(pf, ts, &[fb], n_b);
                    ctx.barrier();
                }
            } else {
                unsafe { npu.unpack_active_attn_f16(pf.o.p(n_a * att_w), tid, nth) };
                ctx.barrier();
                if !unsafe { npu.finish_unpack_dense(tid) } {
                    self.pf_materialize_cpu_q_range(pf, ts, n_a, n_b, tid);
                    ctx.barrier();
                    self.pf_attention_tiled_range(pf, ts, l, n_a, n_b, p0 + n_a, tid, fa2_b, |t| {
                        padded_n_kv(p0 + n_a + ((t / lub + 1) * lub).min(n_b) - 1, n_ctx)
                    });
                    ctx.barrier();
                }
                if tid == 0 {
                    unsafe { npu.dense_begin_pack(wout.ptr, 1, n_b) };
                }
                ctx.barrier();
                unsafe { npu.pack_active_slice(1, pf.o.p(n_a * att_w), tid, nth) };
                ctx.barrier();
                if tid == 0 {
                    let dsp0 = npu.dsp_us_total();
                    let ok = unsafe { npu.submit_active_dense(1) };
                    if ok {
                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                            tr.mark_hmx_dense_submit(l, "out_uB", dsp0);
                        }
                        unsafe { npu.wait_dense_begin_unpack() };
                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                            tr.mark_hmx_dense_wait(npu.dsp_us_total());
                        }
                    } else {
                        unsafe { npu.clear_unpack_slot() };
                    }
                }
                ctx.barrier();
                unsafe {
                    npu.unpack_active_single(pf.x1.p(n_a * de), de, pf.x.p(n_a * de), tid, nth);
                }
                ctx.barrier();
                if !unsafe { npu.finish_unpack_dense(tid) } {
                    if !wout.is_f32() {
                        let at = wout.qtype().act();
                        let buf = self.act_buf(pf, at);
                        self.pf_quant_mat_range(
                            pf,
                            ts,
                            at,
                            pf.o.p(0),
                            buf.p(0),
                            n_a,
                            n_b,
                            att_w,
                            tid,
                        );
                        ctx.barrier();
                    }
                    let fb =
                        self.dense_cpu_at(pf, out, n_a, pf.o.p(0), None, pf.x1.p(0), de, pf.x.p(0));
                    self.pf_dense(pf, ts, &[fb], n_b);
                    ctx.barrier();
                }
            }
        };

        if !run_full_ffn {
            finish_b_attn_out(ctx, ts, sub_b_attn_out);
            if last {
                self.pf_ffn(ctx, pf, ts, l, Rows { r0: n - 1, n: 1 });
            }
            return;
        }

        match &lt.ffn {
            Ffn::Dense(f) => {
                let ff = d.ff_dense;
                let wfg_ptr = self.ws.get(f.gate).ptr;
                let wfu_ptr = self.ws.get(f.up).ptr;
                let wfd = *self.ws.get(f.down);
                // Build balanced HMX `swiglu_down` sub-chunks across `uA` (`0..n_a`) and `uB`
                // (`n_a..n`). At `n_a = n_b = 2048` on MiniCPM5 Layer 0 (`ff = 8192`), single
                // 2048-row `swiglu_down` exceeds `32 MiB` staging (previously falling back to CPU
                // `gate+up` for ~118 ms!), whereas two balanced 1024-row chunks per half fit
                // cleanly in 20 MiB and run fully fused on HMX in ~20 ms!
                let swiglu_cap = npu.swiglu_down_chunk_n(wfg_ptr, wfu_ptr, wfd.ptr, n_a.max(n_b));
                let mut swiglu_chunks = [(0usize, 0usize); 16];
                let mut n_sw_chunks = 0usize;
                let mut swiglu_plan_ok = swiglu_cap >= npu.min_rows();
                if swiglu_plan_ok {
                    for &(base, total) in &[(0usize, n_a), (n_a, n_b)] {
                        let k = total.div_ceil(swiglu_cap);
                        if n_sw_chunks + k > swiglu_chunks.len() {
                            swiglu_plan_ok = false;
                            break;
                        }
                        let step = if k <= 1 {
                            total
                        } else {
                            ((total.div_ceil(k) + 31) & !31).min(swiglu_cap)
                        };
                        let mut off = 0usize;
                        while off < total {
                            let len = (total - off).min(step);
                            if len < npu.min_rows() || n_sw_chunks >= swiglu_chunks.len() {
                                swiglu_plan_ok = false;
                                break;
                            }
                            swiglu_chunks[n_sw_chunks] = (base + off, len);
                            n_sw_chunks += 1;
                            off += len;
                        }
                        if !swiglu_plan_ok {
                            break;
                        }
                    }
                }
                if swiglu_plan_ok && n_sw_chunks > 0 {
                    // CONCURRENT with HMX `npu_attn_out_uB`: pack chunk 0 (`uA`) into `act[0]`!
                    let (c0_off, c0_len) = swiglu_chunks[0];
                    self.pf_norm_act_sub(
                        pf,
                        ts,
                        &pf.x1,
                        c0_off,
                        c0_off,
                        c0_len,
                        lt.post_norm,
                        &[],
                        0,
                        None,
                        tid,
                    );
                    if tid == 0 {
                        unsafe {
                            npu.swiglu_down_begin_pack(wfg_ptr, wfu_ptr, wfd.ptr, 0, c0_len);
                        }
                    }
                    ctx.barrier();
                    unsafe { npu.pack_active_slice(0, pf.xn.p(c0_off * de), tid, nth) };
                    // Finish `npu_attn_out_uB` (barrier syncs `act[0]` too!)
                    finish_b_attn_out(ctx, ts, sub_b_attn_out);
                    // Ping-pong all `swiglu_down` sub-chunks across `act[0]` / `act[1]`!
                    let mut sub_prev = if tid == 0 {
                        let dsp0 = npu.dsp_us_total();
                        let ok = unsafe { npu.submit_active_dense(0) };
                        if ok {
                            if let Some(tr) = pf_tracer_mut(pf, tid) {
                                tr.mark_hmx_dense_submit(l, "ffn_swiglu_uA", dsp0);
                            }
                        }
                        ok
                    } else {
                        false
                    };
                    for ci in 1..n_sw_chunks {
                        let (off, len) = swiglu_chunks[ci];
                        let bank = ci % 2;
                        self.pf_norm_act_sub(
                            pf,
                            ts,
                            &pf.x1,
                            off,
                            off,
                            len,
                            lt.post_norm,
                            &[],
                            0,
                            None,
                            tid,
                        );
                        if tid == 0 {
                            unsafe {
                                npu.swiglu_down_begin_pack(wfg_ptr, wfu_ptr, wfd.ptr, bank, len);
                            }
                        }
                        ctx.barrier();
                        unsafe { npu.pack_active_slice(bank, pf.xn.p(off * de), tid, nth) };
                        let (p_off, p_len) = swiglu_chunks[ci - 1];
                        self.pf_dual_dense_swiglu_down_finish(
                            ctx, pf, ts, npu, f, p_off, p_len, sub_prev,
                        );
                        sub_prev = if tid == 0 {
                            let dsp0 = npu.dsp_us_total();
                            let ok = unsafe { npu.submit_active_dense(bank) };
                            if ok {
                                if let Some(tr) = pf_tracer_mut(pf, tid) {
                                    tr.mark_hmx_dense_submit(
                                        l,
                                        if off < n_a {
                                            "ffn_swiglu_uA"
                                        } else {
                                            "ffn_swiglu_uB"
                                        },
                                        dsp0,
                                    );
                                }
                            }
                            ok
                        } else {
                            false
                        };
                    }
                    let (l_off, l_len) = swiglu_chunks[n_sw_chunks - 1];
                    self.pf_dual_dense_swiglu_down_finish(
                        ctx, pf, ts, npu, f, l_off, l_len, sub_prev,
                    );
                } else {
                    // Unfused Dense FFN fallback: overlap `uA gate+up` pack with `npu_attn_out_uB`.
                    self.pf_norm_act_sub(
                        pf,
                        ts,
                        &pf.x1,
                        0,
                        0,
                        n_a,
                        lt.post_norm,
                        &[],
                        0,
                        None,
                        tid,
                    );
                    if tid == 0 {
                        unsafe { npu.fused_begin_pack(wfg_ptr, wfu_ptr, 0, n_a) };
                    }
                    ctx.barrier();
                    unsafe { npu.pack_active_slice(0, pf.xn.p(0), tid, nth) };
                    finish_b_attn_out(ctx, ts, sub_b_attn_out);
                    let sub_a_gu = if tid == 0 {
                        let dsp0 = npu.dsp_us_total();
                        let ok = unsafe { npu.submit_active_dense(0) };
                        if ok {
                            if let Some(tr) = pf_tracer_mut(pf, tid) {
                                tr.mark_hmx_dense_submit(l, "ffn_gu_uA", dsp0);
                            }
                        }
                        ok
                    } else {
                        false
                    };
                    self.pf_norm_act_sub(
                        pf,
                        ts,
                        &pf.x1,
                        n_a,
                        n_a,
                        n_b,
                        lt.post_norm,
                        &[],
                        0,
                        None,
                        tid,
                    );
                    if tid == 0 {
                        unsafe { npu.fused_begin_pack(wfg_ptr, wfu_ptr, 1, n_b) };
                    }
                    ctx.barrier();
                    unsafe { npu.pack_active_slice(1, pf.xn.p(n_a * de), tid, nth) };
                    self.pf_dual_dense_gate_up_finish(ctx, pf, ts, npu, f, 0, n_a, sub_a_gu);
                    let sub_b_gu = if tid == 0 {
                        let dsp0 = npu.dsp_us_total();
                        let ok = unsafe { npu.submit_active_dense(1) };
                        if ok {
                            if let Some(tr) = pf_tracer_mut(pf, tid) {
                                tr.mark_hmx_dense_submit(l, "ffn_gu_uB", dsp0);
                            }
                        }
                        ok
                    } else {
                        false
                    };
                    for t in share(pf, ts, n_a, 4, tid) {
                        unsafe {
                            ops::swiglu(
                                pf.shg.s(t * ff..(t + 1) * ff),
                                pf.shu.s(t * ff..(t + 1) * ff),
                                pf.shh.s(t * ff..(t + 1) * ff),
                            );
                        }
                    }
                    if tid == 0 {
                        unsafe { npu.dense_begin_pack(wfd.ptr, 0, n_a) };
                    }
                    ctx.barrier();
                    unsafe { npu.pack_active_slice(0, pf.shh.p(0), tid, nth) };
                    self.pf_dual_dense_gate_up_finish(ctx, pf, ts, npu, f, n_a, n_b, sub_b_gu);
                    let sub_a_dn = if tid == 0 {
                        let dsp0 = npu.dsp_us_total();
                        let ok = unsafe { npu.submit_active_dense(0) };
                        if ok {
                            if let Some(tr) = pf_tracer_mut(pf, tid) {
                                tr.mark_hmx_dense_submit(l, "ffn_dn_uA", dsp0);
                            }
                        }
                        ok
                    } else {
                        false
                    };
                    for tl in share(pf, ts, n_b, 4, tid) {
                        let t = n_a + tl;
                        unsafe {
                            ops::swiglu(
                                pf.shg.s(t * ff..(t + 1) * ff),
                                pf.shu.s(t * ff..(t + 1) * ff),
                                pf.shh.s(t * ff..(t + 1) * ff),
                            );
                        }
                    }
                    if tid == 0 {
                        unsafe { npu.dense_begin_pack(wfd.ptr, 1, n_b) };
                    }
                    ctx.barrier();
                    unsafe { npu.pack_active_slice(1, pf.shh.p(n_a * ff), tid, nth) };
                    self.pf_dual_dense_down_finish(ctx, pf, ts, npu, f, 0, n_a, sub_a_dn);
                    let sub_b_dn = if tid == 0 {
                        let dsp0 = npu.dsp_us_total();
                        let ok = unsafe { npu.submit_active_dense(1) };
                        if ok {
                            if let Some(tr) = pf_tracer_mut(pf, tid) {
                                tr.mark_hmx_dense_submit(l, "ffn_dn_uB", dsp0);
                            }
                        }
                        ok
                    } else {
                        false
                    };
                    self.pf_dual_dense_down_finish(ctx, pf, ts, npu, f, n_a, n_b, sub_b_dn);
                }
            }
            Ffn::Moe(m) => {
                // Keep the two attention banks, then give MoE the entire staging
                // area once the second output projection has released its bank.
                if npu.unsplit_moe && n == 1024 {
                    finish_b_attn_out(ctx, ts, sub_b_attn_out);
                    self.pf_moe(ctx, pf, ts, l, Rows { r0: 0, n });
                    return;
                }
                let (ne, ku, ffe) = (d.n_expert, d.n_expert_used, d.ff_exp);
                let wge = *self.ws.get(m.gate_exps);
                let wue = *self.ws.get(m.up_exps);
                let wde = *self.ws.get(m.down_exps);
                let rat = wge.qtype().act();
                let (Some(meta), Some(staging)) =
                    (npu.moe_layer_meta(l), npu.moe_staging_for_layer(l))
                else {
                    finish_b_attn_out(ctx, ts, sub_b_attn_out);
                    self.pf_moe(ctx, pf, ts, l, Rows { r0: 0, n });
                    return;
                };
                const MAX_MOE_WAVES: usize = 24;
                let banks = [staging.half_view(0), staging.half_view(1)];
                let ctx_pos = p0 + n;
                let dual_gather_ok = npu
                    .moe_gather_x_for(
                        n_a.max(n_b),
                        de,
                        ffe,
                        meta,
                        banks[0].x_slot,
                        banks[0].x_base,
                        banks[0].x_len.min(banks[1].x_len),
                    )
                    .is_some();
                let gather_x_a = dual_gather_ok.then_some((banks[0].x_slot, banks[0].x_base));
                let gather_x_b = dual_gather_ok.then_some((banks[1].x_slot, banks[1].x_base));

                // CONCURRENT with HMX `npu_attn_out_uB`: uA post_norm + router + route + plan + pack Wave 0!
                let rt_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
                self.pf_norm_act_sub(
                    pf,
                    ts,
                    &pf.x1,
                    0,
                    0,
                    n_a,
                    lt.post_norm,
                    &self.acts_of(&[m.router]),
                    0,
                    Some(rat),
                    tid,
                );
                ctx.barrier();
                let router_a = self.dense_cpu_at(
                    pf,
                    m.router,
                    0,
                    pf.xn.p(0),
                    None,
                    pf.router.p(0),
                    ne,
                    std::ptr::null(),
                );
                self.pf_dense(pf, ts, &[router_a], n_a);
                ctx.barrier();
                self.pf_moe_route_range(pf, ts, l, 0, n_a, tid);
                ctx.barrier();
                if let (Some(tr), Some(r0)) = (pf_tracer_mut(pf, tid), rt_t0) {
                    let dur = tr.now_us() - r0;
                    tr.record_span("router_uA", "cpu", PF_TRACE_LANE_CPU, l, r0, dur, None);
                }
                if tid == 0 {
                    pf.npu_moe_pack_err[0].store(false, Relaxed);
                    pf.npu_moe_unpack_err[0].store(false, Relaxed);
                    pf.npu_moe_ok[0].store(false, Relaxed);
                    let active_a = self.pf_moe_build_order(pf, l, 0, n_a, 0, ku, ne);
                    unsafe {
                        if let Some(hc) = npu.hot_cache_mut(l) {
                            hc.update_and_promote(&active_a, wge, wue, wde, npu.w4a8_host_bank());
                        }
                    }
                    let hot_ref = unsafe { npu.hot_cache_ref(l) };
                    let win_ref = unsafe {
                        let mut w = npu.layer_window_mut(l);
                        if let Some(wb) = w.as_deref_mut() {
                            wb.prepare_layer(l);
                        }
                        w
                    };
                    let plan_a = crate::npu_prefill::plan_moe_waves_with_window(
                        n_a,
                        de,
                        ffe,
                        &active_a,
                        meta,
                        &banks,
                        hot_ref,
                        win_ref,
                        npu.moe_slab_supported(),
                        gather_x_a,
                        nth,
                        ctx_pos,
                        true,
                        MAX_MOE_WAVES,
                    );
                    unsafe { *pf.npu_moe_plans[0].get() = plan_a };
                }
                ctx.barrier();
                let plan_a_opt = unsafe { &*pf.npu_moe_plans[0].get() };
                let shared_x_a_ok = if let Some(plan_a) = plan_a_opt.as_ref() {
                    if plan_a.waves[0].gather_rows {
                        let ok = self.pf_moe_pack_shared_x(
                            ctx,
                            pf,
                            l,
                            banks[0].x_ptr as *mut u16,
                            0,
                            0,
                            n_a,
                            de,
                        );
                        if !ok && tid == 0 {
                            npu.latch_fault("npu prefill: nonfinite/fp16-range MoE input".into());
                            if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                                wb.invalidate();
                            }
                        }
                        ok
                    } else {
                        true
                    }
                } else {
                    false
                };
                let plan_a_use = plan_a_opt.as_ref().filter(|_| shared_x_a_ok);
                if let Some(plan_a) = plan_a_use {
                    let w0 = &plan_a.waves[0];
                    self.pf_moe_pack_range(
                        pf,
                        tid,
                        banks[0],
                        w0,
                        0,
                        0,
                        de,
                        ku,
                        0..w0.tiles.len(),
                        0..w0.stage_list.len(),
                        0..w0.window_stage_list.len(),
                        wge,
                        wue,
                        wde,
                    );
                    if tid == 0 {
                        unsafe {
                            self.pf_moe_write_wave_descs(pf, banks[0], w0, 0, 0, ku, 0..w0.da, 0);
                            if w0.args_b.is_some() {
                                self.pf_moe_write_wave_descs(
                                    pf,
                                    banks[0],
                                    w0,
                                    0,
                                    0,
                                    ku,
                                    w0.da..w0.descs.len(),
                                    w0.d_off_b_rel as usize,
                                );
                            }
                        }
                    }
                }
                // Finish `npu_attn_out_uB` (barrier syncs `banks[0]` pack too!)
                finish_b_attn_out(ctx, ts, sub_b_attn_out);
                // Immediately launch `uA` MoE Wave 0 -> remaining waves!
                let moe_sess = npu.moe_session_for_layer(l);
                let ua_w0_rpc = if let Some(plan_a) = plan_a_use {
                    let w0 = &plan_a.waves[0];
                    if tid == 0 {
                        if pf.npu_moe_pack_err[0].load(Acquire) {
                            if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                                wb.invalidate();
                            }
                            WaveLaunch::default()
                        } else {
                            npu.launch_staged_wave(moe_sess, w0)
                        }
                    } else {
                        WaveLaunch::default()
                    }
                } else {
                    WaveLaunch::default()
                };
                let tails = moe_tail_ranges(n_a, n_b, npu.triple_moe, npu.min_rows());
                let ub_routed_in_ua = std::cell::Cell::new(false);
                let ub_x_prepacked = std::cell::Cell::new(false);
                let ub_x_prepacked_ok = std::cell::Cell::new(true);
                let can_overlap_ub_x =
                    dual_gather_ok && plan_a_use.is_some_and(|pa| pa.waves[0].gather_rows);
                let run_route_ub = |ctx: &mut Ctx, ts: &mut PfThread| {
                    let rt_tail = pf_tracer_mut(pf, ctx.tid).map(|tr| tr.now_us());
                    self.pf_route_tail(ctx, pf, ts, l, tails[0]);
                    if let (Some(tr), Some(r0)) = (pf_tracer_mut(pf, ctx.tid), rt_tail) {
                        let dur = tr.now_us() - r0;
                        tr.record_span("router_uB", "cpu", PF_TRACE_LANE_CPU, l, r0, dur, None);
                    }
                    ub_routed_in_ua.set(true);
                    if can_overlap_ub_x && tails[0].n > 0 {
                        let ok = self.pf_moe_pack_shared_x(
                            ctx,
                            pf,
                            l,
                            banks[1].x_ptr as *mut u16,
                            1,
                            tails[0].r0,
                            tails[0].n,
                            de,
                        );
                        if !ok && ctx.tid == 0 {
                            npu.latch_fault("npu prefill: nonfinite/fp16-range MoE input".into());
                            if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                                wb.invalidate();
                            }
                        }
                        ub_x_prepacked.set(true);
                        ub_x_prepacked_ok.set(ok);
                    }
                };
                let last_a_rpc = if let Some(plan_a) = plan_a_use {
                    self.pf_moe_run_dual_waves(
                        ctx,
                        pf,
                        ts,
                        l,
                        npu,
                        banks,
                        plan_a,
                        0,
                        0,
                        n_a,
                        wge,
                        wue,
                        wde,
                        1,
                        ua_w0_rpc,
                        if plan_a.waves.len() >= 2 && tails[0].n > 0 {
                            Some(&run_route_ub)
                        } else {
                            None
                        },
                    )
                } else {
                    let fb_a: Vec<(u32, u32)> = unsafe {
                        let off = pf.off.s(0..ne + 1);
                        (0..ne)
                            .filter(|&e| off[e + 1] > off[e])
                            .map(|e| (off[e + 1] - off[e], e as u32))
                            .collect()
                    };
                    self.pf_moe_run_cpu_subset(ctx, pf, ts, l, 0, &fb_a);
                    ctx.barrier();
                    self.pf_moe_run_cpu_shexp_range(ctx, pf, ts, l, 0, n_a);
                    ctx.barrier();
                    WaveLaunch::default()
                };
                // Fallback when `uA` had < 2 waves (or fell back to CPU): run `router_uB` now!
                if !ub_routed_in_ua.get() && tails[0].n > 0 {
                    let rt_tail = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
                    self.pf_route_tail(ctx, pf, ts, l, tails[0]);
                    if let (Some(tr), Some(r0)) = (pf_tracer_mut(pf, tid), rt_tail) {
                        let dur = tr.now_us() - r0;
                        tr.record_span("router_uB", "cpu", PF_TRACE_LANE_CPU, l, r0, dur, None);
                    }
                }
                // Zero-gap `uA -> uB` handoff on 100% resident MoE (`window.is_none()`):
                // While `uA`'s last wave runs on `banks[last_w % 2]`, plan `uB` and pack `uB`
                // Wave 0 into the free bank `banks[1 - (last_w % 2)]`, then launch `uB` Wave 0
                // immediately upon `uA` last-wave HMX completion BEFORE unpacking `uA`'s last wave!
                let mut ub_prelaunched = false;
                let mut ub_banks = banks;
                let mut ub_w0_rpc = WaveLaunch::default();
                if let Some(plan_a) = plan_a_use {
                    let mut ua_finished = false;
                    let last_w = plan_a.waves.len() - 1;
                    let can_prelaunch_ub = tails[0].n > 0
                        && tails[1].n == 0
                        && ub_routed_in_ua.get()
                        && ub_x_prepacked.get()
                        && ub_x_prepacked_ok.get()
                        && unsafe { npu.layer_window_mut(l) }.is_none();
                    if can_prelaunch_ub {
                        let free_b = 1 - (last_w % 2);
                        ub_banks = [banks[free_b], banks[1 - free_b]];
                        if tid == 0 {
                            pf.npu_moe_pack_err[1].store(false, Relaxed);
                            pf.npu_moe_unpack_err[1].store(false, Relaxed);
                            pf.npu_moe_ok[1].store(false, Relaxed);
                            let active_b =
                                self.pf_moe_build_order(pf, l, tails[0].r0, tails[0].n, 1, ku, ne);
                            let hot_ref = unsafe { npu.hot_cache_ref(l) };
                            let plan_b = crate::npu_prefill::plan_moe_waves_with_window(
                                tails[0].n,
                                de,
                                ffe,
                                &active_b,
                                meta,
                                &ub_banks,
                                hot_ref,
                                None,
                                npu.moe_slab_supported(),
                                gather_x_b,
                                nth,
                                ctx_pos,
                                true,
                                MAX_MOE_WAVES,
                            );
                            unsafe { *pf.npu_moe_plans[1].get() = plan_b };
                        }
                        ctx.barrier();
                        let plan_b_pre = unsafe { &*pf.npu_moe_plans[1].get() };
                        if let Some(plan_b) = plan_b_pre.as_ref() {
                            let w0 = &plan_b.waves[0];
                            if w0.gather_rows {
                                self.pf_moe_pack_range(
                                    pf,
                                    tid,
                                    ub_banks[0],
                                    w0,
                                    1,
                                    tails[0].r0,
                                    de,
                                    ku,
                                    0..w0.tiles.len(),
                                    0..w0.stage_list.len(),
                                    0..w0.window_stage_list.len(),
                                    wge,
                                    wue,
                                    wde,
                                );
                                if tid == 0 {
                                    unsafe {
                                        self.pf_moe_write_wave_descs(
                                            pf,
                                            ub_banks[0],
                                            w0,
                                            1,
                                            tails[0].r0,
                                            ku,
                                            0..w0.da,
                                            0,
                                        );
                                        if w0.args_b.is_some() {
                                            self.pf_moe_write_wave_descs(
                                                pf,
                                                ub_banks[0],
                                                w0,
                                                1,
                                                tails[0].r0,
                                                ku,
                                                w0.da..w0.descs.len(),
                                                w0.d_off_b_rel as usize,
                                            );
                                        }
                                    }
                                }
                                ctx.barrier();
                                let (_, launched_b0) = self.pf_moe_finish_wave_impl(
                                    ctx,
                                    pf,
                                    ts,
                                    l,
                                    npu,
                                    banks[last_w % 2],
                                    &plan_a.waves[last_w],
                                    0,
                                    0,
                                    n_a,
                                    de,
                                    ne,
                                    last_a_rpc,
                                    true,
                                    None,
                                    Some((moe_sess, w0)),
                                );
                                ub_w0_rpc = launched_b0;
                                ua_finished = true;
                                ub_prelaunched = pf.npu_moe_ok[0].load(Acquire)
                                    && !pf.npu_moe_pack_err[1].load(Acquire)
                                    && !npu.is_failed();
                            }
                        }
                    }
                    if !ua_finished {
                        self.pf_moe_finish_wave(
                            ctx,
                            pf,
                            ts,
                            l,
                            npu,
                            banks[last_w % 2],
                            &plan_a.waves[last_w],
                            0,
                            0,
                            n_a,
                            de,
                            ne,
                            last_a_rpc,
                            true,
                        );
                    }
                }
                self.pf_moe_sum_residual_range(pf, ts, l, 0, 0, n_a, tid);

                // Check whether layer `l + 1` is also an NPU-only attention layer so we can
                // overlap `pf_dual_prep_ua_qkv_pack(l + 1)` inside `uB` MoE waves (since `uA`
                // `pf.x[0..n_a]` is already finalized and `act[0]` is idle during MoE!) and launch
                // `qkv_uA(l + 1)` on HMX immediately upon `uB`'s final wave completion!
                let can_prefetch_next_npu_only = run_full_ffn
                    && l + 1 < self.plan.layers.len()
                    && !d.inter_loop_norm_after(l)
                    && tails[1].n == 0
                    && matches!(
                        self.plan.layers[l + 1].mixer,
                        Mixer::Attention {
                            gate: next_gate,
                            out: next_out,
                            ..
                        } if !(next_gate.is_none() && d.has_attn_gate)
                            && self.pf_dual_resolve_attn_plan(
                                npu,
                                l + 1,
                                n,
                                n_a,
                                p0,
                                nth,
                                vk_dual,
                            ) == DualAttnPlan::NpuOnly
                            && npu
                                .attn_staging_for(
                                    self.ws.get(next_out).ptr,
                                    0,
                                    n_a,
                                    p0 + n,
                                    nh,
                                    nkv,
                                    hd,
                                    next_gate.is_some(),
                                    use_kv_q8,
                                )
                                .is_some()
                            && npu
                                .attn_staging_for(
                                    self.ws.get(next_out).ptr,
                                    1,
                                    n_b,
                                    p0 + n,
                                    nh,
                                    nkv,
                                    hd,
                                    next_gate.is_some(),
                                    use_kv_q8,
                                )
                                .is_some()
                    );

                for (part, Rows { r0: offset, n: n_b }) in tails.into_iter().enumerate() {
                    if n_b == 0 {
                        break;
                    }
                    let use_pre = part == 0 && ub_prelaunched;
                    let b_views = if use_pre { ub_banks } else { banks };
                    if !use_pre {
                        if tid == 0 {
                            pf.npu_moe_pack_err[1].store(false, Relaxed);
                            pf.npu_moe_unpack_err[1].store(false, Relaxed);
                            pf.npu_moe_ok[1].store(false, Relaxed);
                            let active_b = self.pf_moe_build_order(pf, l, offset, n_b, 1, ku, ne);
                            let hot_ref = unsafe { npu.hot_cache_ref(l) };
                            let win_ref = unsafe { npu.layer_window_mut(l) };
                            let plan_b = crate::npu_prefill::plan_moe_waves_with_window(
                                n_b,
                                de,
                                ffe,
                                &active_b,
                                meta,
                                &b_views,
                                hot_ref,
                                win_ref,
                                npu.moe_slab_supported(),
                                gather_x_b,
                                nth,
                                ctx_pos,
                                true,
                                MAX_MOE_WAVES,
                            );
                            unsafe { *pf.npu_moe_plans[1].get() = plan_b };
                        }
                        ctx.barrier();
                    }
                    let plan_b_opt = unsafe { &*pf.npu_moe_plans[1].get() };
                    let shared_x_b_ok = if use_pre {
                        true
                    } else if let Some(plan_b) = plan_b_opt.as_ref() {
                        if plan_b.waves[0].gather_rows {
                            if part == 0 && ub_x_prepacked.get() {
                                ub_x_prepacked_ok.get()
                            } else {
                                let ok = self.pf_moe_pack_shared_x(
                                    ctx,
                                    pf,
                                    l,
                                    banks[1].x_ptr as *mut u16,
                                    1,
                                    offset,
                                    n_b,
                                    de,
                                );
                                if !ok && tid == 0 {
                                    npu.latch_fault(
                                        "npu prefill: nonfinite/fp16-range MoE input".into(),
                                    );
                                    if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                                        wb.invalidate();
                                    }
                                }
                                ok
                            }
                        } else {
                            true
                        }
                    } else {
                        false
                    };
                    if let Some(plan_b) = plan_b_opt.as_ref().filter(|_| shared_x_b_ok) {
                        let next_qkv_packed = std::cell::Cell::new(false);
                        let run_prep_next_qkv = |ctx: &mut Ctx, ts: &mut PfThread| {
                            self.pf_dual_prep_ua_qkv_pack(ctx, pf, ts, npu, l + 1, n, n_a);
                            next_qkv_packed.set(true);
                        };
                        let last_b_rpc = self.pf_moe_run_dual_waves(
                            ctx,
                            pf,
                            ts,
                            l,
                            npu,
                            b_views,
                            plan_b,
                            1,
                            offset,
                            n_b,
                            wge,
                            wue,
                            wde,
                            usize::from(use_pre),
                            if use_pre {
                                ub_w0_rpc
                            } else {
                                WaveLaunch::default()
                            },
                            if part == 0 && can_prefetch_next_npu_only {
                                Some(&run_prep_next_qkv)
                            } else {
                                None
                            },
                        );
                        if part == 0 && tails[1].n > 0 {
                            self.pf_route_tail(ctx, pf, ts, l, tails[1]);
                        }
                        let last_wb = plan_b.waves.len() - 1;
                        let did_pack_next = next_qkv_packed.get();
                        let (sub_next, _) = self.pf_moe_finish_wave_impl(
                            ctx,
                            pf,
                            ts,
                            l,
                            npu,
                            b_views[last_wb % 2],
                            &plan_b.waves[last_wb],
                            1,
                            offset,
                            n_b,
                            de,
                            ne,
                            last_b_rpc,
                            true,
                            did_pack_next.then_some(l + 1),
                            None,
                        );
                        if did_pack_next {
                            cross.ua_npu_only_qkv_packed = true;
                            cross.ua_npu_only_qkv_sub = sub_next;
                        }
                    } else {
                        let fb_b: Vec<(u32, u32)> = unsafe {
                            let off = pf.off_b.s(0..ne + 1);
                            (0..ne)
                                .filter(|&e| off[e + 1] > off[e])
                                .map(|e| (off[e + 1] - off[e], e as u32))
                                .collect()
                        };
                        self.pf_moe_run_cpu_subset(ctx, pf, ts, l, 1, &fb_b);
                        ctx.barrier();
                        self.pf_moe_run_cpu_shexp_range(ctx, pf, ts, l, offset, n_b);
                        ctx.barrier();
                        if part == 0 && tails[1].n > 0 {
                            self.pf_route_tail(ctx, pf, ts, l, tails[1]);
                        }
                    }
                    self.pf_moe_sum_residual_range(pf, ts, l, 1, offset, n_b, tid);
                    self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
                }
            }
        }
    }

    /// Stage 3 + Wave 9 (W9-2): Cross-Layer DualPipe two-microbatch (`uA = [0..n_a)`, `uB = [n_a..n)`)
    /// CPU↔HMX↔GPU half-step overlap for `minicpm5_moe` and `nanbeige`, overlapping `uA FFN(L) || uB Attn(L)`
    /// AND `uB FFN(L) || uA Attn(L+1)` while preserving 100% bit-exact causal KV ordering.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    #[expect(clippy::manual_is_multiple_of)]
    fn pf_layer_dual(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        n: usize,
        n_a: usize,
        p0: usize,
        run_full_ffn: bool,
        last: bool,
        can_prefetch_next_hint: bool,
        cross: &mut CrossLayerDualState,
    ) {
        let d = &self.plan.desc;
        let lt = &self.plan.layers[l];
        let Mixer::Attention {
            q, gate, k, v, out, ..
        } = lt.mixer
        else {
            if cross.ua_prelaunched {
                if ctx.tid == 0 && cross.ua_vk_submitted && crate::vk_attn::mt_slot_ok(0) {
                    unsafe {
                        crate::vk_attn::mt_wait(0);
                    }
                }
                ctx.barrier();
                *cross = CrossLayerDualState::default();
            }
            // Non-attention layer: fall back to single-batch.
            self.pf_recurrent(ctx, pf, ts, l, n);
            if run_full_ffn {
                self.pf_ffn(ctx, pf, ts, l, Rows { r0: 0, n });
            } else if last {
                self.pf_ffn(ctx, pf, ts, l, Rows { r0: n - 1, n: 1 });
            }
            return;
        };
        if gate.is_none() && d.has_attn_gate {
            if cross.ua_prelaunched {
                if ctx.tid == 0 && cross.ua_vk_submitted && crate::vk_attn::mt_slot_ok(0) {
                    unsafe {
                        crate::vk_attn::mt_wait(0);
                    }
                }
                ctx.barrier();
                *cross = CrossLayerDualState::default();
            }
            // Fused-Q+gate layout (Qwen3.5) is handled by single-batch `pf_attention`.
            self.pf_attention(ctx, pf, ts, l, n, p0);
            if run_full_ffn {
                self.pf_ffn(ctx, pf, ts, l, Rows { r0: 0, n });
            } else if last {
                self.pf_ffn(ctx, pf, ts, l, Rows { r0: n - 1, n: 1 });
            }
            return;
        }

        let (tid, nth) = (ctx.tid, pf.nth);
        let n_b = n - n_a;
        let (de, hd, nh, nkv) = (d.n_embd, d.head_dim, d.n_head, d.n_head_kv);
        let (att_w, kvw) = (nh * hd, nkv * hd);
        let npu = self.npu_prefill.as_ref().unwrap();
        let wq_ptr = self.ws.get(q).ptr;
        let wk_ptr = self.ws.get(k).ptr;
        let wv_ptr = self.ws.get(v).ptr;
        let wg_ptr = gate.map(|g| self.ws.get(g).ptr);
        let wout = *self.ws.get(out);
        let use_batch_qkv = gate.is_none()
            && npu.batch_qkv_chunk_n(wq_ptr, wk_ptr, wv_ptr, n_a) == n_a
            && npu.batch_qkv_chunk_n(wq_ptr, wk_ptr, wv_ptr, n_b) == n_b;
        let ats_kv = if let Some(g) = gate {
            self.acts_of(&[q, g, k, v])
        } else if use_batch_qkv {
            Vec::new()
        } else {
            self.acts_of(&[q, k, v])
        };
        let lub = pf.lub.load(Relaxed).max(1);
        let n_ctx = self.n_ctx;
        let fa2_a = pf.fa2 && padded_n_kv(p0 + n_a - 1, n_ctx) > pf.cap;
        let fa2_b = pf.fa2 && padded_n_kv(p0 + n - 1, n_ctx) > pf.cap;
        let vk_mode = crate::vk_attn::VkAttnMode::from_env();
        let vk_allow_auto = !d.has_qk_norm && self.pf_attn == pfattn::PfAttn::Auto;
        #[cfg(test)]
        let force_vk_dual_cpu = is_test_force_vk_dual(self as *const Self as usize);
        #[cfg(not(test))]
        let force_vk_dual_cpu = false;
        let vk_dual = force_vk_dual_cpu
            || (matches!(self.kv, KvType::F16 | KvType::KV8)
                && vk_mode.should_try(p0 + n, hd, nh / nkv, vk_allow_auto));
        let attn_plan = self.pf_dual_resolve_attn_plan(npu, l, n, n_a, p0, nth, vk_dual);
        if attn_plan == DualAttnPlan::NpuOnly {
            if cross.ua_prelaunched {
                if tid == 0 && cross.ua_vk_submitted && crate::vk_attn::mt_slot_ok(0) {
                    unsafe {
                        crate::vk_attn::mt_wait(0);
                    }
                }
                ctx.barrier();
                *cross = CrossLayerDualState::default();
            }
            self.pf_layer_dual_npu_only(
                ctx,
                pf,
                ts,
                l,
                n,
                n_a,
                p0,
                run_full_ffn,
                last,
                vk_dual,
                cross,
            );
            return;
        }
        if cross.ua_npu_only_qkv_packed {
            if tid == 0 && cross.ua_npu_only_qkv_sub {
                unsafe { npu.wait_dense_begin_unpack() };
                let _ = unsafe { npu.finish_unpack_dense(0) };
            }
            ctx.barrier();
            cross.ua_npu_only_qkv_packed = false;
            cross.ua_npu_only_qkv_sub = false;
        }
        let npu_hybrid_splits = match attn_plan {
            DualAttnPlan::NpuHybrid {
                q_gpu_a,
                q_gpu_b,
                q_cpu_b,
                ua_use_cpu_tail,
            } => Some((q_gpu_a, q_gpu_b, q_cpu_b, ua_use_cpu_tail)),
            _ => None,
        };

        // Consume cross-layer pre-launched `uA` state (set by layer `l - 1`'s `uB FFN`).
        let plan_matches_cross = vk_dual && (npu_hybrid_splits.is_some() == cross.ua_npu_staged);
        if cross.ua_prelaunched && !plan_matches_cross {
            if tid == 0 && cross.ua_vk_submitted && crate::vk_attn::mt_slot_ok(0) {
                unsafe {
                    crate::vk_attn::mt_wait(0);
                }
            }
            ctx.barrier();
        }
        let ua_was_prelaunched = cross.ua_prelaunched && plan_matches_cross;
        let ua_prelaunched_q_gpu = cross.ua_q_gpu;
        let ua_cpu_tail_done = ua_was_prelaunched && cross.ua_cpu_tail_done;
        let ua_was_npu_staged = ua_was_prelaunched && cross.ua_npu_staged;
        *cross = CrossLayerDualState::default();

        let sub_b_qg = if ua_was_prelaunched {
            // Layer `l - 1` ALREADY ran `uA attn_norm -> uA QKV -> uA att_prep -> Adreno uA Attn (slot 0)`!
            // Immediately run `uB attn_norm` + pack & submit HMX `uB Q(+gate/+K+V)` (`act[1]`)!
            self.pf_norm_act_sub(
                pf,
                ts,
                &pf.x,
                n_a,
                n_a,
                n_b,
                lt.attn_norm,
                &ats_kv,
                0,
                None,
                tid,
            );
            if tid == 0 {
                if let Some(wg) = wg_ptr {
                    unsafe { npu.fused_begin_pack(wq_ptr, wg, 1, n_b) };
                } else if use_batch_qkv {
                    unsafe { npu.batch_qkv_begin_pack(wq_ptr, wk_ptr, wv_ptr, 1, n_b) };
                } else {
                    unsafe { npu.dense_begin_pack(wq_ptr, 1, n_b) };
                }
            }
            ctx.barrier();
            unsafe { npu.pack_active_slice(1, pf.xn.p(n_a * de), tid, nth) };
            ctx.barrier();
            if tid == 0 {
                let dsp0 = npu.dsp_us_total();
                let ok = unsafe { npu.submit_active_dense(1) };
                if ok {
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_hmx_dense_submit(l, "qkv_uB", dsp0);
                    }
                }
                ok
            } else {
                false
            }
        } else {
            // ---- Step 0: uA attn_norm + pack uA Q(+gate/+K+V) into act[0] ----
            self.pf_norm_act_sub(
                pf,
                ts,
                &pf.x,
                0,
                0,
                n_a,
                lt.attn_norm,
                &ats_kv,
                0,
                None,
                tid,
            );
            if tid == 0 {
                if let Some(wg) = wg_ptr {
                    unsafe { npu.fused_begin_pack(wq_ptr, wg, 0, n_a) };
                } else if use_batch_qkv {
                    unsafe { npu.batch_qkv_begin_pack(wq_ptr, wk_ptr, wv_ptr, 0, n_a) };
                } else {
                    unsafe { npu.dense_begin_pack(wq_ptr, 0, n_a) };
                }
            }
            ctx.barrier();
            unsafe { npu.pack_active_slice(0, pf.xn.p(0), tid, nth) };
            ctx.barrier();
            let sub_a_qg = if tid == 0 {
                let dsp0 = npu.dsp_us_total();
                let ok = unsafe { npu.submit_active_dense(0) };
                if ok {
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_hmx_dense_submit(l, "qkv_uA", dsp0);
                    }
                }
                ok
            } else {
                false
            };

            // ---- Overlap 1: HMX uA Q(+gate/+K+V) || CPU (uA K,V if !batch_qkv) + uB attn_norm + pack uB (act[1]) ----
            if !use_batch_qkv {
                let op_ka = self.dense_cpu_at(
                    pf,
                    k,
                    0,
                    pf.xn.p(0),
                    None,
                    pf.kr.p(0),
                    kvw,
                    std::ptr::null(),
                );
                let op_va = self.dense_cpu_at(
                    pf,
                    v,
                    0,
                    pf.xn.p(0),
                    None,
                    pf.vr.p(0),
                    kvw,
                    std::ptr::null(),
                );
                self.pf_dense(pf, ts, &[op_ka, op_va], n_a);
            }
            self.pf_norm_act_sub(
                pf,
                ts,
                &pf.x,
                n_a,
                n_a,
                n_b,
                lt.attn_norm,
                &ats_kv,
                0,
                None,
                tid,
            );
            if tid == 0 {
                // LOCK-FREE: act[1] setup while HMX runs act[0]!
                if let Some(wg) = wg_ptr {
                    unsafe { npu.fused_begin_pack(wq_ptr, wg, 1, n_b) };
                } else if use_batch_qkv {
                    unsafe { npu.batch_qkv_begin_pack(wq_ptr, wk_ptr, wv_ptr, 1, n_b) };
                } else {
                    unsafe { npu.dense_begin_pack(wq_ptr, 1, n_b) };
                }
            }
            ctx.barrier();
            unsafe { npu.pack_active_slice(1, pf.xn.p(n_a * de), tid, nth) };
            ctx.barrier();

            // Wait & unpack uA Q(+gate/+K+V) -> launch HMX uB Q(+gate/+K+V) (act[1] already packed!)
            self.pf_dual_unpack_ua_qkv(ctx, pf, ts, npu, l, n, n_a, sub_a_qg);
            if tid == 0 {
                let dsp0 = npu.dsp_us_total();
                let ok = unsafe { npu.submit_active_dense(1) };
                if ok {
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_hmx_dense_submit(l, "qkv_uB", dsp0);
                    }
                }
                ok
            } else {
                false
            }
        };

        // ---- Overlap 2 & 3: Tri-Heterogeneous (Adreno GPU + Hexagon HMX + Oryon CPU) ----
        let is_dense_ffn = matches!(lt.ffn, Ffn::Dense(_));
        let is_q8_kv = matches!(self.kv, KvType::KV8);
        let (q_gpu_b, q_cpu_b, ua_use_cpu_tail_plan) =
            if let Some((_, qb, qcb, ua_cpu)) = npu_hybrid_splits {
                (qb, qcb, ua_cpu)
            } else if vk_dual {
                (
                    dual_ub_gpu_token_split(
                        n_b,
                        p0 + n_a,
                        nth,
                        is_dense_ffn,
                        nh / nkv,
                        is_q8_kv,
                        force_vk_dual_cpu,
                    )
                    .unwrap_or(n_b),
                    0,
                    false,
                )
            } else {
                (n_b, 0, false)
            };
        let hmx_start_b = q_gpu_b + q_cpu_b;
        let is_npu_hybrid_b = npu_hybrid_splits.is_some() && hmx_start_b < n_b;
        let gated = gate.is_some();
        let gate_base = if gated {
            pf.qkv.p(pf.ub * att_w)
        } else {
            std::ptr::null()
        };
        let scale = 1.0 / (hd as f32).sqrt();
        let (sub_a_out, ua_chained_attn) = if vk_dual {
            let is_q8 = is_q8_kv;
            let ai = self.att_index[l];
            let kv_len = nkv * n_ctx * hd;
            let rb = kv8::row_bytes(hd);
            let kv_gen = self.kv_gen.load(Acquire);
            let gate_b = if d.has_attn_gate {
                Some(crate::vk_attn::VkGateInput::contiguous(
                    pf.qkv.p((pf.ub + n_a) * att_w),
                    nh,
                ))
            } else {
                None
            };

            // Step A1: If `uA` was NOT pre-launched by layer `l - 1`, run `uA att_prep` and
            // async-launch Adreno `uA` (`slot 0`, token-split `[0..q_gpu_a)`) while HMX runs `uB QKV`!
            let (q_gpu_a, ua_npu_staged, ua_use_cpu_tail) = if ua_was_prelaunched {
                (
                    ua_prelaunched_q_gpu,
                    ua_was_npu_staged,
                    ua_use_cpu_tail_plan,
                )
            } else {
                let (qa, _, staged, use_cpu) =
                    self.pf_dual_launch_ua_vk_slot0(ctx, pf, ts, l, n, n_a, p0, force_vk_dual_cpu);
                (qa, staged, use_cpu)
            };

            // Step A2 (CONCURRENT with Adreno uA attention AND HMX uB Q(+gate/+K+V)!):
            // Oryon CPU computes uB attn_k,v (if !batch_qkv), unpacks HMX uB, and runs uB att_prep!
            if !use_batch_qkv {
                let op_kb = self.dense_cpu_at(
                    pf,
                    k,
                    n_a,
                    pf.xn.p(0),
                    None,
                    pf.kr.p(0),
                    kvw,
                    std::ptr::null(),
                );
                let op_vb = self.dense_cpu_at(
                    pf,
                    v,
                    n_a,
                    pf.xn.p(0),
                    None,
                    pf.vr.p(0),
                    kvw,
                    std::ptr::null(),
                );
                self.pf_dense(pf, ts, &[op_kb, op_vb], n_b);
            }
            if tid == 0 {
                if sub_b_qg {
                    unsafe { npu.wait_dense_begin_unpack() };
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_hmx_dense_wait(npu.dsp_us_total());
                    }
                } else {
                    unsafe { npu.clear_unpack_slot() };
                }
            }
            ctx.barrier();
            if gate.is_some() {
                unsafe {
                    npu.unpack_active_fused(
                        pf.qkv.p(n_a * att_w),
                        pf.qkv.p((pf.ub + n_a) * att_w),
                        tid,
                        nth,
                    );
                }
            } else if use_batch_qkv {
                unsafe {
                    npu.unpack_active_batch3(
                        pf.qkv.p(n_a * att_w),
                        att_w,
                        pf.kr.p(n_a * kvw),
                        kvw,
                        pf.vr.p(n_a * kvw),
                        kvw,
                        tid,
                        nth,
                    );
                }
            } else {
                unsafe {
                    npu.unpack_active_single(
                        pf.qkv.p(n_a * att_w),
                        att_w,
                        std::ptr::null(),
                        tid,
                        nth,
                    );
                }
            }
            ctx.barrier();
            if !unsafe { npu.finish_unpack_dense(tid) } {
                if let Some(g) = gate {
                    let fb_q = self.dense_cpu_at(
                        pf,
                        q,
                        n_a,
                        pf.xn.p(0),
                        None,
                        pf.qkv.p(0),
                        att_w,
                        std::ptr::null(),
                    );
                    let fb_g = self.dense_cpu_at(
                        pf,
                        g,
                        n_a,
                        pf.xn.p(0),
                        None,
                        pf.qkv.p(pf.ub * att_w),
                        att_w,
                        std::ptr::null(),
                    );
                    self.pf_dense(pf, ts, &[fb_q, fb_g], n_b);
                } else if use_batch_qkv {
                    let ats_fb = self.acts_of(&[q, k, v]);
                    for &at in &ats_fb {
                        let buf = self.act_buf(pf, at);
                        self.pf_quant_mat_range(
                            pf,
                            ts,
                            at,
                            pf.xn.p(0),
                            buf.p(0),
                            n_a,
                            n_b,
                            de,
                            tid,
                        );
                    }
                    ctx.barrier();
                    let fb_q = self.dense_cpu_at(
                        pf,
                        q,
                        n_a,
                        pf.xn.p(0),
                        None,
                        pf.qkv.p(0),
                        att_w,
                        std::ptr::null(),
                    );
                    let fb_k = self.dense_cpu_at(
                        pf,
                        k,
                        n_a,
                        pf.xn.p(0),
                        None,
                        pf.kr.p(0),
                        kvw,
                        std::ptr::null(),
                    );
                    let fb_v = self.dense_cpu_at(
                        pf,
                        v,
                        n_a,
                        pf.xn.p(0),
                        None,
                        pf.vr.p(0),
                        kvw,
                        std::ptr::null(),
                    );
                    self.pf_dense(pf, ts, &[fb_q, fb_k, fb_v], n_b);
                } else {
                    let fb_q = self.dense_cpu_at(
                        pf,
                        q,
                        n_a,
                        pf.xn.p(0),
                        None,
                        pf.qkv.p(0),
                        att_w,
                        std::ptr::null(),
                    );
                    self.pf_dense(pf, ts, &[fb_q], n_b);
                }
                ctx.barrier();
            }
            let use_kv_q8 = self.npu_attn_kv_q8(npu);
            let use_vk_b = !force_vk_dual_cpu && q_gpu_b > 0;
            let npu_stage_b = if is_npu_hybrid_b {
                npu.attn_staging_for(
                    wout.ptr,
                    1,
                    n_b - hmx_start_b,
                    p0 + n,
                    nh,
                    nkv,
                    hd,
                    gated,
                    use_kv_q8,
                )
                .map(|staging| NpuAttnPrepStage {
                    staging,
                    q_start_rel: hmx_start_b,
                    gate_base,
                })
            } else {
                None
            };
            let cpu_q_range_b = if npu_stage_b.is_some() {
                q_gpu_b..hmx_start_b
            } else if use_vk_b {
                q_gpu_b..n_b
            } else {
                0..n_b
            };
            let prep_b_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
            self.pf_att_prep_range_impl(
                pf,
                ts,
                l,
                n_a,
                n_b,
                p0 + n_a,
                tid,
                cpu_q_range_b,
                npu_stage_b,
            );

            // Step B1: async-launch Adreno uB (slot 1, fused attn_gate) right behind uA!
            // On 2K+ chunks where `q_gpu_b < n_b`, Adreno computes `[0..q_gpu_b)` of `uB`
            // concurrently with `uA FFN`, and Oryon finishes `[q_gpu_b..n_b)` right after `uA FFN`!
            let n_kv_a_gpu = p0 + q_gpu_a;
            let n_kv_b_gpu = p0 + n_a + q_gpu_b;
            let share_kv =
                use_vk_b && q_gpu_a > 0 && crate::vk_attn::mt_slot_ok(0) && n_kv_a_gpu % 64 == 0;
            let kv_begin_b = if share_kv { n_kv_a_gpu } else { 0 };
            if use_vk_b && tid == 0 {
                let zc_hints_b = Some(crate::vk_attn::VkMtZeroCopyHints {
                    q_f32: pf.qf.p(n_a * att_w),
                    k_f16: if !is_q8 {
                        self.kcache.ptr_at(ai * kv_len)
                    } else {
                        std::ptr::null()
                    },
                    k_head_stride: n_ctx * hd,
                    vt_f16: if !is_q8 {
                        self.vcache.ptr_at(self.vrow(ai, 0))
                    } else {
                        std::ptr::null()
                    },
                    v_stride: self.v_stride,
                    gate: gate_b,
                    out_f32: pf.o.p(n_a * att_w),
                    k8_base: if is_q8 {
                        self.kcache8.ptr_at(self.k8row(ai, 0, 0))
                    } else {
                        std::ptr::null()
                    },
                    v8_base: if is_q8 {
                        self.vcache8.ptr_at(self.v8row(ai, 0, 0))
                    } else {
                        std::ptr::null()
                    },
                    kv_gen,
                });
                unsafe {
                    crate::vk_attn::mt_prepare(
                        1,
                        is_q8,
                        q_gpu_b,
                        nh,
                        nkv,
                        n_kv_b_gpu,
                        p0 + n,
                        p0 + n_a,
                        scale,
                        d.has_attn_gate,
                        share_kv,
                        zc_hints_b,
                    );
                }
            }
            ctx.barrier(); // uB K/V cache writes + slot 1 prepare complete!
            if let (Some(tr), Some(pb0)) = (pf_tracer_mut(pf, tid), prep_b_t0) {
                let dur = tr.now_us() - pb0;
                tr.record_span("att_prep_uB", "cpu", PF_TRACE_LANE_CPU, l, pb0, dur, None);
            }
            if use_vk_b && crate::vk_attn::mt_slot_ok(1) {
                let st_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
                unsafe {
                    if !is_q8 {
                        crate::vk_attn::mt_stage_f16_vt(
                            1,
                            q_gpu_b,
                            nh,
                            nkv,
                            kv_begin_b,
                            n_kv_b_gpu,
                            pf.qf.p(n_a * att_w),
                            self.kcache.ptr_at(ai * kv_len),
                            n_ctx * hd,
                            self.vcache.ptr_at(self.vrow(ai, 0)),
                            self.v_stride,
                            gate_b,
                            tid,
                            nth,
                        );
                    } else {
                        crate::vk_attn::mt_stage_q8(
                            1,
                            q_gpu_b,
                            nh,
                            nkv,
                            kv_begin_b,
                            n_kv_b_gpu,
                            pf.qf.p(n_a * att_w),
                            self.kcache8.ptr_at(self.k8row(ai, 0, 0)),
                            n_ctx * rb,
                            self.vcache8.ptr_at(self.v8row(ai, 0, 0)),
                            n_ctx * rb,
                            gate_b,
                            tid,
                            nth,
                        );
                    }
                }
                ctx.barrier();
                if let (Some(tr), Some(s0)) = (pf_tracer_mut(pf, tid), st_t0) {
                    let dur = tr.now_us() - s0;
                    tr.record_span(
                        "vk_stage_uB",
                        "cpu",
                        PF_TRACE_LANE_CPU,
                        l,
                        s0,
                        dur,
                        Some(format!("\"q_gpu_b\":{q_gpu_b}")),
                    );
                }
                if tid == 0 {
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_gpu_submit(1, l, "vk_attn_uB");
                    }
                    unsafe {
                        crate::vk_attn::mt_submit(1);
                    }
                }
            }

            // Step A3: Finish `uA` attention -> launch HMX `uA attn_output`.
            // In Wave 10 `NpuHybrid` (`ua_npu_staged && q_gpu_a < n_a`), Hexagon HMX `OXN_OP_ATTN`
            // sweeps `[q_gpu_a..n_a)` concurrently with Adreno `slot 0` (`[0..q_gpu_a)`) — or fuses
            // `Attn(OUT_HMX_TILES) -> out_proj` in ONE ioctl when `q_gpu_a == 0`!
            let ua_vk_ok = !force_vk_dual_cpu && q_gpu_a > 0 && crate::vk_attn::mt_slot_ok(0);
            let st_a_opt = if ua_npu_staged && !ua_use_cpu_tail && q_gpu_a < n_a {
                npu.attn_staging_for(
                    wout.ptr,
                    0,
                    n_a - q_gpu_a,
                    p0 + n,
                    nh,
                    nkv,
                    hd,
                    gated,
                    use_kv_q8,
                )
            } else {
                None
            };
            let ua_chain_out =
                q_gpu_a == 0 && st_a_opt.is_some() && npu.attn_out_proj_fits(wout.ptr, n_a, nh, hd);
            if ua_chain_out {
                let st_a = st_a_opt.unwrap();
                let ok = if tid == 0 {
                    let dsp0 = npu.dsp_us_total();
                    let ok = unsafe {
                        npu.submit_attn_and_out_proj(
                            wout.ptr,
                            st_a,
                            p0 + n_a,
                            p0,
                            scale,
                            true,
                            gated,
                        )
                    };
                    if ok {
                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                            tr.mark_hmx_dense_submit(l, "npu_attn_out_uA", dsp0);
                        }
                    }
                    ok
                } else {
                    false
                };
                (ok, true)
            } else if let Some(st_a) = st_a_opt {
                let sub_a_attn = if tid == 0 {
                    let dsp0 = npu.dsp_us_total();
                    let ok = unsafe {
                        npu.submit_attn(st_a, p0 + n_a, p0 + q_gpu_a, scale, true, gated)
                    };
                    if ok {
                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                            tr.mark_hmx_dense_submit(l, "npu_attn_uA", dsp0);
                        }
                    }
                    ok
                } else {
                    false
                };
                // CONCURRENT with HMX `npu_attn_uA`: wait Adreno `slot 0` (`[0..q_gpu_a)`) + copy `pf.o[0..q_gpu_a)`.
                if ua_vk_ok && tid == 0 {
                    unsafe {
                        crate::vk_attn::mt_wait(0);
                    }
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_gpu_wait(
                            0,
                            Some(format!(
                                "\"q_gpu_a\":{q_gpu_a},\"prelaunched\":{}",
                                usize::from(ua_was_prelaunched)
                            )),
                        );
                    }
                }
                ctx.barrier();
                if ua_vk_ok && crate::vk_attn::mt_slot_ok(0) {
                    unsafe {
                        crate::vk_attn::mt_copy_out(0, q_gpu_a, nh, nkv, pf.o.p(0), tid, nth);
                    }
                } else if q_gpu_a > 0 {
                    if ua_vk_ok {
                        sched::forbid_fallback("DualPipe Vulkan uA prefill retry");
                    }
                    self.pf_materialize_cpu_q_range(pf, ts, 0, q_gpu_a, tid);
                    ctx.barrier();
                    let fa2_ag = pf.fa2 && padded_n_kv(p0 + q_gpu_a - 1, n_ctx) > pf.cap;
                    self.pf_attention_tiled_range(pf, ts, l, 0, q_gpu_a, p0, tid, fa2_ag, |t| {
                        padded_n_kv(p0 + ((t / lub + 1) * lub).min(n_a) - 1, n_ctx)
                    });
                }
                if tid == 0 {
                    if sub_a_attn {
                        unsafe { npu.wait_dense_begin_unpack() };
                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                            tr.mark_hmx_dense_wait(npu.dsp_us_total());
                        }
                    } else {
                        unsafe { npu.clear_unpack_slot() };
                    }
                }
                ctx.barrier();
                unsafe { npu.unpack_active_attn_f16(pf.o.p(q_gpu_a * att_w), tid, nth) };
                ctx.barrier();
                if !unsafe { npu.finish_unpack_dense(tid) } {
                    self.pf_materialize_cpu_q_range(pf, ts, q_gpu_a, n_a - q_gpu_a, tid);
                    ctx.barrier();
                    self.pf_dual_run_ua_cpu_tail(pf, ts, l, q_gpu_a, n_a, p0, fa2_a, lub, tid);
                    ctx.barrier();
                }
                if tid == 0 {
                    unsafe { npu.dense_begin_pack(wout.ptr, 0, n_a) };
                }
                ctx.barrier();
                unsafe { npu.pack_active_slice(0, pf.o.p(0), tid, nth) };
                ctx.barrier();
                let ok = if tid == 0 {
                    let dsp0 = npu.dsp_us_total();
                    let ok = unsafe { npu.submit_active_dense(0) };
                    if ok {
                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                            tr.mark_hmx_dense_submit(l, "out_uA", dsp0);
                        }
                    }
                    ok
                } else {
                    false
                };
                (ok, false)
            } else {
                let mut ua_tail_done = ua_cpu_tail_done;
                if !ua_tail_done && (ua_vk_ok || q_gpu_a == 0) && q_gpu_a < n_a {
                    if ua_npu_staged && !ua_use_cpu_tail {
                        // Mid-layer NPU fault (e.g. overlapping uB QKV latched `npu.failed`) left
                        // `[q_gpu_a..n_a)` queries unmaterialized in `pf.q16`/`pf.q8`; materialize now.
                        self.pf_materialize_cpu_q_range(pf, ts, q_gpu_a, n_a - q_gpu_a, tid);
                        ctx.barrier();
                    }
                    self.pf_dual_run_ua_cpu_tail(pf, ts, l, q_gpu_a, n_a, p0, fa2_a, lub, tid);
                    ua_tail_done = true;
                }
                if ua_vk_ok && tid == 0 {
                    unsafe {
                        crate::vk_attn::mt_wait(0);
                    }
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_gpu_wait(
                            0,
                            Some(format!(
                                "\"q_gpu_a\":{q_gpu_a},\"prelaunched\":{}",
                                usize::from(ua_was_prelaunched)
                            )),
                        );
                    }
                }
                ctx.barrier();
                if ua_vk_ok && crate::vk_attn::mt_slot_ok(0) {
                    unsafe {
                        crate::vk_attn::mt_copy_out(0, q_gpu_a, nh, nkv, pf.o.p(0), tid, nth);
                    }
                } else if q_gpu_a > 0 {
                    if ua_vk_ok {
                        sched::forbid_fallback("DualPipe Vulkan uA prefill retry");
                    }
                    if !force_vk_dual_cpu || ua_npu_staged {
                        // `pf_att_prep_range` skipped `q16`/`q8` for GPU-owned `[0..q_gpu_a)` (and
                        // for `[q_gpu_a..n_a)` when staged for HMX); materialize every row CPU will run.
                        let mat_n = if !ua_tail_done && ua_npu_staged && !ua_use_cpu_tail {
                            n_a
                        } else {
                            q_gpu_a
                        };
                        self.pf_materialize_cpu_q_range(pf, ts, 0, mat_n, tid);
                        ctx.barrier();
                    }
                    if ua_tail_done {
                        // CPU already computed `[q_gpu_a..n_a)`; fill only `[0..q_gpu_a)`.
                        let fa2_ag = pf.fa2 && padded_n_kv(p0 + q_gpu_a - 1, n_ctx) > pf.cap;
                        self.pf_attention_tiled_range(
                            pf,
                            ts,
                            l,
                            0,
                            q_gpu_a,
                            p0,
                            tid,
                            fa2_ag,
                            |t| padded_n_kv(p0 + ((t / lub + 1) * lub).min(n_a) - 1, n_ctx),
                        );
                    } else {
                        self.pf_attention_tiled_range(pf, ts, l, 0, n_a, p0, tid, fa2_a, |t| {
                            padded_n_kv(p0 + ((t / lub + 1) * lub).min(n_a) - 1, n_ctx)
                        });
                    }
                }
                if tid == 0 {
                    unsafe { npu.dense_begin_pack(wout.ptr, 0, n_a) };
                }
                ctx.barrier();
                unsafe { npu.pack_active_slice(0, pf.o.p(0), tid, nth) };
                ctx.barrier();
                let ok = if tid == 0 {
                    let dsp0 = npu.dsp_us_total();
                    let ok = unsafe { npu.submit_active_dense(0) };
                    if ok {
                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                            tr.mark_hmx_dense_submit(l, "out_uA", dsp0);
                        }
                    }
                    ok
                } else {
                    false
                };
                (ok, false)
            }
        } else {
            // ---- Overlap 2: HMX uB Q(+gate/+K+V) || CPU uA att_prep + uA pf_attention_tiled + (uB K,V if !batch_qkv) + pack uA attn_output (act[0]) ----
            self.pf_att_prep_range(pf, ts, l, 0, n_a, p0, tid, 0);
            if !use_batch_qkv {
                let op_kb = self.dense_cpu_at(
                    pf,
                    k,
                    n_a,
                    pf.xn.p(0),
                    None,
                    pf.kr.p(0),
                    kvw,
                    std::ptr::null(),
                );
                let op_vb = self.dense_cpu_at(
                    pf,
                    v,
                    n_a,
                    pf.xn.p(0),
                    None,
                    pf.vr.p(0),
                    kvw,
                    std::ptr::null(),
                );
                self.pf_dense(pf, ts, &[op_kb, op_vb], n_b);
            }
            ctx.barrier(); // STRICT CAUSAL BARRIER: uA K/V cache writes complete!
            self.pf_attention_tiled_range(pf, ts, l, 0, n_a, p0, tid, fa2_a, |t| {
                padded_n_kv(p0 + ((t / lub + 1) * lub).min(n_a) - 1, n_ctx)
            });
            if tid == 0 {
                unsafe { npu.dense_begin_pack(wout.ptr, 0, n_a) };
            }
            ctx.barrier();
            unsafe { npu.pack_active_slice(0, pf.o.p(0), tid, nth) };
            ctx.barrier();

            // Wait & unpack uB Q(+gate/+K+V) -> launch HMX uA attn_output (act[0] already packed!)
            if tid == 0 {
                if sub_b_qg {
                    unsafe { npu.wait_dense_begin_unpack() };
                } else {
                    unsafe { npu.clear_unpack_slot() };
                }
            }
            ctx.barrier();
            if gate.is_some() {
                unsafe {
                    npu.unpack_active_fused(
                        pf.qkv.p(n_a * att_w),
                        pf.qkv.p((pf.ub + n_a) * att_w),
                        tid,
                        nth,
                    );
                }
            } else if use_batch_qkv {
                unsafe {
                    npu.unpack_active_batch3(
                        pf.qkv.p(n_a * att_w),
                        att_w,
                        pf.kr.p(n_a * kvw),
                        kvw,
                        pf.vr.p(n_a * kvw),
                        kvw,
                        tid,
                        nth,
                    );
                }
            } else {
                unsafe {
                    npu.unpack_active_single(
                        pf.qkv.p(n_a * att_w),
                        att_w,
                        std::ptr::null(),
                        tid,
                        nth,
                    );
                }
            }
            ctx.barrier();
            if !unsafe { npu.finish_unpack_dense(tid) } {
                if let Some(g) = gate {
                    let fb_q = self.dense_cpu_at(
                        pf,
                        q,
                        n_a,
                        pf.xn.p(0),
                        None,
                        pf.qkv.p(0),
                        att_w,
                        std::ptr::null(),
                    );
                    let fb_g = self.dense_cpu_at(
                        pf,
                        g,
                        n_a,
                        pf.xn.p(0),
                        None,
                        pf.qkv.p(pf.ub * att_w),
                        att_w,
                        std::ptr::null(),
                    );
                    self.pf_dense(pf, ts, &[fb_q, fb_g], n_b);
                } else if use_batch_qkv {
                    let ats_fb = self.acts_of(&[q, k, v]);
                    for &at in &ats_fb {
                        let buf = self.act_buf(pf, at);
                        self.pf_quant_mat_range(
                            pf,
                            ts,
                            at,
                            pf.xn.p(0),
                            buf.p(0),
                            n_a,
                            n_b,
                            de,
                            tid,
                        );
                    }
                    ctx.barrier();
                    let fb_q = self.dense_cpu_at(
                        pf,
                        q,
                        n_a,
                        pf.xn.p(0),
                        None,
                        pf.qkv.p(0),
                        att_w,
                        std::ptr::null(),
                    );
                    let fb_k = self.dense_cpu_at(
                        pf,
                        k,
                        n_a,
                        pf.xn.p(0),
                        None,
                        pf.kr.p(0),
                        kvw,
                        std::ptr::null(),
                    );
                    let fb_v = self.dense_cpu_at(
                        pf,
                        v,
                        n_a,
                        pf.xn.p(0),
                        None,
                        pf.vr.p(0),
                        kvw,
                        std::ptr::null(),
                    );
                    self.pf_dense(pf, ts, &[fb_q, fb_k, fb_v], n_b);
                } else {
                    let fb_q = self.dense_cpu_at(
                        pf,
                        q,
                        n_a,
                        pf.xn.p(0),
                        None,
                        pf.qkv.p(0),
                        att_w,
                        std::ptr::null(),
                    );
                    self.pf_dense(pf, ts, &[fb_q], n_b);
                }
                ctx.barrier();
            }
            let sub_a = if tid == 0 {
                unsafe { npu.submit_active_dense(0) }
            } else {
                false
            };

            // ---- Overlap 3: HMX uA attn_output || CPU uB att_prep + uB pf_attention_tiled + pack uB attn_output (act[1]) ----
            self.pf_att_prep_range(pf, ts, l, n_a, n_b, p0 + n_a, tid, 0);
            ctx.barrier(); // uB K/V cache writes complete (uA already complete above!)
            self.pf_attention_tiled_range(pf, ts, l, n_a, n_b, p0 + n_a, tid, fa2_b, |t| {
                padded_n_kv(p0 + n_a + ((t / lub + 1) * lub).min(n_b) - 1, n_ctx)
            });
            if tid == 0 {
                unsafe { npu.dense_begin_pack(wout.ptr, 1, n_b) };
            }
            ctx.barrier();
            unsafe { npu.pack_active_slice(1, pf.o.p(n_a * att_w), tid, nth) };
            (sub_a, false)
        };

        // Wait & unpack uA attn_output + residual -> pf.x1[0..n_a]
        if tid == 0 {
            if sub_a_out {
                unsafe { npu.wait_dense_begin_unpack() };
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    tr.mark_hmx_dense_wait(npu.dsp_us_total());
                }
            } else {
                unsafe { npu.clear_unpack_slot() };
            }
        }
        ctx.barrier();
        unsafe { npu.unpack_active_single(pf.x1.p(0), de, pf.x.p(0), tid, nth) };
        ctx.barrier();
        if !unsafe { npu.finish_unpack_dense(tid) } {
            if ua_chained_attn {
                self.pf_materialize_cpu_q_range(pf, ts, 0, n_a, tid);
                ctx.barrier();
                self.pf_attention_tiled_range(pf, ts, l, 0, n_a, p0, tid, fa2_a, |t| {
                    padded_n_kv(p0 + ((t / lub + 1) * lub).min(n_a) - 1, n_ctx)
                });
                ctx.barrier();
            }
            if !wout.is_f32() {
                let at = wout.qtype().act();
                let buf = self.act_buf(pf, at);
                self.pf_quant_mat_range(pf, ts, at, pf.o.p(0), buf.p(0), 0, n_a, att_w, tid);
                ctx.barrier();
            }
            let fb = self.dense_cpu_at(pf, out, 0, pf.o.p(0), None, pf.x1.p(0), de, pf.x.p(0));
            self.pf_dense(pf, ts, &[fb], n_a);
            ctx.barrier();
        }

        // Per worker, run the disjoint CPU query range exactly once. Triple MoE
        // starts it at the first submitted uA wave. Dense and fallback paths
        // still complete it at the normal GPU join.
        let mid_done = std::cell::Cell::new(false);
        let run_cpu_mid = |ts: &mut PfThread| {
            if is_npu_hybrid_b && q_cpu_b > 0 && !mid_done.replace(true) {
                let cpu_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
                self.pf_attention_tiled_range(
                    pf,
                    ts,
                    l,
                    n_a + q_gpu_b,
                    q_cpu_b,
                    p0 + n_a + q_gpu_b,
                    tid,
                    fa2_b,
                    |t| {
                        padded_n_kv(
                            p0 + n_a + (((q_gpu_b + t) / lub + 1) * lub).min(n_b) - 1,
                            n_ctx,
                        )
                    },
                );
                if let (Some(tr), Some(c0)) = (pf_tracer_mut(pf, tid), cpu_t0) {
                    let dur = tr.now_us() - c0;
                    tr.record_span(
                        "cpu_attn_uB_mid",
                        "cpu",
                        PF_TRACE_LANE_CPU,
                        l,
                        c0,
                        dur,
                        Some(format!("\"q_cpu_b\":{q_cpu_b}")),
                    );
                }
            }
        };

        // Helper closure (vk_dual only):
        // - In Legacy mode (`!is_npu_hybrid_b`): run Oryon CPU tail `[q_gpu_b..n_b)` if `q_gpu_b < n_b`,
        //   wait Adreno `slot 1`, copy GPU rows, and pack HMX `uB attn_output` into `act[1]`.
        // - In Wave 10 `NpuHybrid` mode (`is_npu_hybrid_b`):
        //   1. If `q_cpu_b > 0` (Dense FFN 3-way!), run Oryon CPU middle slice `[q_gpu_b..hmx_start_b)`
        //      CONCURRENTLY with HMX `ffn_swiglu_uA` and Adreno `slot 1`!
        //   2. Wait Adreno `slot 1` (if `q_gpu_b > 0`) and copy `[0..q_gpu_b)` into `pf.o[n_a..n_a+q_gpu_b)`,
        //      leaving `act[1]` intact (it holds staged `uB` `Q/(Gate)` tail `[hmx_start_b..n_b)`!).
        let finish_vk_b_and_pack_out = |ctx: &mut Ctx, ts: &mut PfThread| {
            let ub_vk_ok = !force_vk_dual_cpu && q_gpu_b > 0 && crate::vk_attn::mt_slot_ok(1);
            if is_npu_hybrid_b {
                run_cpu_mid(ts);
                if ub_vk_ok && tid == 0 {
                    unsafe {
                        crate::vk_attn::mt_wait(1);
                    }
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_gpu_wait(1, Some(format!("\"q_gpu_b\":{q_gpu_b}")));
                    }
                }
                ctx.barrier();
                if ub_vk_ok && crate::vk_attn::mt_slot_ok(1) {
                    unsafe {
                        crate::vk_attn::mt_copy_out(
                            1,
                            q_gpu_b,
                            nh,
                            nkv,
                            pf.o.p(n_a * att_w),
                            tid,
                            nth,
                        );
                    }
                } else if q_gpu_b > 0 {
                    if ub_vk_ok {
                        sched::forbid_fallback("DualPipe Vulkan uB prefill retry");
                    }
                    // `pf_att_prep_range` skipped `q16`/`q8` for `[0..q_gpu_b)`; materialize lazily now.
                    self.pf_materialize_cpu_q_range(pf, ts, n_a, q_gpu_b, tid);
                    ctx.barrier();
                    let fa2_bg = pf.fa2 && padded_n_kv(p0 + n_a + q_gpu_b - 1, n_ctx) > pf.cap;
                    self.pf_attention_tiled_range(
                        pf,
                        ts,
                        l,
                        n_a,
                        q_gpu_b,
                        p0 + n_a,
                        tid,
                        fa2_bg,
                        |t| padded_n_kv(p0 + n_a + ((t / lub + 1) * lub).min(n_b) - 1, n_ctx),
                    );
                }
                return;
            }
            let ub_token_split = ub_vk_ok && q_gpu_b < n_b;
            if ub_token_split || (!ub_vk_ok && q_gpu_b == 0) {
                let cpu_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
                let n_cpu_b = n_b - q_gpu_b;
                self.pf_attention_tiled_range(
                    pf,
                    ts,
                    l,
                    n_a + q_gpu_b,
                    n_cpu_b,
                    p0 + n_a + q_gpu_b,
                    tid,
                    fa2_b,
                    |t| {
                        padded_n_kv(
                            p0 + n_a + (((q_gpu_b + t) / lub + 1) * lub).min(n_b) - 1,
                            n_ctx,
                        )
                    },
                );
                if let (Some(tr), Some(c0)) = (pf_tracer_mut(pf, tid), cpu_t0) {
                    let dur = tr.now_us() - c0;
                    tr.record_span(
                        "cpu_attn_uB_tail",
                        "cpu",
                        PF_TRACE_LANE_CPU,
                        l,
                        c0,
                        dur,
                        Some(format!("\"q_cpu_b\":{n_cpu_b}")),
                    );
                }
            }
            if ub_vk_ok && tid == 0 {
                unsafe {
                    crate::vk_attn::mt_wait(1);
                }
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    tr.mark_gpu_wait(1, Some(format!("\"q_gpu_b\":{q_gpu_b}")));
                }
            }
            ctx.barrier();
            if ub_vk_ok && crate::vk_attn::mt_slot_ok(1) {
                unsafe {
                    crate::vk_attn::mt_copy_out(1, q_gpu_b, nh, nkv, pf.o.p(n_a * att_w), tid, nth);
                }
            } else if q_gpu_b > 0 {
                if ub_vk_ok {
                    sched::forbid_fallback("DualPipe Vulkan uB prefill retry");
                }
                if !force_vk_dual_cpu {
                    // `pf_att_prep_range` skipped `q16`/`q8` for `[0..q_gpu_b)`; materialize lazily now.
                    self.pf_materialize_cpu_q_range(pf, ts, n_a, q_gpu_b, tid);
                    ctx.barrier();
                }
                if ub_token_split {
                    // GPU failed mid-flight: CPU already computed `[q_gpu_b..n_b)`, so fill `[0..q_gpu_b)`.
                    let fa2_bg = pf.fa2 && padded_n_kv(p0 + n_a + q_gpu_b - 1, n_ctx) > pf.cap;
                    self.pf_attention_tiled_range(
                        pf,
                        ts,
                        l,
                        n_a,
                        q_gpu_b,
                        p0 + n_a,
                        tid,
                        fa2_bg,
                        |t| padded_n_kv(p0 + n_a + ((t / lub + 1) * lub).min(n_b) - 1, n_ctx),
                    );
                } else {
                    self.pf_attention_tiled_range(pf, ts, l, n_a, n_b, p0 + n_a, tid, fa2_b, |t| {
                        padded_n_kv(p0 + n_a + ((t / lub + 1) * lub).min(n_b) - 1, n_ctx)
                    });
                }
            }
            if tid == 0 {
                unsafe { npu.dense_begin_pack(wout.ptr, 1, n_b) };
            }
            ctx.barrier();
            unsafe { npu.pack_active_slice(1, pf.o.p(n_a * att_w), tid, nth) };
        };

        // Wave 10 `NpuHybrid` helper: run Hexagon HMX `OXN_OP_ATTN` on `uB[q_gpu_b..n_b)` right
        // after `uA FFN` releases HMX, then submit `out_uB` (or fuse `Attn -> out_proj` in ONE
        // ioctl when `q_gpu_b == 0`). When `overlap_prep_next` is true and `q_gpu_b > 0`, overlaps
        // `pf_dual_prep_ua_qkv_pack(l + 1)` into `act[0]` CONCURRENTLY with HMX `npu_attn_uB`!
        // Returns `(sub_b_out, prep_next_already_done)`.
        let ub_chained_attn = std::cell::Cell::new(false);
        let run_npu_b_and_submit_out =
            |ctx: &mut Ctx, ts: &mut PfThread, overlap_prep_next: bool| -> (bool, bool) {
                ub_chained_attn.set(false);
                if !is_npu_hybrid_b {
                    let ok = if tid == 0 {
                        let dsp0 = npu.dsp_us_total();
                        let ok = unsafe { npu.submit_active_dense(1) };
                        if ok {
                            if let Some(tr) = pf_tracer_mut(pf, tid) {
                                tr.mark_hmx_dense_submit(l, "out_uB", dsp0);
                            }
                        }
                        ok
                    } else {
                        false
                    };
                    return (ok, false);
                }
                let Some(st_b) = npu.attn_staging_for(
                    wout.ptr,
                    1,
                    n_b - hmx_start_b,
                    p0 + n,
                    nh,
                    nkv,
                    hd,
                    gated,
                    self.npu_attn_kv_q8(npu),
                ) else {
                    // Mid-layer NPU fault (e.g. `ffn_swiglu_uA` overflowed FP16): cleanly run
                    // `[hmx_start_b..n_b)` on CPU and let `finish_b_out` run CPU `out_proj`!
                    let n_cpu_b = n_b - hmx_start_b;
                    self.pf_materialize_cpu_q_range(pf, ts, n_a + hmx_start_b, n_cpu_b, tid);
                    ctx.barrier();
                    self.pf_attention_tiled_range(
                        pf,
                        ts,
                        l,
                        n_a + hmx_start_b,
                        n_cpu_b,
                        p0 + n_a + hmx_start_b,
                        tid,
                        fa2_b,
                        |t| {
                            padded_n_kv(
                                p0 + n_a + (((hmx_start_b + t) / lub + 1) * lub).min(n_b) - 1,
                                n_ctx,
                            )
                        },
                    );
                    ctx.barrier();
                    return (false, false);
                };
                if hmx_start_b == 0 && npu.attn_out_proj_fits(wout.ptr, n_b, nh, hd) {
                    ub_chained_attn.set(true);
                    let ok = if tid == 0 {
                        let dsp0 = npu.dsp_us_total();
                        let ok = unsafe {
                            npu.submit_attn_and_out_proj(
                                wout.ptr,
                                st_b,
                                p0 + n,
                                p0 + n_a,
                                scale,
                                true,
                                gated,
                            )
                        };
                        if ok {
                            if let Some(tr) = pf_tracer_mut(pf, tid) {
                                tr.mark_hmx_dense_submit(l, "npu_attn_out_uB", dsp0);
                            }
                        }
                        ok
                    } else {
                        false
                    };
                    return (ok, false);
                }
                let sub_b_attn = if tid == 0 {
                    let dsp0 = npu.dsp_us_total();
                    let ok = unsafe {
                        npu.submit_attn(st_b, p0 + n, p0 + n_a + hmx_start_b, scale, true, gated)
                    };
                    if ok {
                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                            tr.mark_hmx_dense_submit(l, "npu_attn_uB", dsp0);
                        }
                    }
                    ok
                } else {
                    false
                };
                if overlap_prep_next {
                    // `act[0]` is 100% free while HMX runs `npu_attn_uB` (`act[1]` + `attn_kv` -> `out`)!
                    self.pf_dual_prep_ua_qkv_pack(ctx, pf, ts, npu, l + 1, n, n_a);
                }
                if tid == 0 {
                    if sub_b_attn {
                        unsafe { npu.wait_dense_begin_unpack() };
                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                            tr.mark_hmx_dense_wait(npu.dsp_us_total());
                        }
                    } else {
                        unsafe { npu.clear_unpack_slot() };
                    }
                }
                ctx.barrier();
                unsafe {
                    npu.unpack_active_attn_f16(pf.o.p((n_a + hmx_start_b) * att_w), tid, nth);
                }
                ctx.barrier();
                if !unsafe { npu.finish_unpack_dense(tid) } {
                    let n_cpu_b = n_b - hmx_start_b;
                    self.pf_materialize_cpu_q_range(pf, ts, n_a + hmx_start_b, n_cpu_b, tid);
                    ctx.barrier();
                    self.pf_attention_tiled_range(
                        pf,
                        ts,
                        l,
                        n_a + hmx_start_b,
                        n_cpu_b,
                        p0 + n_a + hmx_start_b,
                        tid,
                        fa2_b,
                        |t| {
                            padded_n_kv(
                                p0 + n_a + (((hmx_start_b + t) / lub + 1) * lub).min(n_b) - 1,
                                n_ctx,
                            )
                        },
                    );
                    ctx.barrier();
                }
                if tid == 0 {
                    unsafe { npu.dense_begin_pack(wout.ptr, 1, n_b) };
                }
                ctx.barrier();
                unsafe { npu.pack_active_slice(1, pf.o.p(n_a * att_w), tid, nth) };
                ctx.barrier();
                let ok = if tid == 0 {
                    let dsp0 = npu.dsp_us_total();
                    let ok = unsafe { npu.submit_active_dense(1) };
                    if ok {
                        if let Some(tr) = pf_tracer_mut(pf, tid) {
                            tr.mark_hmx_dense_submit(l, "out_uB", dsp0);
                        }
                    }
                    ok
                } else {
                    false
                };
                (ok, overlap_prep_next)
            };

        // Helper closure to finalize HMX uB attn_output + residual -> pf.x1[n_a..n]
        let finish_b_out = |ctx: &mut Ctx, ts: &mut PfThread, sub_b_out: bool| {
            if tid == 0 {
                if sub_b_out {
                    unsafe { npu.wait_dense_begin_unpack() };
                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                        tr.mark_hmx_dense_wait(npu.dsp_us_total());
                    }
                } else {
                    unsafe { npu.clear_unpack_slot() };
                }
            }
            ctx.barrier();
            unsafe {
                npu.unpack_active_single(pf.x1.p(n_a * de), de, pf.x.p(n_a * de), tid, nth);
            }
            ctx.barrier();
            if !unsafe { npu.finish_unpack_dense(tid) } {
                if ub_chained_attn.get() {
                    self.pf_materialize_cpu_q_range(pf, ts, n_a, n_b, tid);
                    ctx.barrier();
                    self.pf_attention_tiled_range(pf, ts, l, n_a, n_b, p0 + n_a, tid, fa2_b, |t| {
                        padded_n_kv(p0 + n_a + ((t / lub + 1) * lub).min(n_b) - 1, n_ctx)
                    });
                    ctx.barrier();
                }
                if !wout.is_f32() {
                    let at = wout.qtype().act();
                    let buf = self.act_buf(pf, at);
                    self.pf_quant_mat_range(pf, ts, at, pf.o.p(0), buf.p(0), n_a, n_b, att_w, tid);
                    ctx.barrier();
                }
                let fb =
                    self.dense_cpu_at(pf, out, n_a, pf.o.p(0), None, pf.x1.p(0), de, pf.x.p(0));
                self.pf_dense(pf, ts, &[fb], n_b);
                ctx.barrier();
            }
        };

        if !run_full_ffn {
            if vk_dual {
                finish_vk_b_and_pack_out(ctx, ts);
                ctx.barrier();
            }
            let (sub_b_out, _) = run_npu_b_and_submit_out(ctx, ts, false);
            finish_b_out(ctx, ts, sub_b_out);
            if last {
                self.pf_ffn(ctx, pf, ts, l, Rows { r0: n - 1, n: 1 });
            }
            return;
        }

        // ---- FFN of layer `l` ----
        // When `vk_dual` is active, Adreno GPU is ALREADY executing `uB` attention (slot 1)
        // asynchronously! Run the ENTIRE `uA` FFN (`post_norm -> Ffn::Dense / Ffn::Moe -> pf.x[0..n_a]`)
        // on Hexagon HMX + Oryon CPU CONCURRENTLY with Adreno `uB` attention, and when
        // `can_prefetch_next_hint` holds, pipeline `uA QKV(l+1) -> Adreno uA Attn(l+1)` right
        // underneath `uB FFN(l)` (Cross-Layer DualPipe Half-Step, W9-2)!
        if vk_dual {
            match &lt.ffn {
                Ffn::Dense(f) => {
                    let ff = d.ff_dense;
                    let wfg_ptr = self.ws.get(f.gate).ptr;
                    let wfu_ptr = self.ws.get(f.up).ptr;
                    let wfd = *self.ws.get(f.down);
                    let use_swiglu_down = npu
                        .swiglu_down_fits_static(wfg_ptr, wfu_ptr, wfd.ptr, n_a)
                        && npu.swiglu_down_fits_static(wfg_ptr, wfu_ptr, wfd.ptr, n_b);
                    if use_swiglu_down {
                        // Wave 9 (W9-3): Single-ioctl chained `OXN_GF_SWIGLU -> down` (`mid_act`
                        // in `sess.out`, keeping `act[1]` 100% free for concurrent uB out pack!).
                        self.pf_norm_act_sub(
                            pf,
                            ts,
                            &pf.x1,
                            0,
                            0,
                            n_a,
                            lt.post_norm,
                            &[],
                            0,
                            None,
                            tid,
                        );
                        if tid == 0 {
                            unsafe {
                                npu.swiglu_down_begin_pack(wfg_ptr, wfu_ptr, wfd.ptr, 0, n_a)
                            };
                        }
                        ctx.barrier();
                        unsafe { npu.pack_active_slice(0, pf.xn.p(0), tid, nth) };
                        ctx.barrier();
                        let sub_a_ffn = if tid == 0 {
                            let dsp0 = npu.dsp_us_total();
                            let ok = unsafe { npu.submit_active_dense(0) };
                            if ok {
                                if let Some(tr) = pf_tracer_mut(pf, tid) {
                                    tr.mark_hmx_dense_submit(l, "ffn_swiglu_uA", dsp0);
                                }
                            }
                            ok
                        } else {
                            false
                        };
                        // CONCURRENT with HMX uA ffn_swiglu_down (act[0] + sess.out):
                        // Wait Adreno uB (slot 1) -> copy pf.o[n_a..n] -> pack uB attn_output (act[1])!
                        finish_vk_b_and_pack_out(ctx, ts);
                        // Wait & unpack uA ffn_swiglu_down + residual -> pf.x[0..n_a] (barrier syncs act[1]!)
                        self.pf_dual_dense_swiglu_down_finish(
                            ctx, pf, ts, npu, f, 0, n_a, sub_a_ffn,
                        );
                        if tid == 0 {
                            pf.dual_prefetch_next
                                .store(can_prefetch_next_hint && !npu.is_failed(), Release);
                        }
                        ctx.barrier();
                        let prefetch_next = pf.dual_prefetch_next.load(Acquire);
                        let (sub_b_out, prep_next_done) =
                            run_npu_b_and_submit_out(ctx, ts, prefetch_next);
                        if prefetch_next {
                            // Cross-Layer DualPipe Half-Step:
                            // (5a) CONCURRENT with HMX uB out(l): prep & pack uA QKV(l+1) into act[0]!
                            if !prep_next_done {
                                self.pf_dual_prep_ua_qkv_pack(ctx, pf, ts, npu, l + 1, n, n_a);
                            }
                            // (5b) Finish HMX uB out(l) -> pf.x1[n_a..n] (barrier syncs act[0]!)
                            finish_b_out(ctx, ts, sub_b_out);
                            // (5c) Submit HMX uA QKV(l+1) (`act[0]`)!
                            let sub_next_ua_qg = if tid == 0 {
                                let dsp0 = npu.dsp_us_total();
                                let ok = unsafe { npu.submit_active_dense(0) };
                                if ok {
                                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                                        tr.mark_hmx_dense_submit(l + 1, "qkv_uA", dsp0);
                                    }
                                }
                                ok
                            } else {
                                false
                            };
                            // (6a) CONCURRENT with HMX uA QKV(l+1): uB post_norm(l) + pack uB swiglu_down(l) (`act[1]`)!
                            self.pf_norm_act_sub(
                                pf,
                                ts,
                                &pf.x1,
                                n_a,
                                n_a,
                                n_b,
                                lt.post_norm,
                                &[],
                                0,
                                None,
                                tid,
                            );
                            if tid == 0 {
                                unsafe {
                                    npu.swiglu_down_begin_pack(wfg_ptr, wfu_ptr, wfd.ptr, 1, n_b)
                                };
                            }
                            ctx.barrier();
                            unsafe { npu.pack_active_slice(1, pf.xn.p(n_a * de), tid, nth) };
                            // (6b) Wait & unpack HMX uA QKV(l+1) (barrier syncs act[1]!)
                            self.pf_dual_unpack_ua_qkv(
                                ctx,
                                pf,
                                ts,
                                npu,
                                l + 1,
                                n,
                                n_a,
                                sub_next_ua_qg,
                            );
                            // (6c) Submit HMX uB ffn_swiglu_down(l) (`act[1]` + `sess.out`)!
                            let sub_b_ffn = if tid == 0 {
                                let dsp0 = npu.dsp_us_total();
                                let ok = unsafe { npu.submit_active_dense(1) };
                                if ok {
                                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                                        tr.mark_hmx_dense_submit(l, "ffn_swiglu_uB", dsp0);
                                    }
                                }
                                ok
                            } else {
                                false
                            };
                            // (6d) CONCURRENT with HMX uB ffn_swiglu_down(l): launch Adreno uA Attn(l+1) [slot 0]
                            //      AND run Oryon CPU tail `[q_gpu_next..n_a)` in 3-way HMX || GPU || CPU overlap!
                            let (q_gpu_next, ua_prepared, ua_npu_staged_next, ua_cpu_next) = self
                                .pf_dual_launch_ua_vk_slot0(
                                    ctx,
                                    pf,
                                    ts,
                                    l + 1,
                                    n,
                                    n_a,
                                    p0,
                                    force_vk_dual_cpu,
                                );
                            let ran_tail = (!ua_npu_staged_next || ua_cpu_next)
                                && (ua_prepared || q_gpu_next == 0)
                                && q_gpu_next < n_a;
                            if ran_tail {
                                self.pf_dual_run_ua_cpu_tail(
                                    pf,
                                    ts,
                                    l + 1,
                                    q_gpu_next,
                                    n_a,
                                    p0,
                                    fa2_a,
                                    lub,
                                    tid,
                                );
                            }
                            // (6e) Wait & unpack HMX uB ffn_swiglu_down(l) + residual -> pf.x[n_a..n]!
                            self.pf_dual_dense_swiglu_down_finish(
                                ctx, pf, ts, npu, f, n_a, n_b, sub_b_ffn,
                            );
                            cross.ua_prelaunched = true;
                            cross.ua_vk_submitted = !force_vk_dual_cpu && q_gpu_next > 0;
                            cross.ua_q_gpu = q_gpu_next;
                            cross.ua_cpu_tail_done = ran_tail;
                            cross.ua_npu_staged = ua_npu_staged_next;
                        } else {
                            finish_b_out(ctx, ts, sub_b_out);
                            self.pf_norm_act_sub(
                                pf,
                                ts,
                                &pf.x1,
                                n_a,
                                n_a,
                                n_b,
                                lt.post_norm,
                                &[],
                                0,
                                None,
                                tid,
                            );
                            if tid == 0 {
                                unsafe {
                                    npu.swiglu_down_begin_pack(wfg_ptr, wfu_ptr, wfd.ptr, 1, n_b)
                                };
                            }
                            ctx.barrier();
                            unsafe { npu.pack_active_slice(1, pf.xn.p(n_a * de), tid, nth) };
                            ctx.barrier();
                            let sub_b_ffn = if tid == 0 {
                                let dsp0 = npu.dsp_us_total();
                                let ok = unsafe { npu.submit_active_dense(1) };
                                if ok {
                                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                                        tr.mark_hmx_dense_submit(l, "ffn_swiglu_uB", dsp0);
                                    }
                                }
                                ok
                            } else {
                                false
                            };
                            self.pf_dual_dense_swiglu_down_finish(
                                ctx, pf, ts, npu, f, n_a, n_b, sub_b_ffn,
                            );
                        }
                    } else {
                        // 1. uA post_norm + HMX uA ffn_gate+up (CONCURRENT with Adreno uB attention!)
                        self.pf_dual_dense_gate_up_half(
                            ctx,
                            pf,
                            ts,
                            npu,
                            f,
                            lt.post_norm,
                            0,
                            n_a,
                            0,
                        );
                        // 2. uA SwiGLU + pack & launch HMX uA ffn_down (act[0])
                        for t in share(pf, ts, n_a, 4, tid) {
                            unsafe {
                                ops::swiglu(
                                    pf.shg.s(t * ff..(t + 1) * ff),
                                    pf.shu.s(t * ff..(t + 1) * ff),
                                    pf.shh.s(t * ff..(t + 1) * ff),
                                );
                            }
                        }
                        if tid == 0 {
                            unsafe { npu.dense_begin_pack(wfd.ptr, 0, n_a) };
                        }
                        ctx.barrier();
                        unsafe { npu.pack_active_slice(0, pf.shh.p(0), tid, nth) };
                        ctx.barrier();
                        let sub_a_dn = if tid == 0 {
                            let dsp0 = npu.dsp_us_total();
                            let ok = unsafe { npu.submit_active_dense(0) };
                            if ok {
                                if let Some(tr) = pf_tracer_mut(pf, tid) {
                                    tr.mark_hmx_dense_submit(l, "ffn_dn_uA", dsp0);
                                }
                            }
                            ok
                        } else {
                            false
                        };
                        // 3. CONCURRENT with HMX uA ffn_down (act[0]):
                        //    Wait Adreno uB (slot 1) -> copy pf.o[n_a..n] -> pack uB attn_output (act[1])!
                        finish_vk_b_and_pack_out(ctx, ts);
                        // 4. Wait & unpack uA ffn_down + residual -> pf.x[0..n_a] (barrier syncs act[1]!)
                        self.pf_dual_dense_down_finish(ctx, pf, ts, npu, f, 0, n_a, sub_a_dn);
                        // Broadcast `prefetch_next` cleanly on `tid == 0` so all threads take the same path.
                        if tid == 0 {
                            pf.dual_prefetch_next
                                .store(can_prefetch_next_hint && !npu.is_failed(), Release);
                        }
                        ctx.barrier();
                        let prefetch_next = pf.dual_prefetch_next.load(Acquire);
                        // 5. Launch HMX uB attn_output (`act[1]`) (preceded by HMX `npu_attn_uB` in Hybrid)!
                        let (sub_b_out, prep_next_done) =
                            run_npu_b_and_submit_out(ctx, ts, prefetch_next);
                        if prefetch_next {
                            // Cross-Layer DualPipe Half-Step:
                            // (5a) CONCURRENT with HMX uB out(l): prep & pack uA QKV(l+1) into act[0]!
                            if !prep_next_done {
                                self.pf_dual_prep_ua_qkv_pack(ctx, pf, ts, npu, l + 1, n, n_a);
                            }
                            // (5b) Finish HMX uB out(l) -> pf.x1[n_a..n] (barrier syncs act[0]!)
                            finish_b_out(ctx, ts, sub_b_out);
                            // (5c) Submit HMX uA QKV(l+1) (`act[0]`)!
                            let sub_next_ua_qg = if tid == 0 {
                                let dsp0 = npu.dsp_us_total();
                                let ok = unsafe { npu.submit_active_dense(0) };
                                if ok {
                                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                                        tr.mark_hmx_dense_submit(l + 1, "qkv_uA", dsp0);
                                    }
                                }
                                ok
                            } else {
                                false
                            };
                            // (6a) CONCURRENT with HMX uA QKV(l+1): uB post_norm(l) + pack uB ffn_gate+up(l) (`act[1]`)!
                            self.pf_norm_act_sub(
                                pf,
                                ts,
                                &pf.x1,
                                n_a,
                                n_a,
                                n_b,
                                lt.post_norm,
                                &[],
                                0,
                                None,
                                tid,
                            );
                            if tid == 0 {
                                unsafe { npu.fused_begin_pack(wfg_ptr, wfu_ptr, 1, n_b) };
                            }
                            ctx.barrier();
                            unsafe { npu.pack_active_slice(1, pf.xn.p(n_a * de), tid, nth) };
                            // (6b) Wait & unpack HMX uA QKV(l+1) (barrier syncs act[1]!)
                            self.pf_dual_unpack_ua_qkv(
                                ctx,
                                pf,
                                ts,
                                npu,
                                l + 1,
                                n,
                                n_a,
                                sub_next_ua_qg,
                            );
                            // (6c) Submit HMX uB ffn_gate+up(l) (`act[1]`)!
                            let sub_b_gu = if tid == 0 {
                                let dsp0 = npu.dsp_us_total();
                                let ok = unsafe { npu.submit_active_dense(1) };
                                if ok {
                                    if let Some(tr) = pf_tracer_mut(pf, tid) {
                                        tr.mark_hmx_dense_submit(l, "ffn_gu_uB", dsp0);
                                    }
                                }
                                ok
                            } else {
                                false
                            };
                            // (6d) CONCURRENT with HMX uB ffn_gate+up(l): uA att_prep(l+1) + launch Adreno
                            //      uA Attn(l+1) [slot 0] + Oryon CPU tail `[q_gpu_next..n_a)` (3-way overlap)!
                            let (q_gpu_next, ua_prepared, ua_npu_staged_next, ua_cpu_next) = self
                                .pf_dual_launch_ua_vk_slot0(
                                    ctx,
                                    pf,
                                    ts,
                                    l + 1,
                                    n,
                                    n_a,
                                    p0,
                                    force_vk_dual_cpu,
                                );
                            let ran_tail = (!ua_npu_staged_next || ua_cpu_next)
                                && (ua_prepared || q_gpu_next == 0)
                                && q_gpu_next < n_a;
                            if ran_tail {
                                self.pf_dual_run_ua_cpu_tail(
                                    pf,
                                    ts,
                                    l + 1,
                                    q_gpu_next,
                                    n_a,
                                    p0,
                                    fa2_a,
                                    lub,
                                    tid,
                                );
                            }
                            // (6e) Finish HMX uB ffn_gate+up(l) + SwiGLU + HMX uB ffn_down(l)
                            //      100% OVERLAPPED with Adreno uA Attn(l+1) [slot 0]!
                            self.pf_dual_dense_gate_up_finish(
                                ctx, pf, ts, npu, f, n_a, n_b, sub_b_gu,
                            );
                            cross.ua_prelaunched = true;
                            cross.ua_vk_submitted = !force_vk_dual_cpu && q_gpu_next > 0;
                            cross.ua_q_gpu = q_gpu_next;
                            cross.ua_cpu_tail_done = ran_tail;
                            cross.ua_npu_staged = ua_npu_staged_next;
                        } else {
                            finish_b_out(ctx, ts, sub_b_out);
                            // 6. uB post_norm + HMX uB ffn_gate+up
                            self.pf_dual_dense_gate_up_half(
                                ctx,
                                pf,
                                ts,
                                npu,
                                f,
                                lt.post_norm,
                                n_a,
                                n_b,
                                1,
                            );
                        }
                        // 7. uB SwiGLU + pack, launch & finish HMX uB ffn_down + residual -> pf.x[n_a..n]
                        for tl in share(pf, ts, n_b, 4, tid) {
                            let t = n_a + tl;
                            unsafe {
                                ops::swiglu(
                                    pf.shg.s(t * ff..(t + 1) * ff),
                                    pf.shu.s(t * ff..(t + 1) * ff),
                                    pf.shh.s(t * ff..(t + 1) * ff),
                                );
                            }
                        }
                        if tid == 0 {
                            unsafe { npu.dense_begin_pack(wfd.ptr, 1, n_b) };
                        }
                        ctx.barrier();
                        unsafe { npu.pack_active_slice(1, pf.shh.p(n_a * ff), tid, nth) };
                        ctx.barrier();
                        let sub_b_dn = if tid == 0 {
                            let dsp0 = npu.dsp_us_total();
                            let ok = unsafe { npu.submit_active_dense(1) };
                            if ok {
                                if let Some(tr) = pf_tracer_mut(pf, tid) {
                                    tr.mark_hmx_dense_submit(l, "ffn_dn_uB", dsp0);
                                }
                            }
                            ok
                        } else {
                            false
                        };
                        self.pf_dual_dense_down_finish(ctx, pf, ts, npu, f, n_a, n_b, sub_b_dn);
                    }
                }
                Ffn::Moe(m) => {
                    let (ne, ku, ffe) = (d.n_expert, d.n_expert_used, d.ff_exp);
                    let wge = *self.ws.get(m.gate_exps);
                    let wue = *self.ws.get(m.up_exps);
                    let wde = *self.ws.get(m.down_exps);
                    let rat = wge.qtype().act();
                    let (Some(meta), Some(staging)) =
                        (npu.moe_layer_meta(l), npu.moe_staging_for_layer(l))
                    else {
                        finish_vk_b_and_pack_out(ctx, ts);
                        ctx.barrier();
                        let (sub_b_out, _) = run_npu_b_and_submit_out(ctx, ts, false);
                        finish_b_out(ctx, ts, sub_b_out);
                        self.pf_moe(ctx, pf, ts, l, Rows { r0: 0, n });
                        return;
                    };
                    const MAX_MOE_WAVES: usize = 24;
                    let banks = [staging.half_view(0), staging.half_view(1)];
                    let ctx_pos = p0 + n;
                    let dual_gather_ok = npu
                        .moe_gather_x_for(
                            n_a.max(n_b),
                            de,
                            ffe,
                            meta,
                            banks[0].x_slot,
                            banks[0].x_base,
                            banks[0].x_len.min(banks[1].x_len),
                        )
                        .is_some();
                    let gather_x_a = dual_gather_ok.then_some((banks[0].x_slot, banks[0].x_base));
                    let gather_x_b = dual_gather_ok.then_some((banks[1].x_slot, banks[1].x_base));

                    // 1. CONCURRENT with Adreno uB attention (slot 1):
                    //    uA post_norm + router + route + plan + HMX/CPU interleaved uA MoE waves!
                    let rt_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
                    self.pf_norm_act_sub(
                        pf,
                        ts,
                        &pf.x1,
                        0,
                        0,
                        n_a,
                        lt.post_norm,
                        &self.acts_of(&[m.router]),
                        0,
                        Some(rat),
                        tid,
                    );
                    ctx.barrier();
                    let router_a = self.dense_cpu_at(
                        pf,
                        m.router,
                        0,
                        pf.xn.p(0),
                        None,
                        pf.router.p(0),
                        ne,
                        std::ptr::null(),
                    );
                    self.pf_dense(pf, ts, &[router_a], n_a);
                    ctx.barrier();
                    self.pf_moe_route_range(pf, ts, l, 0, n_a, tid);
                    ctx.barrier();
                    if let (Some(tr), Some(r0)) = (pf_tracer_mut(pf, tid), rt_t0) {
                        let dur = tr.now_us() - r0;
                        tr.record_span("router_uA", "cpu", PF_TRACE_LANE_CPU, l, r0, dur, None);
                    }
                    if tid == 0 {
                        pf.npu_moe_pack_err[0].store(false, Relaxed);
                        pf.npu_moe_unpack_err[0].store(false, Relaxed);
                        pf.npu_moe_ok[0].store(false, Relaxed);
                        let active_a = self.pf_moe_build_order(pf, l, 0, n_a, 0, ku, ne);
                        // Safe to promote hot slots & reset layer window here: layer `l` has no in-flight HMX MoE call!
                        unsafe {
                            if let Some(hc) = npu.hot_cache_mut(l) {
                                hc.update_and_promote(
                                    &active_a,
                                    wge,
                                    wue,
                                    wde,
                                    npu.w4a8_host_bank(),
                                );
                            }
                        }
                        let hot_ref = unsafe { npu.hot_cache_ref(l) };
                        let win_ref = unsafe {
                            let mut w = npu.layer_window_mut(l);
                            if let Some(wb) = w.as_deref_mut() {
                                wb.prepare_layer(l);
                            }
                            w
                        };
                        let plan_a = crate::npu_prefill::plan_moe_waves_with_window(
                            n_a,
                            de,
                            ffe,
                            &active_a,
                            meta,
                            &banks,
                            hot_ref,
                            win_ref,
                            npu.moe_slab_supported(),
                            gather_x_a,
                            nth,
                            ctx_pos,
                            true,
                            MAX_MOE_WAVES,
                        );
                        unsafe { *pf.npu_moe_plans[0].get() = plan_a };
                    }
                    ctx.barrier();
                    let plan_a_opt = unsafe { &*pf.npu_moe_plans[0].get() };
                    let shared_x_a_ok = if let Some(plan_a) = plan_a_opt.as_ref() {
                        if plan_a.waves[0].gather_rows {
                            let ok = self.pf_moe_pack_shared_x(
                                ctx,
                                pf,
                                l,
                                banks[0].x_ptr as *mut u16,
                                0,
                                0,
                                n_a,
                                de,
                            );
                            if !ok && tid == 0 {
                                npu.latch_fault(
                                    "npu prefill: nonfinite/fp16-range MoE input".into(),
                                );
                                if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                                    wb.invalidate();
                                }
                            }
                            ok
                        } else {
                            true
                        }
                    } else {
                        false
                    };
                    let plan_a_use = plan_a_opt.as_ref().filter(|_| shared_x_a_ok);
                    let run_cpu_mid_ov = |_ctx: &mut Ctx, ts: &mut PfThread| run_cpu_mid(ts);
                    let last_a_rpc = if let Some(plan_a) = plan_a_use {
                        self.pf_moe_run_dual_waves(
                            ctx,
                            pf,
                            ts,
                            l,
                            npu,
                            banks,
                            plan_a,
                            0,
                            0,
                            n_a,
                            wge,
                            wue,
                            wde,
                            0,
                            WaveLaunch::default(),
                            if npu.triple_moe && is_npu_hybrid_b && q_cpu_b > 0 {
                                Some(&run_cpu_mid_ov)
                            } else {
                                None
                            },
                        )
                    } else {
                        let fb_a: Vec<(u32, u32)> = unsafe {
                            let off = pf.off.s(0..ne + 1);
                            (0..ne)
                                .filter(|&e| off[e + 1] > off[e])
                                .map(|e| (off[e + 1] - off[e], e as u32))
                                .collect()
                        };
                        self.pf_moe_run_cpu_subset(ctx, pf, ts, l, 0, &fb_a);
                        ctx.barrier();
                        self.pf_moe_run_cpu_shexp_range(ctx, pf, ts, l, 0, n_a);
                        ctx.barrier();
                        WaveLaunch::default()
                    };

                    // 2. CONCURRENT with HMX uA's last MoE wave:
                    //    Wait Adreno uB (slot 1) -> copy pf.o[n_a..n_a+q_gpu_b) (and pack `out_uB`
                    //    if `!is_npu_hybrid_b`; in Wave 10 `NpuHybrid`, `act[1]` holds `uB`'s Q/Gate
                    //    tail until HMX finishes `uA`'s last MoE wave!).
                    finish_vk_b_and_pack_out(ctx, ts);
                    ctx.barrier();
                    let (sub_b_out, prep_next_done, prefetch_next) = if !is_npu_hybrid_b {
                        let sub = if tid == 0 {
                            let dsp0 = npu.dsp_us_total();
                            let ok = unsafe { npu.submit_active_dense(1) };
                            if ok {
                                if let Some(tr) = pf_tracer_mut(pf, tid) {
                                    tr.mark_hmx_dense_submit(l, "out_uB", dsp0);
                                }
                            }
                            ok
                        } else {
                            false
                        };
                        // 3. CONCURRENT with HMX uB attn_output:
                        //    Unpack uA's last MoE wave + uA weighted sum + residual -> pf.x[0..n_a]!
                        if let Some(plan_a) = plan_a_use {
                            let last_w = plan_a.waves.len() - 1;
                            self.pf_moe_finish_wave(
                                ctx,
                                pf,
                                ts,
                                l,
                                npu,
                                banks[last_w % 2],
                                &plan_a.waves[last_w],
                                0,
                                0,
                                n_a,
                                de,
                                ne,
                                last_a_rpc,
                                true,
                            );
                        }
                        self.pf_moe_sum_residual_range(pf, ts, l, 0, 0, n_a, tid);
                        if tid == 0 {
                            pf.dual_prefetch_next
                                .store(can_prefetch_next_hint && !npu.is_failed(), Release);
                        }
                        ctx.barrier();
                        (sub, false, pf.dual_prefetch_next.load(Acquire))
                    } else {
                        // 3. Finish uA's last MoE wave + residual -> pf.x[0..n_a], then IMMEDIATELY
                        //    sweep `uB[q_gpu_b..n_b)` on Hexagon HMX (`npu_attn_uB` overlapped with
                        //    `pf_dual_prep_ua_qkv_pack(l+1)` into `act[0]`, or single-ioctl `npu_attn_out_uB`)!
                        if let Some(plan_a) = plan_a_use {
                            let last_w = plan_a.waves.len() - 1;
                            self.pf_moe_finish_wave(
                                ctx,
                                pf,
                                ts,
                                l,
                                npu,
                                banks[last_w % 2],
                                &plan_a.waves[last_w],
                                0,
                                0,
                                n_a,
                                de,
                                ne,
                                last_a_rpc,
                                true,
                            );
                        }
                        self.pf_moe_sum_residual_range(pf, ts, l, 0, 0, n_a, tid);
                        if tid == 0 {
                            pf.dual_prefetch_next
                                .store(can_prefetch_next_hint && !npu.is_failed(), Release);
                        }
                        ctx.barrier();
                        let pref = pf.dual_prefetch_next.load(Acquire);
                        let (sub, prep_done) = run_npu_b_and_submit_out(ctx, ts, pref);
                        (sub, prep_done, pref)
                    };

                    if prefetch_next {
                        // Cross-Layer DualPipe Half-Step (`uB MoE(l) || Adreno uA Attn(l+1)`):
                        // (4a) CONCURRENT with HMX uB out(l): prep & pack uA QKV(l+1) (`act[0]`)!
                        if !prep_next_done {
                            self.pf_dual_prep_ua_qkv_pack(ctx, pf, ts, npu, l + 1, n, n_a);
                        }
                        // (4b) Finish HMX uB out(l) -> pf.x1[n_a..n] (barrier syncs act[0]!)
                        finish_b_out(ctx, ts, sub_b_out);
                        // (4c) Submit HMX uA QKV(l+1) (`act[0]`)!
                        let sub_next_ua_qg = if tid == 0 {
                            let dsp0 = npu.dsp_us_total();
                            let ok = unsafe { npu.submit_active_dense(0) };
                            if ok {
                                if let Some(tr) = pf_tracer_mut(pf, tid) {
                                    tr.mark_hmx_dense_submit(l + 1, "qkv_uA", dsp0);
                                }
                            }
                            ok
                        } else {
                            false
                        };
                        // (5a) CONCURRENT with HMX uA QKV(l+1):
                        //      uB post_norm + router + route + plan (reusing layer `l` window ZERO-COPY!)
                        //      + pack uB Wave 0 into `banks[0]`!
                        let rtb_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
                        self.pf_norm_act_sub(
                            pf,
                            ts,
                            &pf.x1,
                            n_a,
                            n_a,
                            n_b,
                            lt.post_norm,
                            &self.acts_of(&[m.router]),
                            0,
                            Some(rat),
                            tid,
                        );
                        ctx.barrier();
                        let router_b = self.dense_cpu_at(
                            pf,
                            m.router,
                            n_a,
                            pf.xn.p(0),
                            None,
                            pf.router.p(0),
                            ne,
                            std::ptr::null(),
                        );
                        self.pf_dense(pf, ts, &[router_b], n_b);
                        ctx.barrier();
                        self.pf_moe_route_range(pf, ts, l, n_a, n_b, tid);
                        ctx.barrier();
                        if let (Some(tr), Some(r0)) = (pf_tracer_mut(pf, tid), rtb_t0) {
                            let dur = tr.now_us() - r0;
                            tr.record_span("router_uB", "cpu", PF_TRACE_LANE_CPU, l, r0, dur, None);
                        }
                        if tid == 0 {
                            pf.npu_moe_pack_err[1].store(false, Relaxed);
                            pf.npu_moe_unpack_err[1].store(false, Relaxed);
                            pf.npu_moe_ok[1].store(false, Relaxed);
                            let active_b = self.pf_moe_build_order(pf, l, n_a, n_b, 1, ku, ne);
                            let hot_ref = unsafe { npu.hot_cache_ref(l) };
                            let win_ref = unsafe { npu.layer_window_mut(l) };
                            let plan_b = crate::npu_prefill::plan_moe_waves_with_window(
                                n_b,
                                de,
                                ffe,
                                &active_b,
                                meta,
                                &banks,
                                hot_ref,
                                win_ref,
                                npu.moe_slab_supported(),
                                gather_x_b,
                                nth,
                                ctx_pos,
                                true,
                                MAX_MOE_WAVES,
                            );
                            unsafe { *pf.npu_moe_plans[1].get() = plan_b };
                        }
                        ctx.barrier();
                        let plan_b_opt = unsafe { &*pf.npu_moe_plans[1].get() };
                        let shared_x_b_ok = if let Some(plan_b) = plan_b_opt.as_ref() {
                            if plan_b.waves[0].gather_rows {
                                let ok = self.pf_moe_pack_shared_x(
                                    ctx,
                                    pf,
                                    l,
                                    banks[1].x_ptr as *mut u16,
                                    1,
                                    n_a,
                                    n_b,
                                    de,
                                );
                                if !ok && tid == 0 {
                                    npu.latch_fault(
                                        "npu prefill: nonfinite/fp16-range MoE input".into(),
                                    );
                                    if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                                        wb.invalidate();
                                    }
                                }
                                ok
                            } else {
                                true
                            }
                        } else {
                            false
                        };
                        let plan_b_use = plan_b_opt.as_ref().filter(|_| shared_x_b_ok);
                        if let Some(plan_b) = plan_b_use {
                            let w0 = &plan_b.waves[0];
                            self.pf_moe_pack_range(
                                pf,
                                tid,
                                banks[0],
                                w0,
                                1,
                                n_a,
                                de,
                                ku,
                                0..w0.tiles.len(),
                                0..w0.stage_list.len(),
                                0..w0.window_stage_list.len(),
                                wge,
                                wue,
                                wde,
                            );
                            if tid == 0 {
                                unsafe {
                                    self.pf_moe_write_wave_descs(
                                        pf,
                                        banks[0],
                                        w0,
                                        1,
                                        n_a,
                                        ku,
                                        0..w0.da,
                                        0,
                                    );
                                    if w0.args_b.is_some() {
                                        self.pf_moe_write_wave_descs(
                                            pf,
                                            banks[0],
                                            w0,
                                            1,
                                            n_a,
                                            ku,
                                            w0.da..w0.descs.len(),
                                            w0.d_off_b_rel as usize,
                                        );
                                    }
                                }
                            }
                        }
                        // (5b) Wait & unpack HMX uA QKV(l+1) (barrier syncs banks[0] pack too!)
                        self.pf_dual_unpack_ua_qkv(ctx, pf, ts, npu, l + 1, n, n_a, sub_next_ua_qg);
                        // (5c) Immediately launch HMX uB Wave 0(l) (already packed in banks[0]!)
                        let moe_sess = npu.moe_session_for_layer(l);
                        let ub_w0_rpc = if let Some(plan_b) = plan_b_use {
                            let w0 = &plan_b.waves[0];
                            if tid == 0 {
                                if pf.npu_moe_pack_err[1].load(Acquire) {
                                    if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                                        wb.invalidate();
                                    }
                                    WaveLaunch::default()
                                } else {
                                    npu.launch_staged_wave(moe_sess, w0)
                                }
                            } else {
                                WaveLaunch::default()
                            }
                        } else {
                            WaveLaunch::default()
                        };
                        // (5d) CONCURRENT with HMX uB Wave 0(l):
                        //      uA att_prep(l+1) + stage & launch Adreno uA Attn(l+1) [slot 0]!
                        let (q_gpu_next, _, ua_npu_staged_next, _) = self
                            .pf_dual_launch_ua_vk_slot0(
                                ctx,
                                pf,
                                ts,
                                l + 1,
                                n,
                                n_a,
                                p0,
                                force_vk_dual_cpu,
                            );
                        // (5e) Finish remaining uB MoE waves 1..W(l) + residual
                        //      100% OVERLAPPED with Adreno uA Attn(l+1) [slot 0]!
                        if let Some(plan_b) = plan_b_use {
                            let last_b_rpc = self.pf_moe_run_dual_waves(
                                ctx, pf, ts, l, npu, banks, plan_b, 1, n_a, n_b, wge, wue, wde, 1,
                                ub_w0_rpc, None,
                            );
                            let last_wb = plan_b.waves.len() - 1;
                            self.pf_moe_finish_wave(
                                ctx,
                                pf,
                                ts,
                                l,
                                npu,
                                banks[last_wb % 2],
                                &plan_b.waves[last_wb],
                                1,
                                n_a,
                                n_b,
                                de,
                                ne,
                                last_b_rpc,
                                true,
                            );
                        } else {
                            let fb_b: Vec<(u32, u32)> = unsafe {
                                let off = pf.off_b.s(0..ne + 1);
                                (0..ne)
                                    .filter(|&e| off[e + 1] > off[e])
                                    .map(|e| (off[e + 1] - off[e], e as u32))
                                    .collect()
                            };
                            self.pf_moe_run_cpu_subset(ctx, pf, ts, l, 1, &fb_b);
                            ctx.barrier();
                            self.pf_moe_run_cpu_shexp_range(ctx, pf, ts, l, n_a, n_b);
                            ctx.barrier();
                        }
                        self.pf_moe_sum_residual_range(pf, ts, l, 1, n_a, n_b, tid);
                        self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
                        cross.ua_prelaunched = true;
                        cross.ua_vk_submitted = !force_vk_dual_cpu && q_gpu_next > 0;
                        cross.ua_q_gpu = q_gpu_next;
                        cross.ua_cpu_tail_done = false;
                        cross.ua_npu_staged = ua_npu_staged_next;
                    } else {
                        // 4. Finish HMX uB attn_output + residual -> pf.x1[n_a..n]
                        finish_b_out(ctx, ts, sub_b_out);

                        // 5. uB post_norm + router + route + plan (reusing layer `l` window ZERO-COPY!)
                        let rtb_t0 = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
                        self.pf_norm_act_sub(
                            pf,
                            ts,
                            &pf.x1,
                            n_a,
                            n_a,
                            n_b,
                            lt.post_norm,
                            &self.acts_of(&[m.router]),
                            0,
                            Some(rat),
                            tid,
                        );
                        ctx.barrier();
                        let router_b = self.dense_cpu_at(
                            pf,
                            m.router,
                            n_a,
                            pf.xn.p(0),
                            None,
                            pf.router.p(0),
                            ne,
                            std::ptr::null(),
                        );
                        self.pf_dense(pf, ts, &[router_b], n_b);
                        ctx.barrier();
                        self.pf_moe_route_range(pf, ts, l, n_a, n_b, tid);
                        ctx.barrier();
                        if let (Some(tr), Some(r0)) = (pf_tracer_mut(pf, tid), rtb_t0) {
                            let dur = tr.now_us() - r0;
                            tr.record_span("router_uB", "cpu", PF_TRACE_LANE_CPU, l, r0, dur, None);
                        }
                        if tid == 0 {
                            pf.npu_moe_pack_err[1].store(false, Relaxed);
                            pf.npu_moe_unpack_err[1].store(false, Relaxed);
                            pf.npu_moe_ok[1].store(false, Relaxed);
                            let active_b = self.pf_moe_build_order(pf, l, n_a, n_b, 1, ku, ne);
                            let hot_ref = unsafe { npu.hot_cache_ref(l) };
                            let win_ref = unsafe { npu.layer_window_mut(l) };
                            let plan_b = crate::npu_prefill::plan_moe_waves_with_window(
                                n_b,
                                de,
                                ffe,
                                &active_b,
                                meta,
                                &banks,
                                hot_ref,
                                win_ref,
                                npu.moe_slab_supported(),
                                gather_x_b,
                                nth,
                                ctx_pos,
                                true,
                                MAX_MOE_WAVES,
                            );
                            unsafe { *pf.npu_moe_plans[1].get() = plan_b };
                        }
                        ctx.barrier();
                        let plan_b_opt = unsafe { &*pf.npu_moe_plans[1].get() };
                        let shared_x_b_ok = if let Some(plan_b) = plan_b_opt.as_ref() {
                            if plan_b.waves[0].gather_rows {
                                let ok = self.pf_moe_pack_shared_x(
                                    ctx,
                                    pf,
                                    l,
                                    banks[1].x_ptr as *mut u16,
                                    1,
                                    n_a,
                                    n_b,
                                    de,
                                );
                                if !ok && tid == 0 {
                                    npu.latch_fault(
                                        "npu prefill: nonfinite/fp16-range MoE input".into(),
                                    );
                                    if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                                        wb.invalidate();
                                    }
                                }
                                ok
                            } else {
                                true
                            }
                        } else {
                            false
                        };
                        if let Some(plan_b) = plan_b_opt.as_ref().filter(|_| shared_x_b_ok) {
                            let last_b_rpc = self.pf_moe_run_dual_waves(
                                ctx,
                                pf,
                                ts,
                                l,
                                npu,
                                banks,
                                plan_b,
                                1,
                                n_a,
                                n_b,
                                wge,
                                wue,
                                wde,
                                0,
                                WaveLaunch::default(),
                                None,
                            );
                            let last_wb = plan_b.waves.len() - 1;
                            self.pf_moe_finish_wave(
                                ctx,
                                pf,
                                ts,
                                l,
                                npu,
                                banks[last_wb % 2],
                                &plan_b.waves[last_wb],
                                1,
                                n_a,
                                n_b,
                                de,
                                ne,
                                last_b_rpc,
                                true,
                            );
                        } else {
                            let fb_b: Vec<(u32, u32)> = unsafe {
                                let off = pf.off_b.s(0..ne + 1);
                                (0..ne)
                                    .filter(|&e| off[e + 1] > off[e])
                                    .map(|e| (off[e + 1] - off[e], e as u32))
                                    .collect()
                            };
                            self.pf_moe_run_cpu_subset(ctx, pf, ts, l, 1, &fb_b);
                            ctx.barrier();
                            self.pf_moe_run_cpu_shexp_range(ctx, pf, ts, l, n_a, n_b);
                            ctx.barrier();
                        }
                        self.pf_moe_sum_residual_range(pf, ts, l, 1, n_a, n_b, tid);
                        self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
                    }
                }
            }
            return;
        }

        // ---- Non-`vk_dual` path: `act[1]` (`uB attn_output`) is already packed from Overlap 3 ----
        let sub_b_out = if tid == 0 {
            unsafe { npu.submit_active_dense(1) }
        } else {
            false
        };

        match &lt.ffn {
            Ffn::Dense(f) => {
                // Layer 0 dense FFN DualPipe overlap!
                let ff = d.ff_dense;
                let wfg_ptr = self.ws.get(f.gate).ptr;
                let wfu_ptr = self.ws.get(f.up).ptr;
                let wfd = *self.ws.get(f.down);
                let use_swiglu_down = npu.swiglu_down_fits_static(wfg_ptr, wfu_ptr, wfd.ptr, n_a)
                    && npu.swiglu_down_fits_static(wfg_ptr, wfu_ptr, wfd.ptr, n_b);
                if use_swiglu_down {
                    // Overlap 4: HMX uB attn_output (act[1]) || CPU uA post_norm + pack uA swiglu_down (act[0])
                    self.pf_norm_act_sub(
                        pf,
                        ts,
                        &pf.x1,
                        0,
                        0,
                        n_a,
                        lt.post_norm,
                        &[],
                        0,
                        None,
                        tid,
                    );
                    if tid == 0 {
                        unsafe { npu.swiglu_down_begin_pack(wfg_ptr, wfu_ptr, wfd.ptr, 0, n_a) };
                    }
                    ctx.barrier();
                    unsafe { npu.pack_active_slice(0, pf.xn.p(0), tid, nth) };
                    finish_b_out(ctx, ts, sub_b_out);
                    let sub_a_ffn = if tid == 0 {
                        unsafe { npu.submit_active_dense(0) }
                    } else {
                        false
                    };
                    // HMX uA ffn_swiglu_down (act[0] + sess.out) || CPU uB post_norm + pack uB swiglu_down (act[1])
                    self.pf_norm_act_sub(
                        pf,
                        ts,
                        &pf.x1,
                        n_a,
                        n_a,
                        n_b,
                        lt.post_norm,
                        &[],
                        0,
                        None,
                        tid,
                    );
                    if tid == 0 {
                        unsafe { npu.swiglu_down_begin_pack(wfg_ptr, wfu_ptr, wfd.ptr, 1, n_b) };
                    }
                    ctx.barrier();
                    unsafe { npu.pack_active_slice(1, pf.xn.p(n_a * de), tid, nth) };
                    self.pf_dual_dense_swiglu_down_finish(ctx, pf, ts, npu, f, 0, n_a, sub_a_ffn);
                    let sub_b_ffn = if tid == 0 {
                        unsafe { npu.submit_active_dense(1) }
                    } else {
                        false
                    };
                    self.pf_dual_dense_swiglu_down_finish(ctx, pf, ts, npu, f, n_a, n_b, sub_b_ffn);
                } else {
                    // Overlap 4: HMX uB attn_output || CPU uA post_norm + pack uA ffn_gate+up (act[0])
                    self.pf_norm_act_sub(
                        pf,
                        ts,
                        &pf.x1,
                        0,
                        0,
                        n_a,
                        lt.post_norm,
                        &[],
                        0,
                        None,
                        tid,
                    );
                    if tid == 0 {
                        unsafe { npu.fused_begin_pack(wfg_ptr, wfu_ptr, 0, n_a) };
                    }
                    ctx.barrier();
                    unsafe { npu.pack_active_slice(0, pf.xn.p(0), tid, nth) };
                    finish_b_out(ctx, ts, sub_b_out);
                    let sub_a_gu = if tid == 0 {
                        unsafe { npu.submit_active_dense(0) }
                    } else {
                        false
                    };
                    // HMX uA ffn_gate+up || CPU uB post_norm + pack uB ffn_gate+up (act[1])
                    self.pf_norm_act_sub(
                        pf,
                        ts,
                        &pf.x1,
                        n_a,
                        n_a,
                        n_b,
                        lt.post_norm,
                        &[],
                        0,
                        None,
                        tid,
                    );
                    if tid == 0 {
                        unsafe { npu.fused_begin_pack(wfg_ptr, wfu_ptr, 1, n_b) };
                    }
                    ctx.barrier();
                    unsafe { npu.pack_active_slice(1, pf.xn.p(n_a * de), tid, nth) };
                    if tid == 0 {
                        if sub_a_gu {
                            unsafe { npu.wait_dense_begin_unpack() };
                        } else {
                            unsafe { npu.clear_unpack_slot() };
                        }
                    }
                    ctx.barrier();
                    unsafe { npu.unpack_active_fused(pf.shg.p(0), pf.shu.p(0), tid, nth) };
                    ctx.barrier();
                    if !unsafe { npu.finish_unpack_dense(tid) } {
                        let ats = self.acts_of(&[f.gate, f.up]);
                        for &at in &ats {
                            let buf = self.act_buf(pf, at);
                            self.pf_quant_mat_range(
                                pf,
                                ts,
                                at,
                                pf.xn.p(0),
                                buf.p(0),
                                0,
                                n_a,
                                de,
                                tid,
                            );
                        }
                        ctx.barrier();
                        let fb_g = self.dense_cpu_at(
                            pf,
                            f.gate,
                            0,
                            pf.xn.p(0),
                            None,
                            pf.shg.p(0),
                            ff,
                            std::ptr::null(),
                        );
                        let fb_u = self.dense_cpu_at(
                            pf,
                            f.up,
                            0,
                            pf.xn.p(0),
                            None,
                            pf.shu.p(0),
                            ff,
                            std::ptr::null(),
                        );
                        self.pf_dense(pf, ts, &[fb_g, fb_u], n_a);
                        ctx.barrier();
                    }
                    let sub_b_gu = if tid == 0 {
                        unsafe { npu.submit_active_dense(1) }
                    } else {
                        false
                    };
                    // HMX uB ffn_gate+up || CPU uA SwiGLU + pack uA ffn_down (act[0])
                    for t in share(pf, ts, n_a, 4, tid) {
                        unsafe {
                            ops::swiglu(
                                pf.shg.s(t * ff..(t + 1) * ff),
                                pf.shu.s(t * ff..(t + 1) * ff),
                                pf.shh.s(t * ff..(t + 1) * ff),
                            );
                        }
                    }
                    if tid == 0 {
                        unsafe { npu.dense_begin_pack(wfd.ptr, 0, n_a) };
                    }
                    ctx.barrier();
                    unsafe { npu.pack_active_slice(0, pf.shh.p(0), tid, nth) };
                    if tid == 0 {
                        if sub_b_gu {
                            unsafe { npu.wait_dense_begin_unpack() };
                        } else {
                            unsafe { npu.clear_unpack_slot() };
                        }
                    }
                    ctx.barrier();
                    unsafe {
                        npu.unpack_active_fused(pf.shg.p(n_a * ff), pf.shu.p(n_a * ff), tid, nth);
                    }
                    ctx.barrier();
                    if !unsafe { npu.finish_unpack_dense(tid) } {
                        let ats = self.acts_of(&[f.gate, f.up]);
                        for &at in &ats {
                            let buf = self.act_buf(pf, at);
                            self.pf_quant_mat_range(
                                pf,
                                ts,
                                at,
                                pf.xn.p(0),
                                buf.p(0),
                                n_a,
                                n_b,
                                de,
                                tid,
                            );
                        }
                        ctx.barrier();
                        let fb_g = self.dense_cpu_at(
                            pf,
                            f.gate,
                            n_a,
                            pf.xn.p(0),
                            None,
                            pf.shg.p(0),
                            ff,
                            std::ptr::null(),
                        );
                        let fb_u = self.dense_cpu_at(
                            pf,
                            f.up,
                            n_a,
                            pf.xn.p(0),
                            None,
                            pf.shu.p(0),
                            ff,
                            std::ptr::null(),
                        );
                        self.pf_dense(pf, ts, &[fb_g, fb_u], n_b);
                        ctx.barrier();
                    }
                    let sub_a_dn = if tid == 0 {
                        unsafe { npu.submit_active_dense(0) }
                    } else {
                        false
                    };
                    // HMX uA ffn_down || CPU uB SwiGLU + pack uB ffn_down (act[1])
                    for tl in share(pf, ts, n_b, 4, tid) {
                        let t = n_a + tl;
                        unsafe {
                            ops::swiglu(
                                pf.shg.s(t * ff..(t + 1) * ff),
                                pf.shu.s(t * ff..(t + 1) * ff),
                                pf.shh.s(t * ff..(t + 1) * ff),
                            );
                        }
                    }
                    if tid == 0 {
                        unsafe { npu.dense_begin_pack(wfd.ptr, 1, n_b) };
                    }
                    ctx.barrier();
                    unsafe { npu.pack_active_slice(1, pf.shh.p(n_a * ff), tid, nth) };
                    self.pf_dual_dense_down_finish(ctx, pf, ts, npu, f, 0, n_a, sub_a_dn);
                    let sub_b_dn = if tid == 0 {
                        unsafe { npu.submit_active_dense(1) }
                    } else {
                        false
                    };
                    self.pf_dual_dense_down_finish(ctx, pf, ts, npu, f, n_a, n_b, sub_b_dn);
                }
            }
            Ffn::Moe(m) => {
                let (ne, ku, ffe) = (d.n_expert, d.n_expert_used, d.ff_exp);
                let wge = *self.ws.get(m.gate_exps);
                let wue = *self.ws.get(m.up_exps);
                let wde = *self.ws.get(m.down_exps);
                let rat = wge.qtype().act();
                let (Some(meta), Some(staging)) =
                    (npu.moe_layer_meta(l), npu.moe_staging_for_layer(l))
                else {
                    // Layer not supported on NPU MoE (e.g. Q6K on legacy v0.4.1 skel): run CPU MoE.
                    finish_b_out(ctx, ts, sub_b_out);
                    self.pf_moe(ctx, pf, ts, l, Rows { r0: 0, n });
                    return;
                };
                const MAX_MOE_WAVES: usize = 24;
                let banks = [staging.half_view(0), staging.half_view(1)];
                let ctx_pos = p0 + n;
                let dual_gather_ok = npu
                    .moe_gather_x_for(
                        n_a.max(n_b),
                        de,
                        ffe,
                        meta,
                        banks[0].x_slot,
                        banks[0].x_base,
                        banks[0].x_len.min(banks[1].x_len),
                    )
                    .is_some();
                let gather_x_a = dual_gather_ok.then_some((banks[0].x_slot, banks[0].x_base));
                let gather_x_b = dual_gather_ok.then_some((banks[1].x_slot, banks[1].x_base));

                // ---- Overlap 4: HMX uB attn_output || CPU uA post_norm + router + routing + pack uA Wave 0 (bank 0) ----
                self.pf_norm_act_sub(
                    pf,
                    ts,
                    &pf.x1,
                    0,
                    0,
                    n_a,
                    lt.post_norm,
                    &self.acts_of(&[m.router]),
                    0,
                    Some(rat),
                    tid,
                );
                ctx.barrier();
                let router_a = self.dense_cpu_at(
                    pf,
                    m.router,
                    0,
                    pf.xn.p(0),
                    None,
                    pf.router.p(0),
                    ne,
                    std::ptr::null(),
                );
                self.pf_dense(pf, ts, &[router_a], n_a);
                ctx.barrier();
                self.pf_moe_route_range(pf, ts, l, 0, n_a, tid);
                ctx.barrier();
                if tid == 0 {
                    pf.npu_moe_pack_err[0].store(false, Relaxed);
                    pf.npu_moe_unpack_err[0].store(false, Relaxed);
                    pf.npu_moe_ok[0].store(false, Relaxed);
                    let active_a = self.pf_moe_build_order(pf, l, 0, n_a, 0, ku, ne);
                    // Safe to promote hot slots here: layer `l` has no in-flight HMX MoE call!
                    unsafe {
                        if let Some(hc) = npu.hot_cache_mut(l) {
                            hc.update_and_promote(&active_a, wge, wue, wde, npu.w4a8_host_bank());
                        }
                    }
                    let hot_ref = unsafe { npu.hot_cache_ref(l) };
                    let win_ref = unsafe {
                        let mut w = npu.layer_window_mut(l);
                        if let Some(wb) = w.as_deref_mut() {
                            wb.prepare_layer(l);
                        }
                        w
                    };
                    let plan_a = crate::npu_prefill::plan_moe_waves_with_window(
                        n_a,
                        de,
                        ffe,
                        &active_a,
                        meta,
                        &banks,
                        hot_ref,
                        win_ref,
                        npu.moe_slab_supported(),
                        gather_x_a,
                        nth,
                        ctx_pos,
                        true,
                        MAX_MOE_WAVES,
                    );
                    unsafe { *pf.npu_moe_plans[0].get() = plan_a };
                }
                ctx.barrier();
                let plan_a_opt = unsafe { &*pf.npu_moe_plans[0].get() };
                let shared_x_a_ok = if let Some(plan_a) = plan_a_opt.as_ref() {
                    if plan_a.waves[0].gather_rows {
                        let ok = self.pf_moe_pack_shared_x(
                            ctx,
                            pf,
                            l,
                            banks[0].x_ptr as *mut u16,
                            0,
                            0,
                            n_a,
                            de,
                        );
                        if !ok && tid == 0 {
                            npu.latch_fault("npu prefill: nonfinite/fp16-range MoE input".into());
                            if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                                wb.invalidate();
                            }
                        }
                        ok
                    } else {
                        true
                    }
                } else {
                    false
                };
                let plan_a_use = plan_a_opt.as_ref().filter(|_| shared_x_a_ok);
                if let Some(plan_a) = plan_a_use {
                    let w0 = &plan_a.waves[0];
                    self.pf_moe_pack_range(
                        pf,
                        tid,
                        banks[0],
                        w0,
                        0,
                        0,
                        de,
                        ku,
                        0..w0.tiles.len(),
                        0..w0.stage_list.len(),
                        0..w0.window_stage_list.len(),
                        wge,
                        wue,
                        wde,
                    );
                    if tid == 0 {
                        unsafe {
                            self.pf_moe_write_wave_descs(pf, banks[0], w0, 0, 0, ku, 0..w0.da, 0);
                            if w0.args_b.is_some() {
                                self.pf_moe_write_wave_descs(
                                    pf,
                                    banks[0],
                                    w0,
                                    0,
                                    0,
                                    ku,
                                    w0.da..w0.descs.len(),
                                    w0.d_off_b_rel as usize,
                                );
                            }
                        }
                    }
                }
                // Finish HMX uB attn_output before launching HMX uA MoE (keeps DSP queue ordered).
                finish_b_out(ctx, ts, sub_b_out);

                // ---- Overlap 5: HMX uA MoE (1..=24 waves across banks[0..1]) || CPU interleaved cold MoE + uB prep ----
                let moe_sess = npu.moe_session_for_layer(l);
                let n_waves_a = plan_a_use.map_or(0, |p| p.waves.len());
                let last_a_rpc = if let Some(plan_a) = plan_a_use {
                    let w0 = &plan_a.waves[0];
                    let w0_rpc = if tid == 0 && !pf.npu_moe_pack_err[0].load(Acquire) {
                        npu.launch_staged_wave(moe_sess, w0)
                    } else {
                        WaveLaunch::default()
                    };
                    self.pf_moe_run_dual_waves(
                        ctx, pf, ts, l, npu, banks, plan_a, 0, 0, n_a, wge, wue, wde, 1, w0_rpc,
                        None,
                    )
                } else {
                    WaveLaunch::default()
                };

                // CPU uB post_norm + router + routing + pack into the FREE bank `b0_ub = n_waves_a % 2`
                // while HMX runs uA's last wave on `banks[1 - b0_ub]`!
                let b0_ub = n_waves_a % 2;
                let ub_views = [banks[b0_ub], banks[1 - b0_ub]];
                let tails = moe_tail_ranges(n_a, n_b, npu.triple_moe, npu.min_rows());
                let rt_tail = pf_tracer_mut(pf, tid).map(|tr| tr.now_us());
                self.pf_route_tail(ctx, pf, ts, l, tails[0]);
                if let (Some(tr), Some(r0)) = (pf_tracer_mut(pf, tid), rt_tail) {
                    let dur = tr.now_us() - r0;
                    tr.record_span("router_uB", "cpu", PF_TRACE_LANE_CPU, l, r0, dur, None);
                }
                for (part, Rows { r0: offset, n: n_b }) in tails.into_iter().enumerate() {
                    if n_b == 0 {
                        break;
                    }
                    if tid == 0 {
                        pf.npu_moe_pack_err[1].store(false, Relaxed);
                        pf.npu_moe_unpack_err[1].store(false, Relaxed);
                        pf.npu_moe_ok[1].store(false, Relaxed);
                        let active_b = self.pf_moe_build_order(pf, l, offset, n_b, 1, ku, ne);
                        // Read-only hot_ref: NEVER mutate hot slots while uA is in-flight!
                        let hot_ref = unsafe { npu.hot_cache_ref(l) };
                        let win_ref = unsafe { npu.layer_window_mut(l) };
                        let plan_b = crate::npu_prefill::plan_moe_waves_with_window(
                            n_b,
                            de,
                            ffe,
                            &active_b,
                            meta,
                            &ub_views,
                            hot_ref,
                            win_ref,
                            npu.moe_slab_supported(),
                            gather_x_b,
                            nth,
                            ctx_pos,
                            true,
                            MAX_MOE_WAVES,
                        );
                        unsafe { *pf.npu_moe_plans[1].get() = plan_b };
                    }
                    ctx.barrier();
                    let plan_b_opt = unsafe { &*pf.npu_moe_plans[1].get() };
                    let shared_x_b_ok = if let Some(plan_b) = plan_b_opt.as_ref() {
                        if plan_b.waves[0].gather_rows {
                            let ok = self.pf_moe_pack_shared_x(
                                ctx,
                                pf,
                                l,
                                banks[1].x_ptr as *mut u16,
                                1,
                                offset,
                                n_b,
                                de,
                            );
                            if !ok && tid == 0 {
                                npu.latch_fault(
                                    "npu prefill: nonfinite/fp16-range MoE input".into(),
                                );
                                if let Some(wb) = unsafe { npu.layer_window_mut(l) } {
                                    wb.invalidate();
                                }
                            }
                            ok
                        } else {
                            true
                        }
                    } else {
                        false
                    };
                    let plan_b_use = plan_b_opt.as_ref().filter(|_| shared_x_b_ok);
                    let ub_w0_rpc = if let Some(plan_b) = plan_b_use {
                        // Queue uB Wave 0 immediately behind uA on `npu-rpc` (ZERO gap on Hexagon HMX!)
                        self.pf_moe_pack_and_launch_wave(
                            ctx,
                            pf,
                            l,
                            npu,
                            ub_views[0],
                            &plan_b.waves[0],
                            1,
                            offset,
                            de,
                            ku,
                            wge,
                            wue,
                            wde,
                            true,
                            false,
                            false,
                        )
                    } else {
                        WaveLaunch::default()
                    };

                    if part == 0 {
                        // ---- Overlap 6: HMX uB Wave 0 (ub_views[0]) || CPU unpack uA's last wave (ub_views[1]) + uA residual + uB Wave 1 (ub_views[1]) ----
                        if let Some(plan_a) = plan_a_use {
                            let last_w = n_waves_a - 1;
                            self.pf_moe_finish_wave(
                                ctx,
                                pf,
                                ts,
                                l,
                                npu,
                                banks[last_w % 2],
                                &plan_a.waves[last_w],
                                0,
                                0,
                                n_a,
                                de,
                                ne,
                                last_a_rpc,
                                true,
                            );
                        } else {
                            let fb_a: Vec<(u32, u32)> = unsafe {
                                let off = pf.off.s(0..ne + 1);
                                (0..ne)
                                    .filter(|&e| off[e + 1] > off[e])
                                    .map(|e| (off[e + 1] - off[e], e as u32))
                                    .collect()
                            };
                            self.pf_moe_run_cpu_subset(ctx, pf, ts, l, 0, &fb_a);
                            ctx.barrier();
                            self.pf_moe_run_cpu_shexp_range(ctx, pf, ts, l, 0, n_a);
                            ctx.barrier();
                        }
                        // uA weighted sum + residual -> pf.x[0..n_a], overlapped with HMX uB MoE!
                        self.pf_moe_sum_residual_range(pf, ts, l, 0, 0, n_a, tid);
                    }
                    // Multi-wave uB: `ub_views[1]` is now FREE! Ping-pong Waves 1..n_waves_b with
                    // interleaved CPU cold experts across `ub_views[0..1]`.
                    if let Some(plan_b) = plan_b_use {
                        let last_b_rpc = self.pf_moe_run_dual_waves(
                            ctx, pf, ts, l, npu, ub_views, plan_b, 1, offset, n_b, wge, wue, wde,
                            1, ub_w0_rpc, None,
                        );
                        if part == 0 && tails[1].n > 0 {
                            self.pf_route_tail(ctx, pf, ts, l, tails[1]);
                        }
                        let last_wb = plan_b.waves.len() - 1;
                        self.pf_moe_finish_wave(
                            ctx,
                            pf,
                            ts,
                            l,
                            npu,
                            ub_views[last_wb % 2],
                            &plan_b.waves[last_wb],
                            1,
                            offset,
                            n_b,
                            de,
                            ne,
                            last_b_rpc,
                            true,
                        );
                    } else {
                        let fb_b: Vec<(u32, u32)> = unsafe {
                            let off = pf.off_b.s(0..ne + 1);
                            (0..ne)
                                .filter(|&e| off[e + 1] > off[e])
                                .map(|e| (off[e + 1] - off[e], e as u32))
                                .collect()
                        };
                        self.pf_moe_run_cpu_subset(ctx, pf, ts, l, 1, &fb_b);
                        ctx.barrier();
                        self.pf_moe_run_cpu_shexp_range(ctx, pf, ts, l, offset, n_b);
                        ctx.barrier();
                        if part == 0 && tails[1].n > 0 {
                            self.pf_route_tail(ctx, pf, ts, l, tails[1]);
                        }
                    }
                    self.pf_moe_sum_residual_range(pf, ts, l, 1, offset, n_b, tid);
                    self.bar(ctx, pf, PH_MOE_SUM_RESIDUAL);
                }
            }
        }
    }

    /// DualPipe helper: run `post_norm` + fused HMX `ffn_gate+up` (with CPU fallback) for
    /// microbatch `[t_off..t_off+n_sub)` using activation staging slot `act_buf_id`.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_dual_dense_gate_up_half(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        npu: &crate::npu_prefill::Prefill,
        f: &crate::plan::DenseFfn,
        post_norm: crate::plan::Tid,
        t_off: usize,
        n_sub: usize,
        act_buf_id: usize,
    ) {
        let d = &self.plan.desc;
        let de = d.n_embd;
        let (tid, nth) = (ctx.tid, pf.nth);
        let wfg_ptr = self.ws.get(f.gate).ptr;
        let wfu_ptr = self.ws.get(f.up).ptr;
        self.pf_norm_act_sub(
            pf,
            ts,
            &pf.x1,
            t_off,
            t_off,
            n_sub,
            post_norm,
            &[],
            0,
            None,
            tid,
        );
        if tid == 0 {
            unsafe { npu.fused_begin_pack(wfg_ptr, wfu_ptr, act_buf_id, n_sub) };
        }
        ctx.barrier();
        unsafe { npu.pack_active_slice(act_buf_id, pf.xn.p(t_off * de), tid, nth) };
        ctx.barrier();
        let sub_gu = if tid == 0 {
            let dsp0 = npu.dsp_us_total();
            let ok = unsafe { npu.submit_active_dense(act_buf_id) };
            if ok {
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    tr.mark_hmx_dense_submit(
                        0,
                        if t_off == 0 { "ffn_gu_uA" } else { "ffn_gu_uB" },
                        dsp0,
                    );
                }
            }
            ok
        } else {
            false
        };
        self.pf_dual_dense_gate_up_finish(ctx, pf, ts, npu, f, t_off, n_sub, sub_gu);
    }

    /// DualPipe helper: await & unpack W9-3 chained `OXN_GF_SWIGLU -> down` + residual
    /// (`pf.x1 -> pf.x`), falling back to full CPU dense FFN over `[t_off..t_off+n_sub)` on fault.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_dual_dense_swiglu_down_finish(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        npu: &crate::npu_prefill::Prefill,
        f: &crate::plan::DenseFfn,
        t_off: usize,
        n_sub: usize,
        sub_ffn: bool,
    ) {
        let de = self.plan.desc.n_embd;
        let (tid, nth) = (ctx.tid, pf.nth);
        if tid == 0 {
            if sub_ffn {
                unsafe { npu.wait_dense_begin_unpack() };
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    tr.mark_hmx_dense_wait(npu.dsp_us_total());
                }
            } else {
                unsafe { npu.clear_unpack_slot() };
            }
        }
        ctx.barrier();
        unsafe {
            npu.unpack_active_single(pf.x.p(t_off * de), de, pf.x1.p(t_off * de), tid, nth);
        }
        ctx.barrier();
        if !unsafe { npu.finish_unpack_dense(tid) } {
            self.pf_dense_ffn_cpu_range(ctx, pf, ts, f, t_off, n_sub, true);
        }
    }

    /// DualPipe helper: await & unpack HMX `ffn_down` + residual (`pf.x1 -> pf.x`, with CPU
    /// fallback) for microbatch `[t_off..t_off+n_sub)`.
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_dual_dense_down_finish(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        npu: &crate::npu_prefill::Prefill,
        f: &crate::plan::DenseFfn,
        t_off: usize,
        n_sub: usize,
        sub_dn: bool,
    ) {
        let d = &self.plan.desc;
        let (de, ff) = (d.n_embd, d.ff_dense);
        let (tid, nth) = (ctx.tid, pf.nth);
        let wfd = *self.ws.get(f.down);
        if tid == 0 {
            if sub_dn {
                unsafe { npu.wait_dense_begin_unpack() };
                if let Some(tr) = pf_tracer_mut(pf, tid) {
                    tr.mark_hmx_dense_wait(npu.dsp_us_total());
                }
            } else {
                unsafe { npu.clear_unpack_slot() };
            }
        }
        ctx.barrier();
        unsafe {
            npu.unpack_active_single(pf.x.p(t_off * de), de, pf.x1.p(t_off * de), tid, nth);
        }
        ctx.barrier();
        if !unsafe { npu.finish_unpack_dense(tid) } {
            if !wfd.is_f32() {
                let at = wfd.qtype().act();
                self.pf_quant_mat_range(
                    pf,
                    ts,
                    at,
                    pf.shh.p(0),
                    pf.sh_act.p(0),
                    t_off,
                    n_sub,
                    ff,
                    tid,
                );
                ctx.barrier();
            }
            let fb = self.dense_cpu_at(
                pf,
                f.down,
                t_off,
                pf.shh.p(0),
                (!wfd.is_f32()).then_some(pf.sh_act.p(0) as *const u8),
                pf.x.p(0),
                de,
                pf.x1.p(0),
            );
            self.pf_dense(pf, ts, &[fb], n_sub);
            ctx.barrier();
        }
    }

    /// Launch the first two banks, run the CPU tail once, then reclaim banks
    /// for subsequent waves. Wave zero may already be in flight.
    /// Returns the RPC count of the still-in-flight final wave (`n_waves - 1`).
    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn pf_moe_run_dual_waves(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        npu: &crate::npu_prefill::Prefill,
        views: [crate::npu_prefill::MoeStagingView; 2],
        plan: &crate::npu_prefill::MoeMultiWavePlan,
        slot_idx: usize,
        t_off: usize,
        n_sub: usize,
        wge: WeightRef,
        wue: WeightRef,
        wde: WeightRef,
        start_w: usize,
        wave0_rpc: WaveLaunch,
        mut overlap: Option<DualOverlapFn<'_>>,
    ) -> WaveLaunch {
        const MAX_MOE_WAVES: usize = 24;
        let d = &self.plan.desc;
        let (de, ne, ku) = (d.n_embd, d.n_expert, d.n_expert_used);
        let n_waves = plan.waves.len();
        debug_assert!((1..=MAX_MOE_WAVES).contains(&n_waves));
        let n_cpu = plan.cpu_experts.len();
        let run_tail = |ctx: &mut Ctx, ts: &mut PfThread| {
            let tail_t0 = pf_tracer_mut(pf, ctx.tid).map(|tr| tr.now_us());
            self.pf_moe_run_cpu_subset(ctx, pf, ts, l, slot_idx, &plan.cpu_experts);
            if let (Some(tr), Some(t0)) = (pf_tracer_mut(pf, ctx.tid), tail_t0) {
                let dur = tr.now_us() - t0;
                tr.record_span(
                    "moe_tail",
                    "cpu",
                    PF_TRACE_LANE_CPU,
                    l,
                    t0,
                    dur,
                    Some(format!("\"n_cpu_ex\":{}", n_cpu)),
                );
            }
        };
        let mut rpcs = [WaveLaunch::default(); MAX_MOE_WAVES];
        rpcs[0] = wave0_rpc;
        for w in start_w..n_waves {
            if w >= 2 {
                let prev_w = w - 2;
                self.pf_moe_finish_wave(
                    ctx,
                    pf,
                    ts,
                    l,
                    npu,
                    views[prev_w % 2],
                    &plan.waves[prev_w],
                    slot_idx,
                    t_off,
                    n_sub,
                    de,
                    ne,
                    rpcs[prev_w],
                    false,
                );
            }
            // Pair only local, disjoint banks. An already submitted wave 0
            // (start_w == 1) must be drained before repacking bank zero.
            let session = npu.moe_session_for_layer(l);
            let first = w - (w - start_w) % 2;
            let pair = npu.resident_moe && first + 1 < n_waves && npu.moe_pass_enabled(session);
            // Only the second single-table wave in a local pair can
            // join a successful predecessor. Only T0 consumes this flag.
            let join_previous = !pair
                && ctx.tid == 0
                && (w - start_w) % 2 == 1
                && rpcs[w - 1].complete
                && plan.waves[w].args_b.is_none()
                && npu.moe_pass_enabled(npu.moe_session_for_layer(l));
            rpcs[w] = self.pf_moe_pack_and_launch_wave(
                ctx,
                pf,
                l,
                npu,
                views[w % 2],
                &plan.waves[w],
                slot_idx,
                t_off,
                de,
                ku,
                wge,
                wue,
                wde,
                true,
                join_previous,
                pair,
            );
            if pair && ctx.tid == 0 && w != first {
                let launch = if rpcs[first].complete && rpcs[w].complete {
                    npu.launch_bank_pair(session, &plan.waves[first], &plan.waves[w])
                } else {
                    WaveLaunch::default()
                };
                rpcs[first] = launch;
                rpcs[w] = launch;
            }
            // A staged pair has no RPC until its second bank is ready. For
            // non-paired multi-wave passes starting at `w = 0`, wait until
            // Wave 1 is also queued (`w == 1 || n_waves == 1`) so HMX has two
            // full waves buffered while CPU executes `overlap`. Keep this
            // branch independent of T0-only RPC success so all workers stay in
            // lockstep on barriers and fallback counters.
            if (!pair && (w >= 1 || n_waves == 1)) || (pair && w != first) {
                if let Some(run) = overlap.take() {
                    run(ctx, ts);
                    ctx.barrier();
                }
            }
            // Run once after both banks launch, including paired RPCs.
            if (!pair || w != first) && (w == 1 || (pair && first == 1)) && n_cpu != 0 {
                run_tail(ctx, ts);
            }
            if w >= 1 && w + 1 == n_waves {
                let prev_w = w - 1;
                self.pf_moe_finish_wave(
                    ctx,
                    pf,
                    ts,
                    l,
                    npu,
                    views[prev_w % 2],
                    &plan.waves[prev_w],
                    slot_idx,
                    t_off,
                    n_sub,
                    de,
                    ne,
                    rpcs[prev_w],
                    false,
                );
            }
        }
        if n_waves == 1 && n_cpu != 0 {
            run_tail(ctx, ts);
        }
        if !plan.has_shexp {
            ctx.barrier();
            self.pf_moe_run_cpu_shexp_range(ctx, pf, ts, l, t_off, n_sub);
        }
        rpcs[n_waves - 1]
    }

    /// One MUL_MAT_ID unit: expert `e`, weight rows c0..c1, for every routed row of the expert.
    /// `mats` are (weight, output base); output row of routed row s is at `s * out_w` (`per_row`
    /// false: s = token*ku + slot indexes the routed act rows by token; true: by s).
    #[allow(clippy::too_many_arguments)]
    fn mmid_unit(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        mats: &[(&WeightRef, *mut f32)],
        e: usize,
        c0: usize,
        c1: usize,
        act: *mut u8,
        rb: usize,
        out_w: usize,
        ku: usize,
        per_row: bool,
    ) {
        self.mmid_unit_slot(
            pf, ts, 0, mats, e, c0, c1, act, rb, out_w, ku, false, per_row,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn mmid_unit_slot(
        &self,
        pf: &Pf,
        ts: &mut PfThread,
        slot_idx: usize,
        mats: &[(&WeightRef, *mut f32)],
        e: usize,
        c0: usize,
        c1: usize,
        act: *mut u8,
        rb: usize,
        out_w: usize,
        ku: usize,
        #[cfg_attr(not(feature = "hyperdrive"), allow(unused_variables))] gpu_unit: bool,
        per_row: bool,
    ) {
        // SAFETY: the expert's row list is read-only; the unit owns output columns c0..c1 of
        // its routed rows; the tile/tmp scratch is this thread's.
        unsafe {
            let (off_sb, order_sb) = if slot_idx == 0 {
                (&pf.off, &pf.order)
            } else {
                (&pf.off_b, &pf.order_b)
            };
            let off = off_sb.s(0..off_sb.len);
            let list = order_sb.s(off[e] as usize..off[e + 1] as usize);
            #[cfg(feature = "f32-reference")]
            if let Some(reference) = &self.f32_reference {
                for &(w, out) in mats {
                    for c in c0..c1 {
                        reference.with_row(w.ptr, e, c, |row| {
                            for &s in list.iter() {
                                let input = if per_row {
                                    pf.href.p(s as usize * w.k)
                                } else {
                                    pf.xn.p((s as usize / ku) * w.k)
                                };
                                *out.add(s as usize * out_w + c) =
                                    ffi::oxe_vec_dot_f32(w.k as i32, row.as_ptr(), input);
                            }
                        });
                    }
                }
                return;
            }
            // The down unit owns the first column panel for this
            // expert. Submit a complete lane group while peers run the
            // other units. The ordinary CPU kernel handles all leftovers.
            #[cfg(feature = "hyperdrive")]
            let list = if self.gpu.enabled
                && per_row
                && mats.len() == 1
                && c0 == 0
                && c1 <= oxe_gpu::ROW_LIMIT
                && list.len() >= 8
                && gpu_unit
            {
                let (w, out) = mats[0];
                let lanes = list.len().min(oxe_gpu::LANE_LIMIT);
                let mut acts = [std::ptr::null(); oxe_gpu::LANE_LIMIT];
                let mut outs = [std::ptr::null_mut(); oxe_gpu::LANE_LIMIT];
                for (i, &s) in list[..lanes].iter().enumerate() {
                    acts[i] = act.add(s as usize * rb).cast_const();
                    outs[i] = out.add(s as usize * out_w);
                }
                if self.gpu.run(
                    crate::hyperdrive::Site::Expert,
                    w,
                    e,
                    0..c1,
                    &acts[..lanes],
                    &outs[..lanes],
                ) == c1
                {
                    &list[lanes..]
                } else {
                    &list[..]
                }
            } else {
                &list[..]
            };
            #[cfg(feature = "hyperdrive")]
            if list.is_empty() {
                return;
            }
            let cnt = list.len();
            let row_of = |s: u32| -> usize {
                if per_row {
                    s as usize
                } else {
                    s as usize / ku
                }
            };
            let k = mats[0].0.k;
            let q = mats[0].0.qtype();
            let at = q.act();
            let mut i = 0;
            let mask = pf.mask.load(Relaxed);
            let tile_ok = |t: kernels_sys::QType| {
                kernels_sys::mmid_tile_has(t)
                    && (t != kernels_sys::QType::Q6K || mask & PF_Q6K_TILE != 0)
            };
            if mask & PF_MMID_TILE != 0
                && mats.iter().all(|m| tile_ok(m.0.qtype()))
                && mmid_use_tile(q, cnt, mask)
            {
                // moe-prefill: all rows of the expert through the pair tiles (same bits per row)
                let need =
                    cnt.div_ceil(2) * (k / kernels_sys::QK_K) * kernels_sys::PF_XBLK_BYTES / 4;
                if ts.xpack.len() < need {
                    ts.xpack.resize(need, 0);
                }
                ts.xrows.clear();
                ts.xrows
                    .extend(list.iter().map(|&s| act.add(row_of(s) * rb) as usize));
                // SAFETY: usize and *const u8 have the same layout.
                let rows = std::slice::from_raw_parts(ts.xrows.as_ptr() as *const *const u8, cnt);
                kernels_sys::mmid_tile_pack_raw(rows, k, ts.xpack.as_mut_ptr() as *mut u8);
                for &(w, out) in mats {
                    ts.xout.clear();
                    ts.xout.extend(
                        list.iter()
                            .map(|&s| out.add(s as usize * out_w + c0) as usize),
                    );
                    let orow = std::slice::from_raw_parts(ts.xout.as_ptr() as *const *mut f32, cnt);
                    let ok = kernels_sys::mmid_tile_raw(
                        w.qtype(),
                        k,
                        orow,
                        w.rows_ptr(e, c0),
                        ts.xpack.as_ptr() as *const u8,
                        c1 - c0,
                    );
                    debug_assert!(ok);
                }
                return;
            }
            while i + 4 <= cnt {
                let rp: [*const u8; 4] =
                    std::array::from_fn(|j| act.add(row_of(list[i + j]) * rb) as *const u8);
                interleave_rows4_raw(at, &rp, ts.tile.as_mut_ptr(), k);
                for &(w, out) in mats {
                    let mut cc = c0;
                    while cc < c1 {
                        let nc = MMID_COLS.min(c1 - cc);
                        gemm_mmid_raw(
                            w.qtype(),
                            k,
                            ts.tmp.as_mut_ptr(),
                            nc,
                            w.rows_ptr(e, cc),
                            ts.tile.as_ptr(),
                            4,
                            nc,
                        );
                        for j in 0..4 {
                            let dst = out.add(list[i + j] as usize * out_w + cc);
                            std::ptr::copy_nonoverlapping(ts.tmp.as_ptr().add(j * nc), dst, nc);
                        }
                        cc += nc;
                    }
                }
                i += 4;
            }
            // Remainder rows (cnt % 4). llama.cpp runs them through the GEMV; for every expert
            // type of both models gemm_mmid's row j is bitwise the GEMV of row j (unit test
            // gemm_kernels_vs_generic_and_gemv), so padding the tile with copies of the last
            // row and keeping only the real rows is the same result at 1/4 of the weight
            // decoding per row.
            let rem = cnt - i;
            if rem > 0
                && mask & PF_MMID_GEMV1 != 0
                && (rem == 1 || (rem == 2 && q == kernels_sys::QType::Q4K))
            {
                // llama.cpp's own path for the cnt % 4 rows: one GEMV per row
                for j in 0..rem {
                    let a = act.add(row_of(list[i + j]) * rb) as *const u8;
                    for &(w, out) in mats {
                        gemv_raw(
                            w.qtype(),
                            k,
                            out.add(list[i + j] as usize * out_w + c0),
                            w.rows_ptr(e, c0),
                            a,
                            c1 - c0,
                        );
                    }
                }
            } else if rem > 0 {
                let rp: [*const u8; 4] = std::array::from_fn(|j| {
                    act.add(row_of(list[i + j.min(rem - 1)]) * rb) as *const u8
                });
                interleave_rows4_raw(at, &rp, ts.tile.as_mut_ptr(), k);
                for &(w, out) in mats {
                    let mut cc = c0;
                    while cc < c1 {
                        let nc = MMID_COLS.min(c1 - cc);
                        gemm_mmid_raw(
                            w.qtype(),
                            k,
                            ts.tmp.as_mut_ptr(),
                            nc,
                            w.rows_ptr(e, cc),
                            ts.tile.as_ptr(),
                            4,
                            nc,
                        );
                        for j in 0..rem {
                            let dst = out.add(list[i + j] as usize * out_w + cc);
                            std::ptr::copy_nonoverlapping(ts.tmp.as_ptr().add(j * nc), dst, nc);
                        }
                        cc += nc;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------ head

    /// Output norm and head of x row `r` (one row: the decode computation).
    #[allow(clippy::needless_range_loop)]
    fn pf_head(&self, ctx: &mut Ctx, pf: &Pf, ts: &mut PfThread, r: usize) {
        let d = &self.plan.desc;
        let de = d.n_embd;
        let tid = ctx.tid;
        let w = *self.ws.get(self.plan.output);
        let at = w.qtype().act();
        if tid == 0 {
            // SAFETY: thread 0 writes xn row 0 and its activation; read after the barrier.
            unsafe {
                let src = pf.x.s(r * de..(r + 1) * de);
                let norm = self.ws.get(self.plan.out_norm).f32_slice();
                let xn = pf.xn.s(0..de);
                let act = pf.act_k.s(0..at.bytes(de));
                if self.pf_only_q8k(&w, false) {
                    ops::rms_norm_mul_q8k(
                        src,
                        norm,
                        act,
                        (&mut xn[..QK_K]).try_into().unwrap(),
                        d.rms_eps,
                    );
                } else {
                    ops::rms_norm_mul(src, norm, xn, d.rms_eps);
                    quantize_act(at, xn, act);
                    if let Some(t) = &self.trace {
                        t.put("result_norm", None, de, 0, xn);
                    }
                }
            }
        }
        self.bar(ctx, pf, PH_HEAD_NORM);
        let g = w.qtype().nr();
        let rows = split(d.n_vocab / g, tid, pf.nth);
        let rows = rows.start * g..rows.end * g;
        let mut best = (f32::NEG_INFINITY, u32::MAX);
        let chunk = self.plan.head_chunk;
        if let Some(ids) = self.head_rows.first() {
            for r in super::restricted::panels(ids, g, rows) {
                // SAFETY: disjoint aligned subsets of the same worker range as below.
                unsafe {
                    gemv_raw(
                        w.qtype(),
                        de,
                        self.scratch.logits.at(0, r.clone()).as_mut_ptr(),
                        w.rows_ptr(0, r.start),
                        pf.act_k.p(0),
                        r.len(),
                    )
                };
            }
            // SAFETY: worker tid owns this slot. The caller ignores argmax.
            unsafe { pf.argmax.s(tid * 16..tid * 16 + 1)[0] = best };
            return;
        }
        let mut r0 = rows.start;
        while r0 < rows.end {
            let nn = chunk.min(rows.end - r0);
            let out = &mut ts.kq[..nn];
            // SAFETY: rows r0..r0+nn of the head; activation complete after the barrier.
            #[cfg(feature = "f32-reference")]
            let is_reference = if let Some(reference) = &self.f32_reference {
                for i in 0..nn {
                    reference.with_row(w.ptr, 0, r0 + i, |row| {
                        // SAFETY: normalized f32 row complete; this worker owns head rows.
                        out[i] =
                            unsafe { ffi::oxe_vec_dot_f32(de as i32, row.as_ptr(), pf.xn.p(0)) };
                    });
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "f32-reference"))]
            let is_reference = false;
            if !is_reference {
                unsafe {
                    gemv_raw(
                        w.qtype(),
                        de,
                        out.as_mut_ptr(),
                        w.rows_ptr(0, r0),
                        pf.act_k.p(0),
                        nn,
                    )
                }
            };
            d.cap_logits(out);
            // Prefill seeds from the first row even for -inf or NaN.
            if best.1 == u32::MAX {
                best = (out[0], r0 as u32);
            }
            let i = first_max(out);
            if out[i] > best.0 {
                best = (out[i], (r0 + i) as u32);
            }
            if self.cfg.logits {
                // SAFETY: this thread owns logits rows r0..r0+nn.
                unsafe { self.scratch.logits.at(0, r0..r0 + nn).copy_from_slice(out) };
            }
            if let Some(t) = &self.trace {
                t.put("result_output", None, d.n_vocab, r0, out);
            }
            r0 += nn;
        }
        // SAFETY: argmax slot tid is ours.
        unsafe { pf.argmax.s(tid * 16..tid * 16 + 1)[0] = best };
    }
}

// ------------------------------------------------------------ O-117 quality runner hooks
// (bench / tests only: `cfg(test)` or the `f32-reference` feature; never in a production build)

/// O-117: the positions whose batched-prefill attention outputs are compared with the
/// f32-attention reference on the same inputs, and the per-position (sum of squared errors, sum
/// of squared reference values) over every attention layer and query head.
#[cfg(any(test, feature = "f32-reference"))]
pub(super) struct PfCheck {
    positions: Vec<usize>,
    acc: Mutex<std::collections::BTreeMap<usize, (f64, f64)>>,
}

/// O-117: batched-prefill evidence (only counted in bench / test builds).
#[cfg(any(test, feature = "f32-reference"))]
#[derive(Default)]
pub(super) struct PfCounters {
    passes: AtomicU64,
    rows: AtomicU64,
    max_rows: AtomicU64,
    /// attention units: tiled kernel, per-(head, block) kernel, fa2, fa2x, f32-attention
    /// reference, pfg
    units: [AtomicU64; 6],
}

/// O-117: snapshot of the batched-prefill counters since [`Engine::reset_pf_counts`].
#[cfg(any(test, feature = "f32-reference"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PfCounts {
    /// batched passes (one pool job each: a ubatch, or a group of ubatches)
    pub passes: u64,
    /// token rows through batched passes
    pub rows: u64,
    /// most rows of one pass (> 1: genuinely batched)
    pub max_rows: u64,
    /// attention units per kernel: (KV head, token block) of the tiled kernel
    pub units_tiled: u64,
    /// (query head, token block) of the per-head prefill kernel (no tiled attention / trace)
    pub units_per_head: u64,
    pub units_fa2: u64,
    pub units_fa2x: u64,
    /// (token, KV head) of the f32-attention reference ([`Engine::set_pf_ref`])
    pub units_ref: u64,
    /// v0.1.4: (KV head, block of `GParams::tb` tokens) of the pfg kernel
    pub units_pfg: u64,
}

/// v0.1.4 PFG: prefill attention units per kernel, counted in every build
/// ([`Engine::pf_kernel_units`]): the bench metadata names the kernel that actually ran.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PfKernelUnits {
    /// (KV head, token block) of the tiled kernel
    pub tiled: u64,
    pub fa2: u64,
    pub fa2x: u64,
    /// (KV head, block of `GParams::tb` tokens) of the pfg kernel
    pub pfg: u64,
}

/// Thread slots of the always-on kernel unit counters (thread id modulo this).
pub(super) const PF_KUNIT_SLOTS: usize = 64;
const PFK_TILED: usize = 0;
const PFK_FA2: usize = 1;
const PFK_FA2X: usize = 2;
const PFK_PFG: usize = 3;

#[cfg(any(test, feature = "f32-reference"))]
const PFU_TILED: usize = 0;
#[cfg(any(test, feature = "f32-reference"))]
const PFU_PER_HEAD: usize = 1;
#[cfg(any(test, feature = "f32-reference"))]
const PFU_FA2: usize = 2;
#[cfg(any(test, feature = "f32-reference"))]
const PFU_FA2X: usize = 3;
#[cfg(any(test, feature = "f32-reference"))]
const PFU_REF: usize = 4;
#[cfg(any(test, feature = "f32-reference"))]
const PFU_PFG: usize = 5;

/// O-117: the vocabulary logits of one output-normed hidden row (a [`Engine::prefill_ext`] row)
/// through the production head: activation quantisation of the row and the head GEMV, the same
/// kernels and inputs as the batched prefill's own head (`pf_head`), split over `pool`'s threads
/// (every output row is one independent dot product: the bits do not depend on the split).
#[cfg(any(test, feature = "f32-reference"))]
pub fn head_logits<P: Team + ?Sized>(
    plan: &crate::plan::Plan,
    ws: &crate::weights::WeightStore,
    pool: &P,
    xn: &[f32],
    out: &mut [f32],
) {
    let (de, nv) = (plan.desc.n_embd, plan.desc.n_vocab);
    assert!(
        xn.len() == de && out.len() >= nv,
        "head_logits: one n_embd row into n_vocab logits"
    );
    // a plain-data copy of the head's reference (pointer as usize): shared by the workers
    let w: crate::weights::WeightRef = *ws.get(plan.output);
    let qt = w.qtype();
    let at = qt.act();
    // (u64 words: the quantised blocks start with an f32 / f16 scale, keep them aligned)
    let mut act = vec![0u64; at.bytes(de).div_ceil(8)];
    // SAFETY: de floats in, at.bytes(de) bytes out.
    unsafe { quantize_row_raw(at, xn.as_ptr(), act.as_mut_ptr() as *mut u8, de) };
    let g = qt.nr();
    let nth = pool.nthreads();
    let (outp, actp) = (out.as_mut_ptr() as usize, act.as_ptr() as usize);
    let chunk = plan.head_chunk;
    pool.run_job(&|ctx: &mut Ctx| {
        let rows = split(nv / g, ctx.tid, nth);
        let (mut r0, end) = (rows.start * g, rows.end * g);
        while r0 < end {
            let nn = chunk.min(end - r0);
            // SAFETY: this thread owns out[r0..r0 + nn]; the activation row is read-only.
            unsafe {
                gemv_raw(
                    qt,
                    de,
                    (outp as *mut f32).add(r0),
                    w.rows_ptr(0, r0),
                    actp as *const u8,
                    nn,
                )
            };
            r0 += nn;
        }
    });
}

#[cfg(any(test, feature = "f32-reference"))]
impl<'a> Engine<'a> {
    /// O-117: batched prefill attention through the f32-attention reference (f64 accumulation
    /// over the roped f32 query and the stored f16 K / V, [`crate::fused_ref::ref_attn_f64`]'s
    /// arithmetic) for every row; f16 KV only. Takes precedence over tiled / fa2 / fa2x.
    pub fn set_pf_ref(&mut self, on: bool) {
        assert!(
            !on || !self.kv.any8(),
            "the prefill f32-attention reference reads the f16 KV cache"
        );
        self.pf_ref = on;
    }

    /// O-117: compare the gated batched-prefill attention outputs of these absolute positions with
    /// the f32-attention reference on the same inputs (None = off). Resets the accumulators.
    pub fn set_pf_check(&mut self, positions: Option<Vec<usize>>) {
        assert!(
            positions.is_none() || !self.kv.any8(),
            "the prefill attention check reads the f16 KV cache"
        );
        self.pf_check = positions.map(|mut p| {
            p.sort_unstable();
            p.dedup();
            PfCheck {
                positions: p,
                acc: Mutex::new(Default::default()),
            }
        });
    }

    /// O-117: (position, sum of squared errors, sum of squared reference values) of every checked
    /// position a batched prefill reached since the last call; resets.
    pub fn take_pf_check(&self) -> Vec<(usize, f64, f64)> {
        self.pf_check.as_ref().map_or_else(Vec::new, |c| {
            std::mem::take(&mut *c.acc.lock().unwrap())
                .into_iter()
                .map(|(p, (e, r))| (p, e, r))
                .collect()
        })
    }

    /// O-117: the engine's weights (the quality runner's [`head_logits`] of hidden rows).
    pub fn weight_store(&self) -> &'a crate::weights::WeightStore {
        self.ws
    }

    /// O-117: the batched-prefill counters since the last reset.
    pub fn pf_counts(&self) -> PfCounts {
        let c = &self.pf_ctr;
        let u = |i: usize| c.units[i].load(Relaxed);
        PfCounts {
            passes: c.passes.load(Relaxed),
            rows: c.rows.load(Relaxed),
            max_rows: c.max_rows.load(Relaxed),
            units_tiled: u(PFU_TILED),
            units_per_head: u(PFU_PER_HEAD),
            units_fa2: u(PFU_FA2),
            units_fa2x: u(PFU_FA2X),
            units_ref: u(PFU_REF),
            units_pfg: u(PFU_PFG),
        }
    }

    pub fn reset_pf_counts(&self) {
        let c = &self.pf_ctr;
        for a in [&c.passes, &c.rows, &c.max_rows]
            .into_iter()
            .chain(c.units.iter())
        {
            a.store(0, Relaxed);
        }
    }

    /// Tests: degrade the fa2 / fa2x / pfg prefill units by scaling their outputs by (1 + eps).
    #[cfg(test)]
    pub(crate) fn set_pf_degrade(&mut self, eps: f32) {
        self.pf_degrade = eps;
    }

    #[inline]
    fn pf_count_unit(&self, kind: usize) {
        self.pf_ctr.units[kind].fetch_add(1, Relaxed);
    }

    fn pf_count_pass(&self, n: usize) {
        let c = &self.pf_ctr;
        c.passes.fetch_add(1, Relaxed);
        c.rows.fetch_add(n as u64, Relaxed);
        c.max_rows.fetch_max(n as u64, Relaxed);
    }

    /// O-117: the f32-attention reference of one query head `q` (roped f32) at attention layer
    /// `ai`, KV head `kvh`, over the stored f16 K / V^T rows of positions < `npos`: f64 scores,
    /// softmax and V accumulation in position order, output rounded to f32. Bit for bit
    /// [`crate::fused_ref::ref_attn_f64`] over the widened rows ([`Engine::kv_head_f32`]), read in
    /// place (no O(n_ctx) f32 copy per unit). `s`: scratch of at least `npos`.
    #[expect(clippy::needless_range_loop)]
    pub(crate) fn pf_ref_head(
        &self,
        ai: usize,
        kvh: usize,
        q: &[f32],
        npos: usize,
        s: &mut [f64],
        out: &mut [f32],
    ) {
        let d = &self.plan.desc;
        let hd = d.head_dim;
        let scale = 1.0 / (hd as f32).sqrt();
        let kb = ai * d.n_head_kv * self.n_ctx * hd + kvh * self.n_ctx * hd;
        let mut m = f64::NEG_INFINITY;
        // SAFETY: K rows / V^T entries of positions < npos are complete (written before the
        // attention barrier of this pass, or by an earlier pass) and read-only here.
        unsafe {
            for p in 0..npos {
                let kr = self.kcache.at(kb + p * hd..kb + (p + 1) * hd);
                let mut a = 0f64;
                for j in 0..hd {
                    a += q[j] as f64 * kv8::h2f(kr[j]) as f64;
                }
                s[p] = a * scale as f64;
                m = m.max(s[p]);
            }
            let mut sum = 0f64;
            for x in s[..npos].iter_mut() {
                *x = (*x - m).exp();
                sum += *x;
            }
            for j in 0..hd {
                let at = self.vrow(ai, kvh * hd + j);
                let vr = self.vcache.at(at..at + npos);
                let mut acc = 0f64;
                for p in 0..npos {
                    acc += s[p] * kv8::h2f(vr[p]) as f64;
                }
                out[j] = (acc / sum) as f32;
            }
        }
    }

    /// O-117 ([`Engine::set_pf_ref`]): every (token, KV head) of the pass through the
    /// f32-attention reference, gated as the kernels gate (dynamic units, no barrier).
    fn pf_attention_ref(&self, pf: &Pf, ts: &mut PfThread, l: usize, n: usize, p0: usize) {
        let d = &self.plan.desc;
        let (hd, nh, nkv) = (d.head_dim, d.n_head, d.n_head_kv);
        let (group, att_w, ai) = (nh / nkv, nh * hd, self.att_index[l]);
        let ctr = step_ctr(pf, ts);
        let mut s = vec![0f64; p0 + n];
        let mut out = vec![0f32; hd];
        let mut gate = vec![0f32; hd];
        loop {
            let u = ctr.fetch_add(1, Relaxed);
            if u >= n * nkv {
                break;
            }
            let (t, kvh) = (u / nkv, u % nkv);
            self.pf_count_unit(PFU_REF);
            for h in kvh * group..(kvh + 1) * group {
                // SAFETY: q / gate rows complete after step [3]; O elements (t, h) owned by this unit.
                unsafe {
                    let q = pf.qf.s(t * att_w + h * hd..t * att_w + (h + 1) * hd);
                    self.pf_ref_head(ai, kvh, q, p0 + t + 1, &mut s, &mut out);
                    let o = pf.o.s(t * att_w + h * hd..t * att_w + (h + 1) * hd);
                    if d.has_attn_gate {
                        ops::sigmoid(self.pf_gate(pf, t, h), &mut gate);
                        for j in 0..hd {
                            o[j] = out[j] * gate[j];
                        }
                    } else {
                        o.copy_from_slice(&out[..hd]);
                    }
                }
            }
        }
    }

    /// O-117 ([`Engine::set_pf_check`]): after the attention core's barrier, the gated outputs of
    /// the checked positions of this pass vs the f32-attention reference over the same q and
    /// stored KV; ends with a barrier (only when a check is set: the same on every thread).
    fn pf_attn_check(
        &self,
        ctx: &mut Ctx,
        pf: &Pf,
        ts: &mut PfThread,
        l: usize,
        n: usize,
        p0: usize,
    ) {
        let Some(chk) = &self.pf_check else { return };
        let d = &self.plan.desc;
        let (hd, nh, nkv) = (d.head_dim, d.n_head, d.n_head_kv);
        let (group, att_w, ai) = (nh / nkv, nh * hd, self.att_index[l]);
        let lo = chk.positions.partition_point(|&p| p < p0);
        let hi = chk.positions.partition_point(|&p| p < p0 + n);
        let mine = &chk.positions[lo..hi];
        let ctr = step_ctr(pf, ts);
        let mut s = vec![0f64; p0 + n];
        let mut out = vec![0f32; hd];
        let mut gate = vec![0f32; hd];
        loop {
            let u = ctr.fetch_add(1, Relaxed);
            if u >= mine.len() * nkv {
                break;
            }
            let (pos, kvh) = (mine[u / nkv], u % nkv);
            let t = pos - p0;
            let (mut e2, mut r2) = (0f64, 0f64);
            for h in kvh * group..(kvh + 1) * group {
                // SAFETY: q, gate and O rows complete after the core barrier; read only.
                unsafe {
                    let q = pf.qf.s(t * att_w + h * hd..t * att_w + (h + 1) * hd);
                    self.pf_ref_head(ai, kvh, q, pos + 1, &mut s, &mut out);
                    let o = pf.o.s(t * att_w + h * hd..t * att_w + (h + 1) * hd);
                    if d.has_attn_gate {
                        ops::sigmoid(self.pf_gate(pf, t, h), &mut gate);
                        for j in 0..hd {
                            let r = (out[j] * gate[j]) as f64;
                            e2 += (o[j] as f64 - r).powi(2);
                            r2 += r * r;
                        }
                    } else {
                        for j in 0..hd {
                            let r = out[j] as f64;
                            e2 += (o[j] as f64 - r).powi(2);
                            r2 += r * r;
                        }
                    }
                }
            }
            let mut g = chk.acc.lock().unwrap();
            let a = g.entry(pos).or_insert((0.0, 0.0));
            a.0 += e2;
            a.1 += r2;
        }
        self.bar(ctx, pf, PH_ATT_CORE);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::GgufWriter;
    use crate::weights::{Backing, LoadOptions, Verify};
    use gguf::{GgmlType, Gguf};
    use sched::Pool;
    use std::path::Path;
    use std::time::Duration;

    fn cos_sim_f32(a: &[f32], b: &[f32]) -> (f32, f64) {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb, mut max_abs) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y).abs();
            if d > max_abs {
                max_abs = d;
            }
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        let cos = if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else if na == 0.0 && nb == 0.0 {
            1.0
        } else {
            0.0
        };
        (max_abs, cos)
    }

    fn write_minicpm5_gqa16_1l(path: &Path) {
        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "minicpm5_moe";
        let vocab = 64u64;
        let e = 256u64;
        let nh = 32u64;
        let nkvh = 2u64;
        let hd = 128u64;
        let aw = nh * hd;
        let kvw = nkvh * hd;
        let ff = 256u64;

        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", 1u32),
            ("leading_dense_block_count", 1),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 1024),
            ("expert_count", 8),
            ("expert_used_count", 2),
            ("expert_shared_count", 1),
            ("expert_feed_forward_length", 256),
            ("expert_gating_func", 2),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
        w.f32(&format!("{a}.rope.freq_base"), 5_000_000.0);
        w.bool(&format!("{a}.expert_weights_norm"), true);
        w.f32(&format!("{a}.expert_weights_scale"), 3.66);

        let (q4, q6, f32_) = (GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::F32);
        w.tensor("token_embd.weight", &[e, vocab], q4, 101);
        w.tensor("output_norm.weight", &[e], f32_, 102);
        w.tensor("output.weight", &[e, vocab], q6, 103);

        w.tensor("blk.0.attn_norm.weight", &[e], f32_, 200);
        w.tensor("blk.0.attn_q.weight", &[e, aw], q4, 201);
        w.tensor("blk.0.attn_gate.weight", &[e, aw], q4, 202);
        w.tensor("blk.0.attn_k.weight", &[e, kvw], q4, 203);
        w.tensor("blk.0.attn_v.weight", &[e, kvw], q6, 204);
        w.tensor("blk.0.attn_output.weight", &[aw, e], q4, 205);
        w.tensor("blk.0.ffn_norm.weight", &[e], f32_, 206);
        w.tensor("blk.0.ffn_gate.weight", &[e, ff], q4, 207);
        w.tensor("blk.0.ffn_up.weight", &[e, ff], q4, 208);
        w.tensor("blk.0.ffn_down.weight", &[ff, e], q6, 209);
        w.write(path);
    }

    fn write_nanbeige_gqa6_1l(path: &Path) {
        let mut w = GgufWriter {
            kv: vec![],
            n_kv: 0,
            tensors: vec![],
        };
        let a = "nanbeige";
        let vocab = 64u64;
        let e = 256u64;
        let nh = 48u64;
        let nkvh = 8u64;
        let hd = 128u64;
        let aw = nh * hd;
        let kvw = nkvh * hd;
        let ff = 256u64;

        w.str("general.architecture", a);
        w.u32("general.alignment", 32);
        for (k, v) in [
            ("block_count", 1u32),
            ("num_loops", 1),
            ("skip_loop_final_norm", 0),
            ("embedding_length", e as u32),
            ("feed_forward_length", ff as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkvh as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("context_length", 1024),
            ("vocab_size", vocab as u32),
        ] {
            w.u32(&format!("{a}.{k}"), v);
        }
        w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-5);
        w.f32(&format!("{a}.rope.freq_base"), 120_000_000.0);

        let (q6, q8, f32_) = (GgmlType::Q6_K, GgmlType::Q8_0, GgmlType::F32);
        w.tensor("token_embd.weight", &[e, vocab], q8, 301);
        w.tensor("output_norm.weight", &[e], f32_, 302);
        w.tensor("output.weight", &[e, vocab], q8, 303);

        w.tensor("blk.0.attn_norm.weight", &[e], f32_, 400);
        w.tensor("blk.0.attn_q.weight", &[e, aw], q8, 401);
        w.tensor("blk.0.attn_k.weight", &[e, kvw], q8, 402);
        w.tensor("blk.0.attn_v.weight", &[e, kvw], q8, 403);
        w.tensor("blk.0.attn_output.weight", &[aw, e], q6, 404);
        w.tensor("blk.0.ffn_norm.weight", &[e], f32_, 405);
        w.tensor("blk.0.ffn_gate.weight", &[e, ff], q6, 406);
        w.tensor("blk.0.ffn_up.weight", &[e, ff], q6, 407);
        w.tensor("blk.0.ffn_down.weight", &[ff, e], q6, 408);
        w.write(path);
    }

    fn load_prefill_test_parts(path: &Path, nth: usize) -> (Plan, WeightStore, Pool) {
        let g = Gguf::open(path).unwrap();
        let desc = ModelDesc::from_header(&g.header).unwrap();
        let plan = Plan::build(&g.header, &desc, nth, 1024).unwrap();
        plan.check_coverage().unwrap();
        let opt = LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            threads: 2,
            cache_dir: None,
            progress: false,
            thp_collapse: false,
            mlock: false,
            sha_from_env: false,
            tight_mini: None,
            fault_in: None,
            cancel: None,
        };
        let ws = WeightStore::load(g, &plan, &opt).unwrap();
        let avail = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1);
        let cpus: Vec<usize> = (0..nth).map(|i| avail - 1 - (i % avail)).collect();
        let pool = Pool::new(&cpus, Duration::from_micros(50)).unwrap();
        (plan, ws, pool)
    }

    #[test]
    fn m2_mixed_team_claims_cover_each_tile_once() {
        assert!(m2_team(&[4, 5, 6, 7, 0, 1], 6));
        assert!(m2_team(&[4, 5, 6, 7, 0, 1, 2, 3], 8));
        assert!(!m2_team(&[0, 1, 2, 3, 4, 5, 6, 7], 8));
        assert!(!m2_team(&[4, 5, 6, 7], 4));
        assert!(!m2_team(&[4, 5, 6, 7, 0, 1], 8));
        for rows in [8, 120, 128, 136, 504, 512, 520, 3072, 10752, 21504] {
            let ctr = AtomicUsize::new(0);
            let mut covered = vec![0; rows / 8];
            std::thread::scope(|scope| {
                let workers: Vec<_> = (0..8)
                    .map(|tid| {
                        let ctr = &ctr;
                        scope.spawn(move || {
                            std::iter::from_fn(|| m2_columns(ctr, rows, 1 + usize::from(tid < 4)))
                                .collect::<Vec<_>>()
                        })
                    })
                    .collect();
                for worker in workers {
                    for range in worker.join().unwrap() {
                        assert!(range.start < range.end && range.end <= rows);
                        assert_eq!((range.start % 8, range.end % 8), (0, 0));
                        for n in &mut covered[range.start / 8..range.end / 8] {
                            *n += 1;
                        }
                    }
                }
            });
            assert!(covered.iter().all(|&n| n == 1));
        }
    }

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires Apple M2 with all eight CPUs available"]
    fn m2_mixed_team_q8_prefill_matches_four_workers_bitwise() {
        assert!(sched::is_linux_m2());
        assert_eq!(sched::online_allowed_cpus(), (0..8).collect::<Vec<_>>());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nanbeige.gguf");
        write_nanbeige_gqa6_1l(&path);
        let run = |nth| {
            let (plan, ws, pool) = load_prefill_test_parts(&path, nth);
            drop(pool);
            let pool =
                Pool::new(&[4, 5, 6, 7, 0, 1, 2, 3][..nth], Duration::from_micros(50)).unwrap();
            let eng = Engine::with_options(
                &plan,
                &ws,
                EngineConfig {
                    n_ctx: 1024,
                    logits: true,
                    trace: false,
                    profile: false,
                },
                EngineOptions {
                    verify_lanes: 1,
                    mtp: None,
                    kv_type: Some(KvType::KV8),
                },
            )
            .unwrap();
            let mut bits = Vec::new();
            // Cross multiple 256-position PV chunks and end on a partial tile.
            for n in [256, 257, 31] {
                let tokens: Vec<_> = (0..n).map(|i| (i * 19 + 1) % 64).collect();
                eng.prefill(&pool, &tokens, 256).unwrap();
                assert!(eng.logits().iter().all(|v| v.is_finite()));
                bits.extend(eng.logits().iter().map(|v| v.to_bits()));
            }
            assert_eq!(bits.len(), 3 * 64);
            bits
        };
        let reference = run(4);
        assert_eq!(run(6), reference);
        assert_eq!(run(8), reference);
    }

    #[cfg(all(feature = "npu-prefill", target_arch = "aarch64"))]
    #[test]
    fn only_q8k_tracks_the_projection_consumer() {
        use crate::npu_prefill::{Config, RecurrentMode};
        use crate::testkit::{mini_dense_model, mini_minicpm5_mixed_model};
        let path = std::env::temp_dir().join(format!("packed-input-{}.gguf", std::process::id()));
        for (write, recurrent) in [
            (
                mini_minicpm5_mixed_model as fn(&Path),
                RecurrentMode::Native,
            ),
            (write_nanbeige_gqa6_1l, RecurrentMode::Native),
            (mini_dense_model, RecurrentMode::F32Both),
            (mini_dense_model, RecurrentMode::F32Prefill),
        ] {
            write(&path);
            let (plan, ws, pool) = load_prefill_test_parts(&path, 2);
            let mut engine = Engine::new(
                &plan,
                &ws,
                EngineConfig {
                    n_ctx: 512,
                    logits: false,
                    trace: false,
                    profile: false,
                },
            )
            .unwrap();
            engine
                .enable_npu_prefill(
                    &Gguf::open(&path).unwrap(),
                    &ws.info.model_sha256,
                    Box::new(oxn::emu::Emu::with_moe_caps(
                        8 << 20,
                        1,
                        oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT | oxn::MOE_CAP_Q6K_8X8,
                    )),
                    Config {
                        recurrent,
                        recurrent_mask: u64::MAX,
                        dense_verify: true,
                        pack_threads: 2,
                        ..Default::default()
                    },
                    pool.cpus(),
                )
                .unwrap();
            std::fs::remove_file(&path).unwrap();
            let w = ws.get(match plan.layers[0].mixer {
                Mixer::Attention { out, .. } | Mixer::Recurrent { out, .. } => out,
            });
            assert!(!engine.pf_only_q8k(w, true));
            assert_eq!(engine.only_q8k(w), recurrent != RecurrentMode::F32Both);
            assert_eq!(
                engine.pf_only_q8k(w, false),
                recurrent == RecurrentMode::Native
            );
            if recurrent == RecurrentMode::Native {
                for lanes in 1..=16 {
                    let active = engine.npu_dense_verify_active(lanes);
                    assert_eq!(
                        active,
                        plan.desc.n_expert == 0
                            && lanes >= crate::npu_prefill::NPU_DENSE_VERIFY_MIN_T
                    );
                    engine.verifying_on_npu.store(active, Relaxed);
                    assert_eq!(engine.only_q8k(w), !active);
                }
            }
        }
    }

    #[cfg(all(feature = "npu-prefill", target_arch = "aarch64"))]
    #[test]
    fn resident_w4a8_copy_verify_respects_width_and_strict_mode() {
        use crate::npu_prefill::{Config, TEST_W4A8_MOE_MODE};
        let path = std::env::temp_dir().join(format!("moe-copy-{}.gguf", std::process::id()));
        crate::testkit::mini_minicpm5_mixed_model(&path);
        let (plan, ws, pool) = load_prefill_test_parts(&path, 1);
        let mut eng = Engine::with_options(
            &plan,
            &ws,
            EngineConfig {
                n_ctx: 256,
                logits: true,
                trace: false,
                profile: false,
            },
            EngineOptions {
                verify_lanes: 32,
                ..EngineOptions::default()
            },
        )
        .unwrap();
        let prompt = [1, 2, 3, 4];
        let tokens = [5; 32];
        // Leave a short prefill arena and a CPU KV prefix before attaching HMX.
        eng.prefill(&pool, &prompt, 32).unwrap();
        eng.verify_copy(&pool, &tokens, &[1.; 32]);
        let reference = |eng: &Engine<'_>| {
            (0..32)
                .flat_map(|i| eng.logits_lane(i).iter().map(|x| x.to_bits()))
                .collect::<Vec<_>>()
        };
        let strict = reference(&eng);
        TEST_W4A8_MOE_MODE.with(|mode| mode.set(Some(oxn::wfmt::W4a8MoeMode::On)));
        let attached = eng.enable_npu_prefill(
            &Gguf::open(&path).unwrap(),
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 4, oxn::CAPS_ALL)),
            Config {
                pack_threads: 1,
                ..Default::default()
            },
            pool.cpus(),
        );
        TEST_W4A8_MOE_MODE.with(|mode| mode.set(None));
        std::fs::remove_file(path).unwrap();
        assert_eq!(
            attached.unwrap().moe_hot_slots_per_layer,
            plan.desc.n_expert + 1
        );
        assert!(!eng.resident_copy_verify_active(4));
        eng.npu_prefill.as_mut().unwrap().copy_verify = true;
        assert!(!eng.resident_copy_verify_active(4));
        eng.verify_copy(&pool, &tokens, &[1.; 32]);
        assert_eq!(reference(&eng), strict);
        eng.set_fast_config(0.20, 0., 0, true);
        for n in [3, 4, 7, 16, 32] {
            assert_eq!(
                eng.resident_copy_verify_active(n),
                n >= 4,
                "active width {n}"
            );
            let before = eng.npu_prefill_stats().unwrap().moe_zero_copy_experts;
            eng.verify_copy(&pool, &tokens[..n], &[1.; 32][..n]);
            let stats = eng.npu_prefill_stats().unwrap();
            assert_eq!(stats.moe_zero_copy_experts > before, n >= 4, "width {n}");
            assert_eq!(stats.moe_cpu_retries, 0, "width {n}");
            assert!((0..n).all(|i| eng.logits_lane(i).iter().all(|x| x.is_finite())));
        }
        eng.set_fast_config(0., 0., 0, false);
        assert!(!eng.resident_copy_verify_active(32));
        eng.verify_copy(&pool, &tokens, &[1.; 32]);
        assert_eq!(reference(&eng), strict);
    }

    #[cfg(all(feature = "npu-prefill", target_arch = "aarch64"))]
    #[test]
    fn resident_w4a8_copy_verify_matches_cpu_logits() {
        use crate::npu_prefill::{Config, TEST_NPU_MOE_PCT, TEST_W4A8_MOE_MODE};
        struct TempFile(std::path::PathBuf);
        impl Drop for TempFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        struct W4a8ModeGuard(Option<oxn::wfmt::W4a8MoeMode>);
        impl W4a8ModeGuard {
            fn set(mode: oxn::wfmt::W4a8MoeMode) -> Self {
                Self(TEST_W4A8_MOE_MODE.with(|cell| cell.replace(Some(mode))))
            }
        }
        impl Drop for W4a8ModeGuard {
            fn drop(&mut self) {
                TEST_W4A8_MOE_MODE.with(|cell| cell.set(self.0));
            }
        }
        struct MoePctGuard(Option<Option<usize>>);
        impl MoePctGuard {
            fn set(pct: usize) -> Self {
                Self(TEST_NPU_MOE_PCT.with(|cell| cell.replace(Some(Some(pct)))))
            }
        }
        impl Drop for MoePctGuard {
            fn drop(&mut self) {
                TEST_NPU_MOE_PCT.with(|cell| cell.set(self.0));
            }
        }
        let path = std::env::temp_dir().join(format!("moe-copy-cos-{}.gguf", std::process::id()));
        let _file1 = TempFile(path.clone());
        crate::testkit::mini_minicpm5_mixed_model(&path);
        let (plan, ws, pool) = load_prefill_test_parts(&path, 4);
        let mut eng = Engine::with_options(
            &plan,
            &ws,
            EngineConfig {
                n_ctx: 256,
                logits: true,
                trace: false,
                profile: false,
            },
            EngineOptions {
                verify_lanes: 32,
                ..EngineOptions::default()
            },
        )
        .unwrap();
        let prompt = [1, 2, 3, 4];
        let tokens: Vec<u32> = (0..32).map(|i| (i % 13) + 1).collect();
        eng.prefill(&pool, &prompt, 32).unwrap();
        // Compare CPU vs HMX across both full-K and pruned fixed-K, and PCT=100 vs PCT=60.
        let mut cfg_pruned = crate::engine::FastModeV2Config::strict();
        cfg_pruned.relax_delta = 0.20;
        cfg_pruned.moe_k_mid = 4;
        cfg_pruned.moe_k_floor = 4;
        cfg_pruned.moe_min_k = 4;
        cfg_pruned.moe_edge_first = 1;
        cfg_pruned.moe_edge_last = 0;
        cfg_pruned.npu_verify = true;

        let mut cfg_full = crate::engine::FastModeV2Config::strict();
        cfg_full.relax_delta = 0.20;
        cfg_full.npu_verify = true;

        let mut cpu_refs = Vec::new();
        for (label, cfg) in [("full", cfg_full), ("pruned", cfg_pruned)] {
            eng.set_fast_config_v2(cfg);
            for n in [6usize, 16, 32] {
                eng.verify_copy_relaxed(&pool, &tokens[..n], &[1.; 32][..n]);
                let lanes: Vec<Vec<f32>> = (0..n).map(|i| eng.logits_lane(i).to_vec()).collect();
                cpu_refs.push((label, cfg, n, lanes));
            }
        }

        let attached = {
            let _mode = W4a8ModeGuard::set(oxn::wfmt::W4a8MoeMode::On);
            eng.enable_npu_prefill(
                &Gguf::open(&path).unwrap(),
                &ws.info.model_sha256,
                Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 4, oxn::CAPS_ALL)),
                Config {
                    pack_threads: 1,
                    ..Default::default()
                },
                pool.cpus(),
            )
        };
        assert_eq!(
            attached.unwrap().moe_hot_slots_per_layer,
            plan.desc.n_expert + 1
        );
        eng.npu_prefill.as_mut().unwrap().copy_verify = true;

        for pct in [100usize, 60] {
            let _pct = MoePctGuard::set(pct);
            for (label, cfg, n, ref_lanes) in &cpu_refs {
                eng.set_fast_config_v2(*cfg);
                let before = eng.npu_prefill_stats().unwrap().moe_zero_copy_experts;
                eng.verify_copy_relaxed(&pool, &tokens[..*n], &[1.; 32][..*n]);
                let after = eng.npu_prefill_stats().unwrap().moe_zero_copy_experts;
                assert!(after > before, "{label} pct={pct} n={n}: HMX did not fire");
                let mut min_cos = 1.0f64;
                let mut worst_diff = 0.0f32;
                for (i, exp) in ref_lanes.iter().enumerate().take(*n) {
                    let got = eng.logits_lane(i);
                    let (mut dot, mut na, mut nb, mut max_diff) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
                    for (&a, &b) in got.iter().zip(exp.iter()) {
                        dot += (a as f64) * (b as f64);
                        na += (a as f64) * (a as f64);
                        nb += (b as f64) * (b as f64);
                        max_diff = max_diff.max((a - b).abs());
                    }
                    let cos = dot / (na.sqrt() * nb.sqrt());
                    min_cos = min_cos.min(cos);
                    worst_diff = worst_diff.max(max_diff);
                    assert!(
                        got.iter().all(|x| x.is_finite()),
                        "{label} pct={pct} n={n} lane={i}: non-finite logit"
                    );
                    assert!(
                        cos > 0.97,
                        "{label} pct={pct} n={n} lane={i}: cos={cos:.6} max_diff={max_diff:.4}"
                    );
                }
                assert!(min_cos > 0.97 && worst_diff.is_finite());
            }
        }
        // Native Q4_K (`W4A8=Off`) through the exact same `resident_copy_moe` path must
        // match CPU logits to high cosine and exact top-1 across both PCT=100 and PCT=60.
        let path2 = std::env::temp_dir().join(format!("moe-copy-q4k-{}.gguf", std::process::id()));
        let _file2 = TempFile(path2.clone());
        crate::testkit::mini_minicpm5_mixed_model(&path2);
        let (plan2, ws2, pool2) = load_prefill_test_parts(&path2, 4);
        let mut eng2 = Engine::with_options(
            &plan2,
            &ws2,
            EngineConfig {
                n_ctx: 256,
                logits: true,
                trace: false,
                profile: false,
            },
            EngineOptions {
                verify_lanes: 32,
                ..EngineOptions::default()
            },
        )
        .unwrap();
        eng2.prefill(&pool2, &prompt, 32).unwrap();
        eng2.set_fast_config_v2(cfg_full);
        eng2.verify_copy_relaxed(&pool2, &tokens[..16], &[1.; 32][..16]);
        let cpu_q4k: Vec<Vec<f32>> = (0..16).map(|i| eng2.logits_lane(i).to_vec()).collect();
        {
            let _mode = W4a8ModeGuard::set(oxn::wfmt::W4a8MoeMode::Off);
            let _ = eng2
                .enable_npu_prefill(
                    &Gguf::open(&path2).unwrap(),
                    &ws2.info.model_sha256,
                    Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 4, oxn::CAPS_ALL)),
                    Config {
                        pack_threads: 1,
                        ..Default::default()
                    },
                    pool2.cpus(),
                )
                .unwrap();
        }
        eng2.npu_prefill.as_mut().unwrap().copy_verify = true;
        eng2.npu_prefill.as_mut().unwrap().fully_resident_w4a8_moe = true;
        for pct in [100usize, 60] {
            let _pct = MoePctGuard::set(pct);
            eng2.verify_copy_relaxed(&pool2, &tokens[..16], &[1.; 32][..16]);
            let mut min_cos = 1.0f64;
            let mut top1 = 0usize;
            for (i, exp) in cpu_q4k.iter().enumerate().take(16) {
                let got = eng2.logits_lane(i);
                let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for (&a, &b) in got.iter().zip(exp.iter()) {
                    dot += (a as f64) * (b as f64);
                    na += (a as f64) * (a as f64);
                    nb += (b as f64) * (b as f64);
                }
                min_cos = min_cos.min(dot / (na.sqrt() * nb.sqrt()));
                let am = |xs: &[f32]| {
                    xs.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0
                };
                if am(got) == am(exp) {
                    top1 += 1;
                }
            }
            assert!(
                min_cos > 0.999 && top1 == 16,
                "native Q4_K pct={pct}: min_cos={min_cos:.6} top1={top1}/16"
            );
        }
    }

    #[cfg(all(feature = "npu-prefill", target_arch = "aarch64"))]
    #[test]
    fn moe_nonfinite_last_row_rolls_back_every_worker_before_cpu_retry() {
        use crate::npu_prefill::{Config, MoeBatchPlan};
        let path = std::env::temp_dir().join(format!("moe-retry-{}.gguf", std::process::id()));
        crate::testkit::mixed_moe_fixture(&path, 256);
        let (plan, ws, pool) = load_prefill_test_parts(&path, 2);
        let mut eng = Engine::new(
            &plan,
            &ws,
            EngineConfig {
                n_ctx: 512,
                logits: false,
                trace: false,
                profile: false,
            },
        )
        .unwrap();
        eng.enable_npu_prefill(
            &Gguf::open(&path).unwrap(),
            &ws.info.model_sha256,
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAPS_ALL)),
            Config {
                pack_threads: 2,
                ..Default::default()
            },
            pool.cpus(),
        )
        .unwrap();
        std::fs::remove_file(path).unwrap();
        let npu = eng.npu_prefill.as_ref().unwrap();
        let view = npu.moe_staging().unwrap().full_view();
        let mut pf = Pf::new(
            &plan.desc,
            16,
            2,
            512,
            plan.head_chunk,
            pf_tiles(),
            KvType::F16,
            false,
            false,
            false,
        );
        assert!(!pf.prepare_copy_verify(1, 16));
        assert!(!pf.prepare_copy_verify(2, 17));
        let wave = MoeBatchPlan {
            routed_experts: vec![0],
            entries: vec![(false, 0, 16, 1, 0)],
            ..Default::default()
        };
        assert!(view.y_len >= 32 * 256 * 2);
        for poison in [false, true] {
            assert!(pf.prepare_copy_verify(2, 16));
            // SAFETY: the pool is idle and one complete output tile row fits.
            unsafe {
                pf.x.s(0..16 * 256).fill(3.0);
                pf.w.s(0..32).fill(1.0);
                for ids in pf.ids.s(0..32).as_chunks_mut::<2>().0 {
                    *ids = [0, 1];
                }
                let y = std::slice::from_raw_parts_mut(view.y_ptr.cast::<u16>(), 32 * 256);
                y.fill(0x3c00);
                if poison {
                    // Row 15 is the odd half of pair 7.
                    y[7 * 64 + 1] = 0xfc00;
                }
            }
            eng.pf_moe_build_order(&pf, 1, 0, 16, 0, 2, 8);
            pf.npu_moe_x_inited[0].store(true, Release);
            pool.run(|ctx| {
                // SAFETY: each worker exclusively owns its thread scratch.
                let ts = unsafe { &mut *pf.th[ctx.tid].get() };
                eng.pf_moe_finish_wave(
                    ctx,
                    &pf,
                    ts,
                    1,
                    npu,
                    view,
                    &wave,
                    0,
                    0,
                    16,
                    256,
                    8,
                    WaveLaunch::new(0, 0),
                    false,
                );
            });
            assert_eq!(pf.npu_moe_unpack_err[0].load(Acquire), poison);
            assert_eq!(npu.stats().moe_cpu_retries, u64::from(poison));
            // SAFETY: team joined. The retry leaves prior sums for final reduction.
            let x = unsafe { pf.x.s(0..16 * 256) };
            assert!(x.iter().all(|&v| v == if poison { 3.0 } else { 4.0 }));
        }
    }

    #[cfg(all(feature = "npu-prefill", target_arch = "aarch64"))]
    #[test]
    fn cpu_moe_tail_coalesced_bit_exact() {
        let path = std::env::temp_dir().join(format!("moe-tail-{}.gguf", std::process::id()));
        crate::testkit::mixed_moe_fixture(&path, 512);
        let (plan, ws, pool) = load_prefill_test_parts(&path, 4);
        std::fs::remove_file(path).unwrap();
        let eng = Engine::new(
            &plan,
            &ws,
            EngineConfig {
                n_ctx: 1024,
                logits: false,
                trace: false,
                profile: false,
            },
        )
        .unwrap();
        let pf = Pf::new(
            &plan.desc,
            16,
            4,
            1024,
            plan.head_chunk,
            pf_tiles(),
            KvType::F16,
            false,
            false,
            false,
        );
        let experts = [
            (9, 0),
            (6, 1),
            (5, 2),
            (4, 3),
            (3, 4),
            (2, 5),
            (2, 6),
            (1, 7),
        ];
        let act = ws.get(plan.layers[1].moe().gate_exps).qtype().act();
        // SAFETY: the team is idle. Both slots use the same 32 routed rows.
        unsafe {
            for t in 0..16 {
                let x: Vec<_> = (0..512)
                    .map(|c| ((t * 11 + c) % 17) as f32 * 0.01 - 0.08)
                    .collect();
                quantize_row_raw(act, x.as_ptr(), pf.actr.p(t * act.bytes(512)), 512);
            }
            for (off, order) in [(&pf.off, &pf.order), (&pf.off_b, &pf.order_b)] {
                off.s(0..9)
                    .copy_from_slice(&[0, 9, 15, 20, 24, 27, 29, 31, 32]);
                for (i, s) in order.s(0..32).iter_mut().enumerate() {
                    *s = i as u32;
                }
            }
        }
        for (slot, layer) in [(0, 1), (1, 2)] {
            let run = |batch| {
                for c in &pf.ctrs {
                    c.0.store(0, Relaxed);
                }
                let stride = 512 + DN_PAD;
                unsafe {
                    pf.dn.s(0..32 * stride).fill(f32::NAN);
                }
                pool.run(|ctx| {
                    // Each worker owns its scratch for the duration of the job.
                    let ts = unsafe { &mut *pf.th[ctx.tid].get() };
                    ts.step = 0;
                    for subset in experts.chunks(batch) {
                        eng.pf_moe_run_cpu_subset(ctx, &pf, ts, layer, slot, subset);
                    }
                });
                let mut bits = Vec::new();
                for row in unsafe { pf.dn.s(0..32 * stride) }.chunks_exact(stride) {
                    assert!(row[..512].iter().all(|v| v.is_finite()));
                    bits.extend(row[..512].iter().map(|v| v.to_bits()));
                }
                assert!(bits.iter().any(|&b| f32::from_bits(b) != 0.0));
                bits
            };
            assert_eq!(run(3), run(8));
        }
    }

    fn snapshot_pf_o(eng: &Engine<'_>, n: usize) -> Vec<f32> {
        let d = &eng.plan.desc;
        let len = n * d.n_head * d.head_dim;
        let guard = eng.pf[0].lock().unwrap();
        let pf = guard.as_ref().expect("pf scratch allocated");
        unsafe { pf.o.s(0..len).to_vec() }
    }

    #[test]
    fn hybrid_gpu_kvh_split_policy_and_cutoffs() {
        use crate::vk_attn::VkAttnMode;

        // Core split table: (h_kv, nth) -> gpu_kvh
        assert_eq!(hybrid_gpu_kvh_split(0, false), None);
        assert_eq!(hybrid_gpu_kvh_split(1, false), None);
        assert_eq!(hybrid_gpu_kvh_split(2, false), Some(1));
        assert_eq!(hybrid_gpu_kvh_split(2, true), Some(1));
        assert_eq!(hybrid_gpu_kvh_split(4, false), Some(2));
        assert_eq!(hybrid_gpu_kvh_split(4, true), Some(2));
        assert_eq!(hybrid_gpu_kvh_split(8, false), Some(5));
        assert_eq!(hybrid_gpu_kvh_split(8, true), Some(4));

        // Single-batch MiniCPM5 1K (n=983, p0=0 => n_kv=983, H_kv=2, GQA=16) -> 1 GPU + 1 CPU!
        assert_eq!(
            single_batch_vk_gpu_kvh(VkAttnMode::Auto, true, true, 128, 16, 2, 983, 983, false),
            Some(1)
        );
        // MiniCPM5 at exact 512 cutoff -> 1 GPU + 1 CPU.
        assert_eq!(
            single_batch_vk_gpu_kvh(VkAttnMode::Auto, true, true, 128, 16, 2, 512, 512, false),
            Some(1)
        );
        // Short prompt below 512 -> CPU only.
        assert_eq!(
            single_batch_vk_gpu_kvh(VkAttnMode::Auto, true, true, 128, 16, 2, 256, 256, false),
            None
        );
        // Short append n=128 at long context n_kv=2176 -> full GPU (0..2).
        assert_eq!(
            single_batch_vk_gpu_kvh(VkAttnMode::Auto, true, true, 128, 16, 2, 128, 2176, false),
            Some(2)
        );
        // Nanbeige Pass-1 tail (n=352, p0=2048 => n_kv=2400, H_kv=8, GQA=6) -> 5+3 (8c) / 4+4 (12c).
        assert_eq!(
            single_batch_vk_gpu_kvh(VkAttnMode::Auto, true, true, 128, 6, 8, 352, 2400, false),
            Some(5)
        );
        assert_eq!(
            single_batch_vk_gpu_kvh(VkAttnMode::Auto, true, true, 128, 6, 8, 352, 2400, true),
            Some(4)
        );
        // Off / disallowed auto / unsupported shape.
        assert_eq!(
            single_batch_vk_gpu_kvh(VkAttnMode::Off, true, true, 128, 6, 8, 512, 1024, false),
            None
        );
        assert_eq!(
            single_batch_vk_gpu_kvh(VkAttnMode::Auto, false, true, 128, 6, 8, 512, 1024, false),
            None
        );
        assert_eq!(
            single_batch_vk_gpu_kvh(VkAttnMode::On, false, true, 128, 6, 8, 64, 64, false),
            Some(8)
        );
        assert_eq!(
            single_batch_vk_gpu_kvh(VkAttnMode::On, false, true, 128, 6, 8, 256, 512, false),
            Some(5)
        );

        // DualPipe uA TokenSplit: calibrated for Nanbeige Dense (600/720) & MiniCPM5 MoE (680/800)
        // with 64-row alignment on 64-aligned p0 for lock-free persist_q8 & F16 share_kv.
        let nb_ua_8c =
            dual_ua_gpu_token_split_with_override(1280, 0, false, true, 6, true, false, None)
                .expect("Nanbeige 2K 8c uA split");
        assert_eq!(nb_ua_8c % 64, 0);
        assert!((960..=1024).contains(&nb_ua_8c), "nb_ua_8c={nb_ua_8c}");
        let nb_ua_12c =
            dual_ua_gpu_token_split_with_override(1280, 0, true, true, 6, true, false, None)
                .expect("Nanbeige 2K 12c uA split");
        assert_eq!(nb_ua_12c % 64, 0);
        assert!(nb_ua_12c > nb_ua_8c, "12c X1-85 should take >= 8c X1-45");
        let nb_ua_1k =
            dual_ua_gpu_token_split_with_override(512, 0, false, true, 6, true, false, None)
                .expect("Nanbeige 1K 8c uA 3-way split");
        assert_eq!(nb_ua_1k % 64, 0);
        assert_eq!(nb_ua_1k, 384);
        let mc_ua_8c =
            dual_ua_gpu_token_split_with_override(1152, 0, false, false, 16, false, false, None)
                .expect("MiniCPM5 2K 8c uA split");
        assert_eq!(mc_ua_8c % 64, 0);
        assert_eq!(mc_ua_8c, 1088);
        let mc_ua_12c =
            dual_ua_gpu_token_split_with_override(1152, 0, true, false, 16, false, false, None)
                .expect("MiniCPM5 2K 12c uA split");
        assert_eq!(mc_ua_12c % 64, 0);
        assert!(mc_ua_12c >= mc_ua_8c);
        // MiniCPM5 1K chunk 1 (p0+n_a < 1024) stays full GPU; chunk 2 (p0=512, n_a=512) splits.
        assert_eq!(
            dual_ua_gpu_token_split_with_override(576, 0, false, false, 16, false, false, None),
            None
        );
        let mc_ua_p512 =
            dual_ua_gpu_token_split_with_override(512, 512, false, false, 16, false, false, None)
                .expect("MiniCPM5 chunk2 uA split");
        assert_eq!((512 + mc_ua_p512) % 64, 0);
        // Guards & env overrides: 0 -> Some(0), 1000 -> None, force_vk_dual_cpu -> None.
        assert_eq!(
            dual_ua_gpu_token_split_with_override(1280, 0, false, true, 6, true, true, None),
            None
        );
        assert_eq!(
            dual_ua_gpu_token_split_with_override(128, 1024, false, true, 6, true, false, None),
            None
        );
        assert_eq!(
            dual_ua_gpu_token_split_with_override(256, 0, false, true, 6, true, false, None),
            None
        );
        assert_eq!(
            dual_ua_gpu_token_split_with_override(1280, 0, false, true, 6, true, false, Some(0)),
            Some(0)
        );
        assert_eq!(
            dual_ua_gpu_token_split_with_override(1280, 0, false, true, 6, true, false, Some(1000)),
            None
        );
        assert_eq!(
            dual_ua_gpu_token_split_with_override(1280, 0, false, true, 6, true, false, Some(500)),
            Some(896)
        );
    }

    // Cooperative Vulkan submissions share process-wide slot buffers.
    // Each parity case owns both slots through readback and comparison.
    static VK_PARITY: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn pf_attention_hybrid_gpu_cpu_kv_head_split_minicpm5_f16_and_nanbeige_q8_parity() {
        let _slots = VK_PARITY.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("oxe-v0510-hybrid-kv-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mcpm_path = dir.join("minicpm5_gqa16_1l.gguf");
        let nb_path = dir.join("nanbeige_gqa6_1l.gguf");
        write_minicpm5_gqa16_1l(&mcpm_path);
        write_nanbeige_gqa6_1l(&nb_path);

        let cfg = EngineConfig {
            n_ctx: 1024,
            logits: true,
            trace: false,
            profile: false,
        };
        let n = 256usize;
        let pass1: Vec<u32> = (0..n).map(|i| ((i * 13 + 5) % 64) as u32).collect();
        let pass2: Vec<u32> = (0..n).map(|i| ((i * 29 + 11) % 64) as u32).collect();

        for &(label, path, kv_type, expect_gate, gpu_kvh) in &[
            (
                "MiniCPM5_F16_GQA16_gated",
                &mcpm_path,
                KvType::F16,
                true,
                1usize,
            ),
            (
                "Nanbeige_Q8_GQA6_ungated",
                &nb_path,
                KvType::KV8,
                false,
                5usize,
            ),
        ] {
            let (plan, ws, pool) = load_prefill_test_parts(path, 4);
            let d = &plan.desc;
            assert_eq!(d.has_attn_gate, expect_gate);
            let hd = d.head_dim;
            let nh = d.n_head;
            let nkv = d.n_head_kv;
            let group = nh / nkv;
            assert_eq!(hybrid_gpu_kvh_split(nkv, false), Some(gpu_kvh));

            let mk_eng = || {
                Engine::with_options(
                    &plan,
                    &ws,
                    cfg.clone(),
                    EngineOptions {
                        verify_lanes: 1,
                        mtp: None,
                        kv_type: Some(kv_type),
                    },
                )
                .unwrap()
            };

            let eng_cpu = mk_eng();
            let eng_gpu = mk_eng();
            let eng_hyb = mk_eng();

            // Populate identical prefix KV [0..256) on all 3 engines using CPU.
            {
                let _g1 = TestVkAttnOverrideGuard::new(&eng_cpu, TestVkAttnOverride::Off);
                let _g2 = TestVkAttnOverrideGuard::new(&eng_gpu, TestVkAttnOverride::Off);
                let _g3 = TestVkAttnOverrideGuard::new(&eng_hyb, TestVkAttnOverride::Off);
                eng_cpu.prefill(&pool, &pass1, n).unwrap();
                eng_gpu.prefill(&pool, &pass1, n).unwrap();
                eng_hyb.prefill(&pool, &pass1, n).unwrap();
            }

            // Pass 2: p0 = 256, n = 256 => n_kv = 512 (exact hybrid cutoff).
            let tok_cpu = {
                let _g = TestVkAttnOverrideGuard::new(&eng_cpu, TestVkAttnOverride::Off);
                eng_cpu.prefill(&pool, &pass2, n).unwrap()
            };
            let o_cpu = snapshot_pf_o(&eng_cpu, n);
            let logits_cpu = eng_cpu.logits().to_vec();

            crate::vk_attn::set_last_ok(false);
            let tok_gpu = {
                let _g = TestVkAttnOverrideGuard::new(&eng_gpu, TestVkAttnOverride::GpuKvh(nkv));
                eng_gpu.prefill(&pool, &pass2, n).unwrap()
            };
            let vk_ran_full = crate::vk_attn::last_ok();
            let o_gpu = snapshot_pf_o(&eng_gpu, n);

            crate::vk_attn::set_last_ok(false);
            let tok_hyb = {
                let _g =
                    TestVkAttnOverrideGuard::new(&eng_hyb, TestVkAttnOverride::GpuKvh(gpu_kvh));
                eng_hyb.prefill(&pool, &pass2, n).unwrap()
            };
            let vk_ran_hyb = crate::vk_attn::last_ok();
            let o_hyb = snapshot_pf_o(&eng_hyb, n);
            let logits_hyb = eng_hyb.logits().to_vec();

            assert_eq!(
                vk_ran_full, vk_ran_hyb,
                "{label}: full GPU and hybrid GPU Vulkan availability must agree"
            );

            // 1. CPU-computed heads [gpu_kvh * group .. nh) MUST be 0-ULP bit-for-bit exact vs full CPU!
            let gpu_q_heads = gpu_kvh * group;
            let mut cpu_head_mismatches = 0usize;
            let mut gpu_head_vs_full_mismatches = 0usize;
            let mut hyb_gpu_vals = Vec::with_capacity(n * gpu_q_heads * hd);
            let mut cpu_gpu_vals = Vec::with_capacity(n * gpu_q_heads * hd);
            for t in 0..n {
                for h in 0..nh {
                    let off = (t * nh + h) * hd;
                    let a = &o_hyb[off..off + hd];
                    let b_cpu = &o_cpu[off..off + hd];
                    let b_gpu = &o_gpu[off..off + hd];
                    if h >= gpu_q_heads {
                        for dd in 0..hd {
                            if a[dd].to_bits() != b_cpu[dd].to_bits() {
                                cpu_head_mismatches += 1;
                            }
                        }
                    } else {
                        hyb_gpu_vals.extend_from_slice(a);
                        cpu_gpu_vals.extend_from_slice(b_cpu);
                        for dd in 0..hd {
                            if a[dd].to_bits() != b_gpu[dd].to_bits() {
                                gpu_head_vs_full_mismatches += 1;
                            }
                        }
                    }
                }
            }

            let (o_ma_cpu, o_cos_cpu) = cos_sim_f32(&o_hyb, &o_cpu);
            let (o_ma_gpu, o_cos_gpu) = cos_sim_f32(&o_hyb, &o_gpu);
            let (gh_ma, gh_cos) = cos_sim_f32(&hyb_gpu_vals, &cpu_gpu_vals);
            let (lg_ma, lg_cos) = cos_sim_f32(&logits_hyb, &logits_cpu);
            eprintln!(
                "[hybrid pf_attention {label}] vk_ran={vk_ran_hyb} cpu_head_bit_mismatches={cpu_head_mismatches} gpu_head_vs_full_bit_mismatches={gpu_head_vs_full_mismatches} o_vs_cpu(cos={o_cos_cpu:.8}, max_abs={o_ma_cpu:.3e}) o_vs_gpu(cos={o_cos_gpu:.8}, max_abs={o_ma_gpu:.3e}) gpu_heads_vs_cpu(cos={gh_cos:.8}, max_abs={gh_ma:.3e}) logits(cos={lg_cos:.8}, max_abs={lg_ma:.3e})"
            );

            assert_eq!(
                cpu_head_mismatches, 0,
                "{label}: CPU heads {gpu_kvh}..{nkv} must be 0-ULP bit-exact vs full CPU"
            );
            assert_eq!(
                gpu_head_vs_full_mismatches, 0,
                "{label}: GPU heads 0..{gpu_kvh} must be bit-identical to full GPU output"
            );
            assert!(
                o_cos_cpu >= 0.99999,
                "{label}: hybrid pf.o vs full CPU cos_sim={o_cos_cpu} < 0.99999"
            );
            assert!(
                o_cos_gpu >= 0.99999,
                "{label}: hybrid pf.o vs full GPU cos_sim={o_cos_gpu} < 0.99999"
            );
            assert!(
                gh_cos >= 0.99999,
                "{label}: GPU heads vs CPU cos_sim={gh_cos} < 0.99999"
            );
            assert!(
                lg_cos >= 0.999,
                "{label}: hybrid logits vs CPU cos_sim={lg_cos} < 0.999"
            );
            assert_eq!(tok_hyb, tok_cpu, "{label}: greedy argmax mismatch vs CPU");
            assert_eq!(tok_hyb, tok_gpu, "{label}: greedy argmax mismatch vs GPU");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pf_attention_tiled_head_range_cpu_split_and_dual_ua_bit_exact() {
        let dir =
            std::env::temp_dir().join(format!("oxe-v0510-head-range-cpu-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mcpm_path = dir.join("minicpm5_gqa16_1l.gguf");
        let nb_path = dir.join("nanbeige_gqa6_1l.gguf");
        write_minicpm5_gqa16_1l(&mcpm_path);
        write_nanbeige_gqa6_1l(&nb_path);

        let cfg = EngineConfig {
            n_ctx: 1024,
            logits: false,
            trace: false,
            profile: false,
        };
        let n = 256usize;
        let pass1: Vec<u32> = (0..n).map(|i| ((i * 7 + 3) % 64) as u32).collect();
        let pass2: Vec<u32> = (0..n).map(|i| ((i * 19 + 1) % 64) as u32).collect();

        for &(label, path, kv_type, split_at) in &[
            ("MiniCPM5_F16_split_1_1", &mcpm_path, KvType::F16, 1usize),
            ("Nanbeige_Q8_split_5_3", &nb_path, KvType::KV8, 5usize),
        ] {
            let (plan, ws, pool) = load_prefill_test_parts(path, 4);
            let eng = Engine::with_options(
                &plan,
                &ws,
                cfg.clone(),
                EngineOptions {
                    verify_lanes: 1,
                    mtp: None,
                    kv_type: Some(kv_type),
                },
            )
            .unwrap();
            {
                let _g = TestVkAttnOverrideGuard::new(&eng, TestVkAttnOverride::Off);
                eng.prefill(&pool, &pass1, n).unwrap();
                eng.prefill(&pool, &pass2, n).unwrap();
            }
            let ref_o = snapshot_pf_o(&eng, n);

            // Re-run `pf_attention_tiled_head_range` split into `0..split_at` and `split_at..nkv`
            // (covering both single-batch fallback and DualPipe uA/uB token ranges `t_off=0, n_a=128`
            // and `t_off=128, n_b=128`) into poisoned `pf.o` and assert 0 bit mismatches!
            let d = &eng.plan.desc;
            let nkv = d.n_head_kv;
            let att_w = d.n_head * d.head_dim;
            let n_ctx = eng.n_ctx;
            let p0 = n;
            let sentinel = f32::from_bits(0x7fc0_4321);

            let mut guard = eng.pf[0].lock().unwrap();
            let pf = guard.as_mut().unwrap();
            unsafe {
                pf.o.s(0..n * att_w).fill(sentinel);
            }
            for c in &pf.ctrs {
                c.0.store(0, Relaxed);
            }
            let fa2 = pf.fa2 && padded_n_kv(p0 + n - 1, n_ctx) > pf.cap;
            let lub = pf.lub.load(Relaxed).max(1);
            let pf_ref: &Pf = pf;
            pool.run(|ctx| {
                let tid = ctx.tid;
                let ts = unsafe { &mut *pf_ref.th[tid].get() };
                ts.step = 0;
                // DualPipe uA [0..128): split 0..split_at + split_at..nkv
                let n_a = 128usize;
                let fa2_a = pf_ref.fa2 && padded_n_kv(p0 + n_a - 1, n_ctx) > pf_ref.cap;
                eng.pf_attention_tiled_head_range(
                    pf_ref,
                    ts,
                    0,
                    0,
                    n_a,
                    p0,
                    tid,
                    fa2_a,
                    0..split_at,
                    |t| padded_n_kv(p0 + ((t / lub + 1) * lub).min(n) - 1, n_ctx),
                );
                eng.pf_attention_tiled_head_range(
                    pf_ref,
                    ts,
                    0,
                    0,
                    n_a,
                    p0,
                    tid,
                    fa2_a,
                    split_at..nkv,
                    |t| padded_n_kv(p0 + ((t / lub + 1) * lub).min(n) - 1, n_ctx),
                );
                // DualPipe uB [128..256): split 0..split_at + split_at..nkv
                let n_b = n - n_a;
                eng.pf_attention_tiled_head_range(
                    pf_ref,
                    ts,
                    0,
                    n_a,
                    n_b,
                    p0 + n_a,
                    tid,
                    fa2,
                    0..split_at,
                    |t| padded_n_kv(p0 + ((n_a + t) / lub + 1) * lub - 1, n_ctx),
                );
                eng.pf_attention_tiled_head_range(
                    pf_ref,
                    ts,
                    0,
                    n_a,
                    n_b,
                    p0 + n_a,
                    tid,
                    fa2,
                    split_at..nkv,
                    |t| padded_n_kv(p0 + ((n_a + t) / lub + 1) * lub - 1, n_ctx),
                );
                ctx.barrier();
            });
            let split_o = unsafe { pf_ref.o.s(0..n * att_w).to_vec() };
            drop(guard);

            let mismatches = ref_o
                .iter()
                .zip(split_o.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                mismatches, 0,
                "{label}: head-range CPU split must be 0-ULP bit-exact vs full tiled attention"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn w9_0_pf_tracer_chrome_json_format_and_lanes() {
        let mut tr = PfTracer::new(std::env::temp_dir().join("unused_pf_trace.json"));
        tr.record_span(
            "att_prep_uA",
            "cpu",
            PF_TRACE_LANE_CPU,
            0,
            10.0,
            120.5,
            None,
        );
        tr.mark_gpu_submit(0, 0, "vk_attn_uA");
        tr.mark_gpu_wait(0, Some("\"q_gpu\":512".into()));
        #[cfg(feature = "npu-prefill")]
        {
            tr.mark_hmx_dense_submit(0, "qkv_uA", 100);
            tr.mark_hmx_dense_wait(180);
        }
        let json = tr.to_chrome_trace_json();
        let val: serde_json::Value =
            serde_json::from_str(&json).expect("Chrome-trace JSON must parse cleanly");
        let evs = val["traceEvents"].as_array().expect("traceEvents array");
        assert!(
            evs.len() >= 6,
            "expected 4 metadata lanes + >=2 spans, got {}",
            evs.len()
        );
        assert!(evs
            .iter()
            .any(|e| e["name"] == "att_prep_uA" && e["cat"] == "cpu"));
        assert!(evs
            .iter()
            .any(|e| e["name"] == "vk_attn_uA" && e["cat"] == "gpu" && e["args"]["q_gpu"] == 512));
        #[cfg(feature = "npu-prefill")]
        assert!(evs
            .iter()
            .any(|e| e["name"] == "qkv_uA" && e["cat"] == "hmx" && e["args"]["dsp_us"] == 80.0));
    }

    #[test]
    fn w9_4_token_range_split_balance_and_bit_exact_parity() {
        let _slots = VK_PARITY.lock().unwrap_or_else(|e| e.into_inner());
        // 1. Verify exact causal FLOP balance for MiniCPM5 (H_kv=2) & Nanbeige (H_kv=8) across 1K/2K
        let q_1k = hybrid_gpu_token_split(1024, 0, false, None).expect("1K token split");
        assert_eq!(q_1k % 16, 0);
        // Causal FLOPs: q^2 / n^2 ~= 0.625 => q ~= 0.79 * 1024 ~= 800..816
        assert!(
            (784..=832).contains(&q_1k),
            "1K 8c q_gpu={q_1k} out of balanced range"
        );

        let q_ub_mc_8c =
            dual_ub_gpu_token_split_with_override(896, 1152, false, false, 16, false, false, None)
                .expect("MiniCPM5 2K uB 8c token split");
        assert_eq!(q_ub_mc_8c % 16, 0);
        assert!(
            (752..=816).contains(&q_ub_mc_8c),
            "MiniCPM5 2K uB 8c q_gpu_b={q_ub_mc_8c} out of ~85% FLOP range"
        );
        let q_ub_nb_8c =
            dual_ub_gpu_token_split_with_override(768, 1280, false, true, 6, true, false, None)
                .expect("Nanbeige 2K uB 8c token split");
        assert_eq!(q_ub_nb_8c % 16, 0);
        assert!(
            (448..=512).contains(&q_ub_nb_8c),
            "Nanbeige 2K uB 8c q_gpu_b={q_ub_nb_8c} out of ~58% FLOP range"
        );
        let q_ub_nb_12c =
            dual_ub_gpu_token_split_with_override(768, 1280, true, true, 6, true, false, None)
                .expect("Nanbeige 2K uB 12c token split");
        assert!(q_ub_nb_12c > q_ub_nb_8c);
        // Shorter 1K uB hides under uA FFN -> stays full GPU (`None`)
        assert_eq!(
            dual_ub_gpu_token_split_with_override(512, 512, false, false, 16, false, false, None),
            None
        );
        assert_eq!(
            dual_ub_gpu_token_split_with_override(
                896,
                1152,
                false,
                false,
                16,
                false,
                false,
                Some(0)
            ),
            Some(0)
        );
        assert_eq!(
            dual_ub_gpu_token_split_with_override(
                896,
                1152,
                false,
                false,
                16,
                false,
                false,
                Some(1000)
            ),
            None
        );

        // 2. Verify `persist_q8_stage_begin` append-only & invalidation invariants
        assert_eq!(crate::vk_attn::persist_q8_stage_begin(1, 1, 0, 0), 0);
        assert_eq!(
            crate::vk_attn::persist_q8_stage_begin(1, 1, 2048, 2048),
            2048
        );
        assert_eq!(
            crate::vk_attn::persist_q8_stage_begin(1, 1, 2048, 2100),
            2048
        );
        assert_eq!(crate::vk_attn::persist_q8_stage_begin(1, 1, 2048, 512), 512);
        assert_eq!(crate::vk_attn::persist_q8_stage_begin(1, 2, 2048, 2048), 0);

        // 3. End-to-end bit-exact parity of `TokenSplit` on MiniCPM5 (F16 gated GQA16, H_kv=2)
        //    and Nanbeige (KV8 ungated GQA6, H_kv=8) across 2 consecutive chunks!
        let dir = std::env::temp_dir().join(format!("oxe-w9-4-token-split-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mcpm_path = dir.join("minicpm5_gqa16_1l.gguf");
        let nb_path = dir.join("nanbeige_gqa6_1l.gguf");
        write_minicpm5_gqa16_1l(&mcpm_path);
        write_nanbeige_gqa6_1l(&nb_path);

        let cfg = EngineConfig {
            n_ctx: 1024,
            logits: true,
            trace: false,
            profile: false,
        };
        let n = 256usize;
        let q_gpu = hybrid_gpu_token_split(n, n, false, None).unwrap(); // p0=256, n=256 -> ~176
        let pass1: Vec<u32> = (0..n).map(|i| ((i * 13 + 5) % 64) as u32).collect();
        let pass2: Vec<u32> = (0..n).map(|i| ((i * 29 + 11) % 64) as u32).collect();

        for &(label, path, kv_type) in &[
            ("MiniCPM5_F16_TokenSplit", &mcpm_path, KvType::F16),
            ("Nanbeige_KV8_TokenSplit", &nb_path, KvType::KV8),
        ] {
            let (plan, ws, pool) = load_prefill_test_parts(path, 4);
            let d = &plan.desc;
            let att_w = d.n_head * d.head_dim;
            let nkv = d.n_head_kv;
            let mk_eng = || {
                Engine::with_options(
                    &plan,
                    &ws,
                    cfg.clone(),
                    EngineOptions {
                        verify_lanes: 1,
                        mtp: None,
                        kv_type: Some(kv_type),
                    },
                )
                .unwrap()
            };

            let eng_cpu = mk_eng();
            let eng_gpu = mk_eng();
            let eng_tok = mk_eng();

            // Pass 1 on CPU (prefix [0..256))
            {
                let _g1 = TestVkAttnOverrideGuard::new(&eng_cpu, TestVkAttnOverride::Off);
                let _g2 = TestVkAttnOverrideGuard::new(&eng_gpu, TestVkAttnOverride::Off);
                let _g3 = TestVkAttnOverrideGuard::new(&eng_tok, TestVkAttnOverride::Off);
                eng_cpu.prefill(&pool, &pass1, n).unwrap();
                eng_gpu.prefill(&pool, &pass1, n).unwrap();
                eng_tok.prefill(&pool, &pass1, n).unwrap();
            }

            // Pass 2 (p0=256, n=256): CPU vs Full GPU vs TokenSplit(q_gpu)
            let tok_cpu = {
                let _g = TestVkAttnOverrideGuard::new(&eng_cpu, TestVkAttnOverride::Off);
                eng_cpu.prefill(&pool, &pass2, n).unwrap()
            };
            let o_cpu = snapshot_pf_o(&eng_cpu, n);

            let tok_gpu = {
                let _g = TestVkAttnOverrideGuard::new(&eng_gpu, TestVkAttnOverride::GpuKvh(nkv));
                eng_gpu.prefill(&pool, &pass2, n).unwrap()
            };
            let o_gpu = snapshot_pf_o(&eng_gpu, n);

            let tok_split = {
                let _g =
                    TestVkAttnOverrideGuard::new(&eng_tok, TestVkAttnOverride::TokenSplit(q_gpu));
                eng_tok.prefill(&pool, &pass2, n).unwrap()
            };
            let o_split = snapshot_pf_o(&eng_tok, n);

            // GPU rows [0..q_gpu) MUST be 0-ULP bit-identical to Full GPU!
            let gpu_mismatches = o_split[..q_gpu * att_w]
                .iter()
                .zip(o_gpu[..q_gpu * att_w].iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            // CPU rows [q_gpu..n) MUST be 0-ULP bit-identical to Full CPU!
            let cpu_mismatches = o_split[q_gpu * att_w..]
                .iter()
                .zip(o_cpu[q_gpu * att_w..].iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                gpu_mismatches, 0,
                "{label}: GPU query rows [0..{q_gpu}) must be 0-ULP bit-identical to full GPU"
            );
            assert_eq!(
                cpu_mismatches, 0,
                "{label}: CPU query rows [{q_gpu}..{n}) must be 0-ULP bit-identical to full CPU"
            );
            assert_eq!(
                tok_split, tok_cpu,
                "{label}: TokenSplit argmax mismatch vs CPU"
            );
            assert_eq!(
                tok_split, tok_gpu,
                "{label}: TokenSplit argmax mismatch vs GPU"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v0513_t1b_neon_vt_transpose_bit_exact() {
        let specials: [f32; 12] = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            65504.0,
            -65504.0,
            70000.0,
            1e-7,
            -3.0517578e-5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.12345679,
        ];
        for &(n_toks, kvw, p_start, v_stride) in &[
            (1usize, 1usize, 0usize, 16usize),
            (7, 5, 3, 24),
            (8, 8, 0, 16),
            (13, 19, 5, 32),
            (31, 130, 17, 64),
            (32, 256, 32, 96),
            (65, 1024, 7, 128),
        ] {
            let mut vr = vec![0.0f32; n_toks * kvw];
            for tl in 0..n_toks {
                for r in 0..kvw {
                    let idx = tl * kvw + r;
                    vr[idx] = if idx % 37 == 0 {
                        specials[(idx / 37) % specials.len()]
                    } else {
                        ((idx as f32 * 0.0173).sin()) * 13.75 - ((r as f32) * 0.0031)
                    };
                }
            }
            let sentinel = 0xDEADu16;
            let mut vc_neon = vec![sentinel; kvw * v_stride];
            let mut vc_ref = vec![sentinel; kvw * v_stride];

            unsafe {
                vt_fp32_to_fp16_block(
                    vr.as_ptr(),
                    kvw,
                    vc_neon.as_mut_ptr(),
                    v_stride,
                    p_start,
                    n_toks,
                );
            }
            let mut h16 = [0u16; 1];
            for r in 0..kvw {
                for tl in 0..n_toks {
                    ops::fp32_to_fp16(&[vr[tl * kvw + r]], &mut h16);
                    vc_ref[r * v_stride + p_start + tl] = h16[0];
                }
            }
            assert_eq!(
                vc_neon, vc_ref,
                "vt_fp32_to_fp16_block mismatch on n_toks={n_toks} kvw={kvw} p_start={p_start} v_stride={v_stride}"
            );
        }
    }

    #[test]
    fn v0513_t1b_chunked_neon_rope_accuracy_and_lazy_q_fallback() {
        let dir = std::env::temp_dir().join(format!("oxe-v0513-t1b-prep-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mcpm_path = dir.join("minicpm5_gqa16_1l.gguf");
        let nb_path = dir.join("nanbeige_gqa6_1l.gguf");
        write_minicpm5_gqa16_1l(&mcpm_path);
        write_nanbeige_gqa6_1l(&nb_path);

        let cfg = EngineConfig {
            n_ctx: 1024,
            logits: false,
            trace: false,
            profile: false,
        };

        for &(label, path, kv_type, p0, n_sub, q_gpu) in &[
            (
                "MiniCPM5_NeoX_p0_0",
                &mcpm_path,
                KvType::F16,
                0usize,
                97usize,
                64usize,
            ),
            ("MiniCPM5_NeoX_p0_512", &mcpm_path, KvType::F16, 512, 97, 64),
            ("Nanbeige_Llama_p0_0", &nb_path, KvType::KV8, 0, 97, 64),
            ("Nanbeige_Llama_p0_512", &nb_path, KvType::KV8, 512, 97, 64),
        ] {
            let (plan, ws, pool) = load_prefill_test_parts(path, 4);
            let eng = Engine::with_options(
                &plan,
                &ws,
                cfg.clone(),
                EngineOptions {
                    verify_lanes: 1,
                    mtp: None,
                    kv_type: Some(kv_type),
                },
            )
            .unwrap();
            let d = &eng.plan.desc;
            let (hd, nh, nkv) = (d.head_dim, d.n_head, d.n_head_kv);
            let (group, att_w, kvw) = (nh / nkv, nh * hd, nkv * hd);
            let rb = kv8::row_bytes(hd);
            let k8 = eng.kv.k8();

            // Allocate Pf scratch via a tiny warm-up prefill.
            {
                let _g = TestVkAttnOverrideGuard::new(&eng, TestVkAttnOverride::Off);
                let dummy: Vec<u32> = (0..n_sub).map(|i| (i % 64) as u32).collect();
                eng.prefill(&pool, &dummy, n_sub).unwrap();
            }

            let mut guard = eng.pf[0].lock().unwrap();
            let pf = guard.as_mut().unwrap();
            // Fill deterministic inputs in pf.qkv, pf.kr, pf.vr and exact pf.rope for [p0..p0+n_sub).
            let mut qkv_in = vec![0.0f32; n_sub * att_w];
            let mut kr_in = vec![0.0f32; n_sub * kvw];
            let mut vr_in = vec![0.0f32; n_sub * kvw];
            for (i, v) in qkv_in.iter_mut().enumerate() {
                *v = ((i as f32 * 0.0317).sin()) * 2.5;
            }
            for (i, v) in kr_in.iter_mut().enumerate() {
                *v = ((i as f32 * 0.0513).cos()) * 2.0;
            }
            for (i, v) in vr_in.iter_mut().enumerate() {
                *v = ((i as f32 * 0.0719).sin()) * 1.75;
            }
            unsafe {
                pf.qkv.s(0..n_sub * att_w).copy_from_slice(&qkv_in);
                pf.kr.s(0..n_sub * kvw).copy_from_slice(&kr_in);
                pf.vr.s(0..n_sub * kvw).copy_from_slice(&vr_in);
                for t in 0..n_sub {
                    ffi::oxe_mrope_cache_init(
                        (p0 + t) as i64,
                        d.rope_sections.as_ptr(),
                        d.is_imrope as i32,
                        d.n_rot as i32,
                        d.n_rot as i64,
                        d.rope_freq_base,
                        1.0,
                        0.0,
                        d.rope_attn_factor,
                        32.0,
                        1.0,
                        d.n_ctx_train as i32,
                        0,
                        pf.rope.p(t * hd),
                    );
                }
            }

            // Compute exact scalar reference `qf_ref` and `k_ref` using `apply_rope_inplace`.
            let mut qf_ref = vec![0.0f32; n_sub * att_w];
            let mut k_ref = vec![0.0f32; n_sub * kvw];
            let mut tmp = vec![0.0f32; hd];
            for t in 0..n_sub {
                let cache = unsafe { pf.rope.s(t * hd..(t + 1) * hd) };
                for h in 0..nh {
                    tmp.copy_from_slice(&qkv_in[t * att_w + h * hd..t * att_w + (h + 1) * hd]);
                    super::apply_rope_inplace(&mut tmp, d.n_rot, cache, d.rope_neox);
                    qf_ref[t * att_w + h * hd..t * att_w + (h + 1) * hd].copy_from_slice(&tmp);
                }
                for kvh in 0..nkv {
                    tmp.copy_from_slice(&kr_in[t * kvw + kvh * hd..t * kvw + (kvh + 1) * hd]);
                    super::apply_rope_inplace(&mut tmp, d.n_rot, cache, d.rope_neox);
                    k_ref[t * kvw + kvh * hd..t * kvw + (kvh + 1) * hd].copy_from_slice(&tmp);
                }
            }

            // Poison `pf.q16` and `pf.q8` before running `pf_att_prep_range(..., cpu_q_start = q_gpu)`.
            let q16_sentinel = 0x5A5Au16;
            let q8_sentinel = 0xA5u8;
            unsafe {
                pf.q16.s(0..nh * pf.ub * hd).fill(q16_sentinel);
                if k8 {
                    pf.q8.s(0..nh * pf.ub * rb).fill(q8_sentinel);
                }
            }
            for c in &pf.ctrs {
                c.0.store(0, Relaxed);
            }
            let pf_ref: &Pf = pf;
            pool.run(|ctx| {
                let tid = ctx.tid;
                let ts = unsafe { &mut *pf_ref.th[tid].get() };
                ts.step = 0;
                eng.pf_att_prep_range(pf_ref, ts, 0, 0, n_sub, p0, tid, q_gpu);
                ctx.barrier();
            });

            // 1. Verify fused NEON RoPE `pf.qf` is 0-ULP bit-exact vs `apply_rope_inplace`
            //    (`max_abs < 1e-5`, in fact exact 0.0 on both NeoX and Llama!).
            let qf_got = unsafe { pf_ref.qf.s(0..n_sub * att_w).to_vec() };
            let mut max_abs = 0.0f32;
            let mut bit_mismatches = 0usize;
            for (&a, &b) in qf_got.iter().zip(qf_ref.iter()) {
                max_abs = max_abs.max((a - b).abs());
                if a.to_bits() != b.to_bits() {
                    bit_mismatches += 1;
                }
            }
            assert!(
                max_abs < 1e-5,
                "{label}: fused NEON RoPE pf.qf max_abs={max_abs:.3e} >= 1e-5"
            );
            assert_eq!(
                bit_mismatches, 0,
                "{label}: fused NEON RoPE pf.qf expected 0-ULP match vs apply_rope_inplace (max_abs={max_abs:.3e})"
            );

            // 2. Verify GPU-owned rows [0..q_gpu) skipped `pf.q16`/`pf.q8` (still hold sentinel!).
            for t in 0..q_gpu {
                for h in 0..nh {
                    let c = ((h / group) * pf_ref.ub + t) * group + h % group;
                    let row16 = unsafe { pf_ref.q16.s(c * hd..(c + 1) * hd) };
                    assert!(
                        row16.iter().all(|&x| x == q16_sentinel),
                        "{label}: GPU-owned row t={t} h={h} unexpectedly wrote pf.q16"
                    );
                    if k8 {
                        let row8 = unsafe { pf_ref.q8.s(c * rb..(c + 1) * rb) };
                        assert!(
                            row8.iter().all(|&x| x == q8_sentinel),
                            "{label}: GPU-owned row t={t} h={h} unexpectedly wrote pf.q8"
                        );
                    }
                }
            }

            // 3. Simulate GPU fault: materialize [0..q_gpu) lazily via `pf_materialize_cpu_q_range`
            //    and assert 0-ULP bit-exact `pf.q16`/`pf.q8` vs a full-CPU `cpu_q_start = 0` prep!
            for c in &pf_ref.ctrs {
                c.0.store(0, Relaxed);
            }
            pool.run(|ctx| {
                let tid = ctx.tid;
                let ts = unsafe { &mut *pf_ref.th[tid].get() };
                ts.step = 0;
                eng.pf_materialize_cpu_q_range(pf_ref, ts, 0, q_gpu, tid);
                ctx.barrier();
            });
            let q16_lazy = unsafe { pf_ref.q16.s(0..nh * pf_ref.ub * hd).to_vec() };
            let q8_lazy = if k8 {
                unsafe { pf_ref.q8.s(0..nh * pf_ref.ub * rb).to_vec() }
            } else {
                Vec::new()
            };

            // Run full `cpu_q_start = 0` prep into clean buffers and compare bit-for-bit!
            unsafe {
                pf_ref.q16.s(0..nh * pf_ref.ub * hd).fill(0);
                if k8 {
                    pf_ref.q8.s(0..nh * pf_ref.ub * rb).fill(0);
                }
            }
            for c in &pf_ref.ctrs {
                c.0.store(0, Relaxed);
            }
            pool.run(|ctx| {
                let tid = ctx.tid;
                let ts = unsafe { &mut *pf_ref.th[tid].get() };
                ts.step = 0;
                eng.pf_att_prep_range(pf_ref, ts, 0, 0, n_sub, p0, tid, 0);
                ctx.barrier();
            });
            for t in 0..n_sub {
                for h in 0..nh {
                    let c = ((h / group) * pf_ref.ub + t) * group + h % group;
                    let r0 = &q16_lazy[c * hd..(c + 1) * hd];
                    let r1 = unsafe { pf_ref.q16.s(c * hd..(c + 1) * hd) };
                    assert_eq!(r0, r1, "{label}: lazy q16 mismatch at t={t} h={h}");
                    if k8 {
                        let b0 = &q8_lazy[c * rb..(c + 1) * rb];
                        let b1 = unsafe { pf_ref.q8.s(c * rb..(c + 1) * rb) };
                        assert_eq!(b0, b1, "{label}: lazy q8 mismatch at t={t} h={h}");
                    }
                }
            }
            drop(guard);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[expect(clippy::manual_is_multiple_of)]
    fn v0513_t1b_dualpipe_ua_ub_token_split_bit_exact_parity() {
        let _slots = VK_PARITY.lock().unwrap_or_else(|e| e.into_inner());
        // Verify full DualPipe `uA` (`slot 0` [0..q_gpu_a) || CPU [q_gpu_a..n_a)) +
        // `uB` (`slot 1` [0..q_gpu_b) || CPU [q_gpu_b..n_b)) parity on MiniCPM5 (F16 gated GQA16)
        // and Nanbeige (KV8 ungated GQA6) for BOTH `p0 = 0` AND `p0 = 256` (multi-chunk!),
        // including `pf_att_prep_range(..., cpu_q_start = q_gpu)` and `share_kv` on 64-aligned uA!
        let dir = std::env::temp_dir().join(format!("oxe-v0513-t1b-dual-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mcpm_path = dir.join("minicpm5_gqa16_1l.gguf");
        let nb_path = dir.join("nanbeige_gqa6_1l.gguf");
        write_minicpm5_gqa16_1l(&mcpm_path);
        write_nanbeige_gqa6_1l(&nb_path);

        let cfg = EngineConfig {
            n_ctx: 1024,
            logits: false,
            trace: false,
            profile: false,
        };
        let n = 256usize;
        let n_a = 128usize;
        let n_b = n - n_a;
        let q_gpu_a = 64usize; // 64-aligned -> (p0 + q_gpu_a) % 64 == 0!
        let q_gpu_b = 80usize; // 16-aligned!
        let pass1: Vec<u32> = (0..n).map(|i| ((i * 11 + 3) % 64) as u32).collect();
        let pass2: Vec<u32> = (0..n).map(|i| ((i * 23 + 7) % 64) as u32).collect();

        for &(label, path, kv_type) in &[
            ("MiniCPM5_F16_DualSplit", &mcpm_path, KvType::F16),
            ("Nanbeige_KV8_DualSplit", &nb_path, KvType::KV8),
        ] {
            let (plan, ws, pool) = load_prefill_test_parts(path, 4);
            let d = &plan.desc;
            let (hd, nh, nkv) = (d.head_dim, d.n_head, d.n_head_kv);
            let att_w = nh * hd;
            let is_q8 = matches!(kv_type, KvType::KV8);
            let rb = kv8::row_bytes(hd);
            let scale = 1.0 / (hd as f32).sqrt();
            let mk_eng = || {
                Engine::with_options(
                    &plan,
                    &ws,
                    cfg.clone(),
                    EngineOptions {
                        verify_lanes: 1,
                        mtp: None,
                        kv_type: Some(kv_type),
                    },
                )
                .unwrap()
            };

            let eng_cpu = mk_eng();
            let eng_gpu = mk_eng();

            for &(chunk_idx, toks, p0) in &[(0usize, &pass1, 0usize), (1usize, &pass2, n)] {
                // Full CPU reference pass (populates KV + pf.qkv/kr/vr/rope/qf/o).
                {
                    let _g = TestVkAttnOverrideGuard::new(&eng_cpu, TestVkAttnOverride::Off);
                    eng_cpu.prefill(&pool, toks, n).unwrap();
                }
                let o_cpu = snapshot_pf_o(&eng_cpu, n);

                // Full GPU reference pass (same chunk).
                {
                    let _g =
                        TestVkAttnOverrideGuard::new(&eng_gpu, TestVkAttnOverride::GpuKvh(nkv));
                    eng_gpu.prefill(&pool, toks, n).unwrap();
                }
                let o_gpu = snapshot_pf_o(&eng_gpu, n);

                // Now execute DualPipe uA+uB TokenSplit directly on `eng_cpu`'s populated QKV buffers
                // (re-running `pf_att_prep_range` with `cpu_q_start = q_gpu_a / q_gpu_b`, Vulkan
                // slot 0 + slot 1 with `share_kv`, and CPU tails `[q_gpu_a..n_a)` + `[q_gpu_b..n_b)`!).
                let mut guard = eng_cpu.pf[0].lock().unwrap();
                let pf = guard.as_mut().unwrap();
                let n_ctx = eng_cpu.n_ctx;
                let ai = eng_cpu.att_index[0];
                let kv_len = nkv * n_ctx * hd;
                let kv_gen = eng_cpu.kv_gen.load(Acquire);
                let lub = pf.lub.load(Relaxed).max(1);
                let fa2_a = pf.fa2 && padded_n_kv(p0 + n_a - 1, n_ctx) > pf.cap;
                let fa2_b = pf.fa2 && padded_n_kv(p0 + n - 1, n_ctx) > pf.cap;
                let sentinel = f32::from_bits(0x7fc0_1357);
                unsafe {
                    pf.o.s(0..n * att_w).fill(sentinel);
                    pf.q16.s(0..nh * pf.ub * hd).fill(0x55AA);
                    if is_q8 {
                        pf.q8.s(0..nh * pf.ub * rb).fill(0xAA);
                    }
                }
                for c in &pf.ctrs {
                    c.0.store(0, Relaxed);
                }
                let pf_ref: &Pf = pf;
                let nth = pf_ref.nth;
                let vk_used = std::sync::atomic::AtomicBool::new(false);
                pool.run(|ctx| {
                    let tid = ctx.tid;
                    let ts = unsafe { &mut *pf_ref.th[tid].get() };
                    ts.step = 0;
                    let gate_a = if d.has_attn_gate {
                        Some(crate::vk_attn::VkGateInput::contiguous(
                            pf_ref.qkv.p(pf_ref.ub * att_w),
                            nh,
                        ))
                    } else {
                        None
                    };
                    let gate_b = if d.has_attn_gate {
                        Some(crate::vk_attn::VkGateInput::contiguous(
                            pf_ref.qkv.p((pf_ref.ub + n_a) * att_w),
                            nh,
                        ))
                    } else {
                        None
                    };

                    // 1. uA att_prep (skipping q16/q8 for GPU rows [0..q_gpu_a)) + launch slot 0
                    eng_cpu.pf_att_prep_range(pf_ref, ts, 0, 0, n_a, p0, tid, q_gpu_a);
                    if tid == 0 {
                        let zc_a = Some(crate::vk_attn::VkMtZeroCopyHints {
                            q_f32: pf_ref.qf.p(0),
                            k_f16: if !is_q8 {
                                eng_cpu.kcache.ptr_at(ai * kv_len)
                            } else {
                                std::ptr::null()
                            },
                            k_head_stride: n_ctx * hd,
                            vt_f16: if !is_q8 {
                                eng_cpu.vcache.ptr_at(eng_cpu.vrow(ai, 0))
                            } else {
                                std::ptr::null()
                            },
                            v_stride: eng_cpu.v_stride,
                            gate: gate_a,
                            out_f32: pf_ref.o.p(0),
                            k8_base: if is_q8 {
                                eng_cpu.kcache8.ptr_at(eng_cpu.k8row(ai, 0, 0))
                            } else {
                                std::ptr::null()
                            },
                            v8_base: if is_q8 {
                                eng_cpu.vcache8.ptr_at(eng_cpu.v8row(ai, 0, 0))
                            } else {
                                std::ptr::null()
                            },
                            kv_gen,
                        });
                        unsafe {
                            crate::vk_attn::mt_prepare(
                                0,
                                is_q8,
                                q_gpu_a,
                                nh,
                                nkv,
                                p0 + q_gpu_a,
                                p0 + n,
                                p0,
                                scale,
                                d.has_attn_gate,
                                false,
                                zc_a,
                            );
                        }
                    }
                    ctx.barrier();
                    let ua_ok = crate::vk_attn::mt_slot_ok(0);
                    if ua_ok {
                        unsafe {
                            if !is_q8 {
                                crate::vk_attn::mt_stage_f16_vt(
                                    0,
                                    q_gpu_a,
                                    nh,
                                    nkv,
                                    0,
                                    p0 + q_gpu_a,
                                    pf_ref.qf.p(0),
                                    eng_cpu.kcache.ptr_at(ai * kv_len),
                                    n_ctx * hd,
                                    eng_cpu.vcache.ptr_at(eng_cpu.vrow(ai, 0)),
                                    eng_cpu.v_stride,
                                    gate_a,
                                    tid,
                                    nth,
                                );
                            } else {
                                crate::vk_attn::mt_stage_q8(
                                    0,
                                    q_gpu_a,
                                    nh,
                                    nkv,
                                    0,
                                    p0 + q_gpu_a,
                                    pf_ref.qf.p(0),
                                    eng_cpu.kcache8.ptr_at(eng_cpu.k8row(ai, 0, 0)),
                                    n_ctx * rb,
                                    eng_cpu.vcache8.ptr_at(eng_cpu.v8row(ai, 0, 0)),
                                    n_ctx * rb,
                                    gate_a,
                                    tid,
                                    nth,
                                );
                            }
                        }
                        ctx.barrier();
                        if tid == 0 {
                            unsafe {
                                crate::vk_attn::mt_submit(0);
                            }
                        }
                    }

                    // 2. uB att_prep (skipping q16/q8 for GPU rows [0..q_gpu_b)) + launch slot 1
                    eng_cpu.pf_att_prep_range(pf_ref, ts, 0, n_a, n_b, p0 + n_a, tid, q_gpu_b);
                    let n_kv_a_gpu = p0 + q_gpu_a;
                    let n_kv_b_gpu = p0 + n_a + q_gpu_b;
                    let share_kv = ua_ok && n_kv_a_gpu % 64 == 0;
                    let kv_begin_b = if share_kv { n_kv_a_gpu } else { 0 };
                    if tid == 0 {
                        let zc_b = Some(crate::vk_attn::VkMtZeroCopyHints {
                            q_f32: pf_ref.qf.p(n_a * att_w),
                            k_f16: if !is_q8 {
                                eng_cpu.kcache.ptr_at(ai * kv_len)
                            } else {
                                std::ptr::null()
                            },
                            k_head_stride: n_ctx * hd,
                            vt_f16: if !is_q8 {
                                eng_cpu.vcache.ptr_at(eng_cpu.vrow(ai, 0))
                            } else {
                                std::ptr::null()
                            },
                            v_stride: eng_cpu.v_stride,
                            gate: gate_b,
                            out_f32: pf_ref.o.p(n_a * att_w),
                            k8_base: if is_q8 {
                                eng_cpu.kcache8.ptr_at(eng_cpu.k8row(ai, 0, 0))
                            } else {
                                std::ptr::null()
                            },
                            v8_base: if is_q8 {
                                eng_cpu.vcache8.ptr_at(eng_cpu.v8row(ai, 0, 0))
                            } else {
                                std::ptr::null()
                            },
                            kv_gen,
                        });
                        unsafe {
                            crate::vk_attn::mt_prepare(
                                1,
                                is_q8,
                                q_gpu_b,
                                nh,
                                nkv,
                                n_kv_b_gpu,
                                p0 + n,
                                p0 + n_a,
                                scale,
                                d.has_attn_gate,
                                share_kv,
                                zc_b,
                            );
                        }
                    }
                    ctx.barrier();
                    let ub_ok = crate::vk_attn::mt_slot_ok(1);
                    if ub_ok {
                        unsafe {
                            if !is_q8 {
                                crate::vk_attn::mt_stage_f16_vt(
                                    1,
                                    q_gpu_b,
                                    nh,
                                    nkv,
                                    kv_begin_b,
                                    n_kv_b_gpu,
                                    pf_ref.qf.p(n_a * att_w),
                                    eng_cpu.kcache.ptr_at(ai * kv_len),
                                    n_ctx * hd,
                                    eng_cpu.vcache.ptr_at(eng_cpu.vrow(ai, 0)),
                                    eng_cpu.v_stride,
                                    gate_b,
                                    tid,
                                    nth,
                                );
                            } else {
                                crate::vk_attn::mt_stage_q8(
                                    1,
                                    q_gpu_b,
                                    nh,
                                    nkv,
                                    kv_begin_b,
                                    n_kv_b_gpu,
                                    pf_ref.qf.p(n_a * att_w),
                                    eng_cpu.kcache8.ptr_at(eng_cpu.k8row(ai, 0, 0)),
                                    n_ctx * rb,
                                    eng_cpu.vcache8.ptr_at(eng_cpu.v8row(ai, 0, 0)),
                                    n_ctx * rb,
                                    gate_b,
                                    tid,
                                    nth,
                                );
                            }
                        }
                        ctx.barrier();
                        if tid == 0 {
                            unsafe {
                                crate::vk_attn::mt_submit(1);
                            }
                        }
                    }

                    // 3. uA CPU tail [q_gpu_a..n_a) + wait/copy slot 0 (or lazy fallback)
                    if ua_ok {
                        eng_cpu.pf_attention_tiled_range(
                            pf_ref,
                            ts,
                            0,
                            q_gpu_a,
                            n_a - q_gpu_a,
                            p0 + q_gpu_a,
                            tid,
                            fa2_a,
                            |t| {
                                padded_n_kv(
                                    p0 + (((q_gpu_a + t) / lub + 1) * lub).min(n_a) - 1,
                                    n_ctx,
                                )
                            },
                        );
                        if tid == 0 {
                            unsafe {
                                crate::vk_attn::mt_wait(0);
                            }
                        }
                        ctx.barrier();
                        unsafe {
                            crate::vk_attn::mt_copy_out(
                                0,
                                q_gpu_a,
                                nh,
                                nkv,
                                pf_ref.o.p(0),
                                tid,
                                nth,
                            );
                        }
                    } else {
                        eng_cpu.pf_materialize_cpu_q_range(pf_ref, ts, 0, q_gpu_a, tid);
                        ctx.barrier();
                        eng_cpu.pf_attention_tiled_range(
                            pf_ref,
                            ts,
                            0,
                            0,
                            n_a,
                            p0,
                            tid,
                            fa2_a,
                            |t| padded_n_kv(p0 + ((t / lub + 1) * lub).min(n_a) - 1, n_ctx),
                        );
                    }

                    // 4. uB CPU tail [q_gpu_b..n_b) + wait/copy slot 1 (or lazy fallback)
                    if ub_ok {
                        eng_cpu.pf_attention_tiled_range(
                            pf_ref,
                            ts,
                            0,
                            n_a + q_gpu_b,
                            n_b - q_gpu_b,
                            p0 + n_a + q_gpu_b,
                            tid,
                            fa2_b,
                            |t| {
                                padded_n_kv(
                                    p0 + n_a + (((q_gpu_b + t) / lub + 1) * lub).min(n_b) - 1,
                                    n_ctx,
                                )
                            },
                        );
                        if tid == 0 {
                            unsafe {
                                crate::vk_attn::mt_wait(1);
                            }
                        }
                        ctx.barrier();
                        unsafe {
                            crate::vk_attn::mt_copy_out(
                                1,
                                q_gpu_b,
                                nh,
                                nkv,
                                pf_ref.o.p(n_a * att_w),
                                tid,
                                nth,
                            );
                        }
                    } else {
                        eng_cpu.pf_materialize_cpu_q_range(pf_ref, ts, n_a, q_gpu_b, tid);
                        ctx.barrier();
                        eng_cpu.pf_attention_tiled_range(
                            pf_ref,
                            ts,
                            0,
                            n_a,
                            n_b,
                            p0 + n_a,
                            tid,
                            fa2_b,
                            |t| padded_n_kv(p0 + n_a + ((t / lub + 1) * lub).min(n_b) - 1, n_ctx),
                        );
                    }
                    ctx.barrier();
                    if tid == 0 {
                        vk_used.store(ua_ok && ub_ok, Relaxed);
                    }
                });

                let vk_used = vk_used.load(Relaxed);
                let o_dual = unsafe { pf_ref.o.s(0..n * att_w).to_vec() };

                // Also run full-CPU attention on the SAME `pf_att_prep_range` outputs via
                // `pf_materialize_cpu_q_range` (verifying 0-ULP bit-exact CPU tail rows AND
                // 0-ULP bit-exact lazy GPU-fault fallback!).
                unsafe {
                    pf_ref.o.s(0..n * att_w).fill(sentinel);
                }
                for c in &pf_ref.ctrs {
                    c.0.store(0, Relaxed);
                }
                pool.run(|ctx| {
                    let tid = ctx.tid;
                    let ts = unsafe { &mut *pf_ref.th[tid].get() };
                    ts.step = 0;
                    eng_cpu.pf_materialize_cpu_q_range(pf_ref, ts, 0, q_gpu_a, tid);
                    eng_cpu.pf_materialize_cpu_q_range(pf_ref, ts, n_a, q_gpu_b, tid);
                    ctx.barrier();
                    eng_cpu.pf_attention_tiled_range(pf_ref, ts, 0, 0, n_a, p0, tid, fa2_a, |t| {
                        padded_n_kv(p0 + ((t / lub + 1) * lub).min(n_a) - 1, n_ctx)
                    });
                    eng_cpu.pf_attention_tiled_range(
                        pf_ref,
                        ts,
                        0,
                        n_a,
                        n_b,
                        p0 + n_a,
                        tid,
                        fa2_b,
                        |t| padded_n_kv(p0 + n_a + ((t / lub + 1) * lub).min(n_b) - 1, n_ctx),
                    );
                    ctx.barrier();
                });
                let o_lazy_cpu = unsafe { pf_ref.o.s(0..n * att_w).to_vec() };
                drop(guard);

                // 1. CPU tail rows of DualPipe TokenSplit MUST be 0-ULP bit-exact vs full-CPU!
                let ua_cpu_bits = o_dual[q_gpu_a * att_w..n_a * att_w]
                    .iter()
                    .zip(o_lazy_cpu[q_gpu_a * att_w..n_a * att_w].iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let ub_cpu_bits = o_dual[(n_a + q_gpu_b) * att_w..n * att_w]
                    .iter()
                    .zip(o_lazy_cpu[(n_a + q_gpu_b) * att_w..n * att_w].iter())
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                assert_eq!(
                    ua_cpu_bits, 0,
                    "{label} chunk={chunk_idx}: uA CPU tail rows must be 0-ULP bit-exact vs full CPU"
                );
                assert_eq!(
                    ub_cpu_bits, 0,
                    "{label} chunk={chunk_idx}: uB CPU tail rows must be 0-ULP bit-exact vs full CPU"
                );

                // 2. End-to-end parity vs single-batch `pf_attention` (GPU rows vs Full GPU,
                //    CPU rows & lazy GPU-fault fallback vs Full CPU).
                let (ua_gpu_ma, ua_gpu_cos) = cos_sim_f32(
                    &o_dual[..q_gpu_a * att_w],
                    if vk_used {
                        &o_gpu[..q_gpu_a * att_w]
                    } else {
                        &o_cpu[..q_gpu_a * att_w]
                    },
                );
                let (ua_cpu_ma, ua_cpu_cos) = cos_sim_f32(
                    &o_dual[q_gpu_a * att_w..n_a * att_w],
                    &o_cpu[q_gpu_a * att_w..n_a * att_w],
                );
                let (ub_gpu_ma, ub_gpu_cos) = cos_sim_f32(
                    &o_dual[n_a * att_w..(n_a + q_gpu_b) * att_w],
                    if vk_used {
                        &o_gpu[n_a * att_w..(n_a + q_gpu_b) * att_w]
                    } else {
                        &o_cpu[n_a * att_w..(n_a + q_gpu_b) * att_w]
                    },
                );
                let (ub_cpu_ma, ub_cpu_cos) = cos_sim_f32(
                    &o_dual[(n_a + q_gpu_b) * att_w..n * att_w],
                    &o_cpu[(n_a + q_gpu_b) * att_w..n * att_w],
                );
                let (lazy_ma, lazy_cos) = cos_sim_f32(&o_lazy_cpu, &o_cpu);
                assert!(
                    ua_gpu_cos >= 0.999999,
                    "{label} chunk={chunk_idx}: uA GPU rows cos={ua_gpu_cos} ma={ua_gpu_ma:.3e}"
                );
                assert!(
                    ua_cpu_cos >= 0.999999,
                    "{label} chunk={chunk_idx}: uA CPU rows cos={ua_cpu_cos} ma={ua_cpu_ma:.3e}"
                );
                assert!(
                    ub_gpu_cos >= 0.999999,
                    "{label} chunk={chunk_idx}: uB GPU rows cos={ub_gpu_cos} ma={ub_gpu_ma:.3e}"
                );
                assert!(
                    ub_cpu_cos >= 0.999999,
                    "{label} chunk={chunk_idx}: uB CPU rows cos={ub_cpu_cos} ma={ub_cpu_ma:.3e}"
                );
                assert!(
                    lazy_cos >= 0.999999,
                    "{label} chunk={chunk_idx}: lazy GPU-fault CPU fallback cos={lazy_cos} ma={lazy_ma:.3e}"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn v0514_t2_vt_f16_to_v_f16_block_bit_exact() {
        let hd = 128usize;
        let v_stride = 96usize;
        let mut vt = vec![0u16; hd * v_stride];
        for d in 0..hd {
            for p in 0..v_stride {
                vt[d * v_stride + p] = ((d * 131 + p * 17 + 7) & 0x7bff) as u16;
            }
        }
        for &(p_start, n_toks) in &[(0usize, 32usize), (13, 37), (5, 7), (24, 64)] {
            let mut dst = vec![0u16; n_toks * hd];
            unsafe {
                vt_f16_to_v_f16_block(vt.as_ptr(), v_stride, p_start, n_toks, hd, dst.as_mut_ptr());
            }
            for tl in 0..n_toks {
                for d in 0..hd {
                    let got = dst[tl * hd + d];
                    let exp = vt[d * v_stride + p_start + tl];
                    assert_eq!(
                        got, exp,
                        "mismatch at p_start={p_start} n_toks={n_toks} tl={tl} d={d}"
                    );
                }
            }
        }
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn hybrid_gqa16_4k_gpu_overlap_overrides() {
        let split =
            |p| dual_npu_hybrid_splits(2048, 2048, 0, true, false, 16, true, Some(p), None, None);
        let (qa, qb, cpu_b, cpu_tail) = split(850);
        assert_eq!((qa, cpu_b, cpu_tail), (2048, 0, false));
        assert!(qb > split(600).1 && qb < 2048);
        assert_eq!(qb % 32, 0);
        assert_eq!(split(1000), (2048, 2048, 0, false));
    }

    #[cfg(feature = "npu-prefill")]
    #[test]
    fn v0515_wave10b_dualpipe_hybrid_splits_recalibration() {
        // MiniCPM5-like MoE (GQA=16, 2K chunk: n_a=1024, n_b=1024, p0=0):
        // Wave 10B (`attn_v2=true`) is 2.23x faster gated HMX attention than Wave 10A,
        // so Adreno gets a smaller `uB` share (finishes inside `uA MoE`) and HMX sweeps more!
        let (_qa_10a_8, qb_10a_8, cb_10a_8, _) =
            dual_npu_hybrid_splits(1024, 1024, 0, false, false, 16, false, None, None, None);
        let (_qa_10b_8, qb_10b_8, cb_10b_8, _) =
            dual_npu_hybrid_splits(1024, 1024, 0, false, false, 16, true, None, None, None);
        assert_eq!(cb_10a_8, 0);
        assert_eq!(cb_10b_8, 0);
        assert!(
            qb_10b_8 < qb_10a_8 && qb_10b_8 > 0,
            "8c MoE Wave 10B q_gpu_b ({qb_10b_8}) must be smaller than Wave 10A ({qb_10a_8})"
        );

        let (_qa_10a_12, qb_10a_12, _, _) =
            dual_npu_hybrid_splits(1024, 1024, 0, true, false, 16, false, None, None, None);
        let (_qa_10b_12, qb_10b_12, _, _) =
            dual_npu_hybrid_splits(1024, 1024, 0, true, false, 16, true, None, None, None);
        assert!(
            qb_10b_12 < qb_10a_12 && qb_10b_12 > qb_10b_8,
            "12c MoE Wave 10B q_gpu_b ({qb_10b_12}) must be < Wave 10A ({qb_10a_12}) and > 8c ({qb_10b_8})"
        );

        // Nanbeige-like Dense FFN (GQA=6, 2K chunk):
        // Wave 10B (`attn_v2=true`) leaves a larger HMX tail (`n_b - (q_gpu_b + q_cpu_b)`) than Wave 10A!
        let (_qa_d_10a, qb_d_10a, cb_d_10a, ua_cpu_10a) =
            dual_npu_hybrid_splits(1024, 1024, 0, false, true, 6, false, None, None, None);
        let (_qa_d_10b, qb_d_10b, cb_d_10b, ua_cpu_10b) =
            dual_npu_hybrid_splits(1024, 1024, 0, false, true, 6, true, None, None, None);
        assert!(ua_cpu_10a && ua_cpu_10b);
        assert!(cb_d_10b > 0 && qb_d_10b > 0);
        let hmx_10a = 1024 - (qb_d_10a + cb_d_10a);
        let hmx_10b = 1024 - (qb_d_10b + cb_d_10b);
        assert!(
            hmx_10b > hmx_10a,
            "8c Dense Wave 10B HMX tail ({hmx_10b}) must exceed Wave 10A ({hmx_10a})"
        );
    }

    #[test]
    fn v0519_turbo_skip_moe_select_tokens_protects_sinks_tail_and_ranks_activation_norm() {
        let de = 8usize;
        let nt = 1024usize;
        let mut xn = vec![0.0f32; nt * de];
        // Give token t an activation L2 energy proportional to t^2.
        for t in 0..nt {
            xn[t * de] = t as f32;
        }
        // 1. Short prompt or short chunk skips 0 tokens.
        assert!(select_turbo_skip_tokens(nt, 0, 2048, 50, &xn, de).is_empty());
        assert!(select_turbo_skip_tokens(256, 0, 4096, 50, &xn[..256 * de], de).is_empty());

        // 2. Leading chunk (gpos 0..1024 of 4096, keep_pct = 50):
        //    sinks 0..64 protected; lowest 480 middle tokens (64..544) skipped!
        let skipped = select_turbo_skip_tokens(nt, 0, 4096, 50, &xn, de);
        assert_eq!(skipped.len(), 480);
        assert!(skipped.iter().all(|&t| (64..544).contains(&t)));

        // 3. Tail chunk (gpos 3072..4096 of 4096, keep_pct = 50):
        //    last 256 tokens (local 768..1024) protected; NaN token never skipped!
        xn[12 * de] = f32::NAN;
        let skipped_tail = select_turbo_skip_tokens(nt, 3072, 4096, 50, &xn, de);
        assert_eq!(skipped_tail.len(), 384);
        assert!(skipped_tail.iter().all(|&t| t < 768 && t != 12));

        // 4. Verify L2-energy-preserving partial skip (ku=16, k_keep=4) & full skip (k_keep=0).
        let mut ids16: Vec<i32> = (0..16).collect();
        let mut w16: Vec<f32> = (0..16).map(|j| 0.4 - 0.015 * j as f32).collect();
        let orig_l2: f32 = w16.iter().map(|&x| x * x).sum();
        mask_turbo_skipped_token(&mut ids16, &mut w16, 4);
        assert_eq!(&ids16[..4], &[0, 1, 2, 3]);
        assert!(ids16[4..].iter().all(|&e| e == -1));
        assert!(w16[4..].iter().all(|&v| v == 0.0));
        let new_l2: f32 = w16[..4].iter().map(|&x| x * x).sum();
        assert!(
            (new_l2 - orig_l2).abs() < 1e-4,
            "L2 energy must be preserved: orig={orig_l2}, new={new_l2}"
        );

        let mut ids8: Vec<i32> = (0..8).collect();
        let mut w8: Vec<f32> = vec![0.125; 8];
        mask_turbo_skipped_token(&mut ids8, &mut w8, 0);
        assert!(ids8.iter().all(|&e| e == -1));
        assert!(w8.iter().all(|&v| v == 0.0));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn known_adreno_host_requires_wide_team_for_wide_split() {
        let Ok(dt) = std::fs::read("/proc/device-tree/compatible") else {
            return;
        };
        if let Some(elite) = classify_adreno_x1_85_from_dt_compatible(&String::from_utf8_lossy(&dt))
        {
            for nth in 8..=12 {
                assert_eq!(is_adreno_x1_85_host(nth), nth > 8 && elite);
            }
        }
    }

    #[test]
    fn v0519_frontier_c_adreno_x1_85_vs_x1_45_auto_attn_split() {
        // 1. Device-tree SoC SKU classification (6-SP X1-85 / X2 vs 2-SP X1-45 vs unknown)
        assert_eq!(
            classify_adreno_x1_85_from_dt_compatible("lenovo,yoga-slim7x\0qcom,x1e80100\0"),
            Some(true)
        );
        assert_eq!(
            classify_adreno_x1_85_from_dt_compatible("qcom,x2e80100\0"),
            Some(true)
        );
        assert_eq!(
            classify_adreno_x1_85_from_dt_compatible(
                "lenovo,purwa-ideacentre-mini-01q8x10\0qcom,x1p42100\0"
            ),
            Some(false)
        );
        assert_eq!(
            classify_adreno_x1_85_from_dt_compatible("generic,arm64-virt\0"),
            None
        );

        // 2. MoE (MiniCPM5, GQA=16): keep `NpuAttnMode::Auto` on `NpuHybrid` across both
        //    6-SP X1-85 and 2-SP X1-45 for 8/8 bit-exact greedy parity and peak 4K throughput
        //    (explicit GPU offload remains opt-in via OXE_NPU_ATTN_HYBRID_GPU_PERMILLE).
        assert!(!dual_attn_auto_prefers_legacy_gpu(
            true, false, 16, true, true, 2048
        ));
        assert!(!dual_attn_auto_prefers_legacy_gpu(
            true, false, 16, true, true, 4096
        ));
        assert!(!dual_attn_auto_prefers_legacy_gpu(
            true, false, 16, true, true, 8192
        ));
        assert!(!dual_attn_auto_prefers_legacy_gpu(
            false, false, 16, true, true, 2048
        ));
        assert!(!dual_attn_auto_prefers_legacy_gpu(
            false, false, 16, true, true, 4096
        ));

        // 3. Dense FFN (Nanbeige, GQA=6): preserves Wave 10B thresholds on both GPUs.
        assert!(dual_attn_auto_prefers_legacy_gpu(
            false, true, 6, true, true, 1024
        ));
        assert!(!dual_attn_auto_prefers_legacy_gpu(
            false, true, 6, true, true, 2048
        ));
        assert!(dual_attn_auto_prefers_legacy_gpu(
            true, true, 6, true, false, 2048
        ));
        assert!(!dual_attn_auto_prefers_legacy_gpu(
            true, true, 6, true, false, 4096
        ));
    }
}
