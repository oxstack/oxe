//! Adapter: the M2 decode engine (`crates/model`) behind the server's [`Engine`] trait.
//!
//! - Weights: the file-backed repacked cache (`model::weights`), plan and weights leaked for
//!   the life of the process (`model::load::open_static`).
//! - Threads: a [`sched::DetachedPool`], so the server may call from any blocking thread; the
//!   pool's own leader thread is worker 0 (pinned to the first cpu of `cpus`).
//! - Prefill of 2+ tokens is the batched prefill (`Engine::prefill`, M3.2: bit-identical to
//!   llama.cpp's batched prefill with the same ubatch size, logits of the last token only),
//!   optionally on its own pool (`--oxe-prefill-cpus`, e.g. more cores: prefill is compute
//!   bound). A single token is a decode step. Every call returns the full last-token logits.
//!   With MTP on, `Engine::prefill_nextn` (same KV, state and logits as `Engine::prefill`)
//!   also returns every position's h_nextn, which seeds the MTP KV (catch-up).
//! - Snapshots hold the recurrent state + position (+ the MTP's h of the last position);
//!   the KV cache stays in place.
//! - M3.1 MTP (`--spec-type draft-mtp --spec-draft-n-max N`, default per model, see
//!   [`default_mtp_depth`]): greedy requests (and sampled ones with `--mtp-sampled`) go through
//!   [`Engine::decode_spec`]; output is bit-identical to MTP off.

use crate::engine::{Engine, EngineError, FastMode, Result};
use model::dflash::{
    embed_token_from_weights, is_dflash2_gguf, is_dflash_gguf, DFlash2Driver, DFlash2Model,
    DsparkDriver, DsparkModel, DsparkSnapshot,
};
use model::engine::kv_growth::{KvGrowth, KV_CHUNK};
use model::engine::{
    Engine as Core, EngineConfig, EngineOptions, NanbeigeSpecDriver, RecurrentSnapshot,
};
use model::mtp::{MtpDriver, MtpWeights};
use model::weights::LoadOptions;
use sched::is_linux_m2;
use sched::{DetachedPool, Team};
use std::path::Path;
use std::time::Duration;

#[cfg(feature = "npu-device")]
struct PrefillRecipe {
    model: std::path::PathBuf,
    mode: String,
    go: Option<std::path::PathBuf>,
    cpus: Vec<usize>,
}

#[cfg(feature = "npu-device")]
struct Handoff {
    pack: Option<std::sync::Arc<oxn::vdraft_v2::OxvdPack>>,
    recipe: Option<PrefillRecipe>,
    decoding: bool,
    pressure_fallback: bool,
    depth: usize,
}

mod advisory;
impl OxeEngine {
    pub fn quest_sync_count(&self) -> usize {
        self.eng.quest_sync_count()
    }
    pub fn hydra_marginals(&self) -> Option<Vec<Option<f64>>> {
        self.eng
            .layer_costs()
            .map(|layers| layers.iter().map(|c| c.marginal_us()).collect())
    }
}
pub struct OxeEngine {
    #[cfg(target_os = "linux")]
    _compute: sched::ComputeReservation,
    advisory: Option<Box<advisory::Live>>,
    #[cfg(test)]
    pub(crate) http_states: Option<std::collections::BTreeMap<u64, Vec<u8>>>,
    eng: Core<'static>,
    kv_growth: Option<KvGrowth>,
    pub(crate) cow_pool: crate::cow_pool::Pool,
    pool: DetachedPool,
    /// prefill team when it differs from the decode cpus
    prefill_pool: Option<DetachedPool>,
    middle_pool: Option<DetachedPool>,
    thermal_step: u8,
    ubatch: usize,
    n_vocab: usize,
    /// MTP speculation (None = off)
    mtp: Option<MtpDriver>,
    /// DFlash / DSpark block-diffusion speculation (None = off; mutually exclusive with `mtp`/`dflash2`)
    dspark: Option<DsparkDriver>,
    /// Native DFlash2 speculation (e.g. `Nanbeige4.3-3B-Dflash2`; mutually exclusive with `mtp`/`dspark`)
    dflash2: Option<DFlash2Driver>,
    /// Zero-RAM lossless SAM + Loop-1-cached self-speculation for `Arch::Nanbeige` (fallback when no DFlash2 draft GGUF)
    nanbeige_spec: Option<NanbeigeSpecDriver>,
    /// identity of the MTP/DSpark head (its weight cache file name: source sha + layout), for state_id
    mtp_id: Option<String>,
    /// MTP depth the engine was built for (verify lanes - 1); per-request depths are <= this
    mtp_max_depth: usize,
    metal_chain: bool,
    triforce_depth: usize,
    quest_counters: (u64, u64),
    #[cfg(feature = "npu-prefill")]
    npu_prefill_identity: Option<String>,
    #[cfg(feature = "npu-device")]
    handoff: Handoff,
    /// MTP speculation was asked for (depth > 0) but the model has no usable MTP block: why. The
    /// engine then runs without speculation (`--spec-type none`), reported in /props.
    spec_fallback: Option<String>,
    /// v0.5.5: tenant-scoped cross-turn Suffix Automaton handle (`None` for ephemeral requests or
    /// when `OXE_WORKSPACE_SAM=0`).
    sam_scope: Option<crate::workspace_sam::WorkspaceSamScope>,
    /// True at the start of a new turn/restore/reset so `WorkspaceSam` inserts `TURN_SENTINEL`
    /// once before observing the next contiguous token stream.
    sam_scope_new_turn: bool,
    /// Reusable scratch buffer for cross-turn `WorkspaceSam` verbatim continuations.
    ws_sam_draft_buf: Vec<u32>,
    /// Reusable scratch buffer for gathering committed hidden taps on `WorkspaceSam` bypass steps.
    ws_commit_taps: Vec<f32>,
    lexicon: crate::workspace_sam::Lexicon,
    /// Lightweight tokenizer-derived indentation mapper for warm code-edit copy re-anchoring.
    indent_table: model::dflash::IndentReanchorTable,
    /// Evidence from contiguous exact matches in this turbo request.
    turbo_copy: Option<model::CopyRamp>,
    copy_budget: usize,
    /// Row budget for greedy Nanbeige workspace copies, zero for strict.
    copy_rows: usize,
    prefer_workspace: bool,
    fast_replay: bool,
    packed_replay: bool,
    // Per-request baseline. Driver counters can span multiple prompts.
    short_draft_start: Option<(u64, u64, u64)>,
    /// End of a fully accepted workspace burst in this request.
    copy_end: Option<usize>,
    copy_horizon: model::dflash::CopyHorizon,
    logit_pool: crate::engine::LogitPool,
    /// `(pos0, committed_count)` when the last speculative step ran via `OxeEngine`'s cross-turn
    /// `WorkspaceSam` bypass (so `spec_rewind` rewinds target + draft state cleanly).
    ws_last_step: Option<(usize, usize)>,
    #[cfg(test)]
    sampled_tree_steps: usize,
}

// Moved to `model::mtp` so `oxe admission` resolves the very same defaults.
pub use model::mtp::{default_mtp_depth, mtp_head_path, ORNITH_GRAFT_DEPTH};

enum RecurrentPoint {
    Raw(RecurrentSnapshot),
    Packed(crate::cache::Frame),
}
pub struct OxeSnapshot {
    rec: RecurrentPoint,
    /// MTP driver state at the snapshot position (CACHE-PERFECT P2b, G3): q, the pending catch-up
    /// pairs (tokens + target h rows) and the target h_nextn of position pos-1 (the draft input).
    /// A restore imports it exactly, so a resumed MTP run has the uninterrupted run's draft state.
    mtp: Option<MtpState>,
    /// DSpark / DFlash2 driver state at the snapshot position (KV length + SAM token history;
    /// live KV stays in place for RAM restore and is written/read via `kv_rows_*` for disk snapshots).
    dspark: Option<DsparkSnapshot>,
    /// DFlash2 driver snapshot (mutually exclusive with `dspark`).
    dflash2: Option<DsparkSnapshot>,
    /// Optional Nanbeige SAM token history for RAM snapshot restore (zero disk format change).
    nanbeige_sam: Option<Vec<u32>>,
}

/// [`MtpDriver::export_state`]: (q, catch-up tokens, their h rows, h_prev).
pub struct MtpState {
    q: usize,
    cu_tok: Vec<u32>,
    cu_h: Vec<f32>,
    hl: Vec<f32>,
}

impl MtpState {
    fn of(d: &MtpDriver) -> MtpState {
        let (q, cu_tok, cu_h, hl) = d.export_state();
        MtpState {
            q,
            cu_tok,
            cu_h,
            hl,
        }
    }
    fn bytes(&self) -> usize {
        4 * (self.cu_tok.len() + self.cu_h.len() + self.hl.len()) + 8
    }
    /// snapshot file part: u64 q, u64 n, n u32 tokens, n*ne f32 h rows, ne f32 h_prev (LE)
    fn write(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(&(self.q as u64).to_le_bytes())?;
        w.write_all(&(self.cu_tok.len() as u64).to_le_bytes())?;
        for t in &self.cu_tok {
            w.write_all(&t.to_le_bytes())?;
        }
        for x in self.cu_h.iter().chain(&self.hl) {
            w.write_all(&x.to_le_bytes())?;
        }
        Ok(())
    }
    fn read(r: &mut dyn std::io::Read, ne: usize, n_pos: usize) -> std::io::Result<MtpState> {
        let mut u = [0u8; 8];
        r.read_exact(&mut u)?;
        let q = u64::from_le_bytes(u) as usize;
        r.read_exact(&mut u)?;
        let n = u64::from_le_bytes(u) as usize;
        // the catch-up queue is a few positions (the MTP lanes); q + n is the snapshot position
        if n > 4096 || q.checked_add(n) != Some(n_pos) {
            return Err(std::io::Error::other(
                "MTP state does not match the snapshot position",
            ));
        }
        let mut b = vec![0u8; n * 4 + (n + 1) * ne * 4];
        r.read_exact(&mut b)?;
        let cu_tok = b[..n * 4]
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let f: Vec<f32> = b[n * 4..]
            .chunks(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let (h, hl) = f.split_at(n * ne);
        Ok(MtpState {
            q,
            cu_tok,
            cu_h: h.to_vec(),
            hl: hl.to_vec(),
        })
    }
}

/// Snapshot file tag after the recurrent part: no spec / MTP driver state v2 / DSpark KV v1 / DFlash2 KV v1.
/// (Tag 1, P2's h_prev only, is refused: the state store's format version moved with it.)
const SNAP_NO_MTP: u8 = 0;
const SNAP_MTP_V2: u8 = 2;
const SNAP_DSPARK_V1: u8 = 3;
const SNAP_DFLASH2_V1: u8 = 4;

impl OxeEngine {
    /// PREFILL-LONG: the prefill attention kernel choice of the model engine (default from
    /// `OXE_PF_ATTN`); changes [`Engine::arith_id`] when it changes the path taken.
    pub fn set_pf_attn(&mut self, mode: model::engine::PfAttn) {
        self.eng.set_pf_attn(mode);
    }

    /// PREFILL-POLICY: what `auto` resolves to (default `OXE_PF_ATTN_AUTO_MIN_KV` /
    /// `OXE_PF_ATTN_AUTO_KERNEL`); changes [`Engine::arith_id`] when it changes the path taken.
    pub fn set_pf_auto(&mut self, auto: model::engine::AutoPolicy) {
        self.eng.set_pf_auto(auto);
    }

    /// DEC-PB (v0.1.4): the V^T . p kernel of the tiled decode / verify attention (default
    /// `OXE_ATTN_OUT`, legacy). Bit-identical either way, so NOT part of [`Engine::arith_id`]: a
    /// state made under one kernel is resumed under the other (tests `dec_pb_*`).
    pub fn set_attn_out(&mut self, k: model::engine::AttnOut) {
        self.eng.set_attn_out(k);
    }

    pub fn attn_out(&self) -> model::engine::AttnOut {
        self.eng.attn_out()
    }

    /// PREFILL-POLICY: one start-up line naming the resolved prefill attention path.
    pub fn pf_attn_summary(&self) -> String {
        let (p, a) = (self.eng.pf_attn_path(), self.eng.pf_auto());
        let cut = p
            .cut_opt()
            .map_or(String::new(), |c| format!(" beyond n_kv {c}"));
        let min = a
            .min_kv
            .map_or("legacy (fa2 only above n_ctx 131072)".to_string(), |n| {
                n.to_string()
            });
        let g = self
            .eng
            .pf_attn_pfg()
            .map_or(String::new(), |gp| format!(" [pfg {}]", gp.tag()));
        format!(
            "prefill attention {}{cut}{g} (mode {}, auto min-kv {min}, auto kernel {})",
            p.name(),
            self.eng.pf_attn().name(),
            a.kernel.name()
        )
    }

    /// Load `model` (building the weight cache on first use) for decode on `cpus`.
    pub fn open(
        model: &Path,
        cpus: &[usize],
        n_ctx: usize,
    ) -> std::result::Result<OxeEngine, String> {
        Self::open_full(model, cpus, None, model::engine::UBATCH, n_ctx, 0)
    }

    /// As [`OxeEngine::open`], with batched prefill on `prefill_cpus` (default: the decode
    /// cpus) in ubatches of `ubatch` tokens (llama.cpp's `--ubatch-size`; 256 in production).
    pub fn open_with(
        model: &Path,
        cpus: &[usize],
        prefill_cpus: Option<&[usize]>,
        ubatch: usize,
        n_ctx: usize,
    ) -> std::result::Result<OxeEngine, String> {
        Self::open_full(model, cpus, prefill_cpus, ubatch, n_ctx, 0)
    }

    /// As [`OxeEngine::open_with`], with MTP speculation of `depth` draft tokens (0 = off).
    pub fn open_full(
        model: &Path,
        cpus: &[usize],
        prefill_cpus: Option<&[usize]>,
        ubatch: usize,
        n_ctx: usize,
        depth: usize,
    ) -> std::result::Result<OxeEngine, String> {
        Self::open_head(model, None, cpus, prefill_cpus, ubatch, n_ctx, depth)
    }

    /// As [`OxeEngine::open_full`], with the MTP block read from `head` (a sidecar GGUF) instead of
    /// the model file. `OXE_MTP_FROM` overrides both (experiments).
    pub fn open_head(
        model: &Path,
        head: Option<&Path>,
        cpus: &[usize],
        prefill_cpus: Option<&[usize]>,
        ubatch: usize,
        n_ctx: usize,
        depth: usize,
    ) -> std::result::Result<OxeEngine, String> {
        Self::open_cache(model, head, cpus, prefill_cpus, ubatch, n_ctx, depth, None)
    }

    /// As [`OxeEngine::open_head`] with the weight cache in `cache_dir` (tests: never the user's).
    #[allow(clippy::too_many_arguments)]
    pub fn open_cache(
        model: &Path,
        head: Option<&Path>,
        cpus: &[usize],
        prefill_cpus: Option<&[usize]>,
        ubatch: usize,
        n_ctx: usize,
        depth: usize,
        cache_dir: Option<std::path::PathBuf>,
    ) -> std::result::Result<OxeEngine, String> {
        Self::open_with_policy(
            model,
            head,
            cpus,
            prefill_cpus,
            ubatch,
            n_ctx,
            depth,
            cache_dir,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_with_policy(
        model: &Path,
        head: Option<&Path>,
        cpus: &[usize],
        prefill_cpus: Option<&[usize]>,
        ubatch: usize,
        n_ctx: usize,
        depth: usize,
        cache_dir: Option<std::path::PathBuf>,
        tight_mini: Option<model::weights::TightMiniCpm5>,
    ) -> std::result::Result<OxeEngine, String> {
        Self::open_for_server(
            model,
            head,
            cpus,
            prefill_cpus,
            ubatch,
            n_ctx,
            depth,
            cache_dir,
            tight_mini,
            None,
            None,
        )
    }

    /// Only the server knows which accelerator will own FastRPC at startup.
    #[allow(clippy::too_many_arguments)]
    pub fn open_for_server(
        model: &Path,
        head: Option<&Path>,
        cpus: &[usize],
        prefill_cpus: Option<&[usize]>,
        ubatch: usize,
        n_ctx: usize,
        depth: usize,
        cache_dir: Option<std::path::PathBuf>,
        tight_mini: Option<model::weights::TightMiniCpm5>,
        cpm5_pack: Option<&Path>,
        prefill: Option<&str>,
    ) -> std::result::Result<OxeEngine, String> {
        #[cfg(not(feature = "npu-device"))]
        let _ = (cpm5_pack, prefill);
        #[cfg(target_os = "linux")]
        let mut compute = cpus.to_vec();
        #[cfg(target_os = "linux")]
        compute.extend_from_slice(prefill_cpus.unwrap_or_default());
        #[cfg(target_os = "linux")]
        let reservation = sched::ComputeReservation::new(&compute);
        // OXE_WEIGHTS / OXE_WEIGHTS_BACKING=file|anon override; otherwise when OXE_THP != 0 and
        // MemAvailable has >= 2 GiB headroom over the weight file, promote to Backing::Anon
        // (chunked copy + MADV_HUGEPAGE -> 2 MiB AnonHugePages); else Backing::File + thp_collapse.
        // OXE_MLOCK=1 (--mlock): lock the arena, or fail to start
        let requested = model;
        let source = model::load::source_path(requested);
        let model = source.as_ref();
        let (backing, thp_collapse) = model::weights::resolve_thp_backing(model)?;
        // Only the automatic pressure path needs to check the policy against
        // the resolved source. Ordinary opens retain the original load path.
        let tight_mini =
            tight_mini.filter(|policy| gguf::Gguf::open(model).is_ok_and(|g| policy.matches(&g)));
        let pressure_sam = tight_mini.is_some();
        // Keep automatic backing reclaimable for large multi-PD layouts.
        let automatic = std::env::var_os("OXE_WEIGHTS").is_none()
            && std::env::var_os("OXE_WEIGHTS_BACKING").is_none();
        #[cfg(feature = "npu-device")]
        let multi_pd = automatic
            && reserves_fastrpc(prefill)
            && gguf::Gguf::open(model).is_ok_and(|g| {
                model::desc::ModelDesc::from_header(&g.header).is_ok_and(|desc| {
                    let kv = n_ctx
                        .saturating_mul(desc.n_layer)
                        .saturating_mul(desc.n_head_kv)
                        .saturating_mul(desc.head_dim)
                        .saturating_mul(4);
                    // Charge the CPU copy first when there is room for it and
                    // staging, but insufficient space for a full mirror too.
                    let cpu_first = std::fs::metadata(model).ok().is_some_and(|m| {
                        let working = (m.len() as usize).saturating_add(kv);
                        model::npu_prefill::host_headroom().is_some_and(|free| {
                            let spare = free.saturating_sub(working);
                            (6 << 30..12 << 30).contains(&spare)
                        })
                    });
                    (!cpu_first || (desc.arch == "minicpm5_moe" && n_ctx > 16384))
                        && multi_pd_prefill(
                            &desc,
                            oxn::wfmt::w4a8_moe_env_mode(),
                            std::env::var("OXE_NPU_TRIPLE_MOE").as_deref() == Ok("1"),
                        )
                })
            });
        #[cfg(not(feature = "npu-device"))]
        let multi_pd = false;
        let backing = launch_backing(backing, automatic, pressure_sam || multi_pd);
        let opt = LoadOptions {
            tight_mini,
            threads: cpus.len().max(1),
            backing,
            thp_collapse,
            mlock: std::env::var_os("OXE_MLOCK").is_some(),
            progress: cache_dir.is_none(),
            cache_dir,
            ..LoadOptions::default()
        };
        let (plan, ws) = model::load::open_static(requested, cpus.len(), n_ctx, &opt)?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if oxe_metal::resident_enabled() {
            match plan.desc.arch.as_str() {
                "minicpm5_moe" => oxe_metal::moe::prepare(),
                "nanbeige" => oxe_metal::prepare_nanbeige(),
                _ => {}
            }
        }
        // OXE_IDLE_SPIN_US (diagnostic): how long idle decode workers spin before sleeping
        // (default 200 us, as `oxe bench`); between tokens the server's own work decides
        // whether the team sleeps
        let spin = std::env::var("OXE_IDLE_SPIN_US")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(200);
        let pool = DetachedPool::new(cpus, Duration::from_micros(spin))
            .map_err(|e| format!("thread pool: {e}"))?;
        let prefill_pool = match prefill_cpus {
            Some(pc) if pc != cpus => Some(
                DetachedPool::new(pc, Duration::from_micros(200))
                    .map_err(|e| format!("prefill thread pool: {e}"))?,
            ),
            _ => None,
        };
        // Reuse the existing decode team at the lowest power level.
        // Only the M2 performance-first topology supports both intermediate steps.
        let middle_pool = if cpus == [4, 5, 6, 7]
            && prefill_cpus == Some(&[4, 5, 6, 7, 0, 1, 2, 3][..])
            && sched::thermal::pi_enabled()
            && is_linux_m2()
        {
            Some(
                DetachedPool::new(&[4, 5, 6, 7, 0, 1], Duration::from_micros(200))
                    .map_err(|e| format!("thermal thread pool: {e}"))?,
            )
        } else {
            None
        };
        let cfg = EngineConfig {
            n_ctx,
            logits: true,
            trace: false,
            profile: std::env::var("OXE_BATCH_PROFILE").as_deref() == Ok("1"),
        };
        let mut mtp_id = None;
        // Fit neural trees and high-confidence copies in one resident
        // submission, including the root lane.
        let lane_limit = model::engine::MAX_LANES;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let lane_limit = if plan.desc.arch == "minicpm5_moe" && oxe_metal::moe::decode_enabled() {
            lane_limit.min(16)
        } else {
            lane_limit
        };
        let mut spec_fallback = None;
        let triforce = std::env::var("OXE_TRIFORCE_QUEST").as_deref() == Ok("1")
            && plan.desc.arch == "minicpm5_moe"
            && n_ctx >= 8197
            && model::engine::KvType::for_model(&plan.desc)? == model::engine::KvType::F16;
        let mut depth = depth;

        // Auto-detect DFlash/DSpark/DFlash2 draft GGUF (`general.architecture == "dflash"`) from
        // `head` (`--draft-model` / `--oxe-dspark` / `--mtp-head`), `OXE_DFLASH2_MODEL`, or
        // `OXE_DSPARK_MODEL`.
        let dflash_src = if depth > 0 {
            head.filter(|p| is_dflash_gguf(p))
                .map(Path::to_path_buf)
                .or_else(|| {
                    std::env::var_os("OXE_DFLASH2_MODEL")
                        .map(std::path::PathBuf::from)
                        .filter(|p| is_dflash2_gguf(p))
                })
                .or_else(|| {
                    std::env::var_os("OXE_DSPARK_MODEL")
                        .map(std::path::PathBuf::from)
                        .filter(|p| is_dflash_gguf(p))
                })
        } else {
            None
        };

        let mut lexicon = crate::workspace_sam::Lexicon::default();
        let indent_table = match tokenizer::Tokenizer::from_gguf(model) {
            Ok(tok) => {
                lexicon = crate::workspace_sam::Lexicon::from_tokenizer(&tok);
                model::dflash::IndentReanchorTable::from_encoder(|s| {
                    let ids = tok.encode(s, false, false);
                    if ids.len() == 1 {
                        Some(ids[0])
                    } else {
                        None
                    }
                })
            }
            Err(_) => model::dflash::IndentReanchorTable::default(),
        };
        let verify_nthreads = verify_pool(&prefill_pool).map_or(0, |p| p.nthreads());
        let batch_max = crate::batch::batch_max_seqs_from_env();
        let batch_rows = if batch_max > 1 && plan.desc.n_recurrent() == 0 {
            (batch_max * 8).clamp(64, model::engine::MAX_BATCH_ROWS)
        } else {
            0
        };
        let (eng, mtp, mut dspark, mut dflash2, nanbeige_spec) = if let Some(src) = dflash_src {
            if is_dflash2_gguf(&src) {
                let has_ext_lm = matches!(
                    ws.get(plan.output).layout,
                    model::weights::Layout::Packed(_)
                );
                let dmodel = DFlash2Model::load_with_ctx(
                    &src,
                    model,
                    plan.desc.n_layer,
                    plan.desc.n_embd,
                    plan.desc.n_vocab,
                    Some(n_ctx),
                    opt.threads,
                    has_ext_lm,
                    |tok, out| embed_token_from_weights(plan, ws, tok, out),
                )?;
                let max_d = dmodel.cfg.max_draft_tokens();
                depth = if depth == 0 { max_d } else { depth.min(max_d) };
                let verify_lanes = if model::dflash::spec_2block_enabled_from_env() {
                    lane_limit
                } else {
                    (depth + 1).clamp(2, lane_limit)
                };
                let fname = src
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| src.display().to_string());
                mtp_id = Some(format!(
                    "dflash2:{fname}:{}:kv1{}",
                    dmodel.quant.name(),
                    dmodel.draft_kv_suffix()
                ));
                let looped_copy = cfg!(target_os = "linux") && plan.desc.arch == "nanbeige";
                let mut eng = Core::with_batch_rows(
                    plan,
                    ws,
                    cfg,
                    EngineOptions {
                        verify_lanes,
                        mtp: None,
                        kv_type: None,
                    },
                    verify_nthreads,
                    if looped_copy {
                        batch_rows.max(64)
                    } else {
                        batch_rows
                    },
                )?;
                let mut drv = DFlash2Driver::new(&mut eng, dmodel, depth)?;
                drv.short_dense_verify = plan.desc.arch == "nanbeige";
                eprintln!(
                    "oxe-server: DFlash2 speculative decoding on ({} layers, block {}, depth {}, lanes {}, verify_threads {}, causal={}, sw={}, vocab {}, sam={}, tree={}, 2block={}, taps {:?})",
                    drv.model.cfg.n_layer,
                    drv.model.cfg.block_size,
                    drv.depth,
                    verify_lanes,
                    eng.verify_nthreads(),
                    drv.model.cfg.causal,
                    drv.model.cfg.sliding_window,
                    drv.model.vocab_desc(),
                    drv.sam_enabled,
                    drv.tree_enabled,
                    drv.two_block_enabled,
                    drv.model.cfg.tap_layers,
                );
                (eng, None, None, Some(drv), None)
            } else {
                let mut dmodel = DsparkModel::load(
                    &src,
                    plan.desc.n_layer,
                    plan.desc.n_embd,
                    plan.desc.n_vocab,
                    n_ctx,
                    opt.threads,
                )?;
                if let Some(rows) = dmodel.apply_draft_vocab_from_env(model)? {
                    eprintln!("oxe-server: DSpark draft vocab restricted to {rows} rows");
                }
                let max_d = dmodel.cfg.max_draft_tokens();
                depth = if depth == 0 { max_d } else { depth.min(max_d) };
                let verify_lanes = if model::dflash::spec_2block_enabled_from_env() {
                    lane_limit
                } else {
                    (depth + 1).clamp(2, lane_limit)
                };
                let fname = src
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| src.display().to_string());
                mtp_id = Some(format!(
                    "dspark:{fname}:{}:kv1{}",
                    dmodel.quant.name(),
                    dmodel.draft_kv_suffix()
                ));
                let mut eng = Core::with_batch_rows(
                    plan,
                    ws,
                    cfg,
                    EngineOptions {
                        verify_lanes,
                        mtp: None,
                        kv_type: None,
                    },
                    verify_nthreads,
                    batch_rows,
                )?;
                let drv = DsparkDriver::new(&mut eng, dmodel, depth)?;
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                let drv = {
                    let mut drv = drv;
                    if plan.desc.arch == "minicpm5_moe"
                        && oxe_metal::resident_enabled()
                        && !oxe_metal::moe::decode_enabled()
                    {
                        drv.guard.prefer_plain_cooldown();
                    }
                    drv
                };
                eprintln!(
                    "oxe-server: DSpark speculative decoding on ({} layers, block {}, depth {}, lanes {}, verify_threads {}, quant {}, markov {}, stop {}, sam={}, 2block={}, taps {:?})",
                    drv.model.cfg.n_layer,
                    drv.model.cfg.block_size,
                    drv.depth,
                    verify_lanes,
                    eng.verify_nthreads(),
                    drv.model.quant.name(),
                    drv.model.markov_mode.name(),
                    drv.stop_policy_summary(),
                    drv.sam_enabled,
                    drv.two_block_enabled,
                    drv.model.cfg.tap_layers,
                );
                (eng, None, Some(drv), None, None)
            }
        } else if depth > 0
            && (pressure_sam
                || (plan.desc.arch_kind() == model::desc::Arch::Nanbeige
                    && plan.desc.num_loops >= 2
                    && model::engine::nanbeige_spec_env_enabled())
                || (plan.desc.transformer.is_some() && model::dflash::sam_enabled_from_env()))
        {
            let max_sam = if pressure_sam || plan.desc.transformer.is_some() {
                depth.min(lane_limit - 1)
            } else {
                lane_limit - 1
            };
            let loop1_d = depth.clamp(1, max_sam);
            depth = loop1_d;
            let eng = Core::with_options_and_verify_threads(
                plan,
                ws,
                cfg,
                EngineOptions {
                    verify_lanes: max_sam + 1,
                    mtp: None,
                    kv_type: None,
                },
                verify_nthreads,
            )?;
            let mut drv = NanbeigeSpecDriver::new(plan.desc.n_embd, loop1_d, max_sam);
            drv.loop1_enabled &= plan.desc.num_loops >= 2;
            eprintln!(
                "oxe-server: SAM lossless speculation on (sam={}, sam_max {}, verify_threads {}, loop1={}, loop1_depth {})",
                drv.sam_enabled, drv.max_sam_depth, eng.verify_nthreads(), drv.loop1_enabled, drv.depth
            );
            (eng, None, None, None, Some(drv))
        } else {
            // CI-TRUTH: draft-mtp on a model without an MTP block (and no usable sidecar head) is not a
            // load failure: warn and run without speculation (the output is the same, only slower)
            let mtp_weights = if depth > 0 && !triforce {
                // OXE_MTP_FROM=<gguf> (experiment, WP-D5): the MTP block from another GGUF of the same
                // shape; output is unchanged (exact verify), only acceptance can differ
                let src = std::env::var_os("OXE_MTP_FROM")
                    .map(std::path::PathBuf::from)
                    .or_else(|| head.map(Path::to_path_buf))
                    .unwrap_or_else(|| model.to_path_buf());
                // W4-4 b: a sidecar head is hashed from its own bytes (OXE_MODEL_SHA256 names the model)
                let head_opt = LoadOptions {
                    sha_from_env: src == model,
                    ..opt.clone()
                };
                match MtpWeights::load(&src, plan, &head_opt) {
                    Ok(w) => Some((src, w)),
                    Err(e) => {
                        let why = format!("no usable MTP block in {}: {e}", src.display());
                        eprintln!("oxe-server: WARNING: MTP speculative decoding (draft-mtp, depth {depth}) requested, but {why}; running without speculative decoding (--spec-type none behaviour)");
                        spec_fallback = Some(why);
                        depth = 0;
                        None
                    }
                }
            } else {
                None
            };
            if let Some((src, mut mwl)) = mtp_weights {
                // restricted-vocabulary draft head (WP-D3b): the sidecar's stored vocabulary, or
                // OXE_MTP_DRAFT_VOCAB=<ranking> [OXE_MTP_DRAFT_K=<k>] for experiments
                let rk = std::env::var_os("OXE_MTP_DRAFT_VOCAB").map(std::path::PathBuf::from);
                let k = std::env::var("OXE_MTP_DRAFT_K")
                    .ok()
                    .and_then(|v| v.parse().ok());
                if let Some(rows) = mwl.apply_draft_vocab(&src, model, rk.as_deref(), k)? {
                    eprintln!("oxe-server: MTP draft head restricted to {rows} rows");
                }
                let mw: &'static MtpWeights = Box::leak(Box::new(mwl));
                // own head: "true" (unchanged state id, existing prefix-store entries stay valid);
                // a foreign head: its weight cache name (source sha + layout)
                mtp_id = Some(if src == model {
                    "true".to_string()
                } else {
                    let c = &mw.store.info.cache_path;
                    format!(
                        "head:{}",
                        Path::new(c)
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| c.clone())
                    )
                });
                let eng = Core::with_options(
                    plan,
                    ws,
                    cfg,
                    EngineOptions {
                        verify_lanes: depth + 1,
                        mtp: Some(mw),
                        kv_type: None,
                    },
                )?;
                let d = MtpDriver::new(&eng, depth)?;
                (eng, Some(d), None, None, None)
            } else {
                let explicit_batch = std::env::var("OXE_HTTP_BATCH")
                    .is_ok_and(|v| v.trim().eq_ignore_ascii_case("on"))
                    || std::env::var_os("OXE_BATCH_MAX_SEQS")
                        .is_some_and(|v| !v.to_string_lossy().eq_ignore_ascii_case("auto"));
                let batch_lanes =
                    if batch_max > 1 && (plan.desc.n_recurrent() == 0 || explicit_batch) {
                        // Keep solo and recurrent depth bounded separately so non-speculative
                        // servers also unlock zero-RAM per-slot SAM drafting on warm code edits.
                        (batch_max * 4).min(if plan.desc.n_recurrent() == 0 {
                            lane_limit
                        } else {
                            16
                        })
                    } else {
                        1
                    };
                #[cfg(feature = "npu-device")]
                let batch_lanes = if plan.desc.arch == "minicpm5_moe" && cpm5_pack.is_some() {
                    batch_lanes.max(5)
                } else {
                    batch_lanes
                };
                let batch_lanes = if triforce {
                    depth = if depth == 0 { 6 } else { depth.min(6) };
                    batch_lanes.max(depth + 1)
                } else {
                    batch_lanes
                };
                if batch_lanes > 1 {
                    let eng = Core::with_batch_rows(
                        plan,
                        ws,
                        cfg,
                        EngineOptions {
                            verify_lanes: batch_lanes,
                            mtp: None,
                            kv_type: None,
                        },
                        verify_nthreads,
                        batch_rows,
                    )?;
                    (eng, None, None, None, None)
                } else {
                    (Core::new(plan, ws, cfg)?, None, None, None, None)
                }
            }
        };
        // Sample after loading the draft. The verified file pages remain
        // reclaimable, with no change to anonymous or locked allocations.
        if is_linux_m2()
            && matches!(plan.desc.arch.as_str(), "nanbeige" | "minicpm5_moe")
            && ws.info.backing == "file"
            && n_ctx <= 16_384
        {
            let context = eng
                .ctx_mem()
                .total(cpus.len(), prefill_cpus.unwrap_or(cpus).len());
            let budget = m2_file_budget(
                crate::cow_pool::headroom(),
                context,
                plan.desc.arch == "minicpm5_moe" && n_ctx <= 4608 && ubatch <= 1024,
            );
            if let Some(report) = ws.warm_file_cache(budget)? {
                eprintln!(
                    "oxe-server: warmed {} bytes of mapped weights",
                    report.bytes
                );
            }
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let eng = {
            let mut core = eng;
            oxe_metal::moe::attach(&mut core)?;
            if let Some(driver) = &mut dspark {
                driver.model.prepare_metal_draft(&core)?;
            }
            core
        };
        #[cfg(feature = "npu-device")]
        let handoff = {
            // Validate before startup, but do not claim FastRPC until greedy decode.
            let pack = cpm5_pack
                .filter(|_| {
                    mtp.is_none()
                        && dspark.is_none()
                        && dflash2.is_none()
                        && nanbeige_spec.is_none()
                })
                .and_then(|path| {
                    eng.prepare_cpm5_draft(path)
                        .map_err(|_| {
                            eprintln!("OXVD02 unavailable, continuing with target decoding");
                        })
                        .ok()
                });
            if pack.is_some() {
                depth = 4;
            }
            Handoff {
                pack,
                recipe: None,
                decoding: false,
                pressure_fallback: false,
                depth: 4,
            }
        };
        if let Some(d) = &mut dspark {
            d.set_indent_table(indent_table.clone());
        }
        if let Some(d) = &mut dflash2 {
            d.set_indent_table(indent_table.clone());
        }
        #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
        let eng = {
            let mut core = eng;
            if std::env::var_os("OXE_SPIRV_RESIDENT").as_deref() == Some(std::ffi::OsStr::new("1"))
            {
                core.attach_spirv(model)?;
                eprintln!("oxe: SPIR-V v5 experimental turbo prefill armed");
            }
            core
        };
        let mut eng = eng;
        let advisory = advisory::Live::open(model, &mut eng)?;
        Ok(OxeEngine {
            #[cfg(target_os = "linux")]
            _compute: reservation,
            advisory,
            #[cfg(test)]
            http_states: None,
            n_vocab: plan.desc.n_vocab,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            metal_chain: eng.mini_metal_active()
                && mtp.is_none()
                && dspark.is_none()
                && dflash2.is_none()
                && nanbeige_spec.is_none()
                && !triforce
                && std::env::var("OXE_METAL_CHAIN").as_deref() == Ok("on"),
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            metal_chain: false,
            cow_pool: crate::cow_pool::Pool::new(),
            kv_growth: None,
            eng,
            pool,
            prefill_pool,
            middle_pool,
            thermal_step: 0,
            ubatch: ubatch.max(1),
            mtp,
            dspark,
            dflash2,
            nanbeige_spec,
            mtp_id,
            mtp_max_depth: depth,
            quest_counters: (0, 0),
            triforce_depth: if triforce { depth.min(6) } else { 0 },
            spec_fallback,
            #[cfg(feature = "npu-prefill")]
            npu_prefill_identity: None,
            #[cfg(feature = "npu-device")]
            handoff,
            sam_scope: None,
            sam_scope_new_turn: false,
            ws_sam_draft_buf: Vec::with_capacity(model::engine::MAX_LANES),
            ws_commit_taps: Vec::new(),
            lexicon,
            indent_table,
            turbo_copy: None,
            copy_budget: 64,
            copy_rows: 0,
            prefer_workspace: false,
            fast_replay: false,
            packed_replay: false,
            short_draft_start: None,
            copy_end: None,
            copy_horizon: Default::default(),
            logit_pool: Default::default(),
            ws_last_step: None,
            #[cfg(test)]
            sampled_tree_steps: 0,
        })
    }
    /// Both SAM variants and companion drafts leave the native MTP slot empty.
    pub fn npu_prefill_compatible(&self) -> bool {
        self.mtp.is_none()
    }

    /// Match the worker's prompt schedule once offload initialization succeeds.
    #[cfg(feature = "npu-prefill")]
    pub fn set_prefill_ubatch(&mut self, size: usize) {
        self.ubatch = size.max(1);
    }

    /// Opt-in Hexagon HMX prefill offload (`device`, `device:w8`, `device:fp16`, `emu`, `emu:w8`, `emu:fp16`).
    /// For `device`, `--oxe-npu-go-file` is optional when `OXN_ATTENDED=1` is set (kept working if passed).
    #[cfg(feature = "npu-prefill")]
    pub fn enable_npu_prefill(
        &mut self,
        model: &Path,
        mode: &str,
        go: Option<&Path>,
        pack_cpus: &[usize],
    ) -> std::result::Result<(), String> {
        if !self.npu_prefill_compatible() {
            return Err("NPU prefill is incompatible with native MTP".into());
        }
        let (backend_mode, fmt_override) = match mode.split_once(':') {
            Some((m, f)) => (m, Some(f)),
            None => (mode, None),
        };
        if !["device", "emu"].contains(&backend_mode) {
            return Err(
                "--oxe-npu-prefill device|device:w8|device:fp16|emu|emu:w8|emu:fp16".into(),
            );
        }
        let weights = match fmt_override {
            None | Some("w8") => oxn::wfmt::WFmt::W8,
            Some("fp16") => oxn::wfmt::WFmt::Fp16,
            Some(other) => {
                return Err(format!(
                    "--oxe-npu-prefill: unsupported weight format {other:?} (expected w8 or fp16)"
                ))
            }
        };
        let g = gguf::Gguf::open(model).map_err(|e| e.to_string())?;
        let dir = model::weights::cache_dir(None)?;
        let sha = model::weights::model_sha256_opt(model, &dir, false)?;
        for t in &g.header.tensors {
            g.release_range(t, 0, t.bytes() as usize);
            g.drop_cache(t);
        }
        let stats = if backend_mode == "emu" {
            let backend: Box<dyn oxn::Backend> = Box::new(oxn::emu::Emu::new(8 << 20, 1));
            self.eng.enable_npu_prefill(
                &g,
                &sha,
                backend,
                model::npu_prefill::Config {
                    weights,
                    ..Default::default()
                },
                pack_cpus,
            )?
        } else {
            if let Some(go) = go {
                eprintln!("oxe-server: ready_before_device pid={}", std::process::id());
                let deadline = std::time::Instant::now() + Duration::from_secs(30);
                while !go.is_file() {
                    if std::time::Instant::now() > deadline {
                        return Err("NPU guard handshake timeout; device unopened".into());
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            } else if std::env::var("OXN_ATTENDED").as_deref() != Ok("1") {
                return Err(
                    "device prefill requires --oxe-npu-go-file guard handshake or OXN_ATTENDED=1"
                        .into(),
                );
            }
            #[cfg(feature = "npu-device")]
            {
                let has_moe = self.eng.plan.desc.has_moe_ffn();
                let est_dense_bytes =
                    model::npu_prefill::estimate_dense_weight_bytes(self.eng.plan, &g, weights);
                let probe = model::npu_prefill::device_session_probe(
                    has_moe,
                    est_dense_bytes,
                    model::npu_prefill::estimate_moe_w4a8_weight_bytes(self.eng.plan),
                );
                let start_ns = probe[0];
                if start_ns > 1 {
                    let reason = if has_moe {
                        "W4A8 MoE zero-copy residency"
                    } else {
                        "pure-dense model > 1.9 GiB"
                    };
                    eprintln!(
                        "oxe-server: {reason} (dense {:.1} MiB); starting CDSP probe at {start_ns} sessions (fallbacks {:?})",
                        est_dense_bytes as f64 / (1024.0 * 1024.0),
                        &probe[1..]
                    );
                }
                let mut last_err = String::new();
                let mut ok_stats = None;
                for (attempt, &nsess) in probe.iter().enumerate() {
                    let backend: Box<dyn oxn::Backend> = match oxn::device::Device::open(nsess) {
                        Ok(dev) => Box::new(dev),
                        Err(e) => {
                            last_err = e;
                            if attempt + 1 >= probe.len() {
                                return Err(last_err);
                            }
                            eprintln!(
                                "oxe-server: {nsess}-session CDSP open failed ({last_err}); trying {} CDSP session(s)",
                                probe[attempt + 1]
                            );
                            continue;
                        }
                    };
                    match self.eng.enable_npu_prefill(
                        &g,
                        &sha,
                        backend,
                        model::npu_prefill::Config {
                            weights,
                            kv_reserve: self.prefill_kv_reserve(),
                            ..Default::default()
                        },
                        pack_cpus,
                    ) {
                        Ok(s) => {
                            if s.pd_sessions > 1 || s.pd_sessions != nsess {
                                eprintln!(
                                    "oxe-server: npu-prefill active across {} CDSP sessions (initial probe {nsess})",
                                    s.pd_sessions
                                );
                            }
                            ok_stats = Some(s);
                            break;
                        }
                        Err(e) => {
                            let is_cap_err = e.contains("fastrpc_mmap")
                                || e.contains("rpcmem_alloc")
                                || e.contains("weight mappings exhausted")
                                || e.contains("FastRPC table");
                            last_err = e;
                            if !is_cap_err || attempt + 1 >= probe.len() {
                                return Err(last_err);
                            }
                            eprintln!(
                                "oxe-server: {nsess}-session PD FastRPC window exhausted ({last_err}); trying {} CDSP session(s)",
                                probe[attempt + 1]
                            );
                        }
                    }
                }
                ok_stats.ok_or(last_err)?
            }
            #[cfg(not(feature = "npu-device"))]
            {
                return Err("build with npu-device".into());
            }
        };
        let moe_suffix = if stats.moe_w4a8_layers > 0 {
            format!("-moew4a8-{}", stats.moe_w4a8_layers)
        } else {
            String::new()
        };
        self.cow_pool.clear();
        self.npu_prefill_identity = Some(format!(
            "{}-v3-rec-{}-mask{:016x}-rows32-1024-attn-{}{}",
            stats.weights_fmt,
            stats.recurrent_mode,
            stats.recurrent_mask,
            stats.attn_identity,
            moe_suffix,
        ));
        #[cfg(feature = "npu-device")]
        if backend_mode == "device"
            && (self.handoff.pack.is_some() || self.eng.plan.desc.arch == "minicpm5_moe")
        {
            self.handoff.recipe = Some(PrefillRecipe {
                model: model.into(),
                mode: mode.into(),
                go: go.map(Into::into),
                cpus: pack_cpus.into(),
            });
        }
        self.log_npu_prefill();
        Ok(())
    }
    #[cfg(feature = "npu-device")]
    fn prefill_kv_reserve(&self) -> usize {
        let total = self.eng.estimate_slot_kv_bytes(self.eng.n_ctx);
        // Account for the same unfilled suffix on admission, at handoff
        // and on restore. Live rows already count against both limits.
        if self.eng.plan.desc.arch == "minicpm5_moe"
            && (self.eng.n_ctx > 16_384 || sched::x1_elite())
        {
            total.saturating_sub(self.eng.pos().saturating_mul(self.eng.kv_row_bytes()))
        } else {
            total
        }
    }

    #[cfg(feature = "npu-device")]
    fn release_prefill_under_pressure(&mut self) {
        if self.handoff.recipe.is_none() || self.handoff.pack.is_some() || self.handoff.decoding {
            return;
        }
        // A one-token prompt segment can precede the first real NPU batch.
        // Keep a compact trunk with no duplicate experts mapped.
        if let Some(s) = self.eng.npu_prefill_stats() {
            if s.calls > 0 && (s.moe_hot_slabs > 0 || s.host_bank_bytes > 0) {
                let mini = self.eng.plan.desc.arch == "minicpm5_moe";
                let elite = mini && sched::x1_elite();
                // Elite uses separate prefill and decode teams. A grouped
                // 4K pass can leave over a GiB idle throughout the edits.
                // Release it once at handoff, keeping small verify buffers.
                if elite {
                    self.eng.trim_prefill_scratch();
                }
                let reserve = self.prefill_kv_reserve();
                let pressure = |eng: &Core<'_>| {
                    model::npu_prefill::decode_under_pressure(
                        eng.weights(),
                        reserve,
                        mini,
                        s.moe_w4a8_layers > 0,
                    )
                };
                if pressure(&self.eng) {
                    let retry = !elite
                        && mini
                        && self.eng.n_ctx > 16_384
                        && self.eng.trim_prefill_scratch();
                    self.release_mirrors_if(!retry || pressure(&self.eng));
                }
            }
        }
    }

    #[cfg(feature = "npu-device")]
    fn release_mirrors_if(&mut self, pressure: bool) {
        if self.handoff.pack.is_none()
            && self.handoff.recipe.is_some()
            && !self.handoff.decoding
            && pressure
        {
            self.cow_pool.clear();
            self.eng.release_npu_prefill();
            self.handoff.decoding = true;
            self.handoff.pressure_fallback = true;
            eprintln!("oxe-server: released prefill DMA and host mirrors under decode pressure");
        }
    }

    #[cfg(feature = "npu-device")]
    fn enter_draft(&mut self) {
        if self.handoff.decoding || self.handoff.depth == 0 {
            return;
        }
        let Some(pack) = self.handoff.pack.clone() else {
            return;
        };
        if self.handoff.recipe.is_some() {
            if self
                .eng
                .npu_prefill_stats()
                .is_none_or(|s| s.first_error.is_some())
            {
                return;
            }
            self.cow_pool.clear();
            self.eng.release_npu_prefill();
        }
        self.handoff.decoding = true;
        if self.eng.lease_cpm5_draft(pack).is_err() {
            eprintln!("OXVD02 lease unavailable, continuing with target decoding");
            self.handoff.pack = None;
        }
        self.eng.set_cpm5_depth(self.handoff.depth);
    }

    #[cfg(feature = "npu-device")]
    fn enter_prompt(&mut self) -> Result<()> {
        if !self.handoff.decoding {
            return Ok(());
        }
        self.restore_prompt(npu_strict_enabled())
    }

    #[cfg(feature = "npu-device")]
    fn restore_prompt(&mut self, require_device: bool) -> Result<()> {
        debug_assert!(self.handoff.decoding);
        if let Some(recipe) = self.handoff.recipe.take() {
            if !self.handoff.pressure_fallback {
                self.eng.release_cpm5_draft();
            }
            let identity = self.npu_prefill_identity.clone();
            let result = self.enable_npu_prefill(
                &recipe.model,
                &recipe.mode,
                recipe.go.as_deref(),
                &recipe.cpus,
            );
            if result.is_err() || self.npu_prefill_identity != identity {
                self.eng.release_npu_prefill();
                if self.handoff.pressure_fallback && !require_device {
                    // The restored PD geometry differs. Never persist a mixed
                    // prefix under either the old device or plain CPU key.
                    self.handoff.recipe = None;
                    self.handoff.decoding = false;
                    eprintln!("oxe-server: pressure changed prefill layout, continuing on CPU without persisted state");
                    return Ok(());
                }
                self.npu_prefill_identity = identity;
                self.handoff.recipe = Some(recipe);
                return Err(EngineError(
                    "cannot restore original NPU prefill backend".into(),
                ));
            }
        } else {
            return Ok(());
        } // No hardware prefill owner to restore.
        self.handoff.decoding = false;
        self.handoff.pressure_fallback = false;
        Ok(())
    }

    #[cfg(feature = "npu-prefill")]
    fn log_npu_prefill(&self) {
        if let Some(s) = self.eng.npu_prefill_stats() {
            // Cumulative backend intervals can overlap across sessions.
            if std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1") {
                if let Some(p) = self.eng.prefill_profile() {
                    eprintln!(
                        "oxe-server: prefill-profile {}",
                        serde_json::json!({
                            "threads": p.threads, "phases": p.names, "work_s": p.work_s,
                            "wait_s": p.wait_s, "sub_phases": p.sub_names, "sub_s": p.sub_s
                        })
                    );
                }
                if let Some(a) = &s.accelerator {
                    eprintln!(
                        "oxe-server: npu-profile {}",
                        serde_json::json!({
                            "gemm_calls": a.calls,
                            "gemm_s": a.gemm_s,
                            "dsp_us": a.dsp_us,
                            "pcycles": a.pcycles,
                            "hmx_pcycles": a.hmx_pcycles,
                            "deq_cycles": a.deq_cycles,
                            "input_s": s.input_s,
                            "output_s": s.output_s,
                            "lock_wait_s": s.lock_wait_s,
                            "attn_calls": s.attn_calls
                        })
                    );
                }
            }
            eprintln!(
                "oxe-server: npu-prefill {}",
                serde_json::json!({
                    "fmt": s.weights_fmt,
                    "prepared": s.prepared,
                    "calls": s.calls,
                    "verify_calls": s.verify_calls,
                    "rows": s.rows,
                    "vtcm_ffn_submissions": s.vtcm_ffn_submissions,
                    "moe_w4a8_layers": s.moe_w4a8_layers,
                    "moe_enabled": s.moe_enabled,
                    "moe_calls": s.moe_calls,
                    "moe_experts": s.moe_experts,
                    "moe_cpu_retries": s.moe_cpu_retries,
                    "moe_zero_copy_experts": s.moe_zero_copy_experts,
                    "moe_hot_slots_per_layer": s.moe_hot_slots_per_layer,
                    "moe_hot_slabs": s.moe_hot_slabs,
                    "reserved_dma_bytes": s.reserved_dma_bytes,
                    "pd_used_slots": s.pd_used_slots,
                    "pd_sessions": s.pd_sessions,
                    "attn_calls": s.attn_calls,
                    "attn_kv_q8_calls": s.attn_kv_q8_calls,
                    "first_error": s.first_error
                })
            );
        }
    }
}

/// `OXE_SMALL_PREFILL=N` (default 0 = off): prompt segments of at most N tokens run on the decode
/// team instead of the larger prefill team (MAGIC-PLAN MP-5: a 24-token tool turn spends 17% of
/// its thread time in barrier waits on 12 threads; the result does not depend on the team).
fn small_prefill_tokens() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("OXE_SMALL_PREFILL")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or_else(|| {
                if sched::is_apple_silicon() || sched::is_snapdragon() {
                    63
                } else {
                    0
                }
            })
    })
}
fn quiet_prefill() -> bool {
    static Q: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *Q.get_or_init(|| {
        std::env::var("OXE_PREFILL_QUIET")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

/// Defer DSpark's 5-layer prompt K/V projection out of `prefill` into `queue_target_features`
/// so Token #1 logits return with 0.0 ms speculative TTFT overhead (default ON; `=0` disables).
fn dspark_defer_prefill() -> bool {
    static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *D.get_or_init(|| {
        std::env::var("OXE_DSPARK_DEFER_PREFILL")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

/// Cap on lazily queued prompt taps before flushing older chunks so multi-10K prompts stay
/// bounded in RAM while keeping chunked 2K–4K prompts deferred past Token #1.
const DSPARK_DEFER_MAX_TOKENS: usize = 4096;

// Device routing can depend on either pool width. Preserve both in the key.
#[cfg(feature = "npu-prefill")]
fn npu_state_id(id: &str, npu: &str, decode: usize, prefill: usize, ubatch: usize) -> String {
    let tier = |n| u8::from(model::engine::is_adreno_x1_85_host(n));
    format!(
        "{id} npu-prefill={npu} teams={decode}/{prefill} ubatch={ubatch} adreno={}/{}",
        tier(decode),
        tier(prefill)
    )
}

#[cfg(all(test, feature = "npu-prefill"))]
#[test]
fn npu_state_id_separates_hybrid_schedules() {
    let key = |dec, pf, batch| npu_state_id("cpu", "auto-v2q8", dec, pf, batch);
    let control = key(8, 8, 2048);
    assert_ne!(control, key(8, 11, 2048));
    assert_ne!(control, key(11, 8, 2048));
    assert_ne!(control, key(8, 8, 1024));
}

// This identifies the whole scheduling policy, including CPU continuation
// and fallback. The store opens before the first prompt is submitted.
// Bump the version for changes to prompt arithmetic or the KV handoff.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
fn metal_state_id(
    id: String,
    enabled: bool,
    arch: &str,
    kv: model::engine::KvType,
    ubatch: usize,
) -> String {
    if enabled && matches!(arch, "nanbeige" | "minicpm5_moe") {
        let profile = std::env::var("OXE_METAL_RESIDENT_PROFILE").as_deref() == Ok("1");
        // The streamed MoE graph keeps the gate projection on Metal.
        // Never replay its KV under the resident CPU gate schedule.
        let bank = if std::env::var("OXE_METAL_LAYER_STREAM").as_deref() == Ok("1") {
            ":banks=2"
        } else {
            ""
        };
        let key = format!(
            "{id} prefill=metal-resident-v5:{arch}:{kv:?}:ubatch={ubatch}:profile={profile}{bank}"
        );
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if arch == "minicpm5_moe" && oxe_metal::moe::GPU_GATE {
            return format!("{key}:gpu-gate");
        }
        key
    } else {
        id
    }
}

// A nearly empty last panel still streams every dense matrix. For short
// inputs finish up to four rows on CPU with shared KV. Quiet checkpoint
// segments and normal prompts must use the same split.
#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
fn metal_first_chunk(arch: &str, rows: usize) -> usize {
    let tail = rows % 64;
    if arch == "nanbeige" && (64..512).contains(&rows) && tail <= 4 {
        rows - tail
    } else {
        rows
    }
}

#[test]
fn resident_dense_tail_keeps_full_tiles_and_long_prompts() {
    for rows in [32, 63, 64, 69, 128, 512, 513, 4096] {
        assert_eq!(metal_first_chunk("nanbeige", rows), rows);
    }
    for tail in 1..=4 {
        assert_eq!(metal_first_chunk("nanbeige", 64 + tail), 64);
        assert_eq!(metal_first_chunk("nanbeige", 448 + tail), 448);
        assert_eq!(metal_first_chunk("minicpm5_moe", 128 + tail), 128 + tail);
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn cold_resident_prompt_uses_graph_capacity_independent_of_cpu_ubatch() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mini.gguf");
    model::testkit::mini_minicpm5_context(&path, 256, 4096);
    let engine = OxeEngine::open_cache(
        &path,
        None,
        &[0],
        None,
        256,
        4096,
        0,
        Some(dir.path().join("cache")),
    )
    .unwrap();
    assert_eq!(engine.ubatch, 256);
    for rows in [257, 512, 2048, 4096] {
        assert_eq!(
            engine.strict_resident_prompt(rows),
            oxe_metal::resident_enabled()
        );
        assert_eq!(engine.strict_resident_chunk(rows), rows);
    }
    assert!(!engine.strict_resident_prompt(4097));
}

#[test]
fn resident_identity_separates_backend_layout_and_policy() {
    use model::engine::KvType::{F16, KV8};
    let cpu = "oxe-state-v1 att=44 conv=0 ssm=0 kv=kv8 mtp=false";
    let id = |enabled, arch, kv, batch| metal_state_id(cpu.into(), enabled, arch, kv, batch);
    let metal = id(true, "nanbeige", KV8, 4096);
    assert_eq!(cpu, id(false, "nanbeige", KV8, 4096));
    assert_eq!(cpu, id(true, "other", KV8, 4096));
    assert_ne!(cpu, metal);
    assert_ne!(metal, id(true, "nanbeige", F16, 4096));
    assert_ne!(metal, id(true, "nanbeige", KV8, 2048));
    assert_ne!(metal, id(true, "minicpm5_moe", F16, 4096));
    assert_eq!(metal, id(true, "nanbeige", KV8, 4096));
}

fn target_prompt(
    eng: &mut Core<'static>,
    team: &DetachedPool,
    tokens: &[u32],
    ubatch: usize,
    state_only: bool,
) -> Option<u32> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if let Some(anchor) = oxe_metal::resident_prompt(eng, tokens) {
        return (!state_only).then_some(anchor);
    }
    if state_only {
        eng.prefill_state_only(team, tokens, ubatch);
        None
    } else {
        eng.prefill(team, tokens, ubatch)
    }
}

/// Run batched target prefill (either `prefill_state_only` for intermediate chunks or full
/// `prefill` for the final chunk) while capturing hidden taps for DSpark and deferring the
/// 5-layer draft K/V projection via `queue_target_features` for zero-TTFT overhead.
fn dspark_prefill_batched(
    eng: &mut Core<'static>,
    d: &mut DsparkDriver,
    team: &DetachedPool,
    tokens: &[u32],
    ubatch: usize,
    state_only: bool,
    resident: Option<u32>,
) {
    let p0 = if resident.is_some() { 0 } else { eng.pos() };
    // No-op when kv_len == p0 && sam.len() == p0; clears any stale speculative rewind state.
    d.sync(p0);
    let t0 = std::time::Instant::now();
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let (g, injected) = if p0 == 0 && oxe_metal::resident_enabled() {
        let mut injected = false;
        let anchor = oxe_metal::resident_dspark(eng, tokens, &mut |features| {
            d.model
                .queue_prefill_features(team, features, p0, tokens.len());
            injected = true;
        });
        if let Some(tok) = anchor {
            ((!state_only).then_some(tok), injected)
        } else {
            if injected {
                d.model.reset();
            }
            let g = if state_only {
                eng.prefill_state_only(team, tokens, ubatch);
                None
            } else {
                eng.prefill(team, tokens, ubatch)
            };
            (g, false)
        }
    } else {
        (
            resident.or_else(|| target_prompt(eng, team, tokens, ubatch, state_only)),
            false,
        )
    };
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    let (g, injected) = (
        resident.or_else(|| {
            d.model
                .prefill_target(eng, team, tokens, ubatch, state_only)
        }),
        false,
    );
    let t1 = std::time::Instant::now();
    if !injected {
        d.model
            .queue_prefill_features(team, eng.tapped_prefill(), p0, tokens.len());
    }
    if !dspark_defer_prefill() {
        d.model.flush_pending(team);
    }
    d.sam.extend_slice(tokens);
    d.model.observe_tokens(tokens);
    if let Some(tok) = g {
        d.model.observe_tokens(&[tok]);
    }
    let t2 = std::time::Instant::now();
    d.stats.prefill_s += (t1 - t0).as_secs_f64();
    d.stats.prefill_inject_s += (t2 - t1).as_secs_f64();
    d.stats.prefill_tokens += tokens.len() as u64;
}

/// Run batched target prefill while capturing hidden taps for `DFlash2Driver` and deferring the
/// 5-layer draft K/V projection via `queue_target_features` for zero-TTFT overhead.
fn dflash2_prefill_batched(
    eng: &mut Core<'static>,
    d: &mut DFlash2Driver,
    team: &DetachedPool,
    tokens: &[u32],
    ubatch: usize,
    state_only: bool,
    resident: Option<u32>,
) {
    let p0 = if resident.is_some() { 0 } else { eng.pos() };
    d.sync(p0);
    let t0 = std::time::Instant::now();
    let g = resident.or_else(|| target_prompt(eng, team, tokens, ubatch, state_only));
    let t1 = std::time::Instant::now();
    let tapped = eng.tapped_prefill();
    let max_ctx = d.model.cfg.sliding_window;
    let tap_dim = if tokens.is_empty() {
        0
    } else {
        tapped.len() / tokens.len()
    };
    let defer_cap = DSPARK_DEFER_MAX_TOKENS.min(max_ctx);
    if tokens.len() > max_ctx {
        let skip = tokens.len() - max_ctx;
        if dspark_defer_prefill() && d.model.kv_len() == p0 {
            d.model
                .queue_target_features(&tapped[skip * tap_dim..], p0 + skip, max_ctx);
        } else {
            d.model
                .push_target_features(team, &tapped[skip * tap_dim..], p0 + skip, max_ctx);
        }
    } else if dspark_defer_prefill() && d.model.kv_len() == p0 {
        let cur_pending = d
            .model
            .kv_len()
            .saturating_sub(d.model.materialized_kv_len());
        // When defer_cap == max_ctx, queue_target_features already drops
        // out-of-window prefix taps in O(1); flushing them before dropping
        // wasted ~1s on prompts > 2048 tokens (chunked ubatch prefill).
        if defer_cap < max_ctx && cur_pending > 0 && cur_pending + tokens.len() > defer_cap {
            d.model.flush_pending(team);
        }
        d.model.queue_target_features(tapped, p0, tokens.len());
    } else {
        d.model.push_target_features(team, tapped, p0, tokens.len());
    }
    d.sam.extend_slice(tokens);
    d.model.observe_tokens(tokens);
    if let Some(tok) = g {
        d.model.observe_tokens(&[tok]);
    }
    let t2 = std::time::Instant::now();
    d.stats.prefill_s += (t1 - t0).as_secs_f64();
    d.stats.prefill_inject_s += (t2 - t1).as_secs_f64();
    d.stats.prefill_tokens += tokens.len() as u64;
}

// Small-context MiniCPM5 uses about 0.5 GiB of additional prompt scratch
// at 1024 rows. Reserve 640 MiB in addition to the context allocations.
// The file sweep is all-or-nothing and never pins the pages.
fn m2_file_budget(available: Option<usize>, context: usize, small_mini: bool) -> usize {
    let reserve = if small_mini {
        640 << 20
    } else {
        model::weights::AUTO_THP_HEADROOM_BYTES as usize
    };
    available
        .unwrap_or_default()
        .saturating_sub(context)
        .saturating_sub(reserve)
}

// The mixed Apple team is for wide prompt batches only. Do not price
// drafts for eight workers or enable an eight-worker verify schedule.
fn verify_pool(prefill: &Option<DetachedPool>) -> Option<&DetachedPool> {
    prefill
        .as_ref()
        .filter(|_| !sched::is_apple_silicon() && !sched::is_snapdragon())
}

fn prompt_team<'a>(
    wide: &'a Option<DetachedPool>,
    middle: &'a Option<DetachedPool>,
    decode: &'a DetachedPool,
    tokens: usize,
    step: u8,
) -> &'a DetachedPool {
    match step {
        1 => team_for(middle, decode, tokens),
        2 => decode,
        _ => team_for(wide, decode, tokens),
    }
}

/// The team for a prompt segment of `n_tokens` (fields, not `&self`: the caller also borrows `mtp`).
fn team_for<'a>(
    prefill_pool: &'a Option<DetachedPool>,
    pool: &'a DetachedPool,
    n_tokens: usize,
) -> &'a DetachedPool {
    match prefill_pool {
        Some(p) if n_tokens > small_prefill_tokens() => p,
        _ => pool,
    }
}

// A short local match can hide a longer workspace continuation on repetitive
// edits. Only the streaming MiniCPM5 verifier uses the DSpark threshold.
fn local_sam_min_match(streaming: bool) -> usize {
    if streaming {
        model::dflash::SAM_MIN_MATCH
    } else {
        3
    }
}

/// Build the trailing context slice `[..., anchor]` for `WorkspaceSam` queries without heap alloc.
#[inline]
fn build_workspace_sam_tail(
    live_tokens: &[u32],
    anchor: u32,
    buf: &mut [u32; crate::workspace_sam::SAM_QUERY_WINDOW],
) -> usize {
    let max_hist = crate::workspace_sam::SAM_QUERY_WINDOW - 1;
    let start = live_tokens.len().saturating_sub(max_hist);
    let hist = &live_tokens[start..];
    buf[..hist.len()].copy_from_slice(hist);
    buf[hist.len()] = anchor;
    hist.len() + 1
}

// A short local phrase can match the prompt while a full previous turn
// matches the entire copy window. Prefer the latter only for fixed-width
// MiniCPM5 replay and batched Nanbeige copies. Verify every edge.
fn wide_workspace_copy(
    history: &[u32],
    scope: Option<&crate::workspace_sam::WorkspaceSamScope>,
    anchor: u32,
    max_draft: usize,
    out: &mut Vec<u32>,
) -> bool {
    let Some(scope) = scope else { return false };
    let mut tail = [0; crate::workspace_sam::SAM_QUERY_WINDOW];
    let n = build_workspace_sam_tail(history, anchor, &mut tail);
    scope.try_draft_min_avail(&tail[..n], 32, 4, max_draft, out)
}

/// Try a cross-turn `WorkspaceSam` verbatim or indentation-reanchored continuation (`SAM-15`,
/// `min_match >= 6`, `min_avail >= 4`) ONLY when live session `SuffixAutomaton` does NOT match.
/// Returns `Some((source, match_len))` on hit so callers can compute empirical survivals.
#[allow(clippy::too_many_arguments)]
fn try_workspace_sam_bypass_reanchored(
    live_sam: &model::dflash::SuffixAutomaton,
    live_pos: usize,
    live_min_match: usize,
    live_min_avail: usize,
    allow_tiny: bool,
    scope: Option<&crate::workspace_sam::WorkspaceSamScope>,
    indent_table: &model::dflash::IndentReanchorTable,
    anchor: u32,
    max_draft: usize,
    out: &mut Vec<u32>,
) -> Option<(model::dflash::LinearCopySource, usize)> {
    out.clear();
    let scope = scope?;
    if max_draft < 4 {
        return None;
    }
    // Live session SAM always takes precedence when it has an active match.
    if live_sam.len() == live_pos
        && live_sam.try_draft(anchor, live_min_match, live_min_avail, max_draft, out)
    {
        out.clear();
        return None;
    }
    let mut tail_buf = [0u32; crate::workspace_sam::SAM_QUERY_WINDOW];
    let tail_len = build_workspace_sam_tail(live_sam.tokens(), anchor, &mut tail_buf);
    let tail_slice = &tail_buf[..tail_len];
    let branches =
        scope.query_tree_branches(tail_slice, if allow_tiny { 3 } else { 6 }, 2, max_draft);
    let exact = branches.into_iter().find(|(_, b)| b.len() >= 4);
    if let Some((ml, branch)) = &exact {
        if *ml >= 6 {
            out.extend_from_slice(branch);
            return Some((model::dflash::LinearCopySource::WorkspaceSam, *ml));
        }
    }
    if let Some(ml) = scope.draft_match_len(tail_slice, 6, 4, max_draft, out) {
        return Some((model::dflash::LinearCopySource::WorkspaceSam, ml));
    }
    // Indentation-normalized cross-turn re-anchoring (warm multi-turn code refactors).
    if !indent_table.is_empty() {
        if let Some((ml, _, _)) = indent_table.try_reanchor_tail(
            tail_slice,
            |alt_tail, draft_out| {
                let br = scope.query_tree_branches(alt_tail, 5, 2, max_draft);
                if let Some((m, b)) = br.into_iter().find(|(_, b)| b.len() >= 4) {
                    draft_out.clear();
                    draft_out.extend_from_slice(&b);
                    return Some(m);
                }
                scope.draft_match_len(alt_tail, 5, 4, max_draft, draft_out)
            },
            out,
        ) {
            return Some((model::dflash::LinearCopySource::ReanchoredSam, ml));
        }
    }
    // Tiny probes are a fallback only when a neural head can check them.
    exact.map(|(ml, branch)| {
        out.clear();
        out.extend_from_slice(&branch);
        (model::dflash::LinearCopySource::WorkspaceSam, ml)
    })
}

/// Try a cross-turn `WorkspaceSam` verbatim continuation (`SAM-15`, `min_match >= 6`,
/// `min_avail >= 4`) ONLY when the live session's own `SuffixAutomaton` does NOT match.
#[cfg(test)]
fn try_workspace_sam_bypass(
    live_sam: &model::dflash::SuffixAutomaton,
    live_pos: usize,
    (live_min_match, live_min_avail): (usize, usize),
    scope: Option<&crate::workspace_sam::WorkspaceSamScope>,
    anchor: u32,
    max_draft: usize,
    out: &mut Vec<u32>,
) -> bool {
    out.clear();
    let Some(scope) = scope else {
        return false;
    };
    if max_draft < 4 {
        return false;
    }
    // Live session SAM always takes precedence when it has an active match.
    if live_sam.len() == live_pos
        && live_sam.try_draft(anchor, live_min_match, live_min_avail, max_draft, out)
    {
        out.clear();
        return false;
    }
    let mut tail_buf = [0u32; crate::workspace_sam::SAM_QUERY_WINDOW];
    let tail_len = build_workspace_sam_tail(live_sam.tokens(), anchor, &mut tail_buf);
    scope.try_draft_min_avail(&tail_buf[..tail_len], 6, 4, max_draft, out)
}

fn prefer_workspace_replay(
    replay: bool,
    dense: bool,
    pos: usize,
    m2: impl FnOnce() -> bool,
) -> bool {
    replay && dense && pos < 256 && m2()
}

// Give fast a longer observation window than turbo. Restore
// full width when cumulative acceptance recovers or a copy takes over.
fn short_draft_budget(offered: u64, accepted: u64, turbo: bool) -> usize {
    let window = if turbo { 8 } else { 12 };
    if offered >= window && accepted <= offered / 2 {
        3
    } else {
        usize::MAX
    }
}

// Apply the same short suffix limit to both the turbo shortcut and
// the driver. A complete hit still unlocks the ordinary ramp.
fn dense_copy_width(width: usize, pos: usize, locked: bool, m2: impl FnOnce() -> bool) -> usize {
    if !locked && pos < 256 && m2() {
        width.min(model::dflash::M2_COPY_ROWS)
    } else {
        width
    }
}

fn nanbeige_decode_config(cfg: crate::engine::FastConfig) -> model::engine::FastModeV2Config {
    let xplus = sched::calibrated_x_plus();
    nanbeige_decode_config_for(cfg, xplus)
}

fn nanbeige_decode_config_for(
    cfg: crate::engine::FastConfig,
    xplus: bool,
) -> model::engine::FastModeV2Config {
    let cascade = cfg.loop1_cascade && !cfg.loop1_deferred;
    model::engine::FastModeV2Config {
        relax_delta: if xplus {
            if cfg.turbo {
                1.25
            } else {
                0.85
            }
        } else {
            0.0
        },
        gap_lock: if xplus {
            if cfg.turbo {
                cfg.gap_lock
            } else {
                3.5
            }
        } else {
            0.0
        },
        turbo_decode: cascade && cfg.turbo,
        fast_loop1_cascade: cascade,
        fast_max_mid_chunks: 0,
        fast_vocab_cap: match cfg.fast_vocab_cap {
            0 if xplus => {
                if cfg.turbo {
                    8_192
                } else {
                    16_384
                }
            }
            0 if !cfg.turbo => 32_768,
            cap if xplus && cfg.turbo => cap.min(8_192),
            cap => cap,
        },
        ..model::engine::FastModeV2Config::strict()
    }
}

impl OxeEngine {
    fn fixed_dspark_target(&self) -> bool {
        self.dspark.is_some()
            && self.eng.plan.desc.arch == "minicpm5_moe"
            && self.eng.plan.desc.n_expert_used == 16
    }

    fn elite_dspark_target(&self) -> bool {
        #[cfg(feature = "npu-prefill")]
        {
            self.npu_prefill_identity.is_some()
                && self.fixed_dspark_target()
                && self.pool.nthreads() >= 8
                && crate::cpu_pools::x1_elite()
        }
        #[cfg(not(feature = "npu-prefill"))]
        {
            false
        }
    }

    /// Observe committed prompt or generated tokens into the active tenant-scoped `WorkspaceSam`.
    /// No-op when `self.sam_scope` is `None` (ephemeral requests or `OXE_WORKSPACE_SAM=0`).
    #[inline]
    fn observe_sam_scope(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        if let Some(scope) = &self.sam_scope {
            scope.observe_stream(tokens, self.sam_scope_new_turn);
            self.sam_scope_new_turn = false;
        }
    }

    /// Execute a 100% lossless `0.00 ms` draft cross-turn `WorkspaceSam` bypass verify step when
    /// live SAM misses and `self.sam_scope` has a verbatim continuation (`min_match >= 6`,
    /// `min_avail >= 4`). Returns `true` if handled (populating `out` with `accepted + 1` tokens
    /// matching `DsparkDriver::step` / `DFlash2Driver::step` / `NanbeigeSpecDriver::step`).
    fn try_ws_sam_step(
        &mut self,
        token: u32,
        out: &mut Vec<u32>,
        greedy: bool,
        triple: Option<&[u32]>,
        deferred: &mut Option<(model::dflash::LinearCopySource, usize)>,
    ) -> bool {
        let live_turbo = greedy
            && self.turbo_copy.is_some()
            && self
                .dflash2
                .as_ref()
                .is_some_and(|d| d.short_dense_verify && !d.horizon);
        if triple.is_none() && self.sam_scope.is_none() && !live_turbo {
            return false;
        }
        let p = self.eng.pos();
        let adaptive = self.dspark.as_ref().is_some_and(|d| d.horizon)
            || self.dflash2.as_ref().is_some_and(|d| d.horizon);
        let max_verify = self
            .eng
            .speculative_lanes()
            .min(if adaptive && self.dspark.is_none() {
                model::dflash::SPEC_TREE_MAX_VERIFY
            } else {
                model::engine::MAX_LANES
            });
        if max_verify < 5 {
            return false;
        }
        let elite_dspark = self.elite_dspark_target();
        let prefer_wide = self.fixed_dspark_target()
            && (!self.eng.is_fast_mode()
                || self.eng.relax_delta() == 0.
                || self.eng.pruned_copy_active()
                || elite_dspark);
        if let Some(d) = &mut self.dspark {
            if !d.sam_enabled || d.model.kv_len() != p {
                return false;
            }
            let single_cap = d.model.cfg.max_draft_tokens();
            let sam_k_max = if d.depth >= single_cap {
                max_verify.saturating_sub(1)
            } else {
                d.depth.min(max_verify.saturating_sub(1))
            };
            let relaxed_copy =
                greedy && crate::cpu_pools::x1_elite() && self.eng.relaxed_copy_verify_active();
            let query_k_max = sam_k_max + usize::from(relaxed_copy);
            let live_min_match = model::dflash::SAM_MIN_MATCH;
            let Some((copy_src, match_len)) = (if let Some(block) = triple {
                if sam_k_max < block.len() - 1 {
                    return false;
                }
                self.ws_sam_draft_buf.clear();
                self.ws_sam_draft_buf.extend_from_slice(&block[1..]);
                Some((model::dflash::LinearCopySource::Triple, 8))
            } else if prefer_wide
                && d.sam.len() == p
                && wide_workspace_copy(
                    d.sam.tokens(),
                    self.sam_scope.as_ref(),
                    token,
                    query_k_max,
                    &mut self.ws_sam_draft_buf,
                )
            {
                Some((model::dflash::LinearCopySource::WorkspaceSam, 32))
            } else {
                try_workspace_sam_bypass_reanchored(
                    &d.sam,
                    p,
                    live_min_match,
                    4,
                    d.neural_round(),
                    self.sam_scope.as_ref(),
                    &self.indent_table,
                    token,
                    query_k_max,
                    &mut self.ws_sam_draft_buf,
                )
            }) else {
                return false;
            };
            if match_len < 6 && d.neural_round() {
                // Keep tiny probes (< 6 tokens) alive through this round's neural forward;
                // standard WorkspaceSam matches (>= 6 tokens) bypass immediately so warm
                // edit replay does not burn two neural rounds before locking on.
                self.ws_sam_draft_buf.truncate(sam_k_max);
                *deferred = Some((copy_src, match_len));
                return false;
            }
            let avail_k = self.ws_sam_draft_buf.len().min(sam_k_max);
            let limit = d
                .copy_survivals
                .dspark_copy_limit(copy_src, match_len, avail_k);
            let limit = if triple.is_none() {
                d.copy_probe_limit(&self.eng, self.ws_last_step, limit)
            } else {
                limit
            };
            let bonus_cand = (relaxed_copy && self.ws_sam_draft_buf.len() > limit)
                .then(|| self.ws_sam_draft_buf[limit]);
            self.ws_sam_draft_buf.truncate(limit);
            if adaptive {
                d.episodic
                    .filter_copy(d.sam.tokens(), token, &mut self.ws_sam_draft_buf);
                if self.ws_sam_draft_buf.is_empty() {
                    return false;
                }
            }
            d.guard.reset_plain_backoff_for_match(match_len);
            let k = self.ws_sam_draft_buf.len();
            let bonus_cand = bonus_cand.filter(|_| k == limit);
            let n = k + 1;
            let mut vt = [0u32; model::engine::MAX_LANES];
            let mut surv = [1.0f32; model::engine::MAX_LANES];
            vt[0] = token;
            vt[1..=k].copy_from_slice(&self.ws_sam_draft_buf[..k]);
            if !d
                .copy_survivals
                .is_high_confidence_exact(copy_src, match_len)
            {
                d.copy_survivals
                    .fill_survivals(copy_src, match_len, k, &mut surv[..n]);
            }
            let t1 = std::time::Instant::now();
            let vteam =
                self.eng
                    .select_verify_team_for(&self.pool, verify_pool(&self.prefill_pool), n);
            let xplus_fast_copy = greedy
                && sched::calibrated_x_plus()
                && self.eng.is_fast_mode()
                && self.eng.relax_delta() > 0.0;
            let (g, active) =
                if relaxed_copy || (xplus_fast_copy && self.eng.resident_copy_verify_active(n)) {
                    self.eng.verify_copy_relaxed(vteam, &vt[..n], &surv[..n])
                } else if xplus_fast_copy {
                    self.eng
                        .verify_with_survivals(vteam, &vt[..n], None, &surv[..n])
                } else if self.fast_replay
                    && greedy
                    && prefer_wide
                    && (copy_src == model::dflash::LinearCopySource::WorkspaceSam || elite_dspark)
                {
                    self.eng.verify_fast_replay(vteam, &vt[..n], &surv[..n])
                } else {
                    self.eng.verify_copy(vteam, &vt[..n], &surv[..n])
                };
            d.recycler.observe_verify(&vt[..active], &g[..active]);
            d.ouroboros
                .harvest_verify_linear(&vt[..active], &g[..active]);
            let a = if relaxed_copy || xplus_fast_copy {
                let mut acc = 0usize;
                while acc + 1 < active {
                    let cand = vt[acc + 1];
                    if xplus_fast_copy && cand == g[acc] {
                        acc += 1;
                        continue;
                    }
                    let (argmax, pred_val) = self.eng.gather_argmax_val(acc);
                    let pred = if relaxed_copy { g[acc] } else { argmax };
                    if self
                        .eng
                        .accepts_child(acc, acc + 1, cand, pred, pred_val)
                        .is_some()
                    {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                acc
            } else {
                model::dflash::exact_copy_prefix(&vt[..n], &g[..active])
            };
            self.eng.commit(a + 1);
            let t2 = std::time::Instant::now();
            let verify_ms = (t2 - t1).as_secs_f64() * 1e3;
            if std::env::var_os("OXE_DSPARK_LOG").is_some() {
                eprintln!(
                    "copy source={copy_src:?} rows={n} active={active} accepted={a} verify_us={}",
                    (t2 - t1).as_micros()
                );
            }
            d.copy_survivals.observe(copy_src, k, a);
            let surv_at_active = if active < n && active < surv.len() {
                surv[active]
            } else {
                1.0
            };
            let drop_layer = model::dflash::SpecCostModel::estimate_drop_layer(
                n,
                active,
                surv_at_active,
                d.cost_model.is_moe(),
                self.eng.plan.desc.n_layer,
            );
            if n <= model::engine::MAX_LANES {
                d.cost_model.observe_verify_tree_with_drop(
                    n,
                    active,
                    0,
                    0,
                    drop_layer,
                    self.eng.plan.desc.n_layer,
                    verify_ms,
                );
            }
            let pending = d
                .model
                .kv_len()
                .saturating_sub(d.model.materialized_kv_len());
            if pending > 256 {
                let team = team_for(&self.prefill_pool, &self.pool, pending);
                d.flush_pending(team);
            }
            self.ws_commit_taps.clear();
            for ln in 0..=a {
                self.ws_commit_taps
                    .extend_from_slice(self.eng.tapped_lane(ln));
            }
            d.model
                .queue_target_features(&self.ws_commit_taps, p, a + 1);
            let bonus_tok = if relaxed_copy && a == k {
                if let Some(next_tok) = bonus_cand {
                    let (_, pred_val) = self.eng.gather_argmax_val(a);
                    if self
                        .eng
                        .accepts_bonus_token(a, next_tok, g[a], pred_val)
                        .is_some()
                    {
                        next_tok
                    } else {
                        g[a]
                    }
                } else {
                    g[a]
                }
            } else {
                g[a]
            };
            if d.sam.len() == p {
                if adaptive {
                    let hist = d.sam.tokens();
                    d.episodic.observe_verify_linear(
                        &hist[hist.len().saturating_sub(2)..],
                        &vt[..active],
                        a,
                        bonus_tok,
                        p,
                        None,
                    );
                    if let Some(scope) = &self.sam_scope {
                        scope.reject_edges(d.episodic.rejected_edges());
                    }
                }
                d.sam.extend(token);
                for &tok in &self.ws_sam_draft_buf[..a] {
                    d.sam.extend(tok);
                }
            }
            out.clear();
            out.extend_from_slice(&self.ws_sam_draft_buf[..a]);
            out.push(bonus_tok);
            d.model.observe_tokens(&[token]);
            d.model.observe_tokens(out);
            let t3 = std::time::Instant::now();
            let s = &mut d.stats;
            s.steps += 1;
            s.drafted += k as u64;
            s.accepted += a as u64;
            s.sam_steps += 1;
            s.sam_drafted += k as u64;
            s.sam_accepted += a as u64;
            if copy_src == model::dflash::LinearCopySource::ReanchoredSam {
                s.reanchor_steps += 1;
            }
            for i in 0..a.min(s.accepted_at.len()) {
                s.accepted_at[i] += 1;
            }
            s.tokens_out += (a + 1) as u64;
            s.verify_s += (t2 - t1).as_secs_f64();
            s.inject_s += (t3 - t2).as_secs_f64();
            self.ws_last_step = Some((p, a + 1));
            self.observe_sam_scope(&vt[..=a]);
            return true;
        }
        if let Some(d) = &mut self.dflash2 {
            if !d.sam_enabled || d.model.kv_len() != p {
                return false;
            }
            let single_cap = d.model.cfg.max_draft_tokens();
            let sam_k_max = if d.depth >= single_cap {
                max_verify.saturating_sub(1)
            } else {
                d.depth.min(max_verify.saturating_sub(1))
            };
            let live_min_match = model::dflash::SAM_MIN_MATCH;
            // Grow after complete hits. A position gap resets the window.
            let locked = self.copy_end.take() == Some(p);
            // A short strict edit can use the same exact, bounded SAM probe.
            // Keep it inside the normal verifier and leave replay unchanged.
            let copy_rows = if self.copy_rows == 0 && self.short_draft_start.is_some() && p < 256 {
                16
            } else {
                self.copy_rows
            };
            let ramp =
                greedy && copy_rows > 0 && d.short_dense_verify && !adaptive && triple.is_none();
            if !locked {
                self.copy_horizon = Default::default();
                if let Some(r) = &mut self.turbo_copy {
                    *r = Default::default();
                }
            }
            let width = self.turbo_copy.map_or_else(
                || self.copy_horizon.width(),
                |r| {
                    // The packed wide-copy kernel is Linux-only. On Apple
                    // Silicon the 32-row turbo burst lost to two 16-row passes.
                    let width =
                        dense_copy_width(r.width(), p, locked, is_linux_m2).min(self.copy_budget);
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    let width = width.min(16);
                    width
                },
            );
            let rows = copy_rows
                .min(self.eng.n_ctx.saturating_sub(p))
                .min(width)
                .min(self.copy_budget);
            let sam_k_max = if ramp {
                sam_k_max.min(rows.saturating_sub(1))
            } else {
                sam_k_max
            };
            let wide = ramp
                && locked
                && d.depth >= single_cap
                && d.sam.len() == p
                && rows > 16
                && cfg!(target_os = "linux");
            // Prefer a wide WorkspaceSam verbatim continuation before LiveSam
            // on turbo edit replay so shorter live occurrences cannot trigger
            // false rejections on warm edits (including the initial unlock step).
            let burst_cap = if wide {
                rows - 1
            } else if ramp
                && sched::calibrated_x_plus()
                && d.depth >= single_cap
                && self.copy_rows >= 64
            {
                self.copy_rows
                    .min(self.eng.n_ctx.saturating_sub(p))
                    .min(self.copy_budget)
                    .saturating_sub(1)
            } else {
                sam_k_max
            };
            let burst = ramp
                && d.sam.len() == p
                && wide_workspace_copy(
                    d.sam.tokens(),
                    self.sam_scope.as_ref(),
                    token,
                    burst_cap,
                    &mut self.ws_sam_draft_buf,
                )
                && self.ws_sam_draft_buf.len() >= if wide { 16 } else { 4 };
            let first_probe =
                ramp && !locked && p < 256 && self.short_draft_start.is_some() && is_linux_m2();
            let live = if !burst && ramp && live_turbo && d.sam.len() == p {
                // An adjacent live match can point at a different occurrence.
                // Require evidence for the wider continuation on short edits.
                let min_match = if locked && p < 256 && is_linux_m2() {
                    live_min_match.max(if rows > 8 { 32 } else { rows })
                } else {
                    live_min_match
                };
                let live_k_max = if wide {
                    rows - 1
                } else if !locked && sched::is_snapdragon() {
                    sam_k_max.min(7)
                } else {
                    sam_k_max
                };
                d.sam.try_draft_with_match_len(
                    token,
                    min_match,
                    4,
                    live_k_max,
                    &mut self.ws_sam_draft_buf,
                )
            } else {
                None
            };
            let Some((copy_src, match_len)) = (if burst {
                Some((model::dflash::LinearCopySource::WorkspaceSam, 32))
            } else if let Some(len) = live {
                Some((model::dflash::LinearCopySource::LiveSam, len))
            } else if let Some(block) = triple {
                if sam_k_max < block.len() - 1 {
                    return false;
                }
                self.ws_sam_draft_buf.clear();
                self.ws_sam_draft_buf.extend_from_slice(&block[1..]);
                Some((model::dflash::LinearCopySource::Triple, 8))
            } else {
                try_workspace_sam_bypass_reanchored(
                    &d.sam,
                    p,
                    live_min_match,
                    4,
                    false,
                    self.sam_scope.as_ref(),
                    &self.indent_table,
                    token,
                    if wide { rows - 1 } else { sam_k_max },
                    &mut self.ws_sam_draft_buf,
                )
                .or_else(|| {
                    if !ramp || d.sam.len() != p {
                        return None;
                    }
                    let mut tail = [0; crate::workspace_sam::SAM_QUERY_WINDOW];
                    let len = build_workspace_sam_tail(d.sam.tokens(), token, &mut tail);
                    let (ml, v) = self.sam_scope.as_ref()?.edit_hint(
                        &self.lexicon,
                        &tail[..len],
                        if wide { rows - 1 } else { sam_k_max },
                    )?;
                    self.ws_sam_draft_buf = v;
                    Some((model::dflash::LinearCopySource::ReanchoredSam, ml))
                })
            }) else {
                return false;
            };
            if adaptive {
                d.episodic
                    .filter_copy(d.sam.tokens(), token, &mut self.ws_sam_draft_buf);
                if self.ws_sam_draft_buf.is_empty() {
                    return false;
                }
            }
            // Limit the first cross-turn probe when a short edit
            // has no verified continuation. A full hit reopens the ramp.
            if first_probe && copy_src == model::dflash::LinearCopySource::WorkspaceSam {
                self.ws_sam_draft_buf.truncate(3);
            }
            let mut k = self.ws_sam_draft_buf.len();
            let mut n = k + 1;
            let mut vt = [0u32; 64];
            let mut surv = [1.0f32; model::engine::MAX_LANES];
            vt[0] = token;
            vt[1..=k].copy_from_slice(&self.ws_sam_draft_buf[..k]);

            let t1 = std::time::Instant::now();
            let vteam =
                self.eng
                    .select_verify_team_for(&self.pool, verify_pool(&self.prefill_pool), n);
            let xplus_nano_relaxed = greedy
                && sched::calibrated_x_plus()
                && self.eng.is_fast_mode()
                && self.eng.relax_delta() > 0.0;
            let mut g = [u32::MAX; 64];
            let packed = if !xplus_nano_relaxed
                && (wide
                    || (greedy
                        && (self.packed_replay || (sched::calibrated_x_plus() && burst))
                        && copy_src == model::dflash::LinearCopySource::WorkspaceSam))
                && n > 16
            {
                self.eng.verify_nanbeige_copy(vteam, &vt[..n])
            } else {
                None
            };
            let active = if let Some(ids) = packed {
                g = ids;
                n
            } else {
                // Attention transitions and memory pressure keep the normal
                // verifier. Truncate the proposal before indexing lane arrays.
                k = k.min(sam_k_max);
                n = k + 1;
                if !d
                    .copy_survivals
                    .is_high_confidence_exact(copy_src, match_len)
                {
                    d.copy_survivals
                        .fill_survivals(copy_src, match_len, k, &mut surv[..n]);
                }
                let (ids, active) = if xplus_nano_relaxed {
                    self.eng
                        .verify_with_survivals(vteam, &vt[..n], None, &surv[..n])
                } else {
                    self.eng.verify_copy(vteam, &vt[..n], &surv[..n])
                };
                g[..active].copy_from_slice(&ids[..active]);
                active
            };
            d.recycler.observe_verify(&vt[..active], &g[..active]);
            d.ouroboros
                .harvest_verify_linear(&vt[..active], &g[..active]);
            let a = if xplus_nano_relaxed {
                let mut acc = 0usize;
                while acc < k && acc + 1 < active {
                    let tok = self.ws_sam_draft_buf[acc];
                    let ok = if tok == g[acc] {
                        true
                    } else {
                        let (pred_id, pred_val) = self.eng.gather_argmax_val(acc);
                        self.eng
                            .accepts_child(acc, acc + 1, tok, pred_id, pred_val)
                            .is_some()
                    };
                    if ok {
                        acc += 1;
                    } else {
                        break;
                    }
                }
                acc
            } else {
                model::dflash::exact_copy_prefix(&vt[..n], &g[..active])
            };
            self.eng.commit(a + 1);
            let t2 = std::time::Instant::now();
            let verify_ms = (t2 - t1).as_secs_f64() * 1e3;
            if std::env::var_os("OXE_DSPARK_LOG").is_some() {
                eprintln!(
                    "copy source={copy_src:?} rows={n} active={active} accepted={a} verify_us={}",
                    (t2 - t1).as_micros()
                );
            }
            d.copy_survivals.observe(copy_src, k, a);
            let surv_at_active = if active < n { surv[active] } else { 1.0 };
            let drop_layer = model::dflash::SpecCostModel::estimate_drop_layer(
                n,
                active,
                surv_at_active,
                d.cost_model.is_moe(),
                self.eng.plan.desc.n_layer,
            );
            if d.short_dense_verify && n > 32 && std::env::var_os("OXE_DSPARK_LOG").is_some() {
                eprintln!("Nanbeige copy rows={n} accepted={a}/{k} verify_ms={verify_ms:.2}");
            }
            if n <= model::engine::MAX_LANES {
                d.cost_model.observe_verify_tree_with_drop(
                    n,
                    active,
                    0,
                    0,
                    drop_layer,
                    self.eng.plan.desc.n_layer,
                    verify_ms,
                );
            }
            let pending = d
                .model
                .kv_len()
                .saturating_sub(d.model.materialized_kv_len());
            if pending > 256 {
                let team = team_for(&self.prefill_pool, &self.pool, pending);
                d.flush_pending(team);
            }
            self.ws_commit_taps.clear();
            for ln in 0..=a {
                self.ws_commit_taps
                    .extend_from_slice(self.eng.tapped_lane(ln));
            }
            d.model
                .queue_target_features(&self.ws_commit_taps, p, a + 1);
            if d.sam.len() == p {
                if adaptive {
                    let hist = d.sam.tokens();
                    d.episodic.observe_verify_linear(
                        &hist[hist.len().saturating_sub(2)..],
                        &vt[..active],
                        a,
                        g[a],
                        p,
                        None,
                    );
                    if let Some(scope) = &self.sam_scope {
                        scope.reject_edges(d.episodic.rejected_edges());
                    }
                }
                d.sam.extend(token);
                for &tok in &self.ws_sam_draft_buf[..a] {
                    d.sam.extend(tok);
                }
            }
            out.clear();
            out.extend_from_slice(&self.ws_sam_draft_buf[..a]);
            out.push(g[a]);
            d.model.observe_tokens(&[token]);
            d.model.observe_tokens(out);
            let t3 = std::time::Instant::now();
            let s = &mut d.stats;
            s.steps += 1;
            s.drafted += k as u64;
            s.accepted += a as u64;
            s.sam_steps += 1;
            s.sam_drafted += k as u64;
            s.sam_accepted += a as u64;
            if copy_src == model::dflash::LinearCopySource::ReanchoredSam {
                s.reanchor_steps += 1;
            }
            for i in 0..a.min(s.accepted_at.len()) {
                s.accepted_at[i] += 1;
            }
            s.tokens_out += (a + 1) as u64;
            s.verify_s += (t2 - t1).as_secs_f64();
            s.inject_s += (t3 - t2).as_secs_f64();
            if ramp {
                if let Some(r) = &mut self.turbo_copy {
                    r.observe(k, a);
                } else {
                    self.copy_horizon.observe(n, a);
                }
                self.copy_end = Some(p + a + 1);
            }
            self.ws_last_step = Some((p, a + 1));
            self.observe_sam_scope(&vt[..=a]);
            return true;
        }
        if let Some(d) = &mut self.nanbeige_spec {
            if !d.sam_enabled {
                return false;
            }
            d.sync(p);
            let sam_k_max = d.max_sam_depth.min(max_verify.saturating_sub(1));
            let Some((copy_src, match_len)) = try_workspace_sam_bypass_reanchored(
                &d.sam,
                p,
                local_sam_min_match(self.eng.streams_experts()),
                1,
                false,
                self.sam_scope.as_ref(),
                &self.indent_table,
                token,
                sam_k_max,
                &mut self.ws_sam_draft_buf,
            ) else {
                return false;
            };
            let k = self.ws_sam_draft_buf.len();
            let n = k + 1;
            let mut vt = [0u32; model::engine::MAX_LANES];
            let mut surv = [1.0f32; model::engine::MAX_LANES];
            vt[0] = token;
            vt[1..=k].copy_from_slice(&self.ws_sam_draft_buf[..k]);
            model::dflash::CopySurvivalEstimator::new().fill_survivals(
                copy_src,
                match_len,
                k,
                &mut surv[..n],
            );
            let vteam =
                self.eng
                    .select_verify_team_for(&self.pool, verify_pool(&self.prefill_pool), n);
            let (g, active) = self.eng.verify_copy(vteam, &vt[..n], &surv[..n]);
            let a = model::dflash::exact_copy_prefix(&vt[..n], &g[..active]);
            self.eng.commit(a + 1);
            for &tok in &vt[..=a] {
                d.sam.extend(tok);
            }
            d.stats.drafted += k as u64;
            d.stats.accepted += a as u64;
            d.stats.sam_steps += 1;
            d.stats.sam_drafted += k as u64;
            d.stats.sam_accepted += a as u64;
            self.ws_last_step = Some((p, a + 1));
            out.clear();
            out.extend_from_slice(&self.ws_sam_draft_buf[..a]);
            out.push(g[a]);
            self.observe_sam_scope(&vt[..=a]);
            return true;
        }
        false
    }

    /// Configure v0.5.11 `:strict` / `:fast` / `:turbo` knobs on the inner `model::Engine`
    /// (zero reload, 0 B extra model RAM) and sync zero-RAM draft hot-vocab prefix caps.
    pub(crate) fn configure_fast_mode_v2(&mut self, cfg: model::engine::FastModeV2Config) {
        self.eng.set_fast_config_v2(cfg);
        if self.eng.plan.desc.arch == "minicpm5_moe" && std::env::var_os("OXE_DSPARK_LOG").is_some()
        {
            eprintln!(
                "MiniCPM5 allow_oxq3p={} oxq3p_active={} moe_k_mid={}",
                cfg.allow_oxq3p,
                self.eng.oxq3p_active(),
                cfg.moe_k_mid
            );
        }
        let cap = cfg.fast_vocab_cap;
        if let Some(d) = &mut self.dspark {
            d.model.set_fast_vocab_cap(cap);
        }
        if let Some(d) = &mut self.dflash2 {
            d.model.set_fast_vocab_cap(cap);
        }
    }

    /// Configure the sorted special-token lock list (EOG/EOS, `<|im_end|>`, `<think>`, `</think>`,
    /// `<tool_call>`, `</tool_call>`) that always forces `relax_delta = 0.0`.
    pub(crate) fn configure_strict_tokens(&mut self, tokens: &[u32]) {
        self.eng.set_strict_tokens(tokens);
    }

    /// Install the packed 2-bit per-token lock table (4 tokens/byte = 64 KiB for 256K vocab):
    /// `0=open`, `1=soft (0.5x)`, `2=tight (0.25x)`, `3=hard (0.0)`.
    pub(crate) fn configure_token_lock_tiers(&mut self, tiers: &[u8]) {
        self.eng.set_token_lock_tiers(tiers);
    }

    /// The MTP head identity used in the session identity ("true" for the model's own head,
    /// "head:<weight cache name>" for a sidecar), None without MTP.
    /// LONG-CTX: the context-dependent memory of the engine (KV, recurrent slots, scratch).
    pub fn ctx_mem(&self) -> model::engine::CtxMem {
        self.eng.ctx_mem()
    }
    pub fn enable_kv_growth(&mut self) -> std::result::Result<(), String> {
        #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
        if self.eng.has_spirv() {
            return Err("--kv-grow cannot use a resident SPIR-V arena".into());
        }
        self.kv_growth = Some(self.eng.enable_kv_growth()?);
        Ok(())
    }

    fn try_triforce(&mut self, token: u32, argmax: bool) -> Result<Option<Vec<u32>>> {
        let pos = self.eng.pos();
        if self.triforce_depth < 4
            || pos < 8192
            || self.dflash2.is_some()
            || self
                .dspark
                .as_ref()
                .is_some_and(|d| d.model.kv_len() != pos)
        {
            return Ok(None);
        }
        self.ensure_verify()?;
        let _head = argmax.then(|| self.eng.argmax_head_scope());
        let depth = self
            .triforce_depth
            .min(self.eng.speculative_lanes().saturating_sub(1));
        let Some(g) = self.eng.triforce_greedy(&self.pool, token, depth) else {
            return Ok(None);
        };
        let accepted = &g[..g.len() - 1];
        if let Some(d) = &mut self.dspark {
            // Only verified hidden states reach the sidecar, including on a miss.
            if pos.saturating_sub(d.model.materialized_kv_len()) > 8 {
                d.flush_pending(&self.pool);
            }
            self.ws_commit_taps.clear();
            for lane in 0..g.len() {
                self.ws_commit_taps
                    .extend_from_slice(self.eng.tapped_lane(lane));
            }
            d.model
                .queue_target_features(&self.ws_commit_taps, pos, g.len());
            if d.sam.len() == pos {
                d.sam.extend(token);
                for &id in accepted {
                    d.sam.extend(id);
                }
            }
            d.model.observe_tokens(&[token]);
            d.model.observe_tokens(&g);
            d.stats.steps += 1;
            d.stats.drafted += depth as u64;
            d.stats.accepted += accepted.len() as u64;
            d.stats.tokens_out += g.len() as u64;
        } else {
            self.quest_counters.0 += depth as u64;
            self.quest_counters.1 += accepted.len() as u64;
        }
        self.ws_last_step = Some((pos, g.len()));
        self.observe_sam_scope(&[token]);
        self.observe_sam_scope(accepted);
        Ok(Some(g))
    }

    #[inline]
    fn ensure_kv(&mut self, end: usize) -> Result<()> {
        if let Some(mut growth) = self.kv_growth {
            if end <= growth.admitted() {
                return Ok(());
            }
            growth
                .ensure(end, |limit| self.admit_kv(limit))
                .map_err(EngineError)?;
            self.kv_growth = Some(growth);
        }
        Ok(())
    }

    fn ensure_verify(&mut self) -> Result<()> {
        // Budget every scratch lane, including uncommitted siblings.
        if self.kv_growth.is_none() {
            return Ok(());
        }
        let pos = self.eng.pos();
        if pos >= self.eng.n_ctx {
            return Err(EngineError("context full".into()));
        }
        self.ensure_kv((pos + self.eng.lanes()).min(self.eng.n_ctx))
    }

    fn admit_kv(&mut self, limit: usize) -> std::result::Result<(), String> {
        let ctx = self.eng.n_ctx;
        // Reuse already charged anonymous pages. Shared images may remain
        // pinned across a reset, so their private replacement costs full price.
        let growth = crate::cow_pool::resident(
            &self.eng,
            limit.saturating_sub(self.eng.private_kv_positions()),
        );
        let scratch = self.additional_scratch_bytes(1);
        let floor = crate::cow_pool::reserve(ctx);
        self.cow_pool
            .trim_for(growth.saturating_add(scratch).saturating_add(floor));
        crate::cow_pool::require(crate::cow_pool::headroom(), &[growth, scratch, floor]).map(|_| ())
    }
    /// Sample before loading weights so already faulted pages are not billed twice.
    pub fn launch_headroom(
        path: &Path,
        ctx: usize,
        park: usize,
        dec: usize,
        pf: usize,
        grow: bool,
    ) -> std::result::Result<Option<usize>, String> {
        use model::engine::{ctx_mem, validate_n_ctx, KvType};
        if validate_n_ctx(ctx, 0)? < crate::cow_pool::LONG_CTX {
            return Ok(None);
        }
        let free = crate::cow_pool::headroom();
        let source = model::load::source_path(path);
        let g = gguf::Gguf::open(&source).map_err(|e| e.to_string())?;
        let d = model::desc::ModelDesc::from_header(&g.header)?;
        let capacity = validate_n_ctx(ctx, d.n_ctx_train)?;
        let kv = KvType::for_model(&d)?;
        // Estimate the single lane before repacking. Recheck with the actual
        // verify lanes, draft and arena lengths before accepting HTTP traffic.
        let base = ctx_mem(&d, capacity, kv, d.n_attention(), 1, 1);
        let mut context = base.total(dec, pf);
        if grow {
            let initial = crate::cow_pool::resident_bytes(base, &d, d.n_attention(), kv, KV_CHUNK);
            context = context
                .saturating_sub(base.kv + base.recurrent)
                .saturating_add(initial);
        }
        let file = std::fs::metadata(&source).map_err(|e| e.to_string())?.len();
        let weights = usize::try_from(file).map_err(|_| "weight size overflow")?;
        crate::cow_pool::require(
            free,
            &[weights, context, park, crate::cow_pool::reserve(capacity)],
        )?;
        Ok(free)
    }

    pub fn admit_launch(
        &self,
        free: Option<usize>,
        park: usize,
        sidecar: Option<&Path>,
    ) -> std::result::Result<(), String> {
        let m = self.ctx_mem();
        if m.n_ctx < crate::cow_pool::LONG_CTX {
            return Ok(());
        }
        let weights = self.eng.weights().arena.len();
        let draft = if let Some(d) = &self.dflash2 {
            // DFlash2 weight_bytes includes the sliding KV allocation.
            d.model.weight_bytes()
        } else if let Some(d) = &self.dspark {
            d.model
                .weight_bytes()
                .saturating_add(d.kv_row_bytes().saturating_mul(m.n_ctx))
        } else if self.mtp.is_some() {
            let bytes = sidecar
                .map(std::fs::metadata)
                .transpose()
                .map_err(|e| e.to_string())?
                .map_or(0, |s| s.len());
            usize::try_from(bytes).map_err(|_| "sidecar size overflow")?
        } else {
            0
        };
        let scratch = self.batch_scratch_bytes(1).saturating_sub(m.decode_scratch);
        let floor = crate::cow_pool::reserve(m.n_ctx);
        let mut arenas = self.eng.arena_bytes();
        if self.kv_growth.is_some() {
            arenas = arenas
                .saturating_sub(m.kv + m.recurrent)
                .saturating_add(crate::cow_pool::resident(&self.eng, KV_CHUNK));
        }
        let required =
            crate::cow_pool::require(free, &[weights, draft, arenas, scratch, park, floor])?;
        eprintln!("oxe-server: long context admission bytes weights={weights} draft={draft} arenas={arenas} scratch={scratch} park={park} reserve={floor} total={required}");
        Ok(())
    }

    /// The MTP driver after a recurrent restore: the snapshot's exact driver state (G3); a
    /// snapshot without one (or that does not fit) only re-syncs (drafts only, output unchanged).
    fn restore_mtp(&mut self, m: Option<&MtpState>) {
        let Some(d) = &mut self.mtp else { return };
        match m {
            Some(m)
                if d.import_state(&self.eng, m.q, m.cu_tok.clone(), m.cu_h.clone(), &m.hl)
                    .is_ok() => {}
            Some(m) => d.sync(&self.eng, Some(&m.hl)),
            None => d.sync(&self.eng, None),
        }
    }
    pub fn mtp_identity(&self) -> Option<&str> {
        self.mtp_id.as_deref()
    }
    #[cfg(all(test, target_arch = "aarch64"))]
    pub(crate) fn dspark_kv_lens(&self) -> Option<(usize, usize)> {
        self.dspark
            .as_ref()
            .map(|d| (d.model.materialized_kv_len(), d.model.kv_len()))
    }

    // ---- Multi-slot continuous batching ----

    /// Maximum packed lanes supported by this engine for multi-slot verify.
    #[inline]
    pub fn multi_slot_max_lanes(&self) -> usize {
        self.eng.max_batch_rows()
    }

    /// True when this engine can pack `B >= 2` concurrent sequences into one shared weight pass.
    #[inline]
    pub fn supports_multi_slot(&self) -> bool {
        self.eng.max_batch_rows() >= 2
    }

    /// True when this engine has a loaded DSpark drafter that can propose multi-token drafts per
    /// batch slot (100% lossless via strict target verification).
    #[inline]
    pub fn has_dspark_drafter(&self) -> bool {
        self.dspark.is_some()
    }

    /// True when the loaded target model is a sparse Mixture-of-Experts architecture (`n_expert > 0`).
    #[inline]
    pub fn is_moe(&self) -> bool {
        self.eng.plan.desc.n_expert > 0
    }

    /// Conservative estimate of physical RAM bytes an extra [`OxeBatchSlot`] will fault in for a
    /// sequence reaching `seq_tokens` positions (target KV + optional DSpark KV buffer).
    #[inline]
    pub fn estimate_batch_slot_bytes(&self, seq_tokens: usize) -> usize {
        self.eng.estimate_slot_kv_bytes(seq_tokens)
    }

    /// Total decode footprint, including thread vectors allocated at engine construction.
    pub(crate) fn reusable_decode_scratch_bytes(&self) -> usize {
        let mem = self.eng.ctx_mem();
        let dec = self.pool.nthreads();
        mem.decode_scratch.saturating_add(
            mem.decode_per_thread
                .saturating_mul(dec.max(self.eng.verify_nthreads())),
        )
    }

    /// Total prefill thread scratch footprint across decode and prefill pools.
    pub(crate) fn prefill_scratch_bytes(&self) -> usize {
        let mem = self.eng.ctx_mem();
        let dec = self.pool.nthreads();
        let pf = self.prefill_pool.as_ref().map_or(0, |p| p.nthreads());
        mem.prefill_per_thread
            .saturating_mul(dec.saturating_add(pf))
    }

    /// Per-lane sampler and DSpark working memory plus one batch logit allowance.
    pub(crate) fn per_lane_scratch_bytes(&self, lanes: usize) -> usize {
        let mem = self.eng.ctx_mem();
        // Per sampler: adjusted logits, (token, logit) candidates and f64
        // weights. DSpark copies its own rows in addition to target KV.
        let sampler = self.n_vocab.saturating_mul(4 + 8 + 8);
        let draft = self.dspark.as_ref().map_or(0, |d| {
            let taps = self
                .eng
                .hidden_tap_layers()
                .len()
                .saturating_mul(self.eng.plan.desc.n_embd)
                .saturating_mul(4 * OXE_BATCH_PENDING_ROWS);
            d.kv_row_bytes()
                .saturating_mul(mem.n_ctx.min(OXE_BATCH_DSPARK_MAX_CTX))
                .saturating_add(taps)
        });
        // Keep the batch logit allowance: arena rows are demand-paged
        // and copied logits can outlive an individual verify call.
        let logits = self
            .n_vocab
            .saturating_mul(4 * (self.multi_slot_max_lanes() + 2));
        sampler
            .saturating_add(draft)
            .saturating_mul(lanes)
            .saturating_add(logits)
    }

    /// The verifier reuses one arena across lanes. Reserve the full working
    /// set once even when its pages have not yet faulted in.
    pub(crate) fn batch_scratch_bytes(&self, lanes: usize) -> usize {
        self.reusable_decode_scratch_bytes()
            .saturating_add(self.prefill_scratch_bytes())
            .saturating_add(self.per_lane_scratch_bytes(lanes))
    }

    /// Reserve packed growth before admitting peers. Only credit retained
    /// prefill and tiled decode scratch up to their written extents.
    pub(crate) fn additional_scratch_bytes(&self, lanes: usize) -> usize {
        let mem = self.eng.ctx_mem();
        self.prefill_scratch_bytes()
            .saturating_sub(self.eng.retained_pf_scratch_bytes())
            .saturating_add(self.eng.packed_growth_bytes())
            .saturating_add(
                mem.decode_scratch
                    .saturating_sub(self.eng.touched_decode_scratch_bytes()),
            )
            .saturating_add(self.per_lane_scratch_bytes(lanes))
    }

    // The standard emu backend only advertises GEMM. Exercise real attention
    // staging too, without changing the CLI's emulator or device defaults.
    #[cfg(all(
        test,
        feature = "npu-prefill",
        target_arch = "aarch64",
        target_os = "linux"
    ))]
    pub(crate) fn enable_test_attention(&mut self, path: &Path) {
        let g = gguf::Gguf::open(path).unwrap();
        let sha =
            model::weights::model_sha256_opt(path, &path.parent().unwrap().join("cache"), false)
                .unwrap();
        let emu = oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAP_ATTN | oxn::CAP_ATTN_V2);
        self.eng
            .enable_npu_prefill(
                &g,
                &sha,
                Box::new(emu),
                model::npu_prefill::Config {
                    weights: oxn::wfmt::WFmt::W8,
                    pack_threads: 2,
                    ..Default::default()
                },
                &[0, 1],
            )
            .unwrap();
        self.npu_prefill_identity = Some("test-attention".into());
    }

    pub(crate) fn can_fork(&self, ubatch: usize) -> bool {
        self.can_batch(ubatch) && self.dflash2.is_none()
    }

    pub(crate) fn can_batch(&self, ubatch: usize) -> bool {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if self.eng.mini_metal_active() {
            return false;
        }
        // Prefill joins its workers before returning. pf_npu_attn_stage_prefix_kv
        // reads the host K/V (including Q8); staging is scratch, not a resident
        // sequence. swap_slot_kv moves GDN/conv state and invalidates KV tracking.
        // Never reuse across an accelerator failure or teardown.
        #[cfg(feature = "npu-prefill")]
        if self.npu_prefill_identity.is_some()
            && self
                .eng
                .npu_prefill_stats()
                .is_none_or(|s| s.first_error.is_some())
        {
            return false;
        }
        self.ubatch == ubatch && self.mtp.is_none() && self.nanbeige_spec.is_none()
    }

    pub(crate) fn capture_cow(
        &mut self,
        req: &crate::cow_pool::Request<'_>,
        logits: Option<&[f32]>,
        growth: usize,
    ) {
        if self.can_fork(req.ubatch) {
            self.cow_pool.capture(&mut self.eng, req, logits, growth);
        }
    }

    pub(crate) fn capture_extra_cow(
        &mut self,
        kv: &mut model::engine::SlotKv,
        req: &crate::cow_pool::Request<'_>,
        logits: &[f32],
        growth: usize,
    ) {
        if self.can_fork(req.ubatch) {
            self.eng.with_slot_kv(kv, |eng| {
                self.cow_pool.capture(eng, req, Some(logits), growth)
            });
        }
    }

    pub(crate) fn join_cow(
        &mut self,
        req: &crate::cow_pool::Request<'_>,
        growth: usize,
    ) -> Option<(model::engine::SlotKv, std::sync::Arc<[f32]>)> {
        self.cow_pool
            .join_live(&mut self.eng, req, growth)
            .or_else(|| self.checkout_cow(req, growth))
    }

    pub(crate) fn checkout_cow(
        &mut self,
        req: &crate::cow_pool::Request<'_>,
        growth: usize,
    ) -> Option<(model::engine::SlotKv, std::sync::Arc<[f32]>)> {
        self.cow_pool.checkout(&mut self.eng, req, growth)
    }

    pub(crate) fn replenish_cow(&mut self) {
        self.cow_pool.replenish(&mut self.eng);
    }

    pub(crate) fn adopt_cow(&mut self, mut kv: model::engine::SlotKv) {
        self.ws_last_step = None;
        // Images contain only target KV. Even an equal-length draft can belong
        // to a different tenant. The next suffix (or plain step on an exact
        // hit) starts a fresh DSpark attention window at the target position.
        if let Some(d) = &mut self.dspark {
            d.reset();
        }
        // As with live cache reuse, only newly evaluated suffix tokens
        // are appended to WorkspaceSam. Replaying a whole prompt here
        // would evict useful history and make checkout linear in context.
        self.swap_primary_with_slot(&mut kv);
    }

    pub(crate) fn fork_batch(&mut self, count: usize) -> Option<Vec<OxeBatchSlot>> {
        {
            // As with pooled followers, fork only target state. An empty
            // draft keeps SAM available and skips neural proposals until
            // the lane returns to solo decode.
            let (slots, bytes) = self.eng.fork_prefill(count).ok()?;
            eprintln!(
                "oxe: strict fork lanes={} prefix={} copied_bytes={bytes}",
                count + 1,
                self.eng.pos()
            );
            Some(
                slots
                    .into_iter()
                    .map(|kv| OxeBatchSlot {
                        kv,
                        draft: OxeBatchDraft::new(),
                    })
                    .collect(),
            )
        }
    }

    // Forked suffixes and wide MoE batches have no per-lane draft KV.
    // Evaluate their target directly without advancing the shared driver.
    fn prefill_target_only(&self, seg: &[u32], last: bool) -> Result<()> {
        if seg.is_empty() || seg.len() > self.eng.n_ctx.saturating_sub(self.eng.pos()) {
            return Err(EngineError("invalid batch prefill length".into()));
        }
        if let Some(&t) = seg.iter().find(|&&t| t as usize >= self.n_vocab) {
            return Err(EngineError(format!("token {t} out of vocab")));
        }
        if seg.len() == 1 {
            self.eng.step(&self.pool, seg[0]);
        } else {
            let team = team_for(&self.prefill_pool, &self.pool, seg.len());
            if !last && quiet_prefill() {
                self.eng.prefill_state_only(team, seg, self.ubatch);
            } else {
                self.eng.prefill(team, seg, self.ubatch);
            }
        }
        Ok(())
    }

    pub(crate) fn packed_quiet(
        &mut self,
        slot: &mut OxeBatchSlot,
        base: usize,
        seg: &[u32],
        cold: bool,
    ) -> Result<()> {
        if slot.pos() != base {
            return Err(EngineError("packed slot position mismatch".into()));
        }
        self.set_fast_mode(FastMode::Strict);
        self.eng.swap_slot_kv(&mut slot.kv);
        let growth = self.kv_growth.take();
        let result = if cold {
            self.prefill_quiet(seg)
        } else {
            self.prefill_target_only(seg, false)
        };
        self.kv_growth = growth;
        self.eng.swap_slot_kv(&mut slot.kv);
        result
    }

    // Use the same final backend call and SAM initialization as a cold
    // prefill_batch_slot with no neural drafter. Keep primary growth private.
    pub(crate) fn packed_cold_final(
        &mut self,
        slot: &mut OxeBatchSlot,
        prompt: &[u32],
    ) -> Result<Vec<f32>> {
        let start = slot.pos();
        self.set_fast_mode(FastMode::Strict);
        let growth = self.kv_growth.take();
        self.eng.swap_slot_kv(&mut slot.kv);
        #[cfg(feature = "npu-device")]
        let result = self
            .enter_prompt()
            .and_then(|()| self.prefill(&prompt[start..]).map(<[f32]>::to_vec));
        #[cfg(not(feature = "npu-device"))]
        let result = self.prefill(&prompt[start..]).map(<[f32]>::to_vec);
        self.eng.swap_slot_kv(&mut slot.kv);
        self.kv_growth = growth;
        if result.is_ok() {
            slot.draft.sam.extend_slice(prompt);
        }
        result
    }

    pub(crate) fn finish_fork(
        &mut self,
        slot: &mut OxeBatchSlot,
        prompt: &[u32],
        splits: &[usize],
        logits: &[f32],
        gp: &crate::generate::GenParams,
        mut progress: impl FnMut(usize),
    ) -> std::result::Result<Vec<f32>, crate::generate::GenError> {
        let start = slot.pos();
        slot.draft.sam.extend_slice(prompt);
        if start == prompt.len() {
            return Ok(logits.to_vec());
        }
        self.eng.swap_slot_kv(&mut slot.kv);
        let result = (|| {
            let mut pos = start;
            let step = self
                .ubatch
                .max(1)
                .saturating_mul(crate::generate::CANCEL_UBATCHES.max(1));
            for (end, last) in crate::batch::prefill_plan(0, splits, prompt.len(), step) {
                if end <= pos {
                    continue;
                }
                if gp.cancelled() {
                    return Err(crate::generate::GenError::Cancelled);
                }
                self.prefill_target_only(&prompt[pos..end], last)?;
                progress(end);
                if last {
                    return Ok(self.eng.logits().to_vec());
                }
                pos = end;
            }
            Err(crate::generate::GenError::Engine(EngineError(
                "invalid fork tail".into(),
            )))
        })();
        self.eng.swap_slot_kv(&mut slot.kv);
        result
    }

    /// Allocate a fresh, isolated [`OxeBatchSlot`] (4 KiB demand-paged KV + per-slot SAM/DSpark state).
    pub fn alloc_batch_slot(&self) -> Result<OxeBatchSlot> {
        let kv = self.eng.alloc_slot_kv().map_err(EngineError)?;
        Ok(OxeBatchSlot {
            kv,
            draft: OxeBatchDraft::new(),
        })
    }

    /// Capture Slot 0's live SAM + materialized DSpark KV into `draft` when transitioning from
    /// `B=1` into multi-slot `B >= 2` mode.
    pub fn capture_primary_draft(&mut self, prompt_and_gen: &[u32], draft: &mut OxeBatchDraft) {
        draft.reset();
        draft.sam.extend_slice(prompt_and_gen);
        let pos = self.eng.pos();
        if let Some(d) = &mut self.dspark {
            // Batch snapshots restore from row zero. A target-only checkout
            // may have initialized just the suffix, leaving older rows stale.
            if pos <= OXE_BATCH_DSPARK_MAX_CTX && d.model.kv_len() == pos && d.sam.len() == pos {
                let team = team_for(
                    &self.prefill_pool,
                    &self.pool,
                    d.model
                        .kv_len()
                        .saturating_sub(d.model.materialized_kv_len())
                        .max(1),
                );
                let snapshot = d.snapshot(team);
                if snapshot.kv_start == 0 && snapshot.kv_len == pos {
                    draft.dspark_kv.clear();
                    if d.write_kv_rows(0, pos, &mut draft.dspark_kv).is_ok() {
                        draft.dspark_kv_pos = pos;
                    }
                }
            }
        }
    }

    /// Restore Slot 0's live SAM + DSpark KV back into `self.dspark` (or sync drafters) when
    /// returning from `B >= 2` to `B = 1` single-slot mode.
    pub fn restore_primary_draft(&mut self, draft: &mut OxeBatchDraft) {
        let pos = self.eng.pos();
        if let Some(d) = &mut self.dspark {
            if draft.dspark_kv_pos > 0
                && draft.dspark_kv_pos + draft.dspark_pending_count == pos
                && d.read_kv_rows(0, draft.dspark_kv_pos, &mut draft.dspark_kv.as_slice())
                    .is_ok()
            {
                d.restore_snapshot(&DsparkSnapshot {
                    kv_len: draft.dspark_kv_pos,
                    kv_start: 0,
                    sam_tokens: draft.sam.tokens().to_vec(),
                });
                if draft.dspark_pending_count > 0 {
                    d.model.queue_target_features(
                        &draft.dspark_pending_taps,
                        draft.dspark_pending_pos,
                        draft.dspark_pending_count,
                    );
                }
            } else {
                d.reset();
            }
        }
        if let Some(d) = &mut self.dflash2 {
            d.reset();
        }
        if let Some(d) = &mut self.mtp {
            d.sync(&self.eng, None);
        }
        if let Some(d) = &mut self.nanbeige_spec {
            d.reset();
        }
    }

    /// Prefill `prompt` into an isolated `slot` using the EXACT same split boundaries, ubatch
    /// chunking, and `FastMode::Strict` math as `B=1` (`Worker::prefill_prompt`), returning the
    /// exact last-token logits (0-ULP bit-identical).
    pub(crate) fn prefill_batch_slot(
        &mut self,
        slot: &mut OxeBatchSlot,
        prompt: &[u32],
        splits: &[usize],
        strict_t1_tail: bool,
        capture_dspark_kv: bool,
        (cancel, mut progress): (Option<&std::sync::atomic::AtomicBool>, impl FnMut(usize)),
    ) -> std::result::Result<Vec<f32>, crate::generate::GenError> {
        #[cfg(feature = "npu-device")]
        self.enter_prompt()
            .map_err(crate::generate::GenError::Engine)?;
        if prompt.is_empty() {
            return Err(crate::generate::GenError::Engine(EngineError(
                "empty prompt".into(),
            )));
        }
        if prompt.len() > self.eng.n_ctx {
            return Err(crate::generate::GenError::ExceedContext(
                prompt.len(),
                self.eng.n_ctx,
            ));
        }
        if let Some(&t) = prompt.iter().find(|&&t| t as usize >= self.n_vocab) {
            return Err(crate::generate::GenError::Engine(EngineError(format!(
                "token {t} out of vocab"
            ))));
        }
        slot.reset();
        // Always prefill strictly lossless.
        self.set_fast_mode(FastMode::Strict);
        // The batch scheduler admitted the peer's full request separately.
        // Its prefill must never advance the primary's admission watermark.
        let primary_growth = self.kv_growth.take();
        self.eng.swap_slot_kv(&mut slot.kv);
        let res = (|| -> std::result::Result<Vec<f32>, crate::generate::GenError> {
            // Reset drafter scratch cleanly for this isolated slot's prefill.
            if let Some(d) = &mut self.dspark {
                d.reset();
            }
            if let Some(d) = &mut self.dflash2 {
                d.reset();
            }
            if let Some(d) = &mut self.nanbeige_spec {
                d.reset();
            }
            if let Some(d) = &mut self.mtp {
                d.sync(&self.eng, None);
            }
            let n = prompt.len();
            let u = self.ubatch.max(1);
            let step_toks = crate::generate::CANCEL_UBATCHES.max(1) * u;
            let fold_tail = !strict_t1_tail;
            let mut pos = 0usize;

            fn run_quiet(
                this: &mut OxeEngine,
                capture_dspark_kv: bool,
                seg: &[u32],
            ) -> std::result::Result<(), crate::generate::GenError> {
                if this.dflash2.is_some() || (!capture_dspark_kv && this.dspark.is_some()) {
                    this.prefill_target_only(seg, false)?;
                    Ok(())
                } else {
                    Ok(this.prefill_quiet(seg)?)
                }
            }
            fn run_final(
                this: &mut OxeEngine,
                capture_dspark_kv: bool,
                seg: &[u32],
            ) -> std::result::Result<Vec<f32>, crate::generate::GenError> {
                if this.dflash2.is_some() || (!capture_dspark_kv && this.dspark.is_some()) {
                    this.prefill_target_only(seg, true)?;
                    Ok(this.eng.logits().to_vec())
                } else {
                    Ok(this.prefill(seg)?.to_vec())
                }
            }

            // Respect message-boundary / pre_think splits identically to `Worker::prefill_prompt`.
            for &split_pos in splits {
                if split_pos <= pos || split_pos >= n - 1 {
                    continue;
                }
                while pos < split_pos {
                    if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                        return Err(crate::generate::GenError::Cancelled);
                    }
                    let end = (pos + step_toks).min(split_pos);
                    run_quiet(self, capture_dspark_kv, &prompt[pos..end])?;
                    progress(end);
                    pos = end;
                }
            }

            let logits = if fold_tail && n - pos >= 2 {
                while pos < n {
                    if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                        return Err(crate::generate::GenError::Cancelled);
                    }
                    let end = (pos + step_toks).min(n);
                    if end == n {
                        let row = run_final(self, capture_dspark_kv, &prompt[pos..end])?;
                        progress(end);
                        return Ok(row);
                    } else {
                        run_quiet(self, capture_dspark_kv, &prompt[pos..end])?;
                        progress(end);
                        pos = end;
                    }
                }
                unreachable!()
            } else {
                while pos < n - 1 {
                    if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                        return Err(crate::generate::GenError::Cancelled);
                    }
                    let end = (pos + step_toks).min(n - 1);
                    run_quiet(self, capture_dspark_kv, &prompt[pos..end])?;
                    progress(end);
                    pos = end;
                }
                if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
                    return Err(crate::generate::GenError::Cancelled);
                }
                let row = run_final(self, capture_dspark_kv, &prompt[n - 1..n])?;
                progress(n);
                row
            };
            Ok(logits)
        })();
        if res.is_ok() {
            if capture_dspark_kv {
                self.capture_primary_draft(prompt, &mut slot.draft);
            } else {
                slot.draft.sam.extend_slice(prompt);
            }
        }
        self.eng.swap_slot_kv(&mut slot.kv);
        self.kv_growth = primary_growth;
        #[cfg(feature = "npu-device")]
        self.release_prefill_under_pressure();
        if res.is_err() {
            slot.reset();
        }
        res
    }

    /// Propose up to `max_drafts` speculative draft tokens for one active batch slot using its
    /// isolated Suffix Automaton first (`~0.005 ms`), falling back to isolated per-slot DSpark
    /// when `allow_dspark` is true and DSpark is loaded. All drafts are strictly verified by the
    /// target model (`0-ULP` lossless).
    pub fn multi_slot_propose_drafts(
        &mut self,
        draft: &mut OxeBatchDraft,
        anchor_tok: u32,
        pos: usize,
        max_drafts: usize,
        allow_dspark: bool,
        out_drafts: &mut Vec<u32>,
    ) {
        self.propose_bounded_drafts(
            draft,
            anchor_tok,
            pos,
            max_drafts,
            if allow_dspark { max_drafts } else { 0 },
            out_drafts,
        );
    }

    /// Use a separate neural limit without repeating the SAM search on a miss.
    /// Returns true only when SAM supplied this chain.
    pub(crate) fn propose_bounded_drafts(
        &mut self,
        draft: &mut OxeBatchDraft,
        anchor_tok: u32,
        pos: usize,
        max_drafts: usize,
        neural_cap: usize,
        out_drafts: &mut Vec<u32>,
    ) -> bool {
        out_drafts.clear();
        let max_drafts = self
            .eng
            .speculative_lanes_at(pos, max_drafts.saturating_add(1))
            .saturating_sub(1);
        if max_drafts == 0 {
            return false;
        }
        // 1. Zero-RAM per-slot SAM verbatim continuation (instant on warm code edits).
        let min_match = if self.is_moe() {
            5
        } else if neural_cap > 0 && self.dspark.is_some() {
            4
        } else {
            3
        };
        let min_avail = 2;
        if draft
            .sam
            .try_draft(anchor_tok, min_match, min_avail, max_drafts, out_drafts)
        {
            return true;
        }
        // 2. Per-slot DSpark draft when available and within compact KV swap window.
        if neural_cap == 0 {
            return false;
        }
        let Some(d) = &mut self.dspark else {
            return false;
        };
        if draft.dspark_kv_pos == 0
            || pos > OXE_BATCH_DSPARK_MAX_CTX
            || draft.dspark_kv_pos + draft.dspark_pending_count != pos
        {
            return false;
        }
        let k_max = max_drafts
            .min(neural_cap)
            .min(d.depth)
            .min(d.model.cfg.max_draft_tokens());
        if k_max == 0 {
            return false;
        }
        if d.read_kv_rows(0, draft.dspark_kv_pos, &mut draft.dspark_kv.as_slice())
            .is_err()
        {
            return false;
        }
        d.restore_snapshot(&DsparkSnapshot {
            kv_len: draft.dspark_kv_pos,
            kv_start: 0,
            sam_tokens: Vec::new(),
        });
        if draft.dspark_pending_count > 0 {
            d.model.queue_target_features(
                &draft.dspark_pending_taps,
                draft.dspark_pending_pos,
                draft.dspark_pending_count,
            );
        }
        let (toks, _confs) = d.model.draft_block(
            &self.pool,
            &self.eng,
            anchor_tok,
            pos,
            k_max,
            d.conf_thresh,
            d.conf_mode,
        );
        // Append only the newly materialized KV rows (`old_kv_pos..pos`).
        let mat = d.model.materialized_kv_len();
        if mat >= draft.dspark_kv_pos && mat == pos {
            if mat > draft.dspark_kv_pos {
                if d.write_kv_rows(draft.dspark_kv_pos, mat, &mut draft.dspark_kv)
                    .is_ok()
                {
                    draft.dspark_kv_pos = mat;
                    draft.dspark_pending_taps.clear();
                    draft.dspark_pending_count = 0;
                    draft.dspark_pending_pos = mat;
                }
            } else {
                draft.dspark_pending_taps.clear();
                draft.dspark_pending_count = 0;
                draft.dspark_pending_pos = mat;
            }
        }
        out_drafts.extend_from_slice(&toks[..toks.len().min(k_max)]);
        false
    }

    /// Run one packed multi-slot verify pass over `seqs` on the selected thread team.
    pub fn multi_slot_verify(
        &mut self,
        seqs: &mut [model::engine::MultiSlotSeq<'_>],
    ) -> model::engine::MultiSlotVerifyOut {
        self.multi_slot_verify_with_routes(seqs, false)
    }

    pub(crate) fn multi_slot_verify_with_routes(
        &mut self,
        seqs: &mut [model::engine::MultiSlotSeq<'_>],
        collect_routes: bool,
    ) -> model::engine::MultiSlotVerifyOut {
        let total: usize = seqs.iter().map(|s| s.tokens.len()).sum();
        let vteam =
            self.eng
                .select_verify_team_for(&self.pool, verify_pool(&self.prefill_pool), total);
        self.eng
            .verify_multi_slot_with_routes(vteam, seqs, collect_routes)
    }

    /// Commit `keep_counts` per sequence after [`OxeEngine::multi_slot_verify`], recording
    /// committed tokens into each slot's isolated SAM and queuing target hidden taps for DSpark.
    pub fn multi_slot_commit(
        &mut self,
        seqs: &mut [model::engine::MultiSlotSeq<'_>],
        drafts: &mut [&mut OxeBatchDraft],
        out: &model::engine::MultiSlotVerifyOut,
        keep_counts: &[usize],
    ) {
        let record_taps = self.dspark.is_some();
        for s in 0..seqs.len() {
            let keep = keep_counts[s];
            let ln0 = out.lane_starts[s];
            let pos0 = match seqs[s].slot.as_deref() {
                None => self.eng.pos(),
                Some(sl) => sl.pos(),
            };
            for &tok in seqs[s].tokens.iter().take(keep) {
                drafts[s].sam.extend(tok);
            }
            // A long SAM run can bypass neural drafting indefinitely. Drop
            // an outdated snapshot instead of retaining the entire hidden history.
            if drafts[s].dspark_pending_count + keep > OXE_BATCH_PENDING_ROWS
                || pos0 + keep > OXE_BATCH_DSPARK_MAX_CTX
            {
                drafts[s].dspark_kv_pos = 0;
                drafts[s].dspark_pending_count = 0;
                drafts[s].dspark_pending_taps.clear();
            }
            if record_taps && drafts[s].dspark_kv_pos > 0 {
                if drafts[s].dspark_pending_count == 0 {
                    drafts[s].dspark_pending_pos = pos0;
                }
                if drafts[s].dspark_pending_pos + drafts[s].dspark_pending_count == pos0 {
                    for j in 0..keep {
                        drafts[s]
                            .dspark_pending_taps
                            .extend_from_slice(self.eng.tapped_lane(ln0 + j));
                    }
                    drafts[s].dspark_pending_count += keep;
                }
            }
            if let Some(d) = &mut self.dspark {
                let drafted = seqs[s].tokens.len().saturating_sub(1) as u64;
                let accepted = keep.saturating_sub(1) as u64;
                d.stats.drafted += drafted;
                d.stats.accepted += accepted;
            }
        }
        self.eng.commit_multi_slot(seqs, keep_counts);
    }

    /// Borrow the full logits slice computed for global packed lane `ln` in the last
    /// [`OxeEngine::multi_slot_verify`] call.
    #[inline]
    pub fn multi_slot_logits_lane(&self, ln: usize) -> &[f32] {
        self.eng.logits_lane(ln)
    }

    #[cfg(test)]
    pub(crate) fn reset_http_test(&mut self) -> usize {
        self.cow_pool.clear();
        self.http_states = Some(Default::default());
        self.eng.test_cohort_scans()
    }

    #[cfg(test)]
    pub(crate) fn record_http_state(&mut self, seed: u64, extra: Option<&mut OxeBatchSlot>) {
        if let Some(states) = &mut self.http_states {
            let mut bytes = Vec::new();
            if let Some(slot) = extra {
                self.eng
                    .with_slot_kv(&mut slot.kv, |e| e.write_state(&mut bytes))
                    .unwrap();
            } else {
                self.eng.write_state(&mut bytes).unwrap();
            }
            states.insert(seed, bytes);
        }
    }

    /// Borrow the inner `model::Engine` (used by unit tests and `batch.rs` slot bookkeeping).
    #[inline]
    pub fn core_engine(&self) -> &Core<'static> {
        &self.eng
    }

    /// O(1) swap of the engine's primary KV + recurrent arena with an extra [`model::engine::SlotKv`].
    #[inline]
    pub fn swap_primary_with_slot(&mut self, slot: &mut model::engine::SlotKv) {
        self.eng.swap_slot_kv(slot);
        if let Some(growth) = &mut self.kv_growth {
            growth.begin_request();
        }
    }
}

/// Max context length at which per-slot DSpark KV swapping stays active (`<= 20 MiB`/slot);
/// longer contexts automatically stay on zero-RAM per-slot SAM + packed multi-slot verify.
const OXE_BATCH_DSPARK_MAX_CTX: usize = 4096;
const OXE_BATCH_PENDING_ROWS: usize = 16;

/// Isolated per-slot speculative draft state (Suffix Automaton + optional DSpark KV buffer).
pub struct OxeBatchDraft {
    pub sam: model::dflash::SuffixAutomaton,
    dspark_kv: Vec<u8>,
    dspark_kv_pos: usize,
    dspark_pending_taps: Vec<f32>,
    dspark_pending_pos: usize,
    dspark_pending_count: usize,
}

impl OxeBatchDraft {
    pub fn new() -> Self {
        Self {
            sam: model::dflash::SuffixAutomaton::new(),
            dspark_kv: Vec::new(),
            dspark_kv_pos: 0,
            dspark_pending_taps: Vec::new(),
            dspark_pending_pos: 0,
            dspark_pending_count: 0,
        }
    }

    /// Only for a fresh fork at the identical prompt boundary. Target-only
    /// checkouts and partial draft snapshots cannot seed a neural proposal.
    pub(crate) fn fork_dspark(&mut self, source: &Self, pos: usize) {
        if source.dspark_kv_pos == pos && source.dspark_pending_count == 0 {
            self.dspark_kv.clone_from(&source.dspark_kv);
            self.dspark_kv_pos = pos;
        }
    }

    pub fn reset(&mut self) {
        self.sam.reset();
        self.dspark_kv.clear();
        self.dspark_kv_pos = 0;
        self.dspark_pending_taps.clear();
        self.dspark_pending_pos = 0;
        self.dspark_pending_count = 0;
    }

    pub fn release_mem(&mut self) {
        self.reset();
        self.dspark_kv.shrink_to_fit();
        self.dspark_pending_taps.shrink_to_fit();
    }
}

impl Default for OxeBatchDraft {
    fn default() -> Self {
        Self::new()
    }
}

/// Isolated extra sequence slot for multi-slot continuous batching on [`OxeEngine`].
pub struct OxeBatchSlot {
    pub kv: model::engine::SlotKv,
    pub draft: OxeBatchDraft,
}

impl OxeBatchSlot {
    #[inline]
    pub fn pos(&self) -> usize {
        self.kv.pos()
    }

    pub fn reset(&mut self) {
        self.kv.reset();
        self.draft.reset();
    }

    pub fn release_pages(&mut self) {
        self.kv.release_pages();
        self.draft.release_mem();
    }
}

impl OxeEngine {
    // Select only the verified path. Receipt requests need one scalar per
    // lane, so project before copying any vocabulary rows.
    fn project_spec<T>(
        &mut self,
        token: u32,
        greedy_only: bool,
        project: impl Fn(&[f32], u32) -> T,
    ) -> Result<Option<(Vec<u32>, Vec<T>)>> {
        if let Some(mut g) = self.try_triforce(token, false)? {
            let rows = g
                .iter()
                .enumerate()
                .map(|(i, &winner)| project(self.eng.logits_lane(i), winner))
                .collect();
            g.pop();
            return Ok(Some((g, rows)));
        }
        if self.mtp.is_none()
            && self.dspark.is_none()
            && self.dflash2.is_none()
            && self.nanbeige_spec.is_none()
        {
            return Ok(None);
        }
        if token as usize >= self.n_vocab {
            return Err(EngineError(format!("token {token} out of vocab")));
        }
        if self.eng.pos() + 1 > self.eng.n_ctx {
            return Err(EngineError("context full".into()));
        }
        self.ensure_verify()?;
        let mut out = Vec::new();
        let mut deferred = None;
        if self.try_ws_sam_step(token, &mut out, false, None, &mut deferred) {
            let rows: Vec<T> = (0..out.len())
                .map(|i| project(self.eng.logits_lane(i), out[i]))
                .collect();
            out.pop(); // the bonus token is not in the state yet
            return Ok(Some((out, rows)));
        }
        self.ws_last_step = None;
        let rows: Vec<T> = if let Some(d) = &mut self.dspark {
            let pending = d
                .model
                .kv_len()
                .saturating_sub(d.model.materialized_kv_len());
            // Full logits can feed the non-tree sampling fallback. Only
            // argmax and compact top-1 requests guarantee greedy selection.
            if pending > 8 && (!greedy_only || !d.defer_greedy_projection(&self.eng)) {
                let team = team_for(&self.prefill_pool, &self.pool, pending);
                d.flush_pending(team);
            }
            let ws_branches = if d.sam_enabled {
                self.sam_scope
                    .as_ref()
                    .map(|scope| {
                        let mut tail_buf = [0u32; crate::workspace_sam::SAM_QUERY_WINDOW];
                        let tlen = build_workspace_sam_tail(d.sam.tokens(), token, &mut tail_buf);
                        scope.query_tree_branches(
                            &tail_buf[..tlen],
                            4,
                            2,
                            self.eng.verify_lanes().saturating_sub(1),
                        )
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let hint_refs: Vec<(usize, &[u32])> = ws_branches
                .iter()
                .map(|(ml, v)| (*ml, v.as_slice()))
                .collect();
            d.episodic.clear_rejected_edges();
            d.step_with_workspace(
                &self.eng,
                &self.pool,
                verify_pool(&self.prefill_pool),
                token,
                &hint_refs,
                deferred.map(|(src, len)| (src, len, self.ws_sam_draft_buf.as_slice())),
                &mut out,
            );
            if d.horizon {
                if let Some(scope) = &self.sam_scope {
                    scope.reject_edges(d.episodic.rejected_edges());
                }
            }
            let path = d.last_path();
            debug_assert_eq!(path.len(), out.len());
            path.iter()
                .zip(&out)
                .map(|(&ln, &id)| project(self.eng.logits_lane(ln), id))
                .collect()
        } else if let Some(d) = &mut self.dflash2 {
            let pending = d
                .model
                .kv_len()
                .saturating_sub(d.model.materialized_kv_len());
            if pending > 8 {
                let team = team_for(&self.prefill_pool, &self.pool, pending);
                d.flush_pending(team);
            }
            let ws_branches = if d.sam_enabled {
                self.sam_scope
                    .as_ref()
                    .map(|scope| {
                        let mut tail_buf = [0u32; crate::workspace_sam::SAM_QUERY_WINDOW];
                        let tlen = build_workspace_sam_tail(d.sam.tokens(), token, &mut tail_buf);
                        scope.query_tree_branches(
                            &tail_buf[..tlen],
                            4,
                            2,
                            self.eng.verify_lanes().saturating_sub(1),
                        )
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let hint_refs: Vec<(usize, &[u32])> = ws_branches
                .iter()
                .map(|(ml, v)| (*ml, v.as_slice()))
                .collect();
            d.episodic.clear_rejected_edges();
            d.step_with_hints_and_verify_pool(
                &self.eng,
                &self.pool,
                verify_pool(&self.prefill_pool),
                token,
                &hint_refs,
                &mut out,
            );
            if d.horizon {
                if let Some(scope) = &self.sam_scope {
                    scope.reject_edges(d.episodic.rejected_edges());
                }
            }
            let path = d.last_path();
            debug_assert_eq!(path.len(), out.len());
            path.iter()
                .zip(&out)
                .map(|(&ln, &id)| project(self.eng.logits_lane(ln), id))
                .collect()
        } else if let Some(d) = &mut self.nanbeige_spec {
            d.step_with_verify_pool(
                &self.eng,
                &self.pool,
                verify_pool(&self.prefill_pool),
                token,
                &mut out,
            );
            (0..out.len())
                .map(|i| project(self.eng.logits_lane(i), out[i]))
                .collect()
        } else if let Some(d) = &mut self.mtp {
            d.step(&self.eng, &self.pool, token, &mut out);
            (0..out.len())
                .map(|i| project(self.eng.logits_lane(i), out[i]))
                .collect()
        } else {
            unreachable!()
        };
        out.pop(); // the bonus token is not in the state yet
        self.observe_sam_scope(&[token]);
        self.observe_sam_scope(&out);
        Ok(Some((out, rows)))
    }
}

impl Engine for OxeEngine {
    fn hardware_probe(&self) -> Option<crate::engine::HardwareProbe> {
        let layers = self
            .eng
            .plan
            .layers
            .iter()
            .filter(|l| matches!(l.ffn, model::plan::Ffn::Moe(_)))
            .count();
        if layers == 0 {
            return None;
        }
        #[cfg(feature = "npu-prefill")]
        let coverage = self.eng.w4a8_coverage();
        Some(Box::new(move |runtime| {
            #[cfg(feature = "npu-prefill")]
            let w4a8_layers = coverage
                .iter()
                .filter(|l| l.load(std::sync::atomic::Ordering::Relaxed))
                .count();
            #[cfg(not(feature = "npu-prefill"))]
            let w4a8_layers = 0;
            runtime.moe = Some(oxe_control::status::MoeCoverage {
                w4a8_layers,
                native_cpu_layers: layers.saturating_sub(w4a8_layers),
            });
        }))
    }

    fn cascade_checkpoint(&self) -> crate::engine::CascadeCheckpoint {
        let mut result = crate::engine::CascadeCheckpoint::default();
        if let Some(d) = &self.dflash2 {
            let s = &d.stats;
            result.sam = (s.sam_drafted, s.sam_accepted);
            result.dflash2 = (
                s.drafted.saturating_sub(s.sam_drafted),
                s.accepted.saturating_sub(s.sam_accepted),
            );
        } else if let Some(d) = &self.dspark {
            result.sam = (d.stats.sam_drafted, d.stats.sam_accepted);
        } else if let Some(m) = &self.mtp {
            result.mtp = (m.stats.drafted, m.stats.accepted);
        } else if let Some(d) = &self.nanbeige_spec {
            result.sam = (d.stats.sam_drafted, d.stats.sam_accepted);
        }
        result
    }

    fn attach_fitq2(
        &mut self,
        folder: std::sync::Arc<fitq::container_v2::Folder>,
    ) -> std::result::Result<(), String> {
        self.eng.attach_fitq2(folder)
    }
    fn clear_cow_pool(&mut self) {
        self.cow_pool.clear();
    }
    fn clear_cow_scope(&mut self, matches: &dyn Fn(&str) -> bool) {
        self.cow_pool.clear_scope(matches);
    }
    type Snapshot = OxeSnapshot;

    fn admit_request(&mut self, prompt: usize, predict: i64) -> Result<()> {
        let ctx = self.eng.n_ctx;
        if let Some(growth) = &mut self.kv_growth {
            growth.begin_request();
            return self.ensure_kv(prompt.max(1));
        }
        if ctx < crate::cow_pool::LONG_CTX {
            return Ok(());
        }
        let limit = prompt
            .saturating_add(usize::try_from(predict).unwrap_or(ctx))
            .min(ctx);
        self.admit_kv(limit).map_err(EngineError)
    }
    fn n_ctx(&self) -> usize {
        self.eng.n_ctx
    }
    fn n_vocab(&self) -> usize {
        self.n_vocab
    }
    fn n_past(&self) -> usize {
        self.eng.pos()
    }
    fn release_accelerators(&mut self) -> Result<()> {
        #[cfg(feature = "npu-device")]
        {
            self.eng.release_cpm5_draft();
            self.handoff.pack = None;
            self.handoff.recipe = None;
        }
        #[cfg(feature = "npu-prefill")]
        if let Some(s) = self.eng.npu_prefill_stats() {
            self.cow_pool.clear();
            self.eng.release_npu_prefill();
            #[cfg(target_os = "linux")]
            if std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1") {
                eprintln!(
                    "oxe-server: post-release DMA-BUF fd bytes {:?}",
                    dma_fd_bytes()
                );
            }
            eprintln!(
                "oxe-server: npu-prefill released reserved_dma_bytes={}",
                s.reserved_dma_bytes
            );
        }
        Ok(())
    }
    fn auto_horizon_eligible(&self, short_edit: bool) -> bool {
        short_edit
            && self.mtp_max_depth == 7
            && self
                .dspark
                .as_ref()
                .is_some_and(|d| d.tree_enabled && d.sam_enabled)
            && self.eng.verify_nthreads() == 8
            && self.eng.plan.desc.n_expert > 0
    }
    fn probe_prompt_copy(&self) -> bool {
        self.eng.plan.desc.n_expert_used >= 16
            && self.dspark.as_ref().is_some_and(|d| d.sam_enabled)
            && !self.elite_dspark_target()
    }
    fn set_auto_horizon(&mut self, enabled: bool) {
        if let Some(d) = &mut self.dspark {
            d.horizon = enabled;
            d.episodic.set_enabled(enabled);
        }
    }
    fn set_sam_scope(&mut self, scope: Option<crate::workspace_sam::WorkspaceSamScope>) {
        if let Some(d) = &mut self.dspark {
            d.tree_budget = Default::default();
            d.guard.reset_plain_backoff();
        }
        if let Some(d) = &mut self.dflash2 {
            d.tree_budget = Default::default();
        }
        self.copy_end = None;
        self.turbo_copy = None;
        self.sam_scope_new_turn = scope.is_some();
        self.sam_scope = scope;
    }
    fn relaxed_ev_depth(&self) -> bool {
        self.fixed_dspark_target() && self.eng.pos() < 256 && is_linux_m2()
    }
    fn set_greedy_request(&mut self, greedy: bool, mode: FastMode) {
        self.set_strict_greedy(greedy && !mode.is_fast());
        self.short_draft_start = None;
        // Limit unproductive short neural proposals in strict mode too.
        // The target verifier, acceptance and replay checks stay unchanged.
        if greedy
            && self.eng.pos() < 256
            && self.dflash2.as_ref().is_some_and(|d| d.short_dense_verify)
            && is_linux_m2()
        {
            let (offered, accepted) = self.spec_counters();
            self.short_draft_start = self
                .neural_copy_rounds()
                .map(|copies| (offered, accepted, copies));
        }
    }
    fn set_prompt_replay(&mut self, replay: bool) {
        if replay {
            self.short_draft_start = None;
        }
        self.prefer_workspace = prefer_workspace_replay(
            replay,
            self.dflash2.as_ref().is_some_and(|d| d.short_dense_verify),
            self.eng.pos(),
            is_linux_m2,
        );
        self.fast_replay = replay
            && self.fixed_dspark_target()
            && self.eng.pos() < 256
            && is_linux_m2()
            && std::env::var_os("OXE_M2_REPLAY_K14").is_none_or(|v| v == "1");
    }
    fn set_copy_budget(&mut self, rows: usize) {
        self.copy_budget = rows.clamp(1, 64);
    }
    fn select_decode_mode(&mut self, request: FastMode, copy: bool) -> Result<()> {
        // Short Nanbeige edits can already have a complete workspace
        // continuation. Keep the ordinary SAM priority before opening
        // an expanding live-copy window on Apple Linux.
        let xplus_keep_fast_copy = sched::calibrated_x_plus() && request.is_fast();
        if (request.is_turbo() || xplus_keep_fast_copy) && !self.prefer_workspace {
            self.turbo_copy.get_or_insert_default();
        } else {
            self.turbo_copy = None;
        }
        let nanbeige_strict_copy = sched::calibrated_x_plus()
            && self.dflash2.as_ref().is_some_and(|d| d.short_dense_verify);
        self.copy_rows = if (request.is_fast() || nanbeige_strict_copy) && !self.prefer_workspace {
            64
        } else {
            0
        };
        let mode = if copy && !self.elite_dspark_target() && !xplus_keep_fast_copy {
            FastMode::Strict
        } else {
            request
        };
        self.packed_replay = self.prefer_workspace && mode.is_turbo();
        self.fast_replay =
            (self.fast_replay || self.elite_dspark_target()) && mode.is_fast() && !mode.is_turbo();
        self.set_decode_mode(mode);
        if let Some(a) = &mut self.advisory {
            a.calibrate(mode.is_turbo());
        }
        if mode.is_fast() {
            if let Err(e) = self.eng.start_cpm_decode() {
                self.set_fast_mode(FastMode::Strict);
                return Err(EngineError(e));
            }
        }
        Ok(())
    }
    fn set_decode_mode(&mut self, mode: FastMode) {
        // This dense model gains nothing from router pruning. Substitutions
        // broke both short imports and long workspace copies. Bound only the
        // static draft head and retain exact split-loop target decisions.
        if let Some(cfg) = mode.config() {
            if let Some(driver) = self.dflash2.as_mut().filter(|d| d.short_dense_verify) {
                driver.loop1_deferred = cfg.loop1_deferred;
                self.configure_fast_mode_v2(nanbeige_decode_config(cfg));
                return;
            }
        }
        self.set_fast_mode_inner(mode);
    }
    fn set_fast_mode(&mut self, mode: FastMode) {
        if !mode.is_fast() {
            self.clear_copy_state();
        }
        self.set_fast_mode_inner(mode);
    }
    fn set_strict_tokens(&mut self, ids: &[u32]) {
        self.configure_strict_tokens(ids);
    }
    fn set_token_lock_tiers(&mut self, tiers: &[u8]) {
        // Remap server packed 2-bit encoding (`0=HARD, 1=TIGHT, 2=NORMAL`) to
        // `model::Engine` packed 2-bit encoding (`3=hard, 2=tight, 0=open`).
        let mut remapped = Vec::with_capacity(tiers.len());
        for &byte in tiers {
            let mut out = 0u8;
            for lane in 0..4 {
                let shift = lane * 2;
                let mapped = match (byte >> shift) & 0x03 {
                    crate::engine::TOKEN_LOCK_HARD => 3u8,
                    crate::engine::TOKEN_LOCK_TIGHT => 2u8,
                    _ => 0u8,
                };
                out |= mapped << shift;
            }
            remapped.push(out);
        }
        self.configure_token_lock_tiers(&remapped);
    }
    fn reset(&mut self) {
        if let Some(a) = &mut self.advisory {
            a.reset();
        }
        self.clear_copy_state();
        self.eng.detach_prefix();
        self.ws_last_step = None;
        if self.sam_scope.is_some() {
            self.sam_scope_new_turn = true;
        }
        self.eng.reset();
        if let Some(d) = &mut self.mtp {
            d.sync(&self.eng, None);
        }
        if let Some(d) = &mut self.dspark {
            d.reset();
        }
        if let Some(d) = &mut self.dflash2 {
            d.reset();
        }
        if let Some(d) = &mut self.nanbeige_spec {
            d.reset();
        }
    }
    fn restricted_logits(&mut self, tokens: &[u32], ids: &[u32]) -> Result<&[f32]> {
        if self.mtp.is_some()
            || self.dflash2.is_some()
            || self.dspark.is_some()
            || self.nanbeige_spec.is_some()
        {
            return self.prefill(tokens);
        }
        if tokens.is_empty()
            || tokens.len() > self.n_ctx().saturating_sub(self.n_past())
            || tokens.iter().any(|&t| t as usize >= self.n_vocab)
        {
            return Err(EngineError("invalid constrained segment".into()));
        }
        self.ensure_kv(self.eng.pos() + tokens.len())?;
        self.ws_last_step = None;
        let team = team_for(&self.prefill_pool, &self.pool, tokens.len());
        self.eng.with_head_rows(&[ids.to_vec()], |eng| {
            if let [t] = tokens {
                eng.step(&self.pool, *t);
            } else {
                eng.prefill(team, tokens, self.ubatch);
            }
        });
        self.observe_sam_scope(tokens);
        Ok(self.eng.logits())
    }
    fn constrained_lanes(&self) -> usize {
        if self.eng.plan.desc.n_recurrent() != 0
            || self.mtp.is_some()
            || self.dflash2.is_some()
            || self.dspark.is_some()
            || self.nanbeige_spec.is_some()
        {
            0
        } else {
            self.eng.speculative_lanes().min(16)
        }
    }
    fn verify_constrained(&mut self, tree: &mut crate::json_ff::DecisionTree) -> Result<()> {
        self.ensure_kv(self.eng.pos() + tree.tokens.len())?;
        self.ws_last_step = None;
        self.eng.with_head_rows(&tree.legal, |eng| {
            eng.verify_tree(&self.pool, &tree.tokens, &tree.parents)
        });
        tree.scores = tree
            .legal
            .iter()
            .enumerate()
            .map(|(ln, ids)| {
                let row = self.eng.logits_lane(ln);
                ids.iter().map(|&i| row[i as usize]).collect()
            })
            .collect();
        Ok(())
    }
    fn commit_constrained(&mut self, tree: &crate::json_ff::DecisionTree) -> Result<()> {
        self.eng.commit_tree(&tree.path);
        self.observe_sam_scope(
            &tree
                .path
                .iter()
                .map(|&i| tree.tokens[i])
                .collect::<Vec<_>>(),
        );
        Ok(())
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn strict_resident_prompt(&self, rows: usize) -> bool {
        oxe_metal::resident_enabled()
            && self.eng.pos() == 0
            && self.mtp.is_none()
            && model::engine::metal_prompt_rows(&self.eng.plan.desc.arch, rows)
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn strict_resident_chunk(&self, rows: usize) -> usize {
        metal_first_chunk(&self.eng.plan.desc.arch, rows)
    }
    #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
    fn resident_prompt(&self, rows: usize) -> bool {
        self.eng.has_spirv()
            && self.eng.pos() == 0
            && self.mtp.is_none()
            && (128..=2560).contains(&rows)
    }
    #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
    fn prefill_resident(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        let team = team_for(&self.prefill_pool, &self.pool, tokens.len());
        self.ws_last_step = None;
        let anchor = self.eng.spirv_prompt(tokens).map_err(EngineError)?;
        eprintln!("oxe: SPIR-V v5 prefilled {} rows", tokens.len());
        if let Some(d) = &mut self.dspark {
            dspark_prefill_batched(
                &mut self.eng,
                d,
                team,
                tokens,
                self.ubatch,
                false,
                Some(anchor),
            );
        } else if let Some(d) = &mut self.dflash2 {
            dflash2_prefill_batched(
                &mut self.eng,
                d,
                team,
                tokens,
                self.ubatch,
                false,
                Some(anchor),
            );
        } else if let Some(d) = &mut self.nanbeige_spec {
            d.observe_prefill(0, tokens);
        }
        self.observe_sam_scope(tokens);
        Ok(self.eng.logits())
    }
    fn prefill_team_width(&self, tokens: usize, step: u8) -> usize {
        prompt_team(
            &self.prefill_pool,
            &self.middle_pool,
            &self.pool,
            tokens,
            step,
        )
        .nthreads()
    }
    fn thermal_teams(&self) -> bool {
        self.middle_pool.is_some()
    }
    fn set_thermal_step(&mut self, step: u8) {
        self.thermal_step = step;
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        #[cfg(feature = "npu-device")]
        self.enter_prompt()?;
        if tokens.len() > 1 && self.eng.kv_type() == model::engine::KvType::Tq4 {
            for token in tokens {
                self.prefill(std::slice::from_ref(token))?;
            }
            return Ok(self.eng.logits());
        }
        if tokens.is_empty() {
            return Err(EngineError("empty prefill".into()));
        }
        if self.eng.pos() + tokens.len() > self.eng.n_ctx {
            return Err(EngineError("context full".into()));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.n_vocab) {
            return Err(EngineError(format!("token {t} out of vocab")));
        }
        self.ensure_kv(self.eng.pos() + tokens.len())?;
        self.ws_last_step = None;
        let team = prompt_team(
            &self.prefill_pool,
            &self.middle_pool,
            &self.pool,
            tokens.len(),
            self.thermal_step,
        );
        if let Some(d) = &mut self.dspark {
            if tokens.len() == 1 {
                let mut out = Vec::new();
                d.step_plain(&self.eng, &self.pool, tokens[0], &mut out);
            } else {
                dspark_prefill_batched(&mut self.eng, d, team, tokens, self.ubatch, false, None);
            }
        } else if let Some(d) = &mut self.dflash2 {
            if tokens.len() == 1 {
                let mut out = Vec::new();
                d.step_plain(&self.eng, &self.pool, tokens[0], &mut out);
            } else {
                dflash2_prefill_batched(&mut self.eng, d, team, tokens, self.ubatch, false, None);
            }
        } else if let Some(d) = &mut self.nanbeige_spec {
            let p0 = self.eng.pos();
            if tokens.len() == 1 {
                d.step_plain(&self.eng, &self.pool, tokens[0]);
            } else {
                target_prompt(&mut self.eng, team, tokens, self.ubatch, false);
                d.observe_prefill(p0, tokens);
            }
        } else {
            match &mut self.mtp {
                Some(d) if tokens.len() == 1 => {
                    let mut out = Vec::new();
                    d.step_plain(&self.eng, &self.pool, tokens[0], &mut out);
                }
                Some(d) => {
                    d.prefill_batched(&self.eng, team, &self.pool, tokens, self.ubatch);
                }
                None if tokens.len() == 1 => {
                    self.eng.step(&self.pool, tokens[0]);
                }
                None => {
                    target_prompt(&mut self.eng, team, tokens, self.ubatch, false);
                }
            }
        }
        if let Some(a) = &mut self.advisory {
            if tokens.len() == 1 {
                a.commit(&self.eng, tokens[0]);
            } else {
                a.reset();
            }
        }
        self.observe_sam_scope(tokens);
        #[cfg(feature = "npu-prefill")]
        self.log_npu_prefill();
        #[cfg(feature = "npu-device")]
        self.release_prefill_under_pressure();
        Ok(self.eng.logits())
    }
    /// MAGIC-PLAN MP-5: a multi-token segment whose logits are not read skips the output head
    /// (`Core::prefill_state_only`: same KV, recurrent state, and hidden taps; disable with
    /// `OXE_PREFILL_QUIET=0`). DSpark stays on `prefill_state_only` (capturing hidden taps without
    /// computing discarded intermediate logits) and queues taps lazily; MTP keeps the normal path.
    fn prefill_quiet(&mut self, tokens: &[u32]) -> Result<()> {
        #[cfg(feature = "npu-device")]
        self.enter_prompt()?;
        if self.eng.kv_type() == model::engine::KvType::Tq4
            || self.mtp.is_some()
            || tokens.len() < 2
            || !quiet_prefill()
        {
            return self.prefill(tokens).map(|_| ());
        }
        if self.eng.pos() + tokens.len() > self.eng.n_ctx {
            return Err(EngineError("context full".into()));
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= self.n_vocab) {
            return Err(EngineError(format!("token {t} out of vocab")));
        }
        self.ensure_kv(self.eng.pos() + tokens.len())?;
        self.ws_last_step = None;
        let team = prompt_team(
            &self.prefill_pool,
            &self.middle_pool,
            &self.pool,
            tokens.len(),
            self.thermal_step,
        );
        if let Some(d) = &mut self.dspark {
            dspark_prefill_batched(&mut self.eng, d, team, tokens, self.ubatch, true, None);
        } else if let Some(d) = &mut self.dflash2 {
            dflash2_prefill_batched(&mut self.eng, d, team, tokens, self.ubatch, true, None);
        } else {
            let p0 = self.eng.pos();
            target_prompt(&mut self.eng, team, tokens, self.ubatch, true);
            if let Some(d) = &mut self.nanbeige_spec {
                d.observe_prefill(p0, tokens);
            }
        }
        if let Some(a) = &mut self.advisory {
            if tokens.len() == 1 {
                a.commit(&self.eng, tokens[0]);
            } else {
                a.reset();
            }
        }
        self.observe_sam_scope(tokens);
        #[cfg(feature = "npu-prefill")]
        self.log_npu_prefill();
        Ok(())
    }
    fn snapshot(&mut self) -> Result<OxeSnapshot> {
        let pool = &self.pool;
        Ok(OxeSnapshot {
            rec: RecurrentPoint::Raw(self.eng.save_recurrent()),
            mtp: self.mtp.as_ref().map(MtpState::of),
            dspark: self.dspark.as_mut().map(|d| d.snapshot(pool)),
            dflash2: self.dflash2.as_mut().map(|d| d.snapshot(pool)),
            nanbeige_sam: self
                .nanbeige_spec
                .as_ref()
                .map(NanbeigeSpecDriver::sam_tokens),
        })
    }
    fn compress_snapshot(&self, s: &mut OxeSnapshot) -> Option<(usize, usize)> {
        let RecurrentPoint::Raw(rec) = &s.rec else {
            return None;
        };
        if rec.bytes() == 0 || rec.bytes() > crate::cache::Frame::LIMIT - 24 {
            return None;
        }
        let mut bytes = Vec::with_capacity(rec.bytes() + 24);
        rec.write_to(&mut bytes).ok()?;
        let f = crate::cache::Frame::pack(&bytes)?;
        let sizes = f.sizes();
        s.rec = RecurrentPoint::Packed(f);
        Some(sizes)
    }
    fn snapshot_reuse(&mut self, old: OxeSnapshot) -> Result<OxeSnapshot> {
        let RecurrentPoint::Raw(old) = old.rec else {
            return self.snapshot();
        };
        let rec = self.eng.save_recurrent_into(old);
        let pool = &self.pool;
        Ok(OxeSnapshot {
            rec: RecurrentPoint::Raw(rec),
            mtp: self.mtp.as_ref().map(MtpState::of),
            dspark: self.dspark.as_mut().map(|d| d.snapshot(pool)),
            dflash2: self.dflash2.as_mut().map(|d| d.snapshot(pool)),
            nanbeige_sam: self
                .nanbeige_spec
                .as_ref()
                .map(NanbeigeSpecDriver::sam_tokens),
        })
    }
    fn state_size_hint(&self) -> usize {
        // + MTP rows / DSpark / DFlash2 KV rows when on: a hint only
        self.eng.state_bytes()
            + self
                .mtp
                .as_ref()
                .map_or(0, |_| self.eng.pos() * 4 * self.eng.plan.desc.n_embd)
            + self
                .dspark
                .as_ref()
                .map_or(0, |d| self.eng.pos() * (d.kv_row_bytes() + 4))
            + self
                .dflash2
                .as_ref()
                .map_or(0, |d| self.eng.pos() * (d.kv_row_bytes() + 4))
    }
    fn restore(&mut self, s: &OxeSnapshot) -> Result<()> {
        if let Some(a) = &mut self.advisory {
            a.reset();
        }
        let decoded;
        let rec = match &s.rec {
            RecurrentPoint::Raw(r) => r,
            RecurrentPoint::Packed(frame) => {
                decoded = RecurrentSnapshot::read_from(
                    &mut &frame.decode()?[..],
                    self.eng.recurrent_lens(),
                )
                .map_err(|e| EngineError(e.to_string()))?;
                &decoded
            }
        };
        if rec.pos > self.eng.pos() {
            return Err(EngineError(
                "restore of a snapshot ahead of the current position".into(),
            ));
        }
        self.clear_copy_state();
        self.ws_last_step = None;
        if self.sam_scope.is_some() {
            self.sam_scope_new_turn = true;
        }
        self.eng.restore_recurrent(rec);
        self.restore_mtp(s.mtp.as_ref());
        if let Some(d) = &mut self.dspark {
            if let Some(ds) = &s.dspark {
                d.restore_snapshot(ds);
            } else {
                d.sync(self.eng.pos());
            }
        }
        if let Some(d) = &mut self.dflash2 {
            if let Some(ds) = &s.dflash2 {
                d.restore_snapshot(ds);
            } else {
                d.sync(self.eng.pos());
            }
        }
        if let Some(d) = &mut self.nanbeige_spec {
            if let Some(toks) = &s.nanbeige_sam {
                d.restore_sam_tokens(toks);
            } else {
                d.sync(self.eng.pos());
            }
        }
        Ok(())
    }
    fn snapshot_size_hint(&self) -> usize {
        let (conv, ssm) = self.eng.recurrent_lens();
        let draft =
            if self.dspark.is_some() || self.dflash2.is_some() || self.nanbeige_spec.is_some() {
                self.eng.pos().saturating_mul(4).saturating_add(24)
            } else {
                0
            };
        conv.saturating_add(ssm)
            .saturating_mul(4)
            .saturating_add(draft)
    }
    fn snapshot_bytes(s: &OxeSnapshot) -> usize {
        let bytes = match &s.rec {
            RecurrentPoint::Raw(r) => r.bytes(),
            RecurrentPoint::Packed(f) => f.len(),
        };
        bytes
            + s.mtp.as_ref().map_or(0, MtpState::bytes)
            + s.dspark.as_ref().map_or(0, DsparkSnapshot::bytes)
            + s.dflash2.as_ref().map_or(0, DsparkSnapshot::bytes)
            + s.nanbeige_sam.as_ref().map_or(0, |v| v.len() * 4)
    }
    #[cfg(target_os = "linux")]
    fn future_job(&self, rows: usize) -> Option<crate::engine::FutureJob> {
        // Only the plain CPU constructor. No shared scratch, device queues,
        // mutable draft drivers or speculative modes on the private engine.
        if self.eng.verify_lanes() != 1
            || self.mtp.is_some()
            || self.dflash2.is_some()
            || self.dspark.is_some()
            || self.nanbeige_spec.is_some()
            || self.kv_growth.is_some()
            || self.eng.streams_experts()
            || self.eng.plan.desc.n_expert != 0
            || self.eng.arena_bytes() > 128 << 20
            || self.prefill_scratch_bytes() > 128 << 20
            || self.eng.prefill_ctx_bytes_allocated()? > 128 << 20
            || self.eng.prefill_scratch_rows() < rows
            || self.eng.pos() + rows > self.eng.n_ctx
            || self
                .eng
                .state_bytes()
                .checked_add(self.eng.kv_row_bytes().checked_mul(rows)?)?
                > 32 << 20
        {
            return None;
        }
        #[cfg(feature = "npu-prefill")]
        if self.npu_prefill_identity.is_some() {
            return None;
        }
        #[cfg(all(feature = "resident", target_arch = "aarch64"))]
        if self.eng.has_spirv() {
            return None;
        }
        let plan = self.eng.plan;
        let ws = self.eng.weights();
        let pos = self.eng.pos();
        let cpus = team_for(&self.prefill_pool, &self.pool, rows)
            .cpus()
            .to_vec();
        let ubatch = self.ubatch;
        let n_ctx = self.eng.n_ctx;
        let layout = self.eng.state_layout();
        let attn = self.eng.pf_attn();
        let threads = self.eng.pf_attn_threads();
        Some(Box::new(move |base, suffix, cancel| {
            if cancel()
                || suffix.len() != rows
                || crate::cache::launch_available_memory(crate::cache::meminfo().1?)? < 1024 << 20
            {
                return None;
            }
            let mut core = Core::new(
                plan,
                ws,
                EngineConfig {
                    n_ctx,
                    logits: true,
                    trace: false,
                    profile: false,
                },
            )
            .ok()?;
            if core.state_layout() != layout || cancel() {
                return None;
            }
            core.set_pf_attn(attn);
            core.set_pf_attn_threads(threads);
            core.read_state(&mut &base[..], pos).ok()?;
            let team = DetachedPool::new(&cpus, Duration::ZERO).ok()?;
            if cancel() {
                return None;
            }
            core.prefill(&team, suffix, ubatch);
            if cancel() || core.pos() != pos + rows {
                return None;
            }
            let mut state = Vec::with_capacity(core.state_bytes());
            core.write_state(&mut state).ok()?;
            Some((state, core.logits().to_vec()))
        }))
    }
    fn state_id(&self) -> Option<String> {
        #[cfg(feature = "npu-device")]
        if self.handoff.pressure_fallback {
            return None;
        }
        // Both disk stores and parked sessions derive their keys from this
        // layout. Keep the historical CPU identity byte-for-byte unchanged.
        let id = format!(
            "oxe-state-v1 {} mtp={}",
            self.eng.state_layout(),
            self.mtp_id.as_deref().unwrap_or("false")
        );
        #[cfg(feature = "npu-prefill")]
        let id = match &self.npu_prefill_identity {
            Some(npu) => npu_state_id(
                &id,
                npu,
                self.pool.nthreads(),
                self.prefill_pool.as_ref().map_or(0, |p| p.nthreads()),
                self.ubatch,
            ),
            None => id,
        };
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let id = if self.eng.plan.desc.transformer.is_some()
            && oxe_metal::projection_prefill_enabled()
        {
            format!("{id} prefill=metal-panels-v1:ubatch={}", self.ubatch)
        } else {
            id
        };
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let id = metal_state_id(
            id,
            oxe_metal::resident_enabled(),
            &self.eng.plan.desc.arch,
            self.eng.kv_type(),
            self.ubatch,
        );
        #[cfg(all(feature = "resident", target_os = "linux", target_arch = "aarch64"))]
        if self.eng.has_spirv() {
            return Some(format!("{id} spirv-v5"));
        }
        Some(id)
    }
    fn kv_row_bytes(&self) -> usize {
        self.eng.kv_row_bytes()
            + self.dspark.as_ref().map_or(0, DsparkDriver::kv_row_bytes)
            + self.dflash2.as_ref().map_or(0, DFlash2Driver::kv_row_bytes)
    }
    fn kv_rows_save(&mut self, a: usize, b: usize, w: &mut dyn std::io::Write) -> Result<()> {
        self.eng
            .write_kv_rows(a, b, w)
            .map_err(|e| EngineError(format!("save kv rows: {e}")))?;
        if let Some(d) = &mut self.dspark {
            d.flush_pending(&self.pool);
            d.write_kv_rows(a, b, w)
                .map_err(|e| EngineError(format!("save dspark kv rows: {e}")))?;
        }
        if let Some(d) = &mut self.dflash2 {
            d.flush_pending(&self.pool);
            d.write_kv_rows(a, b, w)
                .map_err(|e| EngineError(format!("save dflash2 kv rows: {e}")))?;
        }
        Ok(())
    }
    fn kv_rows_load(&mut self, a: usize, b: usize, r: &mut dyn std::io::Read) -> Result<()> {
        self.ensure_kv(b)?;

        self.eng
            .read_kv_rows(a, b, r)
            .map_err(|e| EngineError(format!("load kv rows: {e}")))?;
        if let Some(d) = &mut self.dspark {
            d.read_kv_rows(a, b, r)
                .map_err(|e| EngineError(format!("load dspark kv rows: {e}")))?;
        }
        if let Some(d) = &mut self.dflash2 {
            d.read_kv_rows(a, b, r)
                .map_err(|e| EngineError(format!("load dflash2 kv rows: {e}")))?;
        }
        Ok(())
    }
    fn snap_save(&mut self, s: &OxeSnapshot, w: &mut dyn std::io::Write) -> Result<()> {
        let e = |e: std::io::Error| EngineError(format!("save snapshot: {e}"));
        match &s.rec {
            RecurrentPoint::Raw(rec) => rec.write_to(w).map_err(e)?,
            RecurrentPoint::Packed(f) => w.write_all(&f.decode()?).map_err(e)?,
        }
        if let Some(m) = &s.mtp {
            w.write_all(&[SNAP_MTP_V2]).map_err(e)?;
            m.write(w).map_err(e)
        } else if let Some(ds) = &s.dspark {
            w.write_all(&[SNAP_DSPARK_V1]).map_err(e)?;
            ds.write(w).map_err(e)
        } else if let Some(df) = &s.dflash2 {
            w.write_all(&[SNAP_DFLASH2_V1]).map_err(e)?;
            df.write(w).map_err(e)
        } else {
            w.write_all(&[SNAP_NO_MTP]).map_err(e)
        }
    }
    fn snap_save_live(&mut self, w: &mut dyn std::io::Write) -> Result<()> {
        // straight from the live buffers: no 63 MiB snapshot copy (shutdown memory floor, M2)
        let e = |e: std::io::Error| EngineError(format!("save snapshot: {e}"));
        self.eng.write_recurrent(w).map_err(e)?;
        if let Some(d) = &self.mtp {
            w.write_all(&[SNAP_MTP_V2]).map_err(e)?;
            MtpState::of(d).write(w).map_err(e)
        } else if let Some(d) = &mut self.dspark {
            let ds = d.snapshot(&self.pool);
            w.write_all(&[SNAP_DSPARK_V1]).map_err(e)?;
            ds.write(w).map_err(e)
        } else if let Some(d) = &mut self.dflash2 {
            let ds = d.snapshot(&self.pool);
            w.write_all(&[SNAP_DFLASH2_V1]).map_err(e)?;
            ds.write(w).map_err(e)
        } else {
            w.write_all(&[SNAP_NO_MTP]).map_err(e)
        }
    }
    fn snap_load(&mut self, r: &mut dyn std::io::Read, n_pos: usize) -> Result<()> {
        self.ensure_kv(n_pos)?;

        let e = |e: std::io::Error| EngineError(format!("load snapshot: {e}"));
        let rec =
            model::engine::RecurrentSnapshot::read_from(r, self.eng.recurrent_lens()).map_err(e)?;
        if rec.pos != n_pos {
            return Err(EngineError(
                "load snapshot: position does not match its rows".into(),
            ));
        }
        let mut b1 = [0u8; 1];
        r.read_exact(&mut b1).map_err(e)?;
        self.ws_last_step = None;
        if self.sam_scope.is_some() {
            self.sam_scope_new_turn = true;
        }
        // v0.5.5: 1-token exact KV length truncation for pure-attention models (`n_recurrent == 0`).
        // Never permitted for recurrent/GDN models (`recurrent_lens() != (0, 0)`).
        if b1[0] == crate::cache::SNAP_KV_TRUNCATE {
            if self.eng.recurrent_lens() != (0, 0) {
                return Err(EngineError(
                    "kv truncate requires pure-attention model (n_recurrent == 0)".into(),
                ));
            }
            if n_pos > self.eng.pos() {
                return Err(EngineError("kv truncate ahead of current position".into()));
            }
            self.eng.restore_recurrent(&rec);
            self.restore_mtp(None);
            if let Some(d) = &mut self.dspark {
                d.sync(n_pos);
            }
            if let Some(d) = &mut self.dflash2 {
                d.sync(n_pos);
            }
            if let Some(d) = &mut self.nanbeige_spec {
                d.sync(n_pos);
            }
            return Ok(());
        }
        match (
            b1[0],
            self.mtp.is_some(),
            self.dspark.is_some(),
            self.dflash2.is_some(),
        ) {
            (SNAP_NO_MTP, false, false, false) => {
                self.eng.restore_recurrent(&rec);
                self.restore_mtp(None);
                if let Some(d) = &mut self.nanbeige_spec {
                    d.reset();
                }
                Ok(())
            }
            (SNAP_MTP_V2, true, false, false) => {
                let mtp = MtpState::read(r, self.eng.plan.desc.n_embd, n_pos).map_err(e)?;
                self.eng.restore_recurrent(&rec);
                self.restore_mtp(Some(&mtp));
                Ok(())
            }
            (SNAP_DSPARK_V1, false, true, false) => {
                let ds = DsparkSnapshot::read(r, n_pos).map_err(e)?;
                self.eng.restore_recurrent(&rec);
                if let Some(d) = &mut self.dspark {
                    d.restore_snapshot(&ds);
                }
                Ok(())
            }
            (SNAP_DFLASH2_V1, false, false, true) => {
                let ds = DsparkSnapshot::read(r, n_pos).map_err(e)?;
                self.eng.restore_recurrent(&rec);
                if let Some(d) = &mut self.dflash2 {
                    d.restore_snapshot(&ds);
                }
                Ok(())
            }
            _ => Err(EngineError(
                "load snapshot: speculative state does not match this engine".into(),
            )),
        }
    }
    fn arith_id(&self) -> String {
        // every env knob that selects an arithmetic path (attention, prefill tiling / grouping,
        // fused kernels, padding): a superset of the effective mode, so a cache made under one
        // path is never read under another (lossless knobs only cost hits)
        // plus the kernel path (target, CPU features, libm): P2 review
        // v0.1.3 (lane A x B): plus the prefill attention path the engine actually takes
        // (`OXE_PF_ATTN=auto` picks fa2 by itself above 131072): appended only for fa2, so a
        // tiled engine keeps its v0.1.2 identity and a state made under one path is never resumed
        // under the other
        // APPEND-PREFILL: fa2x is another numerics class (and its fold / chunk too)
        // PREFILL-POLICY: keyed on the RESOLVED path (auto included), plus the cutoff when it is
        // not PFA_MIN_KV (`.k<cut>`): tiled and fa2 / fa2x at PFA_MIN_KV keep their identities
        let path = self.eng.pf_attn_path();
        let k = match path.cut_opt() {
            Some(c) if c != model::engine::pfattn::PFA_MIN_KV => format!(".k{c}"),
            _ => String::new(),
        };
        // v0.1.4 PFG: its own class, keyed on every parameter (tb and mk only change which unit a
        // column is in / the instruction form, not its arithmetic, but they are cheap to key on)
        let pf = match (self.eng.pf_attn_fa2x(), self.eng.pf_attn_pfg()) {
            (_, Some(gp)) => format!(" pf_attn=pfg.{}{k}", gp.tag()),
            (Some(xp), None) => format!(" pf_attn=fa2x.f{}.c{}{k}", xp.fold, xp.ch),
            (None, None) if path.fa2() => format!(" pf_attn=fa2{k}"),
            (None, None) => String::new(),
        };
        format!(
            "{} {}{pf}",
            crate::state_store::arith_env(),
            crate::state_store::kernel_path()
        )
    }
    fn save_state(&mut self, w: &mut dyn std::io::Write) -> Result<()> {
        let e = |e: std::io::Error| EngineError(format!("save state: {e}"));
        self.eng.write_state(w).map_err(e)?;
        if let Some(d) = &self.mtp {
            let (q, toks, h, hl) = d.export_state();
            w.write_all(&(q as u64).to_le_bytes()).map_err(e)?;
            w.write_all(&(toks.len() as u64).to_le_bytes()).map_err(e)?;
            crate::state_store::write_le_words(w, &toks, u32::to_le_bytes).map_err(e)?;
            for values in [&h, &hl] {
                crate::state_store::write_le_words(w, values, f32::to_le_bytes).map_err(e)?;
            }
        }
        if let Some(d) = &mut self.dspark {
            d.flush_pending(&self.pool);
            d.save_kv(w).map_err(e)?;
        }
        if let Some(d) = &mut self.dflash2 {
            d.flush_pending(&self.pool);
            d.save_kv(w).map_err(e)?;
        }
        Ok(())
    }
    fn load_state(&mut self, r: &mut dyn std::io::Read, n_pos: usize) -> Result<()> {
        self.ensure_kv(n_pos)?;

        let e = |e: std::io::Error| EngineError(format!("load state: {e}"));
        self.ws_last_step = None;
        if self.sam_scope.is_some() {
            self.sam_scope_new_turn = true;
        }
        self.eng.read_state(r, n_pos).map_err(e)?;
        if let Some(d) = &mut self.mtp {
            let mut u = [0u8; 8];
            r.read_exact(&mut u).map_err(e)?;
            let q = u64::from_le_bytes(u) as usize;
            r.read_exact(&mut u).map_err(e)?;
            let n = u64::from_le_bytes(u) as usize;
            if n > n_pos {
                return Err(EngineError("load state: bad MTP header".into()));
            }
            let ne = self.eng.plan.desc.n_embd;
            let mut b = vec![0u8; n * 4 + (n + 1) * ne * 4];
            r.read_exact(&mut b).map_err(e)?;
            let toks = b[..n * 4]
                .chunks(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let f: Vec<f32> = b[n * 4..]
                .chunks(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let (h, hl) = f.split_at(n * ne);
            d.import_state(&self.eng, q, toks, h.to_vec(), hl)
                .map_err(EngineError)?;
        }
        if let Some(d) = &mut self.dspark {
            d.load_kv(r, n_pos).map_err(e)?;
        }
        if let Some(d) = &mut self.dflash2 {
            d.load_kv(r, n_pos).map_err(e)?;
        }
        Ok(())
    }
    fn recycle_logits(&mut self, row: Vec<f32>) {
        self.logit_pool.recycle(row)
    }
    fn decode_sampled_tree(
        &mut self,
        token: u32,
        retain_logits: bool,
        choose: &mut dyn FnMut(usize, &[f32], Option<u32>) -> u32,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        self.ensure_verify()?;
        let Some(d) = &mut self.dspark else {
            // Native MTP, DFlash2 and workspace SAM expose a committed linear
            // path. Only visit its accepted prefix and the first bonus row.
            let Some((drafts, mut rows)) = self.decode_spec(token)? else {
                return Ok(None);
            };
            let mut out = Vec::with_capacity(rows.len());
            for (i, row) in rows.iter_mut().enumerate() {
                let point = drafts.get(i).copied();
                let chosen = choose(i, row, point);
                out.push(chosen);
                if !retain_logits {
                    *row = Vec::new();
                }
                if Some(chosen) != point {
                    break;
                }
            }
            if out.len() < rows.len() {
                self.spec_rewind(out.len())?;
                rows.truncate(out.len());
            }
            return Ok(Some((out, rows)));
        };
        if token as usize >= self.n_vocab {
            return Err(EngineError(format!("token {token} out of vocab")));
        }
        let pending = d
            .model
            .kv_len()
            .saturating_sub(d.model.materialized_kv_len());
        if pending > 8 {
            d.flush_pending(team_for(&self.prefill_pool, &self.pool, pending));
        }
        let mut out = Vec::new();
        if !d.try_sampled_tree(&self.eng, &self.pool, token, &mut out, choose) {
            return Ok(None);
        }
        self.ws_last_step = None;
        #[cfg(test)]
        {
            self.sampled_tree_steps += 1;
        }
        let rows = if retain_logits {
            d.last_path()
                .iter()
                .map(|&lane| self.logit_pool.copy(self.eng.logits_lane(lane)))
                .collect()
        } else {
            vec![Vec::new(); out.len()]
        };
        self.observe_sam_scope(&[token]);
        self.observe_sam_scope(&out[..out.len() - 1]);
        Ok(Some((out, rows)))
    }

    fn decode_spec(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        self.project_spec(token, false, |row, _| row.to_vec())
    }
    fn decode_spec_top1(
        &mut self,
        token: u32,
    ) -> Result<Option<(Vec<u32>, Vec<crate::engine::Top1>)>> {
        self.project_spec(token, true, |row, token| crate::engine::Top1 {
            token,
            score: row[token as usize],
        })
    }
    fn decode_top1(&mut self, token: u32) -> Result<crate::engine::Top1> {
        let next = self.decode_argmax(token)?;
        let (token, score) = self.eng.gather_argmax_val(0);
        if token != next {
            return Err(EngineError("target winner and logit disagree".into()));
        }
        Ok(crate::engine::Top1 { token, score })
    }
    fn decode_argmax(&mut self, token: u32) -> Result<u32> {
        if token as usize >= self.n_vocab {
            return Err(EngineError(format!("token {token} out of vocab")));
        }
        if self.eng.pos() + 1 > self.eng.n_ctx {
            return Err(EngineError("context full".into()));
        }
        self.ensure_kv(self.eng.pos() + 1)?;
        let _head = self.eng.argmax_head_scope();
        self.ws_last_step = None;
        // the head's argmax (model::Engine::step): first maximum in row order, the same
        // values the logits row holds, so it equals sampling::argmax of that row
        let next = if let Some(d) = &mut self.dspark {
            let mut out = Vec::with_capacity(1);
            d.step_plain(&self.eng, &self.pool, token, &mut out);
            out[0]
        } else if let Some(d) = &mut self.dflash2 {
            let mut out = Vec::with_capacity(1);
            d.step_plain(&self.eng, &self.pool, token, &mut out);
            out[0]
        } else if let Some(d) = &mut self.nanbeige_spec {
            d.step_plain(&self.eng, &self.pool, token)
        } else {
            match &mut self.mtp {
                Some(d) => {
                    let mut out = Vec::with_capacity(1);
                    d.step_plain(&self.eng, &self.pool, token, &mut out);
                    out[0]
                }
                None => self.eng.step(&self.pool, token),
            }
        };
        if let Some(a) = &mut self.advisory {
            a.commit(&self.eng, token);
        }
        self.observe_sam_scope(&[token]);
        Ok(next)
    }
    fn triple_capable(&self) -> bool {
        self.eng.verify_lanes() >= 16 && self.linear_capable()
    }
    fn linear_capable(&self) -> bool {
        self.eng.verify_lanes() >= 5
            && (self.dspark.as_ref().is_some_and(|d| d.sam_enabled)
                || self.dflash2.as_ref().is_some_and(|d| d.sam_enabled))
    }
    fn decode_linear(
        &mut self,
        block: &[u32],
        retain: bool,
    ) -> Result<Option<crate::engine::VerifiedBlock>> {
        if !(2..=25).contains(&block.len())
            || !self.linear_capable()
            || block.iter().any(|&t| t as usize >= self.n_vocab)
        {
            return Ok(None);
        }
        self.ensure_verify()?;
        let mut out = Vec::new();
        let block = &block[..block.len().min(self.eng.verify_lanes()).min(16)];
        if !self.try_ws_sam_step(block[0], &mut out, false, Some(block), &mut None) {
            return Ok(None);
        }
        let g = out.clone();
        out.pop();
        let rows = if retain {
            (0..g.len())
                .map(|i| self.logit_pool.copy(self.eng.logits_lane(i)))
                .collect()
        } else {
            Vec::new()
        };
        Ok(Some(crate::engine::VerifiedBlock {
            extra: out,
            winners: g,
            rows,
        }))
    }
    fn decode_spec_argmax(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        if let Some(g) = self.try_triforce(token, true)? {
            return Ok(Some((g[..g.len() - 1].to_vec(), g)));
        }
        if self.mtp.is_none()
            && self.dspark.is_none()
            && self.dflash2.is_none()
            && self.nanbeige_spec.is_none()
        {
            #[cfg(feature = "npu-device")]
            if self.mtp_max_depth > 0
                && (token as usize) < self.n_vocab
                && self.eng.pos() < self.eng.n_ctx
            {
                self.ensure_verify()?;
                self.enter_draft();
                let _head = self.eng.argmax_head_scope();
                let pos = self.eng.pos();
                if let Some(g) = self.eng.cpm5_greedy(&self.pool, token) {
                    self.ws_last_step = Some((pos, g.len()));
                    let accepted = g[..g.len() - 1].to_vec();
                    self.observe_sam_scope(&[token]);
                    self.observe_sam_scope(&accepted);
                    return Ok(Some((accepted, g)));
                }
            }
            return Ok(None);
        }
        if token as usize >= self.n_vocab {
            return Err(EngineError(format!("token {token} out of vocab")));
        }
        if self.eng.pos() + 1 > self.eng.n_ctx {
            return Err(EngineError("context full".into()));
        }
        self.ensure_verify()?;
        let _head = self.eng.argmax_head_scope();
        let mut out = Vec::new();
        let mut deferred = None;
        if self.try_ws_sam_step(token, &mut out, true, None, &mut deferred) {
            let g = out.clone();
            out.pop(); // the bonus token is not in the state yet
            return Ok(Some((out, g)));
        }
        self.ws_last_step = None;
        let workspace_hints = |sam: &model::dflash::SuffixAutomaton, enabled: bool, tree: bool| {
            let Some(scope) = self.sam_scope.as_ref().filter(|_| enabled) else {
                return Vec::new();
            };
            let mut buf = [0; crate::workspace_sam::SAM_QUERY_WINDOW];
            let len = build_workspace_sam_tail(sam.tokens(), token, &mut buf);
            let depth = self.eng.verify_lanes().saturating_sub(1);
            if tree && self.eng.plan.desc.n_recurrent() == 0 {
                scope.fusion_hints(&self.lexicon, &buf[..len], depth)
            } else {
                scope.query_tree_branches(&buf[..len], 4, 2, depth)
            }
        };
        if let Some(d) = &mut self.dspark {
            let pending = d
                .model
                .kv_len()
                .saturating_sub(d.model.materialized_kv_len());
            if pending > 8 && !d.defer_greedy_projection(&self.eng) {
                let team = team_for(&self.prefill_pool, &self.pool, pending);
                d.flush_pending(team);
            }
            let ws_branches = workspace_hints(
                &d.sam,
                d.sam_enabled,
                d.tree_enabled && d.spec_tree.enabled(d.horizon),
            );
            let hint_refs: Vec<(usize, &[u32])> = ws_branches
                .iter()
                .map(|(ml, v)| (*ml, v.as_slice()))
                .collect();
            d.episodic.clear_rejected_edges();
            d.step_with_workspace(
                &self.eng,
                &self.pool,
                verify_pool(&self.prefill_pool),
                token,
                &hint_refs,
                deferred.map(|(src, len)| (src, len, self.ws_sam_draft_buf.as_slice())),
                &mut out,
            );
            if d.horizon {
                if let Some(scope) = &self.sam_scope {
                    scope.reject_edges(d.episodic.rejected_edges());
                }
            }
        } else if let Some(d) = &mut self.dflash2 {
            let pending = d
                .model
                .kv_len()
                .saturating_sub(d.model.materialized_kv_len());
            if pending > 8 {
                let team = team_for(&self.prefill_pool, &self.pool, pending);
                d.flush_pending(team);
            }
            let ws_branches = workspace_hints(
                &d.sam,
                d.sam_enabled,
                d.tree_enabled && d.spec_tree.enabled(d.horizon),
            );
            let hint_refs: Vec<(usize, &[u32])> = ws_branches
                .iter()
                .map(|(ml, v)| (*ml, v.as_slice()))
                .collect();
            d.episodic.clear_rejected_edges();
            // Both relaxed aliases stop at the first control row. Only an
            // unbroken linear path can use the last vacant verification lane.
            let short_misses = self
                .short_draft_start
                .filter(|_| self.copy_rows > 0 && self.eng.pos() < 256)
                .map(|(offered, accepted, _)| {
                    d.stats
                        .drafted
                        .saturating_sub(offered)
                        .saturating_sub(d.stats.accepted.saturating_sub(accepted))
                });
            d.step_with_short_turbo(
                &self.eng,
                &self.pool,
                verify_pool(&self.prefill_pool),
                token,
                &hint_refs,
                &mut out,
                short_misses,
            );
            if d.horizon {
                if let Some(scope) = &self.sam_scope {
                    scope.reject_edges(d.episodic.rejected_edges());
                }
            }
        } else if let Some(d) = &mut self.nanbeige_spec {
            d.step_with_verify_pool(
                &self.eng,
                &self.pool,
                verify_pool(&self.prefill_pool),
                token,
                &mut out,
            );
        } else if let Some(d) = &mut self.mtp {
            d.step(&self.eng, &self.pool, token, &mut out);
        }
        // out[i] = argmax of committed row i (accepted drafts equal the argmax of the row
        // before them; the last is the bonus token)
        let g = out.clone();
        out.pop(); // the bonus token is not in the state yet
        self.observe_sam_scope(&[token]);
        self.observe_sam_scope(&out);
        Ok(Some((out, g)))
    }
    fn spec_rewind(&mut self, keep: usize) -> Result<()> {
        self.copy_end = None;
        if self.sam_scope.is_some() {
            self.sam_scope_new_turn = true;
        }
        if let Some((p0, n)) = self.ws_last_step {
            assert!(keep >= 1 && keep <= n);
            if keep < n {
                self.eng.commit(keep);
                if let Some(d) = &mut self.dspark {
                    d.sync(p0 + keep);
                } else if let Some(d) = &mut self.dflash2 {
                    d.sync(p0 + keep);
                } else if let Some(d) = &mut self.nanbeige_spec {
                    d.sync(p0 + keep);
                }
                self.ws_last_step = Some((p0, keep));
            }
            return Ok(());
        }
        if let Some(d) = &mut self.dspark {
            d.rewind(&self.eng, keep);
        } else if let Some(d) = &mut self.dflash2 {
            d.rewind(&self.eng, keep);
        } else if let Some(d) = &mut self.nanbeige_spec {
            d.rewind(&self.eng, keep);
        } else if let Some(d) = &mut self.mtp {
            d.rewind(&self.eng, keep);
        }
        Ok(())
    }
    fn adaptive_min_width(&self) -> usize {
        // A smaller probe never drafts, so the controller cannot learn.
        if self.triforce_depth != 0
            && self.mtp_max_depth >= 4
            && self.dspark.is_none()
            && self.dflash2.is_none()
            && self.nanbeige_spec.is_none()
            && self.mtp.is_none()
        {
            4
        } else {
            1
        }
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn strict_chain(
        &mut self,
        token: u32,
        ticks: usize,
        stops: &[u32],
    ) -> Result<Option<crate::engine::VerifiedBlock>> {
        if !self.metal_chain || ticks < 2 {
            return Ok(None);
        }
        let base = self.eng.pos();
        let ticks = ticks.min(8).min(self.eng.n_ctx.saturating_sub(base));
        if ticks < 2 {
            return Ok(None);
        }
        self.ensure_kv(base + ticks)?;
        let Some(winners) = self
            .eng
            .mini_chain(token, ticks, stops)
            .map_err(EngineError)?
        else {
            return Ok(None);
        };
        let extra = winners[..winners.len() - 1].to_vec();
        self.ws_last_step = Some((base, winners.len()));
        self.observe_sam_scope(&[token]);
        self.observe_sam_scope(&extra);
        Ok(Some(crate::engine::VerifiedBlock {
            extra,
            winners,
            rows: vec![],
        }))
    }
    fn spec_budget(&self, _predict: i64, _decoded: usize) -> usize {
        let Some((offered, accepted, copies)) = self.short_draft_start else {
            return usize::MAX;
        };
        if self.eng.pos() >= 256 || self.neural_copy_rounds() != Some(copies) {
            return usize::MAX;
        }
        let (n, a) = self.spec_counters();
        // Before a copy, keep the six-row strict neural probe. Relaxed
        // requests can use the full block with the control-row cutoff.
        let turbo = self.turbo_copy.is_some() && !sched::is_snapdragon();
        let budget =
            short_draft_budget(n.saturating_sub(offered), a.saturating_sub(accepted), turbo);
        if self.copy_rows > 0 {
            budget
        } else {
            budget.min(5)
        }
    }
    fn spec_max_depth(&self) -> usize {
        if self.metal_chain {
            7
        } else {
            self.mtp_max_depth
        }
    }
    fn spec_fallback(&self) -> Option<String> {
        self.spec_fallback.clone()
    }
    fn spec_set_depth(&mut self, depth: usize) {
        if self.triforce_depth != 0 {
            self.triforce_depth = depth.clamp(1, self.mtp_max_depth.clamp(1, 6));
        }
        #[cfg(feature = "npu-device")]
        {
            self.handoff.depth = depth;
            self.eng.set_cpm5_depth(depth);
        }
        if let Some(d) = &mut self.dspark {
            d.depth = depth.clamp(1, self.mtp_max_depth.max(1));
        } else if let Some(d) = &mut self.dflash2 {
            d.depth = depth.clamp(1, self.mtp_max_depth.max(1));
        } else if let Some(d) = &mut self.nanbeige_spec {
            d.depth = depth.clamp(1, self.mtp_max_depth.max(1));
        } else if let Some(d) = &mut self.mtp {
            d.depth = depth.clamp(1, self.mtp_max_depth.max(1));
        }
    }
    fn neural_copy_rounds(&self) -> Option<u64> {
        self.dspark
            .as_ref()
            .map(|d| d.stats.sam_steps)
            .or_else(|| self.dflash2.as_ref().map(|d| d.stats.sam_steps))
    }
    fn spec_marginal_ms(&self, depth: usize) -> f64 {
        self.eng.hydra_slope_us().unwrap_or_default() * depth as f64 / 1000.
    }
    fn spec_times(&self) -> (f64, f64) {
        if let Some(d) = &self.dspark {
            return (d.stats.draft_s, d.stats.verify_s);
        }
        if let Some(d) = &self.dflash2 {
            return (d.stats.draft_s, d.stats.verify_s);
        }
        self.mtp
            .as_ref()
            .map_or((0., 0.), |d| (d.stats.draft_s, d.stats.verify_s))
    }
    fn spec_counters(&self) -> (u64, u64) {
        if let Some(d) = &self.dspark {
            return (d.stats.drafted, d.stats.accepted);
        }
        if let Some(d) = &self.dflash2 {
            return (d.stats.drafted, d.stats.accepted);
        }
        if let Some(d) = &self.nanbeige_spec {
            return (d.stats.drafted, d.stats.accepted);
        }
        self.mtp
            .as_ref()
            .map(|d| (d.stats.drafted, d.stats.accepted))
            .unwrap_or(self.quest_counters)
    }
}

/// Linux Contiguous Memory Allocator (CMA) totals parsed from `/proc/meminfo` (in KiB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CmaMemInfo {
    pub total_kb: u64,
    pub free_kb: u64,
}

/// Below 64 MiB (65536 KiB) of free CMA, Hexagon FastRPC weight/scratch slabs cannot map.
pub const CMA_LOW_THRESHOLD_KB: u64 = 65_536;

/// Parse `CmaTotal` and `CmaFree` (in KiB) from `/proc/meminfo`-formatted text.
pub fn parse_cma_meminfo(meminfo: &str) -> Option<CmaMemInfo> {
    let mut total_kb = None;
    let mut free_kb = None;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("CmaTotal:") {
            total_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        } else if let Some(rest) = line.strip_prefix("CmaFree:") {
            free_kb = rest.split_whitespace().next().and_then(|v| v.parse().ok());
        }
        if total_kb.is_some() && free_kb.is_some() {
            break;
        }
    }
    match (total_kb, free_kb) {
        (Some(total_kb), Some(free_kb)) => Some(CmaMemInfo { total_kb, free_kb }),
        _ => None,
    }
}

/// Read live `CmaTotal` / `CmaFree` from `/proc/meminfo` (returns `None` on non-Linux or if absent).
#[cfg(target_os = "macos")]
pub fn read_proc_cma_meminfo() -> Option<CmaMemInfo> {
    None
}
#[cfg(target_os = "linux")]
pub fn read_proc_cma_meminfo() -> Option<CmaMemInfo> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_cma_meminfo(&text)
}

/// Process-owned descriptors after shutdown, including any other accelerators.
/// Duplicate descriptors count separately. Missing telemetry must not read as zero.
#[cfg(all(feature = "npu-prefill", target_os = "linux"))]
fn dma_fd_bytes() -> Option<u64> {
    let mut bytes = 0u64;
    for fd in std::fs::read_dir("/proc/self/fdinfo").ok()? {
        let info = std::fs::read_to_string(fd.ok()?.path()).ok()?;
        if info.lines().any(|line| line.starts_with("exp_name:")) {
            let size = info.lines().find_map(|line| line.strip_prefix("size:"))?;
            bytes = bytes.checked_add(size.trim().parse::<u64>().ok()?)?;
        }
    }
    Some(bytes)
}

fn launch_backing(
    backing: model::weights::Backing,
    automatic: bool,
    reclaimable: bool,
) -> model::weights::Backing {
    if automatic && reclaimable {
        model::weights::Backing::File
    } else {
        backing
    }
}

#[cfg(any(feature = "npu-device", all(test, feature = "npu-prefill")))]
fn multi_pd_prefill(
    desc: &model::desc::ModelDesc,
    mode: oxn::wfmt::W4a8MoeMode,
    triple_moe: bool,
) -> bool {
    model::npu_prefill::native_multi_pd_eligible(desc)
        || (desc.arch == "minicpm5_moe" && (mode != oxn::wfmt::W4a8MoeMode::Off || triple_moe))
}

#[cfg(any(feature = "npu-device", all(test, feature = "npu-prefill")))]
fn reserves_fastrpc(prefill: Option<&str>) -> bool {
    prefill.is_some_and(|mode| {
        let backend = mode.split(':').next().unwrap_or_default().trim();
        backend.eq_ignore_ascii_case("auto") || backend.eq_ignore_ascii_case("device")
    })
}

/// Parse an `OXE_NPU_STRICT`-style boolean value (`1|true|yes|on` -> `true`).
pub fn parse_npu_strict_val(val: Option<&str>) -> bool {
    matches!(
        val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// When `OXE_NPU_STRICT=1` is set, NPU prefill init or layout restoration failures return errors instead of falling
/// back to CPU prefill (intended for CI/benchmarks that demand hard fail on NPU init errors).
pub fn npu_strict_enabled() -> bool {
    parse_npu_strict_val(std::env::var("OXE_NPU_STRICT").ok().as_deref())
}

/// Format an actionable stderr warning when Hexagon NPU prefill initialization fails and
/// `oxe-server` falls back cleanly to CPU prefill.
pub fn format_npu_fallback_warning(mode: &str, err: &str, cma: Option<CmaMemInfo>) -> String {
    match cma {
        Some(cma) if cma.free_kb < CMA_LOW_THRESHOLD_KB => format!(
            "oxe-server: WARNING: Hexagon NPU prefill unavailable (mode={mode}, CmaFree={} kB / {} kB): \
             falling back to CPU prefill; add cma=512M to your Linux kernel cmdline and reboot to restore \
             Hexagon HMX acceleration (cause: {err}; set OXE_NPU_STRICT=1 to fail instead)",
            cma.free_kb, cma.total_kb
        ),
        Some(cma) => format!(
            "oxe-server: WARNING: Hexagon NPU prefill unavailable (mode={mode}, CmaFree={} kB / {} kB): \
             falling back to CPU prefill (cause: {err}; set OXE_NPU_STRICT=1 to fail instead)",
            cma.free_kb, cma.total_kb
        ),
        None => format!(
            "oxe-server: WARNING: Hexagon NPU prefill unavailable (mode={mode}): \
             falling back to CPU prefill (cause: {err}; set OXE_NPU_STRICT=1 to fail instead)"
        ),
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn sampled_native_mtp_rewinds_to_the_first_accepted_draft() {
    use crate::sampling::{argmax, Sampler, SamplingParams};
    let dir = std::env::temp_dir().join(format!("oxe-sampled-mtp-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("cache")).unwrap();
    let path = dir.join("mini.gguf");
    model::testkit::mini_model_ext(&path, true);
    let open = || {
        OxeEngine::open_cache(&path, None, &[0], None, 8, 256, 3, Some(dir.join("cache"))).unwrap()
    };
    let (mut plain, mut spec) = (open(), open());
    let prompt = [1, 7, 13, 19, 23, 31, 41, 11];
    plain.prefill(&prompt).unwrap();
    spec.prefill(&prompt).unwrap();
    let anchor = 42;
    let root = plain.decode(anchor).unwrap().to_vec();
    let first = argmax(&root);
    let child = plain.decode(first).unwrap().to_vec();
    let second = argmax(&child);
    let third = argmax(plain.decode(second).unwrap());
    let mut drafts = [first, second, third].into_iter();
    spec.mtp.as_mut().unwrap().draft_override = Some(Box::new(move |_, _| drafts.next().unwrap()));
    let mut sampler = Sampler::new(SamplingParams {
        temperature: 0.6,
        top_k: 1,
        seed: 17,
        ..Default::default()
    });
    let replacement = (second + 1) % 64;
    let (out, rows) = spec
        .decode_sampled_tree(anchor, true, &mut |i, row, draft| {
            // Make the second point impossible after the first has been accepted.
            if i == 1 {
                sampler.p.logit_bias.push((replacement, 100.));
            }
            sampler.tree_draw(row, draft)
        })
        .unwrap()
        .unwrap();
    assert_eq!(out, [first, replacement]);
    assert_eq!(rows, [root, child]);
    assert_eq!(spec.n_past(), prompt.len() + 2);
    plain.reset();
    plain.prefill(&prompt).unwrap();
    for t in [anchor, first] {
        plain.decode(t).unwrap();
    }
    // write_state includes the draft layer. Serial and speculative steps
    // leave different numbers of pending MTP pairs, so materialize both
    // prefixes before comparing every byte of target and draft state.
    let state = |e: &OxeEngine| {
        let (q, pending, hidden, prev) = e.mtp.as_ref().unwrap().export_state();
        assert_eq!(q + pending.len(), e.n_past());
        if !pending.is_empty() {
            let rows: Vec<_> = hidden.chunks_exact(prev.len()).collect();
            e.eng.mtp_seed(&e.pool, &pending, q, &rows);
        }
        let mut buf = Vec::new();
        e.eng.write_state(&mut buf).unwrap();
        (buf, prev)
    };
    assert!(state(&spec) == state(&plain));
    assert_eq!(
        spec.decode(replacement).unwrap(),
        plain.decode(replacement).unwrap()
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
#[cfg_attr(
    not(target_arch = "aarch64"),
    ignore = "requires ARM attention kernels"
)]
fn scratch_admission_tracks_writes() {
    use model::engine::{ctx_mem_with, PfAttn};

    let ctx = crate::cow_pool::LONG_CTX;
    let dir = std::env::temp_dir().join(format!("oxe-scratch-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("cache")).unwrap();
    let path = dir.join("mini.gguf");
    model::testkit::mini_model_ctx(&path, false, ctx as u32);
    let mut server =
        OxeEngine::open_cache(&path, None, &[0], None, 64, ctx, 0, Some(dir.join("cache")))
            .unwrap();
    let core = &mut server.eng;
    core.set_pf_attn(PfAttn::Tiled);
    core.set_attn_legacy(false);
    core.set_attn_fused(false);
    core.set_attn_tiled_min_kv(0);
    core.set_kv8_fused(true);
    let total = core.ctx_mem().decode_scratch;
    assert_eq!(core.touched_decode_scratch_bytes(), 0);
    assert_eq!(core.retained_pf_scratch_bytes(), 0);
    core.prefill(&server.pool, &[7; 256], 32).unwrap();
    assert_eq!(core.touched_decode_scratch_bytes(), 0);
    let short = ctx_mem_with(&core.plan.desc, 256, core.kv_type(), 1, 1, 1, PfAttn::Tiled)
        .prefill_per_thread;
    assert_eq!(core.retained_pf_scratch_bytes(), short);
    let outstanding = server.prefill_scratch_bytes() - short;
    assert!(outstanding > 0);
    assert_eq!(
        server.additional_scratch_bytes(1),
        outstanding + total + server.per_lane_scratch_bytes(1)
    );

    server.eng.reset();
    for _ in 0..10 {
        server.eng.step(&server.pool, 7);
    }
    let touched = server.eng.touched_decode_scratch_bytes();
    assert!(touched > 0 && touched < total / 100);
    assert_eq!(
        server.additional_scratch_bytes(1),
        outstanding + total - touched + server.per_lane_scratch_bytes(1)
    );

    // Restoring a long prefix writes KV alone. Only the last step writes
    // the full attention columns of this single-lane engine.
    server
        .eng
        .read_state(&mut std::io::repeat(0), ctx - 1)
        .unwrap();
    assert_eq!(server.eng.touched_decode_scratch_bytes(), touched);
    server.eng.step(&server.pool, 7);
    server.eng.reset();
    assert_eq!(server.eng.touched_decode_scratch_bytes(), total);
    assert_eq!(server.eng.retained_pf_scratch_bytes(), short);

    // A short append at the context limit writes the full prefill extent.
    server
        .eng
        .read_state(&mut std::io::repeat(0), ctx - 32)
        .unwrap();
    assert_eq!(server.eng.retained_pf_scratch_bytes(), short);
    server.eng.prefill(&server.pool, &[7; 32], 32).unwrap();
    assert_eq!(
        server.eng.retained_pf_scratch_bytes(),
        server.prefill_scratch_bytes()
    );
    assert_eq!(
        server.additional_scratch_bytes(1),
        server.per_lane_scratch_bytes(1)
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(all(test, target_arch = "aarch64"))]
#[test]
fn adaptive_quest_without_sidecar() {
    // Isolate process-wide engine configuration from concurrent tests.
    if std::env::var("OXE_TRIFORCE_QUEST").as_deref() != Ok("1") {
        assert!(std::process::Command::new(std::env::current_exe().unwrap())
            .arg("adaptive_quest_without_sidecar")
            .env("OXE_TRIFORCE_QUEST", "1")
            .env("OXE_KV_TYPE", "f16")
            .status()
            .unwrap()
            .success());
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("target.gguf");
    model::testkit::mini_minicpm5_context(&target, 64, 8448);
    let mut spec = OxeEngine::open_cache(
        &target,
        None,
        &[0, 1, 2, 3],
        None,
        256,
        8448,
        0,
        Some(dir.path().join("cache")),
    )
    .unwrap();
    let prompt: Vec<_> = (0..8192).map(|i| i % 60 + 1).collect();
    let mut token = crate::sampling::argmax(spec.prefill(&prompt).unwrap());
    for mode in ["on", "auto"] {
        let controller = crate::adaptive_drafter::Controller::new(mode, spec.adaptive_min_width());
        let depth = controller.cap(spec.spec_max_depth());
        assert_eq!(depth, 4);
        spec.spec_set_depth(depth);
        let (drafted, accepted) = spec.spec_counters();
        let (_, winners) = spec.decode_spec_argmax(token).unwrap().unwrap();
        assert_eq!(
            spec.spec_counters(),
            (drafted + 4, accepted + winners.len() as u64 - 1)
        );
        token = *winners.last().unwrap();
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
#[test]
fn triforce_dspark_rewind_matches_plain() {
    let dir = tempfile::tempdir().unwrap();
    let target = dir.path().join("target.gguf");
    let sidecar = dir.path().join("draft.gguf");
    model::testkit::mini_minicpm5_context(&target, 64, 8448);
    model::testkit::mini_dspark_context(&sidecar, 8448);
    let open = |head: Option<&Path>, depth| {
        OxeEngine::open_cache(
            &target,
            head,
            &[0, 1, 2, 3],
            None,
            256,
            8448,
            depth,
            Some(dir.path().join("cache")),
        )
        .unwrap()
    };
    let mut plain = open(None, 0);
    let mut spec = open(Some(&sidecar), 6);
    spec.triforce_depth = 6;
    let prompt: Vec<_> = (0..8192).map(|i| i % 60 + 1).collect();
    let token = crate::sampling::argmax(plain.prefill(&prompt).unwrap());
    assert_eq!(
        token,
        crate::sampling::argmax(spec.prefill(&prompt).unwrap())
    );
    let (_, winners) = spec.decode_spec_argmax(token).unwrap().unwrap();
    assert_eq!(spec.ws_last_step, Some((8192, winners.len())));
    let next = plain.decode_argmax(token).unwrap();
    assert_eq!(next, winners[0]);
    spec.spec_rewind(1).unwrap();
    assert_eq!(spec.dspark_kv_lens().unwrap().1, 8193);
    let (_, rows) = spec.decode_spec(next).unwrap().unwrap();
    let mut input = next;
    for row in rows {
        let reference = plain.decode(input).unwrap();
        assert!(reference
            .iter()
            .zip(&row)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        input = crate::sampling::argmax(&row);
    }
    assert_eq!(spec.n_past(), plain.n_past());
    assert_eq!(spec.dspark_kv_lens().unwrap().1, plain.n_past());
}

#[cfg(test)]
mod npu_fallback_tests {
    use super::*;

    #[test]
    fn parses_proc_meminfo_cma_exhausted_and_healthy() {
        let exhausted = "\
MemTotal:       31457280 kB
MemFree:        12345678 kB
CmaTotal:         131072 kB
CmaFree:               0 kB
HugePages_Total:       0
";
        assert_eq!(
            parse_cma_meminfo(exhausted),
            Some(CmaMemInfo {
                total_kb: 131_072,
                free_kb: 0,
            })
        );

        let healthy = "CmaTotal:         524288 kB\nCmaFree:          458752 kB\n";
        assert_eq!(
            parse_cma_meminfo(healthy),
            Some(CmaMemInfo {
                total_kb: 524_288,
                free_kb: 458_752,
            })
        );

        assert_eq!(parse_cma_meminfo("MemTotal: 1024 kB\n"), None);
        assert_eq!(parse_cma_meminfo("CmaTotal: 131072 kB\n"), None);
        assert_eq!(parse_cma_meminfo("CmaTotal: bad kB\nCmaFree: 0 kB\n"), None);
    }

    #[test]
    fn parses_oxe_npu_strict_values() {
        assert!(!parse_npu_strict_val(None));
        assert!(!parse_npu_strict_val(Some("")));
        assert!(!parse_npu_strict_val(Some("0")));
        assert!(!parse_npu_strict_val(Some("false")));
        assert!(!parse_npu_strict_val(Some("off")));
        assert!(!parse_npu_strict_val(Some("no")));
        assert!(parse_npu_strict_val(Some("1")));
        assert!(parse_npu_strict_val(Some(" 1 ")));
        assert!(parse_npu_strict_val(Some("true")));
        assert!(parse_npu_strict_val(Some("TRUE")));
        assert!(parse_npu_strict_val(Some("yes")));
        assert!(parse_npu_strict_val(Some("on")));
    }

    #[test]
    fn formats_actionable_cma_fallback_warning() {
        let low = format_npu_fallback_warning(
            "device",
            "fastrpc_mmap: ENOMEM",
            Some(CmaMemInfo {
                total_kb: 131_072,
                free_kb: 0,
            }),
        );
        assert!(low.contains("CmaFree=0 kB / 131072 kB"));
        assert!(low.contains("falling back to CPU prefill"));
        assert!(low.contains("cma=512M"));
        assert!(low.contains("OXE_NPU_STRICT=1"));
        assert!(low.contains("fastrpc_mmap: ENOMEM"));

        let plenty = format_npu_fallback_warning(
            "device",
            "cdsp device busy",
            Some(CmaMemInfo {
                total_kb: 524_288,
                free_kb: 400_000,
            }),
        );
        assert!(plenty.contains("CmaFree=400000 kB / 524288 kB"));
        assert!(plenty.contains("falling back to CPU prefill"));
        assert!(!plenty.contains("cma=512M"));

        let no_cma = format_npu_fallback_warning("device", "no cdsp", None);
        assert!(no_cma.contains("falling back to CPU prefill"));
        assert!(no_cma.contains("no cdsp"));
    }

    #[test]
    fn horizon_workspace_continues_after_neural_disagreement() {
        use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};
        use model::dflash::{horizon, CandidateTree};

        let store = std::sync::Arc::new(WorkspaceSamStore::with_limits(true, 8, 4096));
        let scope = WorkspaceSamScope::new(WorkspaceSamKey::new(42, "fusion"), store.clone());
        let other = WorkspaceSamScope::new(WorkspaceSamKey::new(42, "other"), store);
        let tail = [10, 11, 12, 13, 14, 15];
        scope.observe_tokens(&[10, 11, 12, 13, 14, 15, 20, 30, 40, 50]);
        assert!(other.query_tree_branches(&tail, 4, 2, 15).is_empty());
        let branches = scope.query_tree_branches(&tail, 4, 2, 15);
        assert!(!branches.is_empty());
        let mut c = CandidateTree::root_only(15);
        c.push(0, 20, 0.95).unwrap();
        c.push(1, 99, 0.9).unwrap();
        c.push(2, 98, 0.8).unwrap();
        let mut sources = horizon::FusionSources::neural(&c);
        for (matched, chain) in branches {
            sources.workspace(&mut c, &[(matched, &chain)]);
        }
        let t = horizon::AdaptiveTreeBudget::default().select(&c, 16, &sources, |_, _| 1.);
        let graph = model::spec_tree::Tree::from_graph(
            &t.tokens[..t.len]
                .iter()
                .map(|&x| x as i32)
                .collect::<Vec<_>>(),
            &t.parents[..t.len],
        )
        .unwrap();
        for oracle in [&[20, 99, 98, 77][..], &[20, 30, 40, 50, 77]] {
            let path = graph.walk(|i, _| oracle[t.depth[i] as usize]);
            assert_eq!(path.output(), oracle);
        }
    }

    #[test]
    fn wide_fast_copy_uses_the_previous_turn_when_a_short_prompt_phrase_conflicts() {
        use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};
        let store = std::sync::Arc::new(WorkspaceSamStore::with_limits(true, 8, 4096));
        let scope = WorkspaceSamScope::new(WorkspaceSamKey::new(42, "copy"), store);
        let prior: Vec<u32> = (100..164).collect();
        scope.observe_tokens(&prior);
        let mut live = model::dflash::SuffixAutomaton::new();
        live.extend_slice(&[126, 127, 128, 129, 130, 131, 900, 901, 902, 903]);
        live.extend_slice(&prior[..31]);
        let mut out = Vec::new();
        assert!(live.try_draft(131, 6, 4, 31, &mut out));
        assert_eq!(out[0], 900);
        assert!(!wide_workspace_copy(live.tokens(), None, 131, 31, &mut out));
        assert!(wide_workspace_copy(
            live.tokens(),
            Some(&scope),
            131,
            31,
            &mut out
        ));
        assert_eq!(out, prior[32..63]);
    }

    #[test]
    fn dspark_workspace_tiny_requires_a_neural_round_and_long_copy_keeps_width() {
        use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};
        let store = std::sync::Arc::new(WorkspaceSamStore::with_limits(true, 8, 4096));
        let scope = WorkspaceSamScope::new(WorkspaceSamKey::new(42, "copy"), store);
        let prior: Vec<u32> = (100..180).collect();
        scope.observe_tokens(&prior);
        for (matched, neural) in [(3, false), (3, true), (5, true), (7, true), (32, false)] {
            let mut live = model::dflash::SuffixAutomaton::new();
            live.extend_slice(&prior[..matched - 1]);
            let mut out = Vec::new();
            let hit = try_workspace_sam_bypass_reanchored(
                &live,
                live.len(),
                6,
                4,
                neural,
                Some(&scope),
                &Default::default(),
                prior[matched - 1],
                31,
                &mut out,
            );
            if !neural && matched < 6 {
                assert!(hit.is_none());
            } else {
                assert_eq!(
                    hit,
                    Some((model::dflash::LinearCopySource::WorkspaceSam, matched))
                );
                assert_eq!(out, prior[matched..matched + 31]);
            }
        }
    }

    #[test]
    fn workspace_sam_bypass_recovers_after_live_sam_reset_and_respects_ephemeral() {
        use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};

        let store = std::sync::Arc::new(WorkspaceSamStore::with_limits(true, 8, 4096));
        let scope = WorkspaceSamScope::new(WorkspaceSamKey::new(42, "oxe-sess"), store);

        // Prior turn tokens stored in WorkspaceSam.
        let prev_turn: Vec<u32> = (100..140).collect();
        scope.observe_tokens(&prev_turn);

        // Case 1: Live SAM ALSO has an active match -> live SAM takes precedence (`false`).
        let mut live = model::dflash::SuffixAutomaton::new();
        live.extend_slice(&prev_turn);
        live.extend_slice(&prev_turn[..7]);
        let mut out = Vec::new();
        assert!(
            !try_workspace_sam_bypass(
                &live,
                live.len(),
                (5, 4),
                Some(&scope),
                prev_turn[7],
                15,
                &mut out,
            ),
            "live SAM must take precedence when it matches"
        );

        // Case 2: After live SAM reset (new turn / compaction / cold restart), only a short
        // recent suffix is in live SAM; WorkspaceSam recovers the verbatim continuation!
        live.reset();
        live.extend_slice(&prev_turn[10..17]);
        assert!(
            try_workspace_sam_bypass(
                &live,
                live.len(),
                (5, 4),
                Some(&scope),
                prev_turn[17],
                15,
                &mut out,
            ),
            "WorkspaceSam must bypass after live SAM reset"
        );
        assert_eq!(&out[..15], &prev_turn[18..33]);

        // Case 3: Ephemeral request (`None` scope) never reads WorkspaceSam.
        assert!(!try_workspace_sam_bypass(
            &live,
            live.len(),
            (5, 4),
            None,
            prev_turn[17],
            15,
            &mut out,
        ));
    }

    #[test]
    fn m2_warmup_preserves_context_and_reserve() {
        assert_eq!(m2_file_budget(None, 0, true), 0);
        assert_eq!(m2_file_budget(Some(1 << 30), 2 << 30, true), 0);
        assert_eq!(m2_file_budget(Some(1 << 30), 384 << 20, true), 0);
        assert_eq!(m2_file_budget(Some(2 << 30), 384 << 20, true), 1 << 30);
        assert_eq!(m2_file_budget(Some(2 << 30), 384 << 20, false), 0);
    }

    #[test]
    fn short_dense_replay_only_on_m2() {
        assert!(prefer_workspace_replay(true, true, 69, || true));
        assert!(!prefer_workspace_replay(false, true, 69, || true));
        assert!(!prefer_workspace_replay(true, false, 69, || true));
        assert!(!prefer_workspace_replay(true, true, 256, || true));
        assert!(!prefer_workspace_replay(true, true, 69, || false));
    }

    #[test]
    fn short_drafts_back_off_and_recover() {
        assert_eq!(short_draft_budget(7, 0, true), usize::MAX);
        assert_eq!(short_draft_budget(8, 4, true), 3);
        assert_eq!(short_draft_budget(8, 4, false), usize::MAX);
        assert_eq!(short_draft_budget(11, 2, false), usize::MAX);
        assert_eq!(short_draft_budget(12, 4, false), 3);
        assert_eq!(short_draft_budget(15, 7, false), 3);
        assert_eq!(short_draft_budget(15, 8, false), usize::MAX);
        assert_eq!(short_draft_budget(11, 7, false), usize::MAX);
    }

    #[test]
    fn short_m2_copy_probes_respect_budget_and_recovery() {
        assert_eq!(dense_copy_width(16, 69, false, || true), 12);
        assert_eq!(dense_copy_width(4, 69, false, || true), 4);
        assert_eq!(dense_copy_width(16, 69, true, || true), 16);
        assert_eq!(dense_copy_width(16, 256, false, || true), 16);
        assert_eq!(dense_copy_width(16, 69, false, || false), 16);
    }

    #[test]
    fn nanbeige_decode_only_caps_draft_vocabulary() {
        use crate::engine::FastConfig;
        for (cfg, cap) in [
            (FastConfig::default_near_lossless(), 32_768),
            (FastConfig::default_turbo(), 24_576),
        ] {
            let mut expected = model::engine::FastModeV2Config::strict();
            expected.fast_vocab_cap = cap;
            assert_eq!(nanbeige_decode_config_for(cfg, false), expected);
            let active = nanbeige_decode_config_for(
                FastConfig {
                    loop1_deferred: false,
                    ..cfg
                },
                false,
            );
            assert!(active.fast_loop1_cascade);
            assert_eq!(active.turbo_decode, cfg.turbo);
        }
        let xplus_fast = nanbeige_decode_config_for(FastConfig::default_near_lossless(), true);
        assert_eq!(xplus_fast.relax_delta, 0.85);
        assert_eq!(xplus_fast.gap_lock, 3.5);
        assert_eq!(xplus_fast.fast_max_mid_chunks, 0);
        assert_eq!(xplus_fast.fast_vocab_cap, 16_384);
        let xplus_turbo = nanbeige_decode_config_for(FastConfig::default_turbo(), true);
        assert_eq!(xplus_turbo.relax_delta, 1.25);
        assert_eq!(xplus_turbo.fast_max_mid_chunks, 0);
        assert_eq!(xplus_turbo.fast_vocab_cap, 8_192);
    }

    #[test]
    fn v0511_fast_mode_v2_bridge_and_sam_min_match_3() {
        // Verify bridge API signatures exist cleanly for coordinator wiring.
        let _f_cfg: fn(&mut OxeEngine, model::engine::FastModeV2Config) =
            OxeEngine::configure_fast_mode_v2;
        let _f_tiers: fn(&mut OxeEngine, &[u8]) = OxeEngine::configure_token_lock_tiers;

        // Verify preset invariants (`strict`, `fast`, `turbo`).
        let s = model::engine::FastModeV2Config::strict();
        assert_eq!(s.relax_delta, 0.0);
        assert_eq!(s.fast_max_mid_chunks, 0);
        assert!(!s.npu_verify);
        assert!(!s.fast_loop1_cascade);

        let f = model::engine::FastModeV2Config::fast();
        assert!(f.relax_delta > 0.0 && f.gap_lock > 0.0);
        assert_eq!(
            (
                f.moe_edge_first,
                f.moe_edge_last,
                f.moe_k_mid,
                f.moe_k_floor
            ),
            (3, 2, 8, 6)
        );
        assert_eq!(f.fast_max_mid_chunks, 2);
        assert!(f.npu_verify);
        assert!(f.fast_loop1_cascade);

        let t = model::engine::FastModeV2Config::turbo();
        assert!(t.relax_delta > f.relax_delta);
        assert_eq!(
            (
                t.moe_edge_first,
                t.moe_edge_last,
                t.moe_k_mid,
                t.moe_k_floor
            ),
            (3, 2, 6, 6)
        );
        assert_eq!(t.fast_max_mid_chunks, 1);
        assert!(t.npu_verify);
        assert!(t.fast_loop1_cascade);

        // Verify `:fast` live SAM min_match = 3 triggers a 3-token suffix match while strict (5) skips!
        use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};
        let store = std::sync::Arc::new(WorkspaceSamStore::with_limits(true, 8, 4096));
        let scope = WorkspaceSamScope::new(WorkspaceSamKey::new(99, "v0511-fast"), store);
        scope.observe_tokens(&[100, 101, 102, 300, 301, 302, 303, 304, 305]);
        let mut live = model::dflash::SuffixAutomaton::new();
        live.extend_slice(&[100, 101, 102, 200, 201, 202, 203, 999, 100, 101]);
        let mut out = Vec::new();
        // With live_min_match = 3 (`:fast`), live SAM hits on `[100, 101, 102]` so WorkspaceSam yields!
        assert!(!try_workspace_sam_bypass(
            &live,
            live.len(),
            (3, 4),
            Some(&scope),
            102,
            8,
            &mut out,
        ));
    }

    #[test]
    fn longer_workspace_copy_can_displace_short_local_edit_match() {
        use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};

        let store = std::sync::Arc::new(WorkspaceSamStore::with_limits(true, 8, 4096));
        let scope = WorkspaceSamScope::new(WorkspaceSamKey::new(7, "edit"), store);
        let prior: Vec<u32> = (100..140).collect();
        scope.observe_tokens(&prior);
        let mut live = model::dflash::SuffixAutomaton::new();
        live.extend_slice(&[104, 105, 106, 999]);
        live.extend_slice(&prior[..6]);
        let mut out = Vec::new();
        assert!(live.try_draft(106, 3, 1, 15, &mut out));
        assert_eq!(out[0], 999);
        let indent = model::dflash::IndentReanchorTable::from_encoder(|_| None);
        let mut query = |scope, streaming| {
            try_workspace_sam_bypass_reanchored(
                &live,
                live.len(),
                local_sam_min_match(streaming),
                1,
                false,
                scope,
                &indent,
                106,
                15,
                &mut out,
            )
        };
        assert!(query(Some(&scope), false).is_none());
        assert!(query(None, true).is_none());
        assert!(query(Some(&scope), true).is_some());
        assert_eq!(out, prior[7..22]);
    }

    #[test]
    fn v0512_workspace_sam_indent_reanchor_recovers_reindented_turn() {
        use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};

        let store = std::sync::Arc::new(WorkspaceSamStore::with_limits(true, 8, 4096));
        let scope = WorkspaceSamScope::new(WorkspaceSamKey::new(7, "v0512-reanchor"), store);
        // Prior turn had 4-space indent token `20` before a 10-token code span + second line.
        scope.observe_tokens(&[
            20, 500, 501, 502, 503, 504, 505, 20, 600, 601, 602, 603, 604,
        ]);

        let indent_tbl = model::dflash::IndentReanchorTable::from_encoder(|s| match s {
            "\n    " => Some(20),
            "\n        " => Some(24),
            _ => None,
        });
        // New turn re-indented the block to 8 spaces (`24`): live SAM only has `[24, 500, 501, 502]`.
        let mut live = model::dflash::SuffixAutomaton::new();
        live.extend_slice(&[999, 24, 500, 501, 502]);
        let mut out = Vec::new();
        let hit = try_workspace_sam_bypass_reanchored(
            &live,
            live.len(),
            5,
            4,
            false,
            Some(&scope),
            &indent_tbl,
            503,
            12,
            &mut out,
        );
        assert!(
            matches!(hit, Some((model::dflash::LinearCopySource::ReanchoredSam, ml)) if ml >= 5),
            "WorkspaceSam indent re-anchor must hit: {hit:?}"
        );
        assert_eq!(
            out,
            vec![504, 505, 24, 600, 601, 602, 603, 604],
            "continuation indent token 20 must remap to 24"
        );
    }
}

#[cfg(all(test, feature = "npu-prefill"))]
mod npu_tests {
    use super::*;

    #[test]
    fn multi_pd_prefill_keeps_automatic_weights_reclaimable() {
        use model::weights::Backing::{Anon, File};
        use oxn::wfmt::W4a8MoeMode::{Auto, Off, On};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mini.gguf");
        model::testkit::mini_minicpm5_model(&path);
        let header = gguf::Gguf::open(&path).unwrap().header;
        let mut desc = model::desc::ModelDesc::from_header(&header).unwrap();
        for backend in [Some("auto"), Some("device"), Some("device:w8")] {
            assert!(reserves_fastrpc(backend));
            for (mode, triple) in [(Auto, false), (On, false), (Off, true)] {
                let multi = multi_pd_prefill(&desc, mode, triple);
                assert_eq!(launch_backing(Anon, true, multi), File);
                assert_eq!(launch_backing(Anon, false, multi), Anon);
            }
            assert!(!multi_pd_prefill(&desc, Off, false));
        }
        for backend in [None, Some("emu:fp16"), Some("none")] {
            assert!(!reserves_fastrpc(backend));
        }
        desc.n_expert = 160;
        desc.n_embd = 2048;
        desc.ff_exp = 512;
        desc.n_layer = 28;
        assert_eq!(
            multi_pd_prefill(&desc, Off, false),
            !std::env::var("OXE_NPU_MOE").is_ok_and(|v| v.trim() == "0")
        );
        desc.arch = "nanbeige".into();
        assert!(!multi_pd_prefill(&desc, On, true));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn nanbeige_and_pressure_sam_allow_prefill_but_native_mtp_does_not() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mini.gguf");
        model::testkit::mini_model_ext(&path, true);
        let mut engine = OxeEngine::open_cache(
            &path,
            None,
            &[0],
            None,
            256,
            256,
            3,
            Some(dir.path().join("cache")),
        )
        .unwrap();
        assert!(!engine.npu_prefill_compatible());
        engine.mtp = None;
        for depth in [3, 15] {
            engine.nanbeige_spec = Some(NanbeigeSpecDriver::new(
                engine.eng.plan.desc.n_embd,
                depth,
                depth,
            ));
            assert!(engine.npu_prefill_compatible());
        }
        engine.set_prefill_ubatch(1024);
        assert_eq!(engine.ubatch, 1024);
    }

    #[cfg(all(feature = "npu-device", target_arch = "aarch64", target_os = "linux"))]
    #[test]
    fn minicpm5_pressure_restore_reserves_only_unfilled_kv_and_preserves_logits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mini.gguf");
        model::testkit::mini_minicpm5_context(&path, 64, 32768);
        let mut e = OxeEngine::open_cache(
            &path,
            None,
            &[0, 1],
            None,
            128,
            32768,
            0,
            Some(dir.path().join("cache")),
        )
        .unwrap();
        e.enable_npu_prefill(&path, "emu", None, &[0, 1]).unwrap();
        let id = e.state_id().unwrap();
        let full = e.eng.estimate_slot_kv_bytes(e.eng.n_ctx);
        assert_eq!(e.prefill_kv_reserve(), full);
        let prompt = [3; 128];
        let edit = [4; 9];
        e.prefill(&prompt).unwrap();
        let expected = e.prefill(&edit).unwrap().to_vec();
        e.eng.reset();
        e.prefill(&prompt).unwrap();
        e.handoff.recipe = Some(PrefillRecipe {
            model: path,
            mode: "emu".into(),
            go: None,
            cpus: vec![0, 1],
        });
        e.release_mirrors_if(true);
        assert!(e.state_id().is_none());
        assert_eq!(
            e.prefill_kv_reserve(),
            full - prompt.len() * e.eng.kv_row_bytes()
        );
        e.restore_prompt(true).unwrap();
        assert_eq!(e.state_id().unwrap(), id);
        assert_eq!(e.prefill(&edit).unwrap(), expected);
    }

    #[cfg(all(feature = "npu-device", target_arch = "aarch64", target_os = "linux"))]
    #[test]
    fn failed_draft_lease_restores_prompt_identity_and_strict_logits() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mini.gguf");
        model::testkit::mini_minicpm5_model(&path);
        let mut e = OxeEngine::open_cache(
            &path,
            None,
            &[0, 1],
            None,
            64,
            128,
            0,
            Some(dir.path().join("cache")),
        )
        .unwrap();
        e.enable_npu_prefill(&path, "emu", None, &[0, 1]).unwrap();
        let id = e.state_id().unwrap();
        let prompt = [3; 32];
        let expected = e.prefill(&prompt).unwrap().to_vec();
        assert!(e.eng.npu_prefill_stats().unwrap().calls > 0);
        // Exercise device ownership transitions with emulated prefill and
        // force a lease rejection before opening any hardware.
        e.handoff.recipe = Some(PrefillRecipe {
            model: path,
            mode: "emu".into(),
            go: None,
            cpus: vec![0, 1],
        });
        e.release_mirrors_if(false);
        assert!(e.eng.npu_prefill_stats().is_some());
        e.release_mirrors_if(true);
        assert!(e.eng.npu_prefill_stats().is_none());
        assert!(e.state_id().is_none());
        e.eng.reset();
        // A smaller device layout must fail closed on required-device
        // visits, preserving the recipe for a later successful restore.
        let original = e.npu_prefill_identity.replace("different-layout".into());
        assert!(e.restore_prompt(true).is_err());
        assert!(e.handoff.recipe.is_some() && e.handoff.decoding);
        assert!(e.eng.npu_prefill_stats().is_none());
        assert!(e.state_id().is_none());
        e.npu_prefill_identity = original;
        e.enter_prompt().unwrap();
        assert_eq!(e.prefill(&prompt).unwrap(), expected);
        assert_eq!(e.state_id().unwrap(), id);
        // Emulation does not automatically install a device recipe.
        e.handoff.recipe = Some(PrefillRecipe {
            model: dir.path().join("mini.gguf"),
            mode: "emu".into(),
            go: None,
            cpus: vec![0, 1],
        });
        e.handoff.pack = Some(std::sync::Arc::new(oxn::vdraft_v2::OxvdPack {
            checksum: 0,
            vocab_map: Box::new([u32::MAX; oxn::vdraft_v2::VDRAFT_VOCAB]),
            payload: Box::default(),
        }));
        e.enter_draft();
        assert!(e.eng.npu_prefill_stats().is_none());
        assert!(e.handoff.pack.is_none());
        assert_eq!(e.state_id().unwrap(), id);
        e.eng.reset();
        assert_eq!(e.prefill(&prompt).unwrap(), expected);
        assert!(e.eng.npu_prefill_stats().unwrap().calls > 0);
        assert_eq!(e.state_id().unwrap(), id);
    }

    #[test]
    #[ignore = "requires an explicitly generated synthetic mini GGUF; no real model or NPU"]
    fn mini_npu_emu_state_identity_and_teardown() {
        let path = std::path::PathBuf::from(
            std::env::var("OXE_NPU_TEST_GGUF").expect("synthetic mini GGUF required"),
        );
        std::env::remove_var("OXE_MODEL_SHA256");
        let mut e = OxeEngine::open_with(&path, &[0, 1], None, 64, 512).unwrap();
        let cpu_identity = e.state_id().unwrap();
        e.enable_npu_prefill(&path, "emu", None, &[0, 1]).unwrap();
        let npu_identity = e.state_id().unwrap();
        assert_ne!(npu_identity, cpu_identity);
        let tokens: Vec<u32> = (0..32).map(|i| i % 64).collect();
        assert!(e.prefill(&tokens).unwrap().iter().all(|v| v.is_finite()));
        let calls = e.eng.npu_prefill_stats().unwrap().calls;
        assert!(calls > 0);
        e.prefill(&[3]).unwrap();
        assert_eq!(e.eng.npu_prefill_stats().unwrap().calls, calls);
        e.release_accelerators().unwrap();
        assert!(e.eng.npu_prefill_stats().is_none());
        assert_eq!(
            e.state_id().unwrap(),
            npu_identity,
            "release must not relabel past NPU state as CPU"
        );
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
#[path = "tests_sampled_tree.rs"]
mod tests_sampled_tree;

impl OxeEngine {
    fn clear_copy_state(&mut self) {
        self.prefer_workspace = false;
        self.fast_replay = false;
        self.packed_replay = false;
        self.turbo_copy = None;
        self.copy_rows = 0;
        self.copy_end = None;
        self.copy_budget = 64;
        self.copy_horizon = Default::default();
    }

    fn set_fast_mode_inner(&mut self, mode: FastMode) {
        if let Some(a) = &mut self.advisory {
            a.calibrate(mode.is_turbo());
        }
        if !mode.is_fast() && std::env::var_os("OXE_DSPARK_LOG").is_some() {
            if let Some(d) = &self.dspark {
                eprintln!(
                    "DSpark totals: passes={} drafted={} accepted={}",
                    d.stats.steps, d.stats.drafted, d.stats.accepted
                );
            }
        }
        if let Some(driver) = &mut self.dflash2 {
            driver.loop1_deferred = mode.config().is_some_and(|cfg| cfg.loop1_deferred);
        }
        match mode {
            FastMode::Strict => {
                self.configure_fast_mode_v2(model::engine::FastModeV2Config::strict())
            }
            FastMode::NearLossless(cfg) => {
                let caller_moe_min_k = cfg.moe_min_k;
                let is_default_min_k = caller_moe_min_k == 0
                    || (cfg.turbo
                        && caller_moe_min_k
                            == crate::engine::FastConfig::default_turbo().moe_min_k);
                let defaults = if cfg.turbo {
                    crate::engine::FastConfig::default_turbo()
                } else {
                    crate::engine::FastConfig::default_near_lossless()
                };
                let caller = cfg;
                let mut cfg = cfg.for_router(self.eng.plan.desc.n_expert_used);
                let elite_dspark = self.elite_dspark_target();
                let fixed = !cfg.turbo && self.fixed_dspark_target() && !sched::calibrated_x_plus();
                let xplus_mini = self.fixed_dspark_target() && sched::calibrated_x_plus();
                if xplus_mini {
                    // Use consistent fixed-K routing (`moe_k_mid == moe_k_floor`) across solo
                    // decode, neural verify, and 32-row workspace copies so `v2_batch` width
                    // shifts never invalidate edit_warm replays, while preserving two-sided
                    // HARD/TIGHT syntax/control locks and clean :strict < :fast < :turbo scaling.
                    cfg.fattn_mid_chunks = 0;
                    if is_default_min_k {
                        cfg.moe_min_k = if cfg.turbo { 6 } else { 7 };
                    }
                    if caller.moe_prune_tau == defaults.moe_prune_tau {
                        cfg.moe_prune_tau = 0.035;
                    }
                    if caller.moe_prune_tau_solo == defaults.moe_prune_tau_solo {
                        cfg.moe_prune_tau_solo = 0.055;
                    }
                    cfg.relax_delta = if caller.relax_delta == defaults.relax_delta {
                        if cfg.turbo {
                            1.35
                        } else {
                            1.05
                        }
                    } else {
                        caller.relax_delta
                    };
                    if caller.gap_lock == defaults.gap_lock {
                        cfg.gap_lock = if cfg.turbo { 4.0 } else { 3.0 };
                    }
                }
                if fixed {
                    // A relaxed edge before the first SAM match would make a
                    // later exact replay depend on which proposals were used.
                    cfg.relax_delta = 0.;
                    cfg.moe_min_k = cfg.moe_min_k.max(14);
                    cfg.moe_prune_tau = cfg.moe_prune_tau.min(0.025);
                    cfg.moe_prune_tau_solo = cfg.moe_prune_tau_solo.min(0.025);
                }
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                if cfg.turbo && self.fixed_dspark_target() {
                    // Relaxed acceptance moves the stream away from what the
                    // DSpark drafter predicts. On macOS Metal it lost more
                    // proposals than it saved verification passes, so :turbo
                    // fell below :fast. Gate to macOS arm64 so Linux/Snapdragon
                    // preserve their measured :turbo policies.
                    cfg.relax_delta = 0.;
                }
                let mut v2 = if cfg.turbo {
                    model::engine::FastModeV2Config::turbo()
                } else {
                    model::engine::FastModeV2Config::fast()
                };
                v2.relax_delta = cfg.relax_delta;
                v2.gap_lock = cfg.gap_lock;
                v2.moe_prune_tau = cfg.moe_prune_tau;
                v2.moe_tau_solo = cfg.moe_prune_tau_solo;
                if cfg.moe_min_k > 0 {
                    v2.moe_min_k = cfg.moe_min_k;
                    v2.moe_k_mid = cfg.moe_min_k;
                    v2.moe_k_floor = cfg.moe_min_k;
                    if xplus_mini && is_default_min_k {
                        v2.moe_union_budget = 0;
                        v2.moe_budget_lane_floor = 0;
                    }
                }
                // On 8-worker X Elite device DSpark:
                // - Keep `moe_tau_solo = 0.0` (100% per-token deterministic routing) and
                //   keep the full 24,576 static hot-vocab core (`fast_vocab_cap = 0`), while
                //   using sound one-sided relaxed tree `witness_mask` + `LinearDrop` on the
                //   130K LM head and `verify_copy_relaxed` + two-sided `accepts_child` across
                //   `WorkspaceSam`/`LiveSam` copy bursts.
                // - `:fast` preserves all 16 experts (`0.000000` KL and `0` fallbacks on
                //   shadow-strict) while Gap12-adaptive relaxed acceptance (`relax_delta = 0.55`,
                //   `gap_lock = 2.5`) plus `prefer_wide` burst-31 copies (`verify_copy_relaxed`)
                //   accelerate both neural verify and cold/warm edits beyond `:strict`.
                // - `:turbo` uses a fixed 10-expert middle-layer budget (`moe_k_mid ==
                //   moe_k_floor == 10`, `edge = 2/2`, `turbo_decode = true`, `pruned_copy()`)
                //   with exact greedy argmax (`relax_delta = 0.0`) so full strict `witness_mask`
                //   tree pruning stays active and `edit_warm` matches `edit_cold` 100% verbatim
                //   while cutting 37.5% of middle-layer MoE traffic across neural verify and
                //   `WorkspaceSam` burst-31 copies.
                let mut elite_vocab_cap = None;
                if elite_dspark && !cfg.turbo {
                    v2.moe_min_k = 16;
                    v2.moe_k_mid = 16;
                    v2.moe_k_floor = 16;
                    v2.moe_prune_tau = 0.0;
                    v2.moe_tau_solo = 0.0;
                    v2.moe_edge_first = 0;
                    v2.moe_edge_last = 0;
                    v2.relax_delta = 0.55;
                    v2.gap_lock = 2.5;
                    v2.relaxed_copy_verify = true;
                    elite_vocab_cap = Some(0);
                } else if elite_dspark && cfg.turbo {
                    let floor = caller_moe_min_k.max(10);
                    v2.moe_min_k = floor;
                    v2.moe_k_mid = floor;
                    v2.moe_k_floor = floor;
                    v2.moe_prune_tau = 0.0;
                    v2.moe_tau_solo = 0.0;
                    v2.moe_edge_first = 2;
                    v2.moe_edge_last = 2;
                    v2.relax_delta = 0.0;
                    v2.gap_lock = 0.0;
                    v2.pruned_copy_exact = true;
                    elite_vocab_cap = Some(0);
                }
                // Opt-in OXE_MINI_METAL_PRUNE=on uses L2-rescaled K=10 (:fast) /
                // K=8 (:turbo) for default configs, while honoring fixed DSpark
                // exact-replay mode and any explicit caller moe_min_k floor.
                v2.mini_metal_k = resolve_mini_metal_k(v2.mini_metal_k, caller_moe_min_k, fixed);
                if !elite_dspark {
                    v2.moe_edge_first = cfg.moe_edge_first;
                    v2.moe_edge_last = cfg.moe_edge_last;
                }
                v2.npu_verify = cfg.npu_verify;
                v2.fast_loop1_cascade = cfg.loop1_cascade && self.eng.plan.desc.num_loops >= 2;
                v2.fast_max_mid_chunks = cfg.fattn_mid_chunks;
                v2.fast_vocab_cap = elite_vocab_cap.unwrap_or(cfg.fast_vocab_cap);
                if fixed {
                    // A SAM match can arrive inside this round. Keep its
                    // attention and weight source exact as well as its router.
                    v2.fast_max_mid_chunks = 0;
                    v2.npu_verify = false;
                    v2.allow_oxq3p = false;
                }
                self.configure_fast_mode_v2(v2);
            }
        }
    }
}

#[inline]
fn resolve_mini_metal_k(base_k: u8, caller_moe_min_k: usize, fixed: bool) -> u8 {
    if fixed || (caller_moe_min_k > 0 && caller_moe_min_k > usize::from(base_k)) {
        0
    } else {
        base_k
    }
}

#[cfg(test)]
mod tests_mini_metal_k {
    use super::resolve_mini_metal_k;
    use crate::engine::FastConfig;

    #[test]
    fn resolve_mini_metal_k_honors_caller_floor_and_fixed_mode() {
        assert_eq!(
            resolve_mini_metal_k(10, FastConfig::default_near_lossless().moe_min_k, false),
            10
        );
        assert_eq!(
            resolve_mini_metal_k(8, FastConfig::default_turbo().moe_min_k, false),
            8
        );
        assert_eq!(resolve_mini_metal_k(10, 0, true), 0);
        assert_eq!(resolve_mini_metal_k(10, 12, false), 0);
        assert_eq!(resolve_mini_metal_k(8, 11, false), 0);
        assert_eq!(resolve_mini_metal_k(8, 8, false), 8);
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
#[path = "tests_horizon.rs"]
mod tests_horizon;

#[cfg(all(test, target_os = "linux", target_arch = "aarch64"))]
#[test]
fn kv_growth_server_restore_prefill_decode_and_limit() {
    let dir = std::env::temp_dir().join(format!("oxe-growing-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("cache")).unwrap();
    let path = dir.join("mini.gguf");
    model::testkit::mini_model_ctx(&path, false, 8192);
    let open = || {
        OxeEngine::open_cache(
            &path,
            None,
            &[0],
            None,
            32,
            8192,
            0,
            Some(dir.join("cache")),
        )
        .unwrap()
    };
    let mut plain = open();
    let mut grow = open();
    grow.enable_kv_growth().unwrap();
    let bits = |xs: &[f32]| xs.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for segment in [&[3, 4, 5][..], &[3][..]] {
        grow.admit_request(4095, -1).unwrap();
        assert_eq!(grow.kv_growth.unwrap().admitted(), 4096);
        for e in [&mut plain, &mut grow] {
            e.load_state(&mut std::io::repeat(0), 4095).unwrap();
        }
        assert_eq!(
            bits(plain.prefill(segment).unwrap()),
            bits(grow.prefill(segment).unwrap())
        );
        assert_eq!(
            bits(plain.decode(6).unwrap()),
            bits(grow.decode(6).unwrap())
        );
    }
    assert_eq!(grow.kv_growth.unwrap().admitted(), 8192);
    grow.load_state(&mut std::io::repeat(0), 8192).unwrap();
    assert!(grow.decode(5).is_err());
    assert!(grow.load_state(&mut std::io::empty(), 8193).is_err());
    assert_eq!(grow.n_past(), 8192);
    std::fs::remove_dir_all(dir).unwrap();
}
