//! Qwen4-35B-A3B text inference on OXE's native CPU graph, with repacked i8mm dense weights,
//! R4/SMMLA LFU expert streaming, and optional built-in blk.40 MTP speculative decoding.
#[path = "extent_tree.rs"]
pub mod extent_tree;
#[path = "native_sam.rs"]
mod native_sam;
#[path = "proposal_spans.rs"]
pub mod proposal_spans;
#[path = "qwen4_batch.rs"]
pub mod qwen4_batch;
#[path = "route_repair.rs"]
pub mod route_repair;
#[path = "qwen4_sources.rs"]
mod sources;
#[path = "spec_tree.rs"]
mod spec_tree;
#[path = "qwen4_vdraft.rs"]
mod vdraft;

use model::dflash::horizon;
use oxe_core::leviathan::{Distribution, Proposal};

use crate::adaptive_drafter::Cascade;
use crate::engine::{Engine, EngineError, FastMode, Result};
use proposal_spans::{Source, Trie};
use qwen4exp::graph::{active_threads, FgOptions, GraphCtx, GraphModel};
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

pub fn native_mtp_depth(pin: Option<usize>) -> usize {
    mtp_limit(
        spec_tree::depth(pin, spec_tree::LINUX_ARM && spec_tree::budget().is_some()),
        false,
        cfg!(target_vendor = "apple"),
    )
}

fn mtp_limit(requested: usize, cascade: bool, apple: bool) -> usize {
    if cascade || apple {
        requested.min(3)
    } else {
        requested
    }
}

// Marginal cost of an extra verify lane in a 256-expert MoE (~6 extra unique experts/layer +
// draft pass) is ~35-40% of a 1-token decode, so require both per-step confidence >= 0.45 and
// cumulative joint probability >= 0.35 across chained drafts.
const MTP_PROB_FLOOR: f32 = 0.45;
const MTP_CUM_PROB_FLOOR: f32 = 0.35;
const MTP_SIBLING_PROB_FLOOR: f32 = 0.25;
// Bumped to MTP5 when Qwen4-35B replaced dead 512 B/tok ik_l with compact pk_l + ik_tail.
const MTP_STATE_MAGIC: &[u8; 4] = b"MTP5";
const QWEN4_SNAP_MAGIC: &[u8; 4] = b"Q4S1";
const QWEN4_SNAP_NO_MTP: u8 = 0;
const QWEN4_SNAP_MTP_UNSYNCED: u8 = 1;
const QWEN4_SNAP_MTP_COMPACT: u8 = 2;
const QWEN4_WARM_MAGIC: &[u8; 4] = b"QW4H";
const PL_MAX_DEPTH: usize = 7; // n-grams and short SAM matches

/// A depth beyond one neural block opts into chaining. The root occupies
/// one verify lane. Each individual draft still fits the model's fixed block.
pub fn dflash2_depth(pin: Option<usize>) -> usize {
    pin.unwrap_or(model::dflash::DFLASH2_MAX_DRAFT)
        .clamp(1, model::dflash::SPEC_TREE_MAX_VERIFY - 1)
}

fn dflash2_limits(requested: usize, single: usize, two_block: &str) -> (usize, bool) {
    let enabled = matches!(two_block, "1" | "true" | "on" | "yes");
    let disabled = matches!(two_block, "0" | "false" | "off" | "no");
    let chain = requested > model::dflash::DFLASH2_MAX_DRAFT && !disabled;
    let depth = dflash2_depth(Some(requested));
    (
        if chain { depth } else { depth.min(single) },
        enabled || chain,
    )
}

fn requested_chain_cap(depth: usize, single: usize, budget: usize, survival: f32) -> Option<usize> {
    // A requested 8..10 drafts has fewer rows than the automatic cost
    // model's 12-row threshold. Keep its strict confidence requirement.
    let rows = budget.min(depth.saturating_add(1));
    (depth > model::dflash::DFLASH2_MAX_DRAFT
        && rows > single + 1
        && (model::dflash::DEFAULT_SPEC_2BLOCK_MIN_S7..=1.0).contains(&survival))
    .then_some(rows)
}

/// Runtime verify-graph slot cap supported by `qwen4exp::GraphCtx` (`FG_GRAPH_SLOTS = 25`).
const DEFAULT_GRAPH_VERIFY_SLOTS: usize = qwen4exp::mtp_graph::MAX_VERIFY;
const PL_HISTORY_CAP: usize = 32_768;
const PL_HISTORY_COMPACT: usize = 49_152;
const MTP_CUM_PRIOR: [f32; 4] = [0.75, 0.55, 0.40, 0.28];
const MTP_DRAFT_COST_PRIOR: f32 = 0.04;
const QWEN4_N_EXPERTS: usize = 256;
const QWEN4_N_EXPERTS_USED: usize = 8;

/// Concave `256E/top-8` MoE speculative cost model for Qwen4-35B-A3B, backed by
/// [`model::dflash::SpecCostModel::for_model(256, 8)`].
///
/// Calibrates `(V_fixed, c_exp, c_tok, sibling_alpha)` online to live post-L2-fix Qwen4 verify
/// timings across batch widths `T = 1..=16`, including branching verify trees (`s > 0`): widths
/// without linear-chain (`s == 0`) observations project `wall_ms` through the concave MoE
/// expert-union ratio `V_concave(m, 0) / V_concave(m, s)` so the 3-parameter curve never stays
/// frozen on cold-start priors when 100% of DFlash2 steps branch.
///
/// Feeds exact Sequoia / OPT-Tree 2D Tree-DP (`select_optimal_subtree_2d`) for DFlash2 and
/// arbitrates PromptLookup vs `blk.40` MTP trees on measured hardware timings.
struct Qwen4SpecCost {
    inner: model::dflash::SpecCostModel,
    metal_hits: MetalDraftHits,
    chain_obs: [u32; qwen4exp::mtp_graph::MAX_VERIFY + 1],
    calibrated: bool,
    draft_calibrated: bool,
    catchup_per_token: Option<f32>,
    mean_acc: Option<f64>,
}

/// Separate strict vs fast cost + tree acceptance calibration models so `fast` mode's relaxed
/// acceptance (`relax_delta > 0`) and MoE expert pruning (`moe_prune_tau > 0`) never bias
/// `strict` mode's verify latency curve or tree acceptance EMA.
struct ModeSpecCost {
    strict: Qwen4SpecCost,
    fast: Qwen4SpecCost,
    is_fast: bool,
}

impl ModeSpecCost {
    fn new() -> Self {
        Self {
            strict: Qwen4SpecCost::new(),
            fast: Qwen4SpecCost::new(),
            is_fast: false,
        }
    }

    #[inline]
    fn set_fast(&mut self, fast: bool) {
        self.is_fast = fast;
    }

    fn reset(&mut self) {
        self.strict.reset();
        self.fast.reset();
    }

    fn set_expert_bytes(&mut self, bytes_per_expert: usize) {
        self.strict.set_expert_bytes(bytes_per_expert);
        self.fast.set_expert_bytes(bytes_per_expert);
    }
}

impl std::ops::Deref for ModeSpecCost {
    type Target = Qwen4SpecCost;
    #[inline]
    fn deref(&self) -> &Self::Target {
        if self.is_fast {
            &self.fast
        } else {
            &self.strict
        }
    }
}

impl std::ops::DerefMut for ModeSpecCost {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        if self.is_fast {
            &mut self.fast
        } else {
            &mut self.strict
        }
    }
}

impl Qwen4SpecCost {
    fn new() -> Self {
        Self {
            inner: model::dflash::SpecCostModel::for_model(QWEN4_N_EXPERTS, QWEN4_N_EXPERTS_USED),
            metal_hits: MetalDraftHits::default(),
            chain_obs: [0; qwen4exp::mtp_graph::MAX_VERIFY + 1],
            calibrated: false,
            draft_calibrated: false,
            catchup_per_token: None,
            mean_acc: None,
        }
    }

    fn reset(&mut self) {
        let eb = self.inner.expert_bytes();
        *self = Self::new();
        self.inner.set_expert_bytes(eb);
    }

    fn observe_streak(&mut self, accepted: usize, exact_copy: bool) {
        if exact_copy {
            return;
        }
        let n = accepted.min(7) as f64;
        self.mean_acc = Some(self.mean_acc.map_or(n, |old| 0.75 * old + 0.25 * n));
    }

    fn streak_thresholds(&self, shared: f32, solo: f32) -> (f32, f32) {
        match self.mean_acc {
            Some(m) if m >= 6. => (0., 0.),
            Some(m) if m >= 5. => (shared.min(0.015), solo.min(0.020)),
            _ => (shared, solo),
        }
    }

    fn set_expert_bytes(&mut self, bytes_per_expert: usize) {
        self.inner.set_expert_bytes(bytes_per_expert);
    }

    #[allow(clippy::too_many_arguments)]
    fn observe_unique_experts_with_drop(
        &mut self,
        planned_lanes: usize,
        active_lanes: usize,
        planned_sibs: usize,
        active_sibs: usize,
        drop_layer: usize,
        total_layers: usize,
        mean_unique_per_layer: f64,
    ) {
        let planned = planned_lanes.clamp(1, qwen4exp::mtp_graph::MAX_VERIFY);
        let active = active_lanes.clamp(1, planned);
        if planned > model::dflash::SPEC_TREE_MAX_VERIFY {
            return;
        }
        if active == planned {
            self.inner
                .observe_unique_experts(active, active_sibs, mean_unique_per_layer);
            return;
        }
        let tot = total_layers.max(1);
        let d = drop_layer.min(tot);
        let mut eff_w =
            model::dflash::SpecCostModel::effective_verify_width(planned, active, d, tot);
        if planned > 1 {
            eff_w = eff_w.max(2);
        }
        let eff_sibs = ((planned_sibs * d + active_sibs * (tot - d) + tot / 2) / tot)
            .min(eff_w.saturating_sub(2));
        self.inner
            .observe_unique_experts(eff_w, eff_sibs, mean_unique_per_layer);
    }

    #[inline]
    fn inner(&self) -> &model::dflash::SpecCostModel {
        &self.inner
    }

    /// Analytical expected number of distinct routed experts activated across `n_eff` effective
    /// independent tokens in Qwen4's 256-expert / top-8 MoE layer: `256 * (1 - (1 - 8/256)^n_eff)`.
    #[inline]
    fn expected_expert_union(&self, n_eff: f64) -> f64 {
        self.inner.expected_expert_union(n_eff)
    }

    /// Count sibling branches in a rooted verify tree (`parents[0] == -1`, `0 <= parents[i] < i`).
    #[inline]
    fn count_tree_siblings(parents: &[i32]) -> usize {
        model::dflash::SpecCostModel::count_tree_siblings(parents)
    }

    #[inline]
    fn sibling_alpha(&self) -> f64 {
        self.inner.sibling_alpha()
    }

    #[inline]
    fn predict_verify_ms(&self, width: usize) -> f64 {
        self.inner.predict_verify_ms(width)
    }

    #[inline]
    fn predict_verify_tree_ms(&self, width: usize, n_siblings: usize) -> f64 {
        self.inner.predict_verify_tree_ms(width, n_siblings)
    }

    #[inline]
    fn mtp_draft_ms(&self) -> f32 {
        if self.draft_calibrated {
            (self.inner.draft_ms as f32).max(0.01)
        } else {
            ((self.inner.predict_verify_ms(1) as f32) * MTP_DRAFT_COST_PRIOR).max(0.01)
        }
    }

    fn observe_verify(&mut self, width: usize, wall_ms: f64) {
        self.observe_verify_tree(width, 0, wall_ms);
    }

    fn observe_verify_tree(&mut self, width: usize, n_siblings: usize, wall_ms: f64) {
        if width == 0
            || width > qwen4exp::mtp_graph::MAX_VERIFY
            || !wall_ms.is_finite()
            || wall_ms <= 0.0
        {
            return;
        }
        let s = n_siblings.min(width.saturating_sub(2));
        if s == 0 {
            self.inner.observe_verify_tree(width, 0, wall_ms);
            self.chain_obs[width] = self.chain_obs[width].saturating_add(1);
            self.calibrated = true;
        } else if self.chain_obs[width] > 0 {
            // Width `width` already has direct linear-chain observations: calibrate
            // `sibling_alpha` cleanly against the grounded chain curve.
            self.inner.observe_verify_tree(width, s, wall_ms);
        } else {
            // Branching tree at a width without linear-chain (`s == 0`) observations yet:
            // project `wall_ms` through the concave MoE occupancy ratio so `(v_fixed, c_exp,
            // c_tok)` calibrates live to post-L2-fix Qwen4 timings on every verify step.
            let curve_chain = self.inner.concave_verify_ms(width, 0);
            let curve_tree = self.inner.concave_verify_ms(width, s).max(0.5);
            let ratio = (curve_chain / curve_tree).clamp(1.0, 1.40);
            self.inner.observe_verify_tree(width, 0, wall_ms * ratio);
            self.calibrated = true;
        }
    }

    /// Observe wall-clock verify latency (ms) with layer-weighted effective width calibration
    /// when Mid-Verify Lane Drop or Two-Wave Conditional `Head` shrinks `planned_lanes -> active_lanes`.
    #[allow(clippy::too_many_arguments)]
    fn observe_verify_tree_with_drop(
        &mut self,
        planned_lanes: usize,
        active_lanes: usize,
        planned_sibs: usize,
        active_sibs: usize,
        drop_layer: usize,
        total_layers: usize,
        wall_ms: f64,
    ) {
        let planned = planned_lanes.clamp(1, qwen4exp::mtp_graph::MAX_VERIFY);
        let active = active_lanes.clamp(1, planned);
        if active == planned {
            self.observe_verify_tree(active, active_sibs, wall_ms);
            return;
        }
        let tot = total_layers.max(1);
        let d = drop_layer.min(tot);
        let mut eff_w =
            model::dflash::SpecCostModel::effective_verify_width(planned, active, d, tot);
        if planned > 1 {
            eff_w = eff_w.max(2);
        }
        let eff_sibs = ((planned_sibs * d + active_sibs * (tot - d) + tot / 2) / tot)
            .min(eff_w.saturating_sub(2));
        self.observe_verify_tree(eff_w, eff_sibs, wall_ms);
    }

    fn observe_draft(&mut self, wall_ms: f64) {
        if !wall_ms.is_finite() || wall_ms <= 0.0 {
            return;
        }
        static PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *PROFILE.get_or_init(|| {
            metal_step_enabled()
                && matches!(
                    std::env::var("OXE_METAL_STEP_PROFILE").as_deref(),
                    Ok("1" | "isolated")
                )
        }) {
            eprintln!("metal_step_mtp_ms {wall_ms:.6}");
        }
        self.inner.observe_draft(wall_ms);
        self.draft_calibrated = true;
    }

    /// A graft can change both the committed path and the verify cost.
    /// Keep mixed rounds out of both neural estimators, even on an early miss.
    #[allow(clippy::too_many_arguments)]
    fn observe_neural_round(
        &mut self,
        guard: &mut model::dflash::DsparkGuard,
        used_neural: bool,
        used_hybrid: bool,
        step_ms: f64,
        parents: &[i32],
        raw: &[f32],
        survivals: &[f32],
        path: &[i32],
        active: usize,
    ) -> bool {
        if !used_neural {
            return false;
        }
        if used_hybrid {
            guard.observe_horizon_miss(path.len() == 1);
            return false;
        }
        if parents.len() >= 2 {
            let mut indices = [0usize; qwen4exp::mtp_graph::MAX_VERIFY];
            for (dst, &node) in indices.iter_mut().zip(path) {
                *dst = node as usize;
            }
            self.observe_tree_acceptance_raw(
                parents,
                raw,
                survivals,
                &indices[..path.len()],
                active,
                true,
            );
        }
        guard.observe_neural_step_with_plain_obs(
            path.len(),
            step_ms,
            1000. / self.inner().plain_verify_ms(),
            self.inner().has_plain_obs(),
        );
        true
    }

    fn observe_tree_acceptance_raw(
        &mut self,
        parents: &[i32],
        raw_survivals: &[f32],
        survivals: &[f32],
        path: &[usize],
        active: usize,
        has_conf_head: bool,
    ) {
        self.inner.observe_tree_acceptance_raw(
            parents,
            raw_survivals,
            survivals,
            path,
            active,
            has_conf_head,
        );
    }

    #[inline]
    fn calibration_factor(&self, has_conf_head: bool) -> f64 {
        self.inner.calibration_factor(has_conf_head)
    }

    fn select_optimal_subtree_2d(
        &self,
        cand: &model::dflash::CandidateTree,
        max_verify: usize,
        cal: f64,
        extra_draft_ms: f64,
    ) -> model::dflash::SelectedTree {
        self.inner
            .select_optimal_subtree_2d(cand, max_verify, cal, extra_draft_ms)
    }

    fn select_optimal_subtree_2d_with_draft_ms(
        &self,
        cand: &model::dflash::CandidateTree,
        max_verify: usize,
        cal: f64,
        draft_ms: f64,
    ) -> model::dflash::SelectedTree {
        self.inner
            .select_optimal_subtree_2d_with_draft_ms(cand, max_verify, cal, draft_ms)
    }

    /// Marginal verify latency (ms) of adding one node to a tree currently containing `cur_n`
    /// nodes (`cur_n_eff` effective independent MoE tokens). Sibling branches share parent prefix
    /// context and add fewer novel MoE experts across the 40 layers (`delta_eff = sibling_alpha`).
    fn marginal_verify_ms(&self, cur_n: usize, cur_n_eff: f32, is_sibling: bool) -> f32 {
        let v1 = self.inner.predict_verify_ms(1);
        if cur_n == 0 {
            return v1 as f32;
        }
        let m_cur = cur_n.min(qwen4exp::mtp_graph::MAX_VERIFY);
        let m_next = (cur_n + 1).min(qwen4exp::mtp_graph::MAX_VERIFY);
        let chain_step = (self.inner.predict_verify_ms(m_next)
            - self.inner.predict_verify_ms(m_cur))
        .max(0.05 * v1);
        let delta_eff = if is_sibling {
            self.inner.sibling_alpha()
        } else {
            1.0
        };
        let du_ref = (self.expected_expert_union(cur_n as f64 + 1.0)
            - self.expected_expert_union(cur_n as f64))
        .max(1e-3);
        let du_cand = (self.expected_expert_union(cur_n_eff as f64 + delta_eff)
            - self.expected_expert_union(cur_n_eff as f64))
        .max(1e-3);
        let scale = (du_cand / du_ref).clamp(0.40, 1.15);
        (chain_step * scale).max(0.02 * v1) as f32
    }

    /// Total marginal wall-time cost (ms) of adding a candidate node, including serial `blk.40`
    /// draft latency for depth extensions (`needs_draft = true`) and zero draft cost for siblings.
    fn marginal_node_ms(
        &self,
        cur_n: usize,
        cur_n_eff: f32,
        is_sibling: bool,
        needs_draft: bool,
    ) -> f32 {
        let v_ms = self.marginal_verify_ms(cur_n, cur_n_eff, is_sibling);
        if needs_draft {
            v_ms + self.mtp_draft_ms()
        } else {
            v_ms
        }
    }

    /// Expected throughput delta (`tok/ms`) from adding a node with acceptance probability `cum_p`.
    #[allow(clippy::too_many_arguments)]
    fn marginal_value_gain(
        &self,
        exp_tokens: f32,
        exp_ms: f32,
        cur_n: usize,
        cur_n_eff: f32,
        cum_p: f32,
        is_sibling: bool,
        needs_draft: bool,
    ) -> f32 {
        let base_ms = exp_ms.max(1e-3);
        let cur_rate = exp_tokens / base_ms;
        let m_ms = self.marginal_node_ms(cur_n, cur_n_eff, is_sibling, needs_draft);
        let new_rate = (exp_tokens + cum_p) / (base_ms + m_ms);
        new_rate - cur_rate
    }

    fn catchup_ms(&self) -> f32 {
        self.catchup_per_token
            .unwrap_or_else(|| self.mtp_draft_ms() * 0.25)
    }

    fn best_mtp(&self, cum_accept: &[f32; 4], cap: usize) -> (usize, f32) {
        let cap = cap
            .min(cum_accept.len())
            .min(qwen4exp::mtp_graph::MAX_VERIFY - 1);
        if cap == 0 {
            return (0, 1.0 / (self.inner.predict_verify_ms(1) as f32).max(1e-3));
        }
        let d_ms = self.mtp_draft_ms();
        let mut best_k = 1usize;
        let mut best_tps = 0.0f32;
        let mut expected = 1.0f32;
        for k in 1..=cap {
            expected += cum_accept[k - 1];
            let cost = (self.inner.predict_verify_ms(k + 1) as f32)
                + d_ms * (k as f32)
                + (expected - 1.) * self.catchup_ms();
            let tps = expected / cost.max(1e-3);
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        (best_k, best_tps)
    }

    /// Choose the optimal PromptLookup draft length `2..=pl_max` maximizing `E[tokens] / V(l + 1)`.
    fn best_pl(&self, pl_max: usize, pl_hit_ewma: f32) -> Option<usize> {
        let cap = pl_max.min(qwen4exp::mtp_graph::MAX_VERIFY.saturating_sub(1));
        if cap < 2 {
            return None;
        }
        let eff_hit = pl_hit_ewma.clamp(0.70, 0.98);
        let mut best_l = 2usize;
        let mut best_tps = 0.0f32;
        for l in 2..=cap {
            let pl_expected = 1.0 + (l as f32) * eff_hit;
            let tps = pl_expected / (self.inner.predict_verify_ms(l + 1) as f32).max(1e-3);
            if tps >= best_tps {
                best_tps = tps;
                best_l = l;
            }
        }
        Some(best_l)
    }
}

/// O(1) multi-occurrence prompt-lookup N-gram drafter (stores up to 4 recent positions per key and
/// picks the candidate with the longest exact left-context match up to 12 tokens back), plus a
/// persistent 32K-token cross-turn 5-gram history ring that survives `reset()`.
/// Proposes up to `PL_MAX_DEPTH` tokens without a neural draft call.
struct PromptLookup {
    sources: sources::Sources,
    race: native_sam::Race,
    native_sam: Option<model::dflash::SuffixAutomaton>,
    toks: Vec<u32>,
    idx5: HashMap<u64, [u32; 4]>,
    idx4: HashMap<u64, [u32; 4]>,
    idx3: HashMap<u64, [u32; 4]>,
    history_owner: Option<crate::workspace_sam::WorkspaceSamKey>,
    hist_toks: Vec<u32>,
    hist_idx5: HashMap<u64, [u32; 4]>,
    hit_ewma: f32,
    cooldown: u8,
}

// Copy-only rounds need room for native copies (four tokens) or n-grams
// (two). A smaller ceiling can leave the controller without any observations.
fn adaptive_min_width(has_neural: bool, has_vtcm: bool) -> usize {
    if has_neural || has_vtcm {
        1
    } else {
        4
    }
}

impl PromptLookup {
    fn new() -> Self {
        Self {
            sources: Default::default(),
            race: Default::default(),
            native_sam: None,
            toks: Vec::new(),
            idx5: HashMap::new(),
            idx4: HashMap::new(),
            idx3: HashMap::new(),
            history_owner: None,
            hist_toks: Vec::new(),
            hist_idx5: HashMap::new(),
            hit_ewma: 0.0,
            cooldown: 0,
        }
    }

    #[inline]
    fn record(map: &mut HashMap<u64, [u32; 4]>, key: u64, pos: u32) {
        match map.get_mut(&key) {
            Some(slots) => {
                if slots[0] != pos {
                    slots[3] = slots[2];
                    slots[2] = slots[1];
                    slots[1] = slots[0];
                    slots[0] = pos;
                }
            }
            None => {
                map.insert(key, [pos, u32::MAX, u32::MAX, u32::MAX]);
            }
        }
    }

    #[inline]
    fn best_match(
        buf: &[u32],
        limit: usize,
        cur_toks: &[u32],
        cur_tok: u32,
        slots: &[u32; 4],
        gram: usize,
        cap: usize,
    ) -> Option<(usize, usize, usize)> {
        let cn = cur_toks.len();
        let mut best: Option<(usize, usize, usize)> = None; // (left_ctx_len, take, end)
        for &end_u32 in slots {
            if end_u32 == u32::MAX {
                break;
            }
            let end = end_u32 as usize;
            if end < gram || end + 2 > limit {
                continue;
            }
            if buf[end - 1] != cur_tok {
                continue;
            }
            let mut ok = true;
            for j in 1..gram {
                if buf[end - 1 - j] != cur_toks[cn - j] {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            // Count usable continuation tokens (stopping at cross-turn u32::MAX sentinels).
            let max_take = cap.min(limit - end);
            let mut take = 0usize;
            while take < max_take && buf[end + take] != u32::MAX {
                take += 1;
            }
            if take < 2 {
                continue;
            }
            // Measure extended exact left-context match (up to 12 tokens back) to disambiguate
            // repeated code/prose patterns like `pub fn ` or `let `.
            let max_back = 12usize.min(end).min(cn + 1);
            let mut lmatch = gram;
            while lmatch < max_back
                && buf[end - 1 - lmatch] != u32::MAX
                && buf[end - 1 - lmatch] == cur_toks[cn - lmatch]
            {
                lmatch += 1;
            }
            let score = (lmatch, take, end);
            if best.is_none_or(|b| score > b) {
                best = Some(score);
            }
        }
        best.map(|(matched, take, end)| (end, take, matched))
    }

    #[inline]
    fn pack5(a: u32, b: u32, c: u32, d: u32, e: u32) -> u64 {
        let mut h = Self::pack4(a, b, c, d);
        h = h.rotate_left(23).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^ (e as u64)
    }

    #[inline]
    fn pack4(a: u32, b: u32, c: u32, d: u32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = h.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= (c as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        h = h.rotate_left(31).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^ (d as u64)
    }

    #[inline]
    fn pack3(a: u32, b: u32, c: u32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = h.rotate_left(29).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^ (c as u64)
    }

    /// The fallback 5-gram archive must obey the same scope as WorkspaceSam.
    /// On a switch, forget both the archive and its possible source. The engine
    /// reconstructs live indexes from the matched context before verification.
    fn bind_history(&mut self, scope: Option<&crate::workspace_sam::WorkspaceSamScope>) -> bool {
        let key = scope
            .map(|s| &s.key)
            .filter(|k| k.scope_key != crate::workspace_sam::DEFAULT_SCOPE_KEY);
        if self.history_owner.as_ref() == key {
            if key.is_none() && !self.hist_toks.is_empty() {
                self.hist_toks.clear();
                self.hist_idx5.clear();
            }
            return false;
        }
        self.sources.reset();
        self.history_owner = key.cloned();
        self.hist_toks.clear();
        self.hist_idx5.clear();
        self.toks.clear();
        true
    }

    fn archive_to_history(&mut self) {
        if self.toks.len() < 7 {
            return;
        }
        // Append a sentinel boundary (`u32::MAX`) so cross-turn 5-grams never span two unrelated turns.
        if !self.hist_toks.is_empty() {
            self.hist_toks.push(u32::MAX);
        }
        let start = self.hist_toks.len();
        self.hist_toks.extend_from_slice(&self.toks);
        let n = self.hist_toks.len();
        if n > PL_HISTORY_COMPACT {
            let drop_n = n - PL_HISTORY_CAP;
            self.hist_toks.drain(..drop_n);
            self.hist_idx5.clear();
            let hn = self.hist_toks.len();
            if hn >= 7 {
                for end in 5..=hn - 2 {
                    let s = &self.hist_toks[end - 5..end];
                    if s.contains(&u32::MAX) || self.hist_toks[end] == u32::MAX {
                        continue;
                    }
                    Self::record(
                        &mut self.hist_idx5,
                        Self::pack5(s[0], s[1], s[2], s[3], s[4]),
                        end as u32,
                    );
                }
            }
        } else if n >= start + 7 {
            for end in (start + 5)..=(n - 2) {
                let s = &self.hist_toks[end - 5..end];
                if s.contains(&u32::MAX) || self.hist_toks[end] == u32::MAX {
                    continue;
                }
                Self::record(
                    &mut self.hist_idx5,
                    Self::pack5(s[0], s[1], s[2], s[3], s[4]),
                    end as u32,
                );
            }
        }
    }

    fn clear(&mut self) {
        self.archive_to_history();
        self.sources.ready = None;
        if let Some(sam) = &mut self.native_sam {
            sam.reset();
        }
        self.toks.clear();
        self.idx5.clear();
        self.idx4.clear();
        self.idx3.clear();
        self.hit_ewma = 0.0;
        self.cooldown = 0;
    }

    fn push(&mut self, t: u32) {
        self.sources.ready = None;
        self.sources.learn(&self.toks, t);
        if let Some(sam) = &mut self.native_sam {
            sam.extend(t);
        }
        self.toks.push(t);
        let n = self.toks.len();
        // Delay indexing by 2 tokens so every indexed end position has >= 2 continuation tokens.
        if n >= 5 {
            let end = n - 2;
            Self::record(
                &mut self.idx3,
                Self::pack3(self.toks[end - 3], self.toks[end - 2], self.toks[end - 1]),
                end as u32,
            );
            if n >= 6 {
                Self::record(
                    &mut self.idx4,
                    Self::pack4(
                        self.toks[end - 4],
                        self.toks[end - 3],
                        self.toks[end - 2],
                        self.toks[end - 1],
                    ),
                    end as u32,
                );
            }
            if n >= 7 {
                Self::record(
                    &mut self.idx5,
                    Self::pack5(
                        self.toks[end - 5],
                        self.toks[end - 4],
                        self.toks[end - 3],
                        self.toks[end - 2],
                        self.toks[end - 1],
                    ),
                    end as u32,
                );
            }
        }
    }

    fn extend(&mut self, tokens: &[u32]) {
        self.toks.reserve(tokens.len());
        for &t in tokens {
            self.push(t);
        }
    }

    fn truncate(&mut self, len: usize) {
        if len < self.toks.len() {
            self.sources.rewind(&self.toks[..len]);
        }
        if len == 0 {
            self.clear();
        } else if len < self.toks.len() {
            self.toks.truncate(len);
            if let Some(sam) = &mut self.native_sam {
                sam.rewind(len);
            }
        }
    }

    fn rebuild(&mut self, tokens: &[u32]) {
        self.clear();
        self.extend(tokens);
    }

    fn native_copies(
        &self,
        pos: usize,
        anchor: u32,
        cap: usize,
        scope: Option<&crate::workspace_sam::WorkspaceSamScope>,
        lex: &crate::workspace_sam::Lexicon,
        width: CopyWidth,
    ) -> [Option<native_sam::Copy>; 2] {
        let wide_greedy = width != CopyWidth::Standard;
        let Some(sam) = self
            .native_sam
            .as_ref()
            .filter(|s| s.len() == pos && cap >= 4)
        else {
            return [None, None];
        };
        let mut out = Vec::new();
        let local = self
            .sources
            .ready
            .filter(|(winner, h)| {
                wide_greedy && *winner == anchor && h.source == sources::Source::Local
            })
            .map(|(_, h)| {
                out.extend_from_slice(h.tokens(cap));
                h.matched
            })
            .or_else(|| sam.try_draft_with_match_len(anchor, 4, 4, cap, &mut out))
            .map(|len| {
                out.truncate(match len {
                    5..=7 if width == CopyWidth::ResidentCpu && sched::calibrated_x_plus() => 15,
                    4..=7 => PL_MAX_DEPTH,
                    // A long local match can fill a linear graph even on
                    // the first round after restoring a prompt snapshot.
                    8.. if width == CopyWidth::ResidentCpu && sched::calibrated_x_plus() => 24,
                    64.. if width == CopyWidth::Metal => 24,
                    _ if self.hit_ewma < 0.8 => 15,
                    _ => 24,
                });
                self.race.candidate(0, len, out)
            });
        let workspace = scope.and_then(|scope| {
            let mut tail = [0; crate::workspace_sam::SAM_QUERY_WINDOW];
            let len = build_workspace_sam_tail(&self.toks, anchor, &mut tail);
            let tail = &tail[..len];
            let mut hint = scope
                .query_tree_branches(tail, 6, 2, cap)
                .into_iter()
                .find(|(_, v)| v.len() >= 4);
            if hint.is_none() && scope.has_prior() {
                let mut v = Vec::new();
                if scope.try_draft_min_avail(tail, 6, 4, cap, &mut v) {
                    hint = Some((6, v));
                }
            }
            hint.or_else(|| scope.slot_hint(lex, tail, cap))
                .map(|(l, v)| self.race.workspace(l, v, wide_greedy))
        });
        [local, workspace]
    }

    #[cfg(test)]
    fn native_copy(
        &self,
        pos: usize,
        anchor: u32,
        cap: usize,
        scope: Option<&crate::workspace_sam::WorkspaceSamScope>,
    ) -> Option<Vec<i32>> {
        let mut copies = self.native_copies(
            pos,
            anchor,
            cap,
            scope,
            &Default::default(),
            CopyWidth::Standard,
        );
        native_sam::Race::gate(&mut copies, None);
        copies
            .into_iter()
            .flatten()
            .next()
            .map(|c| c.tokens.into_iter().map(|t| t as i32).collect())
    }

    #[cfg(test)]
    fn propose(&mut self, cur_tok: u32, max_k: usize) -> Vec<i32> {
        self.propose_matched(cur_tok, max_k).0
    }

    fn propose_matched(&mut self, cur_tok: u32, max_k: usize) -> (Vec<i32>, usize) {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return (Vec::new(), 0);
        }
        let n = self.toks.len();
        if max_k < 2 || n < 4 {
            return (Vec::new(), 0);
        }
        // Always try 5-gram first (virtually zero false positives in fresh prose/code).
        let cap5 = if self.hit_ewma >= 0.35 {
            max_k
        } else {
            max_k.min(4)
        };
        let key5 = Self::pack5(
            self.toks[n - 4],
            self.toks[n - 3],
            self.toks[n - 2],
            self.toks[n - 1],
            cur_tok,
        );
        if let Some(slots) = self.idx5.get(&key5) {
            if let Some((end, take, matched)) =
                Self::best_match(&self.toks, n, &self.toks, cur_tok, slots, 5, cap5)
            {
                return (
                    self.toks[end..end + take]
                        .iter()
                        .map(|&t| t as i32)
                        .collect(),
                    matched,
                );
            }
        }
        // Unlock 4-gram and 3-gram once inside an active copy/edit/RAG region.
        if self.hit_ewma >= 0.35 {
            let key4 = Self::pack4(
                self.toks[n - 3],
                self.toks[n - 2],
                self.toks[n - 1],
                cur_tok,
            );
            if let Some(slots) = self.idx4.get(&key4) {
                if let Some((end, take, matched)) =
                    Self::best_match(&self.toks, n, &self.toks, cur_tok, slots, 4, max_k)
                {
                    return (
                        self.toks[end..end + take]
                            .iter()
                            .map(|&t| t as i32)
                            .collect(),
                        matched,
                    );
                }
            }
        }
        if self.hit_ewma >= 0.55 {
            let key3 = Self::pack3(self.toks[n - 2], self.toks[n - 1], cur_tok);
            if let Some(slots) = self.idx3.get(&key3) {
                if let Some((end, take, matched)) =
                    Self::best_match(&self.toks, n, &self.toks, cur_tok, slots, 3, max_k)
                {
                    return (
                        self.toks[end..end + take]
                            .iter()
                            .map(|&t| t as i32)
                            .collect(),
                        matched,
                    );
                }
            }
        }
        // Cross-turn fallback: strict 5-gram match against recent archived session turns.
        if let Some(slots) = self.hist_idx5.get(&key5) {
            if let Some((end, take, matched)) = Self::best_match(
                &self.hist_toks,
                self.hist_toks.len(),
                &self.toks,
                cur_tok,
                slots,
                5,
                cap5,
            ) {
                return (
                    self.hist_toks[end..end + take]
                        .iter()
                        .map(|&t| t as i32)
                        .collect(),
                    matched,
                );
            }
        }
        (Vec::new(), 0)
    }

    // Cold 3-grams are eligible only with a confident neural head. Check
    // them last so they cannot displace a longer cross-turn match.
    fn cold_tiny(&self, token: u32, cap: usize) -> Option<Vec<i32>> {
        let n = self.toks.len();
        if n < 2 || self.hit_ewma >= 0.55 {
            return None;
        }
        let key = Self::pack3(self.toks[n - 2], self.toks[n - 1], token);
        let slots = self.idx3.get(&key)?;
        let (end, take, matched) = Self::best_match(
            &self.toks,
            n,
            &self.toks,
            token,
            slots,
            3,
            cap.min(PL_MAX_DEPTH),
        )?;
        (matched <= 5).then(|| {
            self.toks[end..end + take]
                .iter()
                .map(|&id| id as i32)
                .collect()
        })
    }

    /// Non-mutating N-gram probe for Hybrid `SAM + N-gram + DFlash2` tree merging.
    /// Checks 5/4/3-grams in current session and 5-grams in cross-turn history without cooldown
    /// gating. Writes up to `max_k` continuation tokens into `out` and returns the matched gram
    /// order (`5`, `4`, `3`, or `0` on miss).
    fn propose_for_hybrid(&self, cur_tok: u32, max_k: usize, out: &mut Vec<u32>) -> usize {
        out.clear();
        let n = self.toks.len();
        if max_k == 0 || n < 2 {
            return 0;
        }
        if n >= 4 {
            let key5 = Self::pack5(
                self.toks[n - 4],
                self.toks[n - 3],
                self.toks[n - 2],
                self.toks[n - 1],
                cur_tok,
            );
            if let Some(slots) = self.idx5.get(&key5) {
                if let Some((end, take, _)) =
                    Self::best_match(&self.toks, n, &self.toks, cur_tok, slots, 5, max_k)
                {
                    out.extend_from_slice(&self.toks[end..end + take]);
                    return 5;
                }
            }
            if let Some(slots) = self.hist_idx5.get(&key5) {
                if let Some((end, take, _)) = Self::best_match(
                    &self.hist_toks,
                    self.hist_toks.len(),
                    &self.toks,
                    cur_tok,
                    slots,
                    5,
                    max_k,
                ) {
                    out.extend_from_slice(&self.hist_toks[end..end + take]);
                    return 5;
                }
            }
        }
        if n >= 3 {
            let key4 = Self::pack4(
                self.toks[n - 3],
                self.toks[n - 2],
                self.toks[n - 1],
                cur_tok,
            );
            if let Some(slots) = self.idx4.get(&key4) {
                if let Some((end, take, _)) =
                    Self::best_match(&self.toks, n, &self.toks, cur_tok, slots, 4, max_k)
                {
                    out.extend_from_slice(&self.toks[end..end + take]);
                    return 4;
                }
            }
        }
        let key3 = Self::pack3(self.toks[n - 2], self.toks[n - 1], cur_tok);
        if let Some(slots) = self.idx3.get(&key3) {
            if let Some((end, take, _)) =
                Self::best_match(&self.toks, n, &self.toks, cur_tok, slots, 3, max_k)
            {
                out.extend_from_slice(&self.toks[end..end + take]);
                return 3;
            }
        }
        0
    }

    fn observe(&mut self, proposed: usize, accepted: usize) {
        if proposed > 0 {
            let rate = (accepted as f32) / (proposed as f32);
            self.hit_ewma = 0.65 * self.hit_ewma + 0.35 * rate;
            if accepted == 0 {
                self.cooldown = 4;
            }
        }
    }
}

const MTP_CATCHUP_CHUNK: usize = 1024;
const MTP_TREE_MAX_NODES: usize = 8;
const MTP_TREE_TOPK: usize = 3;
const MTP_SPARSE_SUPPORT: usize = 8; // maximum exposed by mtp_step_topk

/// Tracks the active speculative verify rewind window (`last_len` and committed tree path).
/// Any non-speculative engine mutation (`prefill`, `decode`, `reset`, `restore`, `load_state`)
/// or the start of a new speculative cycle invalidates the window so a stale `spec_rewind` is a
/// safe no-op rather than calling `fg_rewind` with `!p.rewind_ok` and dropping session state.
struct SpecRewindWindow {
    last_len: usize,
    full_rows: bool,
    last_path: [usize; qwen4exp::mtp_graph::MAX_VERIFY],
}

impl SpecRewindWindow {
    fn new() -> Self {
        Self {
            last_len: 0,
            full_rows: false,
            last_path: [0; qwen4exp::mtp_graph::MAX_VERIFY],
        }
    }

    #[inline]
    fn invalidate(&mut self) {
        self.last_len = 0;
    }

    #[inline]
    fn record_commit(&mut self, commit_m: usize, path: &[i32]) {
        debug_assert!(commit_m <= self.last_path.len() && commit_m <= path.len());
        for (dst, &src) in self.last_path[..commit_m].iter_mut().zip(&path[..commit_m]) {
            *dst = src as usize;
        }
        self.last_len = commit_m;
    }

    /// If `keep` is strictly inside `(0, last_len)`, returns `Some((drop_n, keep_node_idx))`.
    /// Otherwise returns `None` (no-op: nothing to rewind, must not call `fg_rewind`).
    #[inline]
    fn plan_rewind(&self, keep: usize) -> Option<(usize, usize)> {
        if keep == 0 || keep >= self.last_len {
            return None;
        }
        Some((self.last_len - keep, self.last_path[keep - 1]))
    }

    #[inline]
    fn complete_rewind(&mut self, keep: usize) {
        self.last_len = keep;
    }

    #[inline]
    fn node_at(&self, r: usize) -> usize {
        self.last_path[r]
    }
}

struct Qwen4Mtp {
    calibration: spec_tree::Calibration,
    budget: Option<usize>,
    trace_tree: bool,
    price_resident_tree: bool,
    h_dim: usize,
    depth: usize,
    max_depth: usize,
    pending_h: Vec<f32>,
    h_in: Vec<f32>,
    synced: bool,
    pending_catchup: Option<(usize, Vec<i32>, Vec<f32>)>,
    last_toks: Vec<i32>,
    h_tree: Vec<f32>,
    h_batch_in: Vec<f32>,
    h_batch_out: Vec<f32>,
    cum_accept: [f32; 4],
}

#[test]
fn failed_mtp_window_discards_deferred_rows() {
    let mut m = Qwen4Mtp::new(1, 1, 1);
    m.pending_catchup = Some((0, vec![1], vec![0.]));
    m.invalidate();
    assert!(!m.synced && m.pending_catchup.is_none());
}

impl Qwen4Mtp {
    fn invalidate(&mut self) {
        self.synced = false;
        self.pending_catchup = None;
    }

    fn new(h_dim: usize, depth: usize, max_depth: usize) -> Self {
        let budget = spec_tree::budget();
        let slots = if budget.is_some() {
            10
        } else {
            MTP_TREE_MAX_NODES
        };
        Self {
            h_dim,
            calibration: Default::default(),
            budget,
            trace_tree: std::env::var_os("OXE_MTP_TREE_TRACE").is_some(),
            price_resident_tree: budget.is_some()
                && std::env::var("OXE_MTP_TREE_RESIDENT").as_deref() == Ok("1"),
            depth: depth.clamp(1, max_depth),
            max_depth,
            pending_h: vec![0.0; h_dim],
            h_in: vec![0.0; h_dim],
            synced: true,
            pending_catchup: None,
            last_toks: Vec::new(),
            h_tree: vec![0.0; slots * h_dim],
            h_batch_in: vec![0.0; 3 * h_dim],
            h_batch_out: vec![0.0; 3 * h_dim],
            cum_accept: MTP_CUM_PRIOR,
        }
    }

    /// Save only the committed path. Each token receives its *parent's*
    /// target residual. The draft root, when run, already wrote its exact cell.
    fn commit_path(
        &mut self,
        pos: usize,
        tokens: &[i32],
        path: &[i32],
        hidden: &[f32],
        ran_root: bool,
    ) {
        debug_assert_eq!(tokens.len(), path.len());
        let h = self.h_dim;
        let row = |i: usize| &hidden[path[i] as usize * h..][..h];
        let skip = usize::from(ran_root);
        if self.synced && tokens.len() > skip {
            let (start, ids, hh) = self
                .pending_catchup
                .get_or_insert_with(|| (pos + skip, Vec::new(), Vec::new()));
            debug_assert_eq!(*start + ids.len(), pos + skip);
            ids.extend_from_slice(&tokens[skip..]);
            hh.reserve((tokens.len() - skip) * h);
            for i in skip..tokens.len() {
                hh.extend_from_slice(if i == 0 { &self.pending_h } else { row(i - 1) });
            }
        }
        self.pending_h.copy_from_slice(row(path.len() - 1));
        self.last_toks.clear();
        self.last_toks.extend_from_slice(tokens);
    }

    fn trim_deferred(&mut self, cur_pos: usize, drop_n: usize) -> bool {
        let Some((pos, ids, hh)) = &mut self.pending_catchup else {
            return false;
        };
        if *pos + ids.len() != cur_pos || ids.len() < drop_n {
            return false;
        }
        ids.truncate(ids.len() - drop_n);
        hh.truncate(ids.len() * self.h_dim);
        if ids.is_empty() {
            self.pending_catchup = None;
        }
        true
    }

    #[cfg(test)]
    fn effective_depth(&self, cap: usize, cost: &Qwen4SpecCost) -> usize {
        cost.best_mtp(&self.cum_accept, cap).0
    }

    #[expect(clippy::needless_range_loop)]
    fn observe(&mut self, drafted: usize, accepted: usize) {
        let d = drafted.min(self.cum_accept.len());
        for i in 0..d {
            let y = if i < accepted { 1.0f32 } else { 0.0f32 };
            self.cum_accept[i] = 0.85 * self.cum_accept[i] + 0.15 * y;
        }
        // Gently drift unexercised deeper lanes back toward prior so easy regions re-unlock depth.
        for i in d..self.cum_accept.len() {
            self.cum_accept[i] = 0.98 * self.cum_accept[i] + 0.02 * MTP_CUM_PRIOR[i];
        }
    }
}

const DFLASH2_DEFAULT_HOT_PREFIX: usize = 32_768;
const DFLASH2_HOT_DYN_CAP: usize = 2_048;

/// Adaptive zero-copy hot-vocab prefix + 2K prompt-union tracker for `DFlash2Vocab::Full`
/// `ExternalLmHead` (`OXE_DFLASH2_HOT_PREFIX=16384` default; `0`/`full` disables).
///
/// In Qwen4's BPE vocabulary, token IDs `0..16384` are the 16K highest-frequency byte/English/code
/// tokens (covering ~90-97% of Latin/code text) and lie contiguously at offset 0 of the repacked
/// `output.weight` (`~28 MiB` vs `417 MiB` = `15x` less draft LM-head DRAM, `-27 MiB`/draft vs 32K,
/// zero extra RAM!). Any prompt/output token `>= 16384` is tracked in a 2K prompt-union ring (and
/// drafted via Hybrid SAM+N-gram), while multilingual/CJK sessions with >10% high-ID tokens
/// automatically widen the active prefix (`16K -> 32K -> 64K -> 128K -> full`).
#[derive(Clone, Debug)]
struct DFlash2HotVocab {
    base_prefix: usize, // 0 = disabled (always full)
    active_prefix: usize,
    total_vocab: usize,
    dyn_union: Vec<u32>,
    dyn_set: HashSet<u32>,
    dyn_cursor: usize,
    total_obs: u64,
    high_obs: u64,
    high_ewma: f32,
}

impl DFlash2HotVocab {
    fn from_env(total_vocab: usize) -> Self {
        let base = match std::env::var("OXE_DFLASH2_HOT_PREFIX") {
            Ok(v) => {
                let s = v.trim().to_ascii_lowercase();
                if s.is_empty() {
                    DFLASH2_DEFAULT_HOT_PREFIX
                } else if matches!(s.as_str(), "0" | "full" | "off" | "false" | "no") {
                    0
                } else {
                    s.parse::<usize>().unwrap_or(DFLASH2_DEFAULT_HOT_PREFIX)
                }
            }
            Err(_) => DFLASH2_DEFAULT_HOT_PREFIX,
        };
        Self::new(base, total_vocab)
    }

    fn new(base_prefix: usize, total_vocab: usize) -> Self {
        let aligned = if base_prefix == 0 || base_prefix >= total_vocab {
            0
        } else {
            ((base_prefix + 7) & !7).min(total_vocab & !7)
        };
        let active = if aligned == 0 { total_vocab } else { aligned };
        Self {
            base_prefix: aligned,
            active_prefix: active,
            total_vocab,
            dyn_union: Vec::with_capacity(DFLASH2_HOT_DYN_CAP.min(256)),
            dyn_set: HashSet::new(),
            dyn_cursor: 0,
            total_obs: 0,
            high_obs: 0,
            high_ewma: 0.0,
        }
    }

    fn reset(&mut self) {
        self.active_prefix = if self.base_prefix == 0 {
            self.total_vocab
        } else {
            self.base_prefix
        };
        self.dyn_union.clear();
        self.dyn_set.clear();
        self.dyn_cursor = 0;
        self.total_obs = 0;
        self.high_obs = 0;
        self.high_ewma = 0.0;
    }

    fn observe(&mut self, toks: &[u32]) {
        if self.base_prefix == 0 || toks.is_empty() {
            return;
        }
        let mut batch_high = 0u64;
        for &tok in toks {
            let t = tok as usize;
            if t >= self.total_vocab {
                continue;
            }
            self.total_obs = self.total_obs.saturating_add(1);
            if t >= self.base_prefix && !self.dyn_set.contains(&tok) {
                if self.dyn_union.len() < DFLASH2_HOT_DYN_CAP {
                    self.dyn_union.push(tok);
                    self.dyn_set.insert(tok);
                } else {
                    let old = self.dyn_union[self.dyn_cursor];
                    self.dyn_set.remove(&old);
                    self.dyn_union[self.dyn_cursor] = tok;
                    self.dyn_set.insert(tok);
                    self.dyn_cursor = (self.dyn_cursor + 1) % DFLASH2_HOT_DYN_CAP;
                }
            }
            if t >= self.active_prefix {
                self.high_obs = self.high_obs.saturating_add(1);
                batch_high += 1;
            }
        }
        let batch_rate = batch_high as f32 / toks.len() as f32;
        if self.total_obs <= toks.len() as u64 {
            self.high_ewma = batch_rate;
        } else {
            self.high_ewma = 0.85 * self.high_ewma + 0.15 * batch_rate;
        }
        // Automatically widen prefix for CJK / multilingual / high-ID-heavy prompts (>10% miss rate).
        if self.total_obs >= 16 && self.active_prefix < self.total_vocab {
            let global_rate = self.high_obs as f32 / self.total_obs as f32;
            if self.high_ewma > 0.10 || global_rate > 0.12 {
                let next = (self.active_prefix.saturating_mul(2)).min(self.total_vocab);
                self.active_prefix = (next & !7).max(self.active_prefix);
                if self.active_prefix + 8 >= self.total_vocab {
                    self.active_prefix = self.total_vocab;
                }
                // Reset miss EWMA for the newly widened prefix so further widening requires misses
                // above the new threshold.
                self.high_ewma = 0.0;
                self.high_obs = 0;
                self.total_obs = 0;
            }
        }
    }

    #[inline]
    fn active_rows(&self, ext_rows: usize) -> usize {
        if self.base_prefix == 0 {
            ext_rows
        } else {
            self.active_prefix.min(ext_rows) & !7
        }
    }

    #[inline]
    #[cfg(test)]
    fn dyn_union_len(&self) -> usize {
        self.dyn_union.len()
    }
}

fn dflash2_hybrid_tree_from_env() -> bool {
    match std::env::var("OXE_DFLASH2_HYBRID_TREE") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// Source of a history-backed candidate chain merged into DFlash2's candidate / verify tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HybridHintSource {
    /// Suffix Automaton exact suffix match of length `>= min_match_tier` (`2`, `3`, or `4+`).
    Sam { min_match_tier: usize },
    /// PromptLookup N-gram match (`3`, `4`, or `5`-gram).
    Ngram { gram: usize },
    /// Ouroboros target-verified phrase continuation (`2` = bigram key, `1` = unigram key).
    #[cfg_attr(not(test), allow(dead_code))]
    Ouroboros { match_tier: usize },
    /// TokenRecycler MRU adjacency continuation.
    #[cfg_attr(not(test), allow(dead_code))]
    Recycled,
}

/// Unified verify tree holding up to `qwen4exp::mtp_graph::MAX_VERIFY` (16) topological nodes.
/// Emitted by exact Sequoia 2D Tree-DP ([`VerifyTree::from_selected`]) or explicit confidence
/// threshold filtering ([`VerifyTree::from_candidate_conf_thresh`]).
#[derive(Clone, Debug)]
struct VerifyTree {
    len: usize,
    tokens: [u32; qwen4exp::mtp_graph::MAX_VERIFY],
    parents: [i32; qwen4exp::mtp_graph::MAX_VERIFY],
    depth: [u8; qwen4exp::mtp_graph::MAX_VERIFY],
    survivals: [f32; qwen4exp::mtp_graph::MAX_VERIFY],
    raw_survivals: [f32; qwen4exp::mtp_graph::MAX_VERIFY],
}

impl Default for VerifyTree {
    fn default() -> Self {
        Self {
            len: 0,
            tokens: [0; qwen4exp::mtp_graph::MAX_VERIFY],
            parents: [-1; qwen4exp::mtp_graph::MAX_VERIFY],
            depth: [0; qwen4exp::mtp_graph::MAX_VERIFY],
            survivals: [0.0; qwen4exp::mtp_graph::MAX_VERIFY],
            raw_survivals: [0.0; qwen4exp::mtp_graph::MAX_VERIFY],
        }
    }
}

impl VerifyTree {
    fn from_selected(sel: &model::dflash::SelectedTree) -> Self {
        let mut out = Self::default();
        let n = sel.len.min(qwen4exp::mtp_graph::MAX_VERIFY);
        out.len = n;
        out.tokens[..n].copy_from_slice(&sel.tokens[..n]);
        out.parents[..n].copy_from_slice(&sel.parents[..n]);
        out.depth[..n].copy_from_slice(&sel.depth[..n]);
        out.survivals[..n].copy_from_slice(&sel.survivals[..n]);
        out.raw_survivals[..n].copy_from_slice(&sel.raw_survivals[..n]);
        out
    }

    /// Build a strictly topological + monotonically non-increasing `VerifyTree` (`<= max_nodes <= 16`)
    /// from a [`model::dflash::CandidateTree`] when an explicit `OXE_DFLASH2_CONF_THRESH > 0`
    /// override is configured. Keeps at least 2 nodes when `cand.len >= 2`.
    fn from_candidate_conf_thresh(
        cand: &model::dflash::CandidateTree,
        max_nodes: usize,
        conf_thresh: f32,
    ) -> Self {
        let cap = max_nodes.clamp(1, qwen4exp::mtp_graph::MAX_VERIFY);
        let n = cand.len.min(model::dflash::TREE_DP_MAX_CAND);
        let mut out = Self::default();
        if n == 0 {
            return out;
        }
        out.tokens[0] = cand.tokens[0];
        out.parents[0] = -1;
        out.depth[0] = 0;
        out.survivals[0] = 1.0;
        out.raw_survivals[0] = 1.0;
        out.len = 1;
        if n == 1 || cap == 1 {
            return out;
        }

        let mut placed = [false; model::dflash::TREE_DP_MAX_CAND];
        let mut cand_to_out = [-1i32; model::dflash::TREE_DP_MAX_CAND];
        placed[0] = true;
        cand_to_out[0] = 0;

        while out.len < cap {
            let mut best_u = None;
            let mut best_rs = f32::NEG_INFINITY;
            let mut best_d = u8::MAX;
            for u in 1..n {
                if placed[u] {
                    continue;
                }
                let p = cand.parents[u];
                if p < 0 || cand_to_out[p as usize] < 0 {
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
            if out.len >= 2 && best_rs < conf_thresh {
                break;
            }
            let par_out = cand_to_out[cand.parents[u] as usize];
            let rs = cand.raw_survivals[u];
            let idx = out.len;
            out.tokens[idx] = cand.tokens[u];
            out.parents[idx] = par_out;
            out.depth[idx] = out.depth[par_out as usize] + 1;
            out.raw_survivals[idx] = rs.min(out.raw_survivals[par_out as usize]);
            out.survivals[idx] = rs
                .min(out.survivals[idx - 1])
                .min(out.survivals[par_out as usize]);
            placed[u] = true;
            cand_to_out[u] = idx as i32;
            out.len = idx + 1;
        }
        out
    }

    #[cfg(test)]
    fn from_dflash2(tree: &model::dflash::DFlash2TreeDraft) -> Self {
        let mut out = Self::default();
        let n = tree.len.min(qwen4exp::mtp_graph::MAX_VERIFY);
        out.len = n;
        out.tokens[..n].copy_from_slice(&tree.tokens[..n]);
        out.parents[..n].copy_from_slice(&tree.parents[..n]);
        out.depth[..n].copy_from_slice(&tree.depth[..n]);
        out.survivals[..n].copy_from_slice(&tree.survivals[..n]);
        for i in 0..n {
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

    fn is_branching(&self) -> bool {
        (1..self.len).any(|i| self.parents[i] != (i as i32) - 1)
    }
}

/// Graft a history-backed continuation chain (WorkspaceSam, live SAM, PromptLookup N-gram,
/// Ouroboros, or TokenRecycler) into a [`model::dflash::CandidateTree`] (`<= max_nodes <= 32`)
/// before exact Sequoia 2D Tree-DP selection (`select_optimal_subtree_2d`).
///
/// Preserves strict topological ordering (`0 <= parents[i] < i`), duplicate-free siblings, and
/// parent-to-child monotonic `raw_survivals`, boosting shared prefixes without prematurely
/// evicting neural Block 1 / Block 2 branches.
fn merge_history_into_candidate_tree(
    cand: &mut model::dflash::CandidateTree,
    hint_toks: &[u32],
    source: HybridHintSource,
    max_nodes: usize,
) -> bool {
    let cap = max_nodes.clamp(1, model::dflash::TREE_DP_MAX_CAND);
    if cand.len == 0 || hint_toks.is_empty() || cap <= 1 {
        return false;
    }
    let wide = cap > model::dflash::DFLASH2_MAX_BLOCK;
    let (base_p, decay, max_graft) = match source {
        HybridHintSource::Sam { min_match_tier } if min_match_tier >= 4 => (
            0.90f32,
            0.92f32,
            (if wide { 8usize } else { 4usize }).min(cap - 1),
        ),
        HybridHintSource::Sam { min_match_tier: 3 } => (
            0.80f32,
            0.86f32,
            (if wide { 6usize } else { 4usize }).min(cap - 1),
        ),
        HybridHintSource::Sam { .. } => (
            0.68f32,
            0.80f32,
            (if wide { 4usize } else { 3usize }).min(cap - 1),
        ),
        HybridHintSource::Ngram { gram } if gram >= 5 => (
            0.85f32,
            0.88f32,
            (if wide { 6usize } else { 4usize }).min(cap - 1),
        ),
        HybridHintSource::Ngram { gram: 4 } => (0.74f32, 0.84f32, 3usize.min(cap - 1)),
        HybridHintSource::Ngram { .. } => (0.62f32, 0.78f32, 2usize.min(cap - 1)),
        HybridHintSource::Ouroboros { match_tier } if match_tier >= 2 => (
            0.74f32,
            0.85f32,
            (if wide { 5usize } else { 3usize }).min(cap - 1),
        ),
        HybridHintSource::Ouroboros { .. } => (
            0.52f32,
            0.78f32,
            (if wide { 3usize } else { 2usize }).min(cap - 1),
        ),
        HybridHintSource::Recycled => (
            0.48f32,
            0.72f32,
            (if wide { 3usize } else { 2usize }).min(cap - 1),
        ),
    };

    let mut cur = 0usize;
    let mut s_hint = base_p;
    let mut changed = false;
    let mut grafted = 0usize;

    for &tok in hint_toks {
        let mut found = None;
        for v in 1..cand.len {
            if cand.parents[v] == cur as i32 && cand.tokens[v] == tok {
                found = Some(v);
                break;
            }
        }
        if let Some(v) = found {
            let boosted = cand.raw_survivals[v]
                .max(s_hint)
                .min(cand.raw_survivals[cur]);
            if boosted > cand.raw_survivals[v] {
                cand.raw_survivals[v] = boosted;
                changed = true;
            }
            cur = v;
            s_hint *= decay;
            continue;
        }
        if grafted >= max_graft
            || cand.len >= cap
            || cand.depth[cur] as usize >= qwen4exp::mtp_graph::MAX_VERIFY - 1
        {
            break;
        }
        if let Some(idx) = cand.push(cur, tok, s_hint) {
            cur = idx;
            grafted += 1;
            changed = true;
            s_hint *= decay;
        } else {
            break;
        }
    }
    changed
}

/// Merge a SAM (`min>=2`), cross-turn `WorkspaceSam` (`min>=4`), or PromptLookup N-gram
/// continuation chain into a [`VerifyTree`] (`<= max_nodes <= MAX_VERIFY = 16`), keeping the
/// result strictly topological (`parents[i] < i`), strictly non-increasing in survival
/// (`survivals[0] >= survivals[1] >= ...`), and duplicate-free.
#[cfg(test)]
fn merge_history_into_verify_tree(
    tree: &mut VerifyTree,
    hint_toks: &[u32],
    source: HybridHintSource,
    max_nodes: usize,
) -> bool {
    const MAX_N: usize = qwen4exp::mtp_graph::MAX_VERIFY;
    let cap = max_nodes.clamp(1, MAX_N);
    if tree.len == 0 || hint_toks.is_empty() || cap <= 1 {
        return false;
    }
    let wide = cap > model::dflash::DFLASH2_MAX_BLOCK;
    let (base_p, decay, max_graft) = match source {
        HybridHintSource::Sam { min_match_tier } if min_match_tier >= 4 => (
            0.90f32,
            0.92f32,
            (if wide { 8usize } else { 4usize }).min(cap - 1),
        ),
        HybridHintSource::Sam { min_match_tier: 3 } => (
            0.80f32,
            0.86f32,
            (if wide { 6usize } else { 4usize }).min(cap - 1),
        ),
        HybridHintSource::Sam { .. } => (
            0.68f32,
            0.80f32,
            (if wide { 4usize } else { 3usize }).min(cap - 1),
        ),
        HybridHintSource::Ngram { gram } if gram >= 5 => (
            0.85f32,
            0.88f32,
            (if wide { 6usize } else { 4usize }).min(cap - 1),
        ),
        HybridHintSource::Ngram { gram: 4 } => (0.74f32, 0.84f32, 3usize.min(cap - 1)),
        HybridHintSource::Ngram { .. } => (0.62f32, 0.78f32, 2usize.min(cap - 1)),
        HybridHintSource::Ouroboros { match_tier } if match_tier >= 2 => (
            0.74f32,
            0.85f32,
            (if wide { 5usize } else { 3usize }).min(cap - 1),
        ),
        HybridHintSource::Ouroboros { .. } => (
            0.52f32,
            0.78f32,
            (if wide { 3usize } else { 2usize }).min(cap - 1),
        ),
        HybridHintSource::Recycled => (
            0.48f32,
            0.72f32,
            (if wide { 3usize } else { 2usize }).min(cap - 1),
        ),
    };

    let mut n = tree.len.min(cap);
    let mut toks = [0u32; MAX_N];
    let mut par = [-1i32; MAX_N];
    let mut dep = [0u8; MAX_N];
    let mut surv = [0.0f32; MAX_N];
    let mut pinned = [false; MAX_N];
    toks[..n].copy_from_slice(&tree.tokens[..n]);
    par[..n].copy_from_slice(&tree.parents[..n]);
    dep[..n].copy_from_slice(&tree.depth[..n]);
    surv[..n].copy_from_slice(&tree.survivals[..n]);
    pinned[0] = true;

    let mut cur = 0usize;
    let mut s_hint = base_p;
    let mut changed = false;
    let mut grafted = 0usize;

    for &tok in hint_toks {
        // Check if `cur` already has a child with `tok`.
        let mut found = None;
        for v in 1..n {
            if par[v] == cur as i32 && toks[v] == tok {
                found = Some(v);
                break;
            }
        }
        if let Some(v) = found {
            let boosted = surv[v].max(s_hint).min(surv[cur]);
            if boosted > surv[v] {
                surv[v] = boosted;
                changed = true;
            }
            pinned[v] = true;
            cur = v;
            s_hint *= decay;
            continue;
        }
        if grafted >= max_graft || dep[cur] as usize >= MAX_N - 1 {
            break;
        }
        let s_new = s_hint.min(surv[cur]);
        if n < cap {
            let idx = n;
            toks[idx] = tok;
            par[idx] = cur as i32;
            dep[idx] = dep[cur] + 1;
            surv[idx] = s_new;
            pinned[idx] = true;
            n += 1;
            cur = idx;
            grafted += 1;
            changed = true;
            s_hint *= decay;
        } else {
            // Find the lowest-survival unpinned leaf to evict (strictly lower survival than `s_new`).
            let mut has_child = [false; MAX_N];
            for v in 1..n {
                if par[v] >= 0 && (par[v] as usize) < n {
                    has_child[par[v] as usize] = true;
                }
            }
            let mut evict: Option<usize> = None;
            for v in 1..n {
                if pinned[v] || has_child[v] {
                    continue;
                }
                if surv[v] + 1e-4 < s_new
                    && evict.is_none_or(|e| surv[v] < surv[e] || (surv[v] == surv[e] && v > e))
                {
                    evict = Some(v);
                }
            }
            if let Some(ev) = evict {
                toks[ev] = tok;
                par[ev] = cur as i32;
                dep[ev] = dep[cur] + 1;
                surv[ev] = s_new;
                pinned[ev] = true;
                cur = ev;
                grafted += 1;
                changed = true;
                s_hint *= decay;
            } else {
                break;
            }
        }
    }

    if !changed {
        return false;
    }

    // Re-emit in canonical topological (`parents[i] < i`) + monotonically non-increasing survival order.
    let mut emitted = [false; MAX_N];
    let mut old_to_new = [-1i32; MAX_N];
    let mut out = VerifyTree::default();
    out.tokens[0] = toks[0];
    out.parents[0] = -1;
    out.depth[0] = 0;
    out.survivals[0] = 1.0;
    emitted[0] = true;
    old_to_new[0] = 0;
    let mut out_len = 1usize;

    while out_len < n {
        let mut best: Option<usize> = None;
        for v in 1..n {
            if emitted[v] {
                continue;
            }
            let pv = par[v];
            if pv < 0 || !emitted[pv as usize] {
                continue;
            }
            let take = match best {
                None => true,
                Some(b) => {
                    surv[v] > surv[b]
                        || (surv[v] == surv[b] && (dep[v] < dep[b] || (dep[v] == dep[b] && v < b)))
                }
            };
            if take {
                best = Some(v);
            }
        }
        let Some(v) = best else {
            break;
        };
        let new_par = old_to_new[par[v] as usize];
        out.tokens[out_len] = toks[v];
        out.parents[out_len] = new_par;
        out.depth[out_len] = out.depth[new_par as usize] + 1;
        out.survivals[out_len] = surv[v]
            .min(out.survivals[new_par as usize])
            .min(out.survivals[out_len - 1]);
        emitted[v] = true;
        old_to_new[v] = out_len as i32;
        out_len += 1;
    }
    out.len = out_len;
    *tree = out;
    true
}

/// Build the trailing context slice `[..., anchor]` for `WorkspaceSam` queries without heap allocation.
#[inline]
pub(crate) fn build_workspace_sam_tail(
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

/// Graft zero-draft-cost history hints (`live SAM min>=2`, cross-turn `WorkspaceSam min>=4`,
/// `PromptLookup N-gram gram>=3`, `OuroborosPool`, and `TokenRecycler`) into `cand` (`<= cap`).
/// Shared by both `DraftArm::CheapTree` (0.00 ms neural draft) and `DraftArm::NeuralPlusHints`.
#[allow(clippy::too_many_arguments)]
fn graft_cheap_hints_into_candidate_tree(
    sam: &model::dflash::SuffixAutomaton,
    sam_enabled: bool,
    sam_len_matches_pos: bool,
    sam_scope: Option<&crate::workspace_sam::WorkspaceSamScope>,
    lookup: &PromptLookup,
    ouroboros: &model::dflash::OuroborosPool,
    recycler: &model::dflash::TokenRecycler,
    prev_tok: Option<u32>,
    token: u32,
    tail_slice: &[u32],
    sam_max_draft: usize,
    cand_cap: usize,
    draft_buf: &mut Vec<u32>,
    cand: &mut model::dflash::CandidateTree,
) -> bool {
    let mut grafted = false;
    let live_sam_hits = if sam_enabled && sam_len_matches_pos {
        model::dflash::merge_sam_into_candidate_tree(sam, token, 2, cand_cap, cand)
    } else {
        0
    };
    if live_sam_hits > 0 {
        grafted = true;
    } else if sam_enabled {
        let ws_branches = sam_scope
            .map(|scope| scope.query_tree_branches(tail_slice, 4, 2, sam_max_draft))
            .unwrap_or_default();
        if !ws_branches.is_empty() {
            for (match_len, branch) in &ws_branches {
                if merge_history_into_candidate_tree(
                    cand,
                    branch,
                    HybridHintSource::Sam {
                        min_match_tier: (*match_len).min(6),
                    },
                    cand_cap,
                ) {
                    grafted = true;
                }
            }
        } else {
            let gram = lookup.propose_for_hybrid(token, sam_max_draft, draft_buf);
            if gram >= 3
                && merge_history_into_candidate_tree(
                    cand,
                    draft_buf,
                    HybridHintSource::Ngram { gram },
                    cand_cap,
                )
            {
                grafted = true;
            }
        }
    } else {
        let gram = lookup.propose_for_hybrid(token, sam_max_draft, draft_buf);
        if gram >= 3
            && merge_history_into_candidate_tree(
                cand,
                draft_buf,
                HybridHintSource::Ngram { gram },
                cand_cap,
            )
        {
            grafted = true;
        }
    }
    if model::dflash::merge_recycled_into_candidate_tree(
        ouroboros, recycler, prev_tok, token, cand_cap, cand,
    ) > 0
    {
        grafted = true;
    }
    grafted
}

/// Arbitrate `0.00 ms` verbatim + indentation/skip-anchor re-anchored SAM bypass (`SAM-15`):
/// 1) exact live `sam` (`min_match`),
/// 2) exact cross-turn `WorkspaceSam` (`ws_min_match`),
/// 3) indentation-normalized suffix re-anchoring on live `sam` / `WorkspaceSam` (translating
///    subsequent indent tokens in the drafted continuation back to the new indent level),
/// 4) 1-token skip-anchor edit re-anchoring on live `sam` (identifier rename / 1-token edit).
///
/// Returns `Some((source, match_len, from_workspace))` on hit, `None` on miss.
#[allow(clippy::too_many_arguments)]
fn try_sam_bypass_reanchored(
    sam: &model::dflash::SuffixAutomaton,
    sam_len_matches_pos: bool,
    workspace_scope: Option<&crate::workspace_sam::WorkspaceSamScope>,
    indent_table: &model::dflash::IndentReanchorTable,
    tail_slice: &[u32],
    anchor: u32,
    min_match: usize,
    ws_min_match: usize,
    max_draft: usize,
    out: &mut Vec<u32>,
) -> Option<(model::dflash::LinearCopySource, usize, bool)> {
    out.clear();
    if max_draft < 4 {
        return None;
    }
    if sam_len_matches_pos {
        if let Some(ml) = sam.try_draft_with_match_len(anchor, min_match, 4, max_draft, out) {
            return Some((model::dflash::LinearCopySource::LiveSam, ml, false));
        }
    }
    if let Some(scope) = workspace_scope {
        let branches = scope.query_tree_branches(tail_slice, ws_min_match, 2, max_draft);
        if let Some((ml, branch)) = branches.into_iter().find(|(_, b)| b.len() >= 4) {
            out.extend_from_slice(&branch);
            return Some((model::dflash::LinearCopySource::WorkspaceSam, ml, true));
        }
        if scope.try_draft_min_avail(tail_slice, ws_min_match, 4, max_draft, out) {
            return Some((
                model::dflash::LinearCopySource::WorkspaceSam,
                ws_min_match,
                true,
            ));
        }
    }
    // Indentation-aware copy re-anchoring across live SAM & WorkspaceSam for warm code edits:
    // never lower live re-anchor below 5 tokens (or WorkspaceSam below 6) to avoid false hits.
    let reanchor_live_min = min_match.max(5);
    let reanchor_ws_min = ws_min_match.max(6);
    if !indent_table.is_empty() {
        let mut from_ws = false;
        if let Some((ml, _, _)) = indent_table.try_reanchor_tail(
            tail_slice,
            |alt_tail, draft_out| {
                if sam_len_matches_pos {
                    if let Some(m) = sam.try_draft_slice_with_match_len(
                        alt_tail,
                        reanchor_live_min,
                        4,
                        max_draft,
                        draft_out,
                    ) {
                        from_ws = false;
                        return Some(m);
                    }
                }
                if let Some(scope) = workspace_scope {
                    let br = scope.query_tree_branches(alt_tail, reanchor_ws_min, 2, max_draft);
                    if let Some((m, b)) = br.into_iter().find(|(_, b)| b.len() >= 4) {
                        draft_out.clear();
                        draft_out.extend_from_slice(&b);
                        from_ws = true;
                        return Some(m);
                    }
                    if scope.try_draft_min_avail(alt_tail, reanchor_ws_min, 4, max_draft, draft_out)
                    {
                        from_ws = true;
                        return Some(reanchor_ws_min);
                    }
                }
                None
            },
            out,
        ) {
            return Some((model::dflash::LinearCopySource::ReanchoredSam, ml, from_ws));
        }
    }
    // 1-token skip-anchor re-anchoring on live SAM requires strong structural framing
    // (`>= 3` left + `>= 2` right, `>= 6` total) to recover code-edit renames without false prose hits.
    if sam_len_matches_pos {
        let skip_min_total = min_match.max(6);
        if let Some(ml) = sam.try_draft_reanchored(anchor, 3, 2, skip_min_total, 4, max_draft, out)
        {
            return Some((model::dflash::LinearCopySource::ReanchoredSam, ml, false));
        }
    }
    None
}

/// Build an [`model::dflash::IndentReanchorTable`] from a loaded [`tokenizer::Tokenizer`].
fn indent_table_from_tokenizer(tok: &tokenizer::Tokenizer) -> model::dflash::IndentReanchorTable {
    model::dflash::IndentReanchorTable::from_encoder(|s| {
        let ids = tok.encode(s, false, false);
        if ids.len() == 1 {
            Some(ids[0])
        } else {
            None
        }
    })
}

/// Arbitrate `0.00 ms` verbatim SAM bypass (`SAM-15`): query live `sam` first (`min_match`),
/// then fall back to tenant-scoped `WorkspaceSam` (`ws_min_match`). Returns `(hit, from_workspace)`.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn try_sam_bypass_with_min_match(
    sam: &model::dflash::SuffixAutomaton,
    sam_len_matches_pos: bool,
    workspace_scope: Option<&crate::workspace_sam::WorkspaceSamScope>,
    tail_slice: &[u32],
    anchor: u32,
    min_match: usize,
    ws_min_match: usize,
    max_draft: usize,
    out: &mut Vec<u32>,
) -> (bool, bool) {
    if max_draft < 4 {
        out.clear();
        return (false, false);
    }
    if sam_len_matches_pos && sam.try_draft(anchor, min_match, 4, max_draft, out) {
        return (true, false);
    }
    if let Some(scope) = workspace_scope {
        if scope.try_draft_min_avail(tail_slice, ws_min_match, 4, max_draft, out) {
            return (true, true);
        }
    }
    (false, false)
}

/// Arbitrate `0.00 ms` verbatim SAM bypass (`SAM-15`): query live `sam` first (`min_match >= 5`),
/// then fall back to tenant-scoped `WorkspaceSam` (`min_match >= 6`). Returns `(hit, from_workspace)`.
#[cfg(any(test, target_arch = "aarch64", feature = "fitq-testkit"))]
pub(crate) fn try_sam_bypass(
    sam: &model::dflash::SuffixAutomaton,
    sam_len_matches_pos: bool,
    workspace_scope: Option<&crate::workspace_sam::WorkspaceSamScope>,
    tail_slice: &[u32],
    anchor: u32,
    max_draft: usize,
    out: &mut Vec<u32>,
) -> (bool, bool) {
    try_sam_bypass_with_min_match(
        sam,
        sam_len_matches_pos,
        workspace_scope,
        tail_slice,
        anchor,
        5,
        6,
        max_draft,
        out,
    )
}

/// Deterministic `<tool_call>` jump-forward draft table (0.00 ms draft cost, 100% lossless via
/// target verify): when recent output ends with Qwen4 XML tool-call structural markers
/// (`<tool_call>`, `<tool_call>\n`, `<function=`, `\n<parameter=`, `</parameter>`, `</function>`),
/// emits the exact multi-token structural run straight into target verification.
#[derive(Clone, Debug, Default)]
struct ToolCallJumpTable {
    /// Static `(trigger_suffix, continuation)` pairs sorted longest trigger first.
    rules: Vec<(Vec<u32>, Vec<u32>)>,
    /// Tokenized `<function=` prefix (used to match schema function names from history/prompt).
    fn_prefix: Vec<u32>,
    /// Tokenized `\n<parameter=` prefix (used to match schema parameter names from history/prompt).
    param_prefix: Vec<u32>,
    /// Tokenized `>\n` tag closer (stop token sequence when harvesting schema names from prompt).
    tag_close: Vec<u32>,
    /// Tokenized `<parameter=` continuation appended after `<function=NAME>\n`.
    param_open_cont: Vec<u32>,
}

impl ToolCallJumpTable {
    fn from_tokenizer(tok: &tokenizer::Tokenizer) -> Self {
        let mut t = Self::default();
        let mut add_rule = |prefix: &str, full: &str| {
            let p = tok.encode(prefix, false, true);
            let f = tok.encode(full, false, true);
            if !p.is_empty() && f.len() > p.len() && f.starts_with(&p) {
                let cont = f[p.len()..].to_vec();
                t.rules.push((p, cont));
            }
        };
        add_rule("<tool_call>\n", "<tool_call>\n<function=");
        add_rule("<tool_call>", "<tool_call>\n<function=");
        add_rule("</function>\n", "</function>\n</tool_call>");
        add_rule("</function>", "</function>\n</tool_call>");
        add_rule("</parameter>", "</parameter>\n</function>\n</tool_call>");
        // Sort longest trigger first so `<tool_call>\n` matches before `<tool_call>`.
        t.rules.sort_by_key(|a| std::cmp::Reverse(a.0.len()));

        let fn_full = tok.encode("<tool_call>\n<function=", false, true);
        let tc_nl = tok.encode("<tool_call>\n", false, true);
        if fn_full.len() > tc_nl.len() && fn_full.starts_with(&tc_nl) {
            t.fn_prefix = fn_full[tc_nl.len()..].to_vec();
        } else {
            t.fn_prefix = tok.encode("<function=", false, true);
        }
        t.param_prefix = tok.encode("\n<parameter=", false, true);
        t.tag_close = tok.encode(">\n", false, true);
        let after_fn = tok.encode(">\n<parameter=", false, true);
        if after_fn.len() > t.tag_close.len() && after_fn.starts_with(&t.tag_close) {
            t.param_open_cont = after_fn[t.tag_close.len()..].to_vec();
        }
        t
    }

    /// Emit deterministic multi-token tool-call boilerplate into `out` at 0 ms draft cost.
    /// Returns `true` if at least 1 token was emitted.
    fn try_jump(
        &self,
        history: &[u32],
        tail: &[u32],
        max_draft: usize,
        out: &mut Vec<u32>,
    ) -> bool {
        out.clear();
        if max_draft == 0 || tail.is_empty() {
            return false;
        }
        // 1. Static deterministic boilerplate rules (`<tool_call>\n` -> `<function=`, etc.).
        for (trig, cont) in &self.rules {
            if tail.len() >= trig.len() && tail.ends_with(trig) {
                let k = cont.len().min(max_draft);
                if k > 0 {
                    out.extend_from_slice(&cont[..k]);
                    return true;
                }
            }
        }
        // 2. Dynamic `<function=` / `\n<parameter=` schema harvest from prompt/history:
        // scan backwards through `history` (excluding the current tail itself) for the most recent
        // `<function=NAME>\n` or `\n<parameter=PARAM>\n` occurrence and jump straight across it.
        let search_prefix = |prefix: &[u32], append_param_open: bool, out: &mut Vec<u32>| -> bool {
            if prefix.is_empty() || tail.len() < prefix.len() || !tail.ends_with(prefix) {
                return false;
            }
            if history.len() <= prefix.len() {
                return false;
            }
            let scan_end = history.len().saturating_sub(prefix.len());
            for pos in (0..scan_end).rev() {
                if history[pos..].starts_with(prefix) {
                    let after = &history[pos + prefix.len()..];
                    if let Some(close_idx) = if !self.tag_close.is_empty() {
                        after
                            .windows(self.tag_close.len())
                            .take(12)
                            .position(|w| w == self.tag_close.as_slice())
                    } else {
                        None
                    } {
                        let span_len = close_idx + self.tag_close.len();
                        if span_len > 0 {
                            let take = span_len.min(max_draft);
                            out.extend_from_slice(&after[..take]);
                            if append_param_open && out.len() < max_draft {
                                let rem = (max_draft - out.len()).min(self.param_open_cont.len());
                                out.extend_from_slice(&self.param_open_cont[..rem]);
                            }
                            return !out.is_empty();
                        }
                    }
                }
            }
            false
        };
        if search_prefix(&self.fn_prefix, true, out) {
            return true;
        }
        if search_prefix(&self.param_prefix, false, out) {
            return true;
        }
        false
    }
}

// Residency and overrides belong to the expert store. Keep the other
// fast-mode levers independent of whether STQ or OXQ2H is selected.
fn sidecar_decode_mode(mode: FastMode) -> bool {
    mode.is_fast()
}

/// Decide whether to chain Block 2 for DFlash2 and return the maximum verify width (`Some(cap)`):
/// - Explicit `OXE_SPEC_2BLOCK=1`: full budget (`T <= 15`) via `SpecCostModel::should_chain_second_block_cost`.
/// - EcoSpec default in every tier (when `OXE_SPEC_2BLOCK` is unset): unlocks conditional 2-block chaining
///   (`T = 9..12`) ONLY when `S_7 >= 0.65`, observed MoE expert overlap is strong
///   (`chain_novel_ratio < 0.90`), and calibrated expert-byte `tok/ms` strictly improves.
#[allow(clippy::too_many_arguments)]
fn ecospec_two_block_verify_cap(
    spec_cost: &model::dflash::SpecCostModel,
    fast_mode: bool,
    two_block_explicit: bool,
    two_block_disabled_by_env: bool,
    budget: usize,
    s7: f32,
    b1_exp_toks: f64,
    b1_nodes: usize,
    b1_draft_ms: f64,
) -> Option<usize> {
    if two_block_disabled_by_env {
        return None;
    }
    if two_block_explicit
        && should_chain_second_block_for_mode(
            spec_cost,
            fast_mode,
            true,
            true,
            budget,
            s7,
            b1_exp_toks,
            b1_nodes,
            b1_draft_ms,
        )
    {
        return Some(budget);
    }
    if !two_block_explicit
        && spec_cost.should_chain_second_block_ecospec(
            budget,
            s7,
            b1_exp_toks,
            b1_nodes,
            b1_draft_ms,
        )
    {
        return Some(budget.min(model::dflash::ECOSPEC_2BLOCK_MAX_VERIFY));
    }
    None
}

/// Decide whether to chain Block 2 (`T = 15`) for DFlash2.
/// In `:strict`, delegates to the exact `SpecCostModel::should_chain_second_block_cost`.
/// Automatic fast chaining requires depth-7 survival of at least 0.55
/// and a first block costing at most 6 ms. Explicit opt-in keeps the budget gate.
#[allow(clippy::too_many_arguments)]
fn should_chain_second_block_for_mode(
    spec_cost: &model::dflash::SpecCostModel,
    fast_mode: bool,
    two_block_enabled: bool,
    two_block_explicit: bool,
    budget: usize,
    s7: f32,
    b1_exp_toks: f64,
    b1_nodes: usize,
    b1_draft_ms: f64,
) -> bool {
    if !two_block_explicit && fast_mode && !(s7 >= 0.55 && b1_draft_ms <= 6.0) {
        return false;
    }
    if spec_cost.should_chain_second_block_cost(
        two_block_enabled,
        two_block_explicit,
        false,
        budget,
        s7,
        b1_exp_toks,
        b1_nodes,
        false,
    ) {
        return true;
    }
    fast_mode && two_block_enabled && budget >= model::dflash::SPEC_2BLOCK_MIN_VERIFY
}

/// Merge a SAM (`min>=2`) or PromptLookup N-gram continuation chain into a DFlash2 verify tree
/// (`<= max_nodes <= DFLASH2_MAX_BLOCK`), keeping the result strictly topological and monotonic.
#[cfg(test)]
#[expect(clippy::field_reassign_with_default)]
fn merge_history_into_dflash2_tree(
    tree: &mut model::dflash::DFlash2TreeDraft,
    hint_toks: &[u32],
    source: HybridHintSource,
    max_nodes: usize,
) -> bool {
    let cap = max_nodes.clamp(1, model::dflash::DFLASH2_MAX_BLOCK);
    let mut vt = VerifyTree::from_dflash2(tree);
    if !merge_history_into_verify_tree(&mut vt, hint_toks, source, cap) {
        return false;
    }
    let n = vt.len.min(model::dflash::DFLASH2_MAX_BLOCK);
    let mut out = model::dflash::DFlash2TreeDraft::default();
    out.len = n;
    out.tokens[..n].copy_from_slice(&vt.tokens[..n]);
    out.parents[..n].copy_from_slice(&vt.parents[..n]);
    out.depth[..n].copy_from_slice(&vt.depth[..n]);
    out.survivals[..n].copy_from_slice(&vt.survivals[..n]);
    *tree = out;
    true
}

// Two divergent SAM bursts can leave most of a 16-row verify unused.
// Re-evaluate per source after each committed path.
fn horizon_copy_cap(
    history: &model::dflash::CopySurvivalEstimator,
    source: model::dflash::LinearCopySource,
    limit: usize,
) -> usize {
    use model::dflash::LinearCopySource::{LiveSam, WorkspaceSam};
    if matches!(source, LiveSam | WorkspaceSam)
        && history.observations(source) >= 2
        && history.empirical_rate(source) < 0.80
    {
        limit.min(7)
    } else {
        limit
    }
}

struct Qwen4DFlash2 {
    model: model::dflash::DFlash2Model,
    pool: sched::Pool,
    sam: model::dflash::SuffixAutomaton,
    recycler: model::dflash::TokenRecycler,
    ouroboros: model::dflash::OuroborosPool,
    episodic: model::episodic::EpisodicDraftMemory,
    copyro_bandit: model::dflash::CoPyroBandit,
    cascade: Cascade,
    guard: model::dflash::DsparkGuard,
    copy_survivals: model::dflash::CopySurvivalEstimator,
    hot_vocab: DFlash2HotVocab,
    sam_enabled: bool,
    tree_enabled: bool,
    hybrid_tree_enabled: bool,
    two_block_enabled: bool,
    two_block_explicit: bool,
    two_block_disabled_by_env: bool,
    tree_tau_stop: f32,
    sam_draft_buf: Vec<u32>,
    copyro_seed_buf: Vec<u32>,
    copyro_emb_buf: Vec<f32>,
    tap_gather_buf: Vec<f32>,
    anchor_emb: Vec<f32>,
    max_depth: usize,
    depth: usize,
    conf_thresh: f32,
    steps: u64,
    tree_steps: u64,
    hybrid_steps: u64,
    cheap_tree_steps: u64,
    reanchor_steps: u64,
    two_block_steps: u64,
    sam_steps: u64,
    workspace_sam_steps: u64,
    sam_drafted: u64,
    sam_accepted: u64,
    draft_s: f64,
    verify_s: f64,
    dropped_steps: u64,
    total_lanes_planned: u64,
    total_lanes_active: u64,
}

impl Qwen4DFlash2 {
    fn verify_depth(&self, hw_max: usize) -> usize {
        if self.max_depth <= model::dflash::DFLASH2_MAX_DRAFT
            && (self.sam_enabled || self.two_block_enabled)
        {
            hw_max
        } else {
            self.max_depth.min(hw_max)
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Qwen4DFlash2Stats {
    pub steps: u64,
    pub tree_steps: u64,
    pub hybrid_steps: u64,
    pub cheap_tree_steps: u64,
    pub reanchor_steps: u64,
    pub two_block_steps: u64,
    pub sam_steps: u64,
    pub workspace_sam_steps: u64,
    pub sam_drafted: u64,
    pub sam_accepted: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub draft_s: f64,
    pub verify_s: f64,
    pub dropped_steps: u64,
    pub total_lanes_planned: u64,
    pub total_lanes_active: u64,
    pub guard_bypass_steps: u64,
    pub guard_cal_plain_steps: u64,
    pub episodic_hits: u64,
    pub episodic_overrides: u64,
    pub episodic_accepted: u64,
}

/// Conservative price for exchanging the winner and candidate probabilities
/// in a unit-temperature softmax. Their contribution to KL is (p-q)*gap.
/// Conditioning on the pair increases that difference to tanh(gap/2).
/// This bounds only the local exchange, not pruning or future prefix drift.
#[cfg(test)]
struct SwapBudget {
    credit: f64,
    kl_budget_max: f64,
    kl_refill: f64,
}

#[cfg(test)]
impl SwapBudget {
    fn new() -> Self {
        Self {
            credit: 0.25,
            kl_budget_max: 0.25,
            kl_refill: 0.02,
        }
    }

    fn accept(&mut self, gap: f64) -> bool {
        if !gap.is_finite() || gap < 0. {
            return false;
        }
        let cost = gap * (gap * 0.5).tanh();
        if cost > self.credit {
            return false;
        }
        self.credit -= cost;
        true
    }
}

/// Decode a token's 2-bit lock tier (`0 = HARD_LOCK (0.0)`, `1 = TIGHT (0.35)`,
/// `2/3 = NORMAL (1.0)`), synchronized identically with C++ `repack_mm_op` Wave-A walk.
#[inline]
fn token_lock_tier(tok: u32, strict_tokens: &[u32], tok_tiers: &[u8]) -> u8 {
    if strict_tokens.contains(&tok) {
        return 0;
    }
    let bi = (tok as usize) >> 2;
    if bi >= tok_tiers.len() {
        return 2;
    }
    (tok_tiers[bi] >> (((tok as usize) & 3) * 2)) & 3
}

struct CopyGuard<'a, T, F: Fn(&mut T)> {
    ctx: &'a mut T,
    restore: Option<F>,
}
impl<T, F: Fn(&mut T)> Drop for CopyGuard<'_, T, F> {
    fn drop(&mut self) {
        if let Some(restore) = &self.restore {
            restore(self.ctx);
        }
    }
}

#[test]
fn copy_guard_restores_controls_on_early_return() {
    fn verify(active: &mut bool) -> Result<()> {
        let guard = CopyGuard {
            ctx: active,
            restore: Some(|value: &mut bool| *value = true),
        };
        *guard.ctx = false;
        Err(EngineError("verification failed".into()))?;
        Ok(())
    }
    let mut active = true;
    assert!(verify(&mut active).is_err());
    assert!(active);
}

// A smaller lock steepens the existing top-two taper in both the
// Two-Wave head and Rust verify walk. Never widen a user's margin.
fn qwen4_gap_lock(cfg: crate::engine::FastConfig, cap: Option<&str>) -> f32 {
    if !cfg.turbo || cfg.gap_lock != crate::engine::FastConfig::default_turbo().gap_lock {
        return cfg.gap_lock;
    }
    cap.and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|&x| x > 0.0 && x < cfg.gap_lock)
        .unwrap_or(cfg.gap_lock)
}

/// Compute Gap12-adaptive + 2-bit tier-scaled effective relaxation margin `delta_eff`,
/// synchronized identically with C++ Two-Wave Conditional `Head` Wave-A walk:
/// ```text
/// if tier(pred)==0 || tier(cand)==0 || (gap_lock > 0 && (max_val - second_val) >= gap_lock):
///     delta_eff = 0.0
/// else:
///     delta_eff = relax_delta * tier_scale(min(tier(pred), tier(cand))) * clamp(1.0 - gap12 / gap_lock, 0.25, 1.0)
/// ```
#[inline]
#[allow(clippy::too_many_arguments)]
fn effective_relax_delta(
    relax_delta: f32,
    gap_lock: f32,
    max_val: f32,
    second_val: f32,
    pred: u32,
    cand: u32,
    strict_tokens: &[u32],
    tok_tiers: &[u8],
) -> f32 {
    if !(relax_delta.is_finite() && relax_delta > 0.0) {
        return 0.0;
    }
    let pred_tier = token_lock_tier(pred, strict_tokens, tok_tiers);
    let cand_tier = token_lock_tier(cand, strict_tokens, tok_tiers);
    if pred_tier == 0 || cand_tier == 0 {
        return 0.0;
    }
    let gap12 = (max_val - second_val).max(0.0);
    if gap_lock.is_finite() && gap_lock > 0.0 && gap12 >= gap_lock {
        return 0.0;
    }
    let tier_scale = match pred_tier.min(cand_tier) {
        0 => 0.0,
        1 => 0.35,
        _ => 1.0,
    };
    let gap_factor = if gap_lock.is_finite() && gap_lock > 0.0 {
        (1.0 - gap12 / gap_lock).clamp(0.25, 1.0)
    } else {
        1.0
    };
    relax_delta * tier_scale * gap_factor
}

/// Walk the accepted root-to-node path through a topological verify tree (or linear chain)
/// considering only verified active lanes `0..n_active`, with Gap12-adaptive + 2-bit token-tier
/// relaxed speculative acceptance (synchronized identically with C++ Wave-A walk).
#[allow(clippy::too_many_arguments)]
fn walk_verified_tree_path_relaxed_v2(
    vtoks: &[i32],
    parents: &[i32],
    n_active: usize,
    mut argmax_for_node: impl FnMut(usize) -> u32,
    relax_delta: f32,
    gap_lock: f32,
    strict_tokens: &[u32],
    tok_tiers: &[u8],
    mut max_val_for_node: impl FnMut(usize) -> f32,
    mut second_val_for_node: impl FnMut(usize) -> f32,
    mut cand_val_for_lane: impl FnMut(usize) -> f32,
    #[cfg(test)] mut budget: Option<&mut SwapBudget>,
    path_out: &mut [i32],
    argmaxes_out: &mut Vec<u32>,
) -> usize {
    debug_assert!(n_active >= 1 && n_active <= vtoks.len() && n_active <= parents.len());
    let relax_on = relax_delta.is_finite() && relax_delta > 0.0;
    // Running KL-surprisal leaky token bucket: bounds cumulative divergence across a
    // multi-token relaxed verify walk so consecutive near-matches cannot drift off-rails.
    let kl_budget_max = (relax_delta * 3.0).clamp(1.2, 4.5);
    let kl_refill = (relax_delta * 0.15).clamp(0.06, 0.30);
    let mut kl_debt = 0.0f32;
    path_out[0] = 0;
    let mut path_len = 1usize;
    let mut cur = 0usize;
    loop {
        let pred = argmax_for_node(cur);
        #[cfg(test)]
        if let Some(b) = budget.as_deref_mut() {
            b.credit = (b.credit + b.kl_refill).min(b.kl_budget_max);
        }
        let mut next_node = None;
        let mut exact_hit = false;
        for v in (cur + 1)..n_active {
            if parents[v] == cur as i32 && vtoks[v] == pred as i32 {
                next_node = Some(v);
                exact_hit = true;
                break;
            }
        }
        if exact_hit {
            kl_debt = (kl_debt - kl_refill).max(0.0);
        }
        if next_node.is_none() && relax_on && token_lock_tier(pred, strict_tokens, tok_tiers) != 0 {
            let mv = max_val_for_node(cur);
            let sv = second_val_for_node(cur);
            let mut best_cv = f32::NEG_INFINITY;
            for v in (cur + 1)..n_active {
                if parents[v] == cur as i32 {
                    let cand = vtoks[v] as u32;
                    let delta_eff = effective_relax_delta(
                        relax_delta,
                        gap_lock,
                        mv,
                        sv,
                        pred,
                        cand,
                        strict_tokens,
                        tok_tiers,
                    );
                    if delta_eff <= 0.0 {
                        continue;
                    }
                    let thresh = mv - delta_eff;
                    let cv = cand_val_for_lane(v);
                    let surprisal = (mv - cv).max(0.0);
                    if cv >= thresh && kl_debt + surprisal <= kl_budget_max && cv > best_cv {
                        best_cv = cv;
                        next_node = Some(v);
                    }
                }
            }
            // Charge once, after choosing the best unlocked sibling.
            #[cfg(test)]
            if let (Some(_), Some(b)) = (next_node, budget.as_deref_mut()) {
                if !b.accept(f64::from(mv) - f64::from(best_cv)) {
                    next_node = None;
                }
            }
            if next_node.is_some() {
                kl_debt += (mv - best_cv).max(0.0);
            }
        }
        if let Some(v) = next_node {
            argmaxes_out.push(vtoks[v] as u32);
            path_out[path_len] = v as i32;
            path_len += 1;
            cur = v;
        } else {
            argmaxes_out.push(pred);
            break;
        }
    }
    path_len
}

/// Legacy Lever A wrapper around [`walk_verified_tree_path_relaxed_v2`] (`gap_lock = 0.0`, no tier table).
#[allow(clippy::too_many_arguments)]
fn walk_verified_tree_path_relaxed(
    vtoks: &[i32],
    parents: &[i32],
    n_active: usize,
    argmax_for_node: impl FnMut(usize) -> u32,
    relax_delta: f32,
    strict_tokens: &[u32],
    max_val_for_node: impl FnMut(usize) -> f32,
    cand_val_for_lane: impl FnMut(usize) -> f32,
    path_out: &mut [i32],
    argmaxes_out: &mut Vec<u32>,
) -> usize {
    walk_verified_tree_path_relaxed_v2(
        vtoks,
        parents,
        n_active,
        argmax_for_node,
        relax_delta,
        0.0,
        strict_tokens,
        &[],
        max_val_for_node,
        |_| f32::NEG_INFINITY,
        cand_val_for_lane,
        #[cfg(test)]
        None,
        path_out,
        argmaxes_out,
    )
}

// The head exports a sparse set of softmax masses. Renormalize after
// temperature scaling. This support limit never applies to the target row.
fn draft_law(ids: &[i32], mass: &[f32], temperature: f32) -> Option<Vec<(u32, f64)>> {
    let mut q = Vec::with_capacity(ids.len());
    let mut total = 0.;
    for (&id, &p) in ids.iter().zip(mass) {
        if p == 0. {
            continue;
        }
        if id < 0 || !p.is_finite() || p < 0. || q.iter().any(|&(t, _)| t == id as u32) {
            return None;
        }
        let w = (f64::from(p) / f64::from(mass[0])).powf(1. / f64::from(temperature));
        total += w;
        q.push((id as u32, w));
    }
    if !total.is_finite() || total <= 0. {
        return None;
    }
    for (_, p) in &mut q {
        *p /= total;
    }
    Some(q)
}

// Shrink observed greedy hits toward the restricted-head probability.
// Each bin estimates a conditional probability, so a missed parent must
// not count as a miss for its descendants. Reset with the request costs.
#[derive(Default)]
struct MetalDraftHits([[(u32, u32); 5]; 4]);

impl MetalDraftHits {
    fn estimate(&self, depth: usize, p: f32) -> (usize, f32) {
        let bin = ((p * 5.) as usize).min(4);
        let (hits, total) = self.0[depth][bin];
        (bin, (hits as f32 + 8. * p) / (total as f32 + 8.))
    }

    fn observe(&mut self, bins: &[usize], path: &[i32]) {
        for (depth, &bin) in bins.iter().enumerate() {
            let hit = path.get(depth + 1) == Some(&((depth + 1) as i32));
            let (hits, total) = &mut self.0[depth][bin];
            *hits = hits.saturating_add(u32::from(hit));
            *total = total.saturating_add(1);
            if !hit {
                break;
            }
        }
    }
}

// The estimator only sees depths it tried. A costly wide verify can
// otherwise starve later observations. Reopen depth on confident roots
// before any draw, including fixed-seed point proposals. Sparse rejection
// sampling keeps a single child per parent and its collision check.
fn metal_mtp_plan(
    estimated: usize,
    cap: usize,
    slots: usize,
    sparse: bool,
    probs: &[f32; MTP_SPARSE_SUPPORT],
) -> (usize, bool) {
    let limit = cap.min(3).min(slots.saturating_sub(1));
    if !sparse
        && limit >= 2
        && slots >= 5
        && probs[0] >= MTP_PROB_FLOOR
        && probs[1] >= MTP_SIBLING_PROB_FLOOR
    {
        (2, true)
    } else if probs[0] >= 0.65 {
        (limit, false)
    } else {
        (estimated.min(limit), false)
    }
}

fn collision_reach(prefix: f32, q: &[(u32, f64)]) -> f32 {
    prefix * q.iter().map(|(_, p)| p * p).sum::<f64>() as f32
}

// All width decisions precede consumption of the current variate.
#[cfg(test)]
fn draw_if_reachable(
    rng: &mut crate::sampling::Sampler,
    depth: usize,
    prefix: f32,
    q: &[(u32, f64)],
) -> Option<u32> {
    if depth > 0 && collision_reach(prefix, q) < MTP_CUM_PROB_FLOOR {
        return None;
    }
    Some(rng.sample_sparse(q))
}

/// The callback supplies the law for each visited parent. Only matching
/// active children can contribute KV or an additional target row.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn walk_sampled(
    vslice: &[i32],
    pslice: &[i32],
    na: usize,
    spec_lbuf: &[f32],
    n_vocab: usize,
    draw: &mut dyn FnMut(usize, &[f32], Option<u32>) -> u32,
    path: &mut [i32],
    argmaxes: &mut Vec<u32>,
) -> Result<usize> {
    let tree = model::spec_tree::Tree::from_graph(vslice, pslice)
        .ok_or_else(|| EngineError("invalid sampled verify topology".into()))?;
    let selected = tree.walk_active(na, |lane, point| {
        draw(
            lane,
            &spec_lbuf[lane * n_vocab..(lane + 1) * n_vocab],
            point,
        )
    });
    for (dst, &idx) in path.iter_mut().zip(selected.lanes()) {
        *dst = idx as i32;
    }
    argmaxes.extend_from_slice(selected.output());
    Ok(selected.lanes().len())
}

#[allow(clippy::too_many_arguments)]
fn walk_candidates(
    ctx: &qwen4exp::graph::GraphCtx,
    tokens: &[i32],
    parents: &[i32],
    scratch: &mut Vec<f32>,
    vocab: usize,
    mut draw: impl FnMut(usize, &[f32], Option<u32>) -> u32,
    path: &mut [i32],
    output: &mut Vec<u32>,
) -> Result<usize> {
    let tree = model::spec_tree::Tree::from_graph(tokens, parents)
        .ok_or_else(|| EngineError("invalid sampled topology".into()))?;
    scratch.resize(vocab, 0.0);
    let mut error = None;
    let selected = tree.walk_active(tokens.len(), |lane, point| {
        if error.is_some() {
            return 0;
        }
        // Keep one masked slot so k < row.len() even at a power-of-two
        // cutoff. Equal logits are already in ascending token-ID order.
        let mut scores = [f32::NEG_INFINITY; 65];
        let mut ids = [0; 64];
        let k = ctx.verify_compact(lane, scores.first_chunk_mut().unwrap(), &mut ids);
        if k > 0 {
            let draft = point
                .and_then(|id| ids[..k].iter().position(|&x| x == id))
                .map(|i| i as u32);
            let selected = draw(lane, &scores[..=k], draft) as usize;
            if selected >= k {
                error = Some("invalid compact sample index".into());
                return 0;
            }
            return ids[selected];
        }
        if let Err(e) = ctx.verify_candidate_row(lane, scratch) {
            error = Some(e);
            return 0;
        }
        draw(lane, scratch, point)
    });
    if let Some(e) = error {
        return Err(EngineError(e));
    }
    for (dst, &idx) in path.iter_mut().zip(selected.lanes()) {
        *dst = idx as i32;
    }
    output.extend_from_slice(selected.output());
    Ok(selected.lanes().len())
}

/// Strict greedy wrapper around [`walk_verified_tree_path_relaxed`] (`relax_delta = 0.0`).
fn walk_verified_tree_path(
    vtoks: &[i32],
    parents: &[i32],
    n_active: usize,
    argmax_for_node: impl FnMut(usize) -> u32,
    path_out: &mut [i32],
    argmaxes_out: &mut Vec<u32>,
) -> usize {
    walk_verified_tree_path_relaxed(
        vtoks,
        parents,
        n_active,
        argmax_for_node,
        0.0,
        &[],
        |_| f32::NEG_INFINITY,
        |_| f32::NEG_INFINITY,
        path_out,
        argmaxes_out,
    )
}

/// Gather non-contiguous DFlash2 target hidden-state taps strictly along the committed tree
/// `path[0..commit_m]` into `out[0..commit_m * tap_dim]`.
fn gather_path_taps(taps: &[f32], path: &[i32], tap_dim: usize, out: &mut Vec<f32>) {
    let need = path.len() * tap_dim;
    if out.len() < need {
        out.resize(need, 0.0);
    }
    for (r, &node) in path.iter().enumerate() {
        let idx = node as usize;
        let src = &taps[idx * tap_dim..(idx + 1) * tap_dim];
        out[r * tap_dim..(r + 1) * tap_dim].copy_from_slice(src);
    }
}

/// Trim a captured prompt-tail tap slice to the trailing `min(n_cap, sliding_window)` tokens so
/// `prefill_inner()` can queue them lazily via `DFlash2Model::queue_target_features` (`<0.2 ms`
/// memcpy, `0.0 ms` speculative TTFT tax on Token #1) and flush on the first `decode_spec` call.
fn slice_dflash_prompt_tail(
    taps: &[f32],
    tap_start: usize,
    n_cap: usize,
    tap_dim: usize,
    sliding_window: usize,
) -> (&[f32], usize, usize) {
    let swa = sliding_window.max(1);
    if n_cap > swa {
        let skip = n_cap - swa;
        (&taps[skip * tap_dim..], tap_start + skip, swa)
    } else {
        (taps, tap_start, n_cap)
    }
}

/// Engine-local only. Unlike parked/disk state these records reference the
/// current KV allocation. Invalidate on reset, KV replacement or rewind.
/// Store raw bytes so FP32 signed zeros and NaN payloads survive unchanged.
#[derive(Default)]
struct TurnLadder {
    budget: usize,
    bytes: usize,
    rungs: std::collections::VecDeque<Qwen4Snapshot>,
    stored: u64,
    hits: u64,
    saved: u64,
}

impl TurnLadder {
    fn default_mib(physical: Option<u64>) -> u32 {
        match physical.unwrap_or(0) >> 30 {
            48.. => 768,
            32.. => 256,
            _ => 0,
        }
    }

    fn truncate(&mut self, pos: usize) {
        while self.rungs.back().is_some_and(|r| r.pos > pos) {
            self.bytes -= self.rungs.pop_back().unwrap().allocation();
        }
    }

    fn reserve(&mut self, bytes: usize) -> bool {
        if bytes > self.budget {
            return false;
        }
        while self.bytes > self.budget - bytes {
            self.bytes -= self.rungs.pop_front().unwrap().allocation();
        }
        true
    }

    fn push(&mut self, snap: Qwen4Snapshot) {
        let bytes = snap.allocation();
        if self.reserve(bytes) {
            self.bytes += bytes;
            self.rungs.push_back(snap);
            self.stored += 1;
        }
    }

    fn nearest(&self, prefix: &[u32]) -> usize {
        self.rungs
            .iter()
            .rev()
            .find(|s| s.pos <= prefix.len() && prefix.starts_with(&s.toks))
            .map_or(0, |s| s.pos)
    }
}

impl crate::hot_session::Point for Qwen4Snapshot {
    fn prefix(&self) -> &[u32] {
        &self.toks
    }
    fn bytes(&self) -> usize {
        self.allocation()
    }
}

impl Qwen4Snapshot {
    fn allocation(&self) -> usize {
        size_of::<Self>()
            + self.rec.capacity()
            + self.toks.capacity() * 4
            + self.mtp.as_ref().map_or(0, |(_, h)| h.capacity() * 4)
    }
}

#[test]
fn m3_segment_boundaries_are_contiguous() {
    for n in 16385..=32768 {
        let split = segment_rows(n);
        assert!(split.is_multiple_of(64) && split <= 16384);
        assert!((24..=16384).contains(&(n - split)));
        assert_eq!(segment_rows(n - split), n - split);
    }
    assert_eq!(segment_rows(16456), 16384);
}

#[test]
fn turn_ladder_budget_uses_physical_capacity() {
    assert_eq!(TurnLadder::default_mib(None), 0);
    for (gib, mib) in [(16, 0), (31, 0), (32, 256), (47, 256), (48, 768), (64, 768)] {
        assert_eq!(TurnLadder::default_mib(Some(gib << 30)), mib);
    }
}

#[test]
fn m3_turn_ladder_raw_bytes_fifo_and_branch_isolation() {
    let rung = |pos| Qwen4Snapshot {
        packed: None,
        pos,
        rec: [0x80000000u32, 0x7fc00001, 0x00000001]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect(),
        mtp: Some((true, vec![f32::from_bits(0x80000000)])),
        toks: (0..pos as u32).collect(),
    };
    let mut l = TurnLadder::default();
    l.push(rung(64));
    assert_eq!(l.bytes, 0);
    l.budget = rung(128).allocation() + rung(192).allocation();
    for p in [64, 128, 192] {
        l.push(rung(p));
    }
    assert_eq!(l.bytes, l.budget);
    assert_eq!(l.nearest(&rung(100).toks), 0);
    assert_eq!(l.nearest(&rung(192).toks), 192);
    let mut edited = rung(200).toks;
    edited[160] = 0;
    assert_eq!(l.nearest(&edited), 128);
    edited[0] = 3;
    assert_eq!(l.nearest(&edited), 0);
    l.truncate(160);
    assert_eq!(l.rungs[0].rec, rung(128).rec);
    assert_eq!(l.rungs[0].mtp.as_ref().unwrap().1[0].to_bits(), 0x80000000);
    l.truncate(0);
    assert_eq!(l.bytes, 0);
}

fn segment_rows(rows: usize) -> usize {
    // Reserve a complete continuation even one token over the ceiling.
    if (16385..16408).contains(&rows) {
        16384 - 64
    } else {
        rows.min(16384)
    }
}

pub struct Qwen4Snapshot {
    packed: Option<crate::cache::Frame>,
    pos: usize,
    rec: Vec<u8>,
    mtp: Option<(bool, Vec<f32>)>,
    toks: Vec<u32>,
}

#[cfg(feature = "flash-npu")]
fn admitted_w4a8(experts: Option<&qwen4exp::qwen4_experts::Qwen4Experts>) -> bool {
    experts.is_some_and(|e| e.w4a8_mask() != 0)
}

// Shared suffix for the persisted state and the portable prefix identity.
// Preserve the existing namespace on hosts using the ordinary schedule.
fn layer_major_tag(enabled: bool) -> &'static str {
    if enabled {
        ":lm=v1"
    } else {
        ""
    }
}

fn format_qwen4_arith_id(
    npu_mode: Option<&str>,
    gpu_mode: Option<&str>,
    kv_v_q4: bool,
    qsa_attn_id: &str,
    w4a8_moe: bool,
    w8a8_dense: &str,
) -> String {
    let npu_tag = npu_mode.unwrap_or("none");
    let gpu_tag = gpu_mode.unwrap_or("none");
    let w4a8_tag = if w4a8_moe {
        " w4a8_moe=1 fast_only=1"
    } else if npu_mode.is_some() {
        " w4a8_moe=0"
    } else {
        ""
    };
    let w8a8_tag = if w8a8_dense != "off" {
        format!(" w8a8={w8a8_dense}")
    } else {
        String::new()
    };
    format!(
        "qwen4-seg-v2 arch={} npu={npu_tag} qsa={qsa_attn_id} gpu={gpu_tag} kv_v_q4={}{w4a8_tag}{w8a8_tag}",
        std::env::consts::ARCH,
        usize::from(kv_v_q4),
    )
}

fn metal_step_enabled() -> bool {
    static STEP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *STEP.get_or_init(|| {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            qwen4exp::qwen4_experts::metal_step_enabled()
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        false
    })
}

fn qwen4_metal_tag(
    kv_v_q4: bool,
    profile: bool,
    native: bool,
    window: bool,
    q8_self: bool,
) -> String {
    let layout = if kv_v_q4 { "q80k_q40v" } else { "q80k_q80v" };
    // Earlier native servers tagged CPU prefill as Metal despite bypassing the chain.
    let capture = if native { ":mtp-all-rows" } else { "" };
    let operands = if q8_self { ":kv-q8-self-v2" } else { "" };
    format!(" prefill=metal-qsa-wy-grouped-v12:{layout}:profile={profile}:window={window}{capture}{operands}")
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct MetalAdmission {
    grouped: bool,
    low_dense: bool,
    resident: bool,
    step: bool,
}

impl MetalAdmission {
    fn tag(self, kv_v_q4: bool, native: bool) -> String {
        if !self.grouped {
            return String::new();
        }
        let profile = std::env::var("OXE_METAL_RESIDENT_PROFILE").as_deref() == Ok("1");
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let window = qwen4exp::qwen4_experts::metal_window_enabled();
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let window = false;
        let q8_self = std::env::var("OXE_METAL_KV_Q8_SELF").as_deref() == Ok("1");
        let mut tag = qwen4_metal_tag(kv_v_q4, profile, native, window, q8_self);
        // Continuation chunks can use individual panels even on fallback.
        if self.low_dense {
            tag.push_str(":dense-low-v1");
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        tag.push_str(&format!(
            ":rows={}",
            qwen4exp::qwen4_experts::metal_chain_limit()
        ));
        tag.push_str(if self.resident {
            ":resident"
        } else {
            ":fallback"
        });
        if self.step {
            tag.push_str(":step-v2");
        }
        tag
    }
}

fn metal_admission(
    _ctx: &mut GraphCtx,
    _experts: Option<&qwen4exp::qwen4_experts::Qwen4Experts>,
) -> Result<MetalAdmission> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if qwen4exp::qwen4_experts::metal_qwen_enabled() {
        // The grouped kernels can run independently of the full resident chain.
        let mut admission = MetalAdmission {
            grouped: true,
            low_dense: std::env::var("OXE_METAL_QWEN_PREFILL").is_ok_and(|v| v.trim_ascii() == "1"),
            ..Default::default()
        };
        if let Some(exp) = _experts.filter(|e| e.is_fully_resident()) {
            let _pause = exp.pause_for_resident_prefill().map_err(EngineError)?;
            (admission.resident, admission.step) = _ctx.metal_admission();
        }
        return Ok(admission);
    }
    Ok(MetalAdmission::default())
}

#[test]
fn admitted_namespaces_separate_streamed_resident_and_step() {
    let mut a = MetalAdmission {
        grouped: true,
        ..Default::default()
    };
    let fallback = a.tag(false, true);
    assert!(fallback.contains("grouped-v12:"));
    assert!(!fallback.contains(":step-v2"));
    assert_ne!(
        fallback,
        MetalAdmission {
            low_dense: true,
            ..a
        }
        .tag(false, true)
    );
    a.resident = true;
    let resident = a.tag(false, true);
    assert_ne!(fallback, resident);
    a.step = true;
    assert_eq!(a.tag(false, true), resident + ":step-v2");
}

// Tree expansion can prioritize a sibling for scheduling. Compare the
// unmodified depth-one probabilities before grafting any external hints.
fn dflash_head(tree: &model::dflash::CandidateTree) -> Option<(u32, f32)> {
    (1..tree.len)
        .filter(|&i| tree.parents[i] == 0)
        .map(|i| (tree.tokens[i], tree.raw_survivals[i]))
        .reduce(|a, b| if b.1 > a.1 { b } else { a })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyWidth {
    Standard,
    ResidentCpu,
    Metal,
}

impl CopyWidth {
    fn select(greedy: bool, _strict: bool, metal: bool, resident_cpu: bool, special: bool) -> Self {
        if !greedy || special {
            Self::Standard
        } else if metal {
            Self::Metal
        } else if resident_cpu {
            Self::ResidentCpu
        } else {
            Self::Standard
        }
    }
}

#[test]
fn sampled_fallback_without_sampler_never_widens() {
    use CopyWidth::*;
    for strict in [false, true] {
        assert_eq!(
            CopyWidth::select(false, strict, true, false, false),
            Standard
        );
        assert_eq!(CopyWidth::select(true, strict, true, false, true), Standard);
        assert_eq!(CopyWidth::select(true, strict, true, false, false), Metal);
        assert_eq!(
            CopyWidth::select(true, strict, false, true, false),
            ResidentCpu
        );
        assert_eq!(
            CopyWidth::select(false, strict, false, true, false),
            Standard
        );
        assert_eq!(CopyWidth::select(true, strict, false, true, true), Standard);
    }
}

fn greedy_verify_end(context: usize, prompt: usize, predict: i64) -> usize {
    usize::try_from(predict).map_or(context, |n| {
        prompt.saturating_add(n.saturating_sub(1)).min(context)
    })
}

#[test]
fn greedy_verify_budget_accounts_for_prefill_and_context() {
    assert_eq!(greedy_verify_end(128, 64, -1), 128);
    assert_eq!(greedy_verify_end(128, 64, 0), 64);
    assert_eq!(greedy_verify_end(128, 64, 1), 64);
    assert_eq!(greedy_verify_end(128, 64, 4), 67);
    assert_eq!(greedy_verify_end(128, 127, 4), 128);
    assert_eq!(greedy_verify_end(128, usize::MAX, i64::MAX), 128);
}

#[test]
fn qwen4_metal_identity_separates_layout_and_profile() {
    let tag = qwen4_metal_tag(false, false, false, false, false);
    assert!(tag.contains("grouped-v12:"));
    let rounded = qwen4_metal_tag(false, false, false, false, true);
    assert_ne!(tag, rounded);
    assert!(rounded.contains(":kv-q8-self-v2"));
    assert_ne!(tag, qwen4_metal_tag(false, false, false, true, false));
    assert_ne!(tag, qwen4_metal_tag(false, false, true, false, false));
    assert_ne!(tag, qwen4_metal_tag(true, false, false, false, false));
    assert_ne!(tag, qwen4_metal_tag(false, true, false, false, false));
}

fn format_qwen4_state_id_prefix(
    context: usize,
    threads: usize,
    threads_batch: usize,
    has_mtp: usize,
    kv_v_q4: bool,
    w4a8_moe: bool,
    w8a8_dense: &str,
) -> String {
    let kv_tag = if kv_v_q4 { " kv=q80k_q40v" } else { "" };
    let w4a8_tag = if w4a8_moe {
        " w4a8_moe=1 fast_only=1"
    } else {
        ""
    };
    let w8a8_tag = if w8a8_dense != "off" {
        format!(" w8a8={w8a8_dense}")
    } else {
        String::new()
    };
    format!(
        "qwen4-compact-v5 ctx={context} threads={threads}/{threads_batch} mtp={has_mtp}{kv_tag}{w4a8_tag}{w8a8_tag}"
    )
}

// Server cancellation groups can contain multiple ubatches. The NPU
// dense-causal attention test and hybrid MoE routing histogram both
// depend on the *graph* width. Keep the same passes for ub=2048/4096.
fn graph_width(npu: bool, strict_w4a8: bool) -> usize {
    // Preserve the strict numerical schedule of mixed servers. Even with
    // routed W4A8 blocked, widening these passes changes greedy IDs on
    // device prefill. The last partial pass can also cross the dense cutoff.
    if strict_w4a8 {
        63
    } else if npu {
        2048
    } else {
        usize::MAX
    }
}

// Budget in addition to the resident model. Includes graph arena, FP32
// residuals, routed output, and deferred MTP history. Fail closed on missing
// host or cgroup telemetry.
fn layer_major_rows(remaining: usize, available: Option<u64>) -> Option<usize> {
    let free = available?.checked_sub(2560 << 20)?;
    [8192usize, 4096]
        .into_iter()
        .find(|&width| {
            remaining > 2048
                && (width == 4096 || remaining >= width)
                && free >= (640 << 20) + width as u64 * (128 << 10)
        })
        .map(|width| width.min(remaining))
}

fn graph_passes(tokens: &[u32], npu: bool, strict_w4a8: bool) -> std::slice::Chunks<'_, u32> {
    tokens.chunks(graph_width(npu, strict_w4a8))
}

// A live DFlash2 history is sufficient even without a recursive MTP head.
fn live_sam_preempts_tool(
    sam: &model::dflash::SuffixAutomaton,
    pos: usize,
    anchor: u32,
    cap: usize,
    out: &mut Vec<u32>,
) -> bool {
    cap >= 4 && sam.len() == pos && sam.try_draft(anchor, 8, 4, cap, out)
}

type ExpertMonitorSlot =
    std::sync::Arc<arc_swap::ArcSwapOption<qwen4exp::qwen4_experts::ExpertMonitor>>;

fn expert_probe(slot: ExpertMonitorSlot) -> crate::engine::HardwareProbe {
    use oxe_control::status::{ExpertResidency, MoeCoverage};
    Box::new(move |runtime| {
        let Some(monitor) = slot.load_full() else {
            runtime.experts = None;
            runtime.moe = None;
            return;
        };
        let (resident, all_warm, layers) = monitor.residency();
        let w4a8_layers = monitor.w4a8_layers();
        runtime.experts = Some(ExpertResidency {
            resident,
            total: qwen4exp::qwen4_experts::EXPERTS,
            all_warm,
            layers,
        });
        runtime.moe = Some(MoeCoverage {
            w4a8_layers,
            native_cpu_layers: layers.saturating_sub(w4a8_layers),
        });
    })
}

pub struct Qwen4Engine {
    #[cfg(target_os = "linux")]
    _compute: sched::ComputeReservation,
    // Fields drop in order: ctx first (before experts / npu / gpu / model backing buffers are freed).
    ctx: GraphCtx,
    layer_major: bool,
    profile_graph: Option<FgOptions>,
    graph_options: FgOptions,
    kv_v_q4: bool,
    admission: MetalAdmission,
    segmented: bool,
    hot: crate::hot_session::HotSessionPool<Qwen4Snapshot>,
    ladder: TurnLadder,
    expert_monitor: ExpertMonitorSlot,
    _experts: Option<Box<qwen4exp::qwen4_experts::Qwen4Experts>>,
    #[cfg(feature = "flash-npu")]
    _npu: Option<Box<qwen4exp::npu_prefill::Qwen4NpuPrefill>>,
    _gpu: Option<Box<qwen4exp::vk_prefill::Qwen4VkPrefill>>,
    _model: GraphModel,
    sleeping: bool,
    expert_path: std::path::PathBuf,
    #[cfg(feature = "flash-npu")]
    npu_profile: Option<(String, bool, &'static str, bool, &'static str)>,
    context: usize,
    threads: usize,
    threads_verify: usize,
    threads_prompt: usize,
    // Upper bound on useful greedy verification positions in this request.
    verify_end: usize,
    threads_batch: usize,
    logits: Vec<f32>,
    logits_dirty_row: Option<usize>,
    state_id: Option<String>,
    arith_id: String,
    vdraft: Option<Box<vdraft::Draft>>,
    spec_enabled: bool,
    greedy_request: bool,
    strict_greedy: bool,
    mtp: Option<Qwen4Mtp>,
    dflash2: Option<Qwen4DFlash2>,
    // After a RAM rewind the context owns the authoritative token rows.
    // Index them only on the first verifier call, after prompt logits.
    pending_history: bool,
    pending_next_prefill: Option<Vec<u32>>,
    lookup: PromptLookup,
    spec_lbuf: Vec<f32>,
    logit_pool: crate::engine::LogitPool,
    spec_hbuf: Vec<f32>,
    spec_win: SpecRewindWindow,
    adaptive_limit: usize,
    spec_times: (f64, f64),
    spec_drafted: u64,
    spec_accepted: u64,
    spec_cost: ModeSpecCost,
    draft_round: Option<Box<crate::series::Round>>,
    horizon: bool,
    auto_horizon: bool,
    spec_tree: horizon::TreeMode,
    tree_budget: horizon::AdaptiveTreeBudget,
    route_repair_enabled: bool,
    repair: Option<route_repair::Repair>,
    extent: Option<Box<extent_tree::Request>>,
    extent_identity: Option<(u64, u64)>,
    #[cfg(test)]
    swap_budget: Option<SwapBudget>,
    fast_relax_delta: f32,
    fast_gap_lock: f32,
    governor: qwen4exp::qwen4_experts::Governor,
    fast_moe_prune_tau: f32,
    fast_moe_prune_tau_solo: f32,
    fast_moe_min_k: usize,
    fast_moe_edge_first: usize,
    fast_moe_edge_last: usize,
    fast_qsa_top_k: usize,
    fast_vocab_cap: usize,
    fast_npu_verify: VerifyHmxModeGate,
    fast_w4a8: bool,
    strict_tokens: Vec<u32>,
    token_lock_tiers: Vec<u8>,
    tool_call_jump: ToolCallJumpTable,
    lexicon: crate::workspace_sam::Lexicon,
    indent_table: model::dflash::IndentReanchorTable,
    cold_mmap_tick: u64,
    sam_scope: Option<crate::workspace_sam::WorkspaceSamScope>,
    sam_scope_new_turn: bool,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn release_metal_scratch() {
    if qwen4exp::qwen4_experts::metal_qwen_enabled() {
        unsafe extern "C" {
            fn fg_metal_chain_release();
        }
        // SAFETY: synchronized global buffer pools, no engine pointers.
        unsafe { fg_metal_chain_release() };
    }
}

impl Drop for Qwen4Engine {
    fn drop(&mut self) {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        release_metal_scratch();
        if let Some(exp) = &mut self._experts {
            // Stop and join the background pre-warm thread before clearing handles or dropping ctx.
            exp.stop_prewarm();
            // SAFETY: clear raw pointers into `self.ctx` before `self.ctx` drops.
            unsafe {
                exp.set_verify_drop_handles(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                );
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VerifyHmxModeGate {
    npu_verify: bool,
}

impl VerifyHmxModeGate {
    fn set_mode(&mut self, mode: FastMode) {
        self.npu_verify = matches!(mode, FastMode::NearLossless(cfg) if cfg.npu_verify);
    }

    fn clear_if_inactive(&mut self, fast_active: bool) {
        if !fast_active {
            self.npu_verify = false;
        }
    }

    #[cfg(any(feature = "flash-npu", test))]
    #[inline]
    fn resolve(self, configured_min_tokens: usize, fast_active: bool) -> usize {
        if fast_active && self.npu_verify {
            configured_min_tokens
        } else {
            0
        }
    }
}

// A planned route may only be reused with the same exact target.
// Check possible approximations before consulting either planner, even
// when the burst later turns out to be a protected copy.
fn exact_route_target(tau: f32, solo: f32, qsa: usize, union: bool, w4a8: bool, hmx: bool) -> bool {
    tau == 0. && solo == 0. && qsa == 0 && !union && !w4a8 && !hmx
}

type TreeChoice<'a> = &'a mut dyn FnMut(usize, &[f32], Option<u32>) -> u32;
type SpecCycle = (Vec<u32>, usize, Vec<u32>);

// The persistent executor dispatches the first N lanes. Keep the full
// allocation for speculative verification, drafting and MTP catch-up.
fn prompt_width(enabled: bool, decode: usize, batch: usize, cpus: &[usize]) -> usize {
    if enabled
        && matches!(decode, 11 | 12)
        && batch == decode
        && cpus.starts_with(&[4, 8, 1, 5, 9, 2, 6, 10])
    {
        8
    } else {
        batch
    }
}

#[test]
fn quiet_prompt_requires_wide_quiet_executor() {
    let team = [4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 0];
    for n in [11, 12] {
        assert_eq!(prompt_width(true, n, n, &team[..n]), 8);
        assert_eq!(prompt_width(false, n, n, &team[..n]), n);
    }
    assert_eq!(prompt_width(true, 12, 10, &team), 10);
    assert_eq!(
        prompt_width(true, 12, 12, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
        12
    );
}

impl Qwen4Engine {
    #[cfg(feature = "flash-npu")]
    fn attach_npu(
        ctx: &mut GraphCtx,
        npu: &Option<Box<qwen4exp::npu_prefill::Qwen4NpuPrefill>>,
        verify_hmx_allowed: bool,
        routed: u64,
    ) {
        if let Some(npu) = npu {
            let ud =
                (&**npu as *const qwen4exp::npu_prefill::Qwen4NpuPrefill) as *mut std::ffi::c_void;
            // SAFETY: `_npu` is boxed (stable heap address) and dropped after `ctx`.
            unsafe {
                ctx.set_npu_mm_fn(
                    Some(qwen4exp::npu_prefill::Qwen4NpuPrefill::callback()),
                    ud,
                    npu.min_tokens,
                );
                let verify_min = if verify_hmx_allowed {
                    npu.verify_hmx_min_tokens()
                } else {
                    0
                };
                ctx.set_npu_verify_layers(verify_min, routed);
                ctx.set_npu_limits(npu.max_act_bytes(), npu.max_out_bytes());
                ctx.set_npu_hc_mix_fn(
                    Some(qwen4exp::npu_prefill::Qwen4NpuPrefill::hc_mix_callback()),
                    ud,
                );
                if npu.supports_hc_chain() {
                    ctx.set_npu_hc_chain_fn(
                        Some(qwen4exp::npu_prefill::Qwen4NpuPrefill::hc_chain_mix_callback()),
                        ud,
                    );
                }
            };
        }
    }

    fn open_experts(
        ctx: &mut GraphCtx,
        weights: &gguf::qwen4::Weights,
        path: &Path,
        mtp_context: Option<usize>,
        streamed_width: Option<usize>,
        #[cfg(feature = "flash-npu")] npu: Option<&qwen4exp::npu_prefill::Qwen4NpuPrefill>,
    ) -> std::result::Result<Box<qwen4exp::qwen4_experts::Qwen4Experts>, String> {
        let extra_buf =
            qwen4exp::qwen4_experts::Qwen4Experts::graph_reserve(ctx, mtp_context.is_some())
                // blk.40 has a separate slab outside the target's state_bytes().
                .saturating_add(mtp_context.map_or(0, |n| ctx.mtp_compact_bytes_at(n) as u64));
        #[cfg(feature = "flash-npu")]
        let exp_res = qwen4exp::qwen4_experts::Qwen4Experts::open_with_npu_for_executor(
            weights,
            path,
            extra_buf,
            ctx.executor_cpus(),
            streamed_width,
            npu,
        );
        #[cfg(not(feature = "flash-npu"))]
        let exp_res = qwen4exp::qwen4_experts::Qwen4Experts::open_for_executor(
            weights,
            path,
            extra_buf,
            ctx.executor_cpus(),
            streamed_width,
        );
        let mut exp = exp_res?;

        #[cfg(feature = "flash-npu")]
        if let Some(npu) = npu {
            // SAFETY: `_experts` is declared before `_npu` on `Qwen4Engine` and dropped first.
            unsafe {
                exp.set_npu(npu as *const qwen4exp::npu_prefill::Qwen4NpuPrefill);
            }
        }
        let (al_ptr, surv_ptr, en_ptr) = ctx.verify_drop_handles();
        // SAFETY: cleared in `Drop for Qwen4Engine` before `ctx` drops.
        unsafe {
            exp.set_verify_drop_handles(al_ptr, surv_ptr, en_ptr);
        }
        let ud = (&*exp as *const qwen4exp::qwen4_experts::Qwen4Experts) as *mut std::ffi::c_void;
        // SAFETY: `_experts` is boxed (stable heap address) and dropped after `ctx`.
        unsafe {
            ctx.set_expert_fn(Some(qwen4exp::qwen4_experts::Qwen4Experts::callback()), ud);
        }
        // Split launch/wait nodes only support the native expert pool.
        ctx.set_expert_async(!exp.oxq2h_configured());
        if !exp.stream_r4() && qwen4exp::qwen4_experts::Qwen4Experts::prewarm_enabled_from_env() {
            exp.bind_verify_prewarm(ctx);
            qwen4exp::qwen4_experts::Qwen4Experts::start_background_prewarm(&mut exp);
        }
        Ok(exp)
    }

    /// Local scheduling identity only. The target GGUF contains its tokenizer.
    /// Caller supplies the current request generation, never an authentication key.
    pub fn extent_binding(&self, epoch: u64) -> Option<proposal_spans::Binding> {
        let (tokenizer, checkpoint) = self.extent_identity?;
        Some(proposal_spans::Binding {
            epoch,
            tokenizer,
            checkpoint,
            neural: Source::DFlash2,
            vocab: self.logits.len(),
        })
    }

    /// Disabled by default. Install after strict prefill for one request only.
    /// No target or draft KV is held by the planner.
    pub fn install_extent_request(&mut self, request: extent_tree::Request) -> Result<()> {
        if self.dflash2.is_none()
            || self.is_fast_mode_active()
            || self.extent_binding(request.binding().epoch) != Some(request.binding())
            || request.snapshot.epoch != request.binding().epoch
            || !(1..=16).contains(&request.rows)
        {
            return Err(EngineError("incompatible extent request".into()));
        }
        self.extent = Some(Box::new(request));
        Ok(())
    }

    pub fn extent_request(&mut self) -> Option<&mut extent_tree::Request> {
        self.extent.as_deref_mut()
    }

    pub fn end_extent_request(&mut self) {
        self.repair = None;
        self.extent = None;
    }

    pub fn open(path: &Path, context: usize, threads: usize, threads_batch: usize) -> Result<Self> {
        Self::open_with_mtp_and_npu(path, context, threads, threads_batch, 0, &[], None)
    }

    pub fn open_with_mtp(
        path: &Path,
        context: usize,
        threads: usize,
        threads_batch: usize,
        spec_depth: usize,
        extra_vocab_ids: &[i32],
    ) -> Result<Self> {
        Self::open_with_mtp_and_npu(
            path,
            context,
            threads,
            threads_batch,
            spec_depth,
            extra_vocab_ids,
            None,
        )
    }

    pub fn open_with_mtp_and_npu(
        path: &Path,
        context: usize,
        threads: usize,
        threads_batch: usize,
        spec_depth: usize,
        extra_vocab_ids: &[i32],
        npu_mode: Option<&str>,
    ) -> Result<Self> {
        Self::open_with_mtp_npu_gpu(
            path,
            context,
            threads,
            threads_batch,
            spec_depth,
            extra_vocab_ids,
            npu_mode,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_with_mtp_npu_gpu(
        path: &Path,
        context: usize,
        threads: usize,
        threads_batch: usize,
        spec_depth: usize,
        extra_vocab_ids: &[i32],
        npu_mode: Option<&str>,
        gpu_mode: Option<&str>,
    ) -> Result<Self> {
        Self::open_with_options(
            path,
            context,
            threads,
            threads_batch,
            spec_depth,
            extra_vocab_ids,
            npu_mode,
            gpu_mode,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_with_options(
        path: &Path,
        context: usize,
        threads: usize,
        threads_batch: usize,
        spec_depth: usize,
        extra_vocab_ids: &[i32],
        npu_mode: Option<&str>,
        gpu_mode: Option<&str>,
        kv_v_q4: bool,
    ) -> Result<Self> {
        Self::open_with_dflash(
            path,
            context,
            threads,
            threads_batch,
            spec_depth,
            extra_vocab_ids,
            npu_mode,
            gpu_mode,
            kv_v_q4,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_with_dflash(
        path: &Path,
        context: usize,
        threads: usize,
        threads_batch: usize,
        spec_depth: usize,
        extra_vocab_ids: &[i32],
        npu_mode: Option<&str>,
        gpu_mode: Option<&str>,
        kv_v_q4: bool,
        draft_model: Option<&Path>,
    ) -> Result<Self> {
        Self::open_placed(
            path,
            context,
            threads,
            threads_batch,
            spec_depth,
            extra_vocab_ids,
            npu_mode,
            gpu_mode,
            kv_v_q4,
            draft_model,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_placed(
        path: &Path,
        context: usize,
        threads: usize,
        threads_batch: usize,
        spec_depth: usize,
        extra_vocab_ids: &[i32],
        npu_mode: Option<&str>,
        gpu_mode: Option<&str>,
        kv_v_q4: bool,
        draft_model: Option<&Path>,
        team: Option<&[usize]>,
    ) -> Result<Self> {
        if !(1..=1_048_576).contains(&context) || threads == 0 || threads_batch == 0 {
            return Err(EngineError(
                "invalid Qwen4 context size or thread count".into(),
            ));
        }
        let (threads, threads_batch) = if let Some(team) = team {
            if team.is_empty() {
                return Err(EngineError("empty compute mask".into()));
            }
            (threads.min(team.len()), threads_batch.min(team.len()))
        } else {
            (threads, threads_batch)
        };
        // Keep explicit widths larger than a restricted mask from triggering
        // the oversubscribed OpenMP fallback on every graph dispatch.
        #[cfg(target_os = "linux")]
        let (threads, threads_batch) = {
            let available = sched::online_allowed_cpus().len().max(1);
            (threads.min(available), threads_batch.min(available))
        };
        #[cfg(target_os = "linux")]
        let reservation = {
            let width = threads.max(threads_batch);
            let compute = team.map(|t| t[..width].to_vec()).unwrap_or_else(|| {
                qwen4exp::graph::executor_cpus(
                    Path::new("/sys/devices/system/cpu"),
                    &sched::online_allowed_cpus(),
                    width,
                )
            });
            sched::ComputeReservation::new(&compute)
        };
        let use_dflash2 = spec_depth > 0 && draft_model.is_some_and(model::dflash::is_dflash2_gguf);
        let weights = gguf::qwen4::Weights::open(path).map_err(EngineError)?;
        let mut model = GraphModel::qwen4_35b_from_weights(&weights).map_err(EngineError)?;
        // Drop clean mmap PTEs for `token_embd.weight` (already shadowed by `fg_tok_cache`)
        // and cold PLE shard pages right after loading.
        model.release_cold_mmap_pages();
        // Qualify the extra head separately from native-only MTP. An opt-in
        // never bypasses memory admission, even with a pinned draft depth.
        let cascade = use_dflash2
            && std::env::var("OXE_DFLASH2_MTP_CASCADE").as_deref() == Ok("1")
            && qwen4exp::qwen4_experts::Qwen4Experts::admit_cascade(&weights, context);
        let mtp_attached =
            if (!use_dflash2 || cascade) && spec_depth > 0 && cfg!(target_arch = "aarch64") {
                let ids = qwen4exp::mtp_vocab::startup_ids(path, extra_vocab_ids);
                match model.attach_qwen4_35b_mtp(&weights, &ids) {
                    Ok(attached) => attached,
                    Err(e) => {
                        eprintln!("qwen4-mtp: disabled ({e})");
                        false
                    }
                }
            } else {
                false
            };
        #[cfg(feature = "flash-npu")]
        let (npu, effective_npu_mode) = if let Some(mode) = npu_mode {
            match qwen4exp::npu_prefill::Qwen4NpuPrefill::open_for_cpus(
                &weights,
                mode,
                qwen4exp::npu_prefill::DEFAULT_MIN_TOKENS,
                mtp_attached,
                &team
                    .map(|cpus| cpus[..threads.max(threads_batch)].to_vec())
                    .unwrap_or_else(|| {
                        qwen4exp::graph::executor_cpus(
                            Path::new("/sys/devices/system/cpu"),
                            &sched::online_allowed_cpus(),
                            threads.max(threads_batch),
                        )
                    }),
            ) {
                Ok(npu) => {
                    for name in npu.tensor_names() {
                        model.mark_npu(name).map_err(EngineError)?;
                    }
                    eprintln!(
                        "qwen4-npu: enabled {mode} prefill ({} dense linears, {:.2} GiB {:?}, min_tokens={})",
                        npu.num_linears(),
                        npu.placed_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        npu.fmt,
                        npu.min_tokens,
                    );
                    (Some(npu), Some(mode))
                }
                Err(e) if crate::oxe_engine::npu_strict_enabled() => {
                    return Err(EngineError(e));
                }
                Err(e) => {
                    let cma = crate::oxe_engine::read_proc_cma_meminfo();
                    eprintln!(
                        "{}",
                        crate::oxe_engine::format_npu_fallback_warning(mode, &e, cma)
                    );
                    (None, None)
                }
            }
        } else {
            (None, None)
        };
        #[cfg(not(feature = "flash-npu"))]
        let effective_npu_mode = {
            if let Some(mode) = npu_mode {
                return Err(EngineError(format!(
                    "qwen4-npu: mode {mode:?} requires building with --features flash-npu"
                )));
            }
            None::<&str>
        };
        let gpu = if let Some(mode) = gpu_mode {
            if mode != "vulkan" && mode != "auto" {
                return Err(EngineError(format!(
                    "qwen4-gpu: unsupported mode {mode:?} (expected vulkan or auto)"
                )));
            }
            // W8 block-32 weights take only 1.0625 B/weight (~1.9x smaller than FP16):
            // - TRI mode: all 40 `ssm_out` + `attn_output` linears fit in ~340 MiB (budget 360 MiB),
            //   keeping 256/256 experts 100% resident with >20 GiB free.
            // - Standalone Vulkan mode: all 40 largest `[2048, 8192]` linears fit in ~680 MiB (budget 720 MiB).
            let tri_mode = effective_npu_mode.is_some();
            let budget = if tri_mode {
                360usize << 20
            } else {
                720usize << 20
            };
            match qwen4exp::vk_prefill::Qwen4VkPrefill::open(
                &weights,
                budget,
                qwen4exp::vk_prefill::DEFAULT_MIN_TOKENS,
                tri_mode,
            ) {
                Ok(g) => {
                    for name in g.tensor_names() {
                        model.mark_gpu(name).map_err(EngineError)?;
                    }
                    eprintln!(
                        "qwen4-gpu: enabled Vulkan W8 prefill ({} dense linears, {:.2} GiB W8, min_tokens={})",
                        g.num_linears(),
                        g.placed_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        g.min_tokens,
                    );
                    Some(g)
                }
                Err(e) if mode == "auto" => {
                    eprintln!("qwen4-gpu: auto skipped ({e})");
                    None
                }
                Err(e) => return Err(EngineError(e)),
            }
        } else {
            None
        };
        // The graph pads visible attention cells to 256 positions.
        let padded_ctx = context.next_multiple_of(256) as u32;
        let mut ctx = GraphCtx::try_new_kv(&model, padded_ctx, kv_v_q4).map_err(EngineError)?;
        if let Some(team) = team {
            ctx.set_executor_cpus(&team[..threads.max(threads_batch)]);
        } else {
            ctx.set_executor_capacity(threads.max(threads_batch));
        }
        if kv_v_q4 {
            eprintln!("qwen4-kv: enabled opt-in Q4_0 V-cache (K=Q8_0, V=Q4_0)");
        }
        if let Some(budget) = ctx.kv_pager_budget() {
            eprintln!(
                "qwen4-kv: enabled 100% bit-exact NVMe-paged QSA KV (n_ctx={}, idx_k={:.1} MiB, hot_cache={:.1} MiB, ram_saved={:.2} GiB)",
                padded_ctx,
                budget.indexer_k_bytes as f64 / (1024.0 * 1024.0),
                budget.hot_cache_bytes as f64 / (1024.0 * 1024.0),
                budget.ram_saved_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        #[cfg(feature = "flash-npu")]
        Self::attach_npu(&mut ctx, &npu, false, 0);
        if let Some(ref gpu) = gpu {
            let ud =
                (&**gpu as *const qwen4exp::vk_prefill::Qwen4VkPrefill) as *mut std::ffi::c_void;
            // SAFETY: `_gpu` is boxed (stable heap address) and dropped after `ctx`.
            unsafe {
                ctx.set_gpu_mm_fn(
                    Some(qwen4exp::vk_prefill::Qwen4VkPrefill::callback()),
                    ud,
                    gpu.min_tokens,
                )
            };
        }
        let mut mtp = if mtp_attached {
            match ctx.mtp_init() {
                Ok(()) => {
                    qwen4exp::mtp_graph::set_verify_cache(true);
                    let h_dim = ctx.h_dim();
                    let d = mtp_limit(spec_depth, use_dflash2, cfg!(target_vendor = "apple"))
                        .clamp(1, if spec_tree::budget().is_some() { 5 } else { 4 });
                    eprintln!(
                        "qwen4-mtp: enabled built-in blk.40 head (depth={d}, h_dim={h_dim}, draft_vocab=16384)"
                    );
                    Some(Qwen4Mtp::new(h_dim, d, d))
                }
                Err(e) => {
                    eprintln!("qwen4-mtp: ctx init failed ({e}); running without speculation");
                    None
                }
            }
        } else {
            None
        };
        let mut dflash2 = if use_dflash2 {
            let draft_path = draft_model.unwrap();
            let t_ld = std::time::Instant::now();
            // DFlash2 reopens a single GGUF to build its draft vocabulary.
            // The first shard may contain only metadata.
            let output_file = weights
                .tensors
                .iter()
                .find(|(_, t)| t.name == "output.weight")
                .and_then(|(shard, _)| weights.files.get(*shard))
                .ok_or_else(|| EngineError("missing Qwen4 output shard".into()))?;
            let df_model = model::dflash::DFlash2Model::load_with_ctx(
                draft_path,
                &output_file.path,
                qwen4exp::qwen4_experts::LAYERS,
                qwen4exp::qwen4_experts::N_EMBD,
                qwen4exp::model::N_VOCAB,
                Some(context),
                threads_batch,
                model.repacked_output_weight().is_some(),
                |tok, out| model.embed_token(tok, out),
            )
            .map_err(EngineError)?;
            let tap_layers_i32: Vec<i32> =
                df_model.cfg.tap_layers.iter().map(|&l| l as i32).collect();
            ctx.set_dflash_taps_mode(&tap_layers_i32, df_model.cfg.tap_hc_mixed)
                .map_err(EngineError)?;
            qwen4exp::mtp_graph::set_verify_cache(true);
            let conf_thresh = std::env::var("OXE_DFLASH2_CONF_THRESH")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            let sam_enabled = model::dflash::sam_enabled_from_env();
            let tree_enabled = model::dflash::dflash2_tree_enabled_from_env();
            let hybrid_tree_enabled = dflash2_hybrid_tree_from_env();
            // On 256-expert Qwen4-35B-A3B, 2-block chaining (`T = 9..15`) activates ~2x more
            // unique experts per verify step than 1-block (`T <= 8`) and hurts code decode; keep
            // 2-block opt-in via an explicit depth or OXE_SPEC_2BLOCK on Qwen4.
            let two_block_env = std::env::var("OXE_SPEC_2BLOCK")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            let (max_d, two_block_enabled) =
                dflash2_limits(spec_depth, df_model.cfg.max_draft_tokens(), &two_block_env);
            let two_block_disabled_by_env =
                matches!(two_block_env.as_str(), "0" | "false" | "off" | "no");
            let hot_vocab = DFlash2HotVocab::from_env(qwen4exp::model::N_VOCAB);
            let tree_tau_stop = std::env::var("OXE_DFLASH2_TREE_TAU_STOP")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(model::dflash::DEFAULT_DFLASH2_TREE_TAU_STOP);
            let dflash_threads = if sched::calibrated_x_plus() {
                threads_batch
            } else {
                threads
            };
            let cpus = if ctx.executor_cpus().is_empty() {
                qwen4exp::graph::executor_cpus(
                    Path::new("/sys/devices/system/cpu"),
                    &sched::online_allowed_cpus(),
                    dflash_threads,
                )
            } else {
                ctx.executor_cpus()
                    .iter()
                    .copied()
                    .take(dflash_threads)
                    .collect()
            };
            // Short 100 us idle spin so DFlash2's worker threads stay warm across consecutive
            // layer barriers during drafting, then park cleanly during ggml's verify!
            // `sched::Pool::new` pins the caller thread to `cpus[0]`; save & restore the caller's
            // CPU affinity mask right after creation so ggml's OpenMP / `ex_tp` worker threads
            // spawned later do NOT inherit a 1-core mask and pile onto CPU 0!
            let saved_affinity = sched::thread_affinity(0)
                .map_err(|e| EngineError(format!("dflash2 affinity: {e}")))?;
            let pool = sched::Pool::new(&cpus, std::time::Duration::from_micros(100))
                .map_err(|e| EngineError(format!("dflash2 pool: {e}")))?;
            sched::set_thread_affinity(0, &saved_affinity)
                .map_err(|e| EngineError(format!("restore dflash2 affinity: {e}")))?;
            eprintln!(
                "qwen4-dflash2: enabled {} (quant={}, vocab={}, hot_prefix={}, depth={max_d}, tree={tree_enabled}, hybrid_tree={hybrid_tree_enabled}, two_block={two_block_enabled}, tap={}@{:?}, swa={}, causal={}, sam={}, {:.1} MiB, loaded in {:.0}ms; blk.40 MTP={})",
                draft_path.display(),
                df_model.quant.name(),
                df_model.vocab_desc(),
                if hot_vocab.base_prefix == 0 {
                    "full".to_string()
                } else {
                    format!("{}+{}dyn", hot_vocab.base_prefix, DFLASH2_HOT_DYN_CAP)
                },
                if df_model.cfg.tap_hc_mixed { "hc_mixed" } else { "hc_stream_mean" },
                df_model.cfg.tap_layers,
                df_model.cfg.sliding_window,
                df_model.cfg.causal,
                sam_enabled,
                df_model.weight_bytes() as f64 / (1024.0 * 1024.0),
                t_ld.elapsed().as_secs_f64() * 1e3,
                mtp.is_some(),
            );
            let tap_dim = df_model.tap_dim();
            let de = df_model.cfg.n_embd;
            Some(Qwen4DFlash2 {
                anchor_emb: vec![0.0f32; de],
                model: df_model,
                pool,
                sam: model::dflash::SuffixAutomaton::new(),
                recycler: model::dflash::TokenRecycler::new(),
                ouroboros: model::dflash::OuroborosPool::new(),
                episodic: model::episodic::EpisodicDraftMemory::new(),
                copyro_bandit: model::dflash::CoPyroBandit::new(),
                cascade: Cascade::default(),
                guard: model::dflash::DsparkGuard::new(),
                copy_survivals: model::dflash::CopySurvivalEstimator::new(),
                hot_vocab,
                sam_enabled,
                tree_enabled,
                hybrid_tree_enabled,
                two_block_enabled,
                two_block_explicit: two_block_enabled,
                two_block_disabled_by_env,
                tree_tau_stop,
                sam_draft_buf: Vec::with_capacity(qwen4exp::mtp_graph::MAX_VERIFY),
                copyro_seed_buf: Vec::with_capacity(model::dflash::COPYRO_MAX_SEED_SLOTS),
                copyro_emb_buf: vec![0.0f32; model::dflash::COPYRO_MAX_SEED_SLOTS * de],
                tap_gather_buf: vec![0.0f32; qwen4exp::mtp_graph::MAX_VERIFY * tap_dim],
                max_depth: max_d,
                depth: max_d,
                conf_thresh,
                steps: 0,
                tree_steps: 0,
                hybrid_steps: 0,
                cheap_tree_steps: 0,
                reanchor_steps: 0,
                two_block_steps: 0,
                sam_steps: 0,
                workspace_sam_steps: 0,
                sam_drafted: 0,
                sam_accepted: 0,
                draft_s: 0.0,
                verify_s: 0.0,
                dropped_steps: 0,
                total_lanes_planned: 0,
                total_lanes_active: 0,
            })
        } else {
            None
        };
        // Drop clean single-use GGUF shard & draft read cache from pre-admission
        // dense/MTP/DFlash2/NPU loading before sizing the expert arena so cgroup
        // `memory.current` and `VmRSS` reflect live working set rather than stale
        // page cache (unlocks full 256/256 residency under MemoryMax=26G / 0 B swap).
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            model.release_all_mmap_pages();
            for shard in &weights.files {
                // SAFETY: advisory read-only cache eviction on open shard FD.
                unsafe {
                    libc::posix_fadvise(shard.file().as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                }
            }
            if let Some(dp) = draft_model.filter(|_| use_dflash2) {
                if let Ok(f) = std::fs::File::open(dp) {
                    // SAFETY: advisory read-only cache eviction on draft file FD.
                    unsafe {
                        libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                    }
                }
            }
        }
        // On X Plus the seventh prefill worker would displace the second NVMe reader.
        let streamed_width = (sched::is_snapdragon()
            && sched::online_allowed_cpus().len() == 8
            && threads == 6
            && threads_batch == 7
            && ctx.executor_cpus().len() == 7)
            .then_some(6);
        let experts = if cfg!(target_arch = "aarch64") {
            match Self::open_experts(
                &mut ctx,
                &weights,
                path,
                mtp.as_ref().map(|_| context),
                streamed_width,
                #[cfg(feature = "flash-npu")]
                npu.as_deref(),
            ) {
                Ok(exp) => Some(exp),
                Err(e) => {
                    sched::forbid_fallback("Qwen4 R4 expert admission");
                    eprintln!("qwen4-r4: disabled ({e}); falling back to mapped experts");
                    None
                }
            }
        } else {
            None
        };
        // Residency is known only after admitting expert slabs.
        #[cfg(feature = "flash-npu")]
        crate::routing::w4a8_coverage(experts.as_deref().filter(|e| e.w4a8_mask() != 0));
        let resident = experts.as_ref().is_some_and(|e| e.is_fully_resident());
        let high_resident = resident
            || (sched::calibrated_x_plus()
                && experts.as_ref().is_some_and(|e| e.is_high_resident()));
        // Keep all 7 quiet compute cores on high-residency 32 GiB X Plus hosts
        // (quota >= 160/256, leaving CPU 0 as dedicated NVMe/IRQ core); only
        // reserve a second NVMe core when low-RAM streaming (quota < 160).
        let low_ram_streamed = experts.as_ref().is_some_and(|e| e.quota_per_layer < 160);
        let threads_batch = if let Some(width) = streamed_width.filter(|_| low_ram_streamed) {
            let cpus = ctx.executor_cpus()[..width].to_vec();
            ctx.set_executor_cpus(&cpus);
            width
        } else {
            threads_batch
        };
        let threads_prompt = if matches!(effective_npu_mode, Some("device" | "auto"))
            && crate::cpu_pools::x1_elite()
            && threads == 8
            && (10..=11).contains(&threads_batch)
            && std::env::var("OXE_QWEN4_QUIET_PREFILL").as_deref() != Ok("0")
        {
            // Keep 4K Hexagon device prefill on the optimal 8-core quiet team while
            // letting `threads_verify = 10` accelerate wide `T >= 12` SAM/Burst-24 verify.
            threads
        } else {
            prompt_width(
                matches!(effective_npu_mode, Some("device" | "auto"))
                    && std::env::var("OXE_QWEN4_QUIET_PREFILL").as_deref() == Ok("1"),
                threads,
                threads_batch,
                ctx.executor_cpus(),
            )
        };
        let threads_verify = if matches!(effective_npu_mode, Some("device" | "auto"))
            && std::env::var("OXE_QWEN4_VERIFY_DECODE_TEAM").as_deref() == Ok("1")
        {
            threads
        } else {
            threads_batch
        };
        eprintln!("qwen4: threads(dec,verify,prefill)=({threads},{threads_verify},{threads_prompt}) compute_cpus={:?} dflash2_cpus={:?}",
            ctx.executor_cpus(), dflash2.as_ref().map_or(&[][..], |df| df.pool.cpus()));
        #[cfg(target_os = "linux")]
        {
            let mut reserved = ctx.executor_cpus().to_vec();
            if let Some(df) = &dflash2 {
                for &c in df.pool.cpus() {
                    if !reserved.contains(&c) {
                        reserved.push(c);
                    }
                }
            }
            let allowed = sched::online_allowed_cpus();
            let spare = qwen4exp::qwen4_experts::spare_io_cpus(&allowed, &reserved);
            if !spare.is_empty() && model.set_ple_io_cpus(&spare) {
                eprintln!("qwen4-ple: pinned oxe-ple-io worker to spare io_cpus={spare:?}");
            } else if spare.is_empty() {
                if let Some(&svc_cpu) = allowed.first() {
                    if model.set_ple_io_cpus(&[svc_cpu]) {
                        eprintln!("qwen4-ple: pinned oxe-ple-io worker to service cpu=[{svc_cpu}]");
                    }
                }
            }
        }
        if let Some(df) = &mut dflash2 {
            df.guard.set_resident(high_resident);
        }
        if spec_tree::LINUX_ARM && !high_resident {
            if let Some(m) = &mut mtp {
                m.budget = None;
                m.max_depth = m.max_depth.min(3);
                m.depth = m.max_depth;
            }
        }
        // Only overlap shexp ahead of routed experts when residency < 90% (frequent NVMe misses);
        // at >= 90% residency, zero-barrier FG_FUSE_COMB is faster.
        let overlap_shexp = experts.as_ref().is_some_and(|e| e.quota_per_layer < 230);
        let profile_graph = std::env::var("OXE_QWEN4_PROFILE").as_deref() == Ok("1");
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let profile_graph =
            profile_graph || std::env::var("OXE_METAL_RESIDENT_PROFILE").as_deref() == Ok("1");
        let graph_options = FgOptions {
            shexp_first: i32::from(overlap_shexp),
            batch_min_tokens: if experts.is_some() { 1 } else { 0 },
            rs_view: 1,
            executor: 1,
            // Enable all S-c fused phases with NEON fast paths (bar->param == 1) + 2-bank zero-copy GDN:
            // P1 folded hc_mix (1), P5 router (2), P6 shexp+combine (4), P2 hc_post (8),
            // P3+P4 GDN pre/post (16), and P7 attn pre/post (32).
            fuse: 1 | 2 | 4 | 8 | 16 | 32,
            ..FgOptions::default()
        };
        ctx.set_options(&graph_options);
        qwen4exp::graph::set_dense_gemm(true);
        #[cfg(feature = "flash-npu")]
        let (qsa_attn_tag, w4a8_moe_active, w8a8_dense_tag) =
            npu.as_deref().map_or(("qsa-off", false, "off"), |n| {
                (
                    n.qsa_attn_identity(),
                    admitted_w4a8(experts.as_deref()),
                    n.w8a8_identity(),
                )
            });
        #[cfg(not(feature = "flash-npu"))]
        let (qsa_attn_tag, w4a8_moe_active, w8a8_dense_tag) = ("qsa-off", false, "off");
        let has_mtp = usize::from(mtp.is_some());
        let mut prefix = format_qwen4_state_id_prefix(
            context,
            threads,
            threads_batch,
            has_mtp,
            kv_v_q4,
            w4a8_moe_active,
            w8a8_dense_tag,
        );
        if model.compact_latin_head() {
            prefix.push_str(" latin-head=v1");
        }
        let admission = metal_admission(&mut ctx, experts.as_deref())?;
        let gpu_mode = gpu.as_ref().map(|_| "vulkan");
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let lab = admission.resident
            && dflash2.is_none()
            && qwen4exp::qwen4_experts::metal_chain_limit() == 32768;
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let lab = false;
        let segmented = lab && std::env::var("OXE_METAL_LONG_CHAIN_SEGMENT").as_deref() == Ok("1");
        let budget = if lab && std::env::var("OXE_TURN_STATE_LADDER").as_deref() == Ok("1") {
            let mb = std::env::var("OXE_TURN_STATE_LADDER_MB")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or_else(|| TurnLadder::default_mib(crate::cache::meminfo().0));
            // The 35 GiB lab admission leaves 3 GiB beyond the 16K plan.
            // Reserve at least 1 GiB of that margin for KV and staging.
            (mb.min(2048) as usize) << 20
        } else {
            0
        };
        let mut tag = admission.tag(kv_v_q4, mtp.is_some());
        if admission.step && dflash2.is_some() {
            // Previously the presence of taps forced CPU verification despite
            // Metal admission. Keep those persisted continuations separate.
            tag.push_str(":metal-taps-v1");
        }
        if threads_verify != threads_batch {
            tag.push_str(&format!(":verify-team={threads_verify}"));
        }
        if threads_prompt != threads_batch {
            tag.push_str(&format!(":prompt-team={threads_prompt}"));
        }
        #[cfg(feature = "flash-npu")]
        if effective_npu_mode.is_some() && experts.is_some() {
            let setting = std::env::var("OXE_NPU_MOE_PCT").ok();
            let split = |nth| qwen4exp::qwen4_experts::moe_split_identity(setting.as_deref(), nth);
            tag.push_str(&format!(
                ":hmx-moe={}:{}",
                split(threads),
                split(threads_prompt)
            ));
        }
        let layer_major = cfg!(all(
            feature = "flash-npu",
            target_os = "linux",
            target_arch = "aarch64"
        )) && std::env::var("OXE_QWEN4_LAYER_MAJOR")
            .is_ok_and(|v| v.trim() == "1")
            && matches!(effective_npu_mode, Some("auto" | "device"))
            && experts.as_ref().is_some_and(|e| !e.oxq2h_configured())
            && !w4a8_moe_active
            && !profile_graph
            && dflash2.is_none()
            && crate::generate::turbo_skip_moe_keep_pct().is_none()
            && std::env::var("OXE_NPU_CAL_DYN").as_deref() != Ok("1")
            && std::env::var("OXE_MOE_MULTIWAVE").as_deref() != Ok("0");
        tag.push_str(layer_major_tag(layer_major));
        if lab {
            eprintln!("qwen4: experimental Metal prompt schedule may change strict outputs");
            tag.push_str(&format!(":m3-seg={segmented}:ladder={budget}"));
        }
        if gpu_mode.is_some() {
            prefix.push_str(" gpu=vulkan");
        }
        // Admission compares the tail of the identity with the live shard
        // metadata on wake, so the backend tag belongs before all shards.
        let prefix = if std::env::var("OXE_GDN_WY_CHUNK").as_deref() == Ok("32") {
            format!("{prefix} wy=32")
        } else {
            prefix
        };
        let state_id = weights
            .files
            .iter()
            .try_fold(prefix + &tag, |mut id, shard| {
                let m = shard.file().metadata().ok()?;
                use std::fmt::Write as _;
                write!(
                    id,
                    " shard={}:{}:{}:{}.{}",
                    m.dev(),
                    m.ino(),
                    m.len(),
                    m.ctime(),
                    m.ctime_nsec()
                )
                .ok()?;
                Some(id)
            });
        let arith_id = format_qwen4_arith_id(
            effective_npu_mode,
            gpu_mode,
            kv_v_q4,
            qsa_attn_tag,
            w4a8_moe_active,
            w8a8_dense_tag,
        ) + &tag;
        if spec_depth > 0 && mtp.is_none() && dflash2.is_none() {
            qwen4exp::mtp_graph::set_verify_cache(true);
            eprintln!(
                "qwen4-spec: standalone prompt-lookup enabled (max_depth={PL_MAX_DEPTH}, no blk.40 MTP head)"
            );
        }
        let (tool_call_jump, indent_table, lexicon, sources) =
            match tokenizer::Tokenizer::from_gguf(path) {
                Ok(tok) => (
                    ToolCallJumpTable::from_tokenizer(&tok),
                    indent_table_from_tokenizer(&tok),
                    crate::workspace_sam::Lexicon::from_tokenizer(&tok),
                    sources::Sources::load(&tok),
                ),
                Err(_) => (
                    ToolCallJumpTable::default(),
                    model::dflash::IndentReanchorTable::default(),
                    Default::default(),
                    Default::default(),
                ),
            };
        let mut spec_cost = ModeSpecCost::new();
        if let Some(ref exp) = experts {
            spec_cost.set_expert_bytes(exp.avg_expert_bytes());
        }
        let extent_identity = dflash2.as_ref().and_then(|_| {
            use std::hash::{Hash, Hasher};
            let mut target = std::collections::hash_map::DefaultHasher::new();
            state_id.as_ref()?.hash(&mut target);
            arith_id.hash(&mut target);
            let m = draft_model?.metadata().ok()?;
            let mut draft = std::collections::hash_map::DefaultHasher::new();
            (m.dev(), m.ino(), m.len(), m.ctime(), m.ctime_nsec()).hash(&mut draft);
            Some((target.finish(), draft.finish()))
        });
        Ok(Self {
            #[cfg(target_os = "linux")]
            _compute: reservation,
            ctx,
            sleeping: false,
            expert_path: path.to_owned(),
            #[cfg(feature = "flash-npu")]
            npu_profile: effective_npu_mode.map(|mode| {
                (
                    mode.to_owned(),
                    mtp_attached,
                    qsa_attn_tag,
                    w4a8_moe_active,
                    w8a8_dense_tag,
                )
            }),
            admission,
            segmented,
            hot: crate::hot_session::HotSessionPool::configured(),
            ladder: TurnLadder {
                budget,
                ..Default::default()
            },
            expert_monitor: std::sync::Arc::new(arc_swap::ArcSwapOption::from(
                experts.as_ref().map(|e| e.monitor()),
            )),
            _experts: experts,
            #[cfg(feature = "flash-npu")]
            _npu: npu,
            _gpu: gpu,
            _model: model,
            pending_next_prefill: None,
            context,
            threads,
            threads_verify,
            threads_prompt,
            verify_end: context,
            threads_batch,
            logits: vec![0.; qwen4exp::model::N_VOCAB],
            logits_dirty_row: None,
            layer_major,
            profile_graph: profile_graph.then_some(graph_options),
            graph_options,
            kv_v_q4,
            // Per-node dispatch bypasses the normal executor. Keep diagnostic KV private.
            state_id: if profile_graph { None } else { state_id },
            arith_id,
            vdraft: if spec_depth > 0 {
                vdraft::Draft::configured(effective_npu_mode.is_none(), qwen4exp::model::N_VOCAB)
                    .map_err(EngineError)?
            } else {
                None
            },
            spec_enabled: spec_depth > 0,
            greedy_request: false,
            strict_greedy: false,
            pending_history: false,
            lookup: PromptLookup {
                sources,
                native_sam: (mtp.is_some()
                    && dflash2.is_none()
                    && model::dflash::sam_enabled_from_env())
                .then(model::dflash::SuffixAutomaton::new),
                ..PromptLookup::new()
            },
            mtp,
            dflash2,
            spec_lbuf: Vec::new(),
            logit_pool: Default::default(),
            spec_hbuf: Vec::new(),
            spec_win: SpecRewindWindow::new(),
            adaptive_limit: usize::MAX,
            spec_times: (0., 0.),
            spec_drafted: 0,
            spec_accepted: 0,
            spec_cost,
            draft_round: None,
            horizon: horizon::enabled(),
            auto_horizon: false,
            spec_tree: horizon::TreeMode::from_env(),
            tree_budget: Default::default(),
            route_repair_enabled: std::env::var("OXE_ROUTE_REPAIR")
                .map_or(true, |v| matches!(v.trim(), "auto" | "1")),
            repair: None,
            extent: None,
            extent_identity,
            #[cfg(test)]
            swap_budget: None,
            fast_relax_delta: 0.0,
            fast_gap_lock: 0.0,
            governor: Default::default(),
            fast_moe_prune_tau: 0.0,
            fast_moe_prune_tau_solo: 0.0,
            fast_moe_min_k: 0,
            fast_moe_edge_first: 0,
            fast_moe_edge_last: 0,
            fast_qsa_top_k: 0,
            fast_vocab_cap: 0,
            fast_npu_verify: VerifyHmxModeGate::default(),
            fast_w4a8: false,
            strict_tokens: Vec::new(),
            token_lock_tiers: Vec::new(),
            tool_call_jump,
            lexicon,
            indent_table,
            cold_mmap_tick: 0,
            sam_scope: None,
            sam_scope_new_turn: false,
        })
    }

    #[inline]
    fn is_fast_mode_active(&self) -> bool {
        self.fast_relax_delta > 0.0
            || self.fast_moe_prune_tau > 0.0
            || self.fast_moe_prune_tau_solo > 0.0
            || self.fast_qsa_top_k > 0
            || self.fast_vocab_cap > 0
    }

    /// Configure v2 `:fast` / `:turbo` per-request levers (0 ms switch, 0 B extra model RAM):
    /// - `relax_delta` / `gap_lock`: Gap12-adaptive relaxed speculative acceptance (`0.0` = strict).
    /// - `moe_prune_tau` / `moe_prune_tau_solo` / `moe_min_k` / `moe_edge_first` / `moe_edge_last`:
    ///   layer-adaptive + batch-aware singleton tail MoE pruning (edge layers stay at full `k = 8`).
    /// - `qsa_top_k`: decode/verify QSA token cap (`0` = strict `2048`, `512` = `:fast`, `256` = `:turbo`).
    /// - `fast_vocab_cap`: draft LM-head vocab row cap in `:fast` (`0` = keep strict hot prefix).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn configure_fast_mode_v2(
        &mut self,
        relax_delta: f32,
        gap_lock: f32,
        moe_prune_tau: f32,
        moe_prune_tau_solo: f32,
        moe_min_k: usize,
        moe_edge_first: usize,
        moe_edge_last: usize,
        qsa_top_k: usize,
        fast_vocab_cap: usize,
    ) {
        self.fast_relax_delta = if relax_delta.is_finite() && relax_delta > 0.0 {
            relax_delta
        } else {
            0.0
        };
        self.fast_gap_lock = if gap_lock.is_finite() && gap_lock > 0.0 {
            gap_lock
        } else {
            0.0
        };
        self.fast_moe_prune_tau = if moe_prune_tau.is_finite() && moe_prune_tau > 0.0 {
            moe_prune_tau
        } else {
            0.0
        };
        self.fast_moe_prune_tau_solo = if moe_prune_tau_solo.is_finite() && moe_prune_tau_solo > 0.0
        {
            moe_prune_tau_solo
        } else {
            0.0
        };
        self.fast_moe_min_k = moe_min_k;
        self.fast_moe_edge_first = moe_edge_first;
        self.fast_moe_edge_last = moe_edge_last;
        self.fast_qsa_top_k = qsa_top_k;
        self.fast_vocab_cap = fast_vocab_cap;
        if let Some(df) = &mut self.dflash2 {
            df.model.set_fast_vocab_cap(fast_vocab_cap);
        }
        self.spec_cost.set_fast(self.is_fast_mode_active());
        self.ctx.set_verify_relax_v2(
            self.fast_relax_delta,
            self.fast_gap_lock,
            &self.strict_tokens,
        );
        self.ctx.set_moe_prune_v2(
            self.fast_moe_prune_tau,
            self.fast_moe_prune_tau_solo,
            self.fast_moe_min_k,
            self.fast_moe_edge_first,
            self.fast_moe_edge_last,
        );
        self.ctx.set_qsa_topk(self.fast_qsa_top_k);
        let fast_active = self.is_fast_mode_active();
        self.fast_npu_verify.clear_if_inactive(fast_active);
        #[cfg(feature = "flash-npu")]
        {
            let verify_min = self._npu.as_deref().map_or(0, |npu| {
                self.fast_npu_verify
                    .resolve(npu.verify_hmx_min_tokens(), fast_active)
            });
            self.ctx
                .set_npu_verify_layers(verify_min, self.routed_verify_mask());
            if let Some(experts) = &self._experts {
                experts.set_allow_routed_w4a8(self.fast_w4a8);
            }
        }
    }

    /// Install the packed 64 KiB 2-bit syntax/digit/operator token-lock table
    /// (`0 = HARD_LOCK (0.0)`, `1 = TIGHT (0.35)`, `2 = NORMAL (1.0)`).
    pub(crate) fn configure_token_lock_tiers(&mut self, tiers: &[u8]) {
        self.token_lock_tiers.clear();
        self.token_lock_tiers.extend_from_slice(tiers);
        self.ctx.set_token_lock_tiers(&self.token_lock_tiers);
    }

    /// Register special tokens (EOG/EOS, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`,
    /// `</tool_call>`) that always force `relax_delta = 0.0` (never relaxed).
    pub(crate) fn configure_strict_tokens(&mut self, ids: &[u32]) {
        self.strict_tokens.clear();
        for &id in ids {
            if !self.strict_tokens.contains(&id) {
                self.strict_tokens.push(id);
                if self.strict_tokens.len() >= 32 {
                    break;
                }
            }
        }
        self.ctx.set_verify_relax_v2(
            self.fast_relax_delta,
            self.fast_gap_lock,
            &self.strict_tokens,
        );
    }

    pub fn dflash2_stats(&self) -> Option<Qwen4DFlash2Stats> {
        self.dflash2.as_ref().map(|df| Qwen4DFlash2Stats {
            steps: df.steps,
            tree_steps: df.tree_steps,
            hybrid_steps: df.hybrid_steps,
            cheap_tree_steps: df.cheap_tree_steps,
            reanchor_steps: df.reanchor_steps,
            two_block_steps: df.two_block_steps,
            sam_steps: df.sam_steps,
            workspace_sam_steps: df.workspace_sam_steps,
            sam_drafted: df.sam_drafted,
            sam_accepted: df.sam_accepted,
            drafted: self.spec_drafted,
            accepted: self.spec_accepted,
            draft_s: df.draft_s,
            verify_s: df.verify_s,
            dropped_steps: df.dropped_steps,
            total_lanes_planned: df.total_lanes_planned,
            total_lanes_active: df.total_lanes_active,
            guard_bypass_steps: df.guard.bypass_steps(),
            guard_cal_plain_steps: df.guard.cal_plain_steps(),
            episodic_hits: {
                let s = df.episodic.stats();
                s.table_hits + s.proto_hits + s.logit_boost_hits
            },
            episodic_overrides: {
                let s = df.episodic.stats();
                s.tree_nodes_injected + s.tree_nodes_replaced + s.tree_nodes_boosted
            },
            episodic_accepted: df.episodic.stats().episodic_accepted,
        })
    }

    pub fn expert_residency(&self) -> Option<(usize, usize)> {
        self._experts.as_ref().map(|e| (e.quota_per_layer, 256))
    }

    #[cfg(feature = "flash-npu")]
    fn routed_verify_mask(&self) -> u64 {
        self._experts
            .as_ref()
            .filter(|_| self.fast_w4a8)
            .map_or(0, |e| e.w4a8_mask())
    }

    // Use the same post-admission mask for strict graph sizing and fast routing.
    // Capability alone does not imply any mirrors fit.
    fn w4a8_available(&self) -> bool {
        #[cfg(feature = "flash-npu")]
        {
            admitted_w4a8(self._experts.as_deref())
        }
        #[cfg(not(feature = "flash-npu"))]
        {
            false
        }
    }

    pub fn npu_active(&self) -> bool {
        #[cfg(feature = "flash-npu")]
        {
            self._npu.is_some()
        }
        #[cfg(not(feature = "flash-npu"))]
        {
            false
        }
    }

    /// Clamp verification to graph capacity and the streaming expert read budget.
    #[inline]
    fn verify_cap_with_graph_slots(expert_cap: Option<usize>, graph_max_verify: usize) -> usize {
        let hw_cap = graph_max_verify.min(qwen4exp::mtp_graph::MAX_VERIFY);
        let cap = expert_cap.unwrap_or(hw_cap);
        cap.clamp(1, hw_cap)
    }

    /// Maximum total verify tokens `T` supported by the graph & expert pool without cache thrashing.
    #[inline]
    fn verify_cap(&self) -> usize {
        let expert_cap = self._experts.as_ref().map(|e| e.speculative_cap());
        Self::verify_cap_with_graph_slots(expert_cap, DEFAULT_GRAPH_VERIFY_SLOTS)
    }

    // Streaming can cap a burst below the five accepted tokens required
    // to tighten pruning. Avoid proposal-dependent substitutions there.
    fn narrow_dflash(&self) -> bool {
        self.dflash2.is_some() && self.verify_cap() <= 5
    }

    /// Observe committed prompt or generated tokens into the active tenant-scoped `WorkspaceSam`.
    /// No-op when `self.sam_scope` is `None` (ephemeral requests or `OXE_WORKSPACE_SAM=0`).
    #[inline]
    fn observe_workspace_sam(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        if let Some(scope) = &self.sam_scope {
            scope.observe_stream(tokens, self.sam_scope_new_turn);
            self.sam_scope_new_turn = false;
        }
    }

    fn snapshot_into(&mut self, mut rec: Vec<u8>) -> Result<Qwen4Snapshot> {
        self.flush_mtp_catchup()?;
        let pos = self.ctx.save_recurrent_into(&mut rec);
        let mtp = self.mtp.as_ref().map(|m| (m.synced, m.pending_h.clone()));
        let toks = self.ctx.tokens_u32();
        Ok(Qwen4Snapshot {
            packed: None,
            pos,
            rec,
            mtp,
            toks,
        })
    }

    // A lazy argmax row borrows the last verifier output until the copy succeeds.
    fn materialize_logits(&mut self) -> Result<()> {
        if let Some(row) = self.logits_dirty_row {
            self.ctx
                .verify_copy_logits_row(row, &mut self.logits)
                .map_err(EngineError)?;
            self.logits_dirty_row = None;
        }
        Ok(())
    }

    /// Flush any deferred blk.40 prefill/prompt-lookup catch-up pass.
    fn flush_mtp_catchup(&mut self) -> Result<()> {
        #[cfg(feature = "flash-npu")]
        let _npu_lease = self._npu.as_deref().map(|n| n.begin_prefill_lease(0));
        let Some(m) = &mut self.mtp else {
            return Ok(());
        };
        let h_dim = m.h_dim;
        let Some((pos0, ids, hh)) = m.pending_catchup.take() else {
            return Ok(());
        };
        if !m.synced || ids.is_empty() {
            return Ok(());
        }
        // Bound each catch-up call to 1024 tokens so blk.40.nextn.eh_proj (4*n rows x 4096)
        // stays <= 32 MiB in oxn's 64 MiB activation buffer and peak scratch remains bounded.
        m.invalidate();
        let mut off = 0usize;
        let start = std::time::Instant::now();
        while off < ids.len() {
            let chunk = (ids.len() - off).min(MTP_CATCHUP_CHUNK);
            let n_threads = active_threads(chunk, self.threads, self.threads_batch);
            self.ctx
                .mtp_step(
                    &ids[off..off + chunk],
                    &hh[off * h_dim..(off + chunk) * h_dim],
                    pos0 + off,
                    n_threads,
                    false,
                    &mut [],
                )
                .map_err(EngineError)?;
            off += chunk;
        }
        m.synced = true;
        let ms = start.elapsed().as_secs_f32() * 1000. / ids.len() as f32;
        self.spec_cost.catchup_per_token = Some(self.spec_cost.catchup_ms() * 0.8 + ms * 0.2);
        Ok(())
    }

    fn bind_lookup(&mut self) {
        if self.lookup.bind_history(self.sam_scope.as_ref()) {
            self.pending_history = self.ctx.pos() != 0;
            if !self.pending_history {
                self.lookup.clear();
            }
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn cold_resident_prompt(&self, rows: usize) -> bool {
        (rows <= 6144 || self.admission.resident)
            && (128..=qwen4exp::qwen4_experts::metal_chain_limit()).contains(&rows)
            && (rows <= 16384
                || self.segmented
                || qwen4exp::qwen4_experts::metal_chain_limit() == 24576)
            && qwen4exp::qwen4_experts::metal_qwen_enabled()
    }

    fn use_metal_steps(&self) -> bool {
        self.admission.step
            && self
                ._experts
                .as_ref()
                .is_some_and(|e| e.is_fully_resident())
    }

    // Borrow only the decode state so prefill can keep its HMX lease alive.
    fn decode_winner(
        ctx: &mut GraphCtx,
        logits: &mut [f32],
        logits_dirty_row: &mut Option<usize>,
        token: i32,
        threads: usize,
    ) -> Result<u32> {
        if let Some(id) = ctx
            .decode_head_argmax(token, threads, logits)
            .map_err(EngineError)?
        {
            *logits_dirty_row = Some(0);
            Ok(id)
        } else {
            Ok(crate::sampling::argmax(logits))
        }
    }

    fn decode_one(&mut self, token: u32, winner: Option<&mut u32>) -> Result<()> {
        // Observers that consume hidden rows need the full catch-up path.
        if !self.use_metal_steps()
            || self.pending_next_prefill.is_some()
            || self.mtp.as_ref().is_some_and(|m| m.synced)
            || self.dflash2.is_some()
            || self.vdraft.is_some()
        {
            if self.profile_graph.is_some() {
                eprintln!(
                    "Qwen4 single-token catch-up admitted={} resident={} pending={} mtp={} dflash2={} vdraft={}",
                    self.admission.step,
                    self._experts.as_ref().is_some_and(|e| e.is_fully_resident()),
                    self.pending_next_prefill.is_some(),
                    self.mtp.as_ref().is_some_and(|m| m.synced),
                    self.dflash2.is_some(),
                    self.vdraft.is_some()
                );
            }
            return self.prefill_inner(&[token], false, winner);
        }
        if token as usize >= self.n_vocab() || self.n_past() >= self.context {
            return Err(EngineError("invalid Qwen4 token or context extent".into()));
        }
        self.bind_lookup();
        let _pause = self
            ._experts
            .as_ref()
            .unwrap()
            .pause_for_resident_prefill()
            .map_err(EngineError)?;
        self.spec_win.invalidate();
        self.logits_dirty_row = None;
        let threads = active_threads(1, self.threads, self.threads_batch);
        let start = std::time::Instant::now();
        if let Some(out) = winner {
            *out = Self::decode_winner(
                &mut self.ctx,
                &mut self.logits,
                &mut self.logits_dirty_row,
                token as i32,
                threads,
            )?;
        } else {
            self.ctx
                .decode(&[token as i32], threads, &mut self.logits, None)
                .map_err(EngineError)?;
        }
        self.spec_cost
            .observe_verify(1, start.elapsed().as_secs_f64() * 1e3);
        if !self.pending_history {
            self.lookup.extend(&[token]);
        }
        self.observe_workspace_sam(&[token]);
        Ok(())
    }

    fn prefill_inner(
        &mut self,
        tokens: &[u32],
        quiet: bool,
        winner: Option<&mut u32>,
    ) -> Result<()> {
        self.run_passes(tokens, quiet, winner, 0)
    }

    fn run_passes(
        &mut self,
        tokens: &[u32],
        quiet: bool,
        mut winner: Option<&mut u32>,
        rank: i32,
    ) -> Result<()> {
        // Pause the shared idle worker for prefill as well as single-token decode.
        let bank = self.vdraft.as_ref().and_then(|d| d.bank.clone());
        let _active = bank.as_ref().and_then(|b| b.enter());
        self.bind_lookup();
        debug_assert!(winner.is_none() || (!quiet && tokens.len() == 1));
        if tokens.is_empty()
            || tokens.len() > self.context.saturating_sub(self.n_past())
            || tokens.iter().any(|&t| t as usize >= self.n_vocab())
        {
            return Err(EngineError("invalid Qwen4 token or context extent".into()));
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let _prewarm_pause = self
            ._experts
            .as_ref()
            .map(|exp| {
                if ((tokens.len() >= 128 || (tokens.len() >= 24 && self.admission.resident))
                    && qwen4exp::qwen4_experts::metal_qwen_enabled())
                    || self.use_metal_steps()
                    || qwen4exp::qwen4_experts::metal_window_enabled()
                {
                    exp.pause_for_resident_prefill().map_err(EngineError)
                } else {
                    Ok(exp.pause_prewarm())
                }
            })
            .transpose()?;
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let _prewarm_pause = self._experts.as_ref().map(|e| e.pause_prewarm());
        // Profiling disables graph caching, including the rewind state
        // required by speculative verification. Restore the executor on
        // every exit from a profiled prompt, including failed passes.
        let profile = self.profile_graph.filter(|_| tokens.len() > 1);
        if let Some(options) = profile {
            self.ctx.profile_reset();
            self.ctx.set_options(&FgOptions {
                profile: 1,
                ..options
            });
        }
        let next_hint = self.pending_next_prefill.take();
        let npu = self.npu_active();
        #[cfg(feature = "flash-npu")]
        if let Some(experts) = &self._experts {
            experts.set_allow_routed_w4a8(self.fast_w4a8);
        }
        let strict_w4a8 = self.w4a8_available() && !self.fast_w4a8;
        let lm = self.layer_major_chunk(tokens.len()).filter(|_| rank == 0);
        let passes: Vec<&[u32]> = if let Some(rows) = lm {
            tokens.chunks(rows).collect()
        } else {
            graph_passes(tokens, npu, strict_w4a8).collect()
        };
        let count = passes.len();
        let ple_on = lm.is_none() && self._model.ple_lookahead_enabled();
        let result = passes
            .iter()
            .copied()
            .enumerate()
            .try_for_each(|(index, pass)| {
                let last = index + 1 == count;
                if ple_on {
                    let next_slice = if !last {
                        Some(passes[index + 1])
                    } else {
                        next_hint
                            .as_deref()
                            .and_then(|s| graph_passes(s, npu, strict_w4a8).next())
                    };
                    if let Some(next_toks) = next_slice {
                        if !next_toks.is_empty()
                            && next_toks.iter().all(|&t| (t as usize) < self.n_vocab())
                        {
                            let cur_i32: Vec<i32> = pass.iter().map(|&t| t as i32).collect();
                            let next_i32: Vec<i32> = next_toks.iter().map(|&t| t as i32).collect();
                            self.ctx.arm_ple_lookahead(&cur_i32, &next_i32);
                        }
                    }
                }
                let layer_pass = lm.is_some() && pass.len() > 2048;
                let result = self.prefill_pass(
                    pass,
                    quiet || !last,
                    if last { winner.take() } else { None },
                    rank,
                    layer_pass,
                );
                if layer_pass
                    && result
                        .as_ref()
                        .is_err_and(|e| e.0 == qwen4exp::graph::DECODE_ABORTED)
                {
                    return Err(EngineError(format!(
                        "{} Qwen4 prefill",
                        crate::engine::CANCELLED_MARK
                    )));
                }
                result?;
                #[cfg(feature = "flash-npu")]
                if let Some(npu) = &self._npu {
                    npu.check_moe_arithmetic().map_err(EngineError)?;
                }
                Ok(())
            });
        if (result.is_err() || (!quiet && next_hint.is_none())) && self._model.ple_packed_dirty() {
            self.ctx.release_ple_packed();
        }
        if let Some(options) = profile {
            self.ctx.set_options(&options);
            eprintln!(
                "qwen4-profile tokens={} {:?}",
                tokens.len(),
                self.ctx.profile()
            );
            self.ctx.profile_reset();
        }
        result
    }

    // Both the primary and joining graphs borrow the same boxed device. Keep the
    // lease scoped to one synchronous graph pass, including early error exits.
    #[cfg(feature = "flash-npu")]
    fn prefill_lease<'a>(
        npu: Option<&'a qwen4exp::npu_prefill::Qwen4NpuPrefill>,
        experts: Option<&qwen4exp::qwen4_experts::Qwen4Experts>,
        rows: usize,
    ) -> Option<qwen4exp::npu_prefill::PrefillHmxLeaseGuard<'a>> {
        npu.map(|n| {
            let stream_tokens = if rows >= qwen4exp::npu_prefill::PREFILL_STREAM_MIN
                && experts.is_some_and(|e| e.supports_auto_prefill_stream())
            {
                rows
            } else {
                0
            };
            n.begin_prefill_lease(stream_tokens)
        })
    }

    fn prefill_pass(
        &mut self,
        tokens: &[u32],
        quiet: bool,
        mut winner: Option<&mut u32>,
        rank: i32,
        lm: bool,
    ) -> Result<()> {
        if let Some(d) = &mut self.vdraft {
            d.settle(self.ctx.pos());
        }
        // Any plain decode or prefill invalidates the prior speculative verify rewind window.
        self.spec_win.invalidate();
        let cur_pos = self.ctx.pos();
        // Keep deferred blk.40 catch-up bounded (~32 MiB) across multi-chunk quiet prefills,
        // and flush if any non-contiguous catch-up exists.
        let need_flush = self.mtp.as_ref().is_some_and(|m| {
            m.pending_catchup.as_ref().is_some_and(|(p0, ids, _)| {
                *p0 + ids.len() != cur_pos || ids.len() >= MTP_CATCHUP_CHUNK || lm
            })
        });
        if need_flush {
            self.flush_mtp_catchup()?;
        }
        self.logits_dirty_row = None;
        let ids = tokens.iter().map(|&t| t as i32).collect::<Vec<_>>();
        let n_threads = active_threads(ids.len(), self.threads, self.threads_prompt);
        #[cfg(feature = "flash-npu")]
        let _npu_lease =
            Self::prefill_lease(self._npu.as_deref(), self._experts.as_deref(), ids.len());
        if lm {
            eprintln!(
                "qwen4: layer-major prefill rows={} start={cur_pos}",
                ids.len()
            );
        }
        if let Some(m) = self.mtp.as_mut().filter(|m| m.synced) {
            let pos0 = self.ctx.pos();
            let n = ids.len();
            let h_dim = m.h_dim;
            // Write a fresh prompt directly into the deferred catch-up allocation.
            // Row zero holds the previous parent. The last row seeds the next draft.
            let mut prompt = Vec::new();
            let prompt_is_new = n > 1 && m.pending_catchup.is_none();
            let hidden = if prompt_is_new {
                prompt.resize((n + 1) * h_dim, 0.0);
                prompt[..h_dim].copy_from_slice(&m.pending_h);
                &mut prompt[h_dim..]
            } else {
                self.spec_hbuf.resize(n * h_dim, 0.0);
                &mut self.spec_hbuf[..]
            };
            if lm {
                self.ctx
                    .decode_layer_major(
                        &ids,
                        n_threads,
                        (!quiet).then_some(&mut self.logits),
                        Some(hidden),
                    )
                    .map_err(EngineError)?;
            } else if quiet {
                self.ctx
                    .decode_h_quiet(&ids, n_threads, hidden)
                    .map_err(EngineError)?;
            } else if n == 1 && pos0 != 0 {
                // Width-1 verify is graph-cached and runs via ex_run (unlike uncached decode_h).
                let n_vocab = self.logits.len();
                self.spec_lbuf.resize(n_vocab, 0.0);
                let tv = std::time::Instant::now();
                if rank > 0 {
                    self.ctx
                        .verify_topk(&ids, None, n_threads, rank, hidden)
                        .map_err(EngineError)?;
                    self.logits_dirty_row = Some(0);
                } else if let Some(out) = winner.as_deref_mut() {
                    let mut am = [-1];
                    self.ctx
                        .verify_argmax(&ids, n_threads, &mut am, hidden)
                        .map_err(EngineError)?;
                    *out = am[0] as u32;
                    self.logits_dirty_row = Some(0);
                } else {
                    self.ctx
                        .verify(&ids, n_threads, &mut self.spec_lbuf, hidden)
                        .map_err(EngineError)?;
                }
                self.spec_cost
                    .observe_verify(1, tv.elapsed().as_secs_f64() * 1e3);
                self.ctx.commit(1).map_err(EngineError)?;
                if self.logits_dirty_row.is_none() {
                    self.logits.copy_from_slice(&self.spec_lbuf[..n_vocab]);
                }
            } else {
                // Verification requires existing state, even for a one-token prompt.
                self.ctx
                    .decode_h(&ids, n_threads, &mut self.logits, hidden)
                    .map_err(EngineError)?;
                if let Some(out) = winner.as_deref_mut() {
                    *out = crate::sampling::argmax(&self.logits);
                }
            }
            let (parents, last) = hidden.split_at((n - 1) * h_dim);
            if prompt_is_new {
                m.pending_h.copy_from_slice(last);
                prompt.truncate(n * h_dim);
                m.pending_catchup = Some((pos0, ids, prompt));
            } else {
                let (start, old_ids, hh) = m
                    .pending_catchup
                    .get_or_insert_with(|| (pos0, Vec::new(), Vec::new()));
                debug_assert_eq!(*start + old_ids.len(), pos0);
                old_ids.extend_from_slice(&ids);
                hh.reserve(n * h_dim);
                hh.extend_from_slice(&m.pending_h);
                hh.extend_from_slice(parents);
                m.pending_h.copy_from_slice(last);
            }
        } else if lm {
            self.ctx
                .decode_layer_major(&ids, n_threads, (!quiet).then_some(&mut self.logits), None)
                .map_err(EngineError)?;
        } else if quiet {
            self.ctx
                .decode_quiet(&ids, n_threads)
                .map_err(EngineError)?;
        } else {
            let tv = std::time::Instant::now();
            if rank > 0 {
                // Width-one verification uses the same resident step as plain
                // decode. Commit the anchor before returning its sample.
                self.spec_hbuf.resize(self.ctx.h_dim(), 0.);
                self.ctx
                    .verify_topk(&ids, None, n_threads, rank, &mut self.spec_hbuf)
                    .map_err(EngineError)?;
                self.ctx.commit(1).map_err(EngineError)?;
                self.logits_dirty_row = Some(0);
            } else if let Some(out) = winner.as_deref_mut() {
                *out = Self::decode_winner(
                    &mut self.ctx,
                    &mut self.logits,
                    &mut self.logits_dirty_row,
                    ids[0],
                    n_threads,
                )?;
            } else {
                if ids.len() == 1 && self.vdraft.as_ref().is_some_and(|d| d.enabled()) {
                    self.spec_hbuf.resize(self.ctx.h_dim(), 0.);
                    self.ctx
                        .decode_h(&ids, n_threads, &mut self.logits, &mut self.spec_hbuf)
                } else {
                    self.ctx.decode(&ids, n_threads, &mut self.logits, None)
                }
                .map_err(EngineError)?;
            }
            if ids.len() == 1 {
                self.spec_cost
                    .observe_verify(1, tv.elapsed().as_secs_f64() * 1e3);
            }
        }
        if let Some(df) = &mut self.dflash2 {
            if cur_pos == 0 || tokens.len() > 1 {
                df.cascade = Cascade::default();
                df.guard.reset();
                df.copy_survivals.reset();
            }
            let n_cap = self.ctx.dflash_taps_n();
            let taps = self.ctx.dflash_taps_slice();
            let tap_dim = df.model.tap_dim();
            if n_cap > 0 && taps.len() == n_cap * tap_dim {
                let tap_start = cur_pos + tokens.len() - n_cap;
                let window = df.model.cfg.sliding_window;
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                let resident = cur_pos == 0 && qwen4exp::qwen4_experts::metal_qwen_enabled();
                #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
                let resident = false;
                let window = if resident { window.min(512) } else { window };
                let (eff_taps, eff_start, eff_n) =
                    slice_dflash_prompt_tail(taps, tap_start, n_cap, tap_dim, window);
                if resident && !quiet && eff_n == 512 {
                    // Project directly from the final prompt taps. Otherwise
                    // the first draft pays a large copy and the one-time KV
                    // projection biases the adaptive cost of every proposal.
                    df.model
                        .push_target_features(&df.pool, eff_taps, eff_start, eff_n);
                } else {
                    df.model.queue_target_features(eff_taps, eff_start, eff_n);
                }
            }
            if !self.pending_history {
                df.sam.extend_slice(tokens);
                df.episodic.observe_prefill(cur_pos, tokens);
                df.model.observe_tokens(tokens);
                df.hot_vocab.observe(tokens);
            }
            if !quiet && !self.pending_history {
                let g = winner.map_or_else(|| crate::sampling::argmax(&self.logits), |id| *id);
                df.model.observe_tokens(&[g]);
                df.hot_vocab.observe(&[g]);
            }
        }
        if !quiet {
            self.ctx.release_prefill_scratch();
            if tokens.len() >= 32 {
                self._model.release_cold_mmap_pages();
            }
        }
        if !self.pending_history {
            self.lookup.extend(tokens);
        }
        #[cfg(feature = "flash-npu")]
        drop(_npu_lease);
        self.observe_workspace_sam(tokens);
        Ok(())
    }

    fn run_mtp_root(
        &mut self,
        root_tok: i32,
        toks_out: &mut [i32],
        probs_out: &mut [f32],
    ) -> Result<()> {
        let pos = self.ctx.pos();
        let fused_i0 = {
            let m = self.mtp.as_mut().unwrap();
            let can_fuse = matches!(
                &m.pending_catchup,
                Some((p0, ids, _)) if *p0 + ids.len() == pos && !ids.is_empty() && ids.len() < 6
            );
            if can_fuse {
                m.pending_catchup.take()
            } else {
                None
            }
        };
        if fused_i0.is_none() {
            self.flush_mtp_catchup()?;
            self.ctx.release_prefill_scratch();
        }
        let h_dim = self.mtp.as_ref().unwrap().h_dim;
        let td = std::time::Instant::now();
        let res = {
            let m = self.mtp.as_mut().unwrap();
            m.h_in.copy_from_slice(&m.pending_h);
            if let Some((p0, mut fids, mut fhh)) = fused_i0 {
                fids.push(root_tok);
                fhh.extend_from_slice(&m.h_in);
                self.ctx.mtp_step_topk(
                    &fids,
                    &fhh,
                    p0,
                    self.threads,
                    toks_out.len(),
                    toks_out,
                    probs_out,
                    &mut m.h_tree[..h_dim],
                )
            } else {
                self.ctx.mtp_step_topk(
                    &[root_tok],
                    &m.h_in,
                    pos,
                    self.threads,
                    toks_out.len(),
                    toks_out,
                    probs_out,
                    &mut m.h_tree[..h_dim],
                )
            }
        };
        self.spec_cost
            .observe_draft(td.elapsed().as_secs_f64() * 1e3);
        res.map_err(EngineError)
    }

    /// Linear point proposals. Only the anchor sees the exact target parent.
    /// Subsequent temporary blk.40 cells are overwritten by catch-up on commit.
    fn cascade_chain(
        &mut self,
        vtoks: &mut [i32],
        parents: &mut [i32],
        survival: &mut [f32],
    ) -> Result<usize> {
        let pos = self.ctx.pos();
        let cap = self.mtp.as_ref().unwrap().depth.min(3).min(vtoks.len() - 1);
        let mut ids = [0];
        let mut probs = [0.];
        self.run_mtp_root(vtoks[0], &mut ids, &mut probs)?;
        let m = self.mtp.as_mut().unwrap();
        let h = m.h_dim;
        survival[0] = 1.;
        for i in 0..cap {
            if i != 0 {
                m.h_in.copy_from_slice(&m.h_tree[..h]);
                self.ctx
                    .mtp_step_topk(
                        &vtoks[i..=i],
                        &m.h_in,
                        pos + i,
                        self.threads,
                        1,
                        &mut ids,
                        &mut probs,
                        &mut m.h_tree[..h],
                    )
                    .map_err(EngineError)?;
            }
            if ids[0] as usize >= self.logits.len() || !probs[0].is_finite() {
                return Err(EngineError("invalid blk.40 proposal".into()));
            }
            vtoks[i + 1] = ids[0];
            parents[i + 1] = i as i32;
            survival[i + 1] = survival[i] * probs[0];
            if probs[0] < MTP_PROB_FLOOR || survival[i + 1] < MTP_CUM_PROB_FLOOR {
                return Ok(i + 1);
            }
        }
        Ok(cap)
    }

    /// Run one 100% lossless Qwen4 DFlash2 speculative cycle:
    /// 1. O(1) Suffix Automaton (`live SAM` `min>=5`, fallback to scoped `WorkspaceSam` `min>=6`)
    ///    fast-path bypass (`0.00 ms` draft, up to `SAM-15` when `MAX_VERIFY=16` + lazy tap queue),
    /// 2. Otherwise single-job `DFlash2Model::draft_candidate_tree_seeded` (`<= 32` nodes, default ON
    ///    via `OXE_DFLASH2_TREE=1`, falling back to linear `draft_block` when `OXE_DFLASH2_TREE=0`),
    ///    grafting `live SAM` (`min>=2`), cross-turn `WorkspaceSam` (`min>=4`), `PromptLookup`
    ///    (`gram>=3`), `Ouroboros`, and `TokenRecycler` into a unified `CandidateTree`,
    /// 3. Conditional 2-Block Chaining (`OXE_SPEC_2BLOCK=1`, default ON when `budget >= 12` and
    ///    Block 1 depth-7 survival `S_7 >= 0.55`): anchors a read-only Block 2 pass at the best
    ///    depth-7 leaf for up to 14 neural drafts (`T <= 15`),
    /// 4. Exact Sequoia / OPT-Tree 2D Tree-DP (`select_optimal_subtree_2d`) over the concave
    ///    `256E/top-8` `SpecCostModel` selects the EV-optimal `VerifyTree` (`<= budget <= 16`),
    /// 5. Arm `ctx.set_verify_survival` for lossless Mid-Verify Lane Dropping, run tree/chain verify,
    ///    calibrate `spec_cost` on ALL verify steps (`s == 0` and `s > 0`), commit along `path`,
    ///    gather `dflash_taps` along `path[0..commit_m]`, and update live SAM + `WorkspaceSam`.
    #[expect(
        clippy::field_reassign_with_default,
        clippy::manual_is_multiple_of,
        clippy::type_complexity
    )]
    fn run_dflash2_cycle(
        &mut self,
        triple: Option<&[u32]>,
        token: u32,
        need_all_logits: bool,
        mut choose: Option<&mut dyn FnMut(usize, &[f32], Option<u32>) -> u32>,
        rank: i32,
    ) -> Result<Option<(Vec<u32>, usize, Vec<u32>)>> {
        let pos = self.ctx.pos();
        let exact_routes = exact_route_target(
            self.fast_moe_prune_tau,
            self.fast_moe_prune_tau_solo,
            self.fast_qsa_top_k,
            self.governor.budget() > 0,
            self.fast_w4a8,
            self.fast_npu_verify.npu_verify,
        );
        if !exact_routes {
            self.end_extent_request();
        }
        let drafting = (self.adaptive_limit != usize::MAX).then(std::time::Instant::now);
        // The first output is supplied by prefill. Avoid building a wide
        // tree just to discard and rewind its suffix at the output limit.
        let end = if !need_all_logits && triple.is_none() && self.extent.is_none() {
            self.verify_end
        } else {
            self.context
        };
        let avail = end.saturating_sub(pos + 1);
        let df = self.dflash2.as_ref().unwrap();
        let mut cascade = triple.is_none()
            && self.extent.is_none()
            && self.mtp.as_ref().is_some_and(|m| m.synced);
        let prefer_mtp = cascade && df.cascade.prefer_mtp();
        let mut dflash_confidence = 0.;
        let mut external_rows = self.logits.len();
        let df_depth = df.depth;
        let single_cap = df.model.cfg.max_draft_tokens();
        // Preserve the adaptive copy policy for the default one-block launch.
        // A larger user-specified maximum also bounds the chained verify tree.
        let depth_limit = if df.max_depth > model::dflash::DFLASH2_MAX_DRAFT {
            df_depth.min(df.max_depth) + 1
        } else {
            usize::MAX
        };
        let fusion = !need_all_logits
            && choose.is_none()
            && triple.is_none()
            && self.extent.is_none()
            && self.spec_tree.enabled(self.horizon || self.auto_horizon)
            && self
                .dflash2
                .as_ref()
                .is_some_and(|df| df.tree_enabled && df.conf_thresh == 0.);
        let verify_max_nodes = self
            .verify_cap()
            .min(self.adaptive_limit.saturating_add(1))
            .min(depth_limit)
            // The sampled walker imports linear SAM bursts too. Its child
            // masks fit 16 lanes, while greedy copy graphs can use 25.
            .min(if fusion || choose.is_some() {
                model::dflash::SPEC_TREE_MAX_VERIFY
            } else {
                qwen4exp::mtp_graph::MAX_VERIFY
            })
            .min(1 + avail);
        let verify_max_nodes = self.extent.as_ref().map_or(verify_max_nodes, |req| {
            verify_max_nodes
                .min(req.rows)
                .min(req.outputs)
                .min(proposal_spans::MAX_ROWS)
        });
        let tree_verify_cap = verify_max_nodes.min(model::dflash::SPEC_TREE_MAX_VERIFY);
        let sam_max_draft = if df_depth >= single_cap {
            tree_verify_cap.saturating_sub(1)
        } else {
            tree_verify_cap.saturating_sub(1).min(df_depth)
        };
        let burst_sam_max_draft = if df_depth >= single_cap {
            verify_max_nodes.saturating_sub(1)
        } else {
            sam_max_draft
        };
        let budget = if df_depth >= single_cap {
            tree_verify_cap
        } else {
            (df_depth + 1).min(tree_verify_cap)
        };
        let neural_max_draft = df_depth
            .min(single_cap)
            .min(tree_verify_cap.saturating_sub(1));
        if sam_max_draft == 0 {
            return Ok(None);
        }
        if token as usize >= self.logits.len() {
            return Err(EngineError(format!("token {token} out of vocab")));
        }

        let mut vtoks = [0i32; qwen4exp::mtp_graph::MAX_VERIFY];
        let mut parents = [-1i32; qwen4exp::mtp_graph::MAX_VERIFY];
        vtoks[0] = token as i32;
        parents[0] = -1;

        if let Some(req) = self.extent.as_mut() {
            req.start();
        }
        let adaptive = (self.horizon || self.auto_horizon) && choose.is_none();
        if !adaptive {
            self.repair = None;
        }
        if exact_routes
            && adaptive
            && self.route_repair_enabled
            && self.repair.is_none()
            && self._experts.is_some()
        {
            if let Some(binding) = self.extent_binding(0) {
                self.repair =
                    route_repair::Repair::new(binding, route_repair::Mode::Both, 528 * 1024);
            }
        }
        let mut pool = None;
        let mut ep_edges = [(0u32, 0u32); 8];
        let mut n_ep_edges = 0usize;
        let mut block2_ran = false;
        let mut neural_ran = false;
        let mut tiny_copy = false;
        let mut fused_tree = None;
        let mut tail_buf = [0u32; crate::workspace_sam::SAM_QUERY_WINDOW];
        let (
            mut draft_arm,
            mut n_draft,
            mut copy_source,
            used_ws_sam,
            used_hybrid,
            copyro_arm,
            mut surv_len,
            mut surv_arr,
            mut raw_surv_arr,
            neural_draft_ms,
        ) = {
            let fast_active = self.fast_relax_delta > 0.0
                || self.fast_moe_prune_tau > 0.0
                || self.fast_moe_prune_tau_solo > 0.0
                || self.fast_qsa_top_k > 0
                || self.fast_vocab_cap > 0;
            let fast_vocab_cap = self.fast_vocab_cap;
            let df = self.dflash2.as_mut().unwrap();
            df.model.observe_tokens(&[token]);
            df.hot_vocab.observe(&[token]);

            let prev_tok = df.sam.tokens().last().copied();
            let tail_len = build_workspace_sam_tail(df.sam.tokens(), token, &mut tail_buf);
            let tail_slice = &tail_buf[..tail_len];
            let ep_hist_tail: &[u32] = if tail_len > 1 {
                let hist_only = &tail_slice[..tail_len - 1];
                &hist_only[hist_only.len().saturating_sub(2)..]
            } else {
                &[]
            };

            let ext_lm = self
                ._model
                .repacked_output_weight()
                .map(|(ty, ptr, k, rows)| {
                    let eff_rows = if df.model.vocab_mode == model::dflash::DFlash2Vocab::Full {
                        let mut r = df.hot_vocab.active_rows(rows);
                        if fast_vocab_cap >= 8 && fast_vocab_cap < r {
                            r = (fast_vocab_cap / 8) * 8;
                        }
                        if r >= 8 {
                            r
                        } else {
                            rows
                        }
                    } else {
                        rows
                    };
                    external_rows = eff_rows;
                    model::dflash::ExternalLmHead {
                        ty,
                        ptr,
                        k,
                        rows: eff_rows,
                    }
                });

            let sam_min_match = 5;
            let ws_min_match = 6;
            let sam_len_matches = df.sam.len() == pos;
            let linear_copy_hit = if let Some(block) = triple {
                df.sam_draft_buf.clear();
                df.sam_draft_buf.extend_from_slice(&block[1..]);
                Some((model::dflash::LinearCopySource::Triple, 8, false))
            } else if df.sam_enabled {
                try_sam_bypass_reanchored(
                    &df.sam,
                    sam_len_matches,
                    if fusion && df.hybrid_tree_enabled {
                        None
                    } else {
                        self.sam_scope.as_ref()
                    },
                    &self.indent_table,
                    tail_slice,
                    token,
                    sam_min_match,
                    ws_min_match,
                    burst_sam_max_draft,
                    &mut df.sam_draft_buf,
                )
                .or_else(|| {
                    if !adaptive || !sam_len_matches {
                        return None;
                    }
                    horizon::periodic_copy(
                        df.sam.tokens(),
                        token,
                        sam_max_draft,
                        &mut df.sam_draft_buf,
                    )
                    .map(|ml| (model::dflash::LinearCopySource::LiveSam, ml, false))
                })
            } else {
                None
            };
            let linear_copy_hit = linear_copy_hit.or_else(|| {
                if self.tool_call_jump.try_jump(
                    df.sam.tokens(),
                    tail_slice,
                    sam_max_draft,
                    &mut df.sam_draft_buf,
                ) {
                    Some((model::dflash::LinearCopySource::ToolJump, 8, false))
                } else {
                    None
                }
            });

            // A caller-supplied linear block already won arbitration. An
            // episodic veto must not turn it into an implicit neural launch.
            if adaptive && triple.is_none() && linear_copy_hit.is_some() {
                df.episodic
                    .filter_copy(df.sam.tokens(), token, &mut df.sam_draft_buf);
            }
            // Preserve the zero-draft bypass for long copies and verbatim
            // continuations (>= 8 draft tokens from >= 5 matched tokens) so
            // neural gating never discards edit_cold copy bursts.
            let pending = linear_copy_hit.filter(|&(_, matched, _)| {
                if matched >= 8
                    || (matched >= 5 && df.sam_draft_buf.len() >= 8)
                    || df.sam_draft_buf.is_empty()
                {
                    return false;
                }
                if prefer_mtp {
                    return false;
                }
                let mut guard = df.guard.clone();
                let decision = if adaptive {
                    guard.decide_horizon()
                } else {
                    guard.decide()
                };
                decision == model::dflash::GuardDecision::RunNeural
            });
            if let Some((copy_src, match_len, ws_sam_hit)) =
                linear_copy_hit.filter(|_| pending.is_none() && !df.sam_draft_buf.is_empty())
            {
                // Arm 1: `LinearCopy` (`0.00 ms` draft).
                // - Cap `ReanchoredSam` to 8 tokens until empirically proven (>= 2 obs & rate >= 0.80).
                // - Adaptive Burst-24 (`k = 24`, `T = 25`): only unlock past 15 tokens when
                //   `allow_burst31` confirms sustained exact copy streak (`obs >= 2, rate >= 0.90,
                //   match_len >= 8`) AND all 24 draft tokens are available — snapping straight to
                //   `k = 24` so Qwen4 lazily builds only 1 extra cached verify graph (`dcs[24]`)!
                // - High-confidence exact copies (`LiveSam`/`WorkspaceSam`/`ToolJump` with
                //   `match_len >= 8` or proven `rate >= 0.90`) pass `surv_len = 0` for zero
                //   Mid-Verify Lane Drop / Two-Wave `Head` overhead on Qwen4 warm edits!
                let base_k = tree_verify_cap.saturating_sub(1);
                let max_k = if copy_src == model::dflash::LinearCopySource::ReanchoredSam {
                    df.copy_survivals.reanchor_draft_cap(base_k)
                } else if (df.copy_survivals.allow_burst31(
                    copy_src,
                    match_len,
                    df.sam_draft_buf.len(),
                ) || (sched::calibrated_x_plus()
                    && matches!(
                        copy_src,
                        model::dflash::LinearCopySource::LiveSam
                            | model::dflash::LinearCopySource::WorkspaceSam
                    )
                    && match_len >= 16
                    && df.sam_draft_buf.len() >= 24))
                    && burst_sam_max_draft >= 24
                {
                    24
                } else {
                    base_k
                };
                let max_k = if adaptive || self.extent.is_some() {
                    max_k.min(budget - 1)
                } else {
                    max_k
                };
                let max_k = if adaptive && self.auto_horizon {
                    horizon_copy_cap(&df.copy_survivals, copy_src, max_k)
                } else {
                    max_k
                };
                let k = df.sam_draft_buf.len().min(max_k);
                for i in 0..k {
                    vtoks[1 + i] = df.sam_draft_buf[i] as i32;
                    parents[1 + i] = i as i32;
                }
                let mut surv = [1.0f32; qwen4exp::mtp_graph::MAX_VERIFY];
                let slen = if df
                    .copy_survivals
                    .is_high_confidence_exact(copy_src, match_len)
                {
                    0
                } else {
                    df.copy_survivals
                        .fill_survivals(copy_src, match_len, k, &mut surv)
                };
                (
                    model::dflash::DraftArm::LinearCopy,
                    k,
                    Some(copy_src),
                    ws_sam_hit,
                    false,
                    None,
                    slen,
                    surv,
                    surv,
                    0.0f64,
                )
            } else if let Some(ids) = self
                .vdraft
                .as_mut()
                .and_then(|d| d.propose(pos, token, sam_max_draft))
            {
                for (i, &id) in ids.iter().enumerate() {
                    vtoks[i + 1] = id as i32;
                    parents[i + 1] = i as i32;
                }
                let surv = [1.; qwen4exp::mtp_graph::MAX_VERIFY];
                (
                    model::dflash::DraftArm::LinearCopy,
                    ids.len(),
                    None,
                    false,
                    false,
                    None,
                    0,
                    surv,
                    surv,
                    0.,
                )
            } else {
                let guard_dec = if prefer_mtp {
                    model::dflash::GuardDecision::Cooldown
                } else if adaptive {
                    df.guard.decide_horizon()
                } else {
                    df.guard.decide()
                };
                let cheap_cand_cap = (budget * 2).clamp(16, model::dflash::TREE_DP_MAX_CAND);
                let mut try_cheap_tree =
                    |df: &mut Qwen4DFlash2, require_beat_neural: bool| -> Option<VerifyTree> {
                        if budget < 2 {
                            return None;
                        }
                        let mut cheap_cand = model::dflash::CandidateTree::root_only(token);
                        graft_cheap_hints_into_candidate_tree(
                            &df.sam,
                            df.sam_enabled,
                            sam_len_matches,
                            self.sam_scope.as_ref(),
                            &self.lookup,
                            &df.ouroboros,
                            &df.recycler,
                            prev_tok,
                            token,
                            tail_slice,
                            sam_max_draft,
                            cheap_cand_cap,
                            &mut df.sam_draft_buf,
                            &mut cheap_cand,
                        );
                        if df.episodic.is_enabled() {
                            let _ = model::episodic::merge_episodic_into_candidate_tree(
                                &df.episodic,
                                ep_hist_tail,
                                None,
                                cheap_cand_cap,
                                &mut cheap_cand,
                            );
                        }
                        if cheap_cand.len < 2 || (require_beat_neural && cheap_cand.len < 3) {
                            return None;
                        }
                        let sel = if adaptive {
                            df.episodic.filter_tree(ep_hist_tail, &mut cheap_cand);
                            horizon::select(&cheap_cand, budget)
                        } else {
                            self.spec_cost.select_optimal_subtree_2d_with_draft_ms(
                                &cheap_cand,
                                budget,
                                1.0,
                                0.0,
                            )
                        };
                        if sel.len < 2 {
                            return None;
                        }
                        if !adaptive
                            && require_beat_neural
                            && !model::dflash::cheap_tree_beats_neural(
                                &sel,
                                self.spec_cost.inner(),
                                &df.guard,
                            )
                        {
                            return None;
                        }
                        if self.extent.is_some() {
                            pool = Some((None, cheap_cand, 0));
                        }
                        Some(VerifyTree::from_selected(&sel))
                    };

                match guard_dec {
                    model::dflash::GuardDecision::CalibratePlain => {
                        // Arm 4: 1-token plain calibration step to anchor live `V(1)`.
                        // This empty draft is deliberate. Keep the verifier at width one.
                        cascade = false;
                        (
                            model::dflash::DraftArm::Plain,
                            0usize,
                            None,
                            false,
                            false,
                            None,
                            1usize,
                            [1.0f32; qwen4exp::mtp_graph::MAX_VERIFY],
                            [1.0f32; qwen4exp::mtp_graph::MAX_VERIFY],
                            0.0f64,
                        )
                    }
                    model::dflash::GuardDecision::Cooldown => {
                        // Neural cooldown: keep Arm 2 (`CheapTree`) alive at 0.00 ms draft cost
                        // ONLY when cheap hints clear the high-confidence `cheap_tree_beats_neural` bar!
                        if let Some(vtree) = try_cheap_tree(df, true) {
                            let n_nodes = vtree.len.min(verify_max_nodes);
                            for i in 0..n_nodes {
                                vtoks[i] = vtree.tokens[i] as i32;
                                parents[i] = vtree.parents[i];
                            }
                            (
                                model::dflash::DraftArm::CheapTree,
                                n_nodes.saturating_sub(1),
                                None,
                                false,
                                true,
                                None,
                                n_nodes,
                                vtree.survivals,
                                vtree.raw_survivals,
                                0.0f64,
                            )
                        } else {
                            // Arm 4: `Plain` (`T = 1`) only when cheap hints don't beat plain.
                            (
                                model::dflash::DraftArm::Plain,
                                0usize,
                                None,
                                false,
                                false,
                                None,
                                1usize,
                                [1.0f32; qwen4exp::mtp_graph::MAX_VERIFY],
                                [1.0f32; qwen4exp::mtp_graph::MAX_VERIFY],
                                0.0f64,
                            )
                        }
                    }
                    model::dflash::GuardDecision::RunNeural => 'neural: {
                        neural_ran = true;
                        // Arm 3: `NeuralPlusHints` (DFlash2 + cheap hints + exact Sequoia 2D Tree-DP).
                        // Cheap hints are grafted alongside DFlash2; never bypass neural drafting
                        // with uncalibrated 2-token hint trees during `RunNeural`.
                        {
                            self._model
                                .embed_token(token, &mut df.anchor_emb)
                                .map_err(EngineError)?;
                            let mut copyro_arm: Option<model::dflash::CoPyroArm> = None;
                            let mut grafted_hybrid = false;
                            let b1_draft_ms;
                            let may_chain_two_block = !df.two_block_disabled_by_env
                                && (df.two_block_enabled
                                    || (budget >= 9
                                        && self.spec_cost.inner().novel_ratio_obs() > 0
                                        && self.spec_cost.inner().chain_novel_ratio()
                                            < model::dflash::ECOSPEC_MAX_CHAIN_NOVEL_RATIO));
                            let mut sources = horizon::FusionSources::default();
                            let b1_cand_cap = if fusion {
                                horizon::FUSION_HINT_CAP
                            } else if neural_max_draft < single_cap {
                                (1 + neural_max_draft).min(model::dflash::TREE_DP_MAX_CAND)
                            } else if adaptive {
                                horizon::capacity(budget, single_cap).saturating_sub(2)
                            } else if may_chain_two_block {
                                (budget * 2)
                                    .clamp(16, model::dflash::TREE_DP_MAX_CAND)
                                    .min(model::dflash::TREE_DP_MAX_CAND.saturating_sub(single_cap))
                            } else {
                                (budget * 2).clamp(16, model::dflash::TREE_DP_MAX_CAND)
                            };

                            let mut neural = None;
                            let mut episodic_mask = 0;
                            let mut cand = if df.tree_enabled && neural_max_draft > 0 {
                                let de = df.model.cfg.n_embd;
                                let seed_embs: Option<&[f32]> = if model::dflash::query_copyro_seed(
                                    &df.sam,
                                    df.sam_enabled && sam_len_matches,
                                    &df.ouroboros,
                                    prev_tok,
                                    token,
                                    neural_max_draft
                                        .saturating_sub(1)
                                        .max(2)
                                        .min(neural_max_draft),
                                    &mut df.copyro_seed_buf,
                                ) {
                                    let arm = df.copyro_bandit.choose_arm();
                                    copyro_arm = Some(arm);
                                    if arm == model::dflash::CoPyroArm::Seeded {
                                        let n_seed = df
                                            .copyro_seed_buf
                                            .len()
                                            .min(model::dflash::COPYRO_MAX_SEED_SLOTS);
                                        if df.copyro_emb_buf.len() < n_seed * de {
                                            df.copyro_emb_buf.resize(n_seed * de, 0.0);
                                        }
                                        let mut valid_seed = 0usize;
                                        for (i, &stok) in
                                            df.copyro_seed_buf[..n_seed].iter().enumerate()
                                        {
                                            if (stok as usize) >= self.logits.len() {
                                                break;
                                            }
                                            self._model
                                                .embed_token(
                                                    stok,
                                                    &mut df.copyro_emb_buf[i * de..(i + 1) * de],
                                                )
                                                .map_err(EngineError)?;
                                            valid_seed += 1;
                                        }
                                        if valid_seed >= 2 {
                                            Some(&df.copyro_emb_buf[..valid_seed * de])
                                        } else {
                                            None
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                let tau_stop = df.tree_tau_stop;
                                let ep_ctx = df
                                    .episodic
                                    .is_enabled()
                                    .then_some((&df.episodic, ep_hist_tail));
                                let td = std::time::Instant::now();
                                let c = {
                                    let _pin =
                                        qwen4exp::graph::PinCpuGuard::enter(df.pool.cpus()[0]);
                                    df.model.draft_candidate_tree_seeded_with_episodic(
                                        &df.pool,
                                        token,
                                        &df.anchor_emb,
                                        pos,
                                        if fusion {
                                            horizon::FUSION_NEURAL_CAP
                                        } else {
                                            b1_cand_cap
                                        },
                                        tau_stop,
                                        ext_lm,
                                        seed_embs,
                                        false,
                                        if fusion { None } else { ep_ctx },
                                    )
                                };
                                let dt_s = td.elapsed().as_secs_f64();
                                df.draft_s += dt_s;
                                b1_draft_ms = dt_s * 1e3;
                                self.spec_cost.observe_draft(b1_draft_ms);

                                c
                            } else {
                                let td = std::time::Instant::now();
                                let draft = {
                                    let _pin =
                                        qwen4exp::graph::PinCpuGuard::enter(df.pool.cpus()[0]);
                                    df.model.draft_block(
                                        &df.pool,
                                        token,
                                        &df.anchor_emb,
                                        pos,
                                        neural_max_draft,
                                        ext_lm,
                                    )
                                };
                                let dt_s = td.elapsed().as_secs_f64();
                                df.draft_s += dt_s;
                                b1_draft_ms = dt_s * 1e3;
                                self.spec_cost.observe_draft(b1_draft_ms);

                                let mut c = model::dflash::CandidateTree::root_only(token);
                                let mut par = 0usize;
                                for i in 0..draft.len {
                                    if let Some(idx) =
                                        c.push(par, draft.tokens[i], draft.survivals[i + 1])
                                    {
                                        par = idx;
                                    }
                                }
                                c
                            };

                            // Probe the extra 3/4-token suffixes only after normal
                            // bypasses miss. These require the high-probability boost.
                            let head = dflash_head(&cand);
                            dflash_confidence = head.map_or(0., |(_, p)| p);
                            let short = pending.or_else(|| {
                                if !df.sam_enabled
                                    || !sam_len_matches
                                    || linear_copy_hit.is_some()
                                    || !head.is_some_and(|(_, p)| p >= 0.50)
                                {
                                    return None;
                                }
                                let matched = df.sam.try_draft_with_match_len(
                                    token,
                                    3,
                                    4,
                                    sam_max_draft.min(PL_MAX_DEPTH),
                                    &mut df.sam_draft_buf,
                                )?;
                                (matched < sam_min_match).then_some((
                                    model::dflash::LinearCopySource::LiveSam,
                                    matched,
                                    false,
                                ))
                            });
                            if let Some((src, matched, workspace)) = short {
                                let decision =
                                    native_sam::agreement(matched, df.sam_draft_buf[0], head);
                                tiny_copy = decision == native_sam::Agreement::Tiny;
                                if tiny_copy
                                    || (pending.is_some()
                                        && decision == native_sam::Agreement::Normal)
                                {
                                    let k =
                                        df.sam_draft_buf.len().min(budget - 1).min(PL_MAX_DEPTH);
                                    for i in 0..k {
                                        vtoks[i + 1] = df.sam_draft_buf[i] as i32;
                                        parents[i + 1] = i as i32;
                                    }
                                    let mut surv = [1.; qwen4exp::mtp_graph::MAX_VERIFY];
                                    let len = df
                                        .copy_survivals
                                        .fill_survivals(src, matched, k, &mut surv);
                                    break 'neural (
                                        model::dflash::DraftArm::LinearCopy,
                                        k,
                                        Some(src),
                                        workspace,
                                        false,
                                        None,
                                        len,
                                        surv,
                                        surv,
                                        b1_draft_ms,
                                    );
                                }
                            }

                            if df.tree_enabled && neural_max_draft > 0 {
                                if fusion {
                                    sources = horizon::FusionSources::neural(&cand);
                                    if df.hybrid_tree_enabled && df.sam_enabled {
                                        if let Some(scope) = self.sam_scope.as_ref() {
                                            for (matched, chain) in scope.fusion_hints(
                                                &self.lexicon,
                                                tail_slice,
                                                sam_max_draft,
                                            ) {
                                                sources.workspace(&mut cand, &[(matched, &chain)]);
                                                grafted_hybrid = true;
                                            }
                                        }
                                    }
                                }
                                if self.extent.is_some() {
                                    neural = Some(cand);
                                }
                                if df.hybrid_tree_enabled && budget >= 2 {
                                    grafted_hybrid |= graft_cheap_hints_into_candidate_tree(
                                        &df.sam,
                                        df.sam_enabled,
                                        sam_len_matches,
                                        if fusion {
                                            None
                                        } else {
                                            self.sam_scope.as_ref()
                                        },
                                        &self.lookup,
                                        &df.ouroboros,
                                        &df.recycler,
                                        prev_tok,
                                        token,
                                        tail_slice,
                                        sam_max_draft,
                                        b1_cand_cap,
                                        &mut df.sam_draft_buf,
                                        &mut cand,
                                    );
                                }
                                if df.episodic.is_enabled() && budget >= 2 {
                                    let ep_merge =
                                        model::episodic::merge_episodic_into_candidate_tree(
                                            &df.episodic,
                                            ep_hist_tail,
                                            df.model.last_draft_hidden(0),
                                            if fusion {
                                                model::dflash::TREE_DP_MAX_CAND
                                            } else {
                                                b1_cand_cap
                                            },
                                            &mut cand,
                                        );
                                    if ep_merge.injected + ep_merge.replaced + ep_merge.boosted > 0
                                    {
                                        grafted_hybrid = true;
                                        let (e, ne) = model::episodic::collect_episodic_edges(
                                            &cand,
                                            ep_merge.touched_mask,
                                        );
                                        episodic_mask = ep_merge.touched_mask;
                                        ep_edges = e;
                                        n_ep_edges = ne;
                                    }
                                }
                            }
                            if let Some(repair) = &mut self.repair {
                                repair.augment(
                                    &mut cand,
                                    df.sam.tokens(),
                                    pos,
                                    horizon::capacity(budget, single_cap),
                                );
                            }
                            let cal = self.spec_cost.calibration_factor(true);
                            let mut block2_ms = 0.0f64;
                            if adaptive {
                                df.episodic.filter_tree(ep_hist_tail, &mut cand);
                            }
                            let b1_depth = single_cap as u8;
                            if let Some((d7_idx, d7_tok, s7)) = cand.best_node_at_depth(b1_depth) {
                                let mut b1_exp_toks = 1.0f64;
                                let mut walk = d7_idx;
                                while walk > 0 {
                                    b1_exp_toks +=
                                        (cand.raw_survivals[walk] as f64 * cal).clamp(0.0, 1.0);
                                    let par = cand.parents[walk];
                                    if par < 0 {
                                        break;
                                    }
                                    walk = par as usize;
                                }
                                let cap = if df.max_depth > model::dflash::DFLASH2_MAX_DRAFT {
                                    requested_chain_cap(df.max_depth, single_cap, budget, s7)
                                } else if adaptive {
                                    // A second neural pass on the resident eight-core path
                                    // cost more than it saved. Preserve explicit opt-in.
                                    (!df.two_block_disabled_by_env
                                        && (!self.auto_horizon || df.two_block_explicit)
                                        && horizon::chain(budget, s7))
                                    .then_some(budget)
                                } else {
                                    ecospec_two_block_verify_cap(
                                        self.spec_cost.inner(),
                                        fast_active,
                                        df.two_block_explicit,
                                        df.two_block_disabled_by_env,
                                        budget,
                                        s7,
                                        b1_exp_toks,
                                        b1_depth as usize + 1,
                                        b1_draft_ms,
                                    )
                                };
                                if let Some(b2_cap) = cap {
                                    if (d7_tok as usize) < self.logits.len()
                                        && pos + (b1_depth as usize) + 1 < self.context
                                    {
                                        let rem_drafts = b2_cap
                                            .saturating_sub(1)
                                            .saturating_sub(b1_depth as usize)
                                            .min(single_cap)
                                            .min(
                                                self.context
                                                    .saturating_sub(pos + (b1_depth as usize) + 1),
                                            );
                                        if rem_drafts > 0 {
                                            self._model
                                                .embed_token(d7_tok, &mut df.anchor_emb)
                                                .map_err(EngineError)?;
                                            let tb2 = std::time::Instant::now();
                                            let b2 = {
                                                let _pin = qwen4exp::graph::PinCpuGuard::enter(
                                                    df.pool.cpus()[0],
                                                );
                                                df.model.draft_block(
                                                    &df.pool,
                                                    d7_tok,
                                                    &df.anchor_emb,
                                                    pos + (b1_depth as usize),
                                                    rem_drafts,
                                                    ext_lm,
                                                )
                                            };
                                            let b2_s = tb2.elapsed().as_secs_f64();
                                            df.draft_s += b2_s;
                                            block2_ms = b2_s * 1e3;
                                            block2_ran = true;
                                            if cand.chain_block2(
                                                d7_idx,
                                                &b2.tokens[..b2.len],
                                                &b2.survivals[1..=b2.len],
                                                adaptive,
                                            ) > 0
                                            {
                                                df.two_block_steps += 1;
                                            }
                                        }
                                    }
                                }
                            }

                            let vtree = if adaptive || fusion {
                                if adaptive && block2_ran {
                                    df.episodic.filter_tree(ep_hist_tail, &mut cand);
                                }
                                let selected = if fusion {
                                    sources.episodic(episodic_mask);
                                    let sel =
                                        self.tree_budget.select(&cand, budget, &sources, |n, s| {
                                            self.spec_cost.inner().horizon_verify_ms(n, s)
                                        });
                                    fused_tree = Some(sel);
                                    sel
                                } else {
                                    horizon::select(&cand, budget)
                                };
                                VerifyTree::from_selected(&selected)
                            } else if df.conf_thresh > 0.0 {
                                VerifyTree::from_candidate_conf_thresh(
                                    &cand,
                                    budget,
                                    df.conf_thresh,
                                )
                            } else {
                                // Keep single-block neural verification within one
                                // block on Apple. Copy bursts keep their own budget.
                                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                                let budget = if !block2_ran
                                    && qwen4exp::qwen4_experts::metal_qwen_enabled()
                                {
                                    budget.min(single_cap + 1)
                                } else {
                                    budget
                                };
                                let sel = self
                                    .spec_cost
                                    .select_optimal_subtree_2d(&cand, budget, cal, block2_ms);
                                VerifyTree::from_selected(&sel)
                            };

                            if self.extent.is_some() && df.conf_thresh <= 0. {
                                pool = Some((Some(neural.unwrap_or(cand)), cand, episodic_mask));
                            }
                            let n_nodes = vtree.len.min(verify_max_nodes);
                            for i in 0..n_nodes {
                                vtoks[i] = vtree.tokens[i] as i32;
                                parents[i] = vtree.parents[i];
                            }
                            let k = n_nodes.saturating_sub(1);
                            (
                                if k == 0 {
                                    model::dflash::DraftArm::Plain
                                } else {
                                    model::dflash::DraftArm::NeuralPlusHints
                                },
                                k,
                                None,
                                false,
                                grafted_hybrid,
                                copyro_arm,
                                n_nodes,
                                vtree.survivals,
                                vtree.raw_survivals,
                                b1_draft_ms + block2_ms,
                            )
                        }
                    }
                }
            }
        };
        // Keep the existing arm arbitration (including plain calibration).
        // All eligible arms share one bounded target-token proposal pool.
        let copy = draft_arm == model::dflash::DraftArm::LinearCopy;
        if let Some(req) = self.extent.as_mut().filter(|_| copy || pool.is_some()) {
            let start = std::time::Instant::now();
            let df = self.dflash2.as_ref().unwrap();
            let binding = req.binding();
            let mut trie = Trie::new(binding, df.sam.tokens(), token)
                .ok_or_else(|| EngineError("invalid extent binding".into()))?;
            let mut incumbent = VerifyTree::default();
            incumbent.len = 1 + n_draft;
            incumbent.parents = parents;
            for i in 0..incumbent.len {
                incumbent.tokens[i] = vtoks[i] as u32;
            }
            if let Some((neural, candidates, episodic_mask)) = pool {
                if let Some(c) = neural {
                    trie.import(&c, Source::DFlash2);
                }
                trie.import_hints(&candidates, episodic_mask);
            } else {
                let source = if used_ws_sam {
                    Source::Workspace
                } else {
                    Source::Sam
                };
                for i in 1..incumbent.len {
                    let confidence = if surv_len == 0 {
                        0.99
                    } else {
                        (surv_arr[i] / surv_arr[i - 1].max(f32::EPSILON)).clamp(0., 1.)
                    };
                    trie.insert(
                        binding,
                        proposal_spans::Edge {
                            parent: i - 1,
                            token: incumbent.tokens[i],
                            depth: i,
                            source,
                            confidence,
                        },
                    );
                }
            }
            let tail_len = build_workspace_sam_tail(df.sam.tokens(), token, &mut tail_buf);
            let tail = &tail_buf[..tail_len];
            if df.sam_enabled && df.sam.len() == pos {
                let mut hints = model::dflash::CandidateTree::root_only(token);
                model::dflash::merge_sam_into_candidate_tree(
                    &df.sam,
                    token,
                    2,
                    model::dflash::TREE_DP_MAX_CAND,
                    &mut hints,
                );
                trie.import(&hints, Source::Sam);
            }
            if df.episodic.is_enabled() {
                let mut chain = Vec::with_capacity(15);
                df.episodic
                    .propose_chain(&tail[..tail.len() - 1], token, 15, &mut chain);
                trie.chain(binding, Source::Episodic, &chain, 0.6);
            }
            req.edits.graft(&mut trie, tail);
            if let Some(scope) = self.sam_scope.as_ref() {
                for (_, branch) in scope.query_tree_branches(tail, 4, 2, sam_max_draft) {
                    trie.chain(binding, Source::Workspace, &branch, 0.75);
                }
            }
            // In horizon mode only the supplied physical profile and static
            // shape prior may price lanes. Never feed elapsed time into planning.
            let prior = adaptive.then(Qwen4SpecCost::new);
            let price = prior.as_ref().map_or(neural_draft_ms, |cost| {
                if copy {
                    0.
                } else {
                    cost.inner().draft_ms
                }
            });
            if let Some(tree) = req.select(
                trie,
                &incumbent,
                budget,
                price,
                prior.as_ref().unwrap_or(&self.spec_cost),
                (!adaptive).then_some(start),
            ) {
                if copy
                    && (tree.len > incumbent.len
                        || tree.tokens[..tree.len] != incumbent.tokens[..tree.len]
                        || tree.is_branching())
                {
                    // Do not credit a different source's hit to the copy arm.
                    draft_arm = model::dflash::DraftArm::CheapTree;
                    copy_source = None;
                }
                for i in 0..tree.len {
                    vtoks[i] = tree.tokens[i] as i32;
                }
                parents = tree.parents;
                n_draft = tree.len - 1;
                surv_len = tree.len;
                surv_arr = tree.survivals;
                raw_surv_arr = tree.raw_survivals;
            }
        }
        let used_sam = draft_arm == model::dflash::DraftArm::LinearCopy;
        let used_cheap_tree = draft_arm == model::dflash::DraftArm::CheapTree;
        // Do not replace copies or externally bound proposals. Use raw root
        // confidence before calibration/grafting. DFlash2 and MTP share exactly
        // one verifier and the same target-only sampling and commit walk.
        let used_mtp = cascade
            && !used_sam
            && !used_cheap_tree
            && Cascade::fallback(
                n_draft,
                dflash_confidence,
                self.dflash2.as_ref().unwrap().conf_thresh,
            );
        if used_mtp {
            n_draft = self.cascade_chain(&mut vtoks[..budget], &mut parents, &mut surv_arr)?;
            surv_len = n_draft + 1;
            fused_tree = None;
            n_ep_edges = 0;
        }
        let used_hybrid = used_hybrid && !used_mtp;
        let used_neural = !used_mtp
            && (draft_arm == model::dflash::DraftArm::NeuralPlusHints
                || (draft_arm == model::dflash::DraftArm::Plain && neural_ran));

        if surv_len == 0 && n_draft == 0 {
            eprintln!(
                "qwen4-dflash2: empty draft at pos={pos} token={token} max_draft={sam_max_draft} used_sam={used_sam} kv_len={}",
                self.dflash2.as_ref().unwrap().model.kv_len()
            );
            return Ok(None);
        }
        let n = 1 + n_draft;
        let is_tree = (1..n).any(|i| parents[i] != (i as i32) - 1);
        let vslice = &vtoks[..n];
        let pslice = &parents[..n];
        let n_vocab = self.logits.len();
        let h_dim = self.ctx.h_dim();
        self.spec_hbuf.resize(n * h_dim, 0.0);

        // Use the same rule for the C++ wave decision and the Rust commit.
        // Verbatim copy verification (SAM / cheap tree) disables relaxation and
        // aggressive pruning (allowing gentle k=6 pruning on :turbo WorkspaceSam
        // replay); neural DFlash2 trees with grafted hints keep relaxation active
        // and use gentler MoE floor (+1 expert) so grafted code branches survive.
        let mut pruned = false;
        let exact_copy = used_sam || used_cheap_tree;
        let protect_copy =
            choose.is_none() && !need_all_logits && exact_copy && self.is_fast_mode_active();
        let turbo_ws_prune = protect_copy && used_ws_sam && self.fast_moe_min_k <= 5;
        let (tau, solo) = self
            .spec_cost
            .streak_thresholds(self.fast_moe_prune_tau, self.fast_moe_prune_tau_solo);
        if self.spec_cost.is_fast && !protect_copy {
            let eff_min_k = if used_hybrid {
                self.fast_moe_min_k.max(6)
            } else {
                self.fast_moe_min_k
            };
            self.ctx.set_moe_prune_v2(
                tau,
                solo,
                eff_min_k,
                self.fast_moe_edge_first,
                self.fast_moe_edge_last,
            );
        }
        if protect_copy {
            if turbo_ws_prune {
                self.ctx.set_moe_prune_v2(
                    0.08,
                    0.0,
                    6,
                    self.fast_moe_edge_first,
                    self.fast_moe_edge_last,
                );
            } else {
                self.ctx.set_moe_prune_v2(0.0, 0.0, 0, 0, 0);
            }
            self.ctx.set_qsa_topk(0);
            self.ctx.set_verify_relax_v2(0.0, 0.0, &self.strict_tokens);
        }
        if surv_len > 0 {
            let greedy =
                !need_all_logits && choose.is_none() && (exact_copy || !self.is_fast_mode_active());
            self.ctx.arm_verify(&surv_arr[..surv_len], greedy);
        } else {
            self.ctx.set_verify_survival(&[]);
        }

        let v_threads = if n >= 16 && crate::cpu_pools::x1_elite() {
            self.threads_verify
        } else {
            active_threads(n, self.threads, self.threads_verify)
        };
        if let Some(ref exp) = self._experts {
            exp.reset_verify_expert_stats();
        }
        let mut path = [0i32; qwen4exp::mtp_graph::MAX_VERIFY];
        let mut all_am = [0u32; qwen4exp::mtp_graph::MAX_VERIFY];
        let capture = self
            ._experts
            .as_ref()
            .filter(|_| self.repair.is_some())
            .map(|e| e.begin_routes());
        let mut argmaxes = Vec::<u32>::with_capacity(n);
        let tv = std::time::Instant::now();
        let (n_active, commit_m) = if let Some(draw) = choose.as_deref_mut().filter(|_| rank > 0) {
            let ids = self
                .ctx
                .verify_topk(
                    vslice,
                    is_tree.then_some(pslice),
                    v_threads,
                    rank,
                    &mut self.spec_hbuf,
                )
                .map_err(EngineError)?;
            for i in 0..n {
                all_am[i] = ids[i] as u32;
            }
            let cm = walk_candidates(
                &self.ctx,
                vslice,
                pslice,
                &mut self.spec_lbuf,
                n_vocab,
                draw,
                &mut path,
                &mut argmaxes,
            )?;
            self.logits_dirty_row = Some(path[cm - 1] as usize);
            (n, cm)
        } else if need_all_logits {
            self.spec_lbuf.resize(n * n_vocab, 0.0);
            if is_tree {
                self.ctx
                    .verify_tree(
                        vslice,
                        pslice,
                        v_threads,
                        &mut self.spec_lbuf,
                        &mut self.spec_hbuf,
                    )
                    .map_err(EngineError)?;
            } else {
                self.ctx
                    .verify(vslice, v_threads, &mut self.spec_lbuf, &mut self.spec_hbuf)
                    .map_err(EngineError)?;
            }
            let na = self.ctx.active_lanes().clamp(1, n);
            let spec_lbuf = &self.spec_lbuf;
            for i in 0..na {
                all_am[i] = crate::sampling::argmax(&spec_lbuf[i * n_vocab..(i + 1) * n_vocab]);
            }
            let cm = if let Some(draw) = choose {
                walk_sampled(
                    vslice,
                    pslice,
                    na,
                    spec_lbuf,
                    n_vocab,
                    draw,
                    &mut path,
                    &mut argmaxes,
                )?
            } else {
                walk_verified_tree_path(
                    vslice,
                    pslice,
                    na,
                    |cur| all_am[cur],
                    &mut path,
                    &mut argmaxes,
                )
            };
            let last_node = path[cm - 1] as usize;
            self.logits
                .copy_from_slice(&self.spec_lbuf[last_node * n_vocab..(last_node + 1) * n_vocab]);
            self.logits_dirty_row = None;
            (na, cm)
        } else {
            #[cfg(feature = "flash-npu")]
            let _npu_lease = {
                let fast_allowed = self.fast_npu_verify.resolve(1, self.is_fast_mode_active()) > 0;
                self._npu
                    .as_deref()
                    .filter(|npu| {
                        let min_t = npu.verify_hmx_min_tokens();
                        fast_allowed && min_t > 0 && n >= min_t
                    })
                    .map(|npu| npu.begin_prefill_lease(n))
            };
            static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *LOG.get_or_init(|| std::env::var("OXE_DSPARK_LOG").as_deref() == Ok("1")) {
                #[cfg(feature = "flash-npu")]
                let hmx = _npu_lease.is_some();
                #[cfg(not(feature = "flash-npu"))]
                let hmx = false;
                let pruning = !protect_copy && (tau > 0. || solo > 0.);
                eprintln!("DFlash2 n={n} mean_acc={:.2} moe_prune_active={pruning} npu_verify_active={hmx} w4a8_active={}", self.spec_cost.mean_acc.unwrap_or_default(), self.fast_w4a8);
            }
            let mut am = [0i32; qwen4exp::mtp_graph::MAX_VERIFY];
            let adaptive = !exact_copy
                && !sched::is_snapdragon()
                && n <= 16
                && self.governor.budget() > 0
                && self.spec_cost.mean_acc.unwrap_or_default() < 5.;
            if adaptive {
                self.ctx.set_union_budget(self.governor.budget());
            }
            let verified = {
                if is_tree {
                    self.ctx.verify_tree_argmax(
                        vslice,
                        pslice,
                        v_threads,
                        &mut am[..n],
                        &mut self.spec_hbuf,
                    )
                } else {
                    self.ctx
                        .verify_argmax(vslice, v_threads, &mut am[..n], &mut self.spec_hbuf)
                }
            };
            if adaptive {
                pruned = self.ctx.set_union_budget(0);
            }
            if protect_copy {
                self.ctx.set_verify_relax_v2(
                    self.fast_relax_delta,
                    self.fast_gap_lock,
                    &self.strict_tokens,
                );
                self.ctx.set_moe_prune_v2(
                    tau,
                    solo,
                    self.fast_moe_min_k,
                    self.fast_moe_edge_first,
                    self.fast_moe_edge_last,
                );
                self.ctx.set_qsa_topk(self.fast_qsa_top_k);
            }
            verified.map_err(EngineError)?;
            #[cfg(feature = "flash-npu")]
            if let Some(npu) = &self._npu {
                npu.check_moe_arithmetic().map_err(EngineError)?;
            }
            let na = self.ctx.active_lanes().clamp(1, n);
            for i in 0..na {
                all_am[i] = am[i] as u32;
            }
            let cm = walk_verified_tree_path_relaxed_v2(
                vslice,
                pslice,
                na,
                |cur| all_am[cur],
                if exact_copy {
                    0.0
                } else {
                    self.fast_relax_delta
                },
                self.fast_gap_lock,
                &self.strict_tokens,
                &self.token_lock_tiers,
                |cur| self.ctx.verify_max_val(cur),
                |cur| self.ctx.verify_second_val(cur),
                |ln| self.ctx.verify_cand_val(ln),
                #[cfg(test)]
                self.swap_budget
                    .as_mut()
                    .filter(|_| self.fast_relax_delta > 0.),
                &mut path,
                &mut argmaxes,
            );
            if self.fast_relax_delta > 0.
                && path[..cm]
                    .iter()
                    .zip(&argmaxes)
                    .any(|(&i, &id)| all_am[i as usize] != id)
            {
                self.repair = None;
                self.extent = None;
            }
            let last_node = path[cm - 1] as usize;
            self.logits_dirty_row = Some(last_node);
            (na, cm)
        };
        if let Some(tree) = fused_tree {
            let mut lanes = [0; model::dflash::SPEC_TREE_MAX_VERIFY];
            for (dst, &i) in lanes.iter_mut().zip(&path[..commit_m]) {
                *dst = i as usize;
            }
            self.tree_budget.observe(&tree, &lanes[..commit_m]);
        }
        let verify_s = tv.elapsed().as_secs_f64();
        if let Some(start) = drafting {
            self.spec_times.0 += (tv - start).as_secs_f64();
            self.spec_times.1 += verify_s;
        }
        let planned_sibs = Qwen4SpecCost::count_tree_siblings(&parents[..n]);
        let active_sibs = Qwen4SpecCost::count_tree_siblings(&parents[..n_active]);
        let total_layers = qwen4exp::qwen4_experts::LAYERS;
        let drop_layer = self.ctx.drop_layer().min(total_layers);
        if n <= model::dflash::SPEC_TREE_MAX_VERIFY {
            if let Some(mean_unique) = self
                ._experts
                .as_deref()
                .and_then(|e| e.take_verify_expert_stats())
            {
                self.spec_cost.observe_unique_experts_with_drop(
                    n,
                    n_active,
                    planned_sibs,
                    active_sibs,
                    drop_layer,
                    total_layers,
                    mean_unique,
                );
            }
            self.spec_cost.observe_verify_tree_with_drop(
                n,
                n_active,
                planned_sibs,
                active_sibs,
                drop_layer,
                total_layers,
                verify_s * 1e3,
            );
        }
        let accepted = commit_m - 1;
        if is_tree {
            self.ctx
                .commit_tree(&path[..commit_m])
                .map_err(EngineError)?;
        } else {
            self.ctx.commit(commit_m).map_err(EngineError)?;
        }

        let mut committed_toks = [0u32; qwen4exp::mtp_graph::MAX_VERIFY];
        for r in 0..commit_m {
            let idx = path[r] as usize;
            let tok_r = vtoks[idx] as u32;
            committed_toks[r] = tok_r;
            self.lookup.push(tok_r);
        }
        if pruned {
            self.governor.commit(commit_m);
        }
        self.spec_win.record_commit(commit_m, &path);
        self.spec_win.full_rows = need_all_logits && rank == 0;
        if !need_all_logits {
            self.spec_cost.observe_streak(accepted, exact_copy);
        }
        if let (Some(guard), Some(repair)) = (capture, &mut self.repair) {
            repair.record_commit(
                pos,
                self.dflash2.as_ref().unwrap().sam.tokens(),
                &vslice[..n_active],
                &pslice[..n_active],
                &path[..commit_m],
                &argmaxes,
                &guard.finish(),
            );
        }
        if let Some(req) = self.extent.as_mut() {
            req.commit(n_active, &path[..commit_m], &argmaxes);
        }
        // Externally supplied linear blocks are attributed by the caller.
        if triple.is_none() {
            use crate::telemetry::CascadeStage;
            let stage = if used_mtp {
                CascadeStage::Mtp
            } else if copy_source == Some(model::dflash::LinearCopySource::ToolJump) {
                CascadeStage::ToolSam
            } else if used_sam || used_cheap_tree {
                CascadeStage::Sam
            } else {
                CascadeStage::DFlash2
            };
            stage.record(n_draft, accepted);
        }
        self.spec_drafted += n_draft as u64;
        self.spec_accepted += accepted as u64;

        {
            let df = self.dflash2.as_mut().unwrap();
            if used_mtp {
                df.cascade.observe_mtp(accepted);
            } else if cascade && used_neural {
                let missed = argmaxes
                    .last()
                    .is_some_and(|&id| !df.model.covers_token(id, external_rows));
                df.cascade
                    .observe_dflash(&path[..commit_m], &pslice[..n_active], missed);
            }
            if let Some(src) = copy_source.filter(|_| !tiny_copy) {
                df.copy_survivals.observe(src, n_draft, accepted);
            }
            let pure_neural = self.spec_cost.observe_neural_round(
                &mut df.guard,
                used_neural,
                used_hybrid,
                neural_draft_ms + verify_s * 1e3,
                &parents[..n],
                &raw_surv_arr[..n],
                &surv_arr[..n],
                &path[..commit_m],
                n_active,
            );
            let tap_dim = df.model.tap_dim();
            let taps = self.ctx.dflash_taps_slice();
            let max_node_idx = path[..commit_m]
                .iter()
                .map(|&p| p as usize)
                .max()
                .unwrap_or(0);
            if taps.len() >= (max_node_idx + 1) * tap_dim {
                // CRITICAL: gather tapped hidden states strictly along `path[0..commit_m]`,
                // NEVER contiguous `&taps[..commit_m * tap_dim]` on branching trees!
                gather_path_taps(taps, &path[..commit_m], tap_dim, &mut df.tap_gather_buf);
                df.model.queue_target_features(
                    &df.tap_gather_buf[..commit_m * tap_dim],
                    pos,
                    commit_m,
                );
            }
            let mut vtoks_u32 = [0u32; qwen4exp::mtp_graph::MAX_VERIFY];
            for i in 0..n_active {
                vtoks_u32[i] = vtoks[i] as u32;
            }
            if df.episodic.is_enabled() {
                df.episodic.clear_rejected_edges();
                let mut path_u = [0usize; qwen4exp::mtp_graph::MAX_VERIFY];
                for r in 0..commit_m {
                    path_u[r] = path[r] as usize;
                }
                let mut div_depth = 0usize;
                let mut cur_n = path[commit_m - 1];
                while cur_n > 0 && div_depth < qwen4exp::mtp_graph::MAX_VERIFY {
                    cur_n = parents[cur_n as usize];
                    div_depth += 1;
                }
                let div_hidden = if used_neural && !block2_ran {
                    df.model.last_draft_hidden(div_depth)
                } else {
                    None
                };
                let hist = df.sam.tokens();
                let hist_tail = &hist[hist.len().saturating_sub(2)..];
                if let Some(&bonus_tok) = argmaxes.get(commit_m - 1) {
                    df.episodic.observe_verify_tree(
                        hist_tail,
                        &vtoks_u32[..n_active],
                        &parents[..n_active],
                        n_active,
                        &path_u[..commit_m],
                        bonus_tok,
                        pos,
                        div_hidden,
                    );
                }
                if adaptive {
                    if let Some(scope) = &self.sam_scope {
                        scope.reject_edges(df.episodic.rejected_edges());
                    }
                }
                let ep_acc = model::episodic::count_accepted_episodic_edges(
                    &vtoks_u32[..n_active],
                    &path_u[..commit_m],
                    &ep_edges[..n_ep_edges],
                );
                df.episodic.record_episodic_accepted(ep_acc);
            }
            for &tok_r in &committed_toks[..commit_m] {
                df.sam.extend(tok_r);
            }
            df.recycler
                .observe_verify(&vtoks_u32[..n_active], &all_am[..n_active]);
            df.ouroboros.harvest_verify_tree(
                &vtoks_u32[..n_active],
                &parents[..n_active],
                &all_am[..n_active],
            );
            if let Some(arm) = copyro_arm.filter(|_| !used_mtp) {
                df.copyro_bandit.observe(arm, accepted);
            }
            df.model.observe_tokens(&argmaxes);
            df.hot_vocab.observe(&argmaxes);
            if pure_neural && df.tree_enabled && n >= 2 && self.fast_relax_delta == 0.0 {
                df.model.observe_tree_calibration(surv_arr[1], commit_m > 1);
            }
            df.steps += 1;
            if is_tree {
                df.tree_steps += 1;
            }
            if used_hybrid {
                df.hybrid_steps += 1;
            }
            if used_cheap_tree {
                df.cheap_tree_steps += 1;
            }
            df.verify_s += verify_s;
            df.total_lanes_planned += n as u64;
            df.total_lanes_active += n_active as u64;
            if n_active < n {
                df.dropped_steps += 1;
            }
            if used_sam {
                df.sam_steps += 1;
                if used_ws_sam {
                    df.workspace_sam_steps += 1;
                }
                if copy_source == Some(model::dflash::LinearCopySource::ReanchoredSam) {
                    df.reanchor_steps += 1;
                }
                df.sam_drafted += n_draft as u64;
                df.sam_accepted += accepted as u64;
            }
        }
        if let Some(m) = self.mtp.as_mut().filter(|m| m.synced) {
            let mut ids = [0; qwen4exp::mtp_graph::MAX_VERIFY];
            for (id, &tok) in ids.iter_mut().zip(&committed_toks[..commit_m]) {
                *id = tok as i32;
            }
            m.commit_path(
                pos,
                &ids[..commit_m],
                &path[..commit_m],
                &self.spec_hbuf,
                used_mtp,
            );
            if m.pending_catchup
                .as_ref()
                .is_some_and(|(_, ids, _)| ids.len() >= MTP_CATCHUP_CHUNK)
            {
                self.flush_mtp_catchup()?;
                self.ctx.release_prefill_scratch();
            }
        }
        self.observe_workspace_sam(&committed_toks[..1]);

        self.cold_mmap_tick += 1;
        if self.cold_mmap_tick % 256 == 0 {
            self._model.release_cold_mmap_pages();
        }

        let extra: Vec<u32> = committed_toks[1..commit_m].to_vec();
        Ok(Some((extra, commit_m, argmaxes)))
    }

    fn sampled_rows(&mut self, m: usize, retain_logits: bool) -> Vec<Vec<f32>> {
        let vocab = self.logits.len();
        (0..m)
            .map(|i| {
                if !retain_logits {
                    return Vec::new();
                }
                let lane = self.spec_win.node_at(i);
                self.logit_pool
                    .copy(&self.spec_lbuf[lane * vocab..(lane + 1) * vocab])
            })
            .collect()
    }

    #[expect(clippy::type_complexity)]
    fn decode_ranked_tree(
        &mut self,
        token: u32,
        retain_logits: bool,
        rank: i32,
        choose: &mut dyn FnMut(usize, &[f32], Option<u32>) -> u32,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        if self.dflash2.is_none()
            && self.mtp.is_none()
            && !self.vdraft.as_ref().is_some_and(|d| d.enabled())
        {
            return Ok(None);
        }
        let rank = if !retain_logits
            && (1..=64).contains(&rank)
            && !self.is_fast_mode_active()
            && cfg!(target_os = "macos")
            && self.use_metal_steps()
            && std::env::var("OXE_METAL_TOPK").as_deref() == Ok("1")
        {
            // Request a superset supported by the ranked graph. The sampler
            // applies the original k before top-p and temperature.
            (rank as u32).next_power_of_two().max(8) as i32
        } else if !retain_logits
            && matches!(rank, 8 | 16 | 32 | 64)
            && !self.is_fast_mode_active()
            && std::env::var("OXE_PLANE_V2").as_deref() == Ok("1")
        {
            rank
        } else {
            0
        };
        let Some((_, m, out)) = self.run_spec_cycle(None, token, true, Some(choose), rank, None)?
        else {
            return Ok(None);
        };
        let rows = self.sampled_rows(m, retain_logits);
        Ok(Some((out, rows)))
    }

    /// Arbitrate between live or workspace SAM, prompt lookup,
    /// hybrid PromptLookup + MTP trees, and EAGLE-2 dynamic best-first `blk.40` MTP trees
    /// (with batched sibling `blk.40` calls and exact GDN+QSA tree verification).
    fn run_spec_cycle(
        &mut self,
        triple: Option<&[u32]>,
        token: u32,
        need_all_logits: bool,
        choose: Option<TreeChoice<'_>>,
        rank: i32,
        sampler: Option<&mut crate::sampling::Sampler>,
    ) -> Result<Option<SpecCycle>> {
        // Auto retains its worker after a fast turn. Strict verification must
        // pause it too, even though proposals and capture are disabled.
        let bank = self.vdraft.as_mut().and_then(|d| {
            d.settle(self.ctx.pos());
            d.bank.clone()
        });
        let _active = bank.as_ref().and_then(|b| b.enter());
        let training = self.vdraft.as_ref().is_some_and(|d| d.training());
        let result = self
            .run_spec_cycle_inner(
                triple,
                token,
                need_all_logits || training,
                choose,
                if training { 0 } else { rank },
                sampler,
            )
            .inspect_err(|_| {
                if let Some(m) = &mut self.mtp {
                    m.invalidate();
                }
            })?;
        if let (Some(d), Some((extra, count, _))) = (&mut self.vdraft, &result) {
            if d.enabled() {
                let h = self.ctx.h_dim();
                let v = self.logits.len();
                for i in 0..*count {
                    let lane = self.spec_win.node_at(i);
                    let seed = if i == 0 { token } else { extra[i - 1] };
                    d.stage(
                        seed,
                        &self.spec_hbuf[lane * h..][..h],
                        if training {
                            &self.spec_lbuf[lane * v..][..v]
                        } else {
                            &[]
                        },
                    );
                }
            }
        }
        Ok(result)
    }

    fn run_spec_cycle_inner(
        &mut self,
        triple: Option<&[u32]>,
        token: u32,
        need_all_logits: bool,
        mut choose: Option<TreeChoice<'_>>,
        rank: i32,
        mut sampler: Option<&mut crate::sampling::Sampler>,
    ) -> Result<Option<SpecCycle>> {
        self.bind_lookup();
        let trace_start = self
            .mtp
            .as_ref()
            .filter(|m| m.trace_tree)
            .map(|_| std::time::Instant::now());
        let _prewarm_pause = self._experts.as_ref().map(|e| e.pause_prewarm());
        self.spec_win.invalidate();
        if !self.spec_enabled {
            return Ok(None);
        }
        if self.pending_history {
            let tokens = self.ctx.tokens_u32();
            self.lookup.rebuild(&tokens);
            self.lookup.bind_history(self.sam_scope.as_ref());
            if let Some(df) = &mut self.dflash2 {
                df.sam.rebuild_from(&tokens);
                df.episodic.observe_prefill(0, &tokens);
                df.model.observe_tokens(&tokens);
                df.hot_vocab.observe(&tokens);
            }
            self.pending_history = false;
        }
        if self.dflash2.is_some() {
            return self.run_dflash2_cycle(triple, token, need_all_logits, choose, rank);
        }
        let pos = self.ctx.pos();
        let drafting = (self.adaptive_limit != usize::MAX).then(std::time::Instant::now);
        // As in DFlash2, avoid verifying and rewinding an unused greedy SAM suffix.
        let end =
            if !need_all_logits && choose.is_none() && triple.is_none() && self.extent.is_none() {
                self.verify_end
            } else {
                self.context
            };
        let avail = end.saturating_sub(pos + 1);
        let max_draft = self
            .verify_cap()
            .saturating_sub(1)
            .min(avail)
            .min(self.adaptive_limit);
        if max_draft == 0 {
            return Ok(None);
        }
        if token as usize >= self.logits.len() {
            return Err(EngineError(format!("token {token} out of vocab")));
        }

        let metal_steps = self.use_metal_steps();
        let cpu_tree =
            spec_tree::LINUX_ARM && self.mtp.as_ref().is_some_and(|m| m.budget.is_some());
        let max_nodes = (1 + max_draft).min(MTP_TREE_MAX_NODES);
        let mtp_info = self
            .mtp
            .as_ref()
            .filter(|m| m.synced)
            .map(|m| (m.h_dim, m.depth.min(m.max_depth).min(max_draft)));
        let mtp_best = mtp_info.and_then(|(_, cap)| {
            if cap > 0 {
                let m = self.mtp.as_ref().unwrap();
                // Keep fallback and copy pricing at the default chain depth.
                Some(
                    self.spec_cost
                        .best_mtp(&m.cum_accept, if cpu_tree { cap.min(3) } else { cap }),
                )
            } else {
                None
            }
        });

        // Sampled branch reuse uses a u16 lane mask, even on linear copies.
        let copy_cap = if choose.is_some() || sampler.is_some() {
            max_draft.min(model::spec_tree::LANES - 1)
        } else {
            max_draft
        };
        let pl_max = max_draft.min(PL_MAX_DEPTH);
        // Fused catch-up and top-k root draft in blk.40.
        // Both resident backends support linear graphs up to verify_cap().
        // Wide GDN replay is optional and does not set the graph width.
        let resident_cpu = spec_tree::LINUX_ARM
            && self._experts.as_ref().is_some_and(|e| {
                e.is_fully_resident() || (sched::calibrated_x_plus() && e.is_high_resident())
            });
        let xplus_wide_copy = sched::calibrated_x_plus();
        let width = CopyWidth::select(
            self.greedy_request,
            (self.strict_greedy && !self.is_fast_mode_active()) || xplus_wide_copy,
            metal_steps,
            resident_cpu,
            sampler.is_some() || choose.is_some() || triple.is_some(),
        );
        let wide_greedy = width != CopyWidth::Standard;
        let mut copies = if triple.is_some() {
            [None, None]
        } else {
            self.lookup.native_copies(
                pos,
                token,
                copy_cap,
                self.sam_scope.as_ref(),
                &self.lexicon,
                width,
            )
        };
        let ready = self.lookup.sources.ready.take();
        let mut hint = if wide_greedy && copy_cap >= 4 && self.lookup.toks.len() == pos {
            ready
                .filter(|(winner, _)| *winner == token)
                .map(|(_, h)| h)
                .or_else(|| self.lookup.sources.query(&self.lookup.toks, &[token]))
                .filter(|h| {
                    h.source != sources::Source::Local
                        && copies.iter().flatten().all(|c| c.matched < h.matched)
                })
        } else {
            None
        };
        let vdraft = if triple.is_none() {
            self.vdraft
                .as_mut()
                .and_then(|d| d.propose(pos, token, max_draft))
        } else {
            None
        };
        let mut rtoks = [0i32; MTP_SPARSE_SUPPORT];
        let mut rprobs = [0.0f32; MTP_SPARSE_SUPPORT];
        let support = if sampler.is_some() {
            MTP_SPARSE_SUPPORT
        } else {
            MTP_TREE_TOPK
        };
        let mut ran_mtp_root = false;
        let can_probe = mtp_best.is_some() && triple.is_none() && vdraft.is_none();
        let mut cold_tiny = false;
        let mut fallback =
            if triple.is_none() && hint.is_none() && copies.iter().all(Option::is_none) {
                let ready = self.lookup.cooldown == 0;
                let mut proposal = self.lookup.propose_matched(token, pl_max);
                if ready && can_probe && proposal.0.is_empty() {
                    if let Some(ids) = self.lookup.cold_tiny(token, pl_max) {
                        proposal = (ids, 3);
                        cold_tiny = true;
                    }
                }
                proposal
            } else {
                (Vec::new(), 0)
            };
        // Probe once. Keep the root KV and top-k for the normal tree/chain on disagreement.
        let short = hint.map_or_else(
            || {
                copies.iter().flatten().any(|c| c.matched < 8)
                    || (!fallback.0.is_empty() && fallback.1 < 8)
            },
            |h| h.matched < 8,
        );
        // A confident long winner needs no neural probe even when another
        // source offers a short suffix. Gating can only remove its competitor.
        let long_winner = wide_greedy
            && native_sam::Race::confident_copy(&copies)
                .is_some_and(|(i, _)| copies[i].as_ref().unwrap().matched >= 8);
        let head = if short && can_probe && !long_winner {
            self.run_mtp_root(token as i32, &mut rtoks[..support], &mut rprobs[..support])?;
            ran_mtp_root = true;
            Some((rtoks[0] as u32, rprobs[0]))
        } else {
            None
        };
        native_sam::Race::gate(&mut copies, head);
        let mut tiny_copy = false;
        if let Some(h) = hint {
            match native_sam::agreement(h.matched, h.tokens(1)[0], head) {
                native_sam::Agreement::Reject => hint = None,
                native_sam::Agreement::Tiny => tiny_copy = true,
                native_sam::Agreement::Normal => {}
            }
        }
        if let Some(&first) = fallback.0.first() {
            match native_sam::agreement(fallback.1, first as u32, head) {
                native_sam::Agreement::Reject => fallback.0.clear(),
                native_sam::Agreement::Normal if cold_tiny => fallback.0.clear(),
                native_sam::Agreement::Tiny => tiny_copy = true,
                native_sam::Agreement::Normal => {}
            }
        }
        let wide_copy = if wide_greedy {
            native_sam::Race::confident_copy(&copies)
        } else {
            None
        };
        let selected = if hint.is_some() {
            None
        } else {
            wide_copy.or_else(|| native_sam::Race::select(&copies, &self.spec_cost, mtp_best))
        };
        let hit = self.lookup.hit_ewma;
        let (pl_drafts, pl_chosen) = if let Some(h) = hint {
            let limit = match h.matched {
                _ if tiny_copy => PL_MAX_DEPTH,
                0..=7 => 4,
                8..=11 => 8,
                12..=15 => 12,
                _ => 24,
            };
            let ids = h.tokens(copy_cap.min(limit));
            (ids.iter().map(|&t| t as i32).collect(), Some(ids.len()))
        } else if let Some((source, k)) = selected {
            let copy = copies[source].as_ref().unwrap();
            tiny_copy = copy.tiny;
            let draft = copy.tokens[..k].iter().map(|&t| t as i32).collect();
            (draft, Some(k))
        } else if copies.iter().any(Option::is_some) {
            (Vec::new(), None)
        } else {
            let draft = fallback.0;
            let k = self.spec_cost.best_pl(draft.len(), hit);
            (draft, k)
        };

        let mut vtoks = [0i32; qwen4exp::mtp_graph::MAX_VERIFY];
        let mut parents = [-1i32; qwen4exp::mtp_graph::MAX_VERIFY];
        let mut cum_ps = [0.0f32; qwen4exp::mtp_graph::MAX_VERIFY];
        vtoks[0] = token as i32;
        parents[0] = -1;
        cum_ps[0] = 1.0;

        let mut n_nodes = 1usize;
        // The backbone has one draw per parent. The optional root sibling
        // carries its own without-replacement law.
        let mut laws = Vec::new();
        let mut root_law = None;
        let mut root_sibling = None;
        let mut used_pl = false;
        let mut used_vtcm = false;
        let mut greedy_bins = [0; 4];
        let mut greedy_len = 0;
        let mut pl_branch_len = 0usize;
        let mut max_tree_depth = 0usize;

        let experiment = mtp_info.and_then(|(_, depth)| {
            let mtp = self.mtp.as_ref()?;
            let mut width = mtp.budget?;
            if cpu_tree {
                width = spec_tree::cpu_width(
                    width,
                    self._experts
                        .as_ref()
                        .is_some_and(|e| e.is_fully_resident()),
                    self.greedy_request && sampler.is_none() && choose.is_none(),
                    pl_chosen,
                    self.spec_cost.marginal_verify_ms(6, 6., false),
                    mtp.calibration.expensive_verify(),
                )?;
            }
            let depth = if cpu_tree {
                depth.min(width - 1)
            } else {
                depth
            };
            Some((width.min(1 + max_draft), depth))
        });
        let mut planned = None;
        if let Some(block) = triple {
            for i in 1..block.len() {
                vtoks[i] = block[i] as i32;
                parents[i] = (i - 1) as i32;
            }
            n_nodes = block.len();
        } else if let Some(ids) = vdraft {
            for (i, &id) in ids.iter().enumerate() {
                vtoks[i + 1] = id as i32;
                parents[i + 1] = i as i32;
            }
            n_nodes += ids.len();
            used_vtcm = true;
        } else if let Some((width, depth)) = experiment {
            let started = std::time::Instant::now();
            if !ran_mtp_root {
                self.run_mtp_root(token as i32, &mut rtoks[..3], &mut rprobs[..3])?;
                ran_mtp_root = true;
            }
            let m = self.mtp.as_mut().unwrap();
            let h = m.h_dim;
            let mut plan = spec_tree::Plan::new(token, choose.is_some() || sampler.is_some());
            if cpu_tree && self.threads >= 12 && m.price_resident_tree {
                plan.price_draft(
                    self.spec_cost.mtp_draft_ms(),
                    self.spec_cost.predict_verify_ms(1) as f32,
                );
            }
            plan.expand(&m.calibration, 0, &rtoks[..3], &rprobs[..3]);
            // Scratch KV cells are distinct even when two siblings share a position.
            // Slot zero is the committed root. At most 3+2+2+2 temporary slots.
            let mut slot = [0usize; model::dflash::TREE_DP_MAX_CAND];
            let mut used = 0;
            for d in 1..depth {
                let beam = plan.beam(d, avail - used);
                let count = beam.len();
                if count == 0 {
                    break;
                }
                let mut inputs = [0; 3];
                let mut cells = [0; 3];
                let mut ancestors = [0; 9];
                let mut outputs = [0; 9];
                let mut scores = [0.; 9];
                for (j, &node) in beam.iter().enumerate() {
                    inputs[j] = plan.token(node) as i32;
                    let mut p = plan.parent(node);
                    let start = slot[p] * h;
                    m.h_batch_in[j * h..][..h].copy_from_slice(&m.h_tree[start..][..h]);
                    for a in (0..d - 1).rev() {
                        ancestors[j * (d - 1) + a] = (pos + slot[p]) as u32;
                        p = plan.parent(p);
                    }
                    used += 1;
                    slot[node] = used;
                    cells[j] = (pos + used) as u32;
                }
                let td = std::time::Instant::now();
                self.ctx
                    .mtp_step_batch_topk(
                        &inputs[..count],
                        &m.h_batch_in,
                        pos,
                        pos + d,
                        &cells[..count],
                        &ancestors,
                        &[(d - 1) as i32; 3][..count],
                        d - 1,
                        active_threads(count, self.threads, self.threads_verify),
                        3,
                        &mut outputs,
                        &mut scores,
                        &mut m.h_batch_out,
                    )
                    .map_err(EngineError)?;
                self.spec_cost
                    .observe_draft(td.elapsed().as_secs_f64() * 1e3);
                for (j, &node) in beam.iter().enumerate() {
                    m.h_tree[slot[node] * h..][..h].copy_from_slice(&m.h_batch_out[j * h..][..h]);
                    plan.expand(&m.calibration, node, &outputs[j * 3..], &scores[j * 3..]);
                }
            }
            for copy in copies.iter().flatten() {
                plan.hint(&copy.tokens, copy.confidence, depth);
            }
            let mut tail = [0; crate::workspace_sam::SAM_QUERY_WINDOW];
            let len = build_workspace_sam_tail(&self.lookup.toks, token, &mut tail);
            if let Some(v) = self
                .lexicon
                .prompt_hint(&self.lookup.toks, &tail[..len], depth)
            {
                plan.hint(&v, 0.55, depth);
            }
            if let Some(scope) = &self.sam_scope {
                if let Some((len, v)) = scope.slot_hint(&self.lexicon, &tail[..len], depth) {
                    plan.hint(
                        &v,
                        self.lookup.race.candidate(1, len, Vec::new()).confidence,
                        depth,
                    );
                }
            }
            let draft_ms = started.elapsed().as_secs_f64() * 1e3;
            let tree = plan
                .pack(width, depth, |n, s| {
                    draft_ms + self.spec_cost.predict_verify_tree_ms(n, s)
                })
                .ok_or_else(|| EngineError("invalid native MTP tree".into()))?;
            n_nodes = tree.tokens().len();
            parents[..n_nodes].copy_from_slice(tree.parents());
            for (dst, &id) in vtoks.iter_mut().zip(tree.tokens()) {
                *dst = id as i32
            }
            planned = Some(plan);
        } else if let Some(pl_n) = pl_chosen {
            used_pl = true;
            pl_branch_len = pl_n;
            for i in 0..pl_n {
                vtoks[1 + i] = pl_drafts[i];
                parents[1 + i] = i as i32;
            }
            n_nodes = 1 + pl_n;
            // Preserve the optional runner-up on an agreeing prompt lookup.
            if ran_mtp_root
                && selected.is_none()
                && hint.is_none()
                && sampler.is_none()
                && hit < 0.80
                && max_nodes >= 4
                && n_nodes < max_nodes
                && rprobs[1] >= MTP_SIBLING_PROB_FLOOR
            {
                let expected = 1.0 + pl_n as f32 * hit.clamp(0.70, 0.98);
                let base_ms = self.spec_cost.predict_verify_ms(n_nodes) as f32;
                if self.spec_cost.marginal_value_gain(
                    expected,
                    base_ms,
                    n_nodes,
                    n_nodes as f32,
                    rprobs[1],
                    true,
                    false,
                ) > 0.0
                {
                    vtoks[n_nodes] = rtoks[1];
                    parents[n_nodes] = 0;
                    n_nodes += 1;
                }
            }
        } else {
            let Some((k_chain, _)) = mtp_best else {
                return Ok(None);
            };
            let h_dim = self.mtp.as_ref().unwrap().h_dim;
            if !ran_mtp_root {
                self.run_mtp_root(token as i32, &mut rtoks[..support], &mut rprobs[..support])?;
                ran_mtp_root = true;
            }

            let (k_chain, split) = if metal_steps {
                metal_mtp_plan(
                    k_chain,
                    mtp_info.unwrap().1,
                    max_nodes,
                    sampler.is_some(),
                    &rprobs,
                )
            } else {
                (k_chain, false)
            };
            let calibrate = metal_steps && sampler.is_none() && choose.is_none();
            let margin = if calibrate {
                match std::env::var("OXE_MTP_EARLY_STOP").as_deref() {
                    Ok("low") => Some([0.6, 1.4]),
                    Ok("on" | "medium") => Some([1.0, 2.2]),
                    Ok("high") => Some([1.4, 2.8]),
                    _ => None,
                }
            } else {
                None
            };
            let mut second_branch = None;

            // Step 1: Build the backbone chain (0..k_chain) using fast cached `slots[0]`
            // `mtp_step_topk` calls, while collecting ZERO-COST runner-up sibling candidates
            // `(tok, parent, cum_p)`. Expert-aware marginal verify cost accounts for both serial
            // `blk.40` draft cost and higher MoE expert overlap on sibling branches.
            let mut alt_cands = [(0i32, 0usize, 0.0f32); 20];
            let mut alt_len = 0usize;
            let mut exp_tokens = 1.0f32;
            let mut exp_ms =
                self.spec_cost.predict_verify_ms(1) as f32 + self.spec_cost.mtp_draft_ms();
            let mut cur_n_eff = 1.0f32;
            let mut cur_tok = token as i32;
            let mut cur_cum_p = 1.0f32;
            let mut prev_node = 0usize;

            for i in 0..k_chain {
                if n_nodes >= max_nodes {
                    break;
                }
                if i > 0 {
                    // Upper-bound check before paying for another serial blk.40 draft call.
                    if cur_cum_p < if calibrate { 0.25 } else { MTP_CUM_PROB_FLOOR } {
                        break;
                    }
                    // If only one verify slot remains and a zero-draft-cost sibling already beats
                    // an optimistic depth extension on marginal tok/ms, skip the serial draft call
                    // and let Step 2 claim the slot with the sibling.
                    if n_nodes + 1 == max_nodes && alt_len > 0 {
                        let best_sib_cp = alt_cands[..alt_len]
                            .iter()
                            .map(|c| c.2)
                            .fold(0.0f32, f32::max);
                        let sib_gain = self.spec_cost.marginal_value_gain(
                            exp_tokens,
                            exp_ms,
                            n_nodes,
                            cur_n_eff,
                            best_sib_cp,
                            true,
                            false,
                        );
                        let depth_gain = self.spec_cost.marginal_value_gain(
                            exp_tokens,
                            exp_ms,
                            n_nodes,
                            cur_n_eff,
                            cur_cum_p * 0.85,
                            false,
                            true,
                        );
                        if sib_gain > depth_gain && sib_gain > 0.0 {
                            break;
                        }
                    }
                }
                let (toks_i, probs_i) = if i == 0 {
                    // A root probe alone can also feed a tree or a prompt copy.
                    if let Some(round) = &mut self.draft_round {
                        round.ran_mtp = true;
                    }
                    (rtoks, rprobs)
                } else if split {
                    // Both children attend to the verified history plus the
                    // root and their own cell. Neither cell is committed.
                    let m = self.mtp.as_mut().unwrap();
                    for dst in m.h_batch_in[..2 * h_dim].chunks_exact_mut(h_dim) {
                        dst.copy_from_slice(&m.h_tree[..h_dim]);
                    }
                    let mut ti = [0; MTP_SPARSE_SUPPORT];
                    let mut pi = [0.; MTP_SPARSE_SUPPORT];
                    let td = std::time::Instant::now();
                    self.ctx
                        .mtp_step_batch_topk(
                            &rtoks[..2],
                            &m.h_batch_in[..2 * h_dim],
                            pos,
                            pos + 1,
                            &[(pos + 1) as u32, (pos + 2) as u32],
                            &[],
                            &[0, 0],
                            0,
                            self.threads,
                            support,
                            &mut ti,
                            &mut pi,
                            &mut m.h_batch_out[..2 * h_dim],
                        )
                        .map_err(EngineError)?;
                    let dt = td.elapsed().as_secs_f64() * 1e3;
                    self.spec_cost.observe_draft(dt);
                    exp_ms += dt as f32;
                    second_branch = Some((ti[support], rprobs[1] * pi[support]));
                    (ti, pi)
                } else {
                    let mut ti = [0i32; MTP_SPARSE_SUPPORT];
                    let mut pi = [0.0f32; MTP_SPARSE_SUPPORT];
                    let td = std::time::Instant::now();
                    let res = {
                        let m = self.mtp.as_mut().unwrap();
                        m.h_in
                            .copy_from_slice(&m.h_tree[(i - 1) * h_dim..i * h_dim]);
                        self.ctx.mtp_step_topk(
                            &[cur_tok],
                            &m.h_in,
                            pos + i,
                            self.threads,
                            support,
                            &mut ti,
                            &mut pi,
                            &mut m.h_tree[i * h_dim..(i + 1) * h_dim],
                        )
                    };
                    let dt = td.elapsed().as_secs_f64() * 1e3;
                    self.spec_cost.observe_draft(dt);
                    exp_ms += dt as f32;
                    res.map_err(EngineError)?;
                    (ti, pi)
                };

                if let Some(rng) = sampler.as_deref_mut() {
                    let Some(q) = draft_law(&toks_i, &probs_i, rng.p.temperature) else {
                        break;
                    };
                    if i > 0 && collision_reach(cur_cum_p, &q) < MTP_CUM_PROB_FLOOR {
                        break;
                    }
                    let mut law = Distribution::default();
                    if law
                        .set_weights(q.iter().map(|&(id, p)| (id as usize, p)))
                        .is_none()
                    {
                        break;
                    }
                    let id = rng.draw_draft(&law);
                    cur_cum_p *= q.iter().find(|p| p.0 == id).unwrap().1 as f32;
                    laws.push((id, law));
                    if i == 0 {
                        root_law = Some(q);
                    }
                    cur_tok = id as i32;
                    vtoks[n_nodes] = cur_tok;
                    parents[n_nodes] = prev_node as i32;
                    prev_node = n_nodes;
                    n_nodes += 1;
                    max_tree_depth = i + 1;
                    continue;
                }
                // The common softmax denominator cancels in the logit gap.
                // Only trim greedy proposals, before adding siblings or nodes.
                if let Some(thresholds) = margin {
                    let gap = probs_i[0].ln() - probs_i[1].ln();
                    if gap.is_nan() || gap < thresholds[usize::from(i > 0)] {
                        break;
                    }
                }
                let (bin, p0_step) = if calibrate {
                    self.spec_cost.metal_hits.estimate(i, probs_i[0])
                } else {
                    (0, probs_i[0])
                };
                let next_cum = cur_cum_p * p0_step;
                let m_depth_ms = self.spec_cost.marginal_verify_ms(n_nodes, cur_n_eff, false);
                let cur_rate = exp_tokens / exp_ms.max(1e-3);
                // First use of a Metal width includes pipeline creation.
                // A single such sample can imply a required probability
                // above one, preventing the estimator from ever updating.
                // Retry strong proposals until the width has warm data.
                let marginal = cur_rate * m_depth_ms;
                let required = if metal_steps && self.spec_cost.chain_obs[n_nodes + 1] < 2 {
                    marginal.min(MTP_PROB_FLOOR)
                } else {
                    marginal
                };
                if calibrate {
                    // Let a cheap second or third row compete on its
                    // estimated survival, including less certain roots.
                    if !p0_step.is_finite()
                        || p0_step < 0.30
                        || next_cum < required.clamp(0.25, 0.35)
                    {
                        break;
                    }
                } else if p0_step < MTP_PROB_FLOOR
                    || next_cum < MTP_CUM_PROB_FLOOR
                    || (i > 0 && next_cum < required)
                {
                    break;
                }
                if let Some(round) = &mut self.draft_round {
                    if !round.offer(toks_i[0] as u32, f64::from(probs_i[0]), k_chain) {
                        break;
                    }
                }
                if calibrate {
                    greedy_bins[i] = bin;
                    greedy_len = i + 1;
                }
                // Record zero-draft-cost sibling candidates that clear the sibling probability floor.
                for r in 1..MTP_TREE_TOPK {
                    let cp_alt = cur_cum_p * probs_i[r];
                    if probs_i[r] >= MTP_SIBLING_PROB_FLOOR
                        && cp_alt >= MTP_SIBLING_PROB_FLOOR
                        && alt_len < alt_cands.len()
                    {
                        alt_cands[alt_len] = (toks_i[r], prev_node, cp_alt);
                        alt_len += 1;
                    }
                }
                let node_idx = n_nodes;
                vtoks[node_idx] = toks_i[0];
                parents[node_idx] = prev_node as i32;
                cum_ps[node_idx] = next_cum;
                exp_tokens += next_cum;
                exp_ms += m_depth_ms;
                cur_n_eff += 1.0;
                n_nodes += 1;
                max_tree_depth = i + 1;
                prev_node = node_idx;
                cur_tok = toks_i[0];
                cur_cum_p = next_cum;
            }

            if n_nodes < max_nodes {
                if let (Some(rng), Some(q)) = (sampler.as_deref_mut(), root_law) {
                    let first = laws[0].0;
                    let mut conditional = Distribution::default();
                    if conditional
                        .set_weights(
                            q.into_iter()
                                .filter(|&(id, _)| id != first)
                                .map(|(id, p)| (id as usize, p)),
                        )
                        .is_some()
                    {
                        let id = rng.draw_draft(&conditional);
                        vtoks[n_nodes] = id as i32;
                        parents[n_nodes] = 0;
                        root_sibling = Some((n_nodes, id, conditional));
                        n_nodes += 1;
                    }
                }
            }

            // Keep stochastic chains fixed. Greedy branches share the MTP
            // backbone through the first mismatch, then compete with runners-up.
            if sampler.is_none() && choose.is_none() && n_nodes < max_nodes {
                let mut offer = |parent, chain: &[u32], p| {
                    if let Some(edge) = proposal_spans::first_disagreement(
                        &vtoks[..n_nodes],
                        &cum_ps,
                        parent,
                        chain,
                        p,
                    ) {
                        if let Some(slot) = alt_cands.get_mut(alt_len) {
                            *slot = edge;
                            alt_len += 1;
                        }
                    }
                };
                for c in copies.iter().flatten() {
                    offer(0, &c.tokens, c.confidence);
                }
                if let Some(sam) = self.lookup.native_sam.as_ref().filter(|s| s.len() == pos) {
                    for depth in [2, 4] {
                        if depth >= n_nodes {
                            break;
                        }
                        let mut query =
                            self.lookup.toks[self.lookup.toks.len().saturating_sub(120)..].to_vec();
                        query.extend(vtoks[..=depth].iter().map(|&v| v as u32));
                        let mut chain = Vec::new();
                        if let Some(l) =
                            sam.try_draft_slice_with_match_len(&query, 4, 1, max_nodes, &mut chain)
                        {
                            let c = self.lookup.race.candidate(0, l, chain);
                            offer(depth, &c.tokens, c.confidence);
                        }
                        if let Some(scope) = &self.sam_scope {
                            for (l, chain) in scope.query_tree_branches(&query, 4, 2, max_nodes) {
                                let c = self.lookup.race.candidate(1, l, chain);
                                offer(depth, &c.tokens, c.confidence);
                            }
                        }
                    }
                }
            }

            // Step 2: Fill remaining verify slots with zero-draft-cost sibling branches whose exact
            // `cum_p` strictly beats the expert-union-discounted sibling marginal verify cost.
            if n_nodes < max_nodes && alt_len > 0 {
                alt_cands[..alt_len]
                    .sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
                for &(tok_c, par_u, cp) in &alt_cands[..alt_len] {
                    if n_nodes >= max_nodes {
                        break;
                    }
                    // Skip duplicates under the same parent.
                    let dup = (1..n_nodes).any(|j| parents[j] == par_u as i32 && vtoks[j] == tok_c);
                    if dup {
                        continue;
                    }
                    let m_sib_ms = self.spec_cost.marginal_verify_ms(n_nodes, cur_n_eff, true);
                    let cur_rate = exp_tokens / exp_ms.max(1e-3);
                    if cp < (cur_rate * m_sib_ms).max(MTP_SIBLING_PROB_FLOOR) {
                        break;
                    }
                    let idx = n_nodes;
                    vtoks[idx] = tok_c;
                    parents[idx] = par_u as i32;
                    cum_ps[idx] = cp;
                    exp_tokens += cp;
                    exp_ms += m_sib_ms;
                    cur_n_eff += self.spec_cost.sibling_alpha() as f32;
                    n_nodes += 1;
                }
            }
            // Only expand the runner-up if its parent won a verify
            // slot. Charge the joint probability against a full new row.
            if let Some((child, joint)) = second_branch {
                if n_nodes < max_nodes
                    && joint
                        >= (exp_tokens / exp_ms.max(1e-3)
                            * self.spec_cost.marginal_verify_ms(n_nodes, cur_n_eff, false))
                        .max(MTP_SIBLING_PROB_FLOOR)
                {
                    if let Some(parent) =
                        (1..n_nodes).find(|&j| parents[j] == 0 && vtoks[j] == rtoks[1])
                    {
                        parents[n_nodes] = parent as i32;
                        vtoks[n_nodes] = child;
                        n_nodes += 1;
                        max_tree_depth = max_tree_depth.max(2);
                    }
                }
            }
        }

        let n = n_nodes;
        let is_tree = (1..n).any(|i| parents[i] != (i as i32) - 1);
        let n_siblings = Qwen4SpecCost::count_tree_siblings(&parents[..n]);
        let n_drafts = n - 1;
        let vslice = &vtoks[..n];
        let n_vocab = self.logits.len();
        let h_dim = self.ctx.h_dim();
        self.spec_hbuf.resize(n * h_dim, 0.0);

        let mut path = [0i32; qwen4exp::mtp_graph::MAX_VERIFY];
        path[0] = 0;
        let path_len;
        let mut argmaxes = Vec::<u32>::with_capacity(n);
        let mut prepared = None;
        let mut pruned = false;

        let v_threads = if n >= 16 && crate::cpu_pools::x1_elite() {
            self.threads_verify
        } else {
            active_threads(n, self.threads, self.threads_verify)
        };
        if let Some(ref exp) = self._experts {
            exp.reset_verify_expert_stats();
        }
        let tv = std::time::Instant::now();
        // A linear Metal copy must use the full target even below the 16-row
        // pruning limit and across `need_all_logits` paths. On CPU native MTP,
        // per-token deterministic pruning keeps warm copy bursts aligned with
        // cold edits and faster than `:strict`. Restore on errors too.
        let fast_active = self.is_fast_mode_active();
        let protect_copy = width == CopyWidth::Metal && used_pl && !is_tree && fast_active;
        let copy_guard = CopyGuard {
            ctx: &mut self.ctx,
            restore: protect_copy.then_some(|ctx: &mut GraphCtx| {
                ctx.set_verify_relax_v2(
                    self.fast_relax_delta,
                    self.fast_gap_lock,
                    &self.strict_tokens,
                );
                ctx.set_moe_prune_v2(
                    self.fast_moe_prune_tau,
                    self.fast_moe_prune_tau_solo,
                    self.fast_moe_min_k,
                    self.fast_moe_edge_first,
                    self.fast_moe_edge_last,
                );
                ctx.set_qsa_topk(self.fast_qsa_top_k);
            }),
        };
        if protect_copy {
            copy_guard.ctx.set_moe_prune_v2(0., 0., 0, 0, 0);
            copy_guard.ctx.set_qsa_topk(0);
            copy_guard
                .ctx
                .set_verify_relax_v2(0., 0., &self.strict_tokens);
        }
        if let Some(draw) = choose.as_deref_mut().filter(|_| rank > 0) {
            let verified = copy_guard.ctx.verify_topk(
                vslice,
                is_tree.then_some(&parents[..n]),
                v_threads,
                rank,
                &mut self.spec_hbuf,
            );
            drop(copy_guard);
            verified.map_err(EngineError)?;
            #[cfg(feature = "flash-npu")]
            if let Some(npu) = &self._npu {
                npu.check_moe_arithmetic().map_err(EngineError)?;
            }
            self.spec_cost
                .observe_verify_tree(n, n_siblings, tv.elapsed().as_secs_f64() * 1e3);
            path_len = walk_candidates(
                &self.ctx,
                vslice,
                &parents[..n],
                &mut self.spec_lbuf,
                n_vocab,
                draw,
                &mut path,
                &mut argmaxes,
            )?;
            self.logits_dirty_row = Some(path[path_len - 1] as usize);
        } else if need_all_logits {
            self.spec_lbuf.resize(n * n_vocab, 0.0);
            let verified = if is_tree {
                copy_guard.ctx.verify_tree(
                    vslice,
                    &parents[..n],
                    v_threads,
                    &mut self.spec_lbuf,
                    &mut self.spec_hbuf,
                )
            } else {
                copy_guard
                    .ctx
                    .verify(vslice, v_threads, &mut self.spec_lbuf, &mut self.spec_hbuf)
            };
            drop(copy_guard);
            verified.map_err(EngineError)?;
            #[cfg(feature = "flash-npu")]
            if let Some(npu) = &self._npu {
                npu.check_moe_arithmetic().map_err(EngineError)?;
            }
            if let Some(mean_unique) = self
                ._experts
                .as_deref()
                .and_then(|e| e.take_verify_expert_stats())
            {
                self.spec_cost.observe_unique_experts_with_drop(
                    n,
                    n,
                    n_siblings,
                    n_siblings,
                    qwen4exp::qwen4_experts::LAYERS,
                    qwen4exp::qwen4_experts::LAYERS,
                    mean_unique,
                );
            }
            self.spec_cost
                .observe_verify_tree(n, n_siblings, tv.elapsed().as_secs_f64() * 1e3);
            let active = self.ctx.active_lanes().clamp(1, n);
            path_len = if sampler.is_some() || choose.is_some() {
                let mut choose = choose;
                let mut draw = |lane: usize, row: &[f32], point: Option<u32>| {
                    if let Some(rng) = sampler.as_deref_mut() {
                        if let Some((id, law)) = laws.get(lane).filter(|_| point.is_some()) {
                            let first = Proposal {
                                token: *id as usize,
                                draft: law,
                            };
                            let decision = match &root_sibling {
                                Some((sibling_lane, id, law))
                                    if lane == 0 && *sibling_lane < active =>
                                {
                                    let second = Proposal {
                                        token: *id as usize,
                                        draft: law,
                                    };
                                    rng.verify_siblings(row, &[first, second])
                                }
                                _ => rng.verify_siblings(row, &[first]),
                            };
                            if let Some(decision) = decision {
                                let chosen = decision.token as u32;
                                rng.accept(chosen);
                                chosen
                            } else {
                                rng.tree_draw(row, None)
                            }
                        } else {
                            rng.tree_draw(row, point)
                        }
                    } else {
                        choose.as_mut().unwrap()(lane, row, point)
                    }
                };
                walk_sampled(
                    vslice,
                    &parents[..n],
                    active,
                    &self.spec_lbuf,
                    n_vocab,
                    &mut draw,
                    &mut path,
                    &mut argmaxes,
                )?
            } else {
                walk_verified_tree_path(
                    vslice,
                    &parents[..n],
                    active,
                    |cur| {
                        crate::sampling::argmax(&self.spec_lbuf[cur * n_vocab..(cur + 1) * n_vocab])
                    },
                    &mut path,
                    &mut argmaxes,
                )
            };
            let last_node = path[path_len - 1] as usize;
            self.logits
                .copy_from_slice(&self.spec_lbuf[last_node * n_vocab..(last_node + 1) * n_vocab]);
            self.logits_dirty_row = None;
        } else {
            #[cfg(feature = "flash-npu")]
            let _npu_lease = {
                let fast_allowed = self.fast_npu_verify.resolve(1, fast_active) > 0;
                self._npu
                    .as_deref()
                    .filter(|npu| {
                        let min_t = npu.verify_hmx_min_tokens();
                        fast_allowed && min_t > 0 && n >= min_t
                    })
                    .map(|npu| npu.begin_prefill_lease(n))
            };
            let mut am = [0i32; qwen4exp::mtp_graph::MAX_VERIFY];
            // Arm only head witnesses. Hidden and recurrent rows stay complete.
            copy_guard.ctx.arm_verify(&[], protect_copy || !fast_active);
            let adaptive =
                !used_pl && triple.is_none() && !used_vtcm && n <= 16 && self.governor.budget() > 0;
            if adaptive {
                copy_guard.ctx.set_union_budget(self.governor.budget());
            }
            let mut verify = || {
                if is_tree {
                    copy_guard.ctx.verify_tree_argmax(
                        vslice,
                        &parents[..n],
                        v_threads,
                        &mut am[..n],
                        &mut self.spec_hbuf,
                    )
                } else {
                    copy_guard.ctx.verify_argmax(
                        vslice,
                        v_threads,
                        &mut am[..n],
                        &mut self.spec_hbuf,
                    )
                }
            };
            let verified = if wide_greedy && self.lookup.sources.overlap {
                qwen4exp::overlap::during_verify(
                    || {
                        prepared = Some(sources::prepare(&self.lookup, vslice, &parents[..n]));
                    },
                    verify,
                )
            } else {
                verify()
            };
            if adaptive {
                pruned = copy_guard.ctx.set_union_budget(0);
            }
            drop(copy_guard);
            self.ctx.set_verify_survival(&[]);
            verified.map_err(EngineError)?;
            #[cfg(feature = "flash-npu")]
            if let Some(npu) = &self._npu {
                npu.check_moe_arithmetic().map_err(EngineError)?;
            }
            if let Some(mean_unique) = self
                ._experts
                .as_deref()
                .and_then(|e| e.take_verify_expert_stats())
            {
                self.spec_cost.observe_unique_experts_with_drop(
                    n,
                    n,
                    n_siblings,
                    n_siblings,
                    qwen4exp::qwen4_experts::LAYERS,
                    qwen4exp::qwen4_experts::LAYERS,
                    mean_unique,
                );
            }
            let verify_ms = tv.elapsed().as_secs_f64() * 1e3;
            self.spec_cost.observe_verify_tree(n, n_siblings, verify_ms);
            if cpu_tree && planned.is_some() {
                if let Some(m) = &mut self.mtp {
                    m.calibration.observe_verify(n, verify_ms);
                }
            }
            path_len = walk_verified_tree_path_relaxed_v2(
                vslice,
                &parents[..n],
                n,
                |cur| am[cur] as u32,
                if triple.is_some() || used_pl || used_vtcm {
                    0.0
                } else {
                    self.fast_relax_delta
                },
                self.fast_gap_lock,
                &self.strict_tokens,
                &self.token_lock_tiers,
                |cur| self.ctx.verify_max_val(cur),
                |cur| self.ctx.verify_second_val(cur),
                |ln| self.ctx.verify_cand_val(ln),
                #[cfg(test)]
                self.swap_budget
                    .as_mut()
                    .filter(|_| self.fast_relax_delta > 0.),
                &mut path,
                &mut argmaxes,
            );
            let last_node = path[path_len - 1] as usize;
            self.logits_dirty_row = Some(last_node);
        }

        if let Some(start) = trace_start {
            eprintln!(
                "mtp-time {} {}",
                tv.duration_since(start).as_nanos(),
                tv.elapsed().as_nanos()
            );
        }
        let commit_m = path_len;
        let accepted = commit_m - 1;
        self.spec_cost
            .metal_hits
            .observe(&greedy_bins[..greedy_len], &path[..commit_m]);
        if is_tree {
            self.ctx
                .commit_tree(&path[..commit_m])
                .map_err(EngineError)?;
        } else {
            self.ctx.commit(commit_m).map_err(EngineError)?;
        }

        let mut committed_toks = [0i32; qwen4exp::mtp_graph::MAX_VERIFY];
        for r in 0..commit_m {
            let idx = path[r] as usize;
            committed_toks[r] = vtoks[idx];
            self.lookup.push(vtoks[idx] as u32);
        }
        if let Some(prepared) = &prepared {
            let winner = argmaxes[commit_m - 1];
            self.lookup.sources.ready =
                sources::confirmed(prepared, path[commit_m - 1] as usize, winner)
                    .map(|h| (winner, h));
        }
        if trace_start.is_some() {
            eprintln!(
                "mtp-source {:?} {} {} {}",
                hint.map(|h| h.source),
                accepted,
                prepared.is_some(),
                self.lookup.sources.ready.is_some()
            );
        }
        // The generation queue stages the suffix until consume_spec_token.
        self.observe_workspace_sam(&[token]);
        self.lookup
            .race
            .observe(&copies, selected.filter(|_| used_pl), &argmaxes);

        if let Some(start) = drafting {
            self.spec_times.0 += (tv - start).as_secs_f64();
            self.spec_times.1 += tv.elapsed().as_secs_f64();
        }
        if triple.is_none() {
            // A prompt-copy branch can share the root with a neural sibling.
            let copied = pl_branch_len.min(n_drafts);
            let hits = if commit_m > 1 && path[1] == 1 {
                accepted.min(copied)
            } else {
                0
            };
            crate::telemetry::sam(copied as u64, hits as u64);
            if ran_mtp_root {
                crate::telemetry::mtp((n_drafts - copied) as u64, (accepted - hits) as u64);
            }
        }
        self.spec_drafted += n_drafts as u64;
        self.spec_accepted += accepted as u64;
        if pruned {
            self.governor.commit(commit_m);
        }
        self.spec_win.record_commit(commit_m, &path);
        self.spec_win.full_rows = need_all_logits && rank == 0;

        if used_pl && !tiny_copy {
            let pl_acc = if commit_m > 1 && path[1] == 1 {
                accepted.min(pl_branch_len)
            } else {
                0
            };
            self.lookup.observe(pl_branch_len, pl_acc);
        }
        if let Some(m) = &mut self.mtp {
            if m.trace_tree && planned.is_none() {
                eprintln!("mtp-tree {n} {commit_m} [-1, -1, -1, -1, -1]");
            }
            if ran_mtp_root {
                if let Some(plan) = planned {
                    let curve = plan.observe(&mut m.calibration, &argmaxes);
                    if m.trace_tree {
                        eprintln!("mtp-tree {n} {commit_m} {curve:?}");
                    }
                } else if !used_pl {
                    m.observe(max_tree_depth.max(accepted), accepted);
                }
            }
            m.commit_path(
                pos,
                &committed_toks[..commit_m],
                &path[..commit_m],
                &self.spec_hbuf,
                ran_mtp_root,
            );

            if m.pending_catchup
                .as_ref()
                .is_some_and(|(_, ids, _)| ids.len() >= MTP_CATCHUP_CHUNK)
            {
                self.flush_mtp_catchup()?;
                self.ctx.release_prefill_scratch();
            }
        }

        let extra: Vec<u32> = committed_toks[1..commit_m]
            .iter()
            .map(|&d| d as u32)
            .collect();
        Ok(Some((extra, commit_m, argmaxes)))
    }
}

impl Qwen4Engine {
    fn configure_request_controls(&mut self, mode: FastMode) {
        // A strict prefill may install a fresh extent. Preserve it only
        // across strict controls, never across an approximate target.
        if self.spec_cost.is_fast || mode.is_fast() {
            self.end_extent_request();
        }
        self.fast_npu_verify.set_mode(mode);
        match mode {
            FastMode::Strict => {
                self.configure_fast_mode_v2(0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0);
            }
            FastMode::NearLossless(cfg) => {
                let xplus = sched::calibrated_x_plus();
                let min_k = if cfg.moe_min_k > 0 {
                    cfg.moe_min_k
                } else if cfg.turbo {
                    5
                } else {
                    6
                };
                // Qwen4 already adapts a 32K hot prefix. Cutting it a second
                // time lost useful code proposals and increased verification.
                let draft_cap = if cfg.fast_vocab_cap
                    == crate::engine::FastConfig::default_turbo().fast_vocab_cap
                    && cfg.turbo
                {
                    32_768
                } else {
                    cfg.fast_vocab_cap
                };
                // The singleton pass depends on siblings in the verify tree.
                // MTP widths vary with timing and copy history. Keep per-token
                // pruning, so changing the tree cannot change this router mask.
                let native_elite = self.dflash2.is_none()
                    && self.npu_active()
                    && self.threads == 8
                    && crate::cpu_pools::x1_elite();
                let dflash2_elite =
                    self.dflash2.is_some() && self.npu_active() && crate::cpu_pools::x1_elite();
                let defaults = if cfg.turbo {
                    crate::engine::FastConfig::default_turbo()
                } else {
                    crate::engine::FastConfig::default_near_lossless()
                };
                let tau_solo =
                    if dflash2_elite && cfg.moe_prune_tau_solo != defaults.moe_prune_tau_solo {
                        cfg.moe_prune_tau_solo
                    } else if dflash2_elite && cfg.turbo {
                        0.075
                    } else if xplus {
                        cfg.moe_prune_tau_solo
                            .min(if cfg.turbo { 0.055 } else { 0.045 })
                    } else if native_elite
                        || self
                            ._experts
                            .as_ref()
                            .is_some_and(|e| e.is_fully_resident())
                    {
                        0.
                    } else {
                        cfg.moe_prune_tau_solo
                    };
                let draft_cap = if dflash2_elite { 0 } else { draft_cap };
                // On 8-worker X Elite native MTP, keep `relax_delta = 0.0` (preserving
                // instant exact-threshold `linear` LM-head early rejection across 248K
                // vocab rows and 100% deterministic fresh-process outputs) and separate
                // per-token deterministic MoE pruning (`moe_tau_solo = 0.0`) cleanly:
                // - `:fast` uses `tau = 0.055, min_k = 6, edge = 4/4` (`0.000000` KL on
                //   shadow-strict while trimming weak tail experts across 32 middle layers).
                // - `:turbo` uses `tau = 0.145, min_k = 4, edge = 2/3` (cutting ~40% of
                //   middle-layer MoE expert reads while preserving 2 leading + 3 trailing
                //   layers for clean `blk.40` hidden states and JSON/Code contracts).
                let (tau, min_k, edge_first, edge_last, delta, gap_lock) = if native_elite {
                    let base_lock = qwen4_gap_lock(
                        cfg,
                        std::env::var("OXE_QWEN4_TURBO_GAP_LOCK").ok().as_deref(),
                    );
                    if cfg.turbo {
                        (0.145f32, min_k.max(4), 2usize, 3usize, 0.0f32, base_lock)
                    } else {
                        (0.055f32, min_k.max(6), 4usize, 4usize, 0.0f32, base_lock)
                    }
                } else if dflash2_elite {
                    // Preserve high DFlash2 acceptance on X Elite (v0.7.0-calibrated profile):
                    // excessive pruning (`min_k=4, tau=0.10`) drifts target logits away from
                    // the unpruned DFlash2 drafter and halves prose/code throughput.
                    let base_lock = qwen4_gap_lock(
                        cfg,
                        std::env::var("OXE_QWEN4_TURBO_GAP_LOCK").ok().as_deref(),
                    );
                    if cfg.turbo {
                        (
                            if cfg.moe_prune_tau == defaults.moe_prune_tau {
                                0.05
                            } else {
                                cfg.moe_prune_tau
                            },
                            if cfg.moe_min_k == defaults.moe_min_k {
                                5
                            } else {
                                min_k
                            },
                            2,
                            1,
                            if cfg.relax_delta == defaults.relax_delta {
                                1.40
                            } else {
                                cfg.relax_delta
                            },
                            base_lock,
                        )
                    } else {
                        (
                            cfg.moe_prune_tau,
                            if cfg.moe_min_k == defaults.moe_min_k {
                                min_k.max(6)
                            } else {
                                min_k
                            },
                            cfg.moe_edge_first,
                            cfg.moe_edge_last,
                            if cfg.relax_delta == defaults.relax_delta {
                                1.05
                            } else {
                                cfg.relax_delta
                            },
                            base_lock,
                        )
                    }
                } else if xplus {
                    let min_k = if cfg.turbo
                        && cfg.moe_min_k == crate::engine::FastConfig::default_turbo().moe_min_k
                    {
                        5
                    } else {
                        min_k
                    };
                    let tau = cfg.moe_prune_tau.min(if cfg.turbo { 0.040 } else { 0.030 });
                    let delta = if !cfg.turbo && self.narrow_dflash() {
                        0.
                    } else if !cfg.turbo && cfg.relax_delta > 0. {
                        cfg.relax_delta.max(0.90)
                    } else if cfg.turbo {
                        cfg.relax_delta.min(1.45)
                    } else {
                        cfg.relax_delta
                    };
                    (
                        tau,
                        min_k,
                        cfg.moe_edge_first,
                        cfg.moe_edge_last,
                        delta,
                        qwen4_gap_lock(
                            cfg,
                            std::env::var("OXE_QWEN4_TURBO_GAP_LOCK").ok().as_deref(),
                        ),
                    )
                } else {
                    // Preserve early rejection in the fused head for device MTP.
                    let delta = if (self.dflash2.is_none() && self.npu_active())
                        || (!cfg.turbo && self.narrow_dflash())
                    {
                        0.
                    } else if !cfg.turbo && sched::is_snapdragon() && cfg.relax_delta > 0. {
                        // Offset MoE k=6 pruning logit drift on Snapdragon :fast while
                        // preserving all two-sided HARD/TIGHT syntax and control locks.
                        cfg.relax_delta.max(1.05)
                    } else {
                        cfg.relax_delta
                    };
                    (
                        cfg.moe_prune_tau,
                        min_k,
                        cfg.moe_edge_first,
                        cfg.moe_edge_last,
                        delta,
                        qwen4_gap_lock(
                            cfg,
                            std::env::var("OXE_QWEN4_TURBO_GAP_LOCK").ok().as_deref(),
                        ),
                    )
                };
                self.configure_fast_mode_v2(
                    delta,
                    gap_lock,
                    tau,
                    tau_solo,
                    min_k,
                    edge_first,
                    edge_last,
                    cfg.qsa_top_k,
                    draft_cap,
                );
            }
        }
        // Reset the selected mode after configure_fast_mode_v2 switches it.
        self.spec_cost.mean_acc = None;
    }

    fn release_accelerators_inner(&mut self, materialize: bool) -> Result<()> {
        let logits = if materialize {
            let res = self.materialize_logits();
            if let Err(err) = &res {
                eprintln!("qwen4: could not copy logits before accelerator release: {err}");
            }
            res
        } else {
            Ok(())
        };
        #[cfg(feature = "flash-npu")]
        {
            // Tear down in strict reverse dependency order so Hexagon FastRPC CDSP PDs close
            // cleanly on SIGTERM before process exit:
            // 1. Detach all NPU and routed-expert callbacks from `self.ctx`.
            // SAFETY: setting callback function pointers to None / null is always safe.
            unsafe {
                self.ctx.set_npu_mm_fn(None, std::ptr::null_mut(), 0);
                self.ctx.set_npu_hc_mix_fn(None, std::ptr::null_mut());
                self.ctx.set_npu_hc_chain_fn(None, std::ptr::null_mut());
                self.ctx.set_npu_shexp_chain_fn(None, std::ptr::null_mut());
                self.ctx.set_npu_direct_act_fn(None, std::ptr::null_mut());
            }
        }
        // SAFETY: worker is exclusive and all graph calls have returned.
        unsafe {
            self.ctx.set_expert_fn(None, std::ptr::null_mut());
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        release_metal_scratch();
        #[cfg(feature = "flash-npu")]
        crate::routing::w4a8_coverage(None);
        // 2. Stop prewarm thread and drop `_experts` BEFORE `_npu` (hot experts hold rpcmem).
        self.expert_monitor.store(None);
        if let Some(mut exp) = self._experts.take() {
            exp.stop_prewarm();
            // SAFETY: clearing verify drop handles and NPU raw pointer before dropping.
            unsafe {
                exp.set_verify_drop_handles(
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                );
                #[cfg(feature = "flash-npu")]
                exp.set_npu(std::ptr::null());
            }
            drop(exp);
        }
        // 3. Drop `_npu` so all Hexagon FastRPC CDSP sessions close cleanly.
        #[cfg(feature = "flash-npu")]
        if let Some(npu) = self._npu.take() {
            drop(npu);
            eprintln!("qwen4-npu: released Hexagon FastRPC CDSP sessions");
        }
        // SIGTERM exits without running destructors. Save only after all
        // accelerators have been released, with exclusive worker access.
        self._model.save_ple_cache();
        logits
    }
}

impl Engine for Qwen4Engine {
    fn hardware_probe(&self) -> Option<crate::engine::HardwareProbe> {
        Some(expert_probe(self.expert_monitor.clone()))
    }

    fn swap_draft_round(&mut self, round: &mut Option<Box<crate::series::Round>>) {
        std::mem::swap(&mut self.draft_round, round);
    }
    type Snapshot = Qwen4Snapshot;
    fn n_ctx(&self) -> usize {
        self.context
    }
    fn n_vocab(&self) -> usize {
        self.logits.len()
    }
    fn n_past(&self) -> usize {
        self.ctx.pos()
    }
    fn auto_horizon_eligible(&self, short_edit: bool) -> bool {
        short_edit
            && self.threads == 8
            && self.dflash2.as_ref().is_some_and(|df| {
                df.max_depth == 7 && df.tree_enabled && df.sam_enabled && df.conf_thresh == 0.
            })
            && self
                ._experts
                .as_ref()
                .is_some_and(|e| e.is_fully_resident())
    }
    fn set_auto_horizon(&mut self, enabled: bool) {
        if let Some(df) = &mut self.dflash2 {
            self.auto_horizon = enabled;
            df.episodic.set_enabled(enabled);
            if !enabled {
                self.repair = None;
            }
        }
    }
    fn consume_spec_token(&mut self, token: u32) {
        self.observe_workspace_sam(&[token]);
    }
    fn set_strict_greedy(&mut self, enabled: bool) {
        self.set_greedy_request(enabled, FastMode::Strict);
    }
    fn greedy_controls(
        &self,
        tok: &tokenizer::Tokenizer,
        prompt: &[u32],
        requested: FastMode,
    ) -> FastMode {
        if requested.is_fast() && self.use_metal_steps() {
            let tail = tok.decode(&prompt[prompt.len().saturating_sub(1024)..], false);
            if rust_requires_exact_decode(&tail)
                || (self.mtp.is_some() && pending_tool_arguments(&tail))
            {
                return FastMode::Strict;
            }
        }
        requested
    }
    fn set_greedy_request(&mut self, greedy: bool, mode: FastMode) {
        self.greedy_request = greedy;
        let enabled = greedy && !mode.is_fast();
        self._model.report_ple_cache();
        self.strict_greedy = enabled;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        self.ctx.set_metal_strict_greedy(enabled);
    }
    fn set_distill_mode(&mut self, mode: FastMode) {
        if let Some(d) = &mut self.vdraft {
            d.mode(mode.is_fast());
            if let Some(m) = self.mtp.as_ref().filter(|m| m.synced) {
                d.prime(self.ctx.pos(), &m.pending_h);
            }
        }
    }
    fn prepare_fast_experts(&mut self, mode: FastMode) -> Result<bool> {
        self.fast_w4a8 = mode.is_fast() && self.w4a8_available();
        if !sidecar_decode_mode(mode) {
            return Ok(self.fast_w4a8);
        }
        let Some(exp) = &self._experts else {
            qwen4exp::stq::check_mapped_fallback(&self.expert_path).map_err(EngineError)?;
            return Ok(self.fast_w4a8);
        };
        if !exp.oxq2h_configured() {
            return Ok(self.fast_w4a8);
        }
        exp.activate_oxq2h().map_err(EngineError)?;
        Ok(true)
    }
    fn prepare_decode(&self, mode: FastMode) -> Result<()> {
        if let Some(exp) = &self._experts {
            exp.prepare_stq(sidecar_decode_mode(mode))
                .map_err(EngineError)?;
        } else if sidecar_decode_mode(mode) {
            qwen4exp::stq::check_mapped_fallback(&self.expert_path).map_err(EngineError)?;
        }
        Ok(())
    }
    fn select_decode_mode(&mut self, request: FastMode, copy: bool) -> Result<()> {
        let xplus_keep_fast_copy = sched::calibrated_x_plus() && request.is_fast();
        let controls = if copy && !xplus_keep_fast_copy {
            FastMode::Strict
        } else {
            request
        };
        if self.prepare_fast_experts(request)?
            && sidecar_decode_mode(request)
            && self._experts.as_ref().is_some_and(|e| e.oxq2h_configured())
        {
            // Keep the validated mapping active across prefill, copy probes
            // and verification. Switching it off discards its resident pages.
            self.configure_request_controls(controls);
            self.governor.configure(controls.is_fast(), 8);
            if let Some(exp) = &self._experts {
                exp.set_stq_decode(sidecar_decode_mode(request));
                exp.set_lowrank_decode(controls.is_fast().then_some(controls.is_turbo()));
            }
        } else {
            self.set_decode_mode(controls);
            // Copy probes temporarily tighten token controls only.
            self.fast_w4a8 = request.is_fast() && self.w4a8_available();
        }
        Ok(())
    }
    fn set_decode_mode(&mut self, mode: FastMode) {
        self.set_fast_mode(mode);
        self.governor.configure(mode.is_fast(), 8);
        if let Some(exp) = &self._experts {
            exp.set_stq_decode(sidecar_decode_mode(mode));
            exp.set_lowrank_decode(mode.is_fast().then_some(mode.is_turbo()));
        }
    }
    fn set_fast_mode(&mut self, mode: FastMode) {
        self.fast_w4a8 = mode.is_fast() && self.w4a8_available();
        self.governor.configure(false, 8);
        if let Some(exp) = &self._experts {
            exp.set_stq_decode(false);
            exp.set_lowrank_decode(None);
        }
        self.configure_request_controls(mode);
    }
    fn set_strict_tokens(&mut self, ids: &[u32]) {
        self.configure_strict_tokens(ids);
    }
    fn set_token_lock_tiers(&mut self, tiers: &[u8]) {
        self.configure_token_lock_tiers(tiers);
    }
    fn hibernate(&mut self) -> bool {
        if self.sleeping {
            return true;
        }
        if self._experts.is_none() || self.state_id.is_none() {
            return false;
        }
        // Hibernation is optional and requires a reusable logits snapshot.
        if let Err(err) = self.materialize_logits() {
            eprintln!("qwen4: skipping hibernation, could not copy logits: {err}");
            return false;
        }
        if self.release_accelerators_inner(false).is_err() {
            return false;
        }
        self.ctx.release_prefill_scratch();
        self._model.release_weight_pages();
        if let Some(draft) = &self.dflash2 {
            draft.model.release_weight_pages();
        }
        // SAFETY: exclusive worker, accelerators detached, no graph work until admission.
        unsafe { self._model.discard_dense() };
        self.sleeping = true;
        true
    }
    fn resume_request(&mut self, prompt: usize, predict: i64) {
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) || sched::calibrated_x_plus() {
            self.verify_end = greedy_verify_end(self.context, prompt, predict);
        }
    }
    fn admit_request(&mut self, prompt: usize, predict: i64) -> Result<()> {
        self.resume_request(prompt, predict);
        if !self.sleeping {
            return Ok(());
        }
        let wake = std::time::Instant::now();
        #[cfg(feature = "flash-npu")]
        let verify_hmx_allowed = self.fast_npu_verify.resolve(1, self.is_fast_mode_active()) > 0;
        let expert_path = self.expert_path.clone();
        let path = &expert_path;
        let weights = gguf::qwen4::Weights::open(path).map_err(EngineError)?;
        let mut suffix = String::new();
        for shard in &weights.files {
            let m = shard
                .file()
                .metadata()
                .map_err(|e| EngineError(e.to_string()))?;
            use std::fmt::Write as _;
            write!(
                suffix,
                " shard={}:{}:{}:{}.{}",
                m.dev(),
                m.ino(),
                m.len(),
                m.ctime(),
                m.ctime_nsec()
            )
            .unwrap();
        }
        if weights.files.len() != self._model.maps.len()
            || !self.state_id.as_ref().unwrap().ends_with(&suffix)
        {
            return Err(EngineError(
                "Qwen4 weights changed during hibernation".into(),
            ));
        }
        let result = (|| -> Result<f64> {
            let dense_start = std::time::Instant::now();
            self._model.restore_dense(&weights).map_err(EngineError)?;
            let dense_ms = dense_start.elapsed().as_secs_f64() * 1000.;
            #[cfg(feature = "flash-npu")]
            let npu = if let Some((mode, mtp, ..)) = &self.npu_profile {
                let n = qwen4exp::npu_prefill::Qwen4NpuPrefill::open_for_cpus(
                    &weights,
                    mode,
                    qwen4exp::npu_prefill::DEFAULT_MIN_TOKENS,
                    *mtp,
                    self.ctx.executor_cpus(),
                )
                .map_err(EngineError)?;
                Some(n)
            } else {
                None
            };
            let experts = Some(
                Self::open_experts(
                    &mut self.ctx,
                    &weights,
                    path,
                    self.mtp.as_ref().map(|_| self.context),
                    None,
                    #[cfg(feature = "flash-npu")]
                    npu.as_deref(),
                )
                .map_err(EngineError)?,
            );
            // Routed arithmetic is finalized by expert admission. Check
            // before publishing either object, while experts drop first.
            #[cfg(feature = "flash-npu")]
            if let (Some(n), Some((_, _, qsa, moe, dense))) = (&npu, &self.npu_profile) {
                if (
                    n.qsa_attn_identity(),
                    admitted_w4a8(experts.as_deref()),
                    n.w8a8_identity(),
                ) != (*qsa, *moe, *dense)
                {
                    return Err(EngineError("Qwen4 accelerator profile changed".into()));
                }
            }
            self._experts = experts;
            #[cfg(feature = "flash-npu")]
            {
                self._npu = npu;
                self.fast_w4a8 = self.is_fast_mode_active() && self.w4a8_available();
                if let Some(experts) = &self._experts {
                    experts.set_allow_routed_w4a8(self.fast_w4a8);
                }
                let routed = self.routed_verify_mask();
                Self::attach_npu(&mut self.ctx, &self._npu, verify_hmx_allowed, routed);
                crate::routing::w4a8_coverage(
                    self._experts.as_deref().filter(|e| e.w4a8_mask() != 0),
                );
            }
            if metal_admission(&mut self.ctx, self._experts.as_deref())? != self.admission {
                return Err(EngineError(
                    "Qwen4 resident arithmetic changed during wake".into(),
                ));
            }
            if let Some(df) = &mut self.dflash2 {
                let resident = self._experts.as_ref().is_some_and(|e| {
                    e.is_fully_resident() || (sched::calibrated_x_plus() && e.is_high_resident())
                });
                df.guard.set_resident(resident);
            }
            Ok(dense_ms)
        })();
        let dense_ms = result.inspect_err(|_| {
            let _ = self.release_accelerators();
            // SAFETY: still asleep, no graph users, including after a partial replay.
            unsafe { self._model.discard_dense() };
        })?;
        self.expert_monitor
            .store(self._experts.as_ref().map(|e| e.monitor()));
        self.sleeping = false;
        eprintln!(
            "qwen4: wake_ms={:.2} dense_restore_ms={dense_ms:.2}",
            wake.elapsed().as_secs_f64() * 1000.
        );
        Ok(())
    }
    fn release_accelerators(&mut self) -> Result<()> {
        self.release_accelerators_inner(true)
    }
    fn finish_decode(&mut self) {
        if let Some(d) = &mut self.vdraft {
            d.settle(self.ctx.pos());
            d.reset();
        }
    }
    fn reset(&mut self) {
        self.pending_next_prefill = None;
        if self._model.ple_packed_dirty() {
            self.ctx.release_ple_packed();
        }
        self.hot.truncate(0);
        self.ladder.truncate(0);
        if let Some(d) = &mut self.vdraft {
            d.reset();
        }
        self.repair = None;
        self.extent = None;
        self.ctx.clear();
        self.ctx.release_prefill_scratch();
        self.pending_history = false;
        self.lookup.clear();
        self.spec_win.invalidate();
        self.spec_cost.reset();
        self.logits_dirty_row = None;
        if self.sam_scope.is_some() {
            self.sam_scope_new_turn = true;
        }
        if let Some(m) = &mut self.mtp {
            m.pending_h.fill(0.0);
            m.pending_catchup = None;
            m.cum_accept = MTP_CUM_PRIOR;
            m.calibration = Default::default();
            m.synced = self.ctx.mtp_init().is_ok();
        }
        if let Some(df) = &mut self.dflash2 {
            if std::env::var_os("OXE_DSPARK_LOG").is_some() && df.steps > 0 {
                let es = df.episodic.stats();
                eprintln!(
                    "qwen4-dflash2: steps={} drafted={} accepted={} alpha={:.3} sam_steps={} ep_enabled={} ep_hits={} ep_ovr={} ep_acc={} ep_rej={}",
                    df.steps,
                    self.spec_drafted,
                    self.spec_accepted,
                    self.spec_accepted as f64 / df.steps as f64,
                    df.sam_steps,
                    df.episodic.is_enabled(),
                    es.table_hits + es.proto_hits + es.logit_boost_hits,
                    es.tree_nodes_injected + es.tree_nodes_replaced + es.tree_nodes_boosted,
                    es.episodic_accepted,
                    es.rejections_recorded,
                );
            }
            df.model.reset();
            df.sam.reset();
            df.recycler.reset();
            df.ouroboros.reset();
            df.episodic.clear();
            df.copyro_bandit.reset();
            df.cascade = Cascade::default();
            df.guard.reset();
            df.copy_survivals.reset();
            df.hot_vocab.reset();
        }
    }
    fn decode_sample_compact(
        &mut self,
        token: u32,
        sampler: &mut crate::sampling::Sampler,
    ) -> Result<Option<u32>> {
        let k = sampler.p.top_k;
        if !cfg!(target_os = "macos")
            || !(1..=64).contains(&k)
            || sampler.p.temperature <= 0.
            || sampler.p.adjusts_logits()
            || self.is_fast_mode_active()
            || !self.use_metal_steps()
            || self.dflash2.is_some()
            || self.vdraft.is_some()
            || self.extent.is_some()
            || std::env::var("OXE_METAL_TOPK").as_deref() != Ok("1")
            || self.ctx.pos() == 0
        {
            return Ok(None);
        }
        let rank = (k as u32).next_power_of_two().max(8) as i32;
        self.run_passes(&[token], false, None, rank)?;
        let mut scores = [f32::NEG_INFINITY; 65];
        let mut ids = [0; 64];
        let n = self
            .ctx
            .verify_compact(0, scores.first_chunk_mut().unwrap(), &mut ids);
        if n == 0 {
            self.materialize_logits()?;
            return Ok(Some(sampler.sample(&self.logits)));
        }
        let index = sampler.sample(&scores[..=n]) as usize;
        if index >= n {
            return Err(EngineError("invalid compact sample index".into()));
        }
        Ok(Some(ids[index]))
    }
    fn decode_argmax(&mut self, token: u32) -> Result<u32> {
        // A resident Metal head reads its original packed weights even when
        // the CPU plane repack is unavailable. Draft observers need full rows.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let metal_head = self.strict_greedy && self.use_metal_steps();
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let metal_head = false;
        if self.vdraft.as_ref().is_some_and(|d| d.enabled())
            || !(metal_head || self._model.plane_head_eligible())
        {
            return self.decode(token).map(crate::sampling::argmax);
        }
        let mut winner = 0;
        self.decode_one(token, Some(&mut winner))?;
        if let Some(req) = self.extent.as_mut() {
            req.start();
            req.commit(1, &[0], &[]);
        }
        Ok(winner)
    }
    fn decode(&mut self, token: u32) -> Result<&[f32]> {
        self.decode_one(token, None)?;
        if let Some(d) = self.vdraft.as_mut().filter(|d| d.enabled()) {
            d.stage(token, &self.spec_hbuf, &self.logits);
            d.settle(self.ctx.pos());
        }
        if let Some(req) = self.extent.as_mut() {
            req.start();
            req.commit(1, &[0], &[]);
        }
        Ok(&self.logits)
    }
    fn restricted_logits(&mut self, tokens: &[u32], ids: &[u32]) -> Result<&[f32]> {
        // DFlash observes the unmasked argmax for its own history.
        if self.dflash2.is_none() {
            self.ctx.set_head_rows(&[ids]);
        }
        if tokens.len() != 1 {
            self.repair = None;
            self.extent = None;
        }
        let result = self.prefill_inner(tokens, false, None);
        self.ctx.set_head_rows(&[]);
        result?;
        if let Some(req) = self.extent.as_mut() {
            req.start();
            req.commit(1, &[0], &[]);
        }
        Ok(&self.logits)
    }
    fn constrained_lanes(&self) -> usize {
        if self.mtp.is_some()
            || self.dflash2.is_some()
            || self.extent.is_some()
            || self.repair.is_some()
        {
            0
        } else {
            16
        }
    }
    fn verify_constrained(&mut self, tree: &mut crate::json_ff::DecisionTree) -> Result<()> {
        let _pause = self._experts.as_ref().map(|e| e.pause_prewarm());
        self.spec_win.invalidate();
        self.logits_dirty_row = None;
        let tokens: Vec<_> = tree.tokens.iter().map(|&t| t as i32).collect();
        tree.scores = self
            .ctx
            .verify_legal(
                &tokens,
                &tree.parents,
                active_threads(tokens.len(), self.threads, self.threads_verify),
                &tree.legal,
            )
            .map_err(EngineError)?;
        Ok(())
    }
    fn commit_constrained(&mut self, tree: &crate::json_ff::DecisionTree) -> Result<()> {
        let path: Vec<_> = tree.path.iter().map(|&i| i as i32).collect();
        self.ctx.commit_tree(&path).map_err(EngineError)?;
        let tokens: Vec<_> = tree.path.iter().map(|&i| tree.tokens[i]).collect();
        if !self.pending_history {
            self.lookup.extend(&tokens);
        }
        self.observe_workspace_sam(&tokens);
        Ok(())
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn strict_resident_prompt(&self, rows: usize) -> bool {
        self.ctx.pos() == 0 && self.cold_resident_prompt(rows)
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn resident_checkpoint(&self, rows: usize) -> Option<usize> {
        // Keep only one additional recurrent snapshot. KV and complete
        // index pools before the split are immutable and remain in place.
        (self.admission.resident
            && self.dflash2.is_none()
            && qwen4exp::qwen4_experts::metal_chain_limit() == 24576
            && (8192..=qwen4exp::qwen4_experts::metal_chain_limit()).contains(&rows))
        .then(|| ((rows / 2 + 2048) / 4096) * 4096)
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        if let Some(d) = &mut self.vdraft {
            d.reset();
        }
        self.repair = None;
        self.extent = None;
        self.prefill_inner(tokens, false, None)?;
        Ok(&self.logits)
    }
    fn prefill_quiet(&mut self, tokens: &[u32]) -> Result<()> {
        if let Some(d) = &mut self.vdraft {
            d.reset();
        }
        self.repair = None;
        self.extent = None;
        self.prefill_inner(tokens, true, None)
    }
    fn hint_next_prefill_chunk(&mut self, _current_tokens: &[u32], next_tokens: &[u32]) {
        if self.layer_major
            || !self._model.ple_lookahead_enabled()
            || next_tokens.is_empty()
            || next_tokens.iter().any(|&t| t as usize >= self.n_vocab())
        {
            self.pending_next_prefill = None;
            return;
        }
        let first_pass = graph_passes(
            next_tokens,
            self.npu_active(),
            self.w4a8_available() && !self.fast_w4a8,
        )
        .next()
        .unwrap_or(next_tokens);
        self.pending_next_prefill = Some(first_pass.to_vec());
    }
    fn clear_prefill_lookahead(&mut self) {
        self.pending_next_prefill = None;
        if self._model.ple_packed_dirty() {
            self.ctx.release_ple_packed();
        }
    }
    fn on_idle(&mut self) {
        self.pending_next_prefill = None;
        if self._model.ple_packed_dirty() {
            self.ctx.release_ple_packed();
        }
        if let Err(err) = self.materialize_logits() {
            eprintln!("qwen4: skipping idle eviction, could not copy logits: {err}");
            return;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            // Drain advancement and detach the queue before the pools discard their arenas.
            self.ctx.release_metal_step();
            release_metal_scratch();
        }
        let freed_scratch = self.ctx.release_prefill_scratch();
        self._model.release_cold_mmap_pages();
        if freed_scratch > 0 {
            eprintln!(
                "qwen4: released idle prefill scratch ({:.1} MiB)",
                freed_scratch as f64 / (1024.0 * 1024.0)
            );
        }
        if let Some(exp) = &self._experts {
            exp.release_pages();
            let cpu_gib = exp.cache_bytes.saturating_sub(exp.hot_tier_bytes) as f64
                / (1024.0 * 1024.0 * 1024.0);
            let hot_gib = exp.hot_tier_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            eprintln!(
                "qwen4-r4: released idle CPU expert arena ({cpu_gib:.2} GiB; retained {hot_gib:.2} GiB hot rpcmem)"
            );
        }
    }
    fn sample_verified_tree(
        &mut self,
        token: u32,
        retain_logits: bool,
        sampler: &mut crate::sampling::Sampler,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        // Sparse MTP consumes proposal and rejection uniforms according to
        // the selected tree. With a fixed seed, keep the serial target RNG
        // stream independent of timing and session history. Point proposals
        // use the target CDF for both acceptance and residual sampling.
        if self.dflash2.is_some()
            || self.mtp.is_none()
            || sampler.p.has_fixed_seed()
            || (!spec_tree::LINUX_ARM && self.mtp.as_ref().is_some_and(|m| m.budget.is_some()))
        {
            let rank = if !sampler.p.adjusts_logits() && sampler.p.temperature > 0.0 {
                sampler.p.top_k
            } else {
                0
            };
            return self.decode_ranked_tree(token, retain_logits, rank, &mut |_, row, draft| {
                sampler.tree_draw(row, draft)
            });
        }
        let Some((_, m, out)) = self.run_spec_cycle(None, token, true, None, 0, Some(sampler))?
        else {
            return Ok(None);
        };
        let rows = self.sampled_rows(m, retain_logits);
        Ok(Some((out, rows)))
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
        self.decode_ranked_tree(token, retain_logits, 0, choose)
    }

    fn decode_spec(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        let Some((extra, commit_m, _)) = self.run_spec_cycle(None, token, true, None, 0, None)?
        else {
            return Ok(None);
        };
        let n_vocab = self.logits.len();
        let rows = (0..commit_m)
            .map(|i| {
                let idx = self.spec_win.node_at(i);
                self.spec_lbuf[idx * n_vocab..(idx + 1) * n_vocab].to_vec()
            })
            .collect();
        Ok(Some((extra, rows)))
    }
    fn decode_spec_top1(
        &mut self,
        token: u32,
    ) -> Result<Option<(Vec<u32>, Vec<crate::engine::Top1>)>> {
        let Some((extra, _, winners)) = self.run_spec_cycle(None, token, true, None, 0, None)?
        else {
            return Ok(None);
        };
        let width = self.logits.len();
        let scores = winners
            .into_iter()
            .enumerate()
            .map(|(i, token)| {
                let lane = self.spec_win.node_at(i);
                crate::engine::Top1 {
                    token,
                    score: self.spec_lbuf[lane * width + token as usize],
                }
            })
            .collect();
        Ok(Some((extra, scores)))
    }
    fn plain_final_argmax(&self) -> bool {
        self.dflash2.is_some() && self.extent.is_none()
    }
    fn triple_capable(&self) -> bool {
        self.spec_enabled && self.verify_cap() >= 16 && self.extent.is_none()
    }
    fn linear_capable(&self) -> bool {
        self.spec_enabled && self.verify_cap() >= 3 && self.extent.is_none()
    }
    fn prefer_live_sam(&mut self, anchor: u32, cap: usize) -> bool {
        // Only defer a ToolSam block for a direct, unconditional live bypass.
        // Re-run normal copy selection so all verification and rewind rules apply.
        !self.pending_history
            && self.dflash2.as_mut().is_some_and(|df| {
                df.sam_enabled
                    && live_sam_preempts_tool(
                        &df.sam,
                        self.ctx.pos(),
                        anchor,
                        cap,
                        &mut df.sam_draft_buf,
                    )
            })
    }
    fn linear_draft_limit(&self) -> usize {
        let rows = if self.dflash2.is_some() { 25 } else { 16 };
        self.verify_cap().min(rows).saturating_sub(1)
    }
    fn decode_linear(
        &mut self,
        block: &[u32],
        retain: bool,
    ) -> Result<Option<crate::engine::VerifiedBlock>> {
        if !(2..=25).contains(&block.len())
            || !self.linear_capable()
            || self.context.saturating_sub(self.ctx.pos()) < block.len()
            || block.iter().any(|&t| t as usize >= self.logits.len())
        {
            return Ok(None);
        }
        let block = &block[..block.len().min(1 + self.linear_draft_limit())];
        Ok(self
            .run_spec_cycle(Some(block), block[0], retain, None, 0, None)?
            .map(|(e, m, g)| {
                let width = self.logits.len();
                let rows = if retain {
                    (0..m)
                        .map(|i| self.spec_lbuf[i * width..(i + 1) * width].to_vec())
                        .collect()
                } else {
                    Vec::new()
                };
                crate::engine::VerifiedBlock {
                    extra: e,
                    winners: g,
                    rows,
                }
            }))
    }
    fn decode_spec_argmax(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        let Some((extra, _commit_m, g)) = self.run_spec_cycle(None, token, false, None, 0, None)?
        else {
            return Ok(None);
        };
        Ok(Some((extra, g)))
    }
    fn spec_rewind(&mut self, keep: usize) -> Result<()> {
        let Some((drop_n, keep_idx)) = self.spec_win.plan_rewind(keep) else {
            return Ok(());
        };
        let cur_pos = self.ctx.pos();
        if let Some(m) = &mut self.mtp {
            if !m.trim_deferred(cur_pos, drop_n) {
                self.flush_mtp_catchup()?;
            }
        }
        self.ctx.rewind(keep).map_err(EngineError)?;
        self.repair = None;
        self.extent = None;
        // Save/restore must expose the retained row, including after an
        // earlier save materialized (and cleared) a lazy argmax row.
        if self.spec_win.full_rows {
            let width = self.logits.len();
            self.logits
                .copy_from_slice(&self.spec_lbuf[keep_idx * width..(keep_idx + 1) * width]);
            self.logits_dirty_row = None;
        } else {
            self.logits_dirty_row = Some(keep_idx);
        }
        self.lookup.truncate(self.ctx.pos());
        self.spec_win.complete_rewind(keep);
        if let Some(d) = &mut self.vdraft {
            d.rewind(keep);
        }
        if let Some(df) = &mut self.dflash2 {
            let new_pos = self.ctx.pos();
            df.cascade = Cascade::default();
            df.model.rewind(new_pos);
            df.sam.rewind(new_pos);
            df.episodic.truncate(new_pos);
        }
        if let Some(m) = &mut self.mtp {
            let h_dim = m.h_dim;
            m.pending_h
                .copy_from_slice(&self.spec_hbuf[keep_idx * h_dim..(keep_idx + 1) * h_dim]);
            m.last_toks.truncate(keep);
        }
        Ok(())
    }
    fn spec_max_depth(&self) -> usize {
        if !self.spec_enabled {
            return 0;
        }
        if let Some(df) = &self.dflash2 {
            let hw_max = self.verify_cap().saturating_sub(1);
            return df.verify_depth(hw_max);
        }
        match &self.mtp {
            Some(m) => m.max_depth,
            None => PL_MAX_DEPTH.min(self.verify_cap().saturating_sub(1)),
        }
    }
    fn spec_set_depth(&mut self, depth: usize) {
        let hw_max = self.verify_cap().saturating_sub(1).max(1);
        if let Some(df) = &mut self.dflash2 {
            let cap = df.verify_depth(hw_max);
            df.depth = depth.clamp(1, cap.max(1));
        }
        if let Some(m) = &mut self.mtp {
            m.depth = depth.clamp(1, m.max_depth);
        }
    }
    fn neural_copy_rounds(&self) -> Option<u64> {
        self.dflash2.as_ref().map(|d| d.sam_steps)
    }
    fn adaptive_min_width(&self) -> usize {
        adaptive_min_width(
            self.dflash2.is_some() || self.mtp.is_some(),
            self.vdraft.is_some(),
        )
    }
    fn adaptive_limit(&mut self, limit: usize) {
        self.adaptive_limit = limit;
    }
    fn spec_marginal_ms(&self, depth: usize) -> f64 {
        let c = self.spec_cost.inner();
        // Calibrated expert union includes observed overlap for each width.
        (c.concave_verify_ms(depth + 1, 0) - c.concave_verify_ms(1, 0)).max(0.)
    }
    fn spec_times(&self) -> (f64, f64) {
        self.spec_times
    }
    fn spec_counters(&self) -> (u64, u64) {
        (self.spec_drafted, self.spec_accepted)
    }
    fn set_cancel(&mut self, flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        self.ctx.set_abort(flag);
    }
    fn set_sam_scope(&mut self, scope: Option<crate::workspace_sam::WorkspaceSamScope>) {
        self.tree_budget = Default::default();
        self.lookup.race = Default::default();
        self.lookup.sources.ready = None;
        if scope
            .as_ref()
            .is_some_and(|s| s.key.scope_key == crate::workspace_sam::DEFAULT_SCOPE_KEY)
            || (scope.is_none() && self.sam_scope.is_none())
        {
            self.lookup.sources.reset();
        }
        if let Some(m) = &mut self.mtp {
            m.calibration = Default::default();
        }
        self.sam_scope_new_turn = scope.is_some();
        self.sam_scope = scope;
    }
    fn resident_append(&self, remaining: usize) -> Option<usize> {
        if !self.segmented {
            return None;
        }
        let pos = self.ctx.pos();
        (remaining <= 32768usize.saturating_sub(pos)
            && (pos > 0 || remaining > 16384)
            && remaining >= 24)
            .then(|| segment_rows(remaining))
    }

    fn hot_enabled(&self) -> bool {
        self.hot.enabled()
    }
    fn capture_hot(&mut self) -> Result<()> {
        let bytes = self
            .snapshot_size_hint()
            .saturating_add(size_of::<Qwen4Snapshot>());
        if self.hot.prepare(self.n_past(), bytes) {
            let snap = self.snapshot()?;
            self.hot.put(snap);
        }
        Ok(())
    }
    fn hot_position(&self, prefix: &[u32]) -> usize {
        self.hot.nearest(prefix)
    }
    fn layer_major_chunk(&self, remaining: usize) -> Option<usize> {
        if !self.layer_major
            || remaining <= 2048
            || !self.npu_active()
            || self.w4a8_available()
            || self.profile_graph.is_some()
            || self.dflash2.is_some()
        {
            return None;
        }
        #[cfg(target_os = "linux")]
        let available = crate::cache::meminfo()
            .1
            .and_then(crate::cache::launch_available_memory);
        #[cfg(not(target_os = "linux"))]
        let available = None;
        let pending = self._experts.as_ref()?.pending_arena_bytes() as u64;
        layer_major_rows(
            remaining,
            available.and_then(|free| free.checked_sub(pending)),
        )
    }

    fn turn_ladder_enabled(&self) -> bool {
        self.ladder.budget > 0
            && self.ctx.pos() < 32768
            && self.ladder.budget >= self.snapshot_size_hint() + size_of::<Qwen4Snapshot>()
    }

    fn capture_turn(&mut self) -> Result<()> {
        let pos = self.ctx.pos();
        if !(64..=32768).contains(&pos) {
            return Ok(());
        }
        self.ladder.truncate(pos - 1);
        if self
            .ladder
            .reserve(self.snapshot_size_hint() + size_of::<Qwen4Snapshot>())
        {
            let snap = self.snapshot()?;
            self.ladder.push(snap);
        }
        Ok(())
    }

    fn turn_position(&self, prefix: &[u32]) -> usize {
        self.ladder.nearest(prefix).max(self.hot.nearest(prefix))
    }

    fn restore_turn(&mut self, prefix: &[u32], ordinary: usize) -> Result<()> {
        if let Some(point) = self.hot.take(prefix) {
            self.restore(&point)?;
            self.hot.put(point);
            return Ok(());
        }
        let pos = prefix.len();
        self.ladder.truncate(pos);
        let Some(s) = self.ladder.rungs.pop_back() else {
            return Err(EngineError("missing rung".into()));
        };
        self.ladder.bytes -= s.allocation();
        if s.pos != pos || s.toks != prefix {
            return Err(EngineError("turn prefix changed".into()));
        }
        self.restore(&s)?;
        self.ladder.bytes += s.allocation();
        self.ladder.rungs.push_back(s);
        self.ladder.hits += 1;
        self.ladder.saved += pos.saturating_sub(ordinary) as u64;
        Ok(())
    }

    fn report_stats(&self) {
        #[cfg(feature = "flash-npu")]
        if let Some(npu) = &self._npu {
            if self.profile_graph.is_some()
                || std::env::var("OXE_TRIPLE_AUDIT").as_deref() == Ok("1")
            {
                let (cpu, wait, unpack) = npu.moe_failure_counts();
                eprintln!("qwen4-npu: moe_calls={} moe_cpu_retries={cpu} moe_wait_failures={wait} moe_unpack_failures={unpack}", npu.moe_calls());
            }
        }
        let l = &self.ladder;
        if l.budget > 0 {
            eprintln!("turn_ladder_rungs_stored={} turn_ladder_hits={} turn_ladder_tokens_saved={} turn_ladder_bytes={}",l.stored,l.hits,l.saved,l.bytes);
        }
    }

    fn snapshot(&mut self) -> Result<Self::Snapshot> {
        self.snapshot_into(Vec::new())
    }
    fn compress_snapshot(&self, s: &mut Self::Snapshot) -> Option<(usize, usize)> {
        let f = crate::cache::Frame::pack(&s.rec)?;
        let sizes = f.sizes();
        s.rec = Vec::new();
        s.packed = Some(f);
        Some(sizes)
    }
    fn snapshot_reuse(&mut self, old: Self::Snapshot) -> Result<Self::Snapshot> {
        // Recycle only storage from the evicted point, never its position,
        // token history or draft state.
        self.snapshot_into(old.rec)
    }
    fn restore(&mut self, s: &Self::Snapshot) -> Result<()> {
        self.hot.truncate(s.pos);
        self.ladder.truncate(s.pos);
        if let Some(d) = &mut self.vdraft {
            d.reset();
        }
        let prev_pos = self.ctx.pos();
        let bytes = s
            .packed
            .as_ref()
            .map(crate::cache::Frame::decode)
            .transpose()?;
        self.ctx
            .restore_recurrent(s.pos, bytes.as_deref().unwrap_or(&s.rec))
            .map_err(EngineError)?;
        self.repair = None;
        self.extent = None;
        self.spec_win.invalidate();
        self.logits_dirty_row = None;
        if self.sam_scope.is_some() {
            self.sam_scope_new_turn = true;
        }
        if prev_pos > s.pos.saturating_add(256) || s.pos < 64 {
            self.spec_cost.reset();
        }
        self.pending_history = true;
        if let Some(df) = &mut self.dflash2 {
            if std::env::var_os("OXE_DSPARK_LOG").is_some() && s.pos < 64 && df.steps > 0 {
                let es = df.episodic.stats();
                eprintln!(
                    "qwen4-dflash2: steps={} drafted={} accepted={} alpha={:.3} sam_steps={} ep_enabled={} ep_hits={} ep_ovr={} ep_acc={} ep_rej={}",
                    df.steps,
                    self.spec_drafted,
                    self.spec_accepted,
                    self.spec_accepted as f64 / df.steps as f64,
                    df.sam_steps,
                    df.episodic.is_enabled(),
                    es.table_hits + es.proto_hits + es.logit_boost_hits,
                    es.tree_nodes_injected + es.tree_nodes_replaced + es.tree_nodes_boosted,
                    es.episodic_accepted,
                    es.rejections_recorded,
                );
            }
            df.model.invalidate_kv_keep_pos(s.pos);
            df.recycler.reset();
            df.ouroboros.reset();
            df.episodic.clear();
            df.copyro_bandit.reset();
            df.cascade = Cascade::default();
            df.guard.reset();
            df.copy_survivals.reset();
            df.hot_vocab.reset();
        }
        if let (Some(m), Some((synced, h))) = (&mut self.mtp, &s.mtp) {
            m.pending_catchup = None;
            // A recurrent-only snapshot cannot repair invalidated draft KV.
            m.synced &= *synced;
            if h.len() == m.h_dim {
                m.pending_h.copy_from_slice(h);
            }
        }
        Ok(())
    }
    fn snapshot_size_hint(&self) -> usize {
        let hidden = self.mtp.as_ref().map_or(0, |m| m.pending_h.len());
        self.ctx
            .recurrent_bytes()
            .saturating_add(self.ctx.pos().saturating_add(hidden).saturating_mul(4))
    }
    fn snapshot_bytes(s: &Self::Snapshot) -> usize {
        s.packed
            .as_ref()
            .map_or(s.rec.capacity(), crate::cache::Frame::len)
            + s.toks.capacity() * 4
            + s.mtp.as_ref().map_or(0, |(_, h)| h.len() * 4)
    }
    fn state_id(&self) -> Option<String> {
        self.state_id.clone()
    }
    fn arith_id(&self) -> String {
        self.arith_id.clone()
    }
    fn kv_row_bytes(&self) -> usize {
        self.ctx.kv_row_bytes()
    }
    fn kv_rows_save(&mut self, a: usize, b: usize, w: &mut dyn Write) -> Result<()> {
        self.ctx.kv_rows_save(a, b, w).map_err(state_io_error)
    }
    fn kv_rows_load(&mut self, a: usize, b: usize, r: &mut dyn Read) -> Result<()> {
        self.hot.truncate(0);
        self.ladder.truncate(0);
        self.ctx.kv_rows_load(a, b, r).map_err(state_io_error)
    }
    fn snap_save(&mut self, s: &Self::Snapshot, w: &mut dyn Write) -> Result<()> {
        let bytes = s
            .packed
            .as_ref()
            .map(crate::cache::Frame::decode)
            .transpose()?;
        let rec = bytes.as_deref().unwrap_or(&s.rec);
        if self.mtp.is_some() {
            if s.pos == self.ctx.pos() && self.mtp.as_ref().is_some_and(|m| m.synced) {
                if let Some((true, ref h)) = s.mtp {
                    self.flush_mtp_catchup()?;
                    let mtp_buf = self.ctx.mtp_save_compact(s.pos).map_err(EngineError)?;
                    return write_qwen4_snap(
                        w,
                        s.pos,
                        rec,
                        &s.toks,
                        Qwen4SnapMtp::Compact(&mtp_buf, h),
                    );
                }
            }
            return write_qwen4_snap(w, s.pos, rec, &s.toks, Qwen4SnapMtp::Unsynced);
        }
        write_qwen4_snap(w, s.pos, rec, &s.toks, Qwen4SnapMtp::None)
    }
    fn snap_save_live(&mut self, w: &mut dyn Write) -> Result<()> {
        self.flush_mtp_catchup()?;
        let (pos, rec) = self.ctx.save_recurrent();
        let toks = self.ctx.tokens_u32();
        if let Some(m) = &self.mtp {
            if m.synced {
                let mtp_buf = self.ctx.mtp_save_compact(pos).map_err(EngineError)?;
                return write_qwen4_snap(
                    w,
                    pos,
                    &rec,
                    &toks,
                    Qwen4SnapMtp::Compact(&mtp_buf, &m.pending_h),
                );
            }
            return write_qwen4_snap(w, pos, &rec, &toks, Qwen4SnapMtp::Unsynced);
        }
        write_qwen4_snap(w, pos, &rec, &toks, Qwen4SnapMtp::None)
    }
    fn snap_load(&mut self, r: &mut dyn Read, n_pos: usize) -> Result<()> {
        self.hot.truncate(0);
        self.ladder.truncate(0);
        if let Some(d) = &mut self.vdraft {
            d.reset();
        }
        if n_pos > self.context {
            return Err(EngineError(
                "Qwen4 segmented snapshot exceeds context".into(),
            ));
        }
        let expected_rec = self.ctx.recurrent_bytes();
        let mtp_h_dim = self.mtp.as_ref().map(|m| m.h_dim);
        let expected_mtp = self
            .mtp
            .as_ref()
            .map(|_| self.ctx.mtp_compact_bytes_at(n_pos));
        qwen4exp::qwen4_experts::Qwen4Experts::admit_restore(&[
            expected_rec,
            16 * n_pos,
            expected_mtp.unwrap_or_default(),
            8 * mtp_h_dim.unwrap_or_default(),
        ])
        .map_err(EngineError)?;
        let (rec, toks, mtp_opt) = read_qwen4_snap(
            r,
            n_pos,
            expected_rec,
            self.n_vocab(),
            mtp_h_dim,
            expected_mtp,
        )?;
        let prev_pos = self.ctx.pos();
        let toks_i32: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
        self.ctx
            .restore_segmented_snapshot(&toks_i32, &rec)
            .map_err(EngineError)?;
        self.repair = None;
        self.extent = None;
        self.spec_win.invalidate();
        if prev_pos > n_pos.saturating_add(256) || n_pos < 64 {
            self.spec_cost.reset();
        }
        self.logits_dirty_row = None;
        if self.sam_scope.is_some() {
            self.sam_scope_new_turn = true;
        }
        self.lookup.bind_history(self.sam_scope.as_ref());
        self.pending_history = false;
        self.lookup.rebuild(&toks);
        if let Some(df) = &mut self.dflash2 {
            df.model.invalidate_kv_keep_pos(n_pos);
            df.sam.rebuild_from(&toks);
            df.recycler.reset();
            df.ouroboros.reset();
            df.episodic.clear();
            df.episodic.observe_prefill(0, &toks);
            df.copyro_bandit.reset();
            df.cascade = Cascade::default();
            df.guard.reset();
            df.copy_survivals.reset();
            df.model.observe_tokens(&toks);
            df.hot_vocab.reset();
            df.hot_vocab.observe(&toks);
        }
        if let Some(m) = &mut self.mtp {
            m.pending_catchup = None;
            m.synced = false;
            if let Some((mtp_buf, h)) = mtp_opt {
                if let Err(e) = self.ctx.mtp_load_compact(n_pos, &mtp_buf) {
                    self.ctx.poison_restore();
                    return Err(EngineError(e));
                }
                m.pending_h.copy_from_slice(&h);
                m.synced = true;
            }
        }
        Ok(())
    }
    fn warm_hint(&mut self) -> Option<Vec<u8>> {
        let exp = self._experts.as_ref()?;
        let list = exp.warm_hint_list();
        (!list.is_empty()).then(|| warm_hint_bytes(&list))
    }
    fn apply_warm_hint(&mut self, hint: &[u8]) -> Result<String> {
        let pairs = read_warm_hint_bytes(hint)?;
        let Some(exp) = self._experts.as_ref() else {
            return Ok("qwen4 hot-set restore skipped: expert streamer disabled".into());
        };
        let queued = exp.apply_warm_hint_list(&pairs);
        Ok(format!(
            "qwen4 hot-set restore: {queued} expert reads queued ({} listed)",
            pairs.len()
        ))
    }
    fn state_size_hint(&self) -> usize {
        let base = 8 + 4 * self.ctx.pos() + self.ctx.compact_bytes() + 4 * self.logits.len();
        let mtp_extra = match &self.mtp {
            Some(m) if m.synced => {
                4 + 8 + self.ctx.mtp_compact_bytes_at(self.ctx.pos()) + 4 * m.h_dim
            }
            _ => 0,
        };
        base + mtp_extra
    }
    fn save_state(&mut self, w: &mut dyn Write) -> Result<()> {
        self.materialize_logits()?;
        self.flush_mtp_catchup()?;
        self.ctx.save_compact_to(w).map_err(state_io_error)?;
        write_f32_le(w, &self.logits).map_err(state_io_error)?;
        if let Some(m) = &self.mtp {
            if m.synced {
                let mtp_buf = self
                    .ctx
                    .mtp_save_compact(self.ctx.pos())
                    .map_err(EngineError)?;
                w.write_all(MTP_STATE_MAGIC).map_err(state_io_error)?;
                w.write_all(&(mtp_buf.len() as u64).to_le_bytes())
                    .map_err(state_io_error)?;
                w.write_all(&mtp_buf).map_err(state_io_error)?;
                write_f32_le(w, &m.pending_h).map_err(state_io_error)?;
            }
        }
        Ok(())
    }
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn load_state(&mut self, r: &mut dyn Read, n_pos: usize) -> Result<()> {
        self.hot.truncate(0);
        self.ladder.truncate(0);
        if let Some(d) = &mut self.vdraft {
            d.reset();
        }
        let expected = self
            .ctx
            .compact_bytes_at(n_pos, self.context)
            .ok_or_else(|| EngineError("Qwen4 cache position exceeds context".into()))?;
        let mut size = [0; 8];
        r.read_exact(&mut size).map_err(state_io_error)?;
        if u64::from_le_bytes(size) != expected as u64 {
            return Err(EngineError("Qwen4 cache state length mismatch".into()));
        }
        let mtp_layout = self
            .mtp
            .as_ref()
            .map(|m| (self.ctx.mtp_compact_bytes_at(n_pos), 4 * m.h_dim));
        let (mtp_len, hidden_len) = mtp_layout.unwrap_or_default();
        // Token bytes, parsed IDs, lookup IDs and the graph's token vector.
        qwen4exp::qwen4_experts::Qwen4Experts::admit_restore(&[
            expected,
            16 * n_pos,
            4 * self.logits.len(),
            mtp_len,
            hidden_len,
        ])
        .map_err(EngineError)?;
        let mut token_bytes = vec![0; 4 * n_pos];
        r.read_exact(&mut token_bytes).map_err(state_io_error)?;
        let tokens = token_bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        if tokens.iter().any(|&t| t as usize >= self.n_vocab()) {
            return Err(EngineError("Qwen4 cache has an invalid token ID".into()));
        }
        let mut state = vec![0; expected];
        r.read_exact(&mut state).map_err(state_io_error)?;
        let mut logits = vec![0; 4 * self.logits.len()];
        r.read_exact(&mut logits).map_err(state_io_error)?;
        if logits
            .as_chunks::<4>()
            .0
            .iter()
            .any(|b| f32::from_le_bytes(*b).is_nan())
        {
            return Err(EngineError("NaN in checkpoint logits".into()));
        }
        drop(token_bytes);
        let head = read_checkpoint_head(r, mtp_layout)?;
        let prev_pos = self.ctx.pos();
        self.ctx
            .load_compact(&tokens, &state)
            .map_err(EngineError)?;
        drop(state);
        if let Some(m) = &mut self.mtp {
            m.pending_catchup = None;
            m.synced = false;
            if let Some(head) = head {
                if let Err(e) = self.ctx.mtp_load_compact(n_pos, &head.state) {
                    self.ctx.poison_restore();
                    return Err(EngineError(e));
                }
                for (v, b) in m.pending_h.iter_mut().zip(head.hidden.chunks_exact(4)) {
                    *v = f32::from_le_bytes(b.try_into().unwrap());
                }
                m.synced = true;
            }
        }
        for (value, bytes) in self.logits.iter_mut().zip(logits.chunks_exact(4)) {
            *value = f32::from_le_bytes(bytes.try_into().unwrap());
        }
        self.repair = None;
        self.extent = None;
        self.spec_win.invalidate();
        if prev_pos > n_pos.saturating_add(256) || n_pos < 64 {
            self.spec_cost.reset();
        }
        self.logits_dirty_row = None;
        if self.sam_scope.is_some() {
            self.sam_scope_new_turn = true;
        }
        let u32_toks: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        self.lookup.bind_history(self.sam_scope.as_ref());
        self.pending_history = false;
        self.lookup.rebuild(&u32_toks);
        if let Some(df) = &mut self.dflash2 {
            df.model.invalidate_kv_keep_pos(n_pos);
            df.sam.rebuild_from(&u32_toks);
            df.recycler.reset();
            df.ouroboros.reset();
            df.episodic.clear();
            df.episodic.observe_prefill(0, &u32_toks);
            df.copyro_bandit.reset();
            df.cascade = Cascade::default();
            df.guard.reset();
            df.copy_survivals.reset();
            df.model.observe_tokens(&u32_toks);
            df.hot_vocab.reset();
            df.hot_vocab.observe(&u32_toks);
        }
        Ok(())
    }
}

struct CheckpointHead {
    state: Vec<u8>,
    hidden: Vec<u8>,
}

fn read_checkpoint_head(
    r: &mut dyn Read,
    layout: Option<(usize, usize)>,
) -> Result<Option<CheckpointHead>> {
    let mut magic = [0; 4];
    // Only a clean EOF means an older checkpoint without an MTP suffix.
    if r.read(&mut magic[..1]).map_err(state_io_error)? == 0 {
        return Ok(None);
    }
    r.read_exact(&mut magic[1..]).map_err(state_io_error)?;
    if &magic != MTP_STATE_MAGIC {
        return Err(EngineError("Qwen4 cache trailing magic invalid".into()));
    }
    let (expected, hidden_len) =
        layout.ok_or_else(|| EngineError("unexpected MTP state".into()))?;
    let mut size = [0; 8];
    r.read_exact(&mut size).map_err(state_io_error)?;
    if u64::from_le_bytes(size) != expected as u64 {
        return Err(EngineError("Qwen4 MTP cache length mismatch".into()));
    }
    let mut state = vec![0; expected];
    let mut hidden = vec![0; hidden_len];
    r.read_exact(&mut state).map_err(state_io_error)?;
    r.read_exact(&mut hidden).map_err(state_io_error)?;
    if hidden
        .as_chunks::<4>()
        .0
        .iter()
        .any(|b| !f32::from_le_bytes(*b).is_finite())
    {
        return Err(EngineError("non-finite MTP hidden state".into()));
    }
    if r.read(&mut magic[..1]).map_err(state_io_error)? != 0 {
        return Err(EngineError("trailing Qwen4 checkpoint bytes".into()));
    }
    Ok(Some(CheckpointHead { state, hidden }))
}

#[test]
fn checkpoint_head_rejects_every_partial_suffix() {
    let layout = Some((3, 4));
    let mut data = MTP_STATE_MAGIC.to_vec();
    data.extend_from_slice(&3u64.to_le_bytes());
    data.extend_from_slice(&[1; 7]);
    assert!(read_checkpoint_head(&mut &data[..0], layout)
        .unwrap()
        .is_none());
    for end in 1..data.len() {
        assert!(read_checkpoint_head(&mut &data[..end], layout).is_err());
    }
    assert!(read_checkpoint_head(&mut &data[..], layout)
        .unwrap()
        .is_some());
    data[4] = 4;
    assert!(read_checkpoint_head(&mut &data[..], layout).is_err());
}

fn write_f32_le(w: &mut dyn Write, xs: &[f32]) -> std::io::Result<()> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: `f32` has no padding bytes and target is little-endian.
        let bytes = unsafe {
            std::slice::from_raw_parts(xs.as_ptr() as *const u8, std::mem::size_of_val(xs))
        };
        w.write_all(bytes)
    }
    #[cfg(not(target_endian = "little"))]
    {
        for chunk in xs.chunks(16_384) {
            let bytes: Vec<u8> = chunk.iter().flat_map(|x| x.to_le_bytes()).collect();
            w.write_all(&bytes)?;
        }
        Ok(())
    }
}

enum Qwen4SnapMtp<'a> {
    None,
    Unsynced,
    Compact(&'a [u8], &'a [f32]),
}

fn write_qwen4_snap(
    w: &mut dyn Write,
    pos: usize,
    rec: &[u8],
    toks: &[u32],
    mtp: Qwen4SnapMtp<'_>,
) -> Result<()> {
    if toks.len() != pos {
        return Err(EngineError(format!(
            "Qwen4 segmented snapshot token count mismatch: {} != {pos}",
            toks.len()
        )));
    }
    w.write_all(QWEN4_SNAP_MAGIC).map_err(state_io_error)?;
    w.write_all(&(pos as u64).to_le_bytes())
        .map_err(state_io_error)?;
    w.write_all(&(rec.len() as u64).to_le_bytes())
        .map_err(state_io_error)?;
    w.write_all(rec).map_err(state_io_error)?;
    w.write_all(&(toks.len() as u64).to_le_bytes())
        .map_err(state_io_error)?;
    for &t in toks {
        w.write_all(&t.to_le_bytes()).map_err(state_io_error)?;
    }
    match mtp {
        Qwen4SnapMtp::None => {
            w.write_all(&[QWEN4_SNAP_NO_MTP]).map_err(state_io_error)?;
        }
        Qwen4SnapMtp::Unsynced => {
            w.write_all(&[QWEN4_SNAP_MTP_UNSYNCED])
                .map_err(state_io_error)?;
        }
        Qwen4SnapMtp::Compact(buf, h) => {
            w.write_all(&[QWEN4_SNAP_MTP_COMPACT])
                .map_err(state_io_error)?;
            w.write_all(&(buf.len() as u64).to_le_bytes())
                .map_err(state_io_error)?;
            w.write_all(buf).map_err(state_io_error)?;
            write_f32_le(w, h).map_err(state_io_error)?;
        }
    }
    Ok(())
}

type Qwen4SnapRead = (Vec<u8>, Vec<u32>, Option<(Vec<u8>, Vec<f32>)>);

#[expect(clippy::chunks_exact_to_as_chunks)]
fn read_qwen4_snap(
    r: &mut dyn Read,
    expected_pos: usize,
    expected_rec_len: usize,
    n_vocab: usize,
    mtp_h_dim: Option<usize>,
    expected_mtp_len: Option<usize>,
) -> Result<Qwen4SnapRead> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(state_io_error)?;
    if &magic != QWEN4_SNAP_MAGIC {
        return Err(EngineError("Qwen4 segmented snapshot: bad magic".into()));
    }
    let mut u8b = [0u8; 8];
    r.read_exact(&mut u8b).map_err(state_io_error)?;
    let pos = u64::from_le_bytes(u8b) as usize;
    if pos != expected_pos {
        return Err(EngineError(format!(
            "Qwen4 segmented snapshot position mismatch: got {pos}, expected {expected_pos}"
        )));
    }
    r.read_exact(&mut u8b).map_err(state_io_error)?;
    let rec_len = u64::from_le_bytes(u8b) as usize;
    if rec_len != expected_rec_len {
        return Err(EngineError(format!(
            "Qwen4 segmented snapshot recurrent length mismatch: got {rec_len}, expected {expected_rec_len}"
        )));
    }
    let mut rec = vec![0u8; rec_len];
    r.read_exact(&mut rec).map_err(state_io_error)?;
    r.read_exact(&mut u8b).map_err(state_io_error)?;
    let toks_len = u64::from_le_bytes(u8b) as usize;
    if toks_len != expected_pos {
        return Err(EngineError(format!(
            "Qwen4 segmented snapshot token length mismatch: got {toks_len}, expected {expected_pos}"
        )));
    }
    let mut tok_bytes = vec![0u8; toks_len * 4];
    r.read_exact(&mut tok_bytes).map_err(state_io_error)?;
    let mut toks = Vec::with_capacity(toks_len);
    for c in tok_bytes.chunks_exact(4) {
        let t = u32::from_le_bytes(c.try_into().unwrap());
        if t as usize >= n_vocab {
            return Err(EngineError(format!(
                "Qwen4 segmented snapshot invalid token id {t}"
            )));
        }
        toks.push(t);
    }
    let mut tag = [0u8; 1];
    r.read_exact(&mut tag).map_err(state_io_error)?;
    match tag[0] {
        QWEN4_SNAP_NO_MTP | QWEN4_SNAP_MTP_UNSYNCED => Ok((rec, toks, None)),
        QWEN4_SNAP_MTP_COMPACT => {
            let (Some(h_dim), Some(exp_mtp)) = (mtp_h_dim, expected_mtp_len) else {
                return Err(EngineError(
                    "Qwen4 segmented snapshot carries MTP state for non-MTP engine".into(),
                ));
            };
            r.read_exact(&mut u8b).map_err(state_io_error)?;
            let mlen = u64::from_le_bytes(u8b) as usize;
            if mlen != exp_mtp {
                return Err(EngineError(format!(
                    "Qwen4 segmented snapshot MTP length mismatch: got {mlen}, expected {exp_mtp}"
                )));
            }
            let mut mtp_buf = vec![0u8; mlen];
            r.read_exact(&mut mtp_buf).map_err(state_io_error)?;
            let mut h_bytes = vec![0u8; h_dim * 4];
            r.read_exact(&mut h_bytes).map_err(state_io_error)?;
            let h = h_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            Ok((rec, toks, Some((mtp_buf, h))))
        }
        other => Err(EngineError(format!(
            "Qwen4 segmented snapshot: unknown spec tag {other}"
        ))),
    }
}

fn warm_hint_bytes(pairs: &[(u16, u16)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + pairs.len() * 4);
    out.extend_from_slice(QWEN4_WARM_MAGIC);
    out.extend_from_slice(&(pairs.len() as u32).to_le_bytes());
    for &(l, e) in pairs {
        out.extend_from_slice(&l.to_le_bytes());
        out.extend_from_slice(&e.to_le_bytes());
    }
    out
}

#[expect(clippy::chunks_exact_to_as_chunks)]
fn read_warm_hint_bytes(bytes: &[u8]) -> Result<Vec<(u16, u16)>> {
    if bytes.len() < 8 || &bytes[..4] != QWEN4_WARM_MAGIC {
        return Err(EngineError("Qwen4 warm hint: bad magic or header".into()));
    }
    let count = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let max_pairs = qwen4exp::qwen4_experts::LAYERS * qwen4exp::qwen4_experts::EXPERTS;
    if count > max_pairs || bytes.len() != 8 + count * 4 {
        return Err(EngineError(format!(
            "Qwen4 warm hint: invalid count {count} for {} bytes",
            bytes.len()
        )));
    }
    let mut pairs = Vec::with_capacity(count);
    for c in bytes[8..].chunks_exact(4) {
        let l = u16::from_le_bytes([c[0], c[1]]);
        let e = u16::from_le_bytes([c[2], c[3]]);
        if (l as usize) >= qwen4exp::qwen4_experts::LAYERS
            || (e as usize) >= qwen4exp::qwen4_experts::EXPERTS
        {
            return Err(EngineError(format!(
                "Qwen4 warm hint: out-of-range entry (layer={l}, expert={e})"
            )));
        }
        pairs.push((l, e));
    }
    Ok(pairs)
}

fn state_io_error(error: std::io::Error) -> EngineError {
    EngineError(format!("Qwen4 cache state: {error}"))
}

#[cfg(all(test, target_arch = "aarch64"))]
impl Qwen4Engine {
    pub(crate) fn set_test_horizon(&mut self, enabled: bool) {
        self.horizon = enabled;
        let df = self.dflash2.as_mut().expect("requires DFlash2");
        assert!(df.tree_enabled);
        df.episodic.set_enabled(enabled);
    }
}

#[cfg(all(test, feature = "flash-npu"))]
#[path = "tests_qwen4_strict_gate.rs"]
mod qwen4_strict_gate;

// Native MTP loses repeated spans when a relaxed edge changes the
// structure of a tool call. Protect the continuation before its first value.
fn pending_tool_arguments(text: &str) -> bool {
    let Some((prefix, tail)) = text.rsplit_once(r#""arguments""#) else {
        return false;
    };
    let Some(value) = tail.trim_start().strip_prefix(':') else {
        return false;
    };
    matches!(value.trim(), "" | "{")
        && prefix
            .rsplit_once('{')
            .is_some_and(|(_, fields)| fields.contains(r#""name""#))
}

#[test]
fn exact_tool_controls_require_a_pending_argument_value() {
    assert!(pending_tool_arguments(r#"{"name":"lookup","arguments":"#));
    assert!(pending_tool_arguments(
        r#"{"name": "lookup", "arguments" : { "#
    ));
    assert!(!pending_tool_arguments(
        r#"{"name":"lookup","arguments":{}}"#
    ));
    assert!(!pending_tool_arguments(r#"{"arguments":"#));
    assert!(!pending_tool_arguments(
        r#"{"name":"lookup"} {"arguments":"#
    ));
}

// A hard operator lock cannot protect a checked_add call omitted several
// tokens earlier. Keep the whole greedy continuation on the exact schedule.
fn rust_requires_exact_decode(text: &str) -> bool {
    text.contains("```rust")
        || text.contains("checked_add")
        || text.contains("checked addition")
        || text.lines().any(|line| {
            let line = line
                .trim_start()
                .strip_prefix("pub ")
                .unwrap_or(line.trim_start());
            line.starts_with("fn ")
                && line.contains('(')
                && (line.contains("->") || line.contains('{'))
        })
}

#[test]
fn rust_guard_covers_signatures_and_checked_edits() {
    assert!(rust_requires_exact_decode("pub fn f(x: u32) -> u32 {"));
    assert!(rust_requires_exact_decode(
        "Refactor to use checked addition."
    ));
    assert!(!rust_requires_exact_decode(
        "A boat drifted through the fog."
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dflash_live_history_preempts_tools_without_mtp() {
        let mut sam = model::dflash::SuffixAutomaton::new();
        let span: Vec<_> = (1..=20).collect();
        sam.extend_slice(&span);
        sam.extend_slice(&span[..7]);
        let mut draft = Vec::new();
        assert!(!live_sam_preempts_tool(
            &sam,
            sam.len() - 1,
            8,
            5,
            &mut draft
        ));
        assert!(!live_sam_preempts_tool(&sam, sam.len(), 8, 3, &mut draft));
        assert!(live_sam_preempts_tool(&sam, sam.len(), 8, 5, &mut draft));
        assert_eq!(draft, [9, 10, 11, 12, 13]);
    }

    #[test]
    fn expert_probe_follows_hibernate_and_wake() {
        use std::sync::Arc;
        let slot = ExpertMonitorSlot::default();
        let probe = expert_probe(slot.clone());
        let mut runtime = oxe_control::status::RuntimeTelemetry::default();
        for _ in 0..2 {
            let monitor = Arc::default();
            let previous = Arc::downgrade(&monitor);
            slot.store(Some(monitor));
            probe(&mut runtime);
            assert!(runtime.experts.is_some() && runtime.moe.is_some());
            slot.store(None);
            assert!(previous.upgrade().is_none());
            probe(&mut runtime);
            assert!(runtime.experts.is_none() && runtime.moe.is_none());
        }
    }

    #[test]
    fn qwen4_sidecars_for_fast_and_turbo_decode() {
        use crate::engine::FastConfig;
        assert!(!sidecar_decode_mode(FastMode::Strict));
        assert!(sidecar_decode_mode(FastMode::NearLossless(
            FastConfig::default_near_lossless()
        )));
        assert!(sidecar_decode_mode(FastMode::Turbo(
            FastConfig::default_turbo()
        )));
    }

    #[test]
    #[ignore = "requires an ARM64 Qwen4 checkpoint and OXE_MODEL_QWEN4"]
    fn release_accelerators_after_logits_failure() {
        let path = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let mut engine = Qwen4Engine::open(Path::new(&path), 512, 8, 8).unwrap();
        assert!(engine._experts.is_some());

        // A verifier row outside the current view must fail to materialize.
        engine.logits_dirty_row = Some(usize::MAX);
        assert!(engine.release_accelerators().is_err());
        assert!(engine._experts.is_none());
        #[cfg(feature = "flash-npu")]
        assert!(engine._npu.is_none());
    }

    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires OXE_MODEL_QWEN4 and resident expert budget"]
    fn changed_wake_admission_discards_dense_replay() {
        let path = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let mut engine = Qwen4Engine::open(Path::new(&path), 512, 8, 8).unwrap();
        assert!(engine.hibernate());
        assert!(engine._model.dense_discarded());
        engine.admission.step = true; // inject a namespace mismatch after replay
        assert!(engine.admit_request(16, 16).is_err());
        assert!(engine.sleeping && engine._model.dense_discarded());
        assert!(engine._experts.is_none());
        engine.admission.step = false;
        engine.admit_request(16, 16).unwrap();
        assert!(!engine.sleeping && !engine._model.dense_discarded());
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "requires OXE_MODEL_QWEN4 with native MTP"]
    fn cancelled_native_catchup_invalidates_mtp_and_allows_reset() {
        let path = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let mut engine = Qwen4Engine::open_with_mtp(Path::new(&path), 512, 8, 8, 3, &[]).unwrap();
        let prompt = [42, 43, 44, 45];
        engine.prefill(&prompt).unwrap();
        assert!(engine.mtp.as_ref().unwrap().pending_catchup.is_some());
        engine.set_cancel(Some(std::sync::Arc::new(
            std::sync::atomic::AtomicBool::new(true),
        )));
        let completed = engine.ctx.mtp_stats()[3];
        assert!(engine.flush_mtp_catchup().is_err());
        assert_eq!(engine.ctx.mtp_stats()[3], completed);
        assert!(!engine.mtp.as_ref().unwrap().synced);
        engine.set_cancel(None);
        engine.reset();
        engine.prefill(&prompt).unwrap();
        engine.flush_mtp_catchup().unwrap();
        assert!(engine.mtp.as_ref().unwrap().synced);
    }

    #[test]
    fn horizon_copy_cap_is_local_and_recovers() {
        use model::dflash::LinearCopySource::{LiveSam, Triple, WorkspaceSam};
        let mut h = model::dflash::CopySurvivalEstimator::new();
        for src in [LiveSam, WorkspaceSam, Triple] {
            h.observe(src, 15, 1);
            assert_eq!(horizon_copy_cap(&h, src, 15), 15);
            h.observe(src, 15, 1);
            assert_eq!(horizon_copy_cap(&h, src, 4), 4);
        }
        assert_eq!(horizon_copy_cap(&h, Triple, 15), 15);
        assert_eq!(horizon_copy_cap(&h, LiveSam, 15), 7);
        for _ in 0..5 {
            h.observe(LiveSam, 7, 7);
        }
        assert_eq!(horizon_copy_cap(&h, LiveSam, 15), 15);
        assert_eq!(horizon_copy_cap(&h, WorkspaceSam, 15), 7);
    }

    #[test]
    fn layer_major_cache_identity_preserves_legacy_keys() {
        let legacy = format_qwen4_arith_id(Some("device"), None, false, "qsa-v2", false, "off");
        assert_eq!(legacy.clone() + layer_major_tag(false), legacy);
        assert_ne!(legacy.clone() + layer_major_tag(true), legacy);
    }

    #[test]
    fn layer_major_reserves_os_floor_and_rejects_missing_telemetry() {
        let small = (2560 + 640 + 512) << 20;
        let large = (2560 + 640 + 1024) << 20;
        assert_eq!(layer_major_rows(8192, None), None);
        assert_eq!(layer_major_rows(8192, Some(0)), None);
        assert_eq!(layer_major_rows(2048, Some(u64::MAX)), None);
        assert_eq!(layer_major_rows(2049, Some(small)), Some(2049));
        assert_eq!(layer_major_rows(4112, Some(large)), Some(4096));
        assert_eq!(layer_major_rows(16384, Some(small - 1)), None);
        assert_eq!(layer_major_rows(16384, Some(small)), Some(4096));
        assert_eq!(layer_major_rows(16384, Some(large - 1)), Some(4096));
        assert_eq!(layer_major_rows(16384, Some(large)), Some(8192));
    }

    #[cfg(all(feature = "flash-npu", target_os = "linux", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires native Qwen4 on Hexagon, OXE_MODEL_QWEN4 and OXE_QWEN4_LAYER_MAJOR=1"]
    fn layer_major_device_parity() {
        let path = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let tok = tokenizer::Tokenizer::from_gguf(Path::new(&path)).unwrap();
        let mut engine = Qwen4Engine::open_with_mtp_and_npu(
            Path::new(&path),
            17408,
            6,
            7,
            0,
            &[],
            Some("device"),
        )
        .unwrap();
        assert!(engine.layer_major && engine.npu_active());
        let mut matched = 0;
        let mut max_kl = 0f64;
        for (n, text) in [
            (4096, include_str!("service.rs")),
            (10357, include_str!("generate.rs")),
            (16384, include_str!("cache.rs")),
        ] {
            let mut ids = tok.encode(text, false, false);
            ids.truncate(n);
            assert_eq!(ids.len(), n);
            let mut baseline = Vec::new();
            let mut wins = Vec::new();
            let mut kld = 0.;
            for enabled in [false, true] {
                engine.reset();
                engine.layer_major = enabled;
                let chunk = engine.layer_major_chunk(n).unwrap_or(4096);
                assert_eq!(engine.layer_major_chunk(n).is_some(), enabled);
                let mut calls = ids.chunks(chunk);
                let tail = calls.next_back().unwrap();
                for c in calls {
                    engine.prefill_quiet(c).unwrap();
                }
                let mut row = engine.prefill(tail).unwrap();
                for i in 0..128 {
                    assert!(row.iter().all(|x| x.is_finite()));
                    let winner = crate::sampling::argmax(row);
                    if !enabled {
                        baseline.push(row.to_vec());
                        wins.push(winner);
                    } else {
                        matched += usize::from(wins[i] == winner);
                        let log_z = |r: &[f32]| {
                            let m = r.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                            m + r.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
                        };
                        let a = &baseline[i];
                        let za = log_z(a);
                        let zb = log_z(row);
                        kld += a
                            .iter()
                            .zip(row)
                            .map(|(&x, &y)| {
                                let p = x as f64 - za;
                                p.exp() * (p - (y as f64 - zb))
                            })
                            .sum::<f64>();
                    }
                    // Teacher force identical history so every KL is conditional
                    // on the same prefix, even after a failed greedy comparison.
                    if i < 127 {
                        row = engine.decode(wins[i]).unwrap();
                    }
                }
            }
            assert!(kld.is_finite());
            max_kl = max_kl.max(kld / 128.);
            eprintln!(
                "layer-major gate n={n} mean_kl={:.10} cumulative_matched={matched}",
                kld / 128.
            );
        }
        assert_eq!(matched, 384);
        assert!(max_kl <= 1e-6);
    }

    #[cfg(feature = "flash-npu")]
    #[test]
    fn no_mirrors_use_native_schedule_and_cache_identity() {
        let admitted = admitted_w4a8(None);
        let prompt = [0; 10357];
        let widths: Vec<_> = graph_passes(&prompt, true, admitted)
            .map(<[u32]>::len)
            .collect();
        assert_eq!(widths, [2048, 2048, 2048, 2048, 2048, 117]);
        let id =
            |active| format_qwen4_arith_id(Some("device"), None, false, "qsa-v2", active, "off");
        let prefix = |active| format_qwen4_state_id_prefix(12288, 6, 7, 0, false, active, "off");
        assert!(id(admitted).contains("w4a8_moe=0"));
        assert_eq!(prefix(admitted), prefix(false));
        assert_ne!(prefix(admitted), prefix(true));
        assert_ne!(id(admitted), id(true));
    }

    #[test]
    fn strict_passes_preserve_mixed_server_schedule() {
        let tokens = [0; 2048];
        for n in [512, 1024, 2048] {
            let mut passes = graph_passes(&tokens[..n], true, true);
            assert_eq!(passes.next_back().unwrap().len(), n % 63);
            assert_eq!(passes.len(), n / 63);
            assert!(passes.all(|pass| pass.len() == 63));
        }
        assert_eq!(graph_passes(&tokens, true, false).len(), 1);
    }

    #[test]
    fn qwen4_npu_graph_passes_ignore_ubatch_grouping() {
        // The default folds the final token into the last pass. Also cover
        // the optional isolated T=1 tail and checkpoint before that token.
        for n in [5504, 5503] {
            let tokens = vec![0u32; n];
            assert_eq!(graph_passes(&tokens, false, false).len(), 1);
            for ub in [2048, 4096] {
                for count in [1, crate::generate::CANCEL_UBATCHES, 4] {
                    let passes: Vec<_> = tokens
                        .chunks(ub * count)
                        .flat_map(|call| graph_passes(call, true, false))
                        .map(<[u32]>::len)
                        .collect();
                    assert_eq!(passes, [2048, 2048, n - 4096]);
                }
            }
        }
    }

    #[test]
    fn sampled_copy_reuses_only_live_target_rows() {
        let mut path = [-1; 4];
        let mut draws = Vec::new();
        let len = walk_sampled(
            &[10, 11, 12, 13],
            &[-1, 0, 0, 2],
            3,
            &[0., 1., 2., 3.],
            1,
            &mut |lane, row, point| {
                assert_eq!(row, &[lane as f32]);
                if lane == 0 {
                    assert_eq!(point, Some(11));
                    12 // residual draw matches a sibling
                } else {
                    assert_eq!(lane, 2);
                    assert_eq!(point, None); // lane 3 was dropped
                    13
                }
            },
            &mut path,
            &mut draws,
        )
        .unwrap();
        assert_eq!(&path[..len], &[0, 2]);
        assert_eq!(draws, [12, 13]);
    }

    #[test]
    fn adaptive_copy_only_proposes_widens_and_recovers() {
        use crate::adaptive_drafter::Controller;

        let cost = Qwen4SpecCost::new();
        for (mode, rounds) in [("on", 2), ("auto", 3)] {
            let mut lookup = PromptLookup::new();
            lookup.extend(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4]);
            let mut controller = Controller::new(mode, adaptive_min_width(false, false));
            assert_eq!(controller.cap(1), 1);
            for _ in 0..rounds {
                let width = controller.cap(PL_MAX_DEPTH);
                assert_eq!(width, 4);
                let draft = lookup.propose(5, width);
                assert_eq!(draft, [6, 7, 8, 9]);
                let chosen = cost.best_pl(draft.len(), lookup.hit_ewma).unwrap();
                lookup.observe(chosen, chosen);
                controller.observe(chosen as u64, chosen, PL_MAX_DEPTH);
            }
            assert_eq!(controller.cap(PL_MAX_DEPTH), PL_MAX_DEPTH);
            let wide = lookup.propose(5, controller.cap(PL_MAX_DEPTH));
            assert_eq!(wide, [6, 7, 8, 9, 10, 11, 12]);
            lookup.observe(wide.len(), 1);
            controller.observe(wide.len() as u64, 1, PL_MAX_DEPTH);
            let width = controller.cap(PL_MAX_DEPTH);
            assert_eq!(width, 4);
            assert_eq!(lookup.propose(5, width), [6, 7, 8, 9]);
            assert_eq!(
                (controller.report.escalations, controller.report.throttles),
                (1, 1)
            );
        }
    }

    #[test]
    fn head_agreement_uses_neural_root_probabilities() {
        use native_sam::{agreement, Agreement::*};
        let mut tree = model::dflash::CandidateTree::root_only(1);
        assert_eq!(agreement(3, 7, dflash_head(&tree)), Normal);
        let sibling = tree.push(0, 7, 0.45).unwrap();
        tree.push(sibling, 8, 0.40).unwrap();
        tree.push(0, 9, 0.50).unwrap();
        let head = dflash_head(&tree);
        assert_eq!(head, Some((9, 0.50)));
        for n in 3..=7 {
            assert_eq!(agreement(n, 7, head), Reject);
            assert_eq!(agreement(n, 9, head), if n <= 5 { Tiny } else { Normal });
        }
        assert_eq!(agreement(8, 7, head), Normal);
    }

    #[test]
    fn prompt_lookup_preserves_extended_matches_and_bounds_tiny_copies() {
        let mut lookup = PromptLookup::new();
        lookup.extend(&(1..=32).collect::<Vec<_>>());
        lookup.extend(&[1, 2]);
        assert!(lookup.propose(3, 7).is_empty());
        assert_eq!(lookup.cold_tiny(3, 24).unwrap(), [4, 5, 6, 7, 8, 9, 10]);
        assert_eq!(lookup.cold_tiny(3, 2).unwrap(), [4, 5]);
        lookup.extend(&[3, 4, 5, 6, 7]);
        let (tokens, matched) = lookup.propose_matched(8, 7);
        assert_eq!((tokens[0], matched), (9, 8));
        assert_eq!(
            native_sam::agreement(matched, 9, Some((10, 1.))),
            native_sam::Agreement::Normal
        );
    }

    #[test]
    fn wide_copy_respects_residency_and_verify_rows() {
        assert_eq!(
            CopyWidth::select(true, true, false, false, false),
            CopyWidth::Standard
        );
        let mut lookup = PromptLookup::new();
        lookup.native_sam = Some(model::dflash::SuffixAutomaton::new());
        lookup.extend(&(1..=100).collect::<Vec<_>>());
        lookup.extend(&(1..64).collect::<Vec<_>>());
        assert_eq!(lookup.hit_ewma, 0.);
        assert_eq!(lookup.native_copy(163, 64, 24, None).unwrap().len(), 15);
        for cap in [5, 16, 25, 50] {
            let rows =
                Qwen4Engine::verify_cap_with_graph_slots(Some(cap), DEFAULT_GRAPH_VERIFY_SLOTS);
            let copies = lookup.native_copies(
                lookup.toks.len(),
                64,
                rows - 1,
                None,
                &Default::default(),
                CopyWidth::Metal,
            );
            assert_eq!(
                native_sam::Race::confident_copy(&copies),
                Some((0, cap.min(25) - 1))
            );
        }
    }

    #[test]
    fn native_sam_follows_committed_history() {
        let mut lookup = PromptLookup::new();
        let prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3];
        lookup.extend(&prompt);
        lookup.push(4);
        assert!(lookup.native_copy(14, 5, 4, None).is_none());
        lookup.native_sam = Some(model::dflash::SuffixAutomaton::new());
        lookup.rebuild(&prompt);
        lookup.push(4);
        assert_eq!(lookup.native_copy(14, 5, 4, None), Some(vec![6, 7, 8, 9]));
        assert!(lookup.native_copy(14, 5, 3, None).is_none());
        assert!(lookup.native_copy(13, 5, 4, None).is_none());
        lookup.push(99);
        lookup.truncate(14);
        assert_eq!(
            lookup.native_copy(14, 5, 7, None),
            Some(vec![6, 7, 8, 9, 10, 1, 2])
        );
        lookup.rebuild(&[1, 2, 3, 4]);
        assert!(lookup.native_copy(4, 5, 7, None).is_none());
        lookup.clear();
        assert_eq!(lookup.native_sam.as_ref().unwrap().len(), 0);
    }

    #[test]
    fn native_sam_widens_only_long_matches_within_verify_budget() {
        let mut lookup = PromptLookup::new();
        lookup.native_sam = Some(model::dflash::SuffixAutomaton::new());
        lookup.extend(&(1..=40).collect::<Vec<_>>());
        lookup.extend(&[1, 2, 3]);
        assert_eq!(lookup.native_copy(43, 4, 24, None).unwrap(), [5, 6, 7, 8]);
        let mut copies =
            lookup.native_copies(43, 4, 24, None, &Default::default(), CopyWidth::Standard);
        native_sam::Race::gate(&mut copies, Some((5, 0.50)));
        assert_eq!(copies[0].as_ref().unwrap().tokens, [5, 6, 7, 8, 9, 10, 11]);
        lookup.extend(&[4, 5, 6, 7]);
        assert_eq!(lookup.native_copy(47, 8, 24, None).unwrap().len(), 15);
        for _ in 0..4 {
            lookup.observe(15, 15);
        }
        assert_eq!(
            lookup.native_copy(47, 8, 24, None).unwrap(),
            (9..=32).collect::<Vec<_>>()
        );
        assert_eq!(lookup.native_copy(47, 8, 9, None).unwrap().len(), 9);
    }

    #[test]
    fn prompt_lookup_propose_and_rewind() {
        let mut pl = PromptLookup::new();
        // Seed a prompt containing a repeating code pattern.
        pl.extend(&[5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 5, 10, 20, 30]);
        // Cold 5-gram match [5,10,20,30,40] -> capped to 4 tokens initially.
        assert_eq!(pl.propose(40, 5), vec![50, 60, 70, 80]);
        // After a strong hit, hit_ewma warms up and unlocks full 5-token depth.
        pl.observe(4, 4);
        assert_eq!(pl.propose(40, 5), vec![50, 60, 70, 80, 90]);
        // A total miss triggers cooldown so repetitive prompts don't keep colliding.
        pl.observe(4, 0);
        assert!(pl.propose(40, 5).is_empty());
        // Rewind to before the continuation -> stale index must not propose out of bounds.
        pl.truncate(6);
        pl.cooldown = 0;
        assert!(pl.propose(40, 5).is_empty());
        // Rebuild restores fresh 5-gram matching.
        pl.rebuild(&[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4]);
        assert_eq!(pl.propose(5, 5), vec![6, 7, 8, 1]);
    }

    #[test]
    fn agent_lookup_drops_archive_on_scope_change() {
        use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};
        let store = std::sync::Arc::new(WorkspaceSamStore::new());
        let a = WorkspaceSamScope::new(WorkspaceSamKey::new(1, "a"), store.clone());
        let b = WorkspaceSamScope::new(WorkspaceSamKey::new(1, "b"), store);
        let mut pl = PromptLookup::new();
        assert!(pl.bind_history(Some(&a)));
        pl.extend(&[100, 101, 102, 103, 104, 105, 106, 107, 108, 109]);
        pl.rebuild(&[100, 101, 102, 103]);
        assert!(!pl.bind_history(Some(&a)));
        assert_eq!(pl.propose(104, 5), [105, 106, 107, 108]);
        assert!(pl.bind_history(Some(&b)));
        pl.rebuild(&[100, 101, 102, 103]);
        assert!(pl.propose(104, 5).is_empty());
    }

    #[test]
    fn prompt_lookup_cross_turn_history() {
        let mut pl = PromptLookup::new();
        // Turn 1: agent sees a code block.
        pl.extend(&[100, 101, 102, 103, 104, 105, 106, 107, 108, 109]);
        // Reset for Turn 2: archives Turn 1 into persistent history ring.
        pl.clear();
        // Turn 2 only has the prefix [100..103] and emits 104 -> matches Turn 1 history!
        pl.extend(&[100, 101, 102, 103]);
        assert_eq!(pl.propose(104, 5), vec![105, 106, 107, 108]);
    }

    #[test]
    fn prompt_lookup_multi_occurrence_prefers_longest_left_context() {
        let mut pl = PromptLookup::new();
        // Two occurrences of the same 5-gram [10, 11, 12, 13, 14] with different left context:
        // First preceded by [1, 2, 3] -> continues [200, 201, 202]
        // Second preceded by [4, 5, 6] -> continues [300, 301, 302]
        pl.extend(&[
            1, 2, 3, 10, 11, 12, 13, 14, 200, 201, 202, 99, 4, 5, 6, 10, 11, 12, 13, 14, 300, 301,
            302, 98,
        ]);
        // Now generate after [1, 2, 3, 10, 11, 12, 13] + cur=14 -> must pick the FIRST occurrence
        // ([200, 201, 202]), not the most recent ([300, 301, 302])!
        pl.extend(&[1, 2, 3, 10, 11, 12, 13]);
        assert_eq!(pl.propose(14, 3), vec![200, 201, 202]);
    }

    #[test]
    fn metal_mtp_calibrates_only_verified_backbone_edges() {
        let mut hits = MetalDraftHits::default();
        let (bin, p) = hits.estimate(0, 0.5);
        hits.observe(&[bin; 3], &[0, 1, 4, 5]);
        assert!(hits.estimate(0, p).1 > p);
        assert!(hits.estimate(1, p).1 < p);
        assert_eq!(hits.estimate(2, p).1, p);
        assert_eq!(hits.estimate(0, 1.).1, 1.);
        hits.observe(&[bin], &[0]);
        assert_eq!(hits.estimate(0, p).1, p);
    }

    #[test]
    fn metal_mtp_reopens_depth_within_limits_and_never_splits_sparse_laws() {
        let mut p = [0.; MTP_SPARSE_SUPPORT];
        p[0] = 0.91;
        assert_eq!(metal_mtp_plan(1, 3, 8, false, &p), (3, false));
        assert_eq!(metal_mtp_plan(1, 3, 2, false, &p), (1, false));
        p[..2].copy_from_slice(&[0.52, 0.37]);
        assert_eq!(metal_mtp_plan(1, 3, 5, false, &p), (2, true));
        assert_eq!(metal_mtp_plan(1, 3, 4, false, &p), (1, false));
        assert_eq!(metal_mtp_plan(1, 1, 5, false, &p), (1, false));
        assert_eq!(metal_mtp_plan(1, 3, 8, true, &p), (1, false));
    }

    #[test]
    fn mtp_adaptive_depth_responds_to_acceptance() {
        let cost = Qwen4SpecCost::new();
        let mut m = Qwen4Mtp::new(16, 4, 4);
        // Cold-start concave 256E/top-8 prior selects depth 2.
        assert_eq!(m.effective_depth(4, &cost), 2);
        // Repeated full acceptance at depth 4 unlocks depth 4.
        for _ in 0..20 {
            m.observe(4, 4);
        }
        assert_eq!(m.effective_depth(4, &cost), 4);
        // Repeated rejections shrink depth to 1.
        for _ in 0..30 {
            m.observe(4, 0);
        }
        assert_eq!(m.effective_depth(4, &cost), 1);
    }

    #[test]
    fn spec_cost_model_calibrates_and_arbitrates_pl_vs_mtp() {
        let mut cost = Qwen4SpecCost::new();
        // First verify at T=4 (40 ms) scales the entire concave 256E/top-8 curve monotonically.
        cost.observe_verify(4, 40.0);
        assert!(cost.calibrated);
        for m in 2..=qwen4exp::mtp_graph::MAX_VERIFY {
            assert!(cost.predict_verify_ms(m) >= cost.predict_verify_ms(m - 1));
        }
        // Steep extra-lane verify cost shrinks MTP depth.
        for _ in 0..20 {
            cost.observe_verify(2, 30.0);
            cost.observe_verify(3, 45.0);
            cost.observe_verify(4, 65.0);
            cost.observe_verify(5, 85.0);
        }
        let m = Qwen4Mtp::new(16, 4, 4);
        let (k_steep, _mtp_tps) = cost.best_mtp(&m.cum_accept, 4);
        assert_eq!(k_steep, 1);
        // PL trims depth on steep verify curves, refuses <2 matches, and keeps full 5-token depth on flat curves.
        assert_eq!(cost.best_pl(3, 0.0), Some(2));
        assert_eq!(cost.best_pl(1, 0.9), None);
        assert_eq!(cost.best_pl(4, 0.85), Some(2));
        let flat = Qwen4SpecCost::new();
        assert_eq!(flat.best_pl(5, 0.15), Some(5));
    }

    #[test]
    fn spec_cost_model_prefers_high_prob_sibling_over_low_prob_depth() {
        let mut cost = Qwen4SpecCost::new();
        // Calibrate to realistic 12-core X Elite verify timings (ms) and blk.40 draft latency.
        cost.observe_verify(1, 30.0);
        for _ in 0..20 {
            cost.observe_verify(2, 40.0);
            cost.observe_verify(3, 50.0);
            cost.observe_verify(4, 60.0);
            cost.observe_verify(5, 70.0);
            cost.observe_verify(6, 80.0);
        }
        cost.observe_draft(2.0);

        // Analytical occupancy curve: u(1) == 8, strictly increasing and concave (diminishing marginal).
        let u1 = cost.expected_expert_union(1.0);
        let u2 = cost.expected_expert_union(2.0);
        let u3 = cost.expected_expert_union(3.0);
        assert!((u1 - 8.0).abs() < 1e-4);
        assert!(u2 > u1 && u3 > u2);
        assert!((u3 - u2) < (u2 - u1));

        // Sibling marginal verify cost is strictly discounted vs depth extension, and even more
        // advantageous once serial blk.40 draft latency is counted on depth extensions.
        let m_sib = cost.marginal_verify_ms(2, 2.0, true);
        let m_dep = cost.marginal_verify_ms(2, 2.0, false);
        assert!(
            m_sib < m_dep * 0.80,
            "expected sibling discount: m_sib={m_sib}, m_dep={m_dep}"
        );
        assert!(
            cost.marginal_node_ms(2, 2.0, true, false) < cost.marginal_node_ms(2, 2.0, false, true)
        );

        // After root + 1 depth node (p=0.55): exp_tokens=1.55, exp_ms=42.0 -> cur_rate ~ 0.0369 tok/ms.
        // Compare a high-probability zero-draft sibling (cp=0.40) against a lower-probability
        // depth extension (cp=0.36, needs serial blk.40 draft):
        // - sibling improves tok/ms (gain > 0)
        // - depth extension hurts tok/ms (gain < 0)
        let exp_tokens = 1.55f32;
        let exp_ms = 42.0f32;
        let sib_gain = cost.marginal_value_gain(exp_tokens, exp_ms, 2, 2.0, 0.40, true, false);
        let dep_gain = cost.marginal_value_gain(exp_tokens, exp_ms, 2, 2.0, 0.36, false, true);
        assert!(
            sib_gain > 0.0 && dep_gain < 0.0 && sib_gain > dep_gain,
            "sibling should strictly beat low-prob depth: sib_gain={sib_gain}, dep_gain={dep_gain}"
        );
    }

    #[test]
    fn spec_cost_model_tree_ema_converges_and_stays_bounded() {
        // Case 1: true sibling alpha = 0.52 (strong shared-prefix expert overlap).
        let mut cost = Qwen4SpecCost::new();
        let v0 = 25.0f64;
        let v4_chain = 40.0f64;
        cost.observe_verify(1, v0);
        for _ in 0..30 {
            cost.observe_verify(4, v4_chain);
        }
        let v1_pred = cost.predict_verify_ms(1);
        let v4_pred = cost.predict_verify_ms(4);
        let tok_inc = cost.inner().c_tok() * 3.0;
        let u1 = cost.expected_expert_union(1.0);
        let u4 = cost.expected_expert_union(4.0);
        let true_alpha = 0.52f64;
        let u_tree = cost.expected_expert_union(3.0 + true_alpha); // width=4, 1 sibling
        let tree_ms =
            v1_pred + tok_inc + (v4_pred - v1_pred - tok_inc) * ((u_tree - u1) / (u4 - u1));
        for _ in 0..40 {
            cost.observe_verify_tree(4, 1, tree_ms);
        }
        assert!(
            (cost.sibling_alpha() - true_alpha).abs() < 0.03,
            "sibling_alpha failed to converge to {true_alpha}: got {}",
            cost.sibling_alpha()
        );

        // Extreme outliers and non-finite inputs must keep sibling_alpha strictly within bounds.
        for &bad in &[f64::NAN, f64::INFINITY, -10.0, 0.0, 0.001, 50_000.0] {
            cost.observe_verify_tree(4, 1, bad);
            assert!(
                cost.sibling_alpha().is_finite()
                    && cost.sibling_alpha() >= 0.40
                    && cost.sibling_alpha() <= 0.92
            );
        }

        // Verify sibling topology counting.
        assert_eq!(Qwen4SpecCost::count_tree_siblings(&[-1, 0, 1, 2, 3]), 0);
        assert_eq!(Qwen4SpecCost::count_tree_siblings(&[-1, 0, 0]), 1);
        assert_eq!(Qwen4SpecCost::count_tree_siblings(&[-1, 0, 1, 2, 0, 1]), 2);
        assert_eq!(Qwen4SpecCost::count_tree_siblings(&[-1, 0, 0, 0]), 2);
    }

    #[test]
    fn spec_cost_model_prunes_negative_ev_dflash2_tail_and_keeps_high_accept() {
        let mut cost = Qwen4SpecCost::new();
        // Calibrate realistic post-L2-fix Qwen4-35B-A3B verify/draft timings (~22 ms T=1, ~5 ms draft).
        cost.observe_verify(1, 22.0);
        cost.observe_verify(4, 34.0);
        cost.observe_verify(8, 46.0);
        cost.observe_draft(5.0);

        let build_cand = |parents: &[i32; 8], survs: &[f32; 8]| -> model::dflash::CandidateTree {
            let mut cand = model::dflash::CandidateTree::root_only(100);
            for i in 1..8 {
                cand.push(parents[i] as usize, 100 + i as u32, survs[i]);
            }
            cand
        };

        let chain_parents = [-1, 0, 1, 2, 3, 4, 5, 6];
        // High-acceptance edit/code span: all 8 nodes have positive EV -> keep full width!
        let high_surv = [1.0, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86];
        let high_cand = build_cand(&chain_parents, &high_surv);
        let sel_high = cost.select_optimal_subtree_2d(&high_cand, 8, 1.0, 0.0);
        assert_eq!(sel_high.len, 8, "high-acceptance span must keep full width");

        // Low-acceptance prose/hard-code tail: nodes 3..7 are negative EV -> pruned cleanly!
        let low_surv = [1.0, 0.50, 0.22, 0.08, 0.03, 0.01, 0.005, 0.002];
        let low_cand = build_cand(&chain_parents, &low_surv);
        let sel_low = cost.select_optimal_subtree_2d(&low_cand, 8, 1.0, 0.0);
        assert!(
            (2..=4).contains(&sel_low.len),
            "low-acceptance tail should prune to 2..=4 nodes, got {}",
            sel_low.len
        );

        // Sibling branch has lower marginal MoE cost than depth extension at identical survival.
        let sib_parents = [-1, 0, 0, 0, 1, 2, 3, 4];
        let border_surv = [1.0, 0.55, 0.18, 0.17, 0.02, 0.01, 0.005, 0.002];
        let keep_chain = cost
            .select_optimal_subtree_2d(&build_cand(&chain_parents, &border_surv), 8, 1.0, 0.0)
            .len;
        let keep_sib = cost
            .select_optimal_subtree_2d(&build_cand(&sib_parents, &border_surv), 8, 1.0, 0.0)
            .len;
        assert!(
            keep_sib >= keep_chain,
            "sibling overlap discount should keep >= as many nodes as chain ({keep_sib} vs {keep_chain})"
        );
    }

    #[test]
    fn spec_rewind_window_invalidates_on_plain_decode_and_never_rewinds_stale() {
        let mut win = SpecRewindWindow::new();
        assert_eq!(win.plan_rewind(1), None);

        // Spec cycle commits 4 tokens along tree path [0, 1, 3, 5].
        win.record_commit(4, &[0, 1, 3, 5]);
        assert_eq!(win.plan_rewind(2), Some((2, 1)));
        win.complete_rewind(2);
        assert_eq!(win.plan_rewind(2), None); // keep >= last_len is a no-op
        assert_eq!(win.plan_rewind(3), None);
        assert_eq!(win.plan_rewind(1), Some((1, 0))); // smaller keep still valid

        // Plain decode / prefill / reset / restore / load_state invalidates the window:
        // a subsequent spec_rewind MUST return None (no-op) so fg_rewind is never called stale!
        win.record_commit(4, &[0, 1, 2, 3]);
        win.invalidate();
        assert_eq!(win.plan_rewind(1), None);
        assert_eq!(win.plan_rewind(2), None);
        assert_eq!(win.plan_rewind(0), None);
    }

    #[test]
    fn spec_rewind_after_plain_decode_never_drops_worker_session() {
        use crate::engine::{StubEngine, StubSnapshot};
        use crate::generate::{GenParams, Worker};
        use crate::tests_hotfix::synthetic_tokenizer;

        /// Strict engine modeling Qwen4Engine + C++ `fg_rewind`'s `rewind_ok` contract:
        /// any call to `fg_rewind` after plain `decode`/`prefill`/`reset`/`restore` returns Err
        /// (which would trigger `Worker::gen_failed` and drop the live session state!).
        struct StrictSpecEngine {
            inner: StubEngine,
            win: SpecRewindWindow,
            rewind_ok: bool,
            before_spec: Option<StubSnapshot>,
            spec_tokens: Vec<u32>,
            spec_calls: usize,
            plain_calls: usize,
            rewind_calls: usize,
        }

        impl StrictSpecEngine {
            fn new(inner: StubEngine) -> Self {
                Self {
                    inner,
                    win: SpecRewindWindow::new(),
                    rewind_ok: false,
                    before_spec: None,
                    spec_tokens: Vec::new(),
                    spec_calls: 0,
                    plain_calls: 0,
                    rewind_calls: 0,
                }
            }
        }

        impl Engine for StrictSpecEngine {
            type Snapshot = StubSnapshot;
            fn n_ctx(&self) -> usize {
                self.inner.n_ctx()
            }
            fn n_vocab(&self) -> usize {
                self.inner.n_vocab()
            }
            fn n_past(&self) -> usize {
                self.inner.n_past()
            }
            fn reset(&mut self) {
                self.win.invalidate();
                self.rewind_ok = false;
                self.inner.reset();
            }
            fn prefill(&mut self, t: &[u32]) -> Result<&[f32]> {
                self.win.invalidate();
                self.rewind_ok = false;
                self.plain_calls += 1;
                self.inner.prefill(t)
            }
            fn decode(&mut self, t: u32) -> Result<&[f32]> {
                self.win.invalidate();
                self.rewind_ok = false;
                self.plain_calls += 1;
                self.inner.decode(t)
            }
            fn snapshot(&mut self) -> Result<StubSnapshot> {
                self.inner.snapshot()
            }
            fn restore(&mut self, s: &StubSnapshot) -> Result<()> {
                self.win.invalidate();
                self.rewind_ok = false;
                self.inner.restore(s)
            }
            fn spec_max_depth(&self) -> usize {
                3
            }
            #[expect(clippy::manual_is_multiple_of)]
            fn decode_spec(&mut self, t: u32) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
                self.win.invalidate();
                self.spec_calls += 1;
                // Alternate between speculative cycles (3 drafts) and returning None (plain decode fallback).
                if self.spec_calls % 2 == 0 {
                    return Ok(None);
                }
                self.before_spec = Some(self.inner.snapshot()?);
                let mut rows = vec![self.inner.decode(t)?.to_vec()];
                let mut extra = Vec::new();
                self.spec_tokens = vec![t];
                for _ in 0..3 {
                    if self.inner.n_past() + 1 >= self.inner.n_ctx() {
                        break;
                    }
                    let d = crate::sampling::argmax(rows.last().unwrap());
                    rows.push(self.inner.decode(d)?.to_vec());
                    extra.push(d);
                    self.spec_tokens.push(d);
                }
                let commit_m = self.spec_tokens.len();
                let path = [0i32, 1, 2, 3];
                self.win.record_commit(commit_m, &path);
                self.rewind_ok = true;
                Ok(Some((extra, rows)))
            }
            fn spec_rewind(&mut self, keep: usize) -> Result<()> {
                // Exact Qwen4Engine guard: must short-circuit cleanly when window is invalidated.
                let Some((_drop_n, _keep_idx)) = self.win.plan_rewind(keep) else {
                    return Ok(());
                };
                if !self.rewind_ok {
                    return Err(EngineError(format!("fg_rewind({keep}): -1 (stale window)")));
                }
                self.rewind_calls += 1;
                let snap = self.before_spec.as_ref().unwrap();
                self.inner.restore(snap)?;
                for &tok in &self.spec_tokens[..keep] {
                    self.inner.decode(tok)?;
                }
                self.win.complete_rewind(keep);
                Ok(())
            }
        }

        let tok = synthetic_tokenizer();
        let script = tok.encode("abcdefghijklmno", false, false);
        let prompt = tok.encode("hello", false, false);
        let mut eng = StrictSpecEngine::new(StubEngine::new(
            256,
            tok.n_vocab(),
            tok.eos.unwrap(),
            script.clone(),
        ));

        // Direct sequence: spec cycle -> plain decode -> stale spec_rewind -> plain prefill -> spec_rewind.
        eng.prefill(&prompt).unwrap();
        let (extra, _rows) = eng.decode_spec(script[0]).unwrap().unwrap();
        assert_eq!(extra.len(), 3);
        let pos_after_spec = eng.n_past();
        eng.decode(script[4]).unwrap();
        assert_eq!(eng.n_past(), pos_after_spec + 1);
        // Must be a clean no-op (not Err("fg_rewind: -1") and must not alter n_past)!
        eng.spec_rewind(1).unwrap();
        assert_eq!(eng.n_past(), pos_after_spec + 1);
        eng.prefill(&[script[5], script[6]]).unwrap();
        eng.spec_rewind(1).unwrap();
        assert_eq!(eng.n_past(), pos_after_spec + 3);

        // Full Worker::generate multi-turn run mixing spec cycles, plain-decode fallbacks, and
        // mid-spec-queue stop limit (`gen_end` calls `spec_rewind`), verifying session stays alive.
        eng.reset();
        eng.spec_calls = 0;
        eng.plain_calls = 0;
        eng.rewind_calls = 0;
        let mut w = Worker::new(eng, 4);
        let gp = GenParams {
            n_predict: 7,
            ignore_eos: true,
            sampling: crate::sampling::SamplingParams {
                temperature: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let r1 = w.generate(&tok, &prompt, &gp, &mut |_| true).unwrap();
        assert_eq!(r1.n_decoded, 7);
        assert!(w.engine.spec_calls >= 3);
        assert!(w.engine.plain_calls >= 2);
        assert!(w.engine.rewind_calls >= 1);
        assert_eq!(w.engine.n_past(), prompt.len() + r1.n_decoded - 1);

        // Turn 2 reusing prefix cache (extends prompt with generated tokens): must hit cache cleanly.
        let mut prompt2 = prompt.clone();
        prompt2.extend_from_slice(&r1.tokens);
        let r2 = w.generate(&tok, &prompt2, &gp, &mut |_| true).unwrap();
        assert_eq!(r2.n_decoded, 7);
        assert!(
            r2.timings.cache_n > 0,
            "session state must survive spec_rewind + plain decode without being dropped"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires resident Qwen4-35B, OXE_MODEL_QWEN4 and Metal"]
    fn native_metal_owned_kv_radix_replay() {
        let path = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let mut engine = Qwen4Engine::open_with_mtp(Path::new(&path), 512, 8, 8, 3, &[]).unwrap();
        engine.ctx.force_owned_kv_for_test();
        let mut prompt: Vec<u32> = (42..298).collect();
        engine.prefill(&prompt).unwrap();
        for token in 298..302 {
            engine.decode(token).unwrap();
            prompt.push(token);
        }
        assert_ne!(engine.ctx.metal_step_widths() & 2, 0);
        // The radix tail (including a complete pooled key) is saved before the snapshot.
        let mut cache = crate::cache::PrefixCache::new(2);
        cache.park_budget = 512 << 20;
        cache.adopt(&prompt, false);
        cache.park_whole(&mut engine).unwrap();
        assert_eq!(cache.parked_lengths(), [prompt.len()]);
        let expected = engine.decode(302).unwrap().to_vec();
        assert!(expected.iter().all(|v| v.is_finite()));

        // Leave a different owned tail live right up to the first load.
        engine.reset();
        let mut other = prompt[..256].to_vec();
        engine.prefill(&other).unwrap();
        for token in 400..404 {
            engine.decode(token).unwrap();
            other.push(token);
        }
        cache.adopt(&other, false);
        cache.skip_park_once = true;
        prompt.push(302);
        assert_eq!(cache.prepare(&mut engine, &prompt, true).unwrap(), 260);
        assert!(engine.decode(302).unwrap() == expected);
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires resident Qwen4-35B, OXE_MODEL_QWEN4 and Metal"]
    fn native_metal_idle_and_hibernate_replay() {
        fn rss_kib() -> u64 {
            let out = std::process::Command::new("/bin/ps")
                .args(["-o", "rss=", "-p", &std::process::id().to_string()])
                .output()
                .unwrap();
            assert!(out.status.success());
            std::str::from_utf8(&out.stdout)
                .unwrap()
                .trim()
                .parse()
                .unwrap()
        }
        let path = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let mut engine = Qwen4Engine::open_with_mtp(Path::new(&path), 512, 8, 8, 3, &[]).unwrap();
        let prompt: Vec<u32> = (42..196).collect();
        engine.prefill(&prompt).unwrap();
        let first = engine.decode(196).unwrap().to_vec();
        let second = engine.decode(197).unwrap().to_vec();
        let third = engine.decode(198).unwrap().to_vec();
        assert!(first
            .iter()
            .chain(&second)
            .chain(&third)
            .all(|v| v.is_finite()));
        // Metal can borrow clean sidecar pages without charging the arena to RSS.
        // Evict that mapping first so the RSS check measures an anonymous refill.
        let (warm, layers) = engine._experts.as_ref().unwrap().warm_progress();
        assert_eq!(warm, layers);
        engine.on_idle();
        assert_eq!(
            engine._experts.as_ref().unwrap().warm_progress(),
            (0, layers)
        );
        engine.reset();
        engine.prefill(&prompt).unwrap();
        // Request a lazy verifier row even when the CPU plane head is ineligible.
        let mut winner = 0;
        engine
            .prefill_inner(&[196], false, Some(&mut winner))
            .unwrap();
        assert_eq!(winner, crate::sampling::argmax(&first));
        assert_ne!(engine.ctx.metal_step_widths() & 2, 0);
        assert_eq!(engine.logits_dirty_row, Some(0));
        // A failed copy must leave both the marker and the verifier available for retry.
        engine.logits_dirty_row = Some(1);
        assert!(!engine.hibernate());
        assert_eq!(engine.logits_dirty_row, Some(1));
        engine.logits_dirty_row = Some(0);
        let before = rss_kib();
        engine.on_idle();
        // Require more than incidental scratch savings on this 18 GiB arena.
        let after = rss_kib();
        eprintln!("idle RSS KiB {before} -> {after}");
        assert!(before.saturating_sub(after) >= 1 << 20);
        assert_eq!(engine.logits_dirty_row, None);
        assert!(engine.logits == first);
        engine
            .prefill_inner(&[197], false, Some(&mut winner))
            .unwrap();
        assert_eq!(winner, crate::sampling::argmax(&second));
        assert_eq!(engine.logits_dirty_row, Some(0));
        assert!(engine.hibernate());
        assert_eq!(engine.logits_dirty_row, None);
        assert!(engine.logits == second);
        engine.admit_request(198, 1).unwrap();
        assert!(engine.decode(198).unwrap() == third);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires resident Qwen4-35B, DFlash2 and Metal"]
    fn native_metal_dflash2_edit_parity() {
        let target = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let draft = std::env::var_os("OXE_DFLASH2_MODEL").unwrap();
        let path = Path::new(&target);
        let tokenizer = tokenizer::Tokenizer::from_gguf(path).unwrap();
        let source = (0..32)
            .map(|i| format!("fn offset_{i}(x: i32) -> i32 {{ x + {i} }}\n"))
            .collect::<String>();
        let mut prompts = [
            "A boat drifted through the fog. At the far end of the lake,".to_owned(),
            "/// Find the first duplicate.\nfn duplicate(xs: &[u32]) -> Option<usize> {".to_owned(),
            format!("Refactor to use checked addition.\n{source}\nRewrite offset_3."),
            format!("Refactor to use checked addition.\n{source}\nRewrite offset_7."),
            source.repeat(9),
        ]
        .map(|s| tokenizer.encode(&s, true, true));
        prompts[4].truncate(4096);
        assert_eq!(prompts[4].len(), 4096);
        let run = |spec: bool| {
            let mut engine = Qwen4Engine::open_with_dflash(
                path,
                5120,
                8,
                8,
                if spec { 5 } else { 0 },
                &[],
                None,
                None,
                false,
                spec.then_some(Path::new(&draft)),
            )
            .unwrap();
            assert!(engine.use_metal_steps());
            let mut next = 0;
            let outputs = [0, 1, 2, 3, 4].map(|index| {
                let prompt = &prompts[index];
                engine.reset();
                let tail = if index == 3 {
                    assert_eq!(prompts[2][..512], prompt[..512]);
                    engine.prefill(&prompt[..512]).unwrap();
                    let saved = engine.snapshot().unwrap();
                    engine.prefill(&prompts[2][512..]).unwrap();
                    engine.restore(&saved).unwrap();
                    &prompt[512..]
                } else {
                    &prompt[..]
                };
                let mut token = crate::sampling::argmax(engine.prefill(tail).unwrap());
                let mut ids = vec![token];
                let start = std::time::Instant::now();
                while ids.len() < 64 {
                    if spec {
                        let (accepted, winners) =
                            engine.decode_spec_argmax(token).unwrap().unwrap();
                        ids.extend_from_slice(&accepted);
                        token = *winners.last().unwrap();
                    } else {
                        token = crate::sampling::argmax(engine.decode(token).unwrap());
                    }
                    ids.push(token);
                }
                eprintln!(
                    "spec={spec} input={} generated={} elapsed={:.6}",
                    prompt.len(),
                    ids.len() - 1,
                    start.elapsed().as_secs_f64()
                );
                next = token;
                ids.truncate(64);
                ids
            });
            let widths = engine.ctx.metal_step_widths();
            if spec && widths & !3 != 0 {
                unsafe extern "C" {
                    fn oxe_mlx_allocated_bytes() -> usize;
                }
                // SAFETY: read-only Metal device counter with no arguments.
                let allocated = || unsafe { oxe_mlx_allocated_bytes() };
                let before = allocated();
                for _ in 0..64 {
                    let (_, winners) = engine.decode_spec_argmax(next).unwrap().unwrap();
                    next = *winners.last().unwrap();
                }
                let after = allocated();
                eprintln!("DFlash2 64 ticks growth={}", after as i64 - before as i64);
                assert_eq!(before, after);
            }
            (outputs, widths)
        };
        let (actual, widths) = run(true);
        let (expected, plain) = run(false);
        assert_ne!(plain & 2, 0);
        for (a, b) in actual.iter().zip(expected) {
            assert_eq!(a, &b);
        }
        assert_ne!(widths & !3, 0, "no Metal verification");
    }

    #[cfg(target_os = "macos")]
    fn metal_route_prompts(tokenizer: &tokenizer::Tokenizer) -> [Vec<u32>; 6] {
        let source = (0..32)
            .map(|i| format!("fn offset_{i}(x: i32) -> i32 {{ x + {i} }}\n"))
            .collect::<String>();
        let mut prompts = [
            "A boat drifted through the fog. At the far end of the lake,".to_owned(),
            "/// Find the first duplicate.\nfn duplicate(xs: &[u32]) -> Option<usize> {".to_owned(),
            format!("Refactor to use checked addition.\n{source}\nRewrite offset_3."),
            format!("Refactor to use checked addition.\n{source}\nRewrite offset_7."),
            source.repeat(9),
            "Return only a JSON tool call for adding 17 and 25.\n{\"name\":\"add\",\"arguments\":"
                .to_owned(),
        ]
        .map(|s| tokenizer.encode(&s, true, true));
        prompts[4].truncate(4096);
        assert_eq!(prompts[4].len(), 4096);
        prompts
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires resident Qwen4-35B, DFlash2 and Metal"]
    fn native_metal_dflash2_budget_abba() {
        use crate::engine::FastConfig;
        let target = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let draft = std::env::var_os("OXE_DFLASH2_MODEL").unwrap();
        let path = Path::new(&target);
        let tokenizer = tokenizer::Tokenizer::from_gguf(path).unwrap();
        let mut engine = Qwen4Engine::open_with_dflash(
            path,
            5120,
            8,
            8,
            5,
            &[],
            None,
            None,
            false,
            Some(Path::new(&draft)),
        )
        .unwrap();
        assert!(engine.use_metal_steps());
        engine.set_strict_tokens(&crate::generate::collect_strict_tokens(&tokenizer));
        engine.set_token_lock_tiers(&crate::generate::build_token_lock_tiers(&tokenizer));
        let prompts = metal_route_prompts(&tokenizer);
        for (i, prompt) in prompts.iter().enumerate() {
            engine.set_fast_mode(FastMode::Strict);
            engine.reset();
            let tail = if i == 3 {
                assert_eq!(prompts[2][..512], prompt[..512]);
                engine.prefill(&prompt[..512]).unwrap();
                let saved = engine.snapshot().unwrap();
                engine.prefill(&prompts[2][512..]).unwrap();
                engine.restore(&saved).unwrap();
                &prompt[512..]
            } else {
                prompt.as_slice()
            };
            let seed = crate::sampling::argmax(engine.prefill(tail).unwrap());
            let saved = engine.snapshot().unwrap();
            for cfg in [
                FastConfig::default_near_lossless(),
                FastConfig::default_turbo(),
            ] {
                for budget in [false, true, true, false] {
                    engine.set_fast_mode(FastMode::Strict);
                    engine.restore(&saved).unwrap();
                    engine.set_fast_mode(FastMode::NearLossless(cfg));
                    engine.swap_budget = budget.then(SwapBudget::new);
                    let mut token = seed;
                    let mut ids = vec![token];
                    let start = std::time::Instant::now();
                    while ids.len() < 65 {
                        let (accepted, winners) =
                            engine.decode_spec_argmax(token).unwrap().unwrap();
                        ids.extend_from_slice(&accepted);
                        token = *winners.last().unwrap();
                        ids.push(token);
                    }
                    let elapsed = start.elapsed().as_secs_f64();
                    eprintln!(
                        "case={i} turbo={} budget={budget} generated={} elapsed={elapsed:.6} {:?}",
                        cfg.turbo,
                        ids.len() - 1,
                        tokenizer.decode(&ids[..65], true)
                    );
                    assert_ne!(engine.ctx.metal_step_widths() & !3, 0);
                }
            }
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires resident Qwen4 weights on Metal"]
    fn native_metal_strict_320() {
        let target = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let mut engine = Qwen4Engine::open_with_mtp(Path::new(&target), 512, 8, 8, 3, &[]).unwrap();
        assert!(engine.use_metal_steps());
        let vocab = engine.logits.len();
        let mut rows = vec![f32::NAN; 16 * vocab];
        let mut hidden = vec![f32::NAN; 16 * engine.ctx.h_dim()];
        // Only one 64-token reference stays live. Compare exact bits,
        // including signed zero, then export both KV and recurrent state.
        for seed in [1462, 2193, 2924, 3655, 4386] {
            engine.reset();
            engine.set_fast_mode(FastMode::Strict);
            let mut token = crate::sampling::argmax(engine.prefill(&[seed]).unwrap());
            let (prefix, anchor) = engine.ctx.save_compact().unwrap();
            let mut ids = Vec::with_capacity(64);
            let mut reference = Vec::with_capacity(64 * vocab);
            for _ in 0..64 {
                ids.push(token as i32);
                let logits = engine.decode(token).unwrap();
                assert!(logits.iter().all(|v| v.is_finite()));
                reference.extend(logits.iter().map(|v| v.to_bits()));
                token = crate::sampling::argmax(logits);
            }
            let state = engine.ctx.save_compact().unwrap();
            for width in [8, 16] {
                engine.ctx.load_compact(&prefix, &anchor).unwrap();
                for (block, expected) in ids
                    .chunks_exact(width)
                    .zip(reference.chunks_exact(width * vocab))
                {
                    let actual = &mut rows[..expected.len()];
                    actual.fill(f32::NAN);
                    engine.ctx.verify(block, 8, actual, &mut hidden).unwrap();
                    assert!(
                        actual.iter().zip(expected).all(|(a, b)| a.to_bits() == *b),
                        "logits seed={seed} width={width}"
                    );
                    engine.ctx.commit(width).unwrap();
                }
                assert_ne!(engine.ctx.metal_step_widths() & (1 << width), 0);
                assert!(
                    engine.ctx.save_compact().unwrap() == state,
                    "state seed={seed} width={width}"
                );
            }
        }
        eprintln!("320/320 strict full logits and compact state at widths 8 and 16");
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires Apple Silicon and local model weights"]
    fn native_metal_long_prompt() {
        use sha2::{Digest, Sha256};
        fn bench(mut e: impl Engine) {
            let mut digests = std::collections::HashMap::new();
            for n in [4096, 8192, 8192, 4096] {
                let ids: Vec<_> = (0..n).map(|i| 731 * (1 + i % 16)).collect();
                e.reset();
                e.set_fast_mode(FastMode::Strict);
                let start = std::time::Instant::now();
                let y = e.prefill(&ids).unwrap();
                let ms = start.elapsed().as_secs_f64() * 1000.;
                assert!(y.iter().all(|v| v.is_finite()));
                let mut hash = Sha256::new();
                for v in y {
                    hash.update(v.to_le_bytes());
                }
                let digest = format!("{:x}", hash.finalize());
                if let Some(previous) = digests.insert(n, digest.clone()) {
                    assert_eq!(previous, digest);
                }
                eprintln!("prefill n={n} ms={ms:.3} sha256={digest}");
            }
        }
        let target = std::env::var_os("OXE_TEST_MODEL").unwrap();
        let path = Path::new(&target);
        if std::env::var_os("OXE_MODEL_QWEN4").as_ref() == Some(&target) {
            let engine = Qwen4Engine::open(path, 8448, 8, 8).unwrap();
            assert!(engine.use_metal_steps());
            bench(engine);
        } else {
            bench(
                crate::oxe_engine::OxeEngine::open_head(
                    path,
                    None,
                    &[0, 1, 2, 3, 4, 5, 6, 7],
                    None,
                    512,
                    8448,
                    0,
                )
                .unwrap(),
            );
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires Apple Silicon and local model weights"]
    fn native_metal_modes_abba() {
        metal_modes(false, None);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires Apple Silicon and local model weights"]
    fn native_metal_alternate_abba() {
        metal_modes(true, None);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires Apple Silicon and local model weights"]
    fn metal_plain_320() {
        metal_modes(false, Some(0));
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires Apple Silicon and local model weights"]
    fn metal_spec_320() {
        metal_modes(false, Some(1));
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "repeats all prompt shapes on a single Apple Silicon context"]
    fn metal_warm_replay() {
        metal_modes(true, Some(0));
    }

    // Change one factor per target. Qwen4 compares depth, MiniCPM5
    // gets a code prefix after the edit instruction, and Nanbeige
    // DFlash2 compares the cascade against deferred head evaluation.
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn metal_modes(alternate: bool, only: Option<usize>) {
        use crate::engine::FastConfig;
        use sha2::{Digest, Sha256};
        fn run<E: Engine>(
            mut engine: E,
            tok: &tokenizer::Tokenizer,
            edit_prefix: bool,
            cascade: bool,
            only: Option<usize>,
            repeat: bool,
        ) {
            engine.set_strict_tokens(&crate::generate::collect_strict_tokens(tok));
            engine.set_token_lock_tiers(&crate::generate::build_token_lock_tiers(tok));
            let mut prompts = metal_route_prompts(tok);
            if edit_prefix {
                prompts[3].extend(tok.encode("\nfn offset_7(x: i32) -> i32 {", false, false));
            }
            let mut hash = Sha256::new();
            let mut modes = [
                FastMode::Strict,
                FastMode::Strict,
                FastMode::NearLossless(FastConfig::default_near_lossless()),
                FastMode::NearLossless(FastConfig::default_turbo()),
            ];
            if cascade {
                for mode in &mut modes[2..] {
                    if let FastMode::NearLossless(config) = mode {
                        config.loop1_deferred = false;
                    }
                }
            }
            let mut prior = None;
            for _ in 0..if repeat { 2 } else { 1 } {
                for i in [0, 1, 3, 4, 5] {
                    let prompt = &prompts[i];
                    engine.set_greedy_request(false, FastMode::Strict);
                    engine.set_fast_mode(FastMode::Strict);
                    engine.reset();
                    if only.is_none() && i == 3 {
                        let start = std::time::Instant::now();
                        let cold = engine.prefill(prompt).unwrap();
                        eprintln!(
                            "cold edit rows={} ms={:.3}",
                            prompt.len(),
                            start.elapsed().as_secs_f64() * 1000.
                        );
                        assert!(cold.iter().all(|v| v.is_finite()));
                        engine.reset();
                    }
                    let tail = if i == 3 {
                        assert_eq!(prompts[2][..512], prompt[..512]);
                        engine.prefill(&prompt[..512]).unwrap();
                        let anchor = engine.snapshot().unwrap();
                        engine.prefill(&prompts[2][512..]).unwrap();
                        engine.restore(&anchor).unwrap();
                        &prompt[512..]
                    } else {
                        prompt.as_slice()
                    };
                    let start = std::time::Instant::now();
                    let seed = crate::sampling::argmax(engine.prefill(tail).unwrap());
                    eprintln!(
                        "prefill case={i} rows={} ms={:.3}",
                        tail.len(),
                        start.elapsed().as_secs_f64() * 1000.
                    );
                    let saved = engine.snapshot().unwrap();
                    let mut reference = None;
                    let arms = [0, 1, 2, 3, 3, 2, 1, 0];
                    for &arm in only.as_ref().map_or(&arms[..], std::slice::from_ref) {
                        engine.set_fast_mode(FastMode::Strict);
                        engine.restore(&saved).unwrap();
                        engine.resume_request(prompt.len(), 65);
                        let controls = engine.greedy_controls(tok, prompt, modes[arm]);
                        engine.set_greedy_request(true, controls);
                        engine.select_decode_mode(controls, false).unwrap();
                        let mut token = seed;
                        let before = oxe_metal::allocated_bytes();
                        let mut ids = Vec::with_capacity(96);
                        let mut calls = 0;
                        let mut peak = 0;
                        let start = std::time::Instant::now();
                        while ids.len() < 64 {
                            // Match the worker's remaining output budget. Otherwise
                            // a 32-row turbo copy can run 80 rows for 64 tokens.
                            if controls.is_turbo() {
                                engine.set_copy_budget(64 - ids.len());
                            }
                            calls += 1;
                            if let Some((extra, winners)) = (arm != 0)
                                .then(|| engine.decode_spec_argmax(token).unwrap())
                                .flatten()
                            {
                                peak = peak.max(extra.len());
                                ids.extend(extra);
                                token = *winners.last().unwrap();
                            } else {
                                token = engine.decode_argmax(token).unwrap();
                            }
                            ids.push(token);
                        }
                        let ms = start.elapsed().as_secs_f64() * 1000.;
                        let growth = oxe_metal::allocated_bytes() as i64 - before as i64;
                        eprintln!("metal memory case={i} arm={arm} growth={growth}");
                        let generated = ids.len();
                        ids.truncate(64);
                        if reference.is_none() {
                            for id in &ids {
                                hash.update(id.to_le_bytes());
                            }
                        }
                        let baseline = reference.get_or_insert_with(|| ids.clone());
                        eprintln!("wave case={i} arm={arm} prompt={} generated={generated} calls={calls} peak={peak} ms={ms:.3} equal={} {:?}", prompt.len(), ids==*baseline, tok.decode(&[&[seed][..], &ids].concat(), true));
                        if !controls.is_fast() {
                            assert_eq!(ids, *baseline, "case={i}");
                        }
                    }
                }
                let digest = hash.finalize_reset();
                eprintln!("strict 320 tokens sha256={digest:x}");
                if let Some(expected) = prior {
                    assert_eq!(digest, expected);
                }
                prior = Some(digest);
            }
            if only.is_some() {
                return;
            }
            let prefix = "/// Return the larger of the two integers.\npub fn larger(a: i32, b: i32) -> i32 {";
            let prompt = tok.encode(prefix, true, true);
            for (arm, mode) in modes.into_iter().enumerate().skip(1) {
                engine.set_fast_mode(FastMode::Strict);
                engine.set_greedy_request(false, FastMode::Strict);
                engine.reset();
                let mut token = crate::sampling::argmax(engine.prefill(&prompt).unwrap());
                engine.resume_request(prompt.len(), 65);
                let mode = engine.greedy_controls(tok, &prompt, mode);
                engine.set_greedy_request(true, mode);
                engine.select_decode_mode(mode, false).unwrap();
                let mut ids = vec![token];
                while ids.len() < 65 {
                    if let Some((extra, winners)) = engine.decode_spec_argmax(token).unwrap() {
                        ids.extend(extra);
                        token = *winners.last().unwrap();
                    } else {
                        token = engine.decode_argmax(token).unwrap();
                    }
                    ids.push(token);
                    if tok.decode(&ids, true).contains("\n}") {
                        break;
                    }
                }
                eprintln!(
                    "rust arm={arm} {:?}",
                    format!("{prefix}{}", tok.decode(&ids, true))
                );
            }
        }
        let _activity = oxe_metal::InferenceActivity::begin();
        let target = std::env::var_os("OXE_TEST_MODEL").unwrap();
        let path = Path::new(&target);
        let tok = tokenizer::Tokenizer::from_gguf(path).unwrap();
        let draft = std::env::var_os("OXE_TEST_DRAFT");
        let head = draft.as_deref().map(Path::new);
        if std::env::var_os("OXE_MODEL_QWEN4").as_ref() == Some(&target) {
            let depth = match (head.is_some(), alternate) {
                (true, false) => 7,
                (true, true) => 5,
                (false, false) => 3,
                (false, true) => 4,
            };
            let engine = Qwen4Engine::open_with_dflash(
                path,
                5120,
                8,
                8,
                depth,
                &[],
                None,
                None,
                false,
                head,
            )
            .unwrap();
            assert!(engine.use_metal_steps());
            run(
                engine,
                &tok,
                false,
                false,
                only,
                alternate && only.is_some(),
            );
        } else {
            let threads: usize = std::env::var("OXE_TEST_THREADS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(8);
            let cpus: Vec<usize> = (0..threads.clamp(1, 8)).collect();
            let engine = crate::oxe_engine::OxeEngine::open_head(
                path,
                head,
                &cpus,
                None,
                512,
                5120,
                if head.is_some() { 15 } else { 3 },
            )
            .unwrap();
            let mini = engine.has_dspark_drafter();
            run(
                engine,
                &tok,
                alternate && mini,
                alternate && !mini,
                only,
                false,
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires resident Qwen4 weights on Metal"]
    fn native_metal_copy_abba() {
        use crate::engine::FastConfig;
        let target = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let path = Path::new(&target);
        let tokenizer = tokenizer::Tokenizer::from_gguf(path).unwrap();
        let mut engine = Qwen4Engine::open_with_mtp(path, 5120, 8, 8, 3, &[]).unwrap();
        assert!(engine.use_metal_steps());
        engine.set_strict_tokens(&crate::generate::collect_strict_tokens(&tokenizer));
        engine.set_token_lock_tiers(&crate::generate::build_token_lock_tiers(&tokenizer));
        let prompts = metal_route_prompts(&tokenizer);
        for (i, prompt) in prompts.iter().enumerate() {
            if !matches!(i, 0 | 1 | 3 | 4) {
                continue;
            }
            engine.set_greedy_request(false, FastMode::Strict);
            engine.set_fast_mode(FastMode::Strict);
            engine.reset();
            let seed = if i == 3 {
                assert_eq!(&prompts[2][..512], &prompt[..512]);
                engine.prefill(&prompt[..512]).unwrap();
                let saved = engine.snapshot().unwrap();
                engine.prefill(&prompts[2][512..]).unwrap();
                engine.restore(&saved).unwrap();
                crate::sampling::argmax(engine.prefill(&prompt[512..]).unwrap())
            } else {
                crate::sampling::argmax(engine.prefill(prompt).unwrap())
            };
            let saved = engine.snapshot().unwrap();
            for (label, mode) in [
                ("strict", FastMode::Strict),
                (
                    "fast",
                    FastMode::NearLossless(FastConfig::default_near_lossless()),
                ),
                ("turbo", FastMode::NearLossless(FastConfig::default_turbo())),
            ] {
                let mut baseline = None;
                for speculative in [false, true, true, false] {
                    engine.set_greedy_request(false, FastMode::Strict);
                    engine.set_fast_mode(FastMode::Strict);
                    engine.restore(&saved).unwrap();
                    engine.resume_request(prompt.len(), 64);
                    engine.set_fast_mode(mode);
                    engine.set_greedy_request(true, mode);
                    let mut token = seed;
                    let mut ids = Vec::with_capacity(64);
                    let mut calls = 0;
                    let start = std::time::Instant::now();
                    while ids.len() < 64 {
                        calls += 1;
                        let result = if speculative {
                            engine.decode_spec_argmax(token).unwrap()
                        } else {
                            None
                        };
                        if let Some((extra, winners)) = result {
                            ids.extend(extra);
                            token = *winners.last().unwrap();
                        } else {
                            token = engine.decode_argmax(token).unwrap();
                        }
                        ids.push(token);
                    }
                    let ms = start.elapsed().as_secs_f64() * 1000.;
                    assert_eq!(ids.len(), 64);
                    let reference = baseline.get_or_insert_with(|| ids.clone());
                    eprintln!("copy case={i} {label} spec={speculative} calls={calls} ms={ms:.3} equal={}", *reference==ids);
                    if label == "strict" {
                        assert_eq!(*reference, ids);
                    }
                }
                // Replay a known continuation to isolate the cost of verification
                // at perfect acceptance. No lookup or draft time in this measurement.
                if i == 4 && label == "strict" {
                    let ids = baseline.unwrap();
                    let input: Vec<_> = std::iter::once(seed)
                        .chain(ids.iter().copied())
                        .take(64)
                        .map(|t| t as i32)
                        .collect();
                    let mut hidden = vec![0.; engine.ctx.h_dim() * 25];
                    let mut winners = [0i32; 64];
                    let mut state = None;
                    for wide in [16, 25] {
                        for width in [1, wide, wide, 1] {
                            engine.restore(&saved).unwrap();
                            let start = std::time::Instant::now();
                            for (block, out) in input.chunks(width).zip(winners.chunks_mut(width)) {
                                engine
                                    .ctx
                                    .verify_argmax(block, 8, out, &mut hidden)
                                    .unwrap();
                                engine.ctx.commit(block.len()).unwrap();
                            }
                            let ms = start.elapsed().as_secs_f64() * 1000.;
                            assert_ne!(engine.ctx.metal_step_widths() & (1 << width), 0);
                            assert!(winners.iter().zip(&ids).all(|(&a, &b)| a as u32 == b));
                            let bytes = engine.ctx.save_recurrent();
                            assert!(*state.get_or_insert_with(|| bytes.clone()) == bytes);
                            eprintln!("perfect width={width} ms={ms:.3}");
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires resident Qwen4 weights on Metal"]
    fn native_metal_route_quality() {
        use crate::engine::FastConfig;
        fn log_z(row: &[f32]) -> f64 {
            assert!(row.iter().all(|x| x.is_finite()));
            let m = f64::from(row.iter().copied().fold(f32::NEG_INFINITY, f32::max));
            m + row
                .iter()
                .map(|&x| (f64::from(x) - m).exp())
                .sum::<f64>()
                .ln()
        }
        let target = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let path = Path::new(&target);
        let tokenizer = tokenizer::Tokenizer::from_gguf(path).unwrap();
        let mut engine = Qwen4Engine::open(path, 5120, 8, 8).unwrap();
        assert!(engine.use_metal_steps());
        engine.set_strict_tokens(&crate::generate::collect_strict_tokens(&tokenizer));
        engine.set_token_lock_tiers(&crate::generate::build_token_lock_tiers(&tokenizer));
        let prompts = metal_route_prompts(&tokenizer);
        for (i, prompt) in prompts.iter().enumerate() {
            engine.set_fast_mode(FastMode::Strict);
            engine.reset();
            let seed = if i == 3 {
                assert_eq!(&prompts[2][..512], &prompt[..512]);
                engine.prefill(&prompt[..512]).unwrap();
                let saved = engine.snapshot().unwrap();
                engine.prefill(&prompts[2][512..]).unwrap();
                engine.restore(&saved).unwrap();
                crate::sampling::argmax(engine.prefill(&prompt[512..]).unwrap())
            } else {
                crate::sampling::argmax(engine.prefill(prompt).unwrap())
            };
            let saved = engine.snapshot().unwrap();
            let mut reference = Vec::new();
            let mut inputs = vec![];
            for (label, mode) in [
                ("strict", FastMode::Strict),
                (
                    "fast",
                    FastMode::NearLossless(FastConfig::default_near_lossless()),
                ),
                ("turbo", FastMode::NearLossless(FastConfig::default_turbo())),
            ] {
                engine.set_fast_mode(FastMode::Strict);
                engine.restore(&saved).unwrap();
                engine.set_fast_mode(mode);
                let mut out = vec![seed];
                let start = std::time::Instant::now();
                for _ in 0..64 {
                    let token =
                        crate::sampling::argmax(engine.decode(*out.last().unwrap()).unwrap());
                    out.push(token);
                }
                let ms = start.elapsed().as_secs_f64() * 1000.;
                assert_ne!(engine.ctx.metal_step_widths() & 2, 0);
                eprintln!(
                    "case={i} {label} ms={ms:.3} {:?}",
                    tokenizer.decode(&out, true)
                );
                if label == "strict" {
                    inputs.extend_from_slice(&out[..16]);
                }
                engine.set_fast_mode(FastMode::Strict);
                engine.restore(&saved).unwrap();
                engine.set_fast_mode(mode);
                let mut kl = 0.;
                for (j, &id) in inputs.iter().enumerate() {
                    let q = engine.decode(id).unwrap();
                    let zq = log_z(q);
                    if label == "strict" {
                        reference.push(q.to_vec());
                    }
                    let p = &reference[j];
                    let zp = log_z(p);
                    assert_eq!(p.len(), q.len());
                    kl += p
                        .iter()
                        .zip(q)
                        .map(|(&a, &b)| {
                            let lp = f64::from(a) - zp;
                            lp.exp() * (lp - (f64::from(b) - zq))
                        })
                        .sum::<f64>();
                }
                eprintln!("case={i} {label} mean_kl={:.9}", kl / inputs.len() as f64);
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires resident Qwen4-35B, OXE_MODEL_QWEN4 and Metal"]
    fn native_metal_prompt_matches_plain_and_quiet_replay() {
        let path = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let path = Path::new(&path);
        let prompt: Vec<u32> = (42..196).collect();
        let bits = |row: &[f32]| {
            assert!(row.iter().all(|v| v.is_finite()));
            row.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        let mut plain = Qwen4Engine::open(path, 512, 8, 8).unwrap();
        assert!(qwen4exp::qwen4_experts::metal_qwen_enabled());
        let first = bits(plain.prefill(&prompt[..1]).unwrap());
        plain.reset();
        let expected = bits(plain.prefill(&prompt).unwrap());
        drop(plain);

        let mut native = Qwen4Engine::open_with_mtp(path, 512, 8, 8, 3, &[]).unwrap();
        assert!(bits(native.prefill(&prompt[..1]).unwrap()) == first);
        assert_eq!(native.n_past(), 1);
        native.reset();
        assert_eq!(bits(native.prefill(&prompt).unwrap()), expected);
        let capture = |engine: &Qwen4Engine| {
            let m = engine.mtp.as_ref().unwrap();
            let (start, ids, parents) = m.pending_catchup.as_ref().unwrap();
            assert_eq!((*start, ids.len()), (0, prompt.len()));
            assert_eq!(parents.len(), prompt.len() * m.h_dim);
            assert!(parents
                .chunks_exact(m.h_dim)
                .skip(1)
                .all(|row| row.iter().any(|&v| v != 0.0)));
            (bits(parents), bits(&m.pending_h))
        };
        let rows = capture(&native);
        native.reset();
        native.prefill_quiet(&prompt).unwrap();
        assert!(capture(&native) == rows);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires OXE_MODEL_QWEN4 and resident Metal"]
    fn native_metal_relaxed_tree_scores() {
        let path = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let mut engine = Qwen4Engine::open(Path::new(&path), 512, 8, 8).unwrap();
        engine.prefill(&(42..196).collect::<Vec<_>>()).unwrap();
        assert!(engine.use_metal_steps());
        engine.set_strict_greedy(true);
        let (prefix, state) = engine.ctx.save_compact().unwrap();
        let vocab = engine.logits.len();
        let mut row = vec![0.; vocab];
        let mut hidden = vec![0.; 16 * engine.ctx.h_dim()];
        let mut winners = [0; 16];
        let tokens: Vec<i32> = (196..212).collect();
        let parents = [-1, 0, 0, 2, 1, 1, 4, 6, 2, 4, 7, 5, 9, 8, 12, 12];
        for n in [1, 4, 8, 16] {
            let mut control = Vec::new();
            for (delta, tau, solo, edges, k) in [
                (0., 0., 0., 0, 3),
                (1., 0., 0., 0, 3),
                (1., 1., 1., 20, 3),
                (1., 1., 1., 2, 3),
                (1., 1., 1., 20, 6),
                (1., 1., 1., 2, 6),
                (1., 1., 1., 20, 4),
                (1., 1., 1., 2, 4),
            ] {
                engine.ctx.load_compact(&prefix, &state).unwrap();
                engine.ctx.set_verify_relax_v2(delta, 1., &[]);
                engine.ctx.set_moe_prune_v2(tau, solo, k, edges, edges);
                engine
                    .ctx
                    .verify_tree_argmax(&tokens[..n], &parents[..n], 8, &mut winners, &mut hidden)
                    .unwrap();
                assert_ne!(engine.ctx.metal_step_widths() & (1 << n), 0);
                let mut changed = false;
                for (i, &id) in winners[..n].iter().enumerate() {
                    engine.ctx.verify_copy_logits_row(i, &mut row).unwrap();
                    assert!(row.iter().all(|x| x.is_finite()));
                    if delta == 0. {
                        control.extend_from_slice(&row);
                        continue;
                    }
                    changed |= row != control[i * vocab..(i + 1) * vocab];
                    assert_eq!(id as u32, crate::sampling::argmax(&row));
                    assert_eq!(engine.ctx.verify_max_val(i), row[id as usize]);
                    let second = row
                        .iter()
                        .enumerate()
                        .filter(|&(j, _)| j != id as usize)
                        .map(|(_, &x)| x)
                        .fold(f32::NEG_INFINITY, f32::max);
                    assert_eq!(engine.ctx.verify_second_val(i), second);
                    for j in 1..n {
                        if parents[j] == i as i32 {
                            assert_eq!(engine.ctx.verify_cand_val(j), row[tokens[j] as usize]);
                        }
                    }
                }
                assert_eq!(changed, tau > 0. && edges < 20);
                engine.ctx.commit_tree(&[0]).unwrap();
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires OXE_MODEL_QWEN4, resident Metal and prewarm"]
    fn native_metal_progressive_head_bits() {
        use sha2::{Digest, Sha256};
        let path = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let mut engine = Qwen4Engine::open_with_mtp(Path::new(&path), 512, 8, 8, 3, &[]).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(90);
        while !engine.use_metal_steps() {
            assert!(
                std::time::Instant::now() < deadline,
                "resident steps unavailable"
            );
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let mut hash = Sha256::new();
        let mut record = |row: &[f32]| {
            for value in row {
                assert!(value.is_finite());
                hash.update(value.to_le_bytes());
            }
        };
        record(engine.prefill(&(42..196).collect::<Vec<_>>()).unwrap());
        let (prefix, checkpoint) = engine.ctx.save_compact().unwrap();
        let mut ids = vec![196];
        for _ in 1..8 {
            let row = engine.prefill(&[*ids.last().unwrap() as u32]).unwrap();
            record(row);
            ids.push(crate::sampling::argmax(row) as i32);
        }
        let vocab = engine.logits.len();
        let mut logits = vec![0.; 8 * vocab];
        let mut hidden = vec![0.; 8 * engine.ctx.h_dim()];
        let mut copied = vec![0.; vocab];
        let cert = std::env::var("OXE_METAL_CERT_HEAD").as_deref() == Ok("on");
        let early = !cert && std::env::var("OXE_METAL_HEAD_EARLY_STOP").as_deref() == Ok("1");
        engine.set_strict_greedy(true);
        if cert {
            engine.ctx.load_compact(&prefix, &checkpoint).unwrap();
            let winner = engine
                .ctx
                .decode_head_argmax(ids[0], 8, &mut copied)
                .unwrap()
                .unwrap();
            assert_eq!(winner, ids[1] as u32);
            engine.ctx.verify_copy_logits_row(0, &mut copied).unwrap();
            engine.ctx.load_compact(&prefix, &checkpoint).unwrap();
            let dense = engine.prefill(&[ids[0] as u32]).unwrap();
            assert!(copied
                .iter()
                .zip(dense)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        for case in 0..4 {
            let mut tokens = ids.clone();
            let mut parents = [-1, 0, 1, 2, 3, 4, 5, 6];
            let mut mask = 0xff;
            if case < 2 {
                tokens[case + 1] = (tokens[case + 1] + 1) % vocab as i32;
                mask = 3;
            } else if case == 3 {
                parents = [-1, 0, 0, 1, 2, 1, 4, 6];
                tokens = vec![
                    ids[0],
                    (ids[1] + 1) % vocab as i32,
                    ids[1],
                    300,
                    ids[2],
                    400,
                    ids[3],
                    ids[4],
                ];
                mask = 0xd7;
            }
            engine.ctx.load_compact(&prefix, &checkpoint).unwrap();
            engine
                .ctx
                .verify_tree(&tokens, &parents, 8, &mut logits, &mut hidden)
                .unwrap();
            record(&logits);
            engine.ctx.commit_tree(&[0]).unwrap();
            engine.ctx.load_compact(&prefix, &checkpoint).unwrap();
            let mut winners = [0; 8];
            if case == 3 {
                engine
                    .ctx
                    .verify_tree_argmax(&tokens, &parents, 8, &mut winners, &mut hidden)
                    .unwrap();
            } else {
                engine
                    .ctx
                    .verify_argmax(&tokens, 8, &mut winners, &mut hidden)
                    .unwrap();
            }
            for (i, (&winner, row)) in winners.iter().zip(logits.chunks_exact(vocab)).enumerate() {
                let result = engine.ctx.verify_copy_logits_row(i, &mut copied);
                if early && mask & (1 << i) == 0 {
                    assert_eq!(winner, -1);
                    assert!(result.is_err());
                } else {
                    result.unwrap();
                    assert_eq!(winner as u32, crate::sampling::argmax(row));
                    assert!(copied
                        .iter()
                        .zip(row)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
            if case == 3 {
                engine.ctx.commit_tree(&[0, 2, 4, 6, 7]).unwrap();
            } else {
                engine
                    .ctx
                    .commit(if case == 2 { 8 } else { case + 1 })
                    .unwrap();
            }
            record(engine.prefill(&[4242]).unwrap());
        }
        eprintln!("progressive logits sha256={:x}", hash.finalize());
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires resident Qwen4-35B, OXE_MODEL_QWEN4 and Metal"]
    fn native_metal_window_rejection_replays_full_logits() {
        let path = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let mut engine = Qwen4Engine::open_with_mtp(Path::new(&path), 512, 8, 8, 3, &[]).unwrap();
        let prompt: Vec<u32> = (42..196).collect();
        let ids: Vec<i32> = (196..221).collect();
        let vocab = engine.logits.len();
        let mut logits = vec![f32::NAN; vocab * ids.len()];
        let mut hidden = vec![f32::NAN; engine.ctx.h_dim() * ids.len()];
        let mut reference = Vec::with_capacity(logits.len());
        engine.prefill(&prompt).unwrap();
        // Graph tracing changes Qwen4 fusion selection. Both arms must
        // run the normal executor with identical graph and prompt settings.
        let (prefix, checkpoint) = engine.ctx.save_compact().unwrap();
        for &id in &ids {
            reference.extend_from_slice(engine.prefill(&[id as u32]).unwrap());
        }
        assert!(reference.iter().all(|v| v.is_finite()));
        let _pause = engine._experts.as_ref().map(|e| e.pause_prewarm());
        let mut failures = Vec::new();
        let metal_steps = engine.use_metal_steps();
        if std::env::var_os("OXE_METAL_QWEN_STEP").is_none() {
            assert!(
                metal_steps,
                "eligible resident model should default to Metal steps"
            );
        }
        assert_eq!(engine.state_id().unwrap().contains(":step-v2"), metal_steps);
        let widths = (2..=25).filter(|w| metal_steps || [2, 4, 8, 16, 25].contains(w));
        for width in widths {
            engine.ctx.load_compact(&prefix, &checkpoint).unwrap();
            engine
                .ctx
                .verify(&ids[..width], 8, &mut logits, &mut hidden)
                .unwrap();
            let winner = |row: &[f32]| {
                assert!(row.iter().all(|v| v.is_finite()));
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0
            };
            for (row, (actual, plain)) in logits[..width * vocab]
                .chunks_exact(vocab)
                .zip(reference.chunks_exact(vocab))
                .enumerate()
            {
                if metal_steps && actual != plain {
                    failures.push(format!("width {width} full logits row {row}"));
                }
                if winner(actual) != winner(plain) {
                    failures.push(format!("width {width} greedy row {row}"));
                }
            }
            engine.ctx.commit(width).unwrap();
            let keep = width / 2;
            engine.ctx.rewind(keep).unwrap();
            let state = engine.ctx.save_recurrent();
            engine
                .ctx
                .verify(&ids[keep..keep + 1], 8, &mut logits, &mut hidden)
                .unwrap();
            let replay = logits[..vocab].to_vec();
            engine.ctx.commit(1).unwrap();

            // Re-evaluate the identical window and commit only its accepted prefix.
            // This exercises both recurrent banks and the convolution histories.
            engine.ctx.load_compact(&prefix, &checkpoint).unwrap();
            engine
                .ctx
                .verify(&ids[..width], 8, &mut logits, &mut hidden)
                .unwrap();
            engine.ctx.commit(keep).unwrap();
            let direct = engine.ctx.save_recurrent();
            assert_eq!(state.0, direct.0);
            assert_eq!(state.1.len(), direct.1.len());
            if let Some(offset) = state.1.iter().zip(&direct.1).position(|(a, b)| a != b) {
                failures.push(format!("width {width} recurrent byte {offset}"));
            }
            engine
                .ctx
                .verify(&ids[keep..keep + 1], 8, &mut logits, &mut hidden)
                .unwrap();
            assert!(replay.iter().all(|v| v.is_finite()));
            if let Some(offset) = replay
                .iter()
                .zip(&logits[..vocab])
                .position(|(a, b)| a.to_bits() != b.to_bits())
            {
                failures.push(format!("width {width} replay logit {offset}"));
            }
            engine.ctx.commit(1).unwrap();
        }
        if metal_steps {
            // Keep the banks live across consecutive submissions. Rejected
            // suffixes must never leak across the command buffer boundary.
            engine.ctx.load_compact(&prefix, &checkpoint).unwrap();
            let mut start = 0;
            for (width, keep) in [(4, 2), (6, 3), (12, 8), (12, 12)] {
                let end = start + width;
                engine
                    .ctx
                    .verify(&ids[start..end], 8, &mut logits, &mut hidden)
                    .unwrap();
                assert!(
                    logits[..width * vocab] == reference[start * vocab..end * vocab],
                    "resident window {start}..{end}"
                );
                engine.ctx.commit(keep).unwrap();
                start += keep;
            }

            // The noncontiguous path crosses a four-token QSA pool.
            // Poison the other branch and check every selected row, then
            // export, rewind and continue from the compacted journal.
            for poison in [300, 400] {
                engine.ctx.load_compact(&prefix, &checkpoint).unwrap();
                let tree = [196, poison, 197, poison + 1, 198, 199];
                let parents = [-1, 0, 0, 1, 2, 4];
                let path = [0, 2, 4, 5];
                engine
                    .ctx
                    .verify_tree(&tree, &parents, 8, &mut logits, &mut hidden)
                    .unwrap();
                for (depth, &node) in path.iter().enumerate() {
                    let start = node as usize * vocab;
                    assert!(
                        logits[start..start + vocab]
                            == reference[depth * vocab..(depth + 1) * vocab],
                        "tree row {node}"
                    );
                }
                engine.ctx.commit_tree(&path).unwrap();
                let _ = engine.ctx.save_compact().unwrap();
                engine.ctx.rewind(3).unwrap();
                engine
                    .ctx
                    .verify(&ids[3..5], 8, &mut logits, &mut hidden)
                    .unwrap();
                assert!(logits[..2 * vocab] == reference[3 * vocab..5 * vocab]);
                engine.ctx.commit(2).unwrap();
            }
            assert_eq!(engine.ctx.metal_step_widths(), (1 << 26) - 2);
        } else {
            assert_eq!(engine.ctx.metal_step_widths(), 0);
        }
        assert!(failures.is_empty(), "{failures:?}");
    }

    #[test]
    fn qwen4_recurrent_reuse_overwrites_evicted_point() {
        let Some(path) = std::env::var_os("OXE_MODEL_QWEN4") else {
            return;
        };
        let mut engine = Qwen4Engine::open(Path::new(&path), 256, 4, 6).unwrap();
        engine.prefill(&[42, 126, 819, 2048]).unwrap();
        let mut old = engine.snapshot().unwrap();
        let storage = old.rec.as_ptr();
        old.rec.fill(0xa5);
        engine.prefill(&[69]).unwrap();
        let reused = engine.snapshot_reuse(old).unwrap();
        assert_eq!(reused.rec.as_ptr(), storage);
        let fresh = engine.snapshot().unwrap();
        assert_eq!(reused.pos, fresh.pos);
        assert_eq!(reused.toks, fresh.toks);
        assert_eq!(reused.mtp, fresh.mtp);
        assert!(reused.rec == fresh.rec);
        drop(fresh);
        let next = engine.prefill(&[126]).unwrap().to_vec();
        engine.restore(&reused).unwrap();
        assert!(engine.pending_history);
        assert!(engine
            .prefill(&[126])
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .eq(next.iter().map(|x| x.to_bits())));
    }

    #[test]
    fn qwen4_compact_state_roundtrip() {
        let Some(path) = std::env::var_os("OXE_MODEL_QWEN4") else {
            return;
        };
        let path = Path::new(&path);
        let mut original = Qwen4Engine::open(path, 256, 4, 6).unwrap();
        original.prefill(&[42, 126, 819, 2048]).unwrap();
        let checkpoint = original.save_state_vec().unwrap();
        assert_eq!(original.state_size_hint(), checkpoint.len());
        let checkpoint_logits: Vec<u32> = original.logits.iter().map(|v| v.to_bits()).collect();
        let next_logits: Vec<u32> = original
            .prefill(&[69])
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        drop(original);

        let mut restored = Qwen4Engine::open(path, 256, 4, 6).unwrap();
        assert!(restored.load_state(&mut &checkpoint[..], 257).is_err());
        assert!(restored.load_state(&mut &checkpoint[..8], 4).is_err());
        let mut malformed = checkpoint.clone();
        malformed.push(b'M');
        assert!(restored.load_state(&mut &malformed[..], 4).is_err());
        assert_eq!(restored.n_past(), 0);
        restored.load_state(&mut &checkpoint[..], 4).unwrap();
        assert_eq!(restored.n_past(), 4);
        assert!(restored
            .logits
            .iter()
            .map(|v| v.to_bits())
            .eq(checkpoint_logits));
        assert!(restored
            .prefill(&[69])
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .eq(next_logits));
    }

    #[test]
    fn explicit_dflash2_depth_chains_bounded_blocks() {
        assert_eq!(dflash2_depth(None), 7);
        assert_eq!(dflash2_limits(7, 7, ""), (7, false));
        assert_eq!(dflash2_limits(3, 7, "on"), (3, true));
        assert_eq!(dflash2_limits(10, 7, ""), (10, true));
        assert_eq!(dflash2_limits(15, 7, "off"), (7, false));
        assert_eq!(dflash2_limits(usize::MAX, 7, ""), (15, true));
        for depth in 8..=15 {
            assert_eq!(requested_chain_cap(depth, 7, 16, 0.8), Some(depth + 1));
        }
        assert_eq!(requested_chain_cap(15, 7, 10, 0.8), Some(10));
        assert_eq!(requested_chain_cap(15, 7, 8, 0.8), None);
        assert_eq!(requested_chain_cap(15, 7, 16, 0.1), None);
        assert_eq!(requested_chain_cap(7, 7, 16, 0.8), None);
    }

    #[test]
    fn dflash2_prompt_tail_slice_trims_to_sliding_window() {
        let tap_dim = 4usize;
        let taps: Vec<f32> = (0..10 * tap_dim).map(|i| i as f32).collect();
        // Within sliding window: keep entire slice & start position.
        let (s1, st1, n1) = slice_dflash_prompt_tail(&taps, 100, 10, tap_dim, 16);
        assert_eq!((st1, n1), (100, 10));
        assert_eq!(s1, &taps[..]);
        // Exceeding sliding window: keep exact trailing `sliding_window` tokens.
        let (s2, st2, n2) = slice_dflash_prompt_tail(&taps, 100, 10, tap_dim, 4);
        assert_eq!((st2, n2), (106, 4));
        assert_eq!(s2, &taps[6 * tap_dim..]);
    }

    #[test]
    fn qwen4_warm_hint_wire_roundtrip_and_validation() {
        let pairs = vec![(0u16, 42u16), (1, 7), (39, 255), (12, 0)];
        let bytes = warm_hint_bytes(&pairs);
        assert_eq!(read_warm_hint_bytes(&bytes).unwrap(), pairs);
        // Reject bad magic, truncated buffer, trailing byte, and out-of-range layer/expert.
        assert!(read_warm_hint_bytes(b"NOPE\x00\x00\x00\x00").is_err());
        assert!(read_warm_hint_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(read_warm_hint_bytes(&trailing).is_err());
        let bad_layer = warm_hint_bytes(&[(qwen4exp::qwen4_experts::LAYERS as u16, 0)]);
        assert!(read_warm_hint_bytes(&bad_layer).is_err());
        let bad_expert = warm_hint_bytes(&[(0, qwen4exp::qwen4_experts::EXPERTS as u16)]);
        assert!(read_warm_hint_bytes(&bad_expert).is_err());
    }

    #[test]
    fn qwen4_segmented_snap_roundtrip_and_state_store_e2e() {
        use crate::state_store::{
            chain, snap_key, Identity, Manifest, Plan, SnapRef, StateStore, BLOCK,
        };

        // 1. Direct wire roundtrip for NoMtp, Unsynced, and Compact MTP snapshot payloads.
        let rec = vec![0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC];
        let toks = vec![10u32, 20, 30, 40];
        let mut buf = Vec::new();
        write_qwen4_snap(&mut buf, 4, &rec, &toks, Qwen4SnapMtp::None).unwrap();
        let (r_rec, r_toks, r_mtp) =
            read_qwen4_snap(&mut &buf[..], 4, rec.len(), 1000, None, None).unwrap();
        assert_eq!(r_rec, rec);
        assert_eq!(r_toks, toks);
        assert!(r_mtp.is_none());
        // Position mismatch and bad magic must fail cleanly before allocation.
        assert!(read_qwen4_snap(&mut &buf[..], 5, rec.len(), 1000, None, None).is_err());
        let mut bad = buf.clone();
        bad[0] ^= 0xFF;
        assert!(read_qwen4_snap(&mut &bad[..], 4, rec.len(), 1000, None, None).is_err());

        let mtp_blob = vec![0xABu8; 32];
        let mtp_h = vec![1.25f32, -0.5, 3.5, 0.0];
        let mut mbuf = Vec::new();
        write_qwen4_snap(
            &mut mbuf,
            4,
            &rec,
            &toks,
            Qwen4SnapMtp::Compact(&mtp_blob, &mtp_h),
        )
        .unwrap();
        let (mr_rec, mr_toks, mr_mtp) =
            read_qwen4_snap(&mut &mbuf[..], 4, rec.len(), 1000, Some(4), Some(32)).unwrap();
        assert_eq!(mr_rec, rec);
        assert_eq!(mr_toks, toks);
        let (got_mb, got_h) = mr_mtp.unwrap();
        assert_eq!(got_mb, mtp_blob);
        assert_eq!(
            got_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            mtp_h.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );

        // 2. End-to-end 256-token StateStore save + restore exercising Qwen4's exact `Q4S1` snap
        // format across 2 full 256-token blocks + a 91-token partial block (pos = 603).
        struct SegMockQwen4 {
            kv: Vec<[u8; 16]>,
            rec: Vec<u8>,
            toks: Vec<u32>,
            logits: Vec<f32>,
        }
        struct SegMockSnap {
            pos: usize,
            rec: Vec<u8>,
            toks: Vec<u32>,
        }
        impl SegMockQwen4 {
            fn new() -> Self {
                Self {
                    kv: vec![[0u8; 16]; 1024],
                    rec: vec![0u8; 32],
                    toks: Vec::new(),
                    logits: vec![0.0; 128],
                }
            }
            fn step(&mut self, t: u32) {
                let p = self.toks.len();
                for (i, b) in self.kv[p].iter_mut().enumerate() {
                    *b = ((t as usize).wrapping_mul(31).wrapping_add(p * 7 + i)) as u8;
                }
                for (i, b) in self.rec.iter_mut().enumerate() {
                    *b = b.wrapping_add(((t as u8).wrapping_mul(13)).wrapping_add(i as u8));
                }
                self.toks.push(t);
                let next = ((self.rec[0] as usize) ^ (self.kv[p][0] as usize)) % self.logits.len();
                self.logits.fill(0.0);
                self.logits[next] = 10.0;
            }
        }
        impl Engine for SegMockQwen4 {
            type Snapshot = SegMockSnap;
            fn n_ctx(&self) -> usize {
                1024
            }
            fn n_vocab(&self) -> usize {
                128
            }
            fn n_past(&self) -> usize {
                self.toks.len()
            }
            fn reset(&mut self) {
                self.kv.fill([0u8; 16]);
                self.rec.fill(0);
                self.toks.clear();
            }
            fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
                for &t in tokens {
                    self.step(t);
                }
                Ok(&self.logits)
            }
            fn snapshot(&mut self) -> Result<SegMockSnap> {
                Ok(SegMockSnap {
                    pos: self.toks.len(),
                    rec: self.rec.clone(),
                    toks: self.toks.clone(),
                })
            }
            fn restore(&mut self, s: &SegMockSnap) -> Result<()> {
                self.rec.clone_from(&s.rec);
                self.toks.clone_from(&s.toks);
                Ok(())
            }
            fn state_id(&self) -> Option<String> {
                Some("qwen4-seg-mock-v1".into())
            }
            fn kv_row_bytes(&self) -> usize {
                16
            }
            fn kv_rows_save(&mut self, a: usize, b: usize, w: &mut dyn Write) -> Result<()> {
                for row in &self.kv[a..b] {
                    w.write_all(row).map_err(state_io_error)?;
                }
                Ok(())
            }
            fn kv_rows_load(&mut self, a: usize, b: usize, r: &mut dyn Read) -> Result<()> {
                for row in &mut self.kv[a..b] {
                    r.read_exact(row).map_err(state_io_error)?;
                }
                Ok(())
            }
            fn snap_save(&mut self, s: &SegMockSnap, w: &mut dyn Write) -> Result<()> {
                write_qwen4_snap(w, s.pos, &s.rec, &s.toks, Qwen4SnapMtp::None)
            }
            fn snap_load(&mut self, r: &mut dyn Read, n_pos: usize) -> Result<()> {
                let (rec, toks, _) =
                    read_qwen4_snap(r, n_pos, self.rec.len(), self.n_vocab(), None, None)?;
                self.rec = rec;
                self.toks = toks;
                Ok(())
            }
        }

        let dir = std::env::temp_dir().join(format!("oxe-qwen4-seg-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let id = Identity::new(
            "sha256:qwen4mock",
            "qwen4-seg-mock-v1",
            256,
            "qwen4",
            "b",
            false,
        );
        let mut st = StateStore::open(&dir, id, 1 << 30, 3600, true).unwrap();
        st.min_free_bytes = 0;
        st.min_mem_bytes = 0;

        let prompt: Vec<u32> = (0..603).map(|i| ((i * 17 + 5) % 128) as u32).collect();
        let mut src = SegMockQwen4::new();
        src.prefill(&prompt).unwrap();
        let hs = chain(&st.ident.hash, &prompt);
        let mut scratch = Vec::new();
        let blocks: Vec<(String, String)> = (0..prompt.len() / BLOCK)
            .map(|i| {
                (
                    hs[i].clone(),
                    st.write_block(&mut src, &hs[i], i, &mut scratch).unwrap(),
                )
            })
            .collect();
        let sk = snap_key(&st.ident.hash, &hs, &prompt, prompt.len());
        let (sc, sb) = st.write_snap(&mut src, &sk, prompt.len(), None).unwrap();
        let snap_ref = SnapRef {
            pos: prompt.len(),
            class: "head".into(),
            key: sk,
            c: sc,
            clean: true,
            bytes: sb,
        };
        st.put_manifest(Manifest {
            sid: "a".repeat(32),
            hint: None,
            owners: vec![],
            created: 0,
            access_seq: 0,
            atime: crate::state_store::now_s(),
            n_tokens: prompt.len(),
            blocks: blocks.clone(),
            snaps: vec![snap_ref.clone()],
        })
        .unwrap();

        let want_next: Vec<u32> = src
            .prefill(&[77])
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        let mut dst = SegMockQwen4::new();
        dst.prefill(&[1, 2, 3, 4, 5]).unwrap(); // dirty prior state
        st.load(
            &mut dst,
            &Plan {
                sid: "a".repeat(32),
                blocks,
                snap: snap_ref,
            },
        )
        .unwrap();
        assert_eq!(dst.n_past(), prompt.len());
        assert_eq!(&dst.kv[..prompt.len()], &src.kv[..prompt.len()]);
        assert_eq!(dst.toks, prompt);
        let got_next: Vec<u32> = dst
            .prefill(&[77])
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(got_next, want_next);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4_segmented_state_store_live_roundtrip() {
        let Some(path) = std::env::var_os("OXE_MODEL_QWEN4") else {
            return;
        };
        let path = Path::new(&path);
        let mut original = Qwen4Engine::open(path, 512, 4, 6).unwrap();
        let rb = original.kv_row_bytes();
        assert!(rb > 0, "Qwen4Engine must expose positive kv_row_bytes()");
        let prompt: Vec<u32> = (0..265).map(|i| (42 + i * 7) as u32).collect();
        original.prefill(&prompt).unwrap();
        let mut blk0 = Vec::new();
        let mut part = Vec::new();
        let mut snap = Vec::new();
        original.kv_rows_save(0, 256, &mut blk0).unwrap();
        original.kv_rows_save(256, prompt.len(), &mut part).unwrap();
        original.snap_save_live(&mut snap).unwrap();
        assert_eq!(blk0.len(), 256 * rb);
        assert_eq!(part.len(), (prompt.len() - 256) * rb);
        let want_logits: Vec<u32> = original
            .prefill(&[69])
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        drop(original);

        let mut restored = Qwen4Engine::open(path, 512, 4, 6).unwrap();
        restored.kv_rows_load(0, 256, &mut &blk0[..]).unwrap();
        restored
            .kv_rows_load(256, prompt.len(), &mut &part[..])
            .unwrap();
        restored.snap_load(&mut &snap[..], prompt.len()).unwrap();
        assert_eq!(restored.n_past(), prompt.len());
        let got_logits: Vec<u32> = restored
            .prefill(&[69])
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_eq!(got_logits, want_logits);
    }

    #[test]
    #[ignore = "requires local Qwen4-35B-A3B-UD-Q4_K_S and Qwen4-35B-A3B-DFlash2-BF16 GGUFs"]
    fn real_qwen4_dflash2_lossless_parity_speed_and_rss() {
        let target_path = std::env::var("OXE_MODEL_QWEN4").unwrap_or_else(|_| {
            "/mnt/data/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
                .to_string()
        });
        let draft_path = std::env::var("OXE_DFLASH2_MODEL").unwrap_or_else(|_| {
            "/mnt/data/models/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf"
                .to_string()
        });
        let n_ctx: usize = std::env::var("OXE_TEST_CTX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(4096);
        let n_gen: usize = std::env::var("OXE_TEST_NGEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(64);
        let threads: usize = std::env::var("OXE_TEST_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);

        #[cfg(target_os = "macos")]
        let read_vmrss_gib = || {
            sched::process_rss_bytes(std::process::id()).unwrap_or(0) as f64 / (1u64 << 30) as f64
        };
        #[cfg(target_os = "linux")]
        let read_vmrss_gib = || -> f64 {
            let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
            for line in s.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse::<f64>().ok())
                    {
                        return kb / (1024.0 * 1024.0);
                    }
                }
            }
            0.0
        };

        let tok = tokenizer::Tokenizer::from_gguf(&target_path).expect("load tokenizer");

        let prompts: [(&str, &str); 3] = [
            (
                "prose",
                "<|im_start|>user\nExplain how speculative decoding with a draft model achieves lossless acceleration in large language models in one clear technical paragraph.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
            ),
            (
                "code",
                "<|im_start|>user\nWrite a clean Rust implementation of an LRU cache with get and put methods using HashMap and Vec.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
            ),
            (
                "edit",
                "<|im_start|>user\nRefactor this Rust function to add bounds checking and return Result<usize, &'static str> instead of panicking:\n```rust\nfn sum_range(xs: &[usize], start: usize, end: usize) -> usize {\n    let mut total = 0;\n    for i in start..end {\n        total += xs[i];\n    }\n    total\n}\n```<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
            ),
        ];
        let prompt_toks: Vec<(&str, Vec<u32>)> = prompts
            .iter()
            .map(|&(name, text)| (name, tok.encode(text, false, true)))
            .collect();

        // 1. Run DFlash2 speculative engine first (and measure RSS + residency).
        let mut eng_df = Qwen4Engine::open_with_dflash(
            Path::new(&target_path),
            n_ctx,
            threads,
            threads,
            7,
            &[],
            None,
            None,
            false,
            Some(Path::new(&draft_path)),
        )
        .expect("open Qwen4 + DFlash2");
        let rss_after_open = read_vmrss_gib();
        eprintln!(
            "DFlash2 open: ctx={n_ctx} threads={threads} residency={:?} VmRSS={rss_after_open:.2} GiB",
            eng_df.expert_residency()
        );

        let mut df_outputs: Vec<Vec<u32>> = Vec::new();
        let mut df_total_toks = 0usize;
        let mut df_total_s = 0.0f64;

        for (name, ptoks) in &prompt_toks {
            eng_df.reset();
            let logits = eng_df.prefill(ptoks).expect("dflash2 prefill");
            let mut cur = crate::sampling::argmax(logits);
            let mut gen = vec![cur];
            let s0 = eng_df.dflash2_stats().unwrap();
            let t0 = std::time::Instant::now();
            while gen.len() < n_gen {
                let (extra, g_out) = eng_df
                    .decode_spec_argmax(cur)
                    .expect("dflash2 decode_spec_argmax")
                    .expect("dflash2 spec active");
                for &t in &extra {
                    if gen.len() < n_gen {
                        gen.push(t);
                    }
                }
                let last_g = *g_out.last().unwrap();
                if gen.len() < n_gen {
                    gen.push(last_g);
                }
                cur = last_g;
            }
            let dt = t0.elapsed().as_secs_f64();
            let s1 = eng_df.dflash2_stats().unwrap();
            let steps = s1.steps - s0.steps;
            let sam_steps = s1.sam_steps - s0.sam_steps;
            let bypass_steps = (s1.guard_bypass_steps - s0.guard_bypass_steps)
                + (s1.guard_cal_plain_steps - s0.guard_cal_plain_steps);
            let neural_steps = steps.saturating_sub(sam_steps + bypass_steps).max(1);
            let drafted = s1.drafted - s0.drafted;
            let accepted = s1.accepted - s0.accepted;
            let draft_ms = (s1.draft_s - s0.draft_s) * 1e3 / neural_steps as f64;
            let verify_ms = (s1.verify_s - s0.verify_s) * 1e3 / steps.max(1) as f64;
            let mean_acc = accepted as f64 / steps.max(1) as f64;
            let tps = (gen.len() - 1) as f64 / dt;
            eprintln!(
                "  [DFlash2 {name:5}] gen={} steps={steps} (sam={sam_steps}) drafted={drafted} accepted={accepted} mean_acc={mean_acc:.2} draft={draft_ms:.2}ms verify={verify_ms:.2}ms drops={} active/plan={:.2}/{:.2} => {tps:.1} tok/s",
                gen.len(),
                s1.dropped_steps - s0.dropped_steps,
                (s1.total_lanes_active - s0.total_lanes_active) as f64 / steps.max(1) as f64,
                (s1.total_lanes_planned - s0.total_lanes_planned) as f64 / steps.max(1) as f64,
            );
            df_total_toks += gen.len() - 1;
            df_total_s += dt;
            df_outputs.push(gen);
        }
        let rss_peak_df = read_vmrss_gib();
        eprintln!(
            "DFlash2 AGGREGATE: {:.1} tok/s | VmRSS={rss_peak_df:.2} GiB",
            df_total_toks as f64 / df_total_s
        );
        drop(eng_df);

        // 2. Run plain autoregressive Qwen4 baseline (spec_depth=0) and verify 100% greedy parity!
        if std::env::var("OXE_SKIP_PLAIN").ok().as_deref() != Some("1") {
            let mut eng_plain = Qwen4Engine::open_with_dflash(
                Path::new(&target_path),
                n_ctx,
                threads,
                threads,
                0,
                &[],
                None,
                None,
                false,
                None,
            )
            .expect("open plain Qwen4");
            let mut plain_total_toks = 0usize;
            let mut plain_total_s = 0.0f64;
            for ((name, ptoks), df_gen) in prompt_toks.iter().zip(df_outputs.iter()) {
                eng_plain.reset();
                let logits = eng_plain.prefill(ptoks).expect("plain prefill");
                let mut cur = crate::sampling::argmax(logits);
                let mut gen = vec![cur];
                let t0 = std::time::Instant::now();
                while gen.len() < n_gen {
                    let lg = eng_plain.prefill(&[cur]).expect("plain step");
                    cur = crate::sampling::argmax(lg);
                    gen.push(cur);
                }
                let dt = t0.elapsed().as_secs_f64();
                let tps = (gen.len() - 1) as f64 / dt;
                eprintln!(
                    "  [Plain   {name:5}] gen={} => {tps:.1} tok/s | parity={}",
                    gen.len(),
                    if &gen == df_gen {
                        "100% EXACT"
                    } else {
                        "MISMATCH"
                    }
                );
                assert_eq!(
                    df_gen, &gen,
                    "Qwen4 DFlash2 greedy parity FAILED on prompt {name}!"
                );
                plain_total_toks += gen.len() - 1;
                plain_total_s += dt;
            }
            let plain_tps = plain_total_toks as f64 / plain_total_s;
            let df_tps = df_total_toks as f64 / df_total_s;
            eprintln!(
                "SUMMARY: Plain={plain_tps:.1} tok/s -> DFlash2={df_tps:.1} tok/s ({:.2}x speedup) | VmRSS={rss_peak_df:.2} GiB",
                df_tps / plain_tps
            );
        }
    }

    #[test]
    fn cascade_caps_all_apple_pins_and_any_dual_head() {
        for pin in [0, 1, 3, 4, 5, 15, usize::MAX] {
            assert_eq!(mtp_limit(pin, false, true), pin.min(3));
            assert_eq!(mtp_limit(pin, true, false), pin.min(3));
            assert_eq!(mtp_limit(pin, true, true), pin.min(3));
        }
        assert_eq!(
            metal_mtp_plan(5, 5, 16, false, &[1., 0., 0., 0., 0., 0., 0., 0.]),
            (3, false)
        );
    }

    #[test]
    fn cascade_switches_keep_exact_target_parents_and_discard_cancelled_work() {
        // A branching target path (0, 3, 4, 6) and a linear blk.40 path.
        // Poison all unselected siblings. Exercise every acceptance frontier
        // and every legal rewind before switching in each direction.
        let hidden = [10., -1., -2., 20., 30., -3., 40.];
        for first_mtp in [false, true] {
            for accepted in 0..=3 {
                for keep in 1..=accepted + 1 {
                    let mut m = Qwen4Mtp::new(1, 3, 3);
                    let mut win = SpecRewindWindow::new();
                    let n = accepted + 1;
                    let (path, h): (&[i32], &[f32]) = if first_mtp {
                        (&[0, 1, 2, 3], &[10., 20., 30., 40.])
                    } else {
                        (&[0, 3, 4, 6], &hidden)
                    };
                    m.pending_h[0] = 5.;
                    m.commit_path(8, &[1, 2, 3, 4][..n], &path[..n], h, first_mtp);
                    win.record_commit(n, path);
                    if let Some((drop_n, node)) = win.plan_rewind(keep) {
                        assert!(m.trim_deferred(8 + n, drop_n));
                        m.pending_h[0] = h[node];
                        win.complete_rewind(keep);
                    }
                    let skip = usize::from(first_mtp);
                    if keep > skip {
                        let (p, ids, hh) = m.pending_catchup.as_ref().unwrap();
                        assert_eq!(*p, 8 + skip);
                        assert_eq!(ids, &[1, 2, 3, 4][skip..keep]);
                        assert_eq!(hh, &[5., 10., 20., 30.][skip..keep]);
                    } else {
                        assert!(m.pending_catchup.is_none());
                    }
                    assert_eq!(m.pending_h, [10. * keep as f32]);
                    // The next MTP root consumes the pending exact queue.
                    if !first_mtp {
                        m.pending_catchup.take();
                    }
                    m.commit_path(8 + keep, &[8, 9], &[0, 1], &[50., 60.], !first_mtp);
                    let (_, ids, hh) = m.pending_catchup.as_ref().unwrap();
                    assert_eq!(ids.last(), Some(&9));
                    assert_eq!(hh.last(), Some(&50.));
                    if first_mtp {
                        assert_eq!(hh[hh.len() - 2], 10. * keep as f32);
                    }
                    m.invalidate();
                    assert!(!m.synced && m.pending_catchup.is_none());
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "requires Qwen4, DFlash2 and OXE_DFLASH2_MTP_CASCADE=1"]
    fn real_cascade_switch_rewind_cancel_strict_ids() {
        let model = std::env::var_os("OXE_MODEL_QWEN4").unwrap();
        let draft = std::env::var_os("OXE_DFLASH2_MODEL").unwrap();
        let path = Path::new(&model);
        let prompt = tokenizer::Tokenizer::from_gguf(path).unwrap().encode(
            "<|im_start|>user\nImplement a circular queue with tests in Rust.<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n```rust\n", false, true);
        let mut e = Qwen4Engine::open_with_dflash(
            path,
            512,
            8,
            8,
            7,
            &[],
            None,
            None,
            false,
            Some(Path::new(&draft)),
        )
        .unwrap();
        e.set_strict_greedy(true);
        assert_eq!(e.mtp.as_ref().unwrap().max_depth, 3);
        let mut ids = vec![crate::sampling::argmax(e.prefill(&prompt).unwrap())];
        for _ in 0..100 {
            ids.push(e.decode_argmax(*ids.last().unwrap()).unwrap());
        }
        // Disable copies here so both neural arms must take real turns.
        e.dflash2.as_mut().unwrap().sam_enabled = false;
        for first_mtp in [false, true] {
            e.reset();
            assert_eq!(crate::sampling::argmax(e.prefill(&prompt).unwrap()), ids[0]);
            let mut pos = 0;
            let mut counts = [[0; 3]; 2];
            let mut transitions = [0; 2];
            let mut previous = None;
            for step in 0..48 {
                // Remove cheap hint histories that could otherwise win on
                // cooldown and be mistaken for a neural switch.
                e.lookup = PromptLookup::new();
                let df = e.dflash2.as_mut().unwrap();
                df.recycler.reset();
                df.ouroboros.reset();
                let copies = df.sam_steps + df.cheap_tree_steps;
                df.guard.reset();
                // Model one accepted edge followed by an optional vocabulary miss.
                df.cascade
                    .observe_dflash(&[0, 1], &[-1, 0, 1], first_mtp ^ (step % 2 == 1));
                let before = e.n_past();
                let drafted = e.spec_counters().0;
                let (extra, winners) = e.decode_spec_argmax(ids[pos]).unwrap().unwrap();
                let proposals = (e.spec_counters().0 - drafted) as usize;
                let df = e.dflash2.as_ref().unwrap();
                assert_eq!(copies, df.sam_steps + df.cheap_tree_steps);
                let m = e.mtp.as_ref().unwrap();
                let mtp = m
                    .pending_catchup
                    .as_ref()
                    .is_none_or(|(p, _, _)| *p == before + 1);
                let arm = usize::from(mtp);
                if previous.is_some_and(|prev| prev != arm) {
                    transitions[arm] += 1;
                }
                previous = Some(arm);
                let outcome = if extra.is_empty() {
                    0
                } else if extra.len() < proposals {
                    1
                } else {
                    2
                };
                counts[arm][outcome] += 1;
                assert_eq!(extra, &ids[pos + 1..pos + 1 + extra.len()]);
                assert_eq!(winners, &ids[pos + 1..pos + 1 + winners.len()]);
                let keep = if step % 3 == 0 {
                    1
                } else {
                    (extra.len() + 1).min(2)
                };
                e.spec_rewind(keep).unwrap();
                pos += keep;
                assert_eq!(e.n_past(), prompt.len() + pos);
                let df = e.dflash2.as_ref().unwrap();
                assert_eq!(df.model.kv_len(), e.n_past());
                assert_eq!(&df.sam.tokens()[prompt.len()..], &ids[..pos]);
            }
            eprintln!("switches={transitions:?} rejected/partial/full={counts:?}");
            assert!(transitions.iter().all(|&n| n > 0));
            assert!(counts.iter().all(|row| row[1] + row[2] > 0));
            e.lookup = PromptLookup::new();
            let df = e.dflash2.as_mut().unwrap();
            df.guard.reset();
            df.recycler.reset();
            df.ouroboros.reset();
            df.cascade.observe_dflash(&[0, 1], &[-1, 0, 1], first_mtp);
            e.set_cancel(Some(std::sync::Arc::new(
                std::sync::atomic::AtomicBool::new(true),
            )));
            assert!(e.decode_spec_argmax(ids[pos]).is_err());
            assert!(!e.mtp.as_ref().unwrap().synced);
            assert_eq!(e.spec_win.last_len, 0);
            e.set_cancel(None);
            e.reset();
            assert_eq!(crate::sampling::argmax(e.prefill(&prompt).unwrap()), ids[0]);
            assert!(e.mtp.as_ref().unwrap().synced);
        }
        // A scheduled V(1) probe must verify just the anchor, even with
        // blk.40 available and no copy proposals.
        e.horizon = false;
        e.auto_horizon = false;
        let df = e.dflash2.as_mut().unwrap();
        df.guard = model::dflash::DsparkGuard::new();
        for _ in 0..model::dflash::DsparkGuard::CAL_PLAIN_AFTER_OBS {
            df.guard
                .observe_neural_step_with_plain_obs(1, 35., 30., false);
        }
        assert_eq!(
            df.guard.clone().decide(),
            model::dflash::GuardDecision::CalibratePlain
        );
        let drafted = e.spec_counters().0;
        let (extra, winners) = e.decode_spec_argmax(ids[0]).unwrap().unwrap();
        assert_eq!(drafted, e.spec_counters().0);
        assert!(extra.is_empty());
        assert_eq!(winners, [ids[1]]);
    }

    #[test]
    fn dflash2_tree_path_walk_tap_gather_and_lane_drop_parity() {
        // Topological branching verify tree (8 nodes):
        //   0 (root, tok=100)
        //   ├─ 1 (tok=201) -> 2 (tok=301) -> 5 (tok=401)
        //   │              -> 7 (tok=302)
        //   └─ 3 (tok=202) -> 4 (tok=303) -> 6 (tok=403)
        let vtoks = [100i32, 201, 301, 202, 303, 401, 403, 302];
        let parents = [-1i32, 0, 1, 0, 3, 2, 4, 1];
        // Oracle greedy target argmaxes at each tree node:
        //   node 0 -> 202 (matches sibling node 3!)
        //   node 3 -> 303 (matches node 4!)
        //   node 4 -> 403 (matches node 6!)
        //   node 6 -> 999 (bonus token, no child)
        let am = [202u32, 301, 401, 303, 403, 888, 999, 777];

        let mut path = [0i32; 8];
        let mut argmaxes = Vec::new();
        let commit_m =
            walk_verified_tree_path(&vtoks, &parents, 8, |u| am[u], &mut path, &mut argmaxes);
        assert_eq!(commit_m, 4);
        assert_eq!(&path[..commit_m], &[0, 3, 4, 6]);
        // Accepted tokens + bonus match exact autoregressive oracle sequence [202, 303, 403, 999]!
        assert_eq!(argmaxes, vec![202, 303, 403, 999]);
        let committed_toks: Vec<i32> = path[..commit_m]
            .iter()
            .map(|&p| vtoks[p as usize])
            .collect();
        assert_eq!(committed_toks, vec![100, 202, 303, 403]);

        // Verify non-contiguous `path`-gathered DFlash2 taps (NEVER contiguous `0..commit_m`!).
        let tap_dim = 4usize;
        let mut taps = vec![0.0f32; 8 * tap_dim];
        for node in 0..8 {
            for d in 0..tap_dim {
                taps[node * tap_dim + d] = (node as f32) * 100.0 + (d as f32);
            }
        }
        let mut gathered = Vec::new();
        gather_path_taps(&taps, &path[..commit_m], tap_dim, &mut gathered);
        assert_eq!(gathered.len(), commit_m * tap_dim);
        for (r, &node) in path[..commit_m].iter().enumerate() {
            assert_eq!(
                &gathered[r * tap_dim..(r + 1) * tap_dim],
                &taps[node as usize * tap_dim..(node as usize + 1) * tap_dim],
                "tap gather mismatch at committed rank {r} (tree node {node})"
            );
        }

        // Verify SpecRewindWindow maps rewind `keep` back to exact non-contiguous tree node.
        let mut win = SpecRewindWindow::new();
        win.record_commit(commit_m, &path);
        assert_eq!(win.plan_rewind(2), Some((2, 3)));
        assert_eq!(win.plan_rewind(3), Some((1, 4)));

        // Verify Mid-Verify Lane Dropping (`n_active = 5`, prefix subtree `0..5`) stops cleanly
        // at node 4 without touching dropped node 6, keeping 100% lossless oracle parity!
        let mut path_drop = [0i32; 8];
        let mut am_drop = Vec::new();
        let cm_drop =
            walk_verified_tree_path(&vtoks, &parents, 5, |u| am[u], &mut path_drop, &mut am_drop);
        assert_eq!(cm_drop, 3);
        assert_eq!(&path_drop[..cm_drop], &[0, 3, 4]);
        assert_eq!(am_drop, vec![202, 303, 403]);
    }

    #[test]
    fn dflash2_hot_vocab_prefix_and_auto_widen() {
        const TOTAL: usize = 248_320;
        let mut hv = DFlash2HotVocab::new(32_768, TOTAL);
        assert_eq!(hv.active_rows(TOTAL), 32_768);

        // English/code stream (< 32K) plus a few rare identifiers (>= 32K) stays at 32K prefix
        // while tracking the rare IDs in the 2K dynamic prompt-union ring.
        let mut code_toks: Vec<u32> = (100..300).collect();
        code_toks.extend_from_slice(&[50_001, 61_234, 145_000, 50_001]);
        hv.observe(&code_toks);
        assert_eq!(hv.active_rows(TOTAL), 32_768);
        assert_eq!(hv.dyn_union_len(), 3);

        // FIFO ring caps at 2048 unique high-ID tokens.
        let many_high: Vec<u32> = (40_000..42_500).collect();
        let mut hv_ring = DFlash2HotVocab::new(32_768, TOTAL);
        hv_ring.observe(&many_high);
        assert_eq!(hv_ring.dyn_union_len(), DFLASH2_HOT_DYN_CAP);
        // High-ID-heavy stream (>10% misses) automatically widens prefix.
        assert!(hv_ring.active_rows(TOTAL) > 32_768);
        assert_eq!(hv_ring.active_rows(TOTAL) % 8, 0);

        // Repeated high-ID batches widen all the way to full vocab; reset returns to 32K.
        for _ in 0..8 {
            let cjk: Vec<u32> = (180_000..180_032).collect();
            hv_ring.observe(&cjk);
        }
        assert_eq!(hv_ring.active_rows(TOTAL), TOTAL);
        hv_ring.reset();
        assert_eq!(hv_ring.active_rows(TOTAL), 32_768);
        assert_eq!(hv_ring.dyn_union_len(), 0);

        // Disabled mode (`base_prefix = 0`) always returns full vocab rows.
        let hv_full = DFlash2HotVocab::new(0, TOTAL);
        assert_eq!(hv_full.active_rows(TOTAL), TOTAL);
    }

    #[test]
    #[expect(clippy::field_reassign_with_default)]
    fn hybrid_sam_ngram_dflash2_tree_merge_invariants() {
        let assert_tree_valid = |t: &model::dflash::DFlash2TreeDraft, anchor: u32, max_n: usize| {
            assert!(t.len >= 1 && t.len <= max_n);
            assert_eq!(t.tokens[0], anchor);
            assert_eq!(t.parents[0], -1);
            assert_eq!(t.depth[0], 0);
            assert!((t.survivals[0] - 1.0).abs() < 1e-6);
            for i in 1..t.len {
                let p = t.parents[i];
                assert!(
                    p >= 0 && (p as usize) < i,
                    "node {i} parent {p} violates topological order"
                );
                assert_eq!(
                    t.depth[i],
                    t.depth[p as usize] + 1,
                    "node {i} depth mismatch"
                );
                assert!(
                    t.survivals[i] <= t.survivals[i - 1] + 1e-6,
                    "non-monotonic survival at {i}: {} > {}",
                    t.survivals[i],
                    t.survivals[i - 1]
                );
                // No duplicate (parent, token) siblings.
                for j in (i + 1)..t.len {
                    if t.parents[j] == p {
                        assert_ne!(
                            t.tokens[i], t.tokens[j],
                            "duplicate sibling token {} under parent {p}",
                            t.tokens[i]
                        );
                    }
                }
            }
        };

        // Build an 8-node DFlash2 chain tree where tail nodes have low survival.
        let mut tree = model::dflash::DFlash2TreeDraft::default();
        tree.len = 8;
        tree.tokens = [10, 20, 30, 40, 50, 60, 70, 80];
        tree.parents = [-1, 0, 1, 2, 3, 4, 5, 6];
        tree.depth = [0, 1, 2, 3, 4, 5, 6, 7];
        tree.survivals = [1.0, 0.85, 0.70, 0.50, 0.35, 0.20, 0.10, 0.05];

        // Case A: SAM (min>=2) diverges at depth 1 (swa=2048 blindness on a 6K Rust symbol!)
        // -> grafts a high-priority branch directly under root 0, evicting low-survival leaves.
        let sam_hint = [9001u32, 9002, 9003, 9004];
        let changed = merge_history_into_dflash2_tree(
            &mut tree,
            &sam_hint,
            HybridHintSource::Sam { min_match_tier: 3 },
            8,
        );
        assert!(changed);
        assert_tree_valid(&tree, 10, 8);
        assert!(tree.is_branching());
        assert!(tree.tokens[1..tree.len].contains(&9001));
        assert!(tree.tokens[1..tree.len].contains(&9002));

        // Verify `walk_verified_tree_path` recovers the SAM branch cleanly for every active_lanes prefix!
        let vtoks: Vec<i32> = tree.tokens[..tree.len].iter().map(|&x| x as i32).collect();
        let parents = &tree.parents[..tree.len];
        let mut path = [0i32; 8];
        let mut argmaxes = Vec::new();
        let cm = walk_verified_tree_path(
            &vtoks,
            parents,
            tree.len,
            |u| match tree.tokens[u] {
                10 => 9001,
                9001 => 9002,
                9002 => 9003,
                _ => 7777,
            },
            &mut path,
            &mut argmaxes,
        );
        assert!(cm >= 3, "expected SAM branch to accept >= 2 draft tokens");
        assert_eq!(argmaxes[0], 9001);
        assert_eq!(argmaxes[1], 9002);

        // Case B: PromptLookup non-mutating hybrid N-gram probe recovers 3/4/5-gram matches
        // and merges into a matching prefix by boosting survival + extending the chain.
        let mut lookup = PromptLookup::new();
        lookup.extend(&[1, 2, 3, 4, 5, 500, 501, 502, 503, 99, 98, 2, 3, 4]);
        let mut ng_buf = Vec::new();
        let gram = lookup.propose_for_hybrid(5, 5, &mut ng_buf);
        assert_eq!(gram, 4);
        assert_eq!(ng_buf, vec![500, 501, 502, 503, 99]);

        let mut tree2 = model::dflash::DFlash2TreeDraft::default();
        tree2.len = 4;
        tree2.tokens[..4].copy_from_slice(&[5, 500, 999, 998]);
        tree2.parents[..4].copy_from_slice(&[-1, 0, 1, 2]);
        tree2.depth[..4].copy_from_slice(&[0, 1, 2, 3]);
        tree2.survivals[..4].copy_from_slice(&[1.0, 0.50, 0.25, 0.10]);
        assert!(merge_history_into_dflash2_tree(
            &mut tree2,
            &ng_buf,
            HybridHintSource::Ngram { gram },
            8,
        ));
        assert_tree_valid(&tree2, 5, 8);
        // Node 500 was boosted from 0.50 -> 0.74, and 501..503 were grafted under 500!
        let idx_500 = tree2.tokens[1..tree2.len]
            .iter()
            .position(|&x| x == 500)
            .unwrap()
            + 1;
        assert!(tree2.survivals[idx_500] >= 0.73);
        assert!(tree2.tokens[1..tree2.len].contains(&501));

        // Case C: Ouroboros + TokenRecycler hints graft into wider VerifyTree (<= 16) cleanly.
        let mut vt = VerifyTree::from_dflash2(&tree2);
        assert!(merge_history_into_verify_tree(
            &mut vt,
            &[201, 202, 203],
            HybridHintSource::Ouroboros { match_tier: 2 },
            16,
        ));
        assert!(merge_history_into_verify_tree(
            &mut vt,
            &[301, 302],
            HybridHintSource::Recycled,
            16,
        ));
        assert!(vt.len <= 16 && vt.is_branching());
        for i in 1..vt.len {
            assert!(vt.parents[i] >= 0 && (vt.parents[i] as usize) < i);
            assert!(vt.survivals[i] <= vt.survivals[i - 1] + 1e-6);
        }
    }

    #[test]
    fn sam15_and_max_verify_16_path_and_runtime_cap_clamping() {
        // 1. Runtime verify cap clamps cleanly across pre-Track-2 (8), Track-2 (16), oversized (32),
        //    and small expert pool quotas.
        assert_eq!(Qwen4Engine::verify_cap_with_graph_slots(None, 8), 8);
        assert_eq!(Qwen4Engine::verify_cap_with_graph_slots(None, 16), 16);
        assert_eq!(
            Qwen4Engine::verify_cap_with_graph_slots(None, 32),
            qwen4exp::mtp_graph::MAX_VERIFY
        );
        assert_eq!(Qwen4Engine::verify_cap_with_graph_slots(Some(6), 16), 6);
        assert_eq!(Qwen4Engine::verify_cap_with_graph_slots(Some(24), 16), 16);

        // 2. Live SAM drafts SAM-15 (15 verbatim tokens) when max_draft == 15.
        let mut live_sam = model::dflash::SuffixAutomaton::new();
        let span: Vec<u32> = (100..125).collect();
        live_sam.extend_slice(&span);
        // Append prefix [100..104] so anchor=104 completes a 5-token match with 15+ continuation.
        live_sam.extend_slice(&[100, 101, 102, 103]);
        let mut tail_buf = [0u32; crate::workspace_sam::SAM_QUERY_WINDOW];
        let tlen = build_workspace_sam_tail(live_sam.tokens(), 104, &mut tail_buf);
        let mut draft_buf = Vec::new();
        let (hit, from_ws) = try_sam_bypass(
            &live_sam,
            true,
            None,
            &tail_buf[..tlen],
            104,
            15,
            &mut draft_buf,
        );
        assert!(hit && !from_ws);
        assert_eq!(draft_buf.len(), 15);
        assert_eq!(draft_buf, (105..120).collect::<Vec<u32>>());

        // 3. After `reset()` wipes live SAM, cross-turn WorkspaceSam (`min_match >= 6`) recovers
        //    SAM-15 (`0.00 ms` bypass) on non-ephemeral scope, while `None` (ephemeral) skips it!
        let ws_store = std::sync::Arc::new(crate::workspace_sam::WorkspaceSamStore::new());
        let ws_key = crate::workspace_sam::WorkspaceSamKey::new(42, "coding-sess");
        ws_store.observe_repo(&ws_key, &span);
        let other = crate::workspace_sam::WorkspaceSamScope::new(
            crate::workspace_sam::WorkspaceSamKey::new(43, "coding-sess"),
            ws_store.clone(),
        );
        assert!(!other.try_draft(&span[..6], 6, 15, &mut Vec::new()));
        let ws_scope = crate::workspace_sam::WorkspaceSamScope::new(ws_key, ws_store);

        live_sam.reset();
        live_sam.extend_slice(&[100, 101, 102, 103, 104]);
        let tlen2 = build_workspace_sam_tail(live_sam.tokens(), 105, &mut tail_buf);

        // Ephemeral (`None`): must NOT read WorkspaceSam.
        let (hit_eph, from_ws_eph) = try_sam_bypass(
            &live_sam,
            true,
            None,
            &tail_buf[..tlen2],
            105,
            15,
            &mut draft_buf,
        );
        assert!(!hit_eph && !from_ws_eph);

        // Non-ephemeral (`Some(ws_scope)`): matches 6-token suffix [100..=105] -> drafts 15 tokens!
        let (hit_ws, from_ws_ws) = try_sam_bypass(
            &live_sam,
            true,
            Some(&ws_scope),
            &tail_buf[..tlen2],
            105,
            15,
            &mut draft_buf,
        );
        assert!(hit_ws && from_ws_ws);
        assert_eq!(draft_buf.len(), 15);
        assert_eq!(draft_buf, (106..121).collect::<Vec<u32>>());

        // 4. Verify `walk_verified_tree_path` accepts all 16 nodes (1 anchor + 15 SAM drafts).
        let mut vtoks = [0i32; qwen4exp::mtp_graph::MAX_VERIFY];
        let mut parents = [-1i32; qwen4exp::mtp_graph::MAX_VERIFY];
        vtoks[0] = 105;
        for i in 0..15 {
            vtoks[1 + i] = draft_buf[i] as i32;
            parents[1 + i] = i as i32;
        }
        let mut path = [0i32; qwen4exp::mtp_graph::MAX_VERIFY];
        let mut argmaxes = Vec::new();
        let cm = walk_verified_tree_path(
            &vtoks,
            &parents,
            16,
            |cur| (106 + cur) as u32,
            &mut path,
            &mut argmaxes,
        );
        assert_eq!(cm, 16);
        assert_eq!(argmaxes.len(), 16);
        assert_eq!(path[15], 15);
        argmaxes.clear();
        let kept = walk_verified_tree_path(
            &vtoks,
            &parents,
            16,
            |cur| if cur == 2 { 42 } else { (106 + cur) as u32 },
            &mut path,
            &mut argmaxes,
        );
        assert_eq!(kept, 3);
        assert_eq!(argmaxes, [106, 107, 42]);
    }

    #[test]
    #[expect(clippy::field_reassign_with_default)]
    fn hybrid_verify_tree_expands_to_16_nodes_with_workspace_sam() {
        let ws_store = std::sync::Arc::new(crate::workspace_sam::WorkspaceSamStore::new());
        let ws_key = crate::workspace_sam::WorkspaceSamKey::new(7, "workspace-16");
        // Two prior turns sharing 4-token suffix [10, 11, 12, 13] with two distinct continuations.
        ws_store.observe_tokens(&ws_key, &[10, 11, 12, 13, 801, 802, 803, 804, 805, 806]);
        ws_store.observe_tokens(&ws_key, &[10, 11, 12, 13, 901, 902, 903, 904, 905, 906]);

        let branches = ws_store.query_tree_branches(&ws_key, &[10, 11, 12, 13], 4, 2, 15);
        assert_eq!(branches.len(), 2);

        // Start from an 8-node DFlash2 neural tree and expand up to MAX_VERIFY = 16!
        let mut neural = model::dflash::DFlash2TreeDraft::default();
        neural.len = 8;
        neural.tokens = [13, 20, 30, 40, 50, 60, 70, 80];
        neural.parents = [-1, 0, 1, 2, 3, 4, 5, 6];
        neural.depth = [0, 1, 2, 3, 4, 5, 6, 7];
        neural.survivals = [1.0, 0.92, 0.85, 0.78, 0.70, 0.62, 0.55, 0.48];

        let mut vtree = VerifyTree::from_dflash2(&neural);
        for (mlen, seq) in &branches {
            assert!(merge_history_into_verify_tree(
                &mut vtree,
                seq,
                HybridHintSource::Sam {
                    min_match_tier: (*mlen).min(6),
                },
                qwen4exp::mtp_graph::MAX_VERIFY,
            ));
        }

        // Expanded cleanly to 16 nodes (retaining neural + cross-turn SAM branches!).
        assert!(vtree.len > 8 && vtree.len <= qwen4exp::mtp_graph::MAX_VERIFY);
        assert!(vtree.is_branching());
        assert_eq!(vtree.tokens[0], 13);
        assert_eq!(vtree.parents[0], -1);
        assert!(vtree.tokens[1..vtree.len].contains(&901));
        assert!(vtree.tokens[1..vtree.len].contains(&801));
        assert!(vtree.tokens[1..vtree.len].contains(&20));

        // Verify strict topological order, depth, monotonic survival, and no duplicate siblings.
        for i in 1..vtree.len {
            let p = vtree.parents[i];
            assert!(p >= 0 && (p as usize) < i);
            assert_eq!(vtree.depth[i], vtree.depth[p as usize] + 1);
            assert!(vtree.survivals[i] <= vtree.survivals[i - 1] + 1e-6);
            for j in (i + 1)..vtree.len {
                if vtree.parents[j] == p {
                    assert_ne!(vtree.tokens[i], vtree.tokens[j]);
                }
            }
        }

        // Concave 256E/top-8 Qwen4SpecCost calibrates on branching trees and selects cleanly via 2D Tree-DP!
        let mut cost = Qwen4SpecCost::new();
        let sibs = Qwen4SpecCost::count_tree_siblings(&vtree.parents[..vtree.len]);
        cost.observe_verify_tree(16, sibs, 42.0);
        cost.observe_draft(4.5);
        let mut cand = model::dflash::CandidateTree::root_only(vtree.tokens[0]);
        for i in 1..vtree.len {
            cand.push(
                vtree.parents[i] as usize,
                vtree.tokens[i],
                vtree.survivals[i],
            );
        }
        let sel = cost.select_optimal_subtree_2d(&cand, 16, 1.0, 0.0);
        assert!(sel.len >= 8 && sel.len <= vtree.len);
    }

    fn assert_verify_tree_invariants(vt: &VerifyTree, expected_root: u32, max_nodes: usize) {
        assert!(vt.len >= 1 && vt.len <= max_nodes && vt.len <= qwen4exp::mtp_graph::MAX_VERIFY);
        assert_eq!(vt.tokens[0], expected_root);
        assert_eq!(vt.parents[0], -1);
        assert_eq!(vt.depth[0], 0);
        assert!((vt.survivals[0] - 1.0).abs() < 1e-6);
        assert!((vt.raw_survivals[0] - 1.0).abs() < 1e-6);
        for i in 1..vt.len {
            let p = vt.parents[i];
            assert!(
                p >= 0 && (p as usize) < i,
                "non-topological parent at {i}: parent={p}"
            );
            let pu = p as usize;
            assert_eq!(vt.depth[i], vt.depth[pu] + 1);
            assert!(
                vt.survivals[i] <= vt.survivals[i - 1] + 1e-6,
                "non-monotonic survival at {i}: {} > {}",
                vt.survivals[i],
                vt.survivals[i - 1]
            );
            assert!(
                vt.raw_survivals[i] <= vt.raw_survivals[pu] + 1e-6,
                "non-monotonic parent->child raw_survival at {i}: {} > {}",
                vt.raw_survivals[i],
                vt.raw_survivals[pu]
            );
            for j in (i + 1)..vt.len {
                if vt.parents[j] == p {
                    assert_ne!(
                        vt.tokens[i], vt.tokens[j],
                        "duplicate sibling {} under parent {p}",
                        vt.tokens[i]
                    );
                }
            }
        }
    }

    #[test]
    fn qwen4_concave_256e_cost_model_calibrates_on_branching_trees() {
        let mut cost = Qwen4SpecCost::new();
        assert_eq!(cost.inner().n_expert(), 256);
        assert_eq!(cost.inner().n_expert_used(), 8);
        assert!(cost.inner().is_moe());

        // Concave 256E/top-8 occupancy curve: U(1) == 8, strictly diminishing marginal experts.
        let u1 = cost.expected_expert_union(1.0);
        let u2 = cost.expected_expert_union(2.0);
        let u8 = cost.expected_expert_union(8.0);
        let u9 = cost.expected_expert_union(9.0);
        let u15 = cost.expected_expert_union(15.0);
        let u16 = cost.expected_expert_union(16.0);
        assert!((u1 - 8.0).abs() < 1e-6);
        assert!((u2 - u1) > (u9 - u8) && (u9 - u8) > (u16 - u15));

        // Feed ONLY branching-tree verify observations (s > 0) at post-L2-fix Qwen4 timings
        // across widths T=8, 12, 16 (zero s==0 linear-chain observations!).
        // Previously `verify_ms[8..15]` stayed frozen on stale 2.13x..2.90x priors whenever s > 0.
        let obs = [(8usize, 2usize, 36.0f64), (12, 3, 44.0), (16, 4, 51.0)];
        for _ in 0..25 {
            for &(w, s, ms) in &obs {
                cost.observe_verify_tree(w, s, ms);
            }
        }
        assert!(cost.calibrated);
        for &(w, s, ms) in &obs {
            let pred_tree = cost.predict_verify_tree_ms(w, s);
            let pred_chain = cost.predict_verify_ms(w);
            assert!(
                (pred_tree - ms).abs() < 2.5,
                "branching calibration drifted at T={w},s={s}: pred={pred_tree:.2}ms vs obs={ms:.2}ms"
            );
            assert!(
                pred_tree < pred_chain,
                "branching tree must keep sibling MoE overlap discount at T={w},s={s}: tree={pred_tree:.2}ms >= chain={pred_chain:.2}ms"
            );
        }
        // Reset cleanly restores the cold-start 256E/top-8 prior.
        cost.reset();
        assert!(!cost.calibrated);
        assert_eq!(cost.inner().n_expert(), 256);
        assert_eq!(cost.inner().n_expert_used(), 8);
    }

    #[test]
    #[expect(clippy::needless_range_loop)]
    fn qwen4_2d_tree_dp_hybrid_dflash2_ouroboros_sam_invariants() {
        let mut cost = Qwen4SpecCost::new();
        // Realistic post-L2-fix Qwen4 concave timings (ms).
        for _ in 0..10 {
            cost.observe_verify(1, 24.0);
            cost.observe_verify(8, 44.0);
            cost.observe_verify(16, 58.0);
        }
        cost.observe_draft(4.0);

        // Start from a DFlash2 neural candidate tree whose deep tail (depths 4..7) has very low EV.
        let mut cand = model::dflash::CandidateTree::root_only(10);
        let n1 = cand.push(0, 20, 0.88).unwrap();
        let n2 = cand.push(n1, 30, 0.72).unwrap();
        let n3 = cand.push(n2, 40, 0.45).unwrap();
        let n4 = cand.push(n3, 50, 0.04).unwrap();
        let n5 = cand.push(n4, 60, 0.01).unwrap();
        let n6 = cand.push(n5, 70, 0.005).unwrap();
        let _n7 = cand.push(n6, 80, 0.002).unwrap();

        // Graft high-EV SAM + Ouroboros + TokenRecycler branches into `CandidateTree` (> 16 total!).
        assert!(merge_history_into_candidate_tree(
            &mut cand,
            &[901, 902, 903, 904, 905, 906],
            HybridHintSource::Sam { min_match_tier: 4 },
            model::dflash::TREE_DP_MAX_CAND,
        ));

        let mut ouro = model::dflash::OuroborosPool::new();
        ouro.harvest_verify_linear(&[9, 10, 501, 502, 503, 504], &[10, 501, 502, 503, 504, 505]);
        let mut recycler = model::dflash::TokenRecycler::new();
        recycler.observe_verify(&[10, 601, 602], &[601, 602, 603]);

        assert!(
            model::dflash::merge_recycled_into_candidate_tree(
                &ouro,
                &recycler,
                Some(9),
                10,
                model::dflash::TREE_DP_MAX_CAND,
                &mut cand,
            ) > 0
        );
        assert!(cand.len > 16 && cand.len <= model::dflash::TREE_DP_MAX_CAND);

        // Exact 2D Tree-DP selects the optimal <= 16-node VerifyTree, dropping the dead neural
        // tail (50/60/70/80) while retaining the high-EV neural prefix + SAM + Ouroboros branches!
        let sel = cost.select_optimal_subtree_2d(&cand, qwen4exp::mtp_graph::MAX_VERIFY, 1.0, 0.0);
        let vtree = VerifyTree::from_selected(&sel);
        assert_verify_tree_invariants(&vtree, 10, qwen4exp::mtp_graph::MAX_VERIFY);
        assert!(vtree.is_branching());
        assert!(vtree.tokens[1..vtree.len].contains(&20));
        assert!(vtree.tokens[1..vtree.len].contains(&901));
        assert!(vtree.tokens[1..vtree.len].contains(&501));
        assert!(
            !vtree.tokens[1..vtree.len].contains(&80),
            "2D Tree-DP must drop negative-EV neural depth-7 leaf (s=0.002)"
        );

        // Explicit `OXE_DFLASH2_CONF_THRESH` fallback also preserves every VerifyTree invariant.
        let v_thresh = VerifyTree::from_candidate_conf_thresh(&cand, 16, 0.50);
        assert_verify_tree_invariants(&v_thresh, 10, 16);
        for i in 2..v_thresh.len {
            assert!(v_thresh.raw_survivals[i] >= 0.50 - 1e-6);
        }
    }

    #[test]
    fn qwen4_conditional_2block_chaining_and_exact_budget_cap() {
        // 1. Verify conditional 2-block gate (`OXE_SPEC_2BLOCK` + budget >= 12 + S_7 >= 0.55).
        assert!(!model::dflash::should_chain_second_block(
            false, false, 16, 0.80
        ));
        assert!(!model::dflash::should_chain_second_block(
            true, true, 16, 0.80
        ));
        assert!(!model::dflash::should_chain_second_block(
            true, false, 11, 0.80
        ));
        assert!(!model::dflash::should_chain_second_block(
            true, false, 16, 0.40
        ));
        assert!(model::dflash::should_chain_second_block(
            true, false, 12, 0.55
        ));
        assert!(model::dflash::should_chain_second_block(
            true, false, 16, 0.75
        ));

        // 2. Build Block 1 (depths 1..=7 plus a runner-up sibling at depth 1) with high S_7 = 0.74.
        let mut cand = model::dflash::CandidateTree::root_only(1000);
        let mut par = 0usize;
        let b1_survs = [0.96f32, 0.93, 0.89, 0.85, 0.81, 0.78, 0.74];
        for (i, &s) in b1_survs.iter().enumerate() {
            par = cand.push(par, 1001 + i as u32, s).unwrap();
        }
        // Add a secondary Block 1 sibling so `d7_idx` is checked via `best_node_at_depth(7)`.
        let _alt = cand.push(0, 2001, 0.20).unwrap();

        let (d7_idx, d7_tok, s7) = cand.best_node_at_depth(7).expect("depth-7 leaf");
        assert_eq!(d7_tok, 1007);
        assert!((s7 - 0.74).abs() < 1e-6);
        assert!(model::dflash::should_chain_second_block(
            true, false, 16, s7
        ));

        // 3. Attach Block 2 (7 tokens, depths 8..=14) scaled by S_7.
        let b2_toks = [1008u32, 1009, 1010, 1011, 1012, 1013, 1014];
        let b2_rel = [0.95f32, 0.91, 0.87, 0.83, 0.79, 0.75, 0.71];
        let added = cand.chain_linear_block2(d7_idx, &b2_toks, &b2_rel);
        assert_eq!(added, 7);

        // Verify depths 1..=14 exist with strictly monotonic parent->child raw_survivals and exact S_7 scaling.
        let mut seen_depths = [false; 15];
        seen_depths[0] = true;
        for i in 1..cand.len {
            let p = cand.parents[i];
            assert!(p >= 0 && (p as usize) < i);
            let d = cand.depth[i] as usize;
            assert_eq!(d, cand.depth[p as usize] as usize + 1);
            assert!(cand.raw_survivals[i] <= cand.raw_survivals[p as usize] + 1e-6);
            if d <= 14 {
                seen_depths[d] = true;
            }
        }
        assert!(
            seen_depths.iter().all(|&x| x),
            "expected full depths 0..=14"
        );
        let (_, d14_tok, s14) = cand.best_node_at_depth(14).expect("depth-14 leaf");
        assert_eq!(d14_tok, 1014);
        assert!((s14 - s7 * b2_rel[6]).abs() < 1e-5);

        // 4. Calibrate concave 256E/top-8 cost model and verify 2D Tree-DP exploits T=10..15
        //    under `max_verify = 16` AND strictly respects `max_verify = 12`!
        let mut cost = Qwen4SpecCost::new();
        for _ in 0..10 {
            cost.observe_verify(1, 24.0);
            cost.observe_verify(8, 42.0);
            cost.observe_verify(16, 56.0);
        }
        cost.observe_draft(4.0);

        let sel16 = cost.select_optimal_subtree_2d(&cand, 16, 1.0, 4.0);
        let vt16 = VerifyTree::from_selected(&sel16);
        assert_verify_tree_invariants(&vt16, 1000, 16);
        assert!(
            sel16.max_depth() >= 10 && vt16.len >= 11 && vt16.len <= 16,
            "2-block chain should unlock depth >= 10 under budget=16 (got len={}, max_depth={})",
            vt16.len,
            sel16.max_depth()
        );

        let sel12 = cost.select_optimal_subtree_2d(&cand, 12, 1.0, 4.0);
        let vt12 = VerifyTree::from_selected(&sel12);
        assert_verify_tree_invariants(&vt12, 1000, 12);
        assert!(
            vt12.len <= 12 && sel12.max_depth() >= 9,
            "2-block chain must respect max_verify=12 while extending past Block 1 (len={}, max_depth={})",
            vt12.len,
            sel12.max_depth()
        );
    }

    #[test]
    fn qwen4_two_wave_conditional_head_bitwise_exact() {
        // 1. C++ Qwen4 Two-Wave Conditional Head inside `repack_mm_op` / `repack_mm_head_op`:
        //    verifies Wave-B skip (`entry_prob <= 0.35`, path stays in Wave A), Wave-B execute
        //    (`entry_prob <= 0.35`, branching path enters Wave B), and high-entry single-wave
        //    fallback (`entry_prob > 0.35`) are 100% bitwise exact vs single-wave full `T = 14`
        //    at both single-threaded (`nth = 1`) and multi-threaded (`nth = 8`)!
        #[cfg(target_arch = "aarch64")]
        {
            extern "C" {
                fn fg_selftest_two_wave_head(nth: std::os::raw::c_int) -> std::os::raw::c_int;
            }
            assert_eq!(
                unsafe { fg_selftest_two_wave_head(1) },
                0,
                "Qwen4 Two-Wave Conditional Head selftest failed at nth=1"
            );
            assert_eq!(
                unsafe { fg_selftest_two_wave_head(8) },
                0,
                "Qwen4 Two-Wave Conditional Head selftest failed at nth=8"
            );
        }

        // 2. Cost-gated 2-block chaining on Qwen4 (`256E/top-8`, `draft_ms = 6.5 ms`):
        //    rejects negative-EV borderline `S_7 = 0.56` Block 2 while allowing high-yield `S_7 = 0.90`!
        let mut cost = Qwen4SpecCost::new();
        for _ in 0..8 {
            cost.observe_verify(1, 20.0);
            cost.observe_verify(8, 52.0);
            cost.observe_verify(15, 74.0);
        }
        cost.observe_draft(6.5);
        // Borderline S_7 = 0.56 with strong Block 1 (b1_exp_toks = 6.2): marginal Block 2 cannot beat Block 1!
        assert!(
            !cost
                .inner()
                .should_chain_second_block_cost(true, true, false, 16, 0.56, 6.2, 8, false),
            "cost gate must block marginal S_7=0.56 Block 2 on Qwen4"
        );
        // Strong edit/copy S_7 = 0.92 with b1_exp_toks = 7.4: marginal Block 2 cleanly beats Block 1!
        assert!(
            cost.inner()
                .should_chain_second_block_cost(true, true, false, 16, 0.92, 7.4, 8, false),
            "cost gate should permit strong S_7=0.92 Block 2 on Qwen4"
        );
    }

    #[test]
    fn qwen4_grafted_hybrid_skips_neural_feedback() {
        use model::dflash::GuardDecision;

        let mut cost = Qwen4SpecCost::new();
        let mut guard = model::dflash::DsparkGuard::for_load(true, true);
        let parents = [-1, 0, 1, 2, 3];
        let surv = [1., 0.5, 0.25, 0.125, 0.0625];
        let path = [0, 1, 2, 3, 4];
        let initial = cost.calibration_factor(true);

        // Two anchor-only hybrid rounds followed by a productive hybrid round
        // must reset the horizon miss streak instead of triggering bypass.
        for committed in [1, 1, 5, 1, 1] {
            assert!(!cost.observe_neural_round(
                &mut guard,
                true,
                true,
                500.,
                &parents,
                &surv,
                &surv,
                &path[..committed],
                5,
            ));
            assert_eq!(guard.decide_horizon(), GuardDecision::RunNeural);
        }
        // A third consecutive anchor-only hybrid round triggers the 3-round
        // horizon bypass while still excluding timing and acceptance feedback.
        assert!(!cost.observe_neural_round(
            &mut guard,
            true,
            true,
            500.,
            &parents,
            &surv,
            &surv,
            &path[..1],
            5,
        ));
        for _ in 0..3 {
            assert_eq!(guard.decide_horizon(), GuardDecision::Cooldown);
        }
        assert_eq!(guard.decide_horizon(), GuardDecision::RunNeural);

        for committed in [1, 5] {
            for _ in 0..16 {
                cost.observe_neural_round(
                    &mut guard,
                    true,
                    true,
                    500.,
                    &parents,
                    &surv,
                    &surv,
                    &path[..committed],
                    5,
                );
            }
            assert_eq!(guard.spec_tps_ewma(), 0.);
            assert_eq!(guard.cooldown_remaining(), 0);
            assert_eq!(cost.calibration_factor(true), initial);
        }
        for _ in 0..8 {
            cost.observe_neural_round(
                &mut guard, true, false, 500., &parents, &surv, &surv, &path, 5,
            );
        }
        assert_eq!(guard.cooldown_remaining(), 3);
        assert!(cost.calibration_factor(true) > initial);
    }

    #[test]
    fn qwen4_dspark_guard_v2_protects_high_entropy_and_resets() {
        let mut cost = Qwen4SpecCost::new();
        let mut guard = model::dflash::DsparkGuard::new();

        // 1. Before any V(1) measurement, borderline Qwen4 prose triggers a 1-step calibration
        //    plain verify after CAL_PLAIN_AFTER_OBS (= 2) neural steps.
        assert!(!cost.inner().has_plain_obs());
        for _ in 0..model::dflash::DsparkGuard::CAL_PLAIN_AFTER_OBS {
            let plain_tps = 1000.0 / cost.inner().plain_verify_ms();
            guard.observe_neural_step_with_plain_obs(
                1,
                38.0,
                plain_tps,
                cost.inner().has_plain_obs(),
            );
        }
        assert!(guard.cal_plain_pending());
        assert!(guard.should_bypass_neural());
        assert_eq!(guard.cal_plain_steps(), 1);
        assert!(!guard.is_probing());

        // 2. Calibration plain step runs width-1 verify (32.0 ms -> 31.25 tok/s) and anchors V(1).
        cost.observe_verify_tree(1, 0, 32.0);
        assert!(cost.inner().has_plain_obs());
        assert!((cost.inner().plain_verify_ms() - 32.0).abs() < 1e-6);

        // 3. Sustained low-yield prose (1 tok in 42 ms = 23.8 tok/s < 0.985 * 31.25) trips
        //    DsparkGuard v2 after LOW_STREAK_TRIGGER (= 3) steps into [6, 12, 24] cooldown.
        for _ in 0..model::dflash::DsparkGuard::LOW_STREAK_TRIGGER {
            let plain_tps = 1000.0 / cost.inner().plain_verify_ms();
            guard.observe_neural_step_with_plain_obs(
                1,
                42.0,
                plain_tps,
                cost.inner().has_plain_obs(),
            );
        }
        assert_eq!(guard.cooldown_remaining(), 6);
        for _ in 0..6 {
            assert!(guard.should_bypass_neural());
        }
        assert!(guard.is_probing());
        assert!(!guard.should_bypass_neural());

        // 4. Successful 1-probe (e.g. code/edit 4 toks in 60 ms = 66.7 tok/s) re-engages!
        let plain_tps = 1000.0 / cost.inner().plain_verify_ms();
        guard.observe_neural_step_with_plain_obs(4, 60.0, plain_tps, cost.inner().has_plain_obs());
        assert!(!guard.is_probing());
        assert_eq!(guard.cooldown_remaining(), 0);
        assert_eq!(guard.cooldown_tier(), 0);

        // 5. Reset clears cooldown/streak cleanly on new prompt / checkpoint restore.
        let mut steps = 0u32;
        while guard.cooldown_remaining() == 0 && steps < 20 {
            guard.observe_neural_step_with_plain_obs(1, 45.0, plain_tps, true);
            steps += 1;
        }
        assert_eq!(guard.cooldown_remaining(), 6);
        guard.reset();
        assert_eq!(guard.cooldown_remaining(), 0);
        assert_eq!(guard.cooldown_tier(), 0);
        assert_eq!(guard.low_streak(), 0);
        assert!(!guard.is_probing());
        assert!(!guard.cal_plain_pending());
    }

    #[test]
    fn relaxed_tiers_follow_exact_sibling_before_considering_margin() {
        for cfg in [
            crate::engine::FastConfig::default_near_lossless(),
            crate::engine::FastConfig::default_turbo(),
        ] {
            let mut path = [0; 4];
            let mut out = Vec::new();
            let n = walk_verified_tree_path_relaxed(
                &[10, 11, 12, 13],
                &[-1, 0, 0, 2],
                4,
                |lane| [12, 99, 13, 14][lane],
                cfg.relax_delta,
                &[],
                |_| 10.0,
                |_| 9.99,
                &mut path,
                &mut out,
            );
            assert_eq!(&path[..n], &[0, 2, 3]);
            assert_eq!(out, [12, 13, 14]);
        }
    }

    #[test]
    fn qwen4_lever_a_verify_relax_cpp_and_rust_walk() {
        // 1. C++ Lever A selftest: L1 cand_val capture, strict_toks lock, relax_delta == 0.0
        //    bit-exactness, and Two-Wave Conditional Head Wave-A/Wave-B synchronization!
        #[cfg(target_arch = "aarch64")]
        {
            extern "C" {
                fn fg_selftest_verify_relax(nth: std::os::raw::c_int) -> std::os::raw::c_int;
            }
            assert_eq!(
                unsafe { fg_selftest_verify_relax(1) },
                0,
                "Lever A verify_relax C++ selftest failed at nth=1"
            );
            assert_eq!(
                unsafe { fg_selftest_verify_relax(8) },
                0,
                "Lever A verify_relax C++ selftest failed at nth=8"
            );
        }

        // 2. Rust `walk_verified_tree_path_relaxed` semantics:
        // Tree: 0 -> 1 -> 2, plus sibling 0 -> 3 -> 4.
        let vtoks = [10i32, 20, 30, 21, 40];
        let parents = [-1i32, 0, 1, 0, 3];
        // Target argmaxes: node 0 predicts 99 (near-tie with child 3 tok=21, gap 0.12; child 1 gap 0.35),
        // node 3 predicts 40 (exact match with child 4), node 4 predicts 55 (no child -> reject!).
        let am = [99u32, 30, 77, 40, 55];
        let max_vals = [10.0f32, 8.0, 6.0, 9.0, 7.5];
        let cand_vals = [f32::NEG_INFINITY, 9.65, 8.0, 9.88, 9.0];

        // 2a. Strict (`relax_delta == 0.0`): rejects immediately at root, 100% identical to `walk_verified_tree_path`.
        let mut p_strict = [0i32; 8];
        let mut am_strict = Vec::new();
        let cm_strict = walk_verified_tree_path_relaxed(
            &vtoks,
            &parents,
            5,
            |u| am[u],
            0.0,
            &[],
            |u| max_vals[u],
            |ln| cand_vals[ln],
            &mut p_strict,
            &mut am_strict,
        );
        let mut p_ref = [0i32; 8];
        let mut am_ref = Vec::new();
        let cm_ref =
            walk_verified_tree_path(&vtoks, &parents, 5, |u| am[u], &mut p_ref, &mut am_ref);
        assert_eq!(cm_strict, cm_ref);
        assert_eq!(&p_strict[..cm_strict], &p_ref[..cm_ref]);
        assert_eq!(am_strict, am_ref);
        assert_eq!(cm_strict, 1);
        assert_eq!(am_strict, vec![99]);

        // 2b. Fast (`relax_delta == 0.20`): accepts child 3 (gap 0.12 <= 0.20), then exact child 4,
        //     and emits exact `55` on final rejection! Emitted sequence matches committed child tokens!
        let mut p_fast = [0i32; 8];
        let mut am_fast = Vec::new();
        let cm_fast = walk_verified_tree_path_relaxed(
            &vtoks,
            &parents,
            5,
            |u| am[u],
            0.20,
            &[151645, 151657], // EOG / <tool_call> (99 not locked)
            |u| max_vals[u],
            |ln| cand_vals[ln],
            &mut p_fast,
            &mut am_fast,
        );
        assert_eq!(cm_fast, 3);
        assert_eq!(&p_fast[..cm_fast], &[0, 3, 4]);
        assert_eq!(am_fast, vec![21, 40, 55]);

        // 2c. Special-token lock (`99` in `strict_tokens`, e.g. EOG or `<tool_call>`):
        //     NEVER relaxes at root; stops at commit_m == 1 and emits exact `99`!
        let mut p_lock = [0i32; 8];
        let mut am_lock = Vec::new();
        let cm_lock = walk_verified_tree_path_relaxed(
            &vtoks,
            &parents,
            5,
            |u| am[u],
            0.20,
            &[99, 151645],
            |u| max_vals[u],
            |ln| cand_vals[ln],
            &mut p_lock,
            &mut am_lock,
        );
        assert_eq!(cm_lock, 1);
        assert_eq!(&p_lock[..cm_lock], &[0]);
        assert_eq!(am_lock, vec![99]);

        // 2d. Exact argmax child is ALWAYS preferred over a higher-cand_val relaxed sibling,
        //     and among multiple passing relaxed siblings the highest `cand_val` wins!
        let am_exact = [20u32, 30, 77, 40, 55];
        let mut p_exact = [0i32; 8];
        let mut am_out_exact = Vec::new();
        let cm_exact = walk_verified_tree_path_relaxed(
            &vtoks,
            &parents,
            5,
            |u| am_exact[u],
            0.20,
            &[],
            |u| max_vals[u],
            |ln| cand_vals[ln],
            &mut p_exact,
            &mut am_out_exact,
        );
        assert_eq!(cm_exact, 3);
        assert_eq!(&p_exact[..cm_exact], &[0, 1, 2]);
        assert_eq!(am_out_exact, vec![20, 30, 77]);
    }

    #[test]
    fn qwen4_mode_spec_cost_isolates_strict_and_fast_calibration_emas() {
        let mut cost = ModeSpecCost::new();
        let parents = [-1i32, 0, 1, 2, 3];
        let raw_surv = [1.0f32, 0.50, 0.25, 0.125, 0.0625];

        // Calibrate strict mode with moderate acceptance (commit_m = 2, 1 draft accepted).
        cost.set_fast(false);
        for _ in 0..16 {
            cost.observe_verify_tree(5, 0, 48.0);
            cost.observe_tree_acceptance_raw(&parents, &raw_surv, &raw_surv, &[0, 1], 5, true);
        }
        let strict_cal_before = cost.calibration_factor(true);
        let strict_v5_before = cost.predict_verify_ms(5);

        // Switch to fast mode: observe 100% acceptance (commit_m = 5) and faster pruned MoE verify (34 ms).
        cost.set_fast(true);
        for _ in 0..32 {
            cost.observe_verify_tree(5, 0, 34.0);
            cost.observe_tree_acceptance_raw(
                &parents,
                &raw_surv,
                &raw_surv,
                &[0, 1, 2, 3, 4],
                5,
                true,
            );
        }
        let fast_cal = cost.calibration_factor(true);
        let fast_v5 = cost.predict_verify_ms(5);
        assert!(
            fast_cal > strict_cal_before + 0.10,
            "fast mode EMA should learn higher acceptance: fast={fast_cal:.3} vs strict={strict_cal_before:.3}"
        );
        assert!(
            fast_v5 < strict_v5_before - 5.0,
            "fast mode latency curve should track pruned verify speed: fast={fast_v5:.2}ms vs strict={strict_v5_before:.2}ms"
        );

        // Switch back to strict mode: strict EMA and latency curve MUST be 100% unchanged!
        cost.set_fast(false);
        assert_eq!(
            cost.calibration_factor(true).to_bits(),
            strict_cal_before.to_bits(),
            "fast observations must never drift strict tree acceptance EMA"
        );
        assert_eq!(
            cost.predict_verify_ms(5).to_bits(),
            strict_v5_before.to_bits(),
            "fast observations must never drift strict verify latency curve"
        );
    }

    #[test]
    fn qwen4_turbo_keeps_close_calls_and_respects_gap_overrides() {
        use crate::engine::FastConfig;
        let mut cfg = FastConfig::default_turbo();
        for cap in [
            None,
            Some("0"),
            Some("-1"),
            Some("NaN"),
            Some("inf"),
            Some("6"),
        ] {
            assert_eq!(qwen4_gap_lock(cfg, cap), cfg.gap_lock);
        }
        let lock = qwen4_gap_lock(cfg, Some("1.2"));
        let margin = |gap| effective_relax_delta(cfg.relax_delta, lock, gap, 0.0, 1, 2, &[], &[]);
        assert!(margin(0.7) > 0.7);
        assert!(margin(0.8) < 0.8);
        assert_eq!(margin(1.2), 0.0);
        cfg.gap_lock = 0.0;
        assert_eq!(qwen4_gap_lock(cfg, Some("1.2")), 0.0);
        let fast = FastConfig::default_near_lossless();
        assert_eq!(qwen4_gap_lock(fast, Some("1.2")), fast.gap_lock);
    }

    #[test]
    fn swap_budget_prices_only_unlocked_winners() {
        let mut budget = SwapBudget::new();
        let mut walk = |locked: &[u32]| {
            let mut out = Vec::new();
            walk_verified_tree_path_relaxed_v2(
                &[1, 3, 4],
                &[-1, 0, 0],
                3,
                |_| 2,
                1.,
                0.,
                locked,
                &[],
                |_| 2.,
                |_| 1.5,
                |i| if i == 1 { 1.4 } else { 1.5 },
                Some(&mut budget),
                &mut [0; 3],
                &mut out,
            );
            out[0]
        };
        assert_eq!(walk(&[2]), 2);
        assert_eq!(walk(&[3, 4]), 2);
        assert_eq!(walk(&[]), 4);
        assert_eq!(walk(&[]), 4);
        assert_eq!(walk(&[]), 2);
        for _ in 0..6 {
            assert_eq!(walk(&[2]), 2);
        }
        assert_eq!(walk(&[]), 4);
        assert!(!budget.accept(f64::NAN));
        assert!(!budget.accept(-1.));
    }

    #[test]
    fn v0511_gap12_adaptive_relax_and_2bit_token_lock_tiers() {
        // Pack a 2-bit table covering tokens 0..128 with default tier 2 (NORMAL).
        let mut tiers = vec![0xAAu8; 32]; // 0b10_10_10_10 -> NORMAL (2)
        let set_tier = |tbl: &mut [u8], tok: u32, tr: u8| {
            let bi = (tok as usize) >> 2;
            let sh = ((tok as usize) & 3) * 2;
            tbl[bi] = (tbl[bi] & !(3u8 << sh)) | ((tr & 3u8) << sh);
        };
        set_tier(&mut tiers, 10, 0); // HARD_LOCK (syntax/digit/op)
        set_tier(&mut tiers, 20, 1); // TIGHT (0.35x)
        set_tier(&mut tiers, 30, 2); // NORMAL (1.0x)

        assert_eq!(token_lock_tier(10, &[], &tiers), 0);
        assert_eq!(token_lock_tier(20, &[], &tiers), 1);
        assert_eq!(token_lock_tier(30, &[], &tiers), 2);
        // strict_tokens always forces tier 0 regardless of table.
        assert_eq!(token_lock_tier(30, &[30], &tiers), 0);

        // gap_lock = 2.0, relax_delta = 1.0:
        // - pred=30 (NORMAL), cand=31 (NORMAL), gap12=0.5 -> gf = 1.0 - 0.25 = 0.75 -> delta_eff = 0.75
        let d1 = effective_relax_delta(1.0, 2.0, 10.0, 9.5, 30, 31, &[], &tiers);
        assert!((d1 - 0.75).abs() < 1e-6, "got {d1}");
        // - gap12 = 1.8 -> gf = clamp(1 - 0.9, 0.25, 1.0) = 0.25 -> delta_eff = 0.25
        let d2 = effective_relax_delta(1.0, 2.0, 10.0, 8.2, 30, 31, &[], &tiers);
        assert!((d2 - 0.25).abs() < 1e-6, "got {d2}");
        // - gap12 = 2.0 >= gap_lock -> locked (0.0)
        assert_eq!(
            effective_relax_delta(1.0, 2.0, 10.0, 8.0, 30, 31, &[], &tiers),
            0.0
        );
        // - pred HARD_LOCK or cand HARD_LOCK -> 0.0
        assert_eq!(
            effective_relax_delta(1.0, 2.0, 10.0, 9.9, 10, 31, &[], &tiers),
            0.0
        );
        assert_eq!(
            effective_relax_delta(1.0, 2.0, 10.0, 9.9, 30, 10, &[], &tiers),
            0.0
        );
        // - pred TIGHT (scale 0.35), gap12 = 0.0 -> delta_eff = 0.35
        let d3 = effective_relax_delta(1.0, 2.0, 10.0, 10.0, 20, 31, &[], &tiers);
        assert!((d3 - 0.35).abs() < 1e-6, "got {d3}");

        assert_eq!(
            effective_relax_delta(1.0, 2.0, 10.0, 10.0, 31, 20, &[], &tiers),
            d3
        );

        // End-to-end tree walk with gap_lock + 2-bit tiers:
        // Chain 0 -> 1(tok=31) -> 2(tok=32); node 0 pred=30 (max=10.0, sec=9.5, gap12=0.5),
        // cand 1 has val 9.30 (diff = 0.70 <= delta_eff=0.75 -> accepted!).
        let vtoks = [1i32, 31, 32];
        let parents = [-1i32, 0, 1];
        let max_v = [10.0f32, 10.0, 10.0];
        let sec_v = [9.5f32, 7.0, 9.0]; // node 1 has gap12=3.0 >= gap_lock=2.0 -> locked!
        let cand_v = [0.0f32, 9.30, 9.95]; // lane 2 diff=0.05 would relax without gap_lock!
        let am = [30u32, 40, 50];
        let mut path = [0i32; 4];
        let mut out = Vec::new();
        let cm = walk_verified_tree_path_relaxed_v2(
            &vtoks,
            &parents,
            3,
            |u| am[u],
            1.0,
            2.0,
            &[],
            &tiers,
            |u| max_v[u],
            |u| sec_v[u],
            |ln| cand_v[ln],
            None,
            &mut path,
            &mut out,
        );
        assert_eq!(cm, 2, "node 0 relaxes to 1, node 1 is gap_locked -> stop");
        assert_eq!(&path[..cm], &[0, 1]);
        assert_eq!(out, vec![31, 40]);
    }

    #[test]
    fn relaxed_walk_stops_at_cumulative_margin_and_refills_on_exact_hits() {
        // Three gaps of 1 exhaust the budget. An exact hit restores 0.15,
        // enough for the final 0.125 gap.
        for exact in [false, true] {
            let mut path = [0; 6];
            let mut out = Vec::new();
            let len = walk_verified_tree_path_relaxed_v2(
                &[1, 31, 32, 33, 34, 35],
                &[-1, 0, 1, 2, 3, 4],
                6,
                |i| if exact && i == 3 { 34 } else { 30 },
                1.0,
                0.0,
                &[],
                &[],
                |_| 10.0,
                |_| 9.875,
                |i| if i <= 3 { 9.0 } else { 9.875 },
                None,
                &mut path,
                &mut out,
            );
            assert_eq!(len, if exact { 6 } else { 4 });
            assert_eq!(out.last(), Some(&30));
        }
    }

    #[test]
    fn approximate_targets_cannot_reuse_route_plans() {
        assert!(exact_route_target(0., 0., 0, false, false, false));
        assert!(!exact_route_target(0.01, 0., 0, false, false, false));
        assert!(!exact_route_target(0., 0.01, 0, false, false, false));
        assert!(!exact_route_target(0., 0., 512, false, false, false));
        assert!(!exact_route_target(0., 0., 0, true, false, false));
        assert!(!exact_route_target(0., 0., 0, false, true, false));
        assert!(!exact_route_target(0., 0., 0, false, false, true));
    }

    #[test]
    fn v0511_fast_two_block_unlock_sam3_and_hot_prefix_32k() {
        assert_eq!(DFLASH2_DEFAULT_HOT_PREFIX, 32_768);

        let mut cost = model::dflash::SpecCostModel::new();
        for _ in 0..32 {
            cost.observe_draft(6.5);
        }
        let chain =
            |s, ms| should_chain_second_block_for_mode(&cost, true, true, false, 16, s, 4.5, 8, ms);
        let explicit = |off, budget| {
            ecospec_two_block_verify_cap(&cost, true, true, off, budget, 0.40, 4.5, 8, 6.5)
        };
        assert_eq!(explicit(false, 16), Some(16));
        assert_eq!(explicit(true, 16), None);
        assert_eq!(explicit(false, 4), None);
        assert!(chain(0.55, 6.));
        assert!(!chain(0.54, 6.));
        assert!(!chain(0.55, 6.1));
        assert!(!should_chain_second_block_for_mode(
            &cost, false, true, true, 16, 0.40, 4.5, 8, 6.5
        ));
        let mut modes = ModeSpecCost::new();
        modes.set_fast(true);
        modes.observe_streak(7, true);
        assert_eq!(modes.mean_acc, None);
        modes.observe_streak(5, false);
        assert_eq!(modes.streak_thresholds(0.035, 0.055), (0.015, 0.020));
        for _ in 0..4 {
            modes.observe_streak(7, false);
        }
        assert_eq!(modes.streak_thresholds(0.035, 0.055), (0., 0.));
        modes.set_fast(false);
        assert_eq!(modes.mean_acc, None);

        // 2. SAM_MIN_MATCH=3 in :fast vs 5 in :strict.
        let mut sam = model::dflash::SuffixAutomaton::new();
        // History: [100, 101, 102, 201, 202, 203, 204, 205] then repeat 3-token trigger [100, 101, 102].
        for &tok in &[100u32, 101, 102, 201, 202, 203, 204, 205, 999, 100, 101] {
            sam.extend(tok);
        }
        let mut out = Vec::new();
        let (hit_strict, _) = try_sam_bypass_with_min_match(
            &sam,
            true,
            None,
            &[100, 101, 102],
            102,
            5,
            6,
            8,
            &mut out,
        );
        assert!(
            !hit_strict,
            "3-token match must not trigger strict SAM (min=5)"
        );
        let (hit_fast, _) = try_sam_bypass_with_min_match(
            &sam,
            true,
            None,
            &[100, 101, 102],
            102,
            3,
            4,
            8,
            &mut out,
        );
        assert!(hit_fast, "3-token match must trigger fast SAM (min=3)");
        assert_eq!(&out[..4], &[201, 202, 203, 204]);
    }

    #[test]
    fn v0511_tool_call_jump_forward_draft_and_hybrid_placement() {
        // 1. Deterministic <tool_call> jump-forward draft table.
        let tbl = ToolCallJumpTable {
            rules: vec![
                (vec![1000, 10], vec![1001, 1002]), // <tool_call>\n -> <function=
                (vec![1000], vec![10, 1001, 1002]), // <tool_call> -> \n<function=
                (vec![1010], vec![10, 1011]),       // </function> -> \n</tool_call>
            ],
            fn_prefix: vec![1001, 1002],
            param_prefix: vec![10, 1003, 1004],
            tag_close: vec![1005, 10],         // >\n
            param_open_cont: vec![1003, 1004], // <parameter=
        };
        let history = vec![
            1001, 1002, 500, 501, 1005, 10, // <function=read_file>\n
            10, 1003, 1004, 600, 1005, 10, // \n<parameter=path>\n
            999, 998, 1001, 1002, // current output ending in <function=
        ];
        let mut out = Vec::new();
        assert!(tbl.try_jump(&history, &[55, 1000, 10], 8, &mut out));
        assert_eq!(out, vec![1001, 1002]);
        assert!(tbl.try_jump(&history, &[55, 1000], 8, &mut out));
        assert_eq!(out, vec![10, 1001, 1002]);
        assert!(tbl.try_jump(&history, &[55, 1001, 1002], 8, &mut out));
        assert_eq!(out, vec![500, 501, 1005, 10, 1003, 1004]);
        assert!(tbl.try_jump(&history, &[55, 10, 1003, 1004], 8, &mut out));
        assert_eq!(out, vec![600, 1005, 10]);
        assert!(!tbl.try_jump(&history, &[1, 2, 3], 8, &mut out));

        // 2. Hybrid Prime-core placement prefers Prime cores (capacity=1024) over Efficiency (512).
        let root = std::env::temp_dir().join(format!(
            "oxe-qwen4-hybrid-placement-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&root);
        // CPUs 0..4 efficiency (cap=512), CPUs 4..12 prime across two L2 clusters (cap=1024).
        for id in 0..12usize {
            let cdir = root.join(format!("cpu{id}"));
            std::fs::create_dir_all(cdir.join("cache/index2")).unwrap();
            let (cap, list) = if id < 4 {
                ("512\n", "0-3\n")
            } else if id < 8 {
                ("1024\n", "4-7\n")
            } else {
                ("1024\n", "8-11\n")
            };
            std::fs::write(cdir.join("cpu_capacity"), cap).unwrap();
            std::fs::write(cdir.join("cache/index2/shared_cpu_list"), list).unwrap();
        }
        let base: Vec<usize> = (0..12).collect();
        let chosen = qwen4exp::graph::executor_cpus(&root, &base, 6);
        assert_eq!(chosen.len(), 6);
        assert!(
            chosen.iter().all(|&c| c >= 4),
            "hybrid placement must pick Prime cores 4..12, got {chosen:?}"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn v0512_qwen4_reanchored_sam_cheap_tree_and_drop_cost_calibration() {
        // 1. Indentation-aware + 1-token skip-anchor re-anchoring in `try_sam_bypass_reanchored`.
        let indent_tbl = model::dflash::IndentReanchorTable::from_encoder(|s| match s {
            "\n    " => Some(20),
            "\n        " => Some(24),
            _ => None,
        });
        let mut live_sam = model::dflash::SuffixAutomaton::new();
        // Historical line with 4-space indent (20) followed by continuation + another 4-space indent.
        let hist = [
            20, 400, 401, 402, 403, 404, 20, 405, 406, 407, 408, 409,
            // Edited line with 8-space indent (24): `[24, 400, 401, 402]` (anchor = 403, 5-token match)
            999, 24, 400, 401, 402,
        ];
        live_sam.extend_slice(&hist);
        let mut tail_buf = [0u32; crate::workspace_sam::SAM_QUERY_WINDOW];
        let tlen = build_workspace_sam_tail(live_sam.tokens(), 403, &mut tail_buf);
        let mut out = Vec::new();
        let hit = try_sam_bypass_reanchored(
            &live_sam,
            true,
            None,
            &indent_tbl,
            &tail_buf[..tlen],
            403,
            5,
            6,
            8,
            &mut out,
        );
        assert!(
            matches!(hit, Some((model::dflash::LinearCopySource::ReanchoredSam, ml, false)) if ml >= 5),
            "indent re-anchor must fire in Qwen4 SAM bypass: {hit:?}"
        );
        assert_eq!(
            out,
            vec![404, 24, 405, 406, 407, 408, 409, 999],
            "next-line indent must remap 20 -> 24"
        );

        // 2. CheapTree (`0.00 ms` neural draft) grafts short SAM + N-gram + Ouroboros into
        //    CandidateTree and selects a multi-token tree via zero-draft Sequoia 2D DP.
        let mut qcost = Qwen4SpecCost::new();
        qcost.observe_verify(1, 22.0);
        qcost.observe_verify(4, 28.0);
        let mut lookup = PromptLookup::new();
        lookup.extend(&[10, 11, 12, 13, 14, 15, 16, 17, 99, 10, 11, 12]);
        let ouro = model::dflash::OuroborosPool::new();
        let rec = model::dflash::TokenRecycler::new();
        let mut cand = model::dflash::CandidateTree::root_only(13);
        let mut buf = Vec::new();
        let grafted = graft_cheap_hints_into_candidate_tree(
            &model::dflash::SuffixAutomaton::new(),
            false,
            false,
            None,
            &lookup,
            &ouro,
            &rec,
            Some(12),
            13,
            &[10, 11, 12, 13],
            7,
            16,
            &mut buf,
            &mut cand,
        );
        assert!(grafted && cand.len >= 4);
        let sel = qcost.select_optimal_subtree_2d_with_draft_ms(&cand, 8, 1.0, 0.0);
        assert!(
            sel.len >= 3,
            "CheapTree DP should select N-gram chain during cooldown: len={}",
            sel.len
        );

        // 3. `Qwen4SpecCost::observe_verify_tree_with_drop` blends planned & active widths.
        let mut qcost2 = Qwen4SpecCost::new();
        qcost2.observe_verify_tree_with_drop(12, 4, 0, 0, 20, 40, 45.0);
        assert_eq!(
            qcost2.chain_obs[4], 0,
            "dropped 12->4 must not skew chain_obs[4]"
        );
        assert_eq!(
            qcost2.chain_obs[8], 1,
            "blended effective width 8 must record observation"
        );
        assert!(!qcost2.inner().has_plain_obs());
    }

    #[test]
    fn v0513_1b_1c_qwen4_reanchor_min5_and_high_conf_exact_copy() {
        let indent_tbl = model::dflash::IndentReanchorTable::from_encoder(|s| match s {
            " " => Some(19),
            "\n    " => Some(20),
            "\n        " => Some(24),
            _ => None,
        });
        assert!(
            !indent_tbl.is_indent(19),
            "single space must be excluded from Qwen4 IndentReanchorTable"
        );

        let mut live_sam = model::dflash::SuffixAutomaton::new();
        // Historical `[20, 400, 20, 401, 402, 403, 404, 405, 406]`; edited tail `[24, 400, 24]` + anchor `401`:
        // - Exact LiveSam only matches `[401]` (len 1 < min_match=3 -> misses).
        // - Shifted indent matches `[20, 400, 20, 401]` (len 4 < reanchor_live_min=5 -> MUST reject!).
        live_sam.extend_slice(&[20, 400, 20, 401, 402, 403, 404, 405, 406, 999, 24, 400, 24]);
        let mut tail_buf = [0u32; crate::workspace_sam::SAM_QUERY_WINDOW];
        let tlen4 = build_workspace_sam_tail(live_sam.tokens(), 401, &mut tail_buf);
        let mut out = Vec::new();
        // Even in `:fast` mode (`min_match = 3`), live re-anchor MUST NOT fire below 5 tokens!
        let short_hit = try_sam_bypass_reanchored(
            &live_sam,
            true,
            None,
            &indent_tbl,
            &tail_buf[..tlen4],
            401,
            3,
            4,
            15,
            &mut out,
        );
        assert!(
            short_hit.is_none(),
            "4-token shifted indent match must be rejected (reanchor_live_min >= 5): {short_hit:?}"
        );

        // High-confidence exact copy detection for Qwen4 `surv_len = 0` fast path (Fix 1C).
        let mut est = model::dflash::CopySurvivalEstimator::new();
        assert!(est.is_high_confidence_exact(model::dflash::LinearCopySource::LiveSam, 8));
        assert!(est.is_high_confidence_exact(model::dflash::LinearCopySource::WorkspaceSam, 8));
        assert!(est.is_high_confidence_exact(model::dflash::LinearCopySource::ToolJump, 8));
        assert!(!est.is_high_confidence_exact(model::dflash::LinearCopySource::LiveSam, 5));
        assert!(!est.is_high_confidence_exact(model::dflash::LinearCopySource::ReanchoredSam, 12));
        // After 2 full accepts, even shorter exact matches qualify; ReanchoredSam stays capped to 8 until proven.
        assert_eq!(est.reanchor_draft_cap(15), 8);
        est.observe(model::dflash::LinearCopySource::LiveSam, 15, 15);
        est.observe(model::dflash::LinearCopySource::LiveSam, 15, 15);
        assert!(est.is_high_confidence_exact(model::dflash::LinearCopySource::LiveSam, 5));
    }

    #[test]
    fn qwen4_thread_width_boundary() {
        for (decode, wide) in [(6, 8), (8, 12), (4, 4)] {
            for width in [1, 2, 3, 4, 8, 12, 16, 24, 1024] {
                assert_eq!(
                    active_threads(width, decode, wide),
                    if width <= 2 || (sched::is_snapdragon() && width < 64) {
                        decode
                    } else {
                        wide
                    }
                );
            }
        }
    }

    #[test]
    fn v0515_ecospec_qwen4_conditional_two_block_and_expert_byte_pricing() {
        let mut cost = Qwen4SpecCost::new();
        cost.set_expert_bytes(1_940_000);
        for _ in 0..8 {
            cost.observe_draft(2.5);
        }

        // Before observing expert overlap, strict default EcoSpec must NOT unlock 2-block.
        assert_eq!(
            ecospec_two_block_verify_cap(cost.inner(), false, false, false, 16, 0.80, 6.8, 8, 2.5),
            None
        );

        assert_eq!(
            ecospec_two_block_verify_cap(cost.inner(), true, false, false, 16, 0.80, 6.8, 8, 2.5),
            None,
            "relaxed mode alone must not bypass EcoSpec"
        );
        // Observe high-overlap copy/syntax chain (~31 unique experts/layer at T=8).
        for _ in 0..10 {
            cost.observe_unique_experts_with_drop(8, 8, 0, 0, 40, 40, 31.0);
        }
        // Strict default EcoSpec unlocks T = 9..12 (cap = 12) when S_7 >= 0.65 AND overlap justifies it!
        assert_eq!(
            ecospec_two_block_verify_cap(cost.inner(), false, false, false, 16, 0.78, 6.8, 8, 2.5),
            Some(12),
            "high-overlap Qwen4 strict mode with S_7=0.78 must unlock EcoSpec T=9..12 (cap=12)"
        );
        assert_eq!(
            ecospec_two_block_verify_cap(cost.inner(), true, false, false, 16, 0.78, 6.8, 8, 2.5),
            Some(12)
        );
        // S_7 < 0.65 stays blocked even with high expert overlap!
        assert_eq!(
            ecospec_two_block_verify_cap(cost.inner(), false, false, false, 16, 0.60, 5.8, 8, 2.5),
            None,
            "S_7 < 0.65 must NOT unlock EcoSpec 2-block"
        );
        // Explicit OXE_SPEC_2BLOCK=0 always disables 2-block.
        assert_eq!(
            ecospec_two_block_verify_cap(cost.inner(), false, false, true, 16, 0.85, 7.0, 8, 2.5),
            None
        );

        // Prose regime: high unique experts (~61/layer at T=8) blocks EcoSpec 2-block even at S_7=0.80,
        // and prices candidate trees higher in expert DRAM bytes than naive uniform width pricing.
        let mut prose = Qwen4SpecCost::new();
        prose.set_expert_bytes(1_940_000);
        for _ in 0..8 {
            prose.observe_draft(2.5);
        }
        for _ in 0..10 {
            prose.observe_unique_experts_with_drop(8, 8, 0, 0, 40, 40, 61.0);
        }
        assert_eq!(
            ecospec_two_block_verify_cap(prose.inner(), false, false, false, 16, 0.80, 6.8, 8, 2.5),
            None,
            "novel-token prose must NOT unlock EcoSpec 2-block"
        );

        // Compare tree selection on a candidate tree with weak prose tail + siblings:
        // EcoSpec expert-byte pricing yields strictly higher true tok/ms than uniform width pricing.
        let mut cand = model::dflash::CandidateTree::root_only(7);
        let mut par = 0usize;
        let mut s = 1.0f32;
        for (i, &p) in [0.82f32, 0.78, 0.75, 0.50, 0.44, 0.40, 0.38]
            .iter()
            .enumerate()
        {
            s *= p;
            par = cand.push(par, 50 + i as u32, s).unwrap();
        }
        let _ = cand.push(0, 90, 0.16);
        let _ = cand.push(1, 91, 0.14);
        let _ = cand.push(2, 92, 0.12);

        let mut uniform = model::dflash::SpecCostModel::for_dense(40, 2048, 8192);
        uniform.observe_draft(2.5);
        uniform.observe_verify(1, 17.5);
        uniform.observe_verify(8, 17.5 + 7.0 * 1.8);

        let sel_u = uniform.select_optimal_subtree_2d(&cand, 12, 1.0, 0.0);
        let sel_e = prose.select_optimal_subtree_2d(&cand, 12, 1.0, 0.0);
        let true_tps_u = sel_u.expected_tokens
            / (2.5 + prose.inner().concave_verify_ms(sel_u.len, sel_u.n_siblings));
        let true_tps_e = sel_e.expected_tokens
            / (2.5 + prose.inner().concave_verify_ms(sel_e.len, sel_e.n_siblings));
        assert!(
            true_tps_e > true_tps_u,
            "Qwen4 EcoSpec tree ({:.4} tok/ms, len={}) must beat uniform width pricing ({:.4} tok/ms, len={})",
            true_tps_e,
            sel_e.len,
            true_tps_u,
            sel_u.len
        );
    }

    #[test]
    fn v0515_qwen4_arith_id_distinguishes_qsa_attn_profile() {
        let id_qsa_on = format_qwen4_arith_id(Some("device"), None, false, "qsa-v2", false, "off");
        let id_qsa_off =
            format_qwen4_arith_id(Some("device"), None, false, "qsa-off", false, "off");
        let id_npu_off = format_qwen4_arith_id(None, None, false, "qsa-off", false, "off");
        assert_ne!(
            id_qsa_on, id_qsa_off,
            "Qwen4Engine::arith_id must differ between Wave 10B QSA-active and QSA-off/fallback"
        );
        assert_ne!(
            id_qsa_off, id_npu_off,
            "Qwen4Engine::arith_id must still distinguish NPU-enabled vs NPU-disabled"
        );
        assert!(id_qsa_on.contains("qsa=qsa-v2"), "{id_qsa_on}");
        assert!(id_qsa_off.contains("qsa=qsa-off"), "{id_qsa_off}");
        assert!(id_qsa_on.contains("w4a8_moe=0"), "{id_qsa_on}");
        assert!(!id_npu_off.contains("w4a8_moe"), "{id_npu_off}");
        assert!(
            !id_qsa_on.contains("w8a8="),
            "strict arith_id must stay unchanged when w8a8=off: {id_qsa_on}"
        );
    }

    #[test]
    fn v0516_qwen4_arith_id_distinguishes_w4a8_moe() {
        let id_strict = format_qwen4_arith_id(Some("device"), None, false, "qsa-v2", false, "off");
        let id_w4a8 = format_qwen4_arith_id(Some("device"), None, false, "qsa-v2", true, "off");
        assert_ne!(
            id_strict, id_w4a8,
            "Qwen4Engine::arith_id must separate Wave 12 W4A8 MoE checkpoints from strict checkpoints"
        );
        assert!(id_w4a8.contains("w4a8_moe=1"), "{id_w4a8}");
        assert!(id_strict.contains("w4a8_moe=0"), "{id_strict}");
    }

    #[test]
    fn v0517_qwen4_arith_and_state_id_isolate_w8a8_dense() {
        let a_strict = format_qwen4_arith_id(Some("device"), None, false, "qsa-v2", false, "off");
        let a_w8a8_sw = format_qwen4_arith_id(
            Some("device"),
            None,
            false,
            "qsa-v2",
            false,
            "w8a8-3p-swiglu-v2",
        );
        let a_w8a8_2p =
            format_qwen4_arith_id(Some("device"), None, false, "qsa-v2", false, "w8a8-2p");
        let a_both = format_qwen4_arith_id(
            Some("device"),
            None,
            false,
            "qsa-v2",
            true,
            "w8a8-3p-swiglu-v2",
        );
        assert_ne!(a_strict, a_w8a8_sw);
        assert_ne!(a_w8a8_sw, a_w8a8_2p);
        assert_ne!(a_w8a8_sw, a_both);
        assert!(!a_strict.contains("w8a8="), "{a_strict}");
        assert!(a_w8a8_sw.contains("w8a8=w8a8-3p-swiglu-v2"), "{a_w8a8_sw}");
        assert!(
            a_both.contains("w4a8_moe=1 fast_only=1 w8a8=w8a8-3p-swiglu-v2"),
            "{a_both}"
        );

        let s_strict = format_qwen4_state_id_prefix(65536, 8, 8, 1, false, false, "off");
        let s_w8a8 =
            format_qwen4_state_id_prefix(65536, 8, 8, 1, false, false, "w8a8-3p-swiglu-v2");
        let s_both = format_qwen4_state_id_prefix(65536, 8, 8, 1, false, true, "w8a8-3p-swiglu-v2");
        assert_ne!(
            s_strict, s_w8a8,
            "Qwen4Engine::state_id must separate W8A8 dense caches from strict caches"
        );
        assert_ne!(s_w8a8, s_both);
        assert!(!s_strict.contains("w8a8="), "{s_strict}");
        assert!(s_w8a8.ends_with(" w8a8=w8a8-3p-swiglu-v2"), "{s_w8a8}");
        assert!(
            s_both.ends_with(" w4a8_moe=1 fast_only=1 w8a8=w8a8-3p-swiglu-v2"),
            "{s_both}"
        );
    }

    #[test]
    fn verify_hmx_mode_gate_enables_in_fast_and_resets_in_strict() {
        let mut gate = VerifyHmxModeGate::default();
        assert_eq!(gate.resolve(4, false), 0, "default strict init must be 0");
        assert_eq!(
            gate.resolve(4, true),
            0,
            "default gate without NearLossless must stay 0"
        );

        let fast = FastMode::NearLossless(crate::engine::FastConfig::default_near_lossless());
        gate.set_mode(fast);
        assert_eq!(gate.resolve(4, true), 4, ":fast must enable configured min");
        assert_eq!(
            gate.resolve(4, false),
            0,
            "inactive fast levers must keep verify HMX disabled"
        );

        let turbo = FastMode::Turbo(crate::engine::FastConfig::default_turbo());
        gate.set_mode(turbo);
        assert_eq!(
            gate.resolve(4, true),
            4,
            ":turbo must enable configured min"
        );

        gate.set_mode(FastMode::Strict);
        assert_eq!(gate.resolve(4, true), 0, "Strict must reset gate to 0");
        assert_eq!(gate.resolve(4, false), 0, "Strict must keep gate at 0");

        let mut no_npu = crate::engine::FastConfig::default_near_lossless();
        no_npu.npu_verify = false;
        gate.set_mode(FastMode::NearLossless(no_npu));
        assert_eq!(
            gate.resolve(4, true),
            0,
            "npu_verify=false must keep verify HMX disabled"
        );

        gate.set_mode(fast);
        gate.clear_if_inactive(false);
        assert_eq!(
            gate.resolve(4, true),
            0,
            "direct reset to inactive levers must clear gate"
        );
    }
}
