//! Qwen4-35B-A3B text inference on OXE's native CPU graph, with repacked i8mm dense weights,
//! R4/SMMLA LFU expert streaming, and optional built-in blk.40 MTP speculative decoding.
use crate::engine::{Engine, EngineError, Result};
use qwen4exp::graph::{FgOptions, GraphCtx, GraphModel};
use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

// Marginal cost of an extra verify lane in a 256-expert MoE (~6 extra unique experts/layer +
// draft pass) is ~35-40% of a 1-token decode, so require both per-step confidence >= 0.45 and
// cumulative joint probability >= 0.35 across chained drafts.
const MTP_PROB_FLOOR: f32 = 0.45;
const MTP_CUM_PROB_FLOOR: f32 = 0.35;
const MTP_STATE_MAGIC: &[u8; 4] = b"MTP4";
const PL_MAX_DEPTH: usize = 5; // T = 6 (matches MAX_VERIFY)
const PL_HISTORY_CAP: usize = 32_768;
const PL_HISTORY_COMPACT: usize = 49_152;
const MTP_CUM_PRIOR: [f32; 4] = [0.75, 0.55, 0.40, 0.28];
const MTP_VERIFY_COST: [f32; 5] = [1.00, 1.16, 1.30, 1.44, 1.58];
const MTP_DRAFT_COST: f32 = 0.04;

/// O(1) multi-occurrence prompt-lookup N-gram drafter (stores up to 4 recent positions per key and
/// picks the candidate with the longest exact left-context match up to 12 tokens back), plus a
/// persistent 32K-token cross-turn 5-gram history ring that survives `reset()`.
/// Proposes up to `PL_MAX_DEPTH` (5) tokens in ~5 us with zero neural draft cost.
struct PromptLookup {
    toks: Vec<u32>,
    idx5: HashMap<u64, [u32; 4]>,
    idx4: HashMap<u64, [u32; 4]>,
    idx3: HashMap<u64, [u32; 4]>,
    hist_toks: Vec<u32>,
    hist_idx5: HashMap<u64, [u32; 4]>,
    hit_ewma: f32,
    cooldown: u8,
}

impl PromptLookup {
    fn new() -> Self {
        Self {
            toks: Vec::new(),
            idx5: HashMap::new(),
            idx4: HashMap::new(),
            idx3: HashMap::new(),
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
    ) -> Option<(usize, usize)> {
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
        best.map(|(_, take, end)| (end, take))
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
        self.toks.clear();
        self.idx5.clear();
        self.idx4.clear();
        self.idx3.clear();
        self.hit_ewma = 0.0;
        self.cooldown = 0;
    }

    fn push(&mut self, t: u32) {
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
        if len == 0 {
            self.clear();
        } else if len < self.toks.len() {
            self.toks.truncate(len);
        }
    }

    fn rebuild(&mut self, tokens: &[u32]) {
        self.clear();
        self.extend(tokens);
    }

    fn propose(&mut self, cur_tok: u32, max_k: usize) -> Vec<i32> {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return Vec::new();
        }
        let n = self.toks.len();
        if max_k < 2 || n < 4 {
            return Vec::new();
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
            if let Some((end, take)) =
                Self::best_match(&self.toks, n, &self.toks, cur_tok, slots, 5, cap5)
            {
                return self.toks[end..end + take]
                    .iter()
                    .map(|&t| t as i32)
                    .collect();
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
                if let Some((end, take)) =
                    Self::best_match(&self.toks, n, &self.toks, cur_tok, slots, 4, max_k)
                {
                    return self.toks[end..end + take]
                        .iter()
                        .map(|&t| t as i32)
                        .collect();
                }
            }
        }
        if self.hit_ewma >= 0.55 {
            let key3 = Self::pack3(self.toks[n - 2], self.toks[n - 1], cur_tok);
            if let Some(slots) = self.idx3.get(&key3) {
                if let Some((end, take)) =
                    Self::best_match(&self.toks, n, &self.toks, cur_tok, slots, 3, max_k)
                {
                    return self.toks[end..end + take]
                        .iter()
                        .map(|&t| t as i32)
                        .collect();
                }
            }
        }
        // Cross-turn fallback: strict 5-gram match against recent archived session turns.
        if let Some(slots) = self.hist_idx5.get(&key5) {
            if let Some((end, take)) = Self::best_match(
                &self.hist_toks,
                self.hist_toks.len(),
                &self.toks,
                cur_tok,
                slots,
                5,
                cap5,
            ) {
                return self.hist_toks[end..end + take]
                    .iter()
                    .map(|&t| t as i32)
                    .collect();
            }
        }
        Vec::new()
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

struct Qwen4Mtp {
    h_dim: usize,
    depth: usize,
    max_depth: usize,
    pending_h: Vec<f32>,
    synced: bool,
    pending_catchup: Option<(usize, Vec<i32>, Vec<f32>)>,
    last_toks: Vec<i32>,
    lbuf: Vec<f32>,
    hbuf: Vec<f32>,
    chain: Vec<f32>,
    cum_accept: [f32; 4],
    drafted: u64,
    accepted: u64,
}

impl Qwen4Mtp {
    fn new(h_dim: usize, depth: usize, max_depth: usize) -> Self {
        Self {
            h_dim,
            depth: depth.clamp(1, max_depth),
            max_depth,
            pending_h: vec![0.0; h_dim],
            synced: true,
            pending_catchup: None,
            last_toks: Vec::new(),
            lbuf: Vec::new(),
            hbuf: Vec::new(),
            chain: vec![0.0; h_dim],
            cum_accept: MTP_CUM_PRIOR,
            drafted: 0,
            accepted: 0,
        }
    }

    fn effective_depth(&self, cap: usize) -> usize {
        let cap = cap.min(self.cum_accept.len());
        if cap <= 1 {
            return cap;
        }
        let mut best_k = 1usize;
        let mut best_tps = 0.0f32;
        let mut expected = 1.0f32;
        for k in 1..=cap {
            expected += self.cum_accept[k - 1];
            let cost = MTP_VERIFY_COST[k] + MTP_DRAFT_COST * (k as f32);
            let tps = expected / cost;
            if tps > best_tps {
                best_tps = tps;
                best_k = k;
            }
        }
        best_k
    }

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

pub struct Qwen4Snapshot {
    pos: usize,
    rec: Vec<u8>,
    mtp: Option<(bool, Vec<f32>)>,
    toks: Vec<u32>,
}

pub struct Qwen4Engine {
    // Fields drop in order: ctx first (before experts / npu / gpu / model backing buffers are freed).
    ctx: GraphCtx,
    _experts: Option<Box<qwen4exp::qwen4_experts::Qwen4Experts>>,
    #[cfg(feature = "flash-npu")]
    _npu: Option<Box<qwen4exp::npu_prefill::Qwen4NpuPrefill>>,
    _gpu: Option<Box<qwen4exp::vk_prefill::Qwen4VkPrefill>>,
    _model: GraphModel,
    context: usize,
    threads: usize,
    threads_batch: usize,
    logits: Vec<f32>,
    logits_dirty_row: Option<usize>,
    state_id: Option<String>,
    mtp: Option<Qwen4Mtp>,
    lookup: PromptLookup,
}

impl Qwen4Engine {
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
        if !(1..=1_048_576).contains(&context) || threads == 0 || threads_batch == 0 {
            return Err(EngineError(
                "invalid Qwen4 context size or thread count".into(),
            ));
        }
        let weights = gguf::qwen4::Weights::open(path).map_err(EngineError)?;
        let mut model = GraphModel::qwen4_35b_from_weights(&weights).map_err(EngineError)?;
        #[cfg(feature = "flash-npu")]
        let npu = if let Some(mode) = npu_mode {
            let npu = qwen4exp::npu_prefill::Qwen4NpuPrefill::open(
                &weights,
                mode,
                qwen4exp::npu_prefill::DEFAULT_MIN_TOKENS,
            )
            .map_err(EngineError)?;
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
            Some(npu)
        } else {
            None
        };
        #[cfg(not(feature = "flash-npu"))]
        if let Some(mode) = npu_mode {
            return Err(EngineError(format!(
                "qwen4-npu: mode {mode:?} requires building with --features flash-npu"
            )));
        }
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
            let tri_mode = npu_mode.is_some();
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
        let mtp_attached = if spec_depth > 0 && cfg!(target_arch = "aarch64") {
            match model.attach_qwen4_35b_mtp(&weights, extra_vocab_ids) {
                Ok(attached) => attached,
                Err(e) => {
                    eprintln!("qwen4-mtp: disabled ({e})");
                    false
                }
            }
        } else {
            false
        };
        // The graph pads visible attention cells to 256 positions.
        let padded_ctx = context.next_multiple_of(256) as u32;
        let mut ctx = GraphCtx::try_new_kv(&model, padded_ctx, kv_v_q4).map_err(EngineError)?;
        if kv_v_q4 {
            eprintln!("qwen4-kv: enabled opt-in Q4_0 V-cache (K=Q8_0, V=Q4_0)");
        }
        #[cfg(feature = "flash-npu")]
        if let Some(ref npu) = npu {
            let ud =
                (&**npu as *const qwen4exp::npu_prefill::Qwen4NpuPrefill) as *mut std::ffi::c_void;
            // SAFETY: `_npu` is boxed (stable heap address) and dropped after `ctx`.
            unsafe {
                ctx.set_npu_mm_fn(
                    Some(qwen4exp::npu_prefill::Qwen4NpuPrefill::callback()),
                    ud,
                    npu.min_tokens,
                )
            };
        }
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
        let mtp = if mtp_attached {
            match ctx.mtp_init() {
                Ok(()) => {
                    qwen4exp::mtp_graph::set_verify_cache(true);
                    let h_dim = ctx.h_dim();
                    let d = spec_depth.clamp(1, 4);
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
        let experts = if cfg!(target_arch = "aarch64") {
            // KV/indexer pages in `GraphCtx` and `mtp_init` are lazily zeroed via `MADV_DONTNEED`,
            // so `MemAvailable` includes unfaulted KV headroom. Reserve graph scratch plus any
            // state beyond a 512 MiB soft window so 128K+ contexts stay OOM-safe while 64K
            // sessions gain extra resident-expert headroom.
            // 2-bank zero-copy GDN eliminates the 600 MiB dcs[4..7] verify snapshots (replacing them
            // with a single 60 MiB alt bank), freeing ~540 MiB for extra resident experts.
            let base_scratch = if mtp.is_some() {
                320u64 << 20
            } else {
                256u64 << 20
            };
            let kv_reserve = (ctx.state_bytes() as u64).saturating_sub(512u64 << 20);
            let extra_buf = base_scratch.saturating_add(kv_reserve);
            match qwen4exp::qwen4_experts::Qwen4Experts::open(&weights, path, extra_buf) {
                Ok(exp) => {
                    let ud = (&*exp as *const qwen4exp::qwen4_experts::Qwen4Experts)
                        as *mut std::ffi::c_void;
                    // SAFETY: `_experts` is boxed (stable heap address) and dropped after `ctx`.
                    unsafe {
                        ctx.set_expert_fn(
                            Some(qwen4exp::qwen4_experts::Qwen4Experts::callback()),
                            ud,
                        )
                    };
                    Some(exp)
                }
                Err(e) => {
                    eprintln!("qwen4-r4: disabled ({e}); falling back to mapped experts");
                    None
                }
            }
        } else {
            None
        };
        // Only overlap shexp ahead of routed experts when residency < 90% (frequent NVMe misses);
        // at >= 90% residency, zero-barrier FG_FUSE_COMB is faster.
        let overlap_shexp = experts.as_ref().is_some_and(|e| e.quota_per_layer < 230);
        ctx.set_options(&FgOptions {
            shexp_first: i32::from(overlap_shexp),
            batch_min_tokens: if experts.is_some() { 1 } else { 0 },
            rs_view: 1,
            executor: 1,
            // Enable all S-c fused phases with NEON fast paths (bar->param == 1) + 2-bank zero-copy GDN:
            // P1 folded hc_mix (1), P5 router (2), P6 shexp+combine (4), P2 hc_post (8),
            // P3+P4 GDN pre/post (16), and P7 attn pre/post (32).
            fuse: 1 | 2 | 4 | 8 | 16 | 32,
            ..FgOptions::default()
        });
        qwen4exp::graph::set_dense_gemm(true);
        let has_mtp = usize::from(mtp.is_some());
        let kv_tag = if kv_v_q4 { " kv=q80k_q40v" } else { "" };
        let state_id = weights.files.iter().try_fold(
            format!(
                "qwen4-compact-v3 ctx={context} threads={threads}/{threads_batch} mtp={has_mtp}{kv_tag}"
            ),
            |mut id, shard| {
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
            },
        );
        Ok(Self {
            ctx,
            _experts: experts,
            #[cfg(feature = "flash-npu")]
            _npu: npu,
            _gpu: gpu,
            _model: model,
            context,
            threads,
            threads_batch,
            logits: vec![0.; qwen4exp::model::N_VOCAB],
            logits_dirty_row: None,
            state_id,
            mtp,
            lookup: PromptLookup::new(),
        })
    }

    /// Flush any deferred blk.40 prefill/prompt-lookup catch-up pass.
    fn flush_mtp_catchup(&mut self) -> Result<()> {
        let Some(m) = &mut self.mtp else {
            return Ok(());
        };
        let Some((pos0, ids, hh)) = m.pending_catchup.take() else {
            return Ok(());
        };
        if !m.synced || ids.is_empty() {
            return Ok(());
        }
        let n_threads = if ids.len() == 1 {
            self.threads
        } else {
            self.threads_batch
        };
        self.ctx
            .mtp_step(&ids, &hh, pos0, n_threads, false, &mut [])
            .map_err(EngineError)?;
        Ok(())
    }

    fn prefill_inner(&mut self, tokens: &[u32], quiet: bool) -> Result<()> {
        if tokens.is_empty()
            || tokens.len() > self.context.saturating_sub(self.n_past())
            || tokens.iter().any(|&t| t as usize >= self.n_vocab())
        {
            return Err(EngineError("invalid Qwen4 token or context extent".into()));
        }
        let cur_pos = self.ctx.pos();
        // Keep deferred blk.40 catch-up bounded (~32 MiB) across multi-chunk quiet prefills,
        // and flush if any non-contiguous catch-up exists.
        let need_flush = self.mtp.as_ref().is_some_and(|m| {
            m.pending_catchup
                .as_ref()
                .is_some_and(|(p0, ids, _)| *p0 + ids.len() != cur_pos || ids.len() >= 1024)
        });
        if need_flush {
            self.flush_mtp_catchup()?;
        }
        self.logits_dirty_row = None;
        let ids = tokens.iter().map(|&t| t as i32).collect::<Vec<_>>();
        let n_threads = if ids.len() == 1 {
            self.threads
        } else {
            self.threads_batch
        };
        if let Some(m) = &mut self.mtp {
            if m.synced {
                let pos0 = self.ctx.pos();
                let n = ids.len();
                let h_dim = m.h_dim;
                m.hbuf.resize(n * h_dim, 0.0);
                if quiet {
                    self.ctx
                        .decode_h_quiet(&ids, n_threads, &mut m.hbuf)
                        .map_err(EngineError)?;
                } else if n == 1 {
                    // Width-1 verify is graph-cached and runs via ex_run (unlike uncached decode_h).
                    let n_vocab = self.logits.len();
                    m.lbuf.resize(n_vocab, 0.0);
                    self.ctx
                        .verify(&ids, n_threads, &mut m.lbuf, &mut m.hbuf)
                        .map_err(EngineError)?;
                    self.ctx.commit(1).map_err(EngineError)?;
                    self.logits.copy_from_slice(&m.lbuf[..n_vocab]);
                } else {
                    self.ctx
                        .decode_h(&ids, n_threads, &mut self.logits, &mut m.hbuf)
                        .map_err(EngineError)?;
                }
                self.lookup.extend(tokens);
                let append_existing = matches!(
                    &m.pending_catchup,
                    Some((p0, old_ids, _)) if *p0 + old_ids.len() == pos0
                );
                if append_existing {
                    let (_, old_ids, old_hh) = m.pending_catchup.as_mut().unwrap();
                    old_ids.extend_from_slice(&ids);
                    old_hh.reserve(n * h_dim);
                    old_hh.extend_from_slice(&m.pending_h);
                    if n > 1 {
                        old_hh.extend_from_slice(&m.hbuf[..(n - 1) * h_dim]);
                    }
                } else {
                    let mut hh = Vec::with_capacity(n * h_dim);
                    hh.extend_from_slice(&m.pending_h);
                    if n > 1 {
                        hh.extend_from_slice(&m.hbuf[..(n - 1) * h_dim]);
                    }
                    m.pending_catchup = Some((pos0, ids, hh));
                }
                m.pending_h
                    .copy_from_slice(&m.hbuf[(n - 1) * h_dim..n * h_dim]);
                return Ok(());
            }
        }
        if quiet {
            self.ctx
                .decode_quiet(&ids, n_threads)
                .map_err(EngineError)?;
        } else {
            self.ctx
                .decode(&ids, n_threads, &mut self.logits, None)
                .map_err(EngineError)?;
        }
        self.lookup.extend(tokens);
        Ok(())
    }

    /// Run one speculative cycle: first tries O(1) prompt-lookup N-gram drafting (up to 5 tokens,
    /// ~5 us, skipping blk.40 drafting completely); otherwise drafts with built-in blk.40 MTP head
    /// using adaptive EWMA depth. Verifies `[token, d_1..d_r]`, commits `1 + accepted`, and keeps
    /// blk.40 KV synced (deferring catch-up during prompt-lookup bursts).
    fn run_spec_cycle(
        &mut self,
        token: u32,
        need_all_logits: bool,
    ) -> Result<Option<(Vec<u32>, usize, Vec<u32>)>> {
        let pos = self.ctx.pos();
        let avail = self.context.saturating_sub(pos + 1);
        if avail == 0 {
            return Ok(None);
        }
        let (h_dim, mtp_synced, mtp_cap) = match &self.mtp {
            Some(m) => (m.h_dim, m.synced, m.depth.min(m.max_depth).min(avail)),
            None => return Ok(None),
        };
        if token as usize >= self.logits.len() {
            return Err(EngineError(format!("token {token} out of vocab")));
        }

        // Fast path: O(1) prompt-lookup N-gram draft (up to PL_MAX_DEPTH=5 tokens, T=6 verify).
        let pl_max = avail.min(PL_MAX_DEPTH);
        let pl_drafts = self.lookup.propose(token, pl_max);
        let used_pl = pl_drafts.len() >= 2;

        let drafts = if used_pl {
            pl_drafts
        } else {
            if !mtp_synced || mtp_cap == 0 {
                return Ok(None);
            }
            // If pending blk.40 catch-up ends right at `pos` and fits in the cached fused
            // `want == 1` slot (catch_n + 1 <= 6), fuse catch-up + draft step i=0 into ONE
            // blk.40 call (saving an entire blk.40 pass on every accepted cycle!).
            let fused_i0 = {
                let m = self.mtp.as_mut().unwrap();
                let can_fuse = matches!(
                    &m.pending_catchup,
                    Some((p0, ids, _)) if *p0 + ids.len() == pos && !ids.is_empty() && ids.len() + 1 <= 6
                );
                if can_fuse {
                    m.pending_catchup.take()
                } else {
                    None
                }
            };
            if fused_i0.is_none() {
                self.flush_mtp_catchup()?;
            }
            let m = self.mtp.as_mut().unwrap();
            let k = m.effective_depth(mtp_cap);
            // Propose up to `k` high-confidence draft tokens with the blk.40 head.
            // Low-confidence drafts (< MTP_PROB_FLOOR) are dropped before verify so we don't pay
            // MoE unique-expert bandwidth for unlikely guesses.
            let mut drafts = Vec::<i32>::with_capacity(k);
            let mut tok = token as i32;
            let mut h_in = m.pending_h.clone();
            let mut cum_p = 1.0f32;
            let mut fused_opt = fused_i0;
            for i in 0..k {
                let mut h_out = std::mem::take(&mut m.chain);
                let res = if i == 0 {
                    if let Some((p0, mut fids, mut fhh)) = fused_opt.take() {
                        fids.push(tok);
                        fhh.extend_from_slice(&h_in);
                        self.ctx
                            .mtp_step(&fids, &fhh, p0, self.threads, true, &mut h_out)
                    } else {
                        self.ctx
                            .mtp_step(&[tok], &h_in, pos, self.threads, true, &mut h_out)
                    }
                } else {
                    self.ctx
                        .mtp_step(&[tok], &h_in, pos + i, self.threads, true, &mut h_out)
                };
                m.chain = h_out;
                let (d, prob) = res
                    .map_err(EngineError)?
                    .ok_or_else(|| EngineError("mtp_step returned no draft".into()))?;
                cum_p *= prob;
                if prob < MTP_PROB_FLOOR || cum_p < MTP_CUM_PROB_FLOOR {
                    break;
                }
                drafts.push(d);
                tok = d;
                h_in.copy_from_slice(&m.chain);
            }
            drafts
        };

        let m = self.mtp.as_mut().unwrap();

        // Verify `[token, d_1..d_r]` in one batched pass
        let mut vtoks = Vec::<i32>::with_capacity(1 + drafts.len());
        vtoks.push(token as i32);
        vtoks.extend_from_slice(&drafts);
        let n = vtoks.len();
        let n_vocab = self.logits.len();
        m.hbuf.resize(n * h_dim, 0.0);

        let mut accepted = 0usize;
        let mut argmaxes = Vec::<u32>::with_capacity(n);
        if need_all_logits {
            m.lbuf.resize(n * n_vocab, 0.0);
            self.ctx
                .verify(&vtoks, self.threads, &mut m.lbuf, &mut m.hbuf)
                .map_err(EngineError)?;
            for (i, &d) in drafts.iter().enumerate() {
                let row = &m.lbuf[i * n_vocab..(i + 1) * n_vocab];
                let g = crate::sampling::argmax(row);
                argmaxes.push(g);
                if g == d as u32 {
                    accepted += 1;
                } else {
                    break;
                }
            }
            let commit_m = 1 + accepted;
            if argmaxes.len() < commit_m {
                let last_row = &m.lbuf[(commit_m - 1) * n_vocab..commit_m * n_vocab];
                argmaxes.push(crate::sampling::argmax(last_row));
            }
            self.logits
                .copy_from_slice(&m.lbuf[(commit_m - 1) * n_vocab..commit_m * n_vocab]);
            self.logits_dirty_row = None;
        } else {
            let mut am = [0i32; qwen4exp::mtp_graph::MAX_VERIFY];
            self.ctx
                .verify_argmax(&vtoks, self.threads, &mut am[..n], &mut m.hbuf)
                .map_err(EngineError)?;
            for (i, &d) in drafts.iter().enumerate() {
                let g = am[i] as u32;
                argmaxes.push(g);
                if g == d as u32 {
                    accepted += 1;
                } else {
                    break;
                }
            }
            let commit_m = 1 + accepted;
            if argmaxes.len() < commit_m {
                argmaxes.push(am[commit_m - 1] as u32);
            }
            // Defer the 1 MiB logits row copy unless save_state() actually needs it.
            self.logits_dirty_row = Some(commit_m - 1);
        }
        let commit_m = 1 + accepted;
        self.ctx.commit(commit_m).map_err(EngineError)?;
        m.drafted += drafts.len() as u64;
        m.accepted += accepted as u64;
        for &t in &vtoks[..commit_m] {
            self.lookup.push(t as u32);
        }

        if used_pl {
            self.lookup.observe(drafts.len(), accepted);
            if m.synced {
                // Defer blk.40 catch-up for all `commit_m` positions (including `pos`, since blk.40
                // drafting was skipped); consecutive prompt-lookup hits batch into a single pass.
                let append_existing = matches!(
                    &m.pending_catchup,
                    Some((p0, ids, _)) if *p0 + ids.len() == pos
                );
                if append_existing {
                    let (_, ids, hh) = m.pending_catchup.as_mut().unwrap();
                    ids.extend_from_slice(&vtoks[..commit_m]);
                    hh.extend_from_slice(&m.pending_h);
                    if commit_m > 1 {
                        hh.extend_from_slice(&m.hbuf[..(commit_m - 1) * h_dim]);
                    }
                } else {
                    let mut hh = Vec::with_capacity(commit_m * h_dim);
                    hh.extend_from_slice(&m.pending_h);
                    if commit_m > 1 {
                        hh.extend_from_slice(&m.hbuf[..(commit_m - 1) * h_dim]);
                    }
                    m.pending_catchup = Some((pos, vtoks[..commit_m].to_vec(), hh));
                }
            }
        } else {
            m.observe(drafts.len(), accepted);
            // Position `pos` was already written by draft step i=0 from exact `(token, pending_h)`.
            // Defer catch-up for committed draft positions `pos + 1 .. pos + commit_m` so the next
            // cycle's draft step i=0 fuses catch-up + drafting into one single blk.40 call!
            if commit_m > 1 {
                let catch_n = commit_m - 1;
                let hh = m.hbuf[..catch_n * h_dim].to_vec();
                m.pending_catchup = Some((pos + 1, vtoks[1..commit_m].to_vec(), hh));
            }
        }
        m.pending_h
            .copy_from_slice(&m.hbuf[(commit_m - 1) * h_dim..commit_m * h_dim]);
        m.last_toks.clear();
        m.last_toks.extend_from_slice(&vtoks[..commit_m]);

        // Cap deferred catch-up buffer during very long verbatim copies.
        if m.pending_catchup
            .as_ref()
            .is_some_and(|(_, ids, _)| ids.len() >= 256)
        {
            self.flush_mtp_catchup()?;
        }

        let extra: Vec<u32> = drafts[..accepted].iter().map(|&d| d as u32).collect();
        Ok(Some((extra, commit_m, argmaxes)))
    }
}

impl Engine for Qwen4Engine {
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
    fn reset(&mut self) {
        self.ctx.clear();
        self.lookup.clear();
        self.logits_dirty_row = None;
        if let Some(m) = &mut self.mtp {
            m.pending_h.fill(0.0);
            m.pending_catchup = None;
            m.cum_accept = MTP_CUM_PRIOR;
            m.synced = self.ctx.mtp_init().is_ok();
        }
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.prefill_inner(tokens, false)?;
        Ok(&self.logits)
    }
    fn prefill_quiet(&mut self, tokens: &[u32]) -> Result<()> {
        self.prefill_inner(tokens, true)
    }
    fn on_idle(&mut self) {
        if let Some(exp) = &self._experts {
            exp.release_pages();
            eprintln!(
                "qwen4-r4: released idle expert arena ({:.2} GiB MADV_DONTNEED)",
                exp.cache_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }
    }
    fn decode_spec(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        let Some((extra, commit_m, _)) = self.run_spec_cycle(token, true)? else {
            return Ok(None);
        };
        let n_vocab = self.logits.len();
        let m = self.mtp.as_ref().unwrap();
        let rows = (0..commit_m)
            .map(|i| m.lbuf[i * n_vocab..(i + 1) * n_vocab].to_vec())
            .collect();
        Ok(Some((extra, rows)))
    }
    fn decode_spec_argmax(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        let Some((extra, _commit_m, g)) = self.run_spec_cycle(token, false)? else {
            return Ok(None);
        };
        Ok(Some((extra, g)))
    }
    fn spec_rewind(&mut self, keep: usize) -> Result<()> {
        let Some(m) = &mut self.mtp else {
            return Ok(());
        };
        if keep == 0 || keep >= m.last_toks.len() {
            return Ok(());
        }
        let drop_n = m.last_toks.len() - keep;
        let cur_pos = self.ctx.pos();
        let h_dim = m.h_dim;
        // If the dropped tail is still deferred in pending_catchup, just trim it without flushing.
        let trimmed_deferred = if let Some((p0, ids, hh)) = &mut m.pending_catchup {
            if *p0 + ids.len() == cur_pos && ids.len() >= drop_n {
                let new_len = ids.len() - drop_n;
                ids.truncate(new_len);
                hh.truncate(new_len * h_dim);
                if new_len == 0 {
                    m.pending_catchup = None;
                }
                true
            } else {
                false
            }
        } else {
            false
        };
        if !trimmed_deferred {
            self.flush_mtp_catchup()?;
        }
        self.ctx.rewind(keep).map_err(EngineError)?;
        if self.logits_dirty_row.is_some() {
            self.logits_dirty_row = Some(keep - 1);
        }
        self.lookup.truncate(self.ctx.pos());
        let m = self.mtp.as_mut().unwrap();
        m.pending_h
            .copy_from_slice(&m.hbuf[(keep - 1) * h_dim..keep * h_dim]);
        m.last_toks.truncate(keep);
        Ok(())
    }
    fn spec_max_depth(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.max_depth)
    }
    fn spec_set_depth(&mut self, depth: usize) {
        if let Some(m) = &mut self.mtp {
            m.depth = depth.clamp(1, m.max_depth);
        }
    }
    fn spec_counters(&self) -> (u64, u64) {
        self.mtp
            .as_ref()
            .map_or((0, 0), |m| (m.drafted, m.accepted))
    }
    fn set_cancel(&mut self, flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        self.ctx.set_abort(flag);
    }
    fn snapshot(&mut self) -> Result<Self::Snapshot> {
        self.flush_mtp_catchup()?;
        let (pos, rec) = self.ctx.save_recurrent();
        let mtp = self.mtp.as_ref().map(|m| (m.synced, m.pending_h.clone()));
        let toks = self.lookup.toks.clone();
        Ok(Qwen4Snapshot {
            pos,
            rec,
            mtp,
            toks,
        })
    }
    fn restore(&mut self, s: &Self::Snapshot) -> Result<()> {
        self.logits_dirty_row = None;
        self.ctx
            .restore_recurrent(s.pos, &s.rec)
            .map_err(EngineError)?;
        self.lookup.rebuild(&s.toks);
        if let (Some(m), Some((synced, h))) = (&mut self.mtp, &s.mtp) {
            m.pending_catchup = None;
            m.synced = *synced;
            if h.len() == m.h_dim {
                m.pending_h.copy_from_slice(h);
            }
        }
        Ok(())
    }
    fn snapshot_bytes(s: &Self::Snapshot) -> usize {
        s.rec.len() + s.toks.len() * 4 + s.mtp.as_ref().map_or(0, |(_, h)| h.len() * 4)
    }
    fn state_id(&self) -> Option<String> {
        self.state_id.clone()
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
        self.flush_mtp_catchup()?;
        if let Some(row) = self.logits_dirty_row.take() {
            self.ctx
                .verify_copy_logits_row(row, &mut self.logits)
                .map_err(EngineError)?;
        }
        self.ctx.save_compact_to(w).map_err(state_io_error)?;
        for chunk in self.logits.chunks(16_384) {
            let bytes: Vec<u8> = chunk.iter().flat_map(|x| x.to_le_bytes()).collect();
            w.write_all(&bytes).map_err(state_io_error)?;
        }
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
                let h_bytes: Vec<u8> = m.pending_h.iter().flat_map(|x| x.to_le_bytes()).collect();
                w.write_all(&h_bytes).map_err(state_io_error)?;
            }
        }
        Ok(())
    }
    fn load_state(&mut self, r: &mut dyn Read, n_pos: usize) -> Result<()> {
        let expected = self
            .ctx
            .compact_bytes_at(n_pos, self.context)
            .ok_or_else(|| EngineError("Qwen4 cache position exceeds context".into()))?;
        let mut size = [0; 8];
        r.read_exact(&mut size).map_err(state_io_error)?;
        if u64::from_le_bytes(size) != expected as u64 {
            return Err(EngineError("Qwen4 cache state length mismatch".into()));
        }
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
        self.ctx
            .load_compact(&tokens, &state)
            .map_err(EngineError)?;
        for (value, bytes) in self.logits.iter_mut().zip(logits.chunks_exact(4)) {
            *value = f32::from_le_bytes(bytes.try_into().unwrap());
        }
        self.logits_dirty_row = None;
        let u32_toks: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        self.lookup.rebuild(&u32_toks);
        if let Some(m) = &mut self.mtp {
            m.pending_catchup = None;
            m.synced = false;
            let mut magic = [0u8; 4];
            match r.read_exact(&mut magic) {
                Ok(()) if &magic == MTP_STATE_MAGIC => {
                    let mut mlen_b = [0u8; 8];
                    r.read_exact(&mut mlen_b).map_err(state_io_error)?;
                    let mlen = u64::from_le_bytes(mlen_b) as usize;
                    let expected_mtp = self.ctx.mtp_compact_bytes_at(n_pos);
                    if mlen != expected_mtp {
                        return Err(EngineError(format!(
                            "Qwen4 MTP cache length mismatch: got {mlen}, expected {expected_mtp}"
                        )));
                    }
                    let mut mtp_buf = vec![0u8; mlen];
                    r.read_exact(&mut mtp_buf).map_err(state_io_error)?;
                    let mut h_bytes = vec![0u8; 4 * m.h_dim];
                    r.read_exact(&mut h_bytes).map_err(state_io_error)?;
                    self.ctx
                        .mtp_load_compact(n_pos, &mtp_buf)
                        .map_err(EngineError)?;
                    for (v, b) in m.pending_h.iter_mut().zip(h_bytes.chunks_exact(4)) {
                        *v = f32::from_le_bytes(b.try_into().unwrap());
                    }
                    m.synced = true;
                }
                Ok(_) => {
                    return Err(EngineError("Qwen4 cache trailing magic invalid".into()));
                }
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => {}
                Err(e) => return Err(state_io_error(e)),
            }
        }
        Ok(())
    }
}

fn state_io_error(error: std::io::Error) -> EngineError {
    EngineError(format!("Qwen4 cache state: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn mtp_adaptive_depth_responds_to_acceptance() {
        let mut m = Qwen4Mtp::new(16, 4, 4);
        // Prior selects depth 3.
        assert_eq!(m.effective_depth(4), 3);
        // Repeated full acceptance at depth 4 unlocks depth 4.
        for _ in 0..20 {
            m.observe(4, 4);
        }
        assert_eq!(m.effective_depth(4), 4);
        // Repeated rejections shrink depth to 1.
        for _ in 0..30 {
            m.observe(4, 0);
        }
        assert_eq!(m.effective_depth(4), 1);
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
}
