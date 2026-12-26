//! Keep SAM on the same committed prefix as the target. Sampled requests
//! use the server's standard sampler over the verified target rows.
use crate::engine::{Engine, EngineError, FastMode, Result, Top1};
use model::dflash::SuffixAutomaton;
use model::episodic::{
    episodic_draft_mode_from_env, EpisodicDraftMemory, EpisodicDraftMode, EPISODIC_PROTO_DIM,
};
use std::path::{Path, PathBuf};

struct Correction {
    draft: u32,
    target: u32,
    sketch: Option<[f32; EPISODIC_PROTO_DIM]>,
}

struct Episodes {
    memory: EpisodicDraftMemory,
    pending: Option<Correction>,
}

impl Episodes {
    fn new(enabled: bool) -> Self {
        Self {
            memory: EpisodicDraftMemory::new_with_enabled(enabled),
            pending: None,
        }
    }
    fn rebuild(&mut self, tokens: &[u32]) {
        self.pending = None;
        self.memory.clear();
        self.commit(tokens, 0);
    }
    fn commit(&mut self, tokens: &[u32], start: usize) {
        if !self.memory.is_enabled() {
            return;
        }
        for pos in start.max(1)..tokens.len() {
            let p3 = pos.checked_sub(3).map(|i| tokens[i]);
            let p2 = pos.checked_sub(2).map(|i| tokens[i]);
            let p1 = tokens[pos - 1];
            let target = tokens[pos];
            if let Some(c) = self.pending.take().filter(|c| c.target == target) {
                self.memory.record_rejection(
                    p3,
                    p2,
                    p1,
                    c.draft,
                    target,
                    pos,
                    c.sketch.as_ref().map(|h| h.as_slice()),
                );
            } else {
                self.memory.record_committed(p3, p2, p1, target, pos);
            }
        }
    }
    fn chain(
        &self,
        history: &[u32],
        prefix: &[u32],
        cap: usize,
        hidden: Option<&[f32]>,
        gate: &impl Fn(usize, f64, f64) -> bool,
    ) -> Vec<u32> {
        let mut out = Vec::new();
        let mut ctx = history.iter().chain(prefix).rev().copied();
        let mut a = ctx.next().unwrap();
        let mut b = ctx.next();
        let mut c = ctx.next();
        let offset = prefix.len() - 1;
        // Fused tails are called only for neural chains with mass >= 0.65.
        let mut probability = if offset == 0 { 1. } else { 0.65 };
        let mut expected = 1. + offset as f64 * probability;
        for i in 0..cap.min(7 - offset) {
            let (mut candidates, n) = self.memory.lookup_candidates(c, b, a, None, false);
            if n == 0 {
                break;
            }
            // Keep the miss path constant time. Consult prototypes only to
            // corroborate a known transition at the unprocessed anchor.
            if i == 0 && hidden.is_some() && (n > 1 || candidates[0].from_reject) {
                candidates = self.memory.lookup_candidates(c, b, a, hidden, false).0;
            }
            let edge = candidates[0];
            probability *= f64::from(edge.edge_prob);
            if edge.edge_prob < 0.44 || !gate(offset + i, expected, probability) {
                break;
            }
            expected += probability;
            out.push(edge.token);
            (c, b, a) = (b, Some(a), edge.token);
        }
        out
    }
}

fn stq_path(checkpoint: &Path, explicit: Option<PathBuf>) -> Result<Option<PathBuf>> {
    if let Some(path) = explicit {
        if path
            .as_os_str()
            .as_encoded_bytes()
            .iter()
            .all(u8::is_ascii_whitespace)
        {
            return Err(EngineError(
                "OXE_NEMO_STQ_PATH must name an STQ file".into(),
            ));
        }
        return Ok(Some(path));
    }
    let candidates = if checkpoint.is_dir() {
        [
            checkpoint.join("model.oxq2h"),
            checkpoint.join("model.oxstq"),
        ]
    } else {
        [
            checkpoint.with_extension("oxq2h"),
            checkpoint.with_extension("oxstq"),
        ]
    };
    for sibling in candidates {
        match sibling.symlink_metadata() {
            Ok(_) => return Ok(Some(sibling)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(EngineError(format!("Nano STQ {}: {e}", sibling.display()))),
        }
    }
    Ok(None)
}

impl crate::hot_session::Point for nemoexp::Snapshot {
    fn prefix(&self) -> &[u32] {
        self.tokens()
    }
    fn bytes(&self) -> usize {
        self.bytes()
    }
}

pub struct Nano {
    draft_round: Option<Box<crate::series::Round>>,
    hot: crate::hot_session::HotSessionPool<nemoexp::Snapshot>,
    hypic: bool,
    checkpoint: PathBuf,
    stq_loaded: bool,
    pub(crate) prefixes: Option<nemoexp::PrefixStore>,
    episodes: Episodes,
    max_depth: usize,
    depth: usize,
    inner: nemoexp::Engine,
    scope: Option<crate::workspace_sam::WorkspaceSamScope>,
    sam: SuffixAutomaton,
    logits: Vec<f32>,
}
fn available_memory() -> Option<u64> {
    let available = crate::cache::meminfo().1;
    #[cfg(target_os = "linux")]
    let available = available.and_then(crate::cache::launch_available_memory);
    available
}
impl Nano {
    #[cfg(test)]
    pub(crate) fn enable_fixture_ring(&mut self) {
        self.hot = crate::hot_session::HotSessionPool::new(1 << 20);
    }
    #[cfg(test)]
    pub(crate) fn evaluated_tokens(&self) -> u64 {
        self.inner.evaluated_tokens()
    }
    fn restored(&mut self) {
        self.hot.truncate(0);
        self.sam.reset();
        self.episodes.rebuild(self.inner.tokens());
        self.sam.extend_slice(self.inner.tokens());
        self.logits.clear();
    }
    #[cfg(test)]
    pub(crate) fn fixture(inner: nemoexp::Engine) -> Self {
        Self {
            hot: crate::hot_session::HotSessionPool::new(0),
            hypic: false,
            checkpoint: PathBuf::new(),
            stq_loaded: false,
            prefixes: None,
            max_depth: 3,
            depth: 3,
            inner,
            draft_round: None,
            scope: None,
            sam: SuffixAutomaton::new(),
            episodes: Episodes::new(true),
            logits: vec![],
        }
    }

    fn discover_stq(&mut self, explicit: Option<PathBuf>) -> Result<()> {
        let source = if explicit.is_some() {
            "OXE_NEMO_STQ_PATH"
        } else {
            "Nano STQ sibling"
        };
        if let Some(path) = stq_path(&self.checkpoint, explicit)? {
            let metadata = path
                .metadata()
                .map_err(|e| EngineError(format!("{source} {}: {e}", path.display())))?;
            if !metadata.is_file() {
                return Err(EngineError(format!(
                    "{source} {}: expected a regular STQ file",
                    path.display()
                )));
            }
            self.inner
                .attach_fast_stq(&path)
                .map_err(|e| EngineError(format!("{source} {}: {e}", path.display())))?;
            self.stq_loaded = true;
        }
        Ok(())
    }

    pub fn open(
        path: &std::path::Path,
        ctx: usize,
        max_depth: usize,
        kv_grow: bool,
    ) -> Result<Self> {
        Self::open_with_cpus(path, ctx, max_depth, kv_grow, &[])
    }
    pub fn curate_draft_vocab(&mut self, tok: &tokenizer::Tokenizer) {
        let ids = [
            "{", "}", "[", "]", ":", ",", "\"", "true", "false", "null", "id", "name", "value",
            "key", "type", "data", "fn", "let", "if", "else", "return", "for", "in", "def",
            "class", "self", " ->", " =", "    ", "\n", "0", "1", "2", "3", "4", "5", "6", "7",
            "8", "9",
        ]
        .into_iter()
        .flat_map(|s| tok.encode(s, false, false))
        .collect::<Vec<_>>();
        self.inner.curate_draft_vocab(&ids);
    }
    pub fn active_backend(&self) -> &'static str {
        self.inner.active_backend()
    }
    pub fn open_with_cpus(
        path: &std::path::Path,
        ctx: usize,
        max_depth: usize,
        kv_grow: bool,
        cpus: &[usize],
    ) -> Result<Self> {
        let available = available_memory()
            .ok_or_else(|| EngineError("cannot determine available memory for Nano".into()))?;
        Ok(Self {
            hot: crate::hot_session::HotSessionPool::configured(),
            hypic: crate::hypic::enabled(std::env::var("OXE_HYPIC_STITCH").ok().as_deref()),
            checkpoint: path.to_owned(),
            stq_loaded: false,
            prefixes: nemoexp::PrefixStore::from_env(),
            max_depth,
            depth: max_depth,
            inner: nemoexp::Engine::open_with_cpus(
                path,
                ctx,
                available,
                kv_grow,
                max_depth,
                available_memory,
                cpus,
            )
            .map_err(EngineError)?,
            draft_round: None,
            scope: None,
            sam: SuffixAutomaton::new(),
            episodes: Episodes::new(
                max_depth > 0 && episodic_draft_mode_from_env() != EpisodicDraftMode::Off,
            ),
            logits: vec![],
        })
    }

    fn burst(&mut self, token: u32, proposal: Option<&[u32]>) -> Result<(Vec<u32>, Vec<Vec<f32>>)> {
        let base = self.n_past();
        let gate = self.inner.row_gate();
        let mut draft = if proposal.is_none() {
            self.inner
                .cycle_draft(token, self.depth)
                .unwrap_or_else(|| copy_proposal(&self.sam, token, self.depth))
        } else {
            Vec::new()
        };
        // Only propose IDs. The burst verifier still owns every committed row.
        if proposal.is_none() && draft.is_empty() && self.depth >= 3 {
            if let Some(scope) = &self.scope {
                let mut tail = [0; crate::workspace_sam::SAM_QUERY_WINDOW];
                let history = self.sam.tokens();
                let suffix = &history[history.len().saturating_sub(tail.len() - 1)..];
                tail[..suffix.len()].copy_from_slice(suffix);
                tail[suffix.len()] = token;
                if !scope.try_draft_min_avail(
                    &tail[..=suffix.len()],
                    6,
                    3,
                    self.depth.min(nemoexp::MAX_VERIFY_ROWS - 1),
                    &mut draft,
                ) {
                    draft.clear();
                }
            }
        }
        let episodic = proposal.is_none() && draft.is_empty() && self.episodes.memory.is_enabled();
        if episodic {
            draft = self.episodes.chain(
                self.inner.tokens(),
                &[token],
                self.depth,
                Some(self.inner.last_hidden()),
                &gate,
            );
        }
        let before = self.inner.counters();
        let (extra, rows, ran_mtp) = self
            .inner
            .burst_gated(
                token,
                (proposal.unwrap_or(&draft), episodic && !draft.is_empty()),
                self.depth,
                |prefix, cap| {
                    let tail = fused_tail(&self.sam, prefix, cap);
                    if tail.is_empty() && self.episodes.memory.is_enabled() {
                        (
                            self.episodes
                                .chain(self.sam.tokens(), prefix, cap, None, &gate),
                            true,
                        )
                    } else {
                        (tail, false)
                    }
                },
                |id, p, n| self.draft_round.as_mut().is_none_or(|r| r.offer(id, p, n)),
            )
            .map_err(EngineError)?;
        if proposal.is_none() && !episodic && !draft.is_empty() {
            let after = self.inner.counters();
            crate::telemetry::sam(
                after.0.saturating_sub(before.0),
                after.1.saturating_sub(before.1),
            );
        }
        if let Some(round) = &mut self.draft_round {
            round.ran_mtp = ran_mtp;
        }
        self.sam.extend_slice(&self.inner.tokens()[base..]);
        self.episodes.commit(self.inner.tokens(), base);
        // A correction is still only a prediction until the caller commits it.
        if self.episodes.memory.is_enabled() {
            self.episodes.pending = self.inner.rejection().map(|(draft, target, h)| {
                let mut sketch = [0.; EPISODIC_PROTO_DIM];
                let sketch = EpisodicDraftMemory::sketch_hidden(h, &mut sketch).then_some(sketch);
                Correction {
                    draft,
                    target,
                    sketch,
                }
            });
        }
        Ok((extra, rows))
    }
}

fn spectral_decode(mode: FastMode, stq_loaded: bool) -> bool {
    mode.is_fast() && !mode.is_turbo() && !stq_loaded
}

#[cfg(any(target_os = "macos", test))]
fn metal_spectral_decode(mode: FastMode, stq_loaded: bool) -> bool {
    mode.is_fast() && !mode.is_turbo() && !stq_loaded
}

#[test]
fn spectral_w1_mode_gate() {
    let fast = FastMode::NearLossless(crate::engine::FastConfig::default_near_lossless());
    assert!(spectral_decode(fast, false));
    assert!(!spectral_decode(fast, true));
    assert!(!spectral_decode(FastMode::Strict, false));
    assert!(!spectral_decode(
        FastMode::Turbo(crate::engine::FastConfig::default_turbo()),
        false
    ));
}

#[test]
fn metal_spectral_fast_only() {
    use crate::engine::FastConfig;
    let fast = FastMode::NearLossless(FastConfig::default_near_lossless());
    let turbo = FastMode::Turbo(FastConfig::default_turbo());
    assert!(metal_spectral_decode(fast, false));
    assert!(!metal_spectral_decode(fast, true));
    assert!(!metal_spectral_decode(turbo, false));
    assert!(!metal_spectral_decode(FastMode::Strict, false));
}

pub struct NanoPoint(Point);
enum Point {
    Raw(nemoexp::Snapshot),
    Packed(crate::cache::Frame, usize, bool),
}
impl Engine for Nano {
    fn cascade_checkpoint(&self) -> crate::engine::CascadeCheckpoint {
        let (mtp, sam) = self.inner.cascade_counters();
        crate::engine::CascadeCheckpoint {
            mtp,
            sam,
            ..Default::default()
        }
    }

    fn swap_draft_round(&mut self, round: &mut Option<Box<crate::series::Round>>) {
        std::mem::swap(&mut self.draft_round, round);
    }
    fn set_sam_scope(&mut self, scope: Option<crate::workspace_sam::WorkspaceSamScope>) {
        self.scope = scope;
    }

    type Snapshot = NanoPoint;
    #[cfg(feature = "npu-prefill")]
    fn set_distill_mode(&mut self, mode: crate::engine::FastMode) {
        self.inner.set_distill_fast(mode.is_fast());
    }
    fn prepare_request_mode(&mut self, mode: FastMode) -> Result<()> {
        if mode.is_fast() {
            if !self.stq_loaded && !self.checkpoint.as_os_str().is_empty() {
                self.discover_stq(std::env::var_os("OXE_NEMO_STQ_PATH").map(PathBuf::from))?;
            }
        } else if self.stq_loaded {
            self.inner.release_fast_stq_ring().map_err(EngineError)?;
        }
        Ok(())
    }
    fn set_fast_mode(&mut self, _mode: FastMode) {
        #[cfg(feature = "npu-prefill")]
        if !_mode.is_fast() {
            self.inner.set_distill_fast(false);
        }
        self.inner.set_adaptive_verify(false);
        #[cfg(target_os = "macos")]
        self.inner.set_metal_spectral_decode(false);
        self.inner.set_fast_sigma_decode(false);
        self.inner.set_spectral_decode(false);
        self.inner.set_fast_stq_decode(false);
    }
    fn set_decode_mode(&mut self, mode: FastMode) {
        self.inner.set_adaptive_verify(mode.is_fast());
        #[cfg(target_os = "macos")]
        self.inner
            .set_metal_spectral_decode(metal_spectral_decode(mode, self.stq_loaded));
        self.inner
            .set_spectral_decode(spectral_decode(mode, self.stq_loaded));
        self.inner
            .set_fast_sigma_decode(mode.is_fast() && !self.stq_loaded);
        self.inner
            .set_fast_stq_decode(self.stq_loaded && mode.is_fast());
    }
    fn admit_request(&mut self, _prompt: usize, _predict: i64) -> Result<()> {
        self.inner.begin_request();
        self.episodes.rebuild(self.inner.tokens());
        Ok(())
    }
    fn time_sampling(&self) -> bool {
        self.inner.detailed_stats()
    }
    fn record_sampling(&mut self, elapsed: std::time::Duration) {
        self.inner.record_sampling(elapsed)
    }
    #[cfg(feature = "npu-prefill")]
    fn finish_decode(&mut self) {
        self.inner.finish_distill();
    }
    fn report_stats(&self) {
        eprintln!("oxe-server: Nano {}", self.inner.stats())
    }
    fn set_cancel(&mut self, flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        self.inner.set_cancel(flag);
    }
    fn stitch_prompt(
        &mut self,
        cache: &crate::cache::PrefixCache<NanoPoint>,
        prompt: &[u32],
    ) -> Option<(Vec<f32>, usize)> {
        use crate::hypic::*;
        use std::sync::atomic::Ordering::Relaxed;
        if !self.hypic
            || cache.strict_taint_pos().is_some()
            || !cache.clean
            || cache.tokens != self.inner.tokens()
        {
            return None;
        }
        let old = cache.tokens.get(..cache.prompt_len)?;
        let edit = detect(old, prompt)?;
        ATTEMPTS.fetch_add(1, Relaxed);
        let mut try_stitch = || {
            let logits = cache.cached_prompt_logits_for(old, crate::cache::TaintReuse::Strict)?;
            if !logits.iter().all(|x| x.is_finite()) {
                return None;
            }
            let points = cache.checkpoints();
            let raw = || {
                points.iter().filter_map(|(pos, _, clean, s)| match &s.0 {
                    Point::Raw(point) if *clean && point.tokens().len() == *pos => {
                        Some((*pos, point))
                    }
                    _ => None,
                })
            };
            let (_, anchor) = raw()
                .filter(|(n, _)| *n <= edit.prefix)
                .max_by_key(|v| v.0)?;
            // Checkpoints are in the old prompt's coordinates. Charge replay
            // against the corresponding cut in the edited prompt.
            let old_end = old.len() - edit.suffix;
            let (old_cut, seam) = raw()
                .filter(|(n, _)| *n >= old_end + 64 && *n < old.len())
                .min_by_key(|v| v.0)?;
            let cut = old_cut.checked_add_signed(edit.delta)?;
            // Do not replay an unbounded gap between checkpoints.
            if cut - anchor.tokens().len() > 1024 {
                return None;
            }
            let end = raw().find(|v| v.0 == old.len()).map(|v| v.1);
            if end.is_none() && self.inner.tokens().len() != old.len() {
                return None;
            }
            let evaluated = self.inner.stitch_at(prompt, Some(anchor), seam, end)?;
            self.restored();
            SAVED.fetch_add(
                (prompt.len() - anchor.tokens().len() - evaluated) as u64,
                Relaxed,
            );
            Some((logits.to_vec(), evaluated))
        };
        let result = try_stitch();
        if result.is_some() {
            HITS.fetch_add(1, Relaxed);
        } else {
            FALLBACKS.fetch_add(1, Relaxed);
        }
        result
    }
    fn restore_prefix(
        &mut self,
        prompt: &[u32],
        past: usize,
    ) -> Result<Option<crate::engine::PrefixHit>> {
        let Some(store) = &mut self.prefixes else {
            return Ok(None);
        };
        let start = std::time::Instant::now();
        let Some((tokens, logits)) = store
            .restore(&mut self.inner, prompt, past)
            .map_err(EngineError)?
        else {
            return Ok(None);
        };
        self.restored();
        eprintln!(
            "oxe-server: Nano prefix_reused_tokens={tokens} prefix_restore_ms={:.3}",
            start.elapsed().as_secs_f64() * 1000.
        );
        Ok(Some(crate::engine::PrefixHit { tokens, logits }))
    }
    fn checkpoint_chunk(&self, rows: usize) -> usize {
        self.prefixes
            .as_ref()
            .map_or(rows, |store| store.chunk_len(&self.inner, rows))
    }
    fn checkpoint_prefix(&mut self, final_prompt: bool) {
        if let Some(store) = &mut self.prefixes {
            if let Err(err) = store.checkpoint(&self.inner, final_prompt) {
                eprintln!("oxe-server: Nano prefix save failed: {err}");
            }
        }
    }
    fn prefill_limit(&self) -> usize {
        nemoexp::prefill_batch()
    }
    fn n_ctx(&self) -> usize {
        self.inner.context()
    }
    fn n_vocab(&self) -> usize {
        nemoexp::descriptor::Descriptor::VOCAB
    }
    fn n_past(&self) -> usize {
        self.inner.tokens().len()
    }
    fn reset(&mut self) {
        self.hot.truncate(0);
        self.inner.reset();
        self.sam.reset();
        self.episodes.rebuild(self.inner.tokens());
        self.logits.clear()
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.inner.recycle_logits(std::mem::take(&mut self.logits));
        self.logits = self.inner.prefill(tokens).map_err(EngineError)?;
        self.sam.extend_slice(tokens);
        self.episodes
            .commit(self.inner.tokens(), self.n_past() - tokens.len());
        Ok(&self.logits)
    }
    fn recycle_logits(&mut self, row: Vec<f32>) {
        self.inner.recycle_logits(row)
    }
    fn decode(&mut self, token: u32) -> Result<&[f32]> {
        self.inner.recycle_logits(std::mem::take(&mut self.logits));
        self.logits = self.inner.decode(token).map_err(EngineError)?;
        self.sam.extend(token);
        self.episodes.commit(self.inner.tokens(), self.n_past() - 1);
        Ok(&self.logits)
    }
    fn decode_reusing(&mut self, token: u32, row: &mut Vec<f32>) -> Result<bool> {
        self.inner.recycle_logits(std::mem::take(row));
        *row = self.inner.decode(token).map_err(EngineError)?;
        self.sam.extend(token);
        self.episodes.commit(self.inner.tokens(), self.n_past() - 1);
        Ok(true)
    }
    fn hot_enabled(&self) -> bool {
        self.hot.enabled()
    }
    fn capture_hot(&mut self) -> Result<()> {
        if self.hot.prepare(self.n_past(), self.inner.snapshot_bytes()) {
            self.hot.put(self.inner.snapshot());
        }
        Ok(())
    }
    fn hot_position(&self, prefix: &[u32]) -> usize {
        self.hot.nearest(prefix)
    }
    fn restore_turn(&mut self, prefix: &[u32], _ordinary: usize) -> Result<()> {
        let point = self
            .hot
            .take(prefix)
            .ok_or_else(|| EngineError("missing Nano turn checkpoint".into()))?;
        self.inner.restore(&point).map_err(EngineError)?;
        self.hot.put(point);
        self.sam.rewind(prefix.len());
        self.episodes.rebuild(self.inner.tokens());
        self.logits.clear();
        Ok(())
    }
    fn snapshot(&mut self) -> Result<Self::Snapshot> {
        Ok(NanoPoint(Point::Raw(self.inner.snapshot())))
    }
    fn restore(&mut self, s: &Self::Snapshot) -> Result<()> {
        match &s.0 {
            Point::Raw(raw) => self.inner.restore(raw),
            Point::Packed(f, n, cooldown) => {
                self.inner
                    .restore_ram_point(&mut &f.decode()?[..], *n, *cooldown)
            }
        }
        .map_err(EngineError)?;
        self.hot.truncate(self.n_past());
        self.sam.rewind(self.inner.tokens().len());
        self.episodes.rebuild(self.inner.tokens());
        Ok(())
    }
    fn arith_id(&self) -> String {
        if self.inner.kv_tq4_enabled() {
            "kv_tq4=v1".into()
        } else if self.inner.kv_fp8_enabled() {
            "kv_fp8=q8-v2".into()
        } else {
            String::new()
        }
    }
    fn compress_snapshot(&self, s: &mut NanoPoint) -> Option<(usize, usize)> {
        let Point::Raw(raw) = &s.0 else { return None };
        let mut bytes = Vec::new();
        self.inner.save_snapshot(raw, &mut bytes).ok()?;
        let f = crate::cache::Frame::pack(&bytes)?;
        let sizes = f.sizes();
        s.0 = Point::Packed(f, raw.tokens().len(), raw.cooldown());
        Some(sizes)
    }
    fn state_id(&self) -> Option<String> {
        Some(self.inner.state_id())
    }
    fn state_size_hint(&self) -> usize {
        self.inner.state_size()
    }
    fn save_state(&mut self, w: &mut dyn std::io::Write) -> Result<()> {
        self.inner.save_state(w).map_err(EngineError)
    }
    fn load_state(&mut self, r: &mut dyn std::io::Read, n: usize) -> Result<()> {
        self.inner.load_state(r, n).map_err(EngineError)?;
        self.restored();
        Ok(())
    }
    fn kv_row_bytes(&self) -> usize {
        self.inner.kv_row_bytes()
    }
    fn kv_rows_save(&mut self, a: usize, b: usize, w: &mut dyn std::io::Write) -> Result<()> {
        self.inner.save_rows(a, b, w).map_err(EngineError)
    }
    fn kv_rows_load(&mut self, a: usize, b: usize, r: &mut dyn std::io::Read) -> Result<()> {
        self.hot.truncate(0);
        self.inner.load_rows(a, b, r).map_err(EngineError)
    }
    fn snap_save(&mut self, s: &Self::Snapshot, w: &mut dyn std::io::Write) -> Result<()> {
        match &s.0 {
            Point::Raw(raw) => self.inner.save_snapshot(raw, w).map_err(EngineError),
            Point::Packed(f, _, _) => w
                .write_all(&f.decode()?)
                .map_err(|e| EngineError(e.to_string())),
        }
    }
    fn snap_save_live(&mut self, w: &mut dyn std::io::Write) -> Result<()> {
        self.inner.save_live_snapshot(w).map_err(EngineError)
    }
    fn snap_load(&mut self, r: &mut dyn std::io::Read, n: usize) -> Result<()> {
        self.inner.load_snapshot(r, n).map_err(EngineError)?;
        self.restored();
        Ok(())
    }
    fn snapshot_size_hint(&self) -> usize {
        (32 << 20) + 4 * self.n_past()
    }
    fn snapshot_bytes(snapshot: &Self::Snapshot) -> usize {
        match &snapshot.0 {
            Point::Raw(raw) => (32 << 20) + 4 * raw.tokens().len(),
            Point::Packed(f, _, _) => f.len(),
        }
    }
    fn spec_max_depth(&self) -> usize {
        self.max_depth
    }
    fn spec_budget(&self, predict: i64, decoded: usize) -> usize {
        // The last verified row predicts the bonus token.
        usize::try_from(predict)
            .unwrap_or(usize::MAX)
            .saturating_sub(decoded + 1)
    }
    fn spec_set_depth(&mut self, depth: usize) {
        self.depth = depth.min(self.max_depth)
    }
    fn spec_times(&self) -> (f64, f64) {
        self.inner.spec_times()
    }
    fn spec_counters(&self) -> (u64, u64) {
        self.inner.counters()
    }
    fn decode_spec(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        self.burst(token, None).map(Some)
    }
    fn linear_draft_limit(&self) -> usize {
        oxe_core::spec_policy::MAX_DRAFT.min(nemoexp::MAX_VERIFY_ROWS - 1)
    }
    fn linear_capable(&self) -> bool {
        self.max_depth > 0
    }
    fn decode_linear(
        &mut self,
        block: &[u32],
        retain: bool,
    ) -> Result<Option<crate::engine::VerifiedBlock>> {
        if block.len() < 2 || self.depth == 0 || block.iter().any(|&t| t as usize >= self.n_vocab())
        {
            return Ok(None);
        }
        let end = block.len().min(self.depth + 1);
        let (extra, mut rows) = self.burst(block[0], Some(&block[1..end]))?;
        let winners = rows.iter().map(|row| Top1::from_row(row).token).collect();
        if !retain {
            for row in rows.drain(..) {
                self.inner.recycle_logits(row);
            }
        }
        Ok(Some(crate::engine::VerifiedBlock {
            extra,
            winners,
            rows,
        }))
    }
    fn decode_top1(&mut self, token: u32) -> Result<Top1> {
        let (tok, score) = self.inner.decode_top1(token).map_err(EngineError)?;
        self.sam.extend(token);
        self.episodes.commit(self.inner.tokens(), self.n_past() - 1);
        Ok(Top1 { token: tok, score })
    }
    fn decode_argmax(&mut self, token: u32) -> Result<u32> {
        Ok(self.decode_top1(token)?.token)
    }
    fn decode_spec_top1(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<Top1>)>> {
        let Some((extra, rows)) = self.decode_spec(token)? else {
            return Ok(None);
        };
        let start = self.time_sampling().then(std::time::Instant::now);
        let winners = rows
            .into_iter()
            .map(|row| {
                let top = Top1::from_row(&row);
                self.inner.recycle_logits(row);
                top
            })
            .collect();
        if let Some(start) = start {
            self.record_sampling(start.elapsed());
        }
        Ok(Some((extra, winners)))
    }
    fn decode_spec_argmax(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        Ok(self
            .decode_spec_top1(token)?
            .map(|(extra, rows)| (extra, rows.into_iter().map(|w| w.token).collect())))
    }
    fn spec_rewind(&mut self, keep: usize) -> Result<()> {
        self.inner.rewind(keep).map_err(EngineError)?;
        self.sam.rewind(self.n_past());
        self.episodes.rebuild(self.inner.tokens());
        Ok(())
    }
    fn warm_hint(&mut self) -> Option<Vec<u8>> {
        Some(self.inner.profile())
    }
    fn apply_warm_hint(&mut self, hint: &[u8]) -> Result<String> {
        if !hint.starts_with(b"NEMOLF01") && !hint.starts_with(b"NEMOLF02") {
            self.inner.warm(hint).map_err(EngineError)?;
            return Ok("Nano queued legacy hotset".into());
        }
        let n = self.inner.preload(hint).map_err(EngineError)?;
        Ok(format!("Nano preloaded {n} experts"))
    }
}

// Include committed history for short MTP prefixes. Bound the lookup even on
// long prompts and leave the automaton untouched until target verification.
fn fused_tail(sam: &SuffixAutomaton, prefix: &[u32], cap: usize) -> Vec<u32> {
    let mut tail = Vec::new();
    sam.try_draft_after(prefix, 4, cap, &mut tail);
    tail
}

// A three-token copy can fill a complete MTP round. An empty proposal
// asks burst to draft adaptively with MTP, within the same depth limit.
fn copy_proposal(sam: &SuffixAutomaton, token: u32, depth: usize) -> Vec<u32> {
    let mut draft = Vec::new();
    if depth >= 3
        && sam
            .try_draft_with_match_len(
                token,
                5,
                3,
                depth.min(nemoexp::MAX_VERIFY_ROWS - 1),
                &mut draft,
            )
            .is_some_and(|len| len < 8)
    {
        draft.truncate(7);
    }
    draft
}

#[test]
fn sam_at_mtp_depth_and_fallback() {
    let mut sam = SuffixAutomaton::new();
    sam.extend_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4]);
    assert_eq!(copy_proposal(&sam, 5, 3), [6, 7, 8]);
    assert_eq!(copy_proposal(&sam, 5, 7), [6, 7, 8, 9, 1, 2, 3]);
    assert!(copy_proposal(&sam, 0, 7).is_empty());
    assert!(copy_proposal(&sam, 5, 2).is_empty());
    assert_eq!(copy_proposal(&sam, 5, 23).len(), 7);
    let mut long = SuffixAutomaton::new();
    long.extend_slice(&(1..=40).collect::<Vec<_>>());
    long.extend_slice(&(1..8).collect::<Vec<_>>());
    for cap in [7, 15, 23] {
        assert_eq!(
            copy_proposal(&long, 8, cap),
            (9..9 + cap as u32).collect::<Vec<_>>()
        );
    }
    sam.rewind(4);
    assert!(copy_proposal(&sam, 5, 7).is_empty());
}

#[test]
fn replay_legacy_hotset_and_lfu_profile() {
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    nano.prefill(&[1, 2, 3]).unwrap();
    let legacy = nano.inner.hint();
    let profile = nano.warm_hint().unwrap();
    assert!(!legacy.is_empty());
    assert!(profile.starts_with(b"NEMOLF02"));
    nano.inner = nemoexp::mini_engine();
    nano.apply_warm_hint(&legacy).unwrap();
    nano.apply_warm_hint(&profile).unwrap();
    assert_eq!(nano.inner.hint().len(), legacy.len());
    assert!(nano.apply_warm_hint(b"NEMOLF01bad!").is_err());
}

#[test]
fn decode_reuses_sampled_row_and_preserves_history() {
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    let mut row = nano.prefill(&[1, 2, 3]).unwrap().to_vec();
    let base = row.as_ptr();
    assert!(nano.decode_reusing(4, &mut row).unwrap());
    assert_eq!(row.as_ptr(), base);
    assert_eq!(nano.inner.tokens(), &[1, 2, 3, 4]);
    let mut reference = nemoexp::mini_engine();
    assert_eq!(row, reference.prefill(&[1, 2, 3, 4]).unwrap());
    let (extra, winners) = nano.decode_spec_argmax(0).unwrap().unwrap();
    assert_eq!(winners.len(), extra.len() + 1);
    nano.spec_rewind(1).unwrap();
    assert_eq!(nano.inner.tokens(), &[1, 2, 3, 4, 0]);
}

#[test]
fn segmented_state_store_restores_earlier_gdp_and_sam() {
    use crate::state_store::{snap_key, Identity, Plan, SnapRef, StateStore};
    let dir = tempfile::tempdir().unwrap();
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    let id = Identity::new("mini", &nano.state_id().unwrap(), 8, "", "test", false);
    let prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4];
    let pos = prompt.len();
    let key = snap_key(&id.hash, &[], &prompt, pos);
    let mut store = StateStore::open(dir.path(), id, 1 << 24, 0, true).unwrap();
    store.min_free_bytes = 0;
    store.min_mem_bytes = 0;
    nano.prefill(&prompt).unwrap();
    let snapshot = nano.snapshot().unwrap();
    let expected = nano.decode(5).unwrap().to_vec();
    let (c, bytes) = store
        .write_snap(&mut nano, &key, pos, Some(&snapshot))
        .unwrap();
    let plan = Plan {
        sid: "mini".into(),
        blocks: vec![],
        snap: SnapRef {
            pos,
            class: "anchor".into(),
            key,
            c,
            clean: true,
            bytes,
        },
    };
    store.load(&mut nano, &plan).unwrap();
    assert_eq!(nano.inner.tokens(), prompt);
    assert_eq!(copy_proposal(&nano.sam, 5, 3), [6, 7, 8]);
    let actual = nano.decode(5).unwrap();
    assert_eq!(
        actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn parked_nano_only_reuses_a_saved_position() {
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    let mut cache = crate::cache::PrefixCache::new(4);
    cache.park_budget = 64 << 20;
    let prompt = [1, 2, 3, 4, 5, 6, 7, 8];
    nano.prefill(&prompt[..3]).unwrap();
    cache.adopt(&prompt[..3], true);
    cache.checkpoint(&mut nano).unwrap();
    nano.prefill(&prompt[3..]).unwrap();
    cache.tokens.extend_from_slice(&prompt[3..]);
    cache.park_whole(&mut nano).unwrap();
    cache.reset(&mut nano);
    // Six tokens match, but only the three-token checkpoint has a valid GDP bank.
    let edit = [1, 2, 3, 4, 5, 6, 9];
    assert_eq!(cache.prepare(&mut nano, &edit, true).unwrap(), 3);
    assert_eq!(nano.inner.tokens(), &edit[..3]);
    let mut plain = nemoexp::mini_engine();
    assert_eq!(
        nano.prefill(&edit[3..]).unwrap(),
        plain.prefill(&edit).unwrap()
    );
}

#[test]
fn compiler_oracle_linear_rows_are_bit_exact_on_rejection() {
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    nano.max_depth = 7;
    nano.spec_set_depth(7);
    let prompt = [1, 2, 3];
    nano.prefill(&prompt).unwrap();
    let checked = nano.decode_linear(&[7, 0, 0, 9, 1], true).unwrap().unwrap();
    assert_eq!(checked.extra, [0, 0]);
    let mut plain = nemoexp::mini_engine();
    plain.prefill(&prompt).unwrap();
    for (row, t) in checked.rows.iter().zip([7, 0, 0]) {
        let want = plain.decode(t).unwrap();
        assert!(row
            .iter()
            .zip(want)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    nano.spec_rewind(1).unwrap();
    assert_eq!(nano.inner.tokens(), [1, 2, 3, 7]);
    assert_eq!(nano.sam.tokens(), nano.inner.tokens());
}

#[test]
fn repo_copy_is_scoped_and_verified() {
    use crate::workspace_sam::*;
    let store = std::sync::Arc::new(WorkspaceSamStore::new());
    let key = WorkspaceSamKey::new(1, "edit");
    store.observe_repo(&key, &[1, 2, 3, 4, 5, 6, 0, 0, 9, 8, 7, 6, 5, 4, 3, 2]);
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    nano.max_depth = 7;
    nano.spec_set_depth(7);
    nano.prefill(&[1, 2, 3, 4, 5]).unwrap();
    let other = WorkspaceSamScope::new(WorkspaceSamKey::new(2, "edit"), store.clone());
    assert!(!other.try_draft(&[1, 2, 3, 4, 5, 6], 6, 7, &mut Vec::new()));
    nano.set_sam_scope(Some(WorkspaceSamScope::new(key, store)));
    let (extra, rows) = nano.decode_spec(6).unwrap().unwrap();
    assert_eq!(extra, [0, 0]);
    assert_eq!(nano.spec_counters(), (7, 2));
    let mut plain = nemoexp::mini_engine();
    plain.prefill(&[1, 2, 3, 4, 5]).unwrap();
    assert_eq!(rows.len(), 3);
    for (row, t) in rows.iter().zip([6, 0, 0]) {
        let expected = plain.decode(t).unwrap();
        assert!(row
            .iter()
            .map(|x| x.to_bits())
            .eq(expected.iter().map(|x| x.to_bits())));
    }
}

#[test]
fn fused_edit_commits_only_verified_tokens() {
    for (budget, accepted) in [(7, 7), (7, 5), (7, 3), (5, 5), (3, 3), (1, 1)] {
        let mut nano = Nano::fixture(nemoexp::mini_engine());
        nano.max_depth = 7;
        // A new left context before 7 defeats pure SAM. MTP predicts three
        // zeros, resynchronizing with the earlier occurrence of [7, 0, 0, 0].
        let mut prompt = [7, 0, 0, 0, 0, 0, 0, 0, 9];
        if accepted < budget {
            prompt[accepted + 1] = 8;
        }
        nano.prefill(&prompt).unwrap();
        assert!(copy_proposal(&nano.sam, 7, 7).is_empty());
        let cap = nano.spec_budget(budget as i64 + 2, 1);
        assert_eq!(cap, budget);
        nano.spec_set_depth(cap);
        let (extra, rows) = nano.decode_spec(7).unwrap().unwrap();
        assert_eq!(extra, vec![0; accepted]);
        assert_eq!(nano.spec_counters(), (budget as u64, accepted as u64));
        assert_eq!(nano.sam.tokens(), nano.inner.tokens());
        assert_eq!(&nano.sam.tokens()[prompt.len() + 1..], extra);
        let mut plain = nemoexp::mini_engine();
        plain.prefill(&prompt).unwrap();
        for (row, token) in rows.iter().zip(std::iter::once(7).chain(extra)) {
            let expected = plain.decode(token).unwrap();
            assert!(row
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        nano.spec_rewind(1).unwrap();
        assert_eq!(nano.sam.tokens(), nano.inner.tokens());
        assert_eq!(nano.sam.len(), prompt.len() + 1);
    }
}

#[test]
fn fused_short_prefix_requires_four_matching_tokens() {
    let mut sam = SuffixAutomaton::new();
    sam.extend_slice(&[1, 2, 3, 4, 5, 6, 9, 1, 2]);
    assert_eq!(fused_tail(&sam, &[3, 4], 2), [5, 6]);
    sam.extend(1);
    assert_eq!(fused_tail(&sam, &[2, 3, 4], 2), [5, 6]);
    assert!(fused_tail(&sam, &[8, 2, 3, 4], 2).is_empty());
}

#[test]
fn episodic_verified_rows_and_replay_are_bit_exact() {
    fn checkpoint(e: &nemoexp::Engine) -> Vec<u8> {
        let mut bytes = Vec::new();
        e.save_state(&mut bytes).unwrap();
        bytes
    }
    for second in [0, 8] {
        let prompt = [1, 2, 7, 0, second, 3, 1, 2, 7, 0, second, 4, 1, 2];
        let mut nano = Nano::fixture(nemoexp::mini_engine());
        // Reuse the same loaded fixture so the checkpoint fingerprint
        // (which includes the model path) is identical in both runs.
        let accepted = if second == 0 { 2 } else { 1 };
        nano.prefill(&prompt).unwrap();
        let mut serial = Vec::new();
        let mut logits = Vec::new();
        for token in [7, 0, 0].into_iter().take(1 + accepted) {
            logits.push(
                nano.decode(token)
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
            );
            serial.push(checkpoint(&nano.inner));
        }
        nano.reset();
        nano.episodes.memory.reset_stats();
        nano.prefill(&prompt).unwrap();
        let snap = nano.snapshot().unwrap();
        nano.spec_set_depth(2);
        let (extra, rows) = nano.decode_spec(7).unwrap().unwrap();
        assert_eq!(extra, vec![0; accepted]);
        assert_eq!(nano.spec_counters(), (2, accepted as u64));
        assert!(nano
            .inner
            .stats()
            .contains(&format!("episodic_drafts=2 episodic_accepted={accepted}")));
        assert_eq!(rows.len(), logits.len());
        for (row, reference) in rows.iter().zip(logits) {
            assert_eq!(
                row.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                reference
            );
        }
        assert!(checkpoint(&nano.inner) == *serial.last().unwrap());
        if second != 0 {
            assert_eq!(nano.episodes.pending.as_ref().unwrap().draft, 8);
            assert_eq!(nano.episodes.memory.stats().rejections_recorded, 0);
            assert_eq!(
                nano.episodes.memory.stats().committed_recorded as usize,
                nano.n_past() - 1
            );
        }
        nano.spec_rewind(1).unwrap();
        assert!(nano.episodes.pending.is_none());
        assert!(checkpoint(&nano.inner) == serial[0]);
        nano.decode(0).unwrap();
        assert!(checkpoint(&nano.inner) == serial[1]);
        nano.restore(&snap).unwrap();
        nano.reset();
        nano.prefill(&[9, 1, 2]).unwrap();
        assert!(nano
            .episodes
            .chain(nano.inner.tokens(), &[7], 2, None, &|_, _, _| true)
            .is_empty());
    }
}

#[test]
fn episodic_feedback_waits_for_committed_correction() {
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    nano.prefill(&[1, 2, 7, 8, 1, 2, 7, 8, 1, 2]).unwrap();
    let (extra, _) = nano.decode_spec(7).unwrap().unwrap();
    assert!(extra.is_empty());
    assert_eq!(nano.episodes.pending.as_ref().unwrap().target, 0);
    assert_eq!(nano.episodes.memory.stats().rejections_recorded, 0);
    nano.decode(0).unwrap();
    assert_eq!(nano.episodes.memory.stats().rejections_recorded, 1);
    // The stale prompt winner loses dominance. One more committed example
    // resolves the tie in favor of the correction.
    nano.prefill(&[1, 2, 7, 0]).unwrap();
    let (edges, n) = nano
        .episodes
        .memory
        .lookup_candidates(Some(1), Some(2), 7, None, false);
    assert_eq!(n, 1);
    assert_eq!(edges[0].token, 0);
    assert!(edges[0].from_reject);
}

#[test]
fn episodic_tail_on_mtp_sam_miss() {
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    nano.max_depth = 7;
    nano.spec_set_depth(7);
    nano.prefill(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3])
        .unwrap();
    assert!(fused_tail(&nano.sam, &[7, 0, 0, 0], 4).is_empty());
    let (extra, _) = nano.decode_spec(7).unwrap().unwrap();
    assert!(extra.len() > 3);
    assert!(nano.inner.stats().contains("fused_mtp_sam_drafts=0"));
    assert!(nano
        .inner
        .stats()
        .contains(&format!("episodic_drafts={}", extra.len() - 3)));
}

#[test]
fn episodic_misses_are_bounded() {
    let mut ep = Episodes::new(true);
    ep.rebuild(&(0..4096).collect::<Vec<_>>());
    let gate = |_, _, _| true;
    let start = std::time::Instant::now();
    for i in 4096..14096 {
        assert!(ep.chain(&[i - 2, i - 1], &[i], 7, None, &gate).is_empty());
    }
    let elapsed = start.elapsed() / 10000;
    eprintln!(
        "episodic miss {elapsed:?}, {} bytes",
        ep.memory.memory_bytes()
    );
    assert!(ep.memory.memory_bytes() < 125 * 1024);
    assert_eq!(ep.memory.stats().lookups, 10000);
}

#[test]
fn episodic_uncommitted_suffix_never_becomes_evidence() {
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    // SAM can predict 8,9,10. Even one erroneous training pass would
    // promote these one-off prompt transitions to recurring candidates.
    nano.prefill(&[1, 2, 3, 4, 5, 8, 9, 10, 1, 2, 3, 4])
        .unwrap();
    assert_eq!(copy_proposal(&nano.sam, 5, 3), [8, 9, 10]);
    let (extra, _) = nano.decode_spec(5).unwrap().unwrap();
    assert!(extra.is_empty());
    assert_eq!(nano.episodes.pending.as_ref().unwrap().draft, 8);
    assert!(nano
        .episodes
        .chain(&[4, 5], &[8], 2, None, &|_, _, _| true)
        .is_empty());
    // The next request supplies a different continuation. Discard any
    // outstanding prediction even when the same prefix remains resident.
    nano.admit_request(14, 1).unwrap();
    assert!(nano.episodes.pending.is_none());
    nano.decode(6).unwrap();
    assert_eq!(nano.episodes.memory.stats().rejections_recorded, 0);
}

/// Peer sessions only consume verified rows. SAM and episodic speculation
/// resume on the primary when it is the last active request again.
pub(crate) struct NanoChat {
    engine: nemoexp::Engine,
    logits: Vec<f32>,
}

impl crate::batch::qwen4_driver::ChatState for NanoChat {
    fn set_prefill_cancel(&mut self, flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        self.engine.set_cancel(flag);
    }
    fn pos(&self) -> usize {
        self.engine.tokens().len()
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
}

impl crate::batch::qwen4_driver::BatchEngine for Nano {
    type Chat = NanoChat;
    fn continuous_cpu(&self) -> bool {
        true
    }
    fn chat_fits(&self, count: usize, history: usize, _: usize) -> bool {
        // The shared arena charges GDP and KV independently at allocation.
        count <= 8 && self.inner.shared().session_fits(history as u64)
    }
    fn fork_chats(&self, count: usize, limit: usize) -> Result<Vec<NanoChat>> {
        (0..count)
            .map(|_| {
                Ok(NanoChat {
                    engine: self.inner.fork_prefix(limit).map_err(EngineError)?,
                    logits: vec![],
                })
            })
            .collect()
    }
    fn new_chat(&self) -> Result<NanoChat> {
        Ok(NanoChat {
            engine: self.inner.shared().new_session().map_err(EngineError)?,
            logits: vec![],
        })
    }
    fn chat_prefill(&self, chat: &mut NanoChat, tokens: &[u32], _: bool) -> Result<()> {
        chat.engine.recycle_logits(std::mem::take(&mut chat.logits));
        chat.logits = chat.engine.prefill(tokens).map_err(EngineError)?;
        Ok(())
    }
    fn neural_depth(&self) -> usize {
        self.max_depth
    }
    fn ragged(&self) -> bool {
        true
    }
    fn chat_step(
        &mut self,
        primary: bool,
        peers: &mut [&mut NanoChat],
        chains: &mut [crate::batch::qwen4_driver::Chain],
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        let mut sessions: Vec<_> = primary
            .then_some(&mut self.inner)
            .into_iter()
            .chain(peers.iter_mut().map(|p| &mut p.engine))
            .collect();
        for (session, c) in sessions.iter_mut().zip(chains.iter_mut()) {
            if c.neural > 0 {
                c.tokens = session
                    .batch_draft(c.tokens[0], c.neural)
                    .map_err(EngineError)?;
            }
        }
        let inputs: Vec<_> = chains.iter().map(|c| c.tokens.as_slice()).collect();
        let scores = nemoexp::Engine::verify_batch(&mut sessions, &inputs).map_err(EngineError)?;
        if primary {
            let keep = scores[0].len();
            self.sam.extend_slice(&inputs[0][..keep]);
            self.episodes
                .commit(self.inner.tokens(), self.n_past() - keep);
            self.logits.clone_from(scores[0].last().unwrap());
        }
        for (chat, rows) in peers.iter_mut().zip(&scores[usize::from(primary)..]) {
            chat.logits.clone_from(rows.last().unwrap());
        }
        Ok(scores)
    }
    fn chat_decode<'a>(
        &mut self,
        primary: Option<u32>,
        peers: impl Iterator<Item = (&'a mut NanoChat, u32)>,
    ) -> Result<&[f32]> {
        let mut peers: Vec<_> = peers.collect();
        let tokens: Vec<_> = primary
            .into_iter()
            .chain(peers.iter().map(|p| p.1))
            .collect();
        let mut sessions: Vec<_> = primary
            .map(|_| &mut self.inner)
            .into_iter()
            .chain(peers.iter_mut().map(|(p, _)| &mut p.engine))
            .collect();
        let mut rows = nemoexp::Engine::decode_batch(&mut sessions, &tokens)
            .map_err(EngineError)?
            .into_iter();
        if let Some(t) = primary {
            self.inner.recycle_logits(std::mem::take(&mut self.logits));
            self.logits = rows.next().unwrap();
            self.sam.extend(t);
            self.episodes.commit(self.inner.tokens(), self.n_past() - 1);
        }
        for ((chat, _), row) in peers.into_iter().zip(rows) {
            chat.engine
                .recycle_logits(std::mem::replace(&mut chat.logits, row));
        }
        Ok(&self.logits)
    }
}

#[test]
fn wide_copy_stops_match_plain_continuation() {
    use crate::generate::{StopType, Worker};
    // Unique left context prevents a shorter, more recent match in the cycle.
    let suffix = [1, 3, 5, 7, 2, 4, 6];
    let prompt: Vec<u32> = suffix
        .into_iter()
        .chain((7..31).map(|t| t % 16))
        .chain(suffix)
        .collect();
    let root = nemoexp::mini_copy_engine();
    for depth in [15, 23] {
        for eos in [true, false] {
            let tok = crate::tests_hotfix::synthetic_tokenizer_with_eos(if eos { 14 } else { 257 });
            let mut params = crate::tests::greedy();
            params.n_predict = 30;
            if !eos {
                params.stop = vec!["\x0b\x0c".into()];
            }
            let run = |cap| {
                let mut nano = Nano::fixture(root.shared().new_session().unwrap());
                nano.max_depth = cap;
                nano.depth = cap;
                let mut worker = Worker::new(nano, 4);
                let r = worker
                    .generate(&tok, &prompt, &params, &mut |_| true)
                    .unwrap();
                assert_eq!(r.stop, if eos { StopType::Eos } else { StopType::Word });
                let e = &mut worker.engine;
                assert_eq!(e.sam.tokens(), e.inner.tokens());
                assert_eq!(e.inner.counters().0, cap as u64);
                let mut bytes = Vec::new();
                e.inner.save_state(&mut bytes).unwrap();
                let logits = e
                    .decode(3)
                    .unwrap()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>();
                e.inner.save_state(&mut bytes).unwrap();
                (r.tokens, r.text, bytes, logits)
            };
            let plain = run(0);
            let wide = run(depth);
            assert_eq!(wide.0, plain.0);
            assert_eq!(wide.1, plain.1);
            assert!(wide.2 == plain.2);
            assert_eq!(wide.3, plain.3);
        }
    }
}

#[cfg(test)]
mod nano_stq {
    use super::*;
    use crate::{engine::FastConfig, generate::Worker};
    use nemoexp::stq::Format;

    const FAST: FastMode = FastMode::NearLossless(FastConfig::default_near_lossless());
    const STRICT: FastMode = FastMode::Strict;

    fn bits(row: &[f32]) -> Vec<u32> {
        assert_eq!(row.len(), 16);
        assert!(row.iter().all(|v| v.is_finite()));
        row.iter().map(|v| v.to_bits()).collect()
    }

    fn run(nano: &mut Nano, mode: FastMode) -> (Vec<u32>, Vec<u32>) {
        nano.prepare_request_mode(mode).unwrap();
        nano.admit_request(4, 2).unwrap();
        nano.reset();
        nano.set_fast_mode(STRICT);
        let prompt = bits(nano.prefill(&[1, 2, 3, 4]).unwrap());
        nano.set_decode_mode(mode);
        let row = bits(nano.decode(5).unwrap());
        nano.set_fast_mode(STRICT);
        (prompt, row)
    }

    #[test]
    fn switching_and_tainted_prefix() {
        for (format, name) in [(Format::Stq1, "oxstq1"), (Format::Stq2, "oxstq2")] {
            let dir = tempfile::tempdir().unwrap();
            let mut clean = Nano::fixture(nemoexp::mini_stq_engine(
                &dir.path().join("reference"),
                format,
            ));
            let reference = run(&mut clean, STRICT);
            let mut nano = Nano::fixture(nemoexp::mini_stq_engine(
                &dir.path().join("model.oxstq"),
                format,
            ));
            nano.checkpoint = if format == Format::Stq1 {
                dir.path().to_owned()
            } else {
                dir.path().join("model.gguf")
            };
            let identity = nano.state_id();
            assert_eq!(run(&mut nano, STRICT), reference);
            assert!(!nano.stq_loaded);
            let fast = run(&mut nano, FAST);
            assert_eq!(fast.0, reference.0);
            assert_ne!(fast.1, reference.1);
            let stats = nano.inner.stats();
            for field in [
                format!("stq_format={name}"),
                "stq_routes=10 ".into(),
                "stq_misses=10".into(),
                "stq_capacity_estimate=32 ".into(),
            ] {
                assert!(stats.contains(&field), "{stats}");
            }
            assert_eq!(nano.state_id(), identity);
            assert_eq!(run(&mut nano, FAST), fast);
            assert!(nano.inner.stats().contains("stq_misses=0"));
            assert_eq!(run(&mut nano, STRICT), reference);
            assert!(nano.inner.stats().contains("stq_routes=0 "));
            assert_eq!(
                run(&mut nano, FastMode::Turbo(FastConfig::default_turbo())),
                fast
            );
            assert_eq!(run(&mut nano, FAST), fast);

            nano.reset();
            clean.reset();
            let mut worker = Worker::new(nano, 4);
            let mut oracle = Worker::new(clean, 4);
            let tok = crate::tests_hotfix::synthetic_tokenizer_with_eos(257);
            let mut p = crate::tests::greedy();
            p.fast_mode = FAST;
            p.n_predict = 4;
            let mut prompt = vec![1, 2, 3, 4];
            let result = worker.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
            assert_eq!(worker.cache.fast_taint_pos, Some(prompt.len()));
            assert!(!worker.engine.inner.stats().contains("stq_routes=0 "));
            prompt.extend(result.tokens);
            p.fast_mode = STRICT;
            let actual = worker.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
            let expected = oracle.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
            assert_eq!(worker.cache.fast_taint_pos, None);
            assert_eq!(actual.tokens, expected.tokens);
            assert_eq!(
                bits(worker.engine.decode(6).unwrap()),
                bits(oracle.engine.decode(6).unwrap())
            );
        }
    }

    #[test]
    fn explicit_path_fails_before_streaming() {
        // Keep process environment changes isolated from parallel tests.
        if std::env::var_os("OXE_NEMO_STQ_PATH").as_deref()
            != Some(std::ffi::OsStr::new("missing.oxstq"))
        {
            let dir = tempfile::tempdir().unwrap();
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .current_dir(dir.path())
                .env("OXE_NEMO_STQ_PATH", "missing.oxstq")
                .arg("nano_stq::explicit_path_fails_before_streaming")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let mut nano = Nano::fixture(nemoexp::mini_stq_engine(
            &dir.path().join("model.oxstq"),
            Format::Stq1,
        ));
        nano.checkpoint = dir.path().to_owned();
        let reference = run(&mut nano, STRICT);
        nano.reset();
        let mut worker = Worker::new(nano, 4);
        let tok = crate::tests_hotfix::synthetic_tokenizer_with_eos(257);
        let mut p = crate::tests::greedy();
        p.fast_mode = FAST;
        p.n_predict = 1;
        let err = worker
            .generate(&tok, &[1, 2, 3], &p, &mut |_| {
                panic!("invalid pack streamed a token")
            })
            .unwrap_err();
        assert!(format!("{err:?}").contains("OXE_NEMO_STQ_PATH missing.oxstq"));
        assert_eq!(run(&mut worker.engine, STRICT), reference);
    }

    #[test]
    fn absent_and_invalid_sidecars() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.oxstq");
        let mut nano = Nano::fixture(nemoexp::mini_engine());
        nano.checkpoint = dir.path().to_owned();
        let reference = run(&mut nano, STRICT);
        assert_eq!(run(&mut nano, FAST), reference);
        assert!(!nano.stq_loaded);
        let other = dir.path().join("other.oxstq");
        let check = |nano: &mut Nano| {
            let err = nano.discover_stq(Some(other.clone())).unwrap_err();
            assert!(
                err.0.contains("OXE_NEMO_STQ_PATH") && err.0.contains("other.oxstq"),
                "{err}"
            );
        };
        check(&mut nano);
        std::fs::write(&other, b"broken").unwrap();
        check(&mut nano);
        std::fs::write(&path, b"broken").unwrap();
        assert_eq!(run(&mut nano, STRICT), reference);
        assert!(nano
            .prepare_request_mode(FAST)
            .unwrap_err()
            .0
            .contains("model.oxstq"));
        assert!(!nano.stq_loaded);
        let mut other_model = Nano::fixture(nemoexp::mini_stq_engine(
            &dir.path().join("a"),
            Format::Stq1,
        ));
        let _different = nemoexp::mini_stq_engine(&dir.path().join("b"), Format::Stq2);
        let err = other_model
            .discover_stq(Some(dir.path().join("b")))
            .unwrap_err();
        assert!(err.0.contains("checkpoint"), "{err}");
        other_model
            .discover_stq(Some(dir.path().join("a")))
            .unwrap();
        assert!(other_model.stq_loaded);
    }
}

#[test]
fn tool_sam_linear_rejection_and_rewind() {
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    nano.max_depth = 7;
    nano.spec_set_depth(7);
    let mut plain = nemoexp::mini_engine();
    let prompt = [1, 2, 3, 4, 5];
    nano.prefill(&prompt).unwrap();
    plain.prefill(&prompt).unwrap();
    let block = nano.decode_linear(&[7, 0, 0, 9, 0], true).unwrap().unwrap();
    assert_eq!(block.extra, [0, 0]);
    assert_eq!(block.winners, [0, 0, 0]);
    assert_eq!(block.rows.len(), 3);
    for (row, t) in block.rows.iter().zip([7, 0, 0]) {
        assert!(row
            .iter()
            .zip(plain.decode(t).unwrap())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    nano.spec_rewind(1).unwrap();
    assert_eq!(nano.sam.tokens(), nano.inner.tokens());
    assert_eq!(nano.n_past(), prompt.len() + 1);
}

#[test]
fn nano_snapshot_zstd_replay() {
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    let mut cache = crate::cache::PrefixCache::new(2);
    cache.zstd = true;
    let mut original = vec![];
    let mut encode = std::time::Duration::ZERO;
    let mut decode = std::time::Duration::ZERO;
    for i in 1..=3 {
        let tokens = [i, 2, 3, 4];
        nano.prefill(&tokens).unwrap();
        cache.appended(&tokens);
        let mut raw = Vec::new();
        nano.snap_save_live(&mut raw).unwrap();
        let start = std::time::Instant::now();
        cache.checkpoint(&mut nano).unwrap();
        encode += start.elapsed();
        let start = std::time::Instant::now();
        let mut restored = vec![];
        nano.snap_save(cache.checkpoints().last().unwrap().3, &mut restored)
            .unwrap();
        decode += start.elapsed();
        assert_eq!(raw, restored);
        if i == 2 {
            original = raw;
        }
    }
    eprintln!(
        "mini GDP raw={} stored={} checkpoint_ms={:.3} export_ms={:.3}",
        cache.stats.snapshot_zstd_raw_bytes,
        cache.stats.snapshot_zstd_compressed_bytes,
        encode.as_secs_f64() * 1000. / 3.,
        decode.as_secs_f64() * 1000. / 3.
    );
    assert_eq!(cache.snapshot_positions(), [8, 12]);
    assert_eq!(cache.stats.snapshot_zstd_stored, 3);
    assert!(cache.live_snap_bytes() < cache.stats.snapshot_zstd_compressed_bytes as usize);
    let mut expected = vec![];
    nano.snap_save(cache.checkpoints()[0].3, &mut expected)
        .unwrap();
    cache.rewind_to(&mut nano, 8).unwrap();
    let mut got = vec![];
    nano.snap_save_live(&mut got).unwrap();
    assert_eq!(expected, got);
    assert_eq!(original, got);
    assert_eq!(cache.stats.snapshot_zstd_restores, 1);
}

#[test]
fn hypic_live_worker() {
    use crate::generate::Worker;
    let tok = crate::tests_hotfix::synthetic_tokenizer_with_eos(257);
    let mut p = crate::tests::greedy();
    p.n_predict = 1;
    p.cache_prompt = true;
    p.first_user = Some(256);
    p.msg_starts = vec![256, 321];
    let model = nemoexp::mini_stitch_engine();
    let run = |mode: &str, replacement: &[u32]| {
        // Serialized checkpoints include the file identity. Use independent
        // sessions on the same model for the byte-for-byte comparison.
        let mut w = Worker::new(Nano::fixture(model.shared().new_session().unwrap()), 8);
        w.engine.hypic = crate::hypic::enabled(Some(mode));
        w.strict_t1_tail = false;
        w.msg_split = true;
        w.cache.zstd = false;
        w.ubatch = 256;
        let mut prompt = vec![3; 1281];
        prompt[256] = 1;
        w.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
        prompt.splice(256..257, replacement.iter().copied());
        let result = w.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
        assert_eq!(w.engine.inner.tokens(), prompt);
        let mut bytes = vec![];
        w.engine.inner.save_state(&mut bytes).unwrap();
        let next = w
            .engine
            .decode(4)
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>();
        (
            result.tokens,
            bytes,
            next,
            w.cache.last_src,
            result.timings.prompt_n,
        )
    };
    let on = run("1", &[2]);
    assert_eq!(on.3, "hypic");
    let off = run("off", &[2]);
    assert_ne!(off.3, "hypic");
    eprintln!("Nano replay rows on={} off={}", on.4, off.4);
    assert_eq!((on.4, off.4), (65, 1025));
    assert_eq!(on.0, off.0);
    assert!(on.1 == off.1);
    assert_eq!(on.2, off.2);
    for replacement in [&[4][..], &[], &[2, 2]] {
        let drift = run("on", replacement);
        assert_ne!(drift.3, "hypic");
        let reference = run("off", replacement);
        assert_eq!(drift.0, reference.0);
        assert!(drift.1 == reference.1);
        assert_eq!(drift.2, reference.2);
        assert_eq!(drift.4, reference.4);
    }
}

#[test]
fn hot_rewind_nano() {
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    nano.hot = crate::hot_session::HotSessionPool::new(1 << 20);
    let mut cache = crate::cache::PrefixCache::new(0);
    let prefix = [1, 2, 3, 4, 5, 6, 7, 8];
    let edit = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let expected = bits(nano.prefill(&edit).unwrap());
    let mut state = vec![];
    nano.save_state(&mut state).unwrap();
    nano.reset();
    nano.prefill(&prefix).unwrap();
    cache.appended(&prefix);
    nano.capture_hot().unwrap();
    assert_eq!(nano.hot_position(&edit), 8);
    let mut checkpoint = vec![];
    nano.snap_save_live(&mut checkpoint).unwrap();
    let mut times = vec![];
    for _ in 0..17 {
        nano.prefill(&[11, 12]).unwrap();
        cache.appended(&[11, 12]);
        let start = std::time::Instant::now();
        assert_eq!(cache.prepare(&mut nano, &edit, true).unwrap(), prefix.len());
        times.push(start.elapsed());
        let mut got = vec![];
        nano.snap_save_live(&mut got).unwrap();
        assert!(got == checkpoint);
    }
    times.sort();
    eprintln!("Nano mini median={:?} max={:?}", times[8], times[16]);
    assert!(times[8] < std::time::Duration::from_millis(1));
    assert_eq!(bits(nano.prefill(&edit[8..]).unwrap()), expected);
    let mut actual = vec![];
    nano.save_state(&mut actual).unwrap();
    assert!(actual == state);
    nano.reset();
    assert_eq!(nano.hot_position(&edit), 0);
}

#[test]
fn hot_rewind_cancel_retry_and_edit() {
    use crate::generate::{GenError, Worker};
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    nano.hot = crate::hot_session::HotSessionPool::new(1 << 20);
    let mut worker = Worker::new(nano, 0);
    worker.msg_split = true;
    let tok = crate::tests_hotfix::synthetic_tokenizer();
    let mut p = crate::tests::greedy();
    p.n_predict = 6;
    p.ignore_eos = true;
    p.spec_depth = Some(0);
    p.msg_starts = vec![0, 8];
    p.user_starts = vec![8];
    p.first_user = Some(8);
    p.cache_prompt = true;
    let mut prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    assert!(matches!(
        worker.generate(&tok, &prompt, &p, &mut |r| r.n_decoded < 3),
        Err(GenError::Cancelled)
    ));
    assert_eq!(worker.engine.hot_position(&prompt), 12);
    let retry = worker.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
    assert_eq!(retry.timings.cache_n, 12);
    prompt[8] = 4;
    assert_eq!(worker.engine.hot_position(&prompt), 8);
    let branch = worker.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
    assert_eq!(branch.timings.cache_n, 8);
    p.cache_prompt = false;
    let plain = worker.generate(&tok, &prompt, &p, &mut |_| true).unwrap();
    assert_eq!(plain.tokens, branch.tokens);
}

#[test]
fn series_mismatch_keeps_only_target_winners() {
    use oxe_core::spec_policy::{propose_series, Shortlist};
    let mut nano = Nano::fixture(nemoexp::mini_engine());
    let mut plain = nemoexp::mini_engine();
    let history = [0, 0, 9, 7].repeat(3);
    let (anchor, prompt) = history.split_last().unwrap();
    nano.prefill(prompt).unwrap();
    plain.prefill(prompt).unwrap();
    let mut block = vec![*anchor];
    block.extend(propose_series(&history, &Shortlist::default(), 3));
    assert_eq!(block, [7, 0, 0, 9]);
    let verified = nano.decode_linear(&block, true).unwrap().unwrap();
    assert_eq!(verified.extra, [0, 0]);
    for (i, &t) in block[..3].iter().enumerate() {
        let row = plain.decode(t).unwrap();
        assert_eq!(verified.winners[i], crate::sampling::argmax(&row));
        assert_eq!(verified.rows[i], row);
    }
    assert_eq!(nano.inner.tokens(), plain.tokens());
}
