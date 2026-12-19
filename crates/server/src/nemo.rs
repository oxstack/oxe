//! Keep SAM on the same committed prefix as the target. Sampled requests
//! use the server's standard sampler over the verified target rows.
use crate::engine::{Engine, EngineError, Result, Top1};
use model::dflash::SuffixAutomaton;
pub struct Nano {
    max_depth: usize,
    depth: usize,
    inner: nemoexp::Engine,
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
    pub(crate) fn evaluated_tokens(&self) -> u64 {
        self.inner.evaluated_tokens()
    }
    fn restored(&mut self) {
        self.sam.reset();
        self.sam.extend_slice(self.inner.tokens());
        self.logits.clear();
    }
    #[cfg(test)]
    pub(crate) fn fixture(inner: nemoexp::Engine) -> Self {
        Self {
            max_depth: 3,
            depth: 3,
            inner,
            sam: SuffixAutomaton::new(),
            logits: vec![],
        }
    }

    pub fn open(
        path: &std::path::Path,
        ctx: usize,
        max_depth: usize,
        kv_grow: bool,
    ) -> Result<Self> {
        Self::open_with_cpus(path, ctx, max_depth, kv_grow, &[])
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
            sam: SuffixAutomaton::new(),
            logits: vec![],
        })
    }
}
impl Engine for Nano {
    type Snapshot = nemoexp::Snapshot;
    fn admit_request(&mut self, _prompt: usize, _predict: i64) -> Result<()> {
        self.inner.begin_request();
        Ok(())
    }
    fn time_sampling(&self) -> bool {
        self.inner.detailed_stats()
    }
    fn record_sampling(&mut self, elapsed: std::time::Duration) {
        self.inner.record_sampling(elapsed)
    }
    fn report_stats(&self) {
        eprintln!("oxe-server: Nano {}", self.inner.stats())
    }
    fn set_cancel(&mut self, flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        self.inner.set_cancel(flag);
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
        self.inner.reset();
        self.sam.reset();
        self.logits.clear()
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.inner.recycle_logits(std::mem::take(&mut self.logits));
        self.logits = self.inner.prefill(tokens).map_err(EngineError)?;
        self.sam.extend_slice(tokens);
        Ok(&self.logits)
    }
    fn recycle_logits(&mut self, row: Vec<f32>) {
        self.inner.recycle_logits(row)
    }
    fn decode(&mut self, token: u32) -> Result<&[f32]> {
        self.inner.recycle_logits(std::mem::take(&mut self.logits));
        self.logits = self.inner.decode(token).map_err(EngineError)?;
        self.sam.extend(token);
        Ok(&self.logits)
    }
    fn decode_reusing(&mut self, token: u32, row: &mut Vec<f32>) -> Result<bool> {
        self.inner.recycle_logits(std::mem::take(row));
        *row = self.inner.decode(token).map_err(EngineError)?;
        self.sam.extend(token);
        Ok(true)
    }
    fn snapshot(&mut self) -> Result<Self::Snapshot> {
        Ok(self.inner.snapshot())
    }
    fn restore(&mut self, s: &Self::Snapshot) -> Result<()> {
        self.inner.restore(s).map_err(EngineError)?;
        self.sam.rewind(s.tokens().len());
        Ok(())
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
        self.inner.load_rows(a, b, r).map_err(EngineError)
    }
    fn snap_save(&mut self, s: &Self::Snapshot, w: &mut dyn std::io::Write) -> Result<()> {
        self.inner.save_snapshot(s, w).map_err(EngineError)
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
        (32 << 20) + 4 * snapshot.tokens().len()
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
    fn spec_counters(&self) -> (u64, u64) {
        self.inner.counters()
    }
    fn decode_spec(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        let draft = copy_proposal(&self.sam, token, self.depth);
        let (extra, rows) = self
            .inner
            .burst_with_tail(token, &draft, self.depth, |prefix, cap| {
                fused_tail(&self.sam, prefix, cap)
            })
            .map_err(EngineError)?;
        self.sam.extend(token);
        self.sam.extend_slice(&extra);
        Ok(Some((extra, rows)))
    }
    fn decode_top1(&mut self, token: u32) -> Result<Top1> {
        let timed = self.time_sampling();
        let row = self.decode(token)?;
        let start = timed.then(std::time::Instant::now);
        let top = Top1::from_row(row);
        if let Some(start) = start {
            self.record_sampling(start.elapsed());
        }
        Ok(top)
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
    if depth >= 3 {
        sam.try_draft(token, 5, 3, depth, &mut draft);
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
    sam.rewind(4);
    assert!(copy_proposal(&sam, 5, 7).is_empty());
}

#[test]
fn replay_legacy_hotset_and_lfu_profile() {
    let mut nano = Nano {
        max_depth: 3,
        depth: 3,
        inner: nemoexp::mini_engine(),
        sam: SuffixAutomaton::new(),
        logits: vec![],
    };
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
    let mut nano = Nano {
        max_depth: 3,
        depth: 3,
        inner: nemoexp::mini_engine(),
        sam: SuffixAutomaton::new(),
        logits: vec![],
    };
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
