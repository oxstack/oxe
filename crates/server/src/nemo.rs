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
    fn snapshot_size_hint(&self) -> usize {
        32 << 20
    }
    fn snapshot_bytes(_: &Self::Snapshot) -> usize {
        32 << 20
    }
    fn spec_max_depth(&self) -> usize {
        self.max_depth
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
            .burst(token, &draft, self.depth)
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
