//! Keep SAM on the same committed prefix as the target. Sampled requests
//! use the server's standard sampler over the verified target rows.
use crate::engine::{Engine, EngineError, Result};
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
        cpus: Option<&str>,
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
    fn report_stats(&self) {
        eprintln!("oxe-server: Nano {}", self.inner.stats())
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
        self.logits = self.inner.prefill(tokens).map_err(EngineError)?;
        self.sam.extend_slice(tokens);
        Ok(&self.logits)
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
    fn spec_rewind(&mut self, keep: usize) -> Result<()> {
        self.inner.rewind(keep).map_err(EngineError)?;
        self.sam.rewind(self.n_past());
        Ok(())
    }
    fn warm_hint(&mut self) -> Option<Vec<u8>> {
        Some(self.inner.profile())
    }
    fn apply_warm_hint(&mut self, hint: &[u8]) -> Result<String> {
        if !hint.starts_with(b"NEMOLF01") {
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
    assert!(profile.starts_with(b"NEMOLF01"));
    nano.inner = nemoexp::mini_engine();
    nano.apply_warm_hint(&legacy).unwrap();
    nano.apply_warm_hint(&profile).unwrap();
    assert_eq!(nano.inner.hint().len(), legacy.len());
    assert!(nano.apply_warm_hint(b"NEMOLF01bad!").is_err());
}
