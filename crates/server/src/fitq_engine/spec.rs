//! Proposal policy for native Qwen4. No logits, KV or sampling decisions live here.
use crate::workspace_sam::{WorkspaceSamScope, SAM_QUERY_WINDOW};
use model::dflash::SuffixAutomaton;

#[derive(Default)]
pub(super) struct Copies {
    scope: Option<WorkspaceSamScope>,
    new_turn: bool,
    live: SuffixAutomaton,
    indexed: usize,
}

impl Copies {
    pub fn bind(&mut self, scope: Option<WorkspaceSamScope>) {
        self.new_turn = true;
        self.scope = scope;
    }

    pub fn commit(&mut self, tokens: &[u32]) {
        if let Some(scope) = &self.scope {
            scope.observe_stream(tokens, self.new_turn);
            self.new_turn = false;
        }
    }

    pub fn invalidate(&mut self) {
        self.live.reset();
        self.indexed = 0;
    }

    pub fn propose(&mut self, history: &[u32], anchor: u32, limit: usize) -> Vec<u32> {
        if limit < 4 {
            return Vec::new();
        }
        // Index lazily so a stop or a sampler override never publishes a
        // speculative suffix. Bound the per-engine index on long contexts.
        const WINDOW: usize = 65_536;
        let added = history.len() - self.indexed;
        if self.live.len() + added > WINDOW {
            self.invalidate();
            self.indexed = history.len().saturating_sub(WINDOW / 2);
        }
        self.live.extend_slice(&history[self.indexed..]);
        self.indexed = history.len();
        let mut tail = [0; SAM_QUERY_WINDOW];
        let n = crate::qwen4_engine::build_workspace_sam_tail(history, anchor, &mut tail);
        let mut draft = Vec::new();
        let (hit, _) = crate::qwen4_engine::try_sam_bypass(
            &self.live,
            true,
            self.scope.as_ref(),
            &tail[..n],
            anchor,
            limit.min(15),
            &mut draft,
        );
        if !hit {
            draft.clear();
        }
        draft
    }
}

/// Start at the requested depth. Shorten to the useful prefix on low
/// acceptance. Even a one-token probe costs a draft and a target row, so
/// space failed probes exponentially while keeping cheap copies available.
#[derive(Default)]
pub(super) struct NeuralDepth {
    cap: Option<usize>,
    cooldown: usize,
    misses: u32,
}

impl NeuralDepth {
    pub fn next(&mut self, requested: usize) -> usize {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return 0;
        }
        self.cap.unwrap_or(requested).min(requested)
    }

    pub fn observe(&mut self, proposed: usize, accepted: usize) {
        if accepted == 0 && proposed == 1 {
            self.cooldown = 16 << self.misses.min(5);
            self.misses += 1;
        }
        if accepted > 0 {
            self.misses = 0;
        }
        if accepted * 2 < proposed {
            self.cap = Some(accepted.max(1));
        } else if accepted == proposed && self.cap == Some(proposed) {
            self.cap = Some(proposed * 2);
        }
    }
}

#[test]
fn cold_neural_bursts_back_off_then_probe_and_recover() {
    let mut d = NeuralDepth::default();
    assert_eq!(d.next(5), 5);
    d.observe(5, 2);
    assert_eq!(d.next(5), 2);
    d.observe(2, 0);
    for n in [16, 32] {
        assert_eq!(d.next(5), 1);
        d.observe(1, 0);
        for _ in 0..n {
            assert_eq!(d.next(5), 0);
        }
    }
    for n in [1, 2, 4, 5] {
        assert_eq!(d.next(5), n);
        d.observe(n, n);
    }
    assert_eq!(d.next(2), 2);
}
