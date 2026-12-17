//! Extend a native greedy verify tree in-place. Row zero consumes the anchor.
//! The first child at each fork defines W. Other proposals remain eligible.
const LIMIT: usize = 16;
const AHEAD: usize = 4;
const TAU: f64 = 0.55;

#[derive(Default)]
pub(super) struct Gate {
    full: f64,
    extra_ms: Option<f64>,
    copy_hit: Option<f64>,
}

pub(super) struct Window {
    base: usize,
    leaf: usize,
    depth: usize,
    pub(super) width: usize,
    baseline_ms: f64,
    // Advisory until graph kernels support promoting scratch rows or replay.
    persistent: u16,
}

fn ancestors(parents: &[i32], mut row: usize) -> u16 {
    let mut bits = 1 << row;
    while row != 0 {
        row = parents[row] as usize;
        bits |= 1 << row;
    }
    bits
}

/// Every possible leaf can win. Before commit, promote the accepted path,
/// including any low-probability ancestors initially assigned to scratch.
fn gdn_materialize_mask(parents: &[i32], survival: &[f64], accepted: usize) -> u16 {
    let mut mask = ancestors(parents, accepted);
    for (row, &p) in survival.iter().enumerate() {
        if p >= TAU {
            mask |= ancestors(parents, row);
        }
    }
    mask
}

impl Window {
    fn new(parents: &[i32], baseline_ms: f64) -> Option<Self> {
        if !(2..LIMIT).contains(&parents.len()) || parents[0] != -1 {
            return None;
        }
        let mut leaf = 0;
        let mut depth = 0;
        for (i, &parent) in parents.iter().enumerate().skip(1) {
            if parent < 0 || parent as usize >= i {
                return None;
            }
            if parent as usize == leaf {
                leaf = i;
                depth += 1;
            }
        }
        Some(Self {
            base: parents.len(),
            leaf,
            depth,
            width: parents.len(),
            baseline_ms,
            persistent: 1,
        })
    }

    fn pack(&mut self, tokens: &mut [i32], parents: &mut [i32], ahead: &[u32], gate: &Gate) {
        let chain = ancestors(parents, self.leaf);
        let mut survival = [0.; LIMIT];
        for (i, p) in survival[..self.base].iter_mut().enumerate() {
            if chain & (1 << i) != 0 {
                *p = gate.full;
            }
        }
        let mut parent = self.leaf;
        let mut prob = gate.full;
        for &token in ahead {
            let row = self.width;
            tokens[row] = token as i32;
            parents[row] = parent as i32;
            prob *= gate.copy_hit.unwrap_or(0.8);
            survival[row] = prob;
            self.width += 1;
            parent = row;
        }
        self.persistent = gdn_materialize_mask(parents, &survival[..self.width], 0);
    }

    pub(super) fn paired(&self) -> bool {
        self.width > self.base
    }

    /// One prediction per committed row, including the terminal bonus.
    pub(super) fn walk(
        &self,
        tokens: &[i32],
        parents: &[i32],
        winners: &[i32],
        path: &mut [i32],
        out: &mut Vec<u32>,
    ) -> usize {
        let mut row = 0;
        for (i, slot) in path.iter_mut().enumerate() {
            *slot = row as i32;
            out.push(winners[row] as u32);
            let Some(next) = (row + 1..self.width)
                .find(|&j| parents[j] == row as i32 && tokens[j] == winners[row])
            else {
                let commit_mask = self.persistent | ancestors(parents, row);
                debug_assert!(path[..=i].iter().all(|&r| commit_mask & (1 << r) != 0));
                return i + 1;
            };
            row = next;
        }
        unreachable!("path buffer covers the tree")
    }

    pub(super) fn observe(&self, gate: &mut Gate, path: &[i32], ms: f64) {
        let full = path.get(self.depth) == Some(&(self.leaf as i32));
        gate.full = 0.75 * gate.full + 0.25 * f64::from(full);
        if self.paired() {
            let extra = self.width - self.base;
            let marginal = (ms - self.baseline_ms).max(0.) / extra as f64;
            gate.extra_ms = Some(0.8 * gate.extra_ms.unwrap_or(marginal) + 0.2 * marginal);
            if full {
                let hits = path.len() - self.depth - 1;
                let rate = hits as f64 / extra.min(hits + 1) as f64;
                gate.copy_hit = Some(0.8 * gate.copy_hit.unwrap_or(0.8) + 0.2 * rate);
            }
        } else {
            // Age stale cost and copy estimates so a new region can recover.
            gate.extra_ms = gate.extra_ms.map(|v| v * 0.95);
            gate.copy_hit = gate.copy_hit.map(|v| 0.95 * v + 0.04);
        }
    }
}

impl Gate {
    // Compare expected extra tokens/ms with the incumbent. The width
    // difference cancels the fixed backbone term. Actual timing also
    // includes non-expert work, so keep the larger of estimate and EWMA.
    fn worthwhile(&self, w: &Window, extra: usize, estimate_ms: f64) -> bool {
        let mut p = self.full;
        let mut gain = 0.;
        for _ in 0..extra {
            p *= self.copy_hit.unwrap_or(0.8);
            gain += p;
        }
        let cost = estimate_ms.max(self.extra_ms.unwrap_or_default() * extra as f64);
        self.full >= TAU && gain * w.baseline_ms > cost * (1 + w.depth) as f64
    }
}

fn continuation(
    live: Option<&model::dflash::SuffixAutomaton>,
    scope: Option<&crate::workspace_sam::WorkspaceSamScope>,
    query: &[u32],
    room: usize,
) -> Vec<u32> {
    let mut ahead = Vec::with_capacity(room);
    let hit = live
        .and_then(|sam| sam.try_draft_slice_with_match_len(query, 6, 1, room, &mut ahead))
        .is_some()
        || scope.is_some_and(|scope| scope.try_draft_min_avail(query, 6, 1, room, &mut ahead));
    if !hit {
        ahead.clear();
    }
    ahead
}

#[cfg(feature = "flash")]
impl super::Qwen4Engine {
    pub(super) fn plan_pair(
        &self,
        tokens: &mut [i32],
        parents: &mut [i32],
        n: usize,
        cap: usize,
    ) -> Option<Window> {
        let gate = self.paired.as_ref()?;
        let room = cap.min(LIMIT).saturating_sub(n).min(AHEAD);
        if room == 0 {
            return None;
        }
        let siblings = super::Qwen4SpecCost::count_tree_siblings(&parents[..n]);
        let baseline = self.spec_cost.predict_verify_tree_ms(n, siblings);
        let mut w = Window::new(&parents[..n], baseline)?;
        if gate.full < TAU {
            return Some(w);
        }
        let mut query = self.lookup.toks[self.lookup.toks.len().saturating_sub(120)..].to_vec();
        let chain = ancestors(parents, w.leaf);
        for (i, &id) in tokens[..n].iter().enumerate() {
            if chain & (1 << i) != 0 {
                query.push(id as u32);
            }
        }
        let ahead = continuation(
            self.lookup
                .native_sam
                .as_ref()
                .filter(|s| s.len() == self.ctx.pos()),
            self.sam_scope.as_ref(),
            &query,
            room,
        );
        if !ahead.is_empty()
            && ahead.len() <= room
            && ahead.iter().all(|&id| (id as usize) < self.logits.len())
        {
            // The existing MoE model discounts shared sibling experts and
            // learns from the graph's observed unique experts per layer.
            let effective = n as f64 - siblings as f64 * (1. - self.spec_cost.sibling_alpha());
            let mut delta = 0.;
            let mut take = 0;
            for i in 0..ahead.len() {
                delta += f64::from(self.spec_cost.marginal_verify_ms(
                    n + i,
                    effective as f32 + i as f32,
                    false,
                ));
                if gate.worthwhile(&w, i + 1, delta) {
                    take = i + 1;
                }
            }
            if take > 0 {
                w.pack(tokens, parents, &ahead[..take], gate);
            }
        }
        Some(w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn warm() -> Gate {
        Gate {
            full: 0.95,
            ..Gate::default()
        }
    }

    // Simulate one forward pass, including rejected rows. Both the exact
    // recurrent bits and the token history contribute to the next winner.
    #[derive(Clone, Copy, Default, Debug, PartialEq)]
    struct State {
        kv: u32,
        gdn: u32,
    }
    impl State {
        fn step(self, id: i32) -> Self {
            let kv = self.kv.rotate_left(7) ^ id as u32;
            let gdn = (f32::from_bits(self.gdn) * 0.75 + kv as f32).to_bits();
            Self { kv, gdn }
        }
        fn winner(self) -> i32 {
            ((self.kv ^ self.gdn) % 251 + 1) as i32
        }
    }

    fn simulate(left: usize, right: usize, reject: usize, seed: i32, stop: Option<(usize, usize)>) {
        let mut tokens = [0; LIMIT];
        let mut parents = [-1; LIMIT];
        let mut serial = Vec::new();
        let mut reference = Vec::new();
        let mut state = State::default();
        let mut token = seed;
        for i in 0..=left + right {
            state = state.step(token);
            serial.push(state);
            token = state.winner();
            reference.push(token as u32);
            if i < left + right {
                tokens[i + 1] = token + i32::from(i == reject);
                parents[i + 1] = i as i32;
            }
        }
        tokens[0] = seed;
        let mut w = Window::new(&parents[..=left], 10.).unwrap();
        let ahead = tokens[left + 1..=left + right]
            .iter()
            .map(|&v| v as u32)
            .collect::<Vec<_>>();
        parents[left + 1..].fill(-1);
        tokens[left + 1..].fill(0);
        w.pack(&mut tokens, &mut parents, &ahead, &warm());
        assert_eq!(w.width, 1 + left + right);
        let mut rows = [State::default(); LIMIT];
        for i in 0..w.width {
            let parent = if i == 0 {
                State::default()
            } else {
                rows[parents[i] as usize]
            };
            rows[i] = parent.step(tokens[i]);
        }
        let mut path = [-1; LIMIT];
        let mut out = Vec::new();
        let n = w.walk(
            &tokens,
            &parents,
            &rows.map(State::winner),
            &mut path,
            &mut out,
        );
        assert_eq!(n, reject + 1);
        assert_eq!(out, reference[..n]);
        let mut committed = path[..n]
            .iter()
            .map(|&r| rows[r as usize])
            .collect::<Vec<_>>();
        assert_eq!(committed, serial[..n]);
        if let Some((start, len)) = stop {
            // Single-token EOS or a multi-token byte string. As in generation,
            // the final prediction has not been consumed by the graph.
            let marker = &reference[start..start + len];
            let keep = out.windows(len).position(|s| s == marker).unwrap() + len;
            assert_eq!(keep, start + len);
            committed.truncate(keep);
            assert_eq!(committed, serial[..keep]);
            #[cfg(feature = "flash")]
            {
                let mut rewind = super::super::SpecRewindWindow::new();
                rewind.record_commit(n, &path);
                assert_eq!(rewind.plan_rewind(keep), Some((n - keep, keep - 1)));
            }
        }
    }

    #[test]
    fn continuation_respects_scope_and_remaining_capacity() {
        use crate::workspace_sam::{WorkspaceSamKey, WorkspaceSamScope, WorkspaceSamStore};
        let store = std::sync::Arc::new(WorkspaceSamStore::new());
        let owner = WorkspaceSamScope::new(WorkspaceSamKey::new(42, "a"), store.clone());
        let other = WorkspaceSamScope::new(WorkspaceSamKey::new(42, "b"), store);
        let span = (100..140).collect::<Vec<u32>>();
        owner.observe_tokens(&span);
        let query = &span[..12];
        assert!(continuation(None, None, query, 4).is_empty());
        assert!(continuation(None, Some(&other), query, 4).is_empty());
        assert_eq!(continuation(None, Some(&owner), query, 2), [112, 113]);
        let mut live = model::dflash::SuffixAutomaton::new();
        live.extend_slice(query);
        live.extend_slice(&[300, 301, 302, 303]);
        assert_eq!(
            continuation(Some(&live), Some(&owner), query, 3),
            [300, 301, 302]
        );
    }

    #[test]
    fn every_divergence_and_full_bonus_match_serial_bits() {
        for seed in 1..=64 {
            for left in 1..=4 {
                for right in 1..=AHEAD {
                    for reject in 0..=left + right {
                        simulate(left, right, reject, seed, None);
                    }
                }
            }
        }
    }

    #[test]
    fn eos_in_either_window_and_stop_string_in_second() {
        for marker in [(1, 1), (5, 1), (5, 2)] {
            simulate(4, 4, 8, 42, Some(marker));
        }
    }

    #[test]
    fn sibling_win_never_crosses_the_attachment() {
        let mut parents = [-1, 0, 0, 1, -1, -1];
        let mut tokens = [10, 11, 12, 13, 0, 0];
        let mut w = Window::new(&parents[..4], 12.).unwrap();
        w.pack(&mut tokens, &mut parents, &[14, 15], &warm());
        assert_eq!(parents, [-1, 0, 0, 1, 3, 4]);
        assert_eq!(w.persistent, 0b111011);
        for (first, expected) in [(12, &[0, 2][..]), (11, &[0, 1, 3, 4, 5][..])] {
            let mut path = [-1; 6];
            let n = w.walk(
                &tokens,
                &parents,
                &[first, 13, 14, 14, 15, 16],
                &mut path,
                &mut Vec::new(),
            );
            assert_eq!(&path[..n], expected);
        }
    }

    #[test]
    fn gate_learns_and_charges_marginal_cost() {
        let mut g = Gate::default();
        let mut w = Window::new(&[-1, 0, 1], 12.).unwrap();
        assert!(!g.worthwhile(&w, 2, 0.));
        for _ in 0..8 {
            w.observe(&mut g, &[0, 1, 2], 12.);
        }
        assert!(g.worthwhile(&w, 2, 1.));
        assert!(!g.worthwhile(&w, 2, 10.));
        w.pack(&mut [0; 5], &mut [-1, 0, 1, -1, -1], &[4, 5], &g);
        w.observe(&mut g, &[0, 1, 2, 3, 4], 30.);
        assert!(!g.worthwhile(&w, 2, 1.));
        for _ in 0..8 {
            w.observe(&mut g, &[0], 12.);
        }
        assert!(g.full < TAU);
        assert!(!g.worthwhile(&w, 2, 0.));
    }

    #[test]
    fn arbitrary_topologies_promote_all_accepted_ancestors() {
        assert!(Window::new(&[-1, 1], 1.).is_none());
        assert!(Window::new(&[-1; LIMIT], 1.).is_none());
        let mut seed = 77u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for _ in 0..1024 {
            let mut parents = [-1; LIMIT];
            for (i, p) in parents.iter_mut().enumerate().skip(1) {
                *p = (next() as usize % i) as i32;
            }
            let survival = [0.; LIMIT].map(|_| next() as f64 / u32::MAX as f64);
            for leaf in 0..LIMIT {
                let mask = gdn_materialize_mask(&parents, &survival, leaf);
                for (i, &p) in survival.iter().enumerate() {
                    if i == leaf || p >= TAU {
                        assert_ne!(mask & (1 << i), 0);
                    }
                    if i > 0 && mask & (1 << i) != 0 {
                        assert_ne!(mask & (1 << parents[i]), 0);
                    }
                }
            }
        }
    }
}
