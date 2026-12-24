//! Bounded lexical suffix index over the same committed token ring as CompactSam.
//! Fingerprints only select proposals. Every emitted ID comes from the ring.
use super::{CompactSam, WorkspaceSamScope, TURN_SENTINEL};

const WORD: u32 = 1 << 31;
const LINE: u32 = 1;
const BUCKETS: usize = 4096;
const WIDTH: usize = 4;

#[derive(Default)]
pub(crate) struct Lexicon(Vec<u32>, Vec<slots::Piece>);
mod slots;

impl Lexicon {
    pub(crate) fn from_tokenizer(tok: &tokenizer::Tokenizer) -> Self {
        if !super::workspace_sam_enabled_from_env() {
            return Self::default();
        }
        Self::build(tok)
    }

    pub(crate) fn build(tok: &tokenizer::Tokenizer) -> Self {
        if tok.n_vocab() > 524_288 {
            return Self::default();
        }
        Self(
            (0..tok.n_vocab())
                .map(|i| fingerprint(&tok.piece(i as u32, false)))
                .collect(),
            slots::build(tok),
        )
    }

    fn get(&self, id: u32) -> u32 {
        self.0.get(id as usize).copied().unwrap_or(0)
    }

    // A signature keeps syntax and line breaks but abstracts identifier names.
    fn shape(&self, tokens: &[u32]) -> Option<u32> {
        let mut hash = 0u32;
        let mut syntax = 0;
        for &id in tokens.last_chunk::<WIDTH>()? {
            let key = self.get(id);
            if key == 0 {
                return None;
            }
            let atom = if key & WORD != 0 {
                WORD
            } else {
                syntax += 1;
                key
            };
            hash = hash.rotate_left(7).wrapping_add(atom);
        }
        (2..WIDTH).contains(&syntax).then_some(hash)
    }
}

fn fingerprint(bytes: &[u8]) -> u32 {
    if bytes.contains(&b'\n') {
        return LINE;
    }
    let trimmed = bytes.trim_ascii();
    if trimmed.is_empty() {
        return 0;
    }
    let word = trimmed
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'_');
    let hash = trimmed.iter().fold(2166136261u32, |h, b| {
        (h ^ u32::from(*b)).wrapping_mul(16777619)
    });
    (hash & !WORD).max(2) | if word { WORD } else { 0 }
}

#[derive(Default, Debug, Clone)]
pub(super) struct ContextIndex {
    indexed: usize,
    lines: Vec<u32>,
    // Separate two-way tables for normalized spellings and signature suffixes.
    slots: Vec<[u32; 2]>,
}

impl ContextIndex {
    pub(super) fn bytes(&self) -> usize {
        self.slots.capacity() * size_of::<[u32; 2]>() + self.lines.capacity() * 4
    }

    fn slots_for(lex: &Lexicon, tail: &[u32]) -> [Option<usize>; 2] {
        let word = lex.get(*tail.last().unwrap());
        let bucket = |h: u32| (h.wrapping_mul(2654435769) >> 20) as usize;
        [
            (word & WORD != 0).then(|| bucket(word)),
            lex.shape(tail).map(|s| BUCKETS + bucket(s)),
        ]
    }

    fn line_key(ids: &[u32]) -> usize {
        ids.iter()
            .fold(0u32, |h, &id| h.wrapping_mul(16777619) ^ id) as usize
            % BUCKETS
    }
    fn update(&mut self, lex: &Lexicon, tokens: &[u32]) {
        if self.slots.is_empty() {
            self.slots.resize(2 * BUCKETS, [u32::MAX; 2]);
        }
        // Defer the final position until it has a committed successor.
        while self.indexed + 1 < tokens.len() {
            let i = self.indexed;
            self.indexed += 1;
            if tokens[i + 1] == TURN_SENTINEL {
                continue;
            }
            if i >= 2
                && (i == 2 || tokens[i - 3] == TURN_SENTINEL || lex.get(tokens[i - 3]) == LINE)
                && !tokens[i - 2..=i].contains(&TURN_SENTINEL)
            {
                if self.lines.is_empty() {
                    self.lines.resize(BUCKETS, u32::MAX)
                }
                self.lines[Self::line_key(&tokens[i - 2..=i])] = i as u32;
            }
            for slot in Self::slots_for(lex, &tokens[..=i]).into_iter().flatten() {
                self.slots[slot] = [i as u32, self.slots[slot][0]];
            }
        }
    }
}

impl CompactSam {
    pub(super) fn edit(
        &mut self,
        lex: &Lexicon,
        tail: &[u32],
        cap: usize,
    ) -> Option<(usize, Vec<u32>)> {
        if cap == 0 || lex.0.is_empty() {
            return None;
        }
        let cap = cap.min(63);
        if let Some(hit) = self.slot(lex, tail, cap) {
            return Some(hit);
        }
        let key = tail.last_chunk::<3>()?;
        if tail.len() > 3 && lex.get(tail[tail.len() - 4]) != LINE {
            return None;
        }
        self.context.update(lex, &self.tokens);
        let ep = *self.context.lines.get(ContextIndex::line_key(key))? as usize;
        if ep >= self.tokens.len() || self.tokens[ep - 2..=ep] != *key {
            return None;
        }
        let n = self.avail_after(tail, ep, cap);
        (n > 0).then(|| (3, self.tokens[ep + 1..][..n].to_vec()))
    }
    fn fusion(&mut self, lex: &Lexicon, tail: &[u32], depth: usize) -> Vec<(usize, Vec<u32>)> {
        let mut hints = self.query_tree_branches(tail, 4, 2, depth);
        if hints.len() == 2 || lex.0.is_empty() || tail.is_empty() || depth == 0 {
            return hints;
        }
        if let Some(hint) = self.slot(lex, tail, depth.min(15)) {
            if !hints.iter().any(|(_, h)| h == &hint.1) {
                hints.push(hint);
            }
            return hints;
        }
        self.context.update(lex, &self.tokens);
        let mut candidates = [(0, 0, 0); 4];
        let mut n = 0;
        for (kind, slot) in ContextIndex::slots_for(lex, tail).into_iter().enumerate() {
            let Some(slot) = slot else { continue };
            for ep in self.context.slots[slot] {
                if ep == u32::MAX {
                    continue;
                }
                let ep = ep as usize;
                let prev = &self.tokens[..=ep];
                let mut matched = 0;
                let mut exact = 0;
                for (&a, &b) in tail.iter().rev().zip(prev.iter().rev()).take(16) {
                    let (x, y) = (lex.get(a), lex.get(b));
                    if x == 0 || y == 0 {
                        break;
                    }
                    if x == y {
                        exact += 1;
                    } else if kind == 0 || x & y & WORD == 0 {
                        break;
                    }
                    matched += 1;
                    if x == LINE && matched > 1 {
                        break;
                    }
                }
                if matched == 0 || (kind == 1 && (matched < WIDTH || exact < 3)) {
                    continue;
                }
                let avail = self.avail_after(tail, ep, depth.min(15));
                if avail == 0 {
                    continue;
                }
                // Short lexical anchors never receive Horizon's long-copy prior.
                let score = matched + exact + usize::from(self.tokens.len() - ep <= 256);
                candidates[n] = (score, ep, avail);
                n += 1;
            }
        }
        candidates[..n].sort_unstable();
        for &(score, ep, len) in candidates[..n].iter().rev() {
            let chain = &self.tokens[ep + 1..][..len];
            if hints.iter().any(|(_, h)| h.first() == chain.first()) {
                continue;
            }
            hints.push(((score / 2).clamp(2, 7), chain.to_vec()));
            if hints.len() == 2 {
                break;
            }
        }
        hints
    }
}

impl WorkspaceSamScope {
    pub(crate) fn fusion_hints(
        &self,
        lex: &Lexicon,
        tail: &[u32],
        depth: usize,
    ) -> Vec<(usize, Vec<u32>)> {
        if !self.store.enabled {
            return Vec::new();
        }
        let mut inner = self.store.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.tick = inner.tick.wrapping_add(1);
        let tick = inner.tick;
        let Some(entry) = inner.entries.iter_mut().find(|e| e.key == self.key) else {
            return Vec::new();
        };
        entry.last_used = tick;
        let mut hints = entry.sam.fusion(lex, tail, depth.min(15));
        if let Some(index) = &entry.repo {
            for (len, tokens) in index.query_tree_branches(tail, 4, 2, depth.min(15)) {
                if !hints.iter().any(|(_, other)| *other == tokens) {
                    hints.push((len, tokens))
                }
            }
        }
        hints
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use model::dflash::{horizon::*, CandidateTree};

    #[test]
    fn normalized_signature_stream_and_eviction() {
        let lex = Lexicon(
            [
                "fn", " read", "(", "key", ":", " Key", ")", "read", "idx", "\n", "  read", "x",
            ]
            .map(|p| fingerprint(p.as_bytes()))
            .to_vec(),
            Vec::new(),
        );
        let mut s = CompactSam::new(16);
        s.observe_stream(&[0, 1, 2, 3], true);
        assert!(s.fusion(&lex, &[7, 2, 8, 4], 15).is_empty());
        s.observe_stream(&[4, 5, 6], false);
        assert_eq!(s.fusion(&lex, &[7, 2, 8, 4], 15)[0].1, [5, 6]);
        assert_eq!(s.fusion(&lex, &[10], 2)[0].1, [2, 3]);
        s.observe_stream(&[9, 7, 11], true);
        assert_eq!(s.fusion(&lex, &[10], 15)[0].1, [11]);
        assert_eq!(s.fusion(&lex, &[7, 2, 8, 4], 15)[0].1, [5, 6]);
        s.reject_edges(&[model::episodic::RejectedEdge {
            context: [2, 8, 4],
            failed: 5,
        }]);
        assert!(s.fusion(&lex, &[7, 2, 8, 4], 15).is_empty());
        s.observe_stream(&[11; 16], true);
        assert!(s.fusion(&lex, &[10], 15).is_empty());
        assert!(s.context.bytes() <= 81920);
    }

    #[test]
    fn line_continuation_and_tied_eos() {
        let lex = Lexicon(
            ["value", ")", ";", "\n", "next", "renamed"]
                .map(|p| fingerprint(p.as_bytes()))
                .to_vec(),
            Vec::new(),
        );
        let mut s = CompactSam::new(32);
        s.observe_tokens(&[0, 1, 2, 3, 4]);
        assert_eq!(s.fusion(&lex, &[5, 1, 2, 3], 15)[0].1, [4]);
        let mut c = CandidateTree::root_only(3);
        c.push(0, 4, 0.4).unwrap();
        let mut src = FusionSources::neural(&c);
        src.workspace(&mut c, &[(3, &[1, 2])]);
        let tree = model::spec_tree::Tree::pack(&c, 16, 15).unwrap();
        let eos = crate::sampling::argmax(&[1., 1., 0., 0., 1.]);
        assert_eq!(eos, 0);
        assert_eq!(tree.walk(|_, _| eos).output(), &[0]);
        assert_eq!(tree.walk_active(1, |_, _| 1).lanes(), &[0]);
    }

    #[test]
    fn seeded_point_rejection_at_every_depth() {
        use model::spec_tree::{leviathan, Tree};
        let mut c = CandidateTree::root_only(99);
        let chain = std::array::from_fn::<_, 15, _>(|i| i as u32 + 1);
        FusionSources::neural(&c).workspace(&mut c, &[(5, &chain)]);
        let tree = Tree::pack(&c, 16, 15).unwrap();
        for depth in 1..=15 {
            let mut seed = 17u32;
            let mut draws = 0;
            let path = tree.walk(|lane, proposal| {
                // Force prior acceptance, then leave a nontrivial residual
                // with tied alternatives. No draw may visit a rejected child.
                let id = proposal.unwrap();
                let target = if lane + 1 == depth {
                    [(id, 0.), (42, 0.5), (43, 0.5)]
                } else {
                    [(id, 1.), (42, 0.), (43, 0.)]
                };
                leviathan(
                    target.into_iter(),
                    proposal,
                    |x| f64::from(x == id),
                    || {
                        draws += 1;
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        f64::from(seed) / 4294967296.
                    },
                )
            });
            assert_eq!(draws, depth + 1);
            assert_eq!(path.lanes().len(), depth);
            assert_eq!(&path.output()[..depth - 1], &chain[..depth - 1]);
            assert_eq!(
                path.output()[depth - 1],
                if seed < 1 << 31 { 42 } else { 43 }
            );
        }
    }

    #[test]
    fn weak_roots_and_shared_paths() {
        for confidence in [0.45, 0.96] {
            let mut c = CandidateTree::root_only(2);
            c.push(0, 3, confidence).unwrap();
            let mut src = FusionSources::neural(&c);
            src.workspace(&mut c, &[(2, &[4, 5]), (5, &[3, 6])]);
            assert_eq!(c.len, if confidence < 0.85 { 5 } else { 3 });
            assert_eq!(c.tokens[..c.len].iter().filter(|&&v| v == 3).count(), 1);
        }
    }
}

#[cfg(test)]
mod replay;

#[test]
fn line_bookmark_is_exact_and_turn_bounded() {
    let mut s = CompactSam::new(128);
    let lex = Lexicon(vec![LINE, WORD, WORD, WORD], vec![]);
    let mut span = vec![0, 1, 2, 3];
    span.extend(10..90);
    s.observe_stream(&span, true);
    assert_eq!(
        s.edit(&lex, &[0, 1, 2, 3], 90).unwrap().1,
        (10..73).collect::<Vec<_>>()
    );
    s.observe_stream(&[1, 2, 3, 42], true);
    s.observe_stream(&[4, 5], true);
    assert_eq!(s.edit(&lex, &[1, 2, 3], 63).unwrap().1, [42]);
    assert!(s.edit(&lex, &[1, 2, 4], 63).is_none());
    s.clear();
    assert!(s.edit(&lex, &[1, 2, 3], 63).is_none());
}
