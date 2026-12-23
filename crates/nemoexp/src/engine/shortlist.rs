use super::{
    draft_winner,
    weights::{Matrix, SubsetScratch},
    Result,
};
use std::collections::VecDeque;

/// Keep half the budget pinned and replace the other half in insertion order.
/// A membership bitmap makes long prompt ingestion linear. Enumerate set bits
/// only once per changed shortlist, even for a multi-step MTP chain.
pub(super) struct AdaptiveDraftShortlist {
    vocab_groups: usize,
    curated: Vec<usize>,
    groups: Vec<usize>,
    recent: VecDeque<usize>,
    bits: Vec<u64>,
    dirty: bool,
    scratch: SubsetScratch,
}

impl AdaptiveDraftShortlist {
    // Fleet projection and partial commits bypass local shortlist maintenance,
    // including on the partition that owns the output head.
    pub(super) fn eligible_head(plan: &super::Plan) -> Option<&Matrix> {
        if plan.fleet || plan.latin.is_some() {
            return None;
        }
        plan.root.m.get("output")
    }

    pub fn configured(head: &Matrix, legacy: bool) -> Result<Option<Self>> {
        if legacy {
            return Ok(None);
        }
        let rows = match std::env::var("OXE_NEMO_MTP_ADAPTIVE_VOCAB") {
            Err(std::env::VarError::NotPresent) => 0,
            Ok(v) => v
                .parse::<usize>()
                .map_err(|_| "invalid OXE_NEMO_MTP_ADAPTIVE_VOCAB")?,
            Err(_) => return Err("invalid OXE_NEMO_MTP_ADAPTIVE_VOCAB".into()),
        };
        Self::with_budget(head, rows)
    }

    pub(super) fn with_budget(head: &Matrix, rows: usize) -> Result<Option<Self>> {
        let rows = if rows == 1 { 8192 } else { rows };
        if rows == 0 || rows == 32768 {
            return Ok(None);
        }
        if rows < 8 || !rows.is_multiple_of(4) {
            return Err("adaptive draft vocabulary must be a multiple of four >= 8".into());
        }
        Ok(
            (rows < head.rows && head.rows.is_multiple_of(4) && head.supports_subset())
                .then(|| Self::new(head, rows)),
        )
    }

    pub(super) fn new(head: &Matrix, rows: usize) -> Self {
        let n = rows / 4;
        let mut s = Self {
            vocab_groups: head.rows / 4,
            curated: Vec::with_capacity((n / 4).min(256)),
            groups: Vec::with_capacity(n),
            recent: VecDeque::with_capacity(n),
            bits: vec![0; (head.rows / 4).div_ceil(64)],
            dirty: false,
            scratch: SubsetScratch::new(head.cols, rows),
        };
        s.reset(&[]);
        s
    }

    /// Reserve at most one quarter of the budget for syntax groups.
    /// Leave at least one rotating group even on tiny test heads.
    pub fn curate(&mut self, ids: &[u32]) {
        self.curated.clear();
        let n = self.rows() / 4;
        for &id in ids.iter().take(256) {
            if self.curated.len() >= n / 4 {
                break;
            }
            let g = id as usize / 4;
            if g >= n / 2 && g < self.vocab_groups && !self.curated.contains(&g) {
                self.curated.push(g)
            }
        }
    }

    pub fn reset(&mut self, tokens: &[u32]) {
        let n = self.scratch.scores.len() / 4;
        self.groups.clear();
        self.groups.extend(0..n);
        self.bits.fill(0);
        self.recent.clear();
        self.dirty = false;
        for i in 0..n / 2 {
            self.bits[i / 64] |= 1 << (i % 64);
        }
        // Pin before filling the rotating partition. A high curated group
        // cannot accidentally evict a later pin inside the original prefix.
        for &g in &self.curated {
            self.bits[g / 64] |= 1 << (g % 64);
            self.dirty |= g >= n;
        }
        let rotating = n - n / 2 - self.curated.len();
        for g in n / 2..n {
            if self.recent.len() == rotating {
                break;
            }
            if self.bits[g / 64] & (1 << (g % 64)) == 0 {
                self.bits[g / 64] |= 1 << (g % 64);
                self.recent.push_front(g);
            }
        }
        self.observe(tokens);
    }

    pub fn contains(&self, id: u32) -> bool {
        let g = id as usize / 4;
        g < self.vocab_groups && self.bits[g / 64] & (1 << (g % 64)) != 0
    }

    pub fn observe(&mut self, tokens: &[u32]) {
        for &id in tokens {
            let g = id as usize / 4;
            if g >= self.vocab_groups || self.contains(id) {
                continue;
            }
            let Some(old) = self.recent.pop_front() else {
                break;
            };
            self.bits[old / 64] &= !(1 << (old % 64));
            self.recent.push_back(g);
            self.bits[g / 64] |= 1 << (g % 64);
            self.dirty = true;
        }
    }

    // Stable top four from a full target row. Insert the winner last so
    // it survives even when the dynamic partition has only one group.
    pub fn learn(&mut self, row: &[f32]) {
        let mut top = [(f32::NEG_INFINITY, 0); 4];
        for (id, &v) in row.iter().enumerate() {
            if !v.is_finite() || v <= top[3].0 {
                continue;
            }
            let mut j = 3;
            while j > 0 && v > top[j - 1].0 {
                top[j] = top[j - 1];
                j -= 1;
            }
            top[j] = (v, id as u32);
        }
        top.reverse();
        self.observe(&top.map(|(_, id)| id));
    }

    pub fn rows(&self) -> usize {
        self.scratch.scores.len()
    }

    pub fn argmax_subset(&mut self, head: &Matrix, x: &[f32]) -> Result<(u32, f32)> {
        if self.dirty {
            self.groups.clear();
            for (i, &word) in self.bits.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    self.groups.push(i * 64 + bits.trailing_zeros() as usize);
                    bits &= bits - 1;
                }
            }
            self.dirty = false;
        }
        head.project_subset(x, &self.groups, &mut self.scratch);
        let scores = &self.scratch.scores;
        if !super::finite_logits(scores) {
            return Err("nonfinite Nano logits".into());
        }
        let (i, mass) = draft_winner(scores);
        let i = i as usize;
        Ok(((4 * self.groups[i / 4] + i % 4) as u32, mass))
    }
}
