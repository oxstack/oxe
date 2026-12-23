//! FIFO round-robin scheduling of isolated prompt suffixes.
use std::collections::VecDeque;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    pub slot_id: usize,
    pub base_pos: usize,
    pub chunk_len: usize,
    pub is_final_chunk: bool,
}
struct Lane {
    slot: usize,
    pos: usize,
    end: usize,
}
pub struct PrefillBatchPlanner {
    lanes: VecDeque<Lane>,
    budget: usize,
}
impl Default for PrefillBatchPlanner {
    fn default() -> Self {
        Self::new(4096)
    }
}
impl PrefillBatchPlanner {
    pub fn new(max_batched_tokens: usize) -> Self {
        Self {
            budget: max_batched_tokens.max(1),
            lanes: VecDeque::new(),
        }
    }
    /// Fully cached prompts need no prefill. Caller owns their final logits.
    pub fn admit(&mut self, slot_id: usize, matched: usize, total: usize) -> bool {
        if matched > total || self.lanes.iter().any(|l| l.slot == slot_id) {
            return false;
        }
        if matched < total {
            self.lanes.push_back(Lane {
                slot: slot_id,
                pos: matched,
                end: total,
            });
        }
        true
    }
    pub fn cancel(&mut self, slot_id: usize) {
        self.lanes.retain(|lane| lane.slot != slot_id);
    }
    pub fn prefill_batch(&mut self) -> Vec<Chunk> {
        self.pack(|_, _, remaining, share| remaining.min(share))
    }
    /// Preserve indivisible strict backend calls. The budget must fit the largest call.
    pub fn strict_batch(&mut self, mut next: impl FnMut(usize, usize) -> usize) -> Vec<Chunk> {
        self.pack(|id, pos, _, _| next(id, pos) - pos)
    }
    fn pack(&mut self, mut size: impl FnMut(usize, usize, usize, usize) -> usize) -> Vec<Chunk> {
        let mut left = self.budget;
        let mut out = Vec::new();
        for count in (1..=self.lanes.len()).rev() {
            if left == 0 {
                break;
            }
            let mut lane = self.lanes.pop_front().unwrap();
            let len = size(
                lane.slot,
                lane.pos,
                lane.end - lane.pos,
                left.div_ceil(count),
            );
            assert!(len > 0 && len <= lane.end - lane.pos && len <= self.budget);
            if len > left {
                self.lanes.push_front(lane);
                break;
            }
            left -= len;
            out.push(Chunk {
                slot_id: lane.slot,
                base_pos: lane.pos,
                chunk_len: len,
                is_final_chunk: lane.pos + len == lane.end,
            });
            lane.pos += len;
            if lane.pos != lane.end {
                self.lanes.push_back(lane);
            }
        }
        out
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn burst() {
        let mut p = PrefillBatchPlanner::default();
        let mut pos = [64; 32];
        for i in 0..32 {
            assert!(p.admit(i, 64, 1000 + i));
        }
        assert!(!p.admit(0, 0, 8));
        assert!(!p.admit(33, 10, 9));
        assert!(p.admit(33, 10, 10));
        for round in 0..8 {
            let b = p.prefill_batch();
            if round == 0 {
                assert_eq!(b.len(), 32)
            }
            assert!(b.iter().map(|c| c.chunk_len).sum::<usize>() <= 4096);
            for c in b {
                let i = c.slot_id;
                assert_eq!(pos[i], c.base_pos);
                pos[i] += c.chunk_len;
                assert_eq!(c.is_final_chunk, pos[i] == 1000 + i);
            }
        }
        assert!(p.prefill_batch().is_empty());
    }
    #[test]
    fn indivisible() {
        let mut p = PrefillBatchPlanner::new(8);
        for i in 0..3 {
            p.admit(i, 64, 74);
        }
        for i in 0..6 {
            assert_eq!(p.strict_batch(|_, pos| pos + 5)[0].slot_id, i % 3);
        }
    }
}
