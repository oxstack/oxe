//! Only committed inputs enter history. The pending greedy winner is the
//! first input of a burst, so width W buys W-1 proposals and one bonus.
const WIDTHS: [usize; 4] = [16, 32, 64, 128];
const ANCHOR: usize = 6;

#[derive(Default)]
pub(super) struct ContextCopy {
    pub history: Vec<u32>,
    level: usize,
    pub bursts: [usize; 4],
    pub accepted: usize,
    pub mtp_proposals: usize,
    pub mtp_accepted: usize,
}

impl ContextCopy {
    pub fn propose(&self, token: u32, limit: usize, sam: &[u32]) -> Option<Vec<u32>> {
        // Avoid scanning the prompt for a short match already found by SAM.
        // Confirmed runs may still expand through the wider copy ladder.
        if self.level > 0 || sam.is_empty() {
            if let Some(ids) = self.draft(token, limit) {
                return Some(ids);
            }
        }
        let count = sam.len().min(15).min(limit.saturating_sub(1));
        (count > 0).then(|| {
            std::iter::once(token)
                .chain(sam[..count].iter().copied())
                .collect()
        })
    }

    pub fn draft(&self, token: u32, limit: usize) -> Option<Vec<u32>> {
        let width = limit.min(WIDTHS[self.level]);
        let h = &self.history;
        if width < 2 || h.len() < ANCHOR {
            return None;
        }
        // Search again after every correction so insertions and deletions
        // realign as soon as the unchanged suffix is long enough.
        let suffix = &h[h.len() + 1 - ANCHOR..];
        let mut best = None;
        let mut score = 0;
        for (start, window) in h.windows(ANCHOR).enumerate().rev() {
            if window[ANCHOR - 1] != token || &window[..ANCHOR - 1] != suffix {
                continue;
            }
            let end = start + ANCHOR;
            let available = h.len() - end;
            if available * 4 < width * 3 {
                continue;
            }
            let extra = h[..start]
                .iter()
                .rev()
                .zip(h[..h.len() - suffix.len()].iter().rev())
                .take(32)
                .take_while(|(a, b)| a == b)
                .count();
            if best.is_none() || extra > score {
                best = Some(end);
                score = extra;
                if score == 32 {
                    break;
                }
            }
        }
        let end = best?;
        Some(h[end - 1..(end - 1 + width).min(h.len())].to_vec())
    }

    pub fn record(&mut self, width: usize, emitted: usize) {
        self.bursts[self.level] += 1;
        self.accepted += emitted - 1;
        self.level = if emitted == width {
            (self.level + 1).min(WIDTHS.len() - 1)
        } else {
            0
        };
    }

    pub fn miss(&mut self) {
        self.level = 0;
    }
}

#[test]
fn ladder_and_edited_seam() {
    let mut copy = ContextCopy::default();
    copy.history.extend(0..500);
    copy.history.extend([900, 901, 0, 1, 2, 3, 4]);
    let mut token = 5;
    for width in [16, 32, 64, 128] {
        let ids = copy.draft(token, 128).unwrap();
        assert_eq!(ids, (token..token + width as u32).collect::<Vec<_>>());
        copy.history.extend(ids);
        copy.record(width, width);
        token += width as u32;
    }
    copy.record(128, 3);
    assert_eq!(copy.draft(token, 128).unwrap().len(), 16);
    for remaining in [11, 12] {
        copy.history = (0..6 + remaining - 5).chain(0..5).collect();
        assert_eq!(copy.draft(5, 128).is_some(), remaining == 12);
    }
}

impl ContextCopy {
    pub(super) fn transfer(
        &mut self,
        io: &mut fitq::state::Transfer<'_>,
        tokens: &[u32],
    ) -> std::io::Result<()> {
        let mut level = [self.level as u8];
        io.bytes(&mut level)?;
        if io.loading() {
            self.history.extend_from_slice(tokens);
            self.level = usize::from(level[0]).min(WIDTHS.len() - 1);
        }
        Ok(())
    }
}
