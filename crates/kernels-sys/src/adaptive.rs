//! Per-request speculative expert budget. Accessed only at verify boundaries.
#[derive(Default)]
pub struct Governor {
    budget: usize,
    middle: usize,
    max: usize,
    ema: f32,
    rounds: usize,
}

impl Governor {
    pub fn configure(&mut self, fast: bool, k: usize) {
        *self = if fast {
            Self::new(
                k,
                &std::env::var("OXE_ADAPTIVE_MOE_SPEC").unwrap_or_default(),
            )
        } else {
            Self::default()
        };
    }

    fn new(k: usize, value: &str) -> Self {
        let (min, middle, max) = match k {
            8 => (24, 30, 36),
            10 => (28, 36, 44),
            _ => return Self::default(),
        };
        let budget = match value {
            "on" => min,
            s => s
                .parse()
                .ok()
                .filter(|b| (min..=max).contains(b))
                .unwrap_or(0),
        };
        Self {
            budget,
            middle,
            max,
            ema: 2.43,
            rounds: 0,
        }
    }

    pub fn budget(&self) -> usize {
        self.budget
    }

    /// Count only rounds where the union was actually reduced.
    pub fn commit(&mut self, kept: usize) {
        self.ema += 0.25 * (kept.saturating_sub(1) as f32 - self.ema);
        self.rounds += 1;
        if self.rounds >= 4 && self.ema < 2. {
            self.budget = if self.budget == 0 || self.budget >= self.max {
                0
            } else if self.budget < self.middle {
                self.middle
            } else {
                self.max
            };
            self.rounds = 0;
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Rank {
    score: f32,
    count: u8,
    keep: bool,
    resident: bool,
}

/// Rows remain rectangular. Discarded slots have zero weight and alias a
/// lane-zero expert for consumers that require valid expert IDs.
pub fn prune<const N: usize, const K: usize>(
    ids: &mut [usize],
    weights: &mut [f32],
    layer: usize,
    budget: usize,
    resident: impl Fn(usize) -> bool,
) -> bool {
    if !(4..36).contains(&layer)
        || budget == 0
        || !matches!((N, K), (256, 8) | (512, 10))
        || ids.len() != weights.len()
        || !ids.len().is_multiple_of(K)
        || ids.len() > 16 * K
        || ids.len() <= budget
    {
        return false;
    }
    let mut ranks = [Rank::default(); N];
    let mut candidates = [0usize; 160];
    let mut n = 0;
    let mut required = 0;
    let mut survival = 1.;
    for (lane, (row, w)) in ids
        .as_chunks::<K>()
        .0
        .iter()
        .zip(weights.as_chunks::<K>().0)
        .enumerate()
    {
        let mut covered = false;
        for (j, (&id, &weight)) in row.iter().zip(w).enumerate() {
            if id >= N || !weight.is_finite() || weight < 0. {
                return false;
            }
            let rank = &mut ranks[id];
            if rank.count == 0 {
                candidates[n] = id;
                n += 1;
            }
            rank.count += 1;
            rank.score += weight * survival;
            if !rank.keep && (lane == 0 || (lane == 1 && j < K * 3 / 4)) {
                rank.keep = true;
                required += 1;
            }
            covered |= rank.keep && weight > 0.;
        }
        if !covered {
            let Some(i) = w.iter().position(|&v| v > 0.) else {
                return false;
            };
            ranks[row[i]].keep = true;
            required += 1;
        }
        survival *= 0.75;
    }
    if n <= budget || required > budget {
        return false;
    }
    let mut optional = 0;
    for i in 0..n {
        let e = candidates[i];
        if !ranks[e].keep {
            ranks[e].resident = resident(e);
            candidates[optional] = e;
            optional += 1;
        }
    }
    let left = budget - required;
    candidates[..optional].select_nth_unstable_by(left, |&a, &b| {
        let (x, y) = (ranks[a], ranks[b]);
        y.score
            .total_cmp(&x.score)
            .then(y.count.cmp(&x.count))
            .then(y.resident.cmp(&x.resident))
            .then(a.cmp(&b))
    });
    for &e in &candidates[..left] {
        ranks[e].keep = true;
    }
    let anchors: [usize; K] = std::array::from_fn(|i| ids[i]);
    if anchors
        .iter()
        .enumerate()
        .any(|(i, e)| anchors[..i].contains(e))
    {
        return false;
    }
    for (row, w) in ids
        .as_chunks_mut::<K>()
        .0
        .iter_mut()
        .zip(weights.as_chunks_mut::<K>().0.iter_mut())
        .skip(1)
    {
        if row.iter().all(|&e| ranks[e].keep) {
            continue;
        }
        // Some grouped kernels require distinct IDs even for dead slots.
        let original = *row;
        let mut padding = anchors.iter().filter(|e| !original.contains(e));
        let mut sum = 0.;
        for (id, v) in row.iter_mut().zip(w.iter_mut()) {
            if ranks[*id].keep {
                sum += *v;
            } else {
                *id = *padding.next().unwrap();
                *v = 0.;
            }
        }
        let scale = if K == 10 { 3.16 } else { 1. };
        for v in w {
            *v = *v / sum * scale;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    fn check<const N: usize, const K: usize>(budget: usize) {
        let mut ids: Vec<_> = (0..K * 6).collect();
        let mut w = vec![1. / K as f32; ids.len()];
        let orig = w.clone();
        for layer in [0, 3, 36, 39] {
            assert!(!prune::<N, K>(&mut ids, &mut w, layer, budget, |_| false));
        }
        assert!(!prune::<N, K>(&mut ids, &mut w, 4, 0, |_| false));
        assert!(prune::<N, K>(&mut ids, &mut w, 4, budget, |_| false));
        assert_eq!(w[..K], orig[..K]);
        for row in ids.chunks(K) {
            assert!(row.iter().enumerate().all(|(i, e)| !row[..i].contains(e)));
        }
        assert!(w[K..K + K * 3 / 4].iter().all(|&x| x > 0.));
        assert!(w.chunks(K).all(|r| r.iter().sum::<f32>() > 0.));
        assert_eq!(w.iter().filter(|&&x| x > 0.).count(), budget);
        let mut g = Governor::new(K, "on");
        assert_eq!(g.budget(), budget);
        assert_eq!(Governor::new(K, "off").budget(), 0);
        assert_eq!(Governor::new(K, "999").budget(), 0);
        assert_eq!(Governor::new(K, "32").budget(), 32);
        for _ in 0..8 {
            g.commit(6);
        }
        assert_eq!(g.budget(), budget);
        let mut g = Governor::new(K, "on");
        for _ in 0..12 {
            g.commit(1);
        }
        assert_eq!(g.budget(), 0);
        g.configure(false, K);
        assert_eq!(g.budget(), 0);
    }
    #[test]
    fn both_shapes() {
        check::<256, 8>(24);
        check::<512, 10>(28);
    }
    #[test]
    fn stable_resident_tie() {
        for (hot, expected) in [(false, 21), (true, 29)] {
            let mut ids: Vec<_> = (0..40).collect();
            let mut w = [0.316; 40];
            assert!(prune::<512, 10>(&mut ids, &mut w, 5, 28, |id| hot && id == 29));
            assert!(ids.contains(&expected));
            assert_eq!(ids.contains(&29), hot);
        }
    }
}
