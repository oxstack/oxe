//! Speculative MiniCPM5 expert union. Each worker makes the same decision
//! from replicated router rows, without adding a barrier.
use super::*;
use std::sync::atomic::AtomicBool;

#[derive(Default)]
pub(super) struct Governor {
    pub budget: AtomicUsize,
    pub pending: AtomicBool,
    ema: std::sync::Mutex<(f32, usize)>,
}
impl Governor {
    pub fn configure(&mut self, value: &str) {
        let b = match value {
            "on" => 34,
            s => s
                .parse::<usize>()
                .ok()
                .filter(|b| (32..=48).contains(b))
                .unwrap_or(0),
        };
        self.budget.store(b, Relaxed);
        self.pending.store(false, Relaxed);
        *self.ema.get_mut().unwrap() = (2.43, 0);
    }
    pub fn commit(&self, m: usize) {
        if !self.pending.swap(false, Relaxed) {
            return;
        }
        let mut state = self.ema.lock().unwrap();
        state.0 += 0.25 * (m.saturating_sub(1) as f32 - state.0);
        state.1 += 1;
        // Four observations per rung. Allow modest workload variability.
        if state.1 >= 4 && state.0 < 2.0 {
            let b = self.budget.load(Relaxed);
            self.budget.store(
                match b {
                    32..=41 => 42,
                    42..=47 => 48,
                    _ => 0,
                },
                Relaxed,
            );
            state.1 = 0;
        }
    }
}

const N: usize = 160;
#[derive(Default, Clone, Copy)]
struct Rank {
    score: f32,
    freq: u8,
    keep: bool,
}

fn select<'a>(
    rows: impl Iterator<Item = (&'a [i32], &'a [f32])> + Clone,
    surv: Option<&[f32]>,
    core: usize,
    budget: usize,
    bytes: impl Fn(usize) -> usize,
) -> [Rank; N] {
    let mut ranks = [Rank::default(); N];
    let mut left = budget;
    for (lane, (ids, weights)) in rows.clone().enumerate() {
        let p = surv
            .and_then(|s| s.get(lane))
            .copied()
            .unwrap_or_else(|| 0.75f32.powi(lane as i32))
            .clamp(0., 1.);
        for (j, (&id, &w)) in ids.iter().zip(weights).enumerate() {
            let r = &mut ranks[id as usize];
            r.score += p * w;
            r.freq += 1;
            if !r.keep && (lane == 0 || (lane == 1 && j < core)) {
                r.keep = true;
                left -= 1;
            }
        }
    }
    let mut ids = [0u8; N];
    let mut n = 0;
    for (e, r) in ranks.iter_mut().enumerate() {
        if r.freq > 0 && !r.keep {
            r.score /= bytes(e).max(1) as f32;
            ids[n] = e as u8;
            n += 1;
        }
    }
    let order = |a: usize, b: usize, ranks: &[Rank; N]| {
        let (x, y) = (ranks[a], ranks[b]);
        y.score
            .total_cmp(&x.score)
            .then(y.freq.cmp(&x.freq))
            .then(a.cmp(&b))
    };
    if left < n {
        ids[..n].select_nth_unstable_by(left, |&a, &b| order(a as usize, b as usize, &ranks));
    }
    let mut required = ranks.map(|r| r.keep);
    for &e in &ids[..left.min(n)] {
        ranks[e as usize].keep = true
    }
    // Preserve at least one routed expert for every later lane. Exchange
    // the lowest priced optional winners before increasing the budget.
    // Even fully disjoint cores plus 14 singletons fit in 46 slots.
    let mut extra = 0;
    for (lane, _) in rows.skip(2) {
        let best = lane
            .iter()
            .map(|&id| id as usize)
            .find(|&e| ranks[e].keep)
            .unwrap_or_else(|| {
                let e = lane[0] as usize;
                ranks[e].keep = true;
                extra += 1;
                e
            });
        required[best] = true;
    }
    while extra > 0 {
        let Some(e) = ids[..left.min(n)]
            .iter()
            .map(|&id| id as usize)
            .filter(|&e| ranks[e].keep && !required[e])
            .max_by(|&a, &b| order(a, b, &ranks))
        else {
            break;
        };
        ranks[e].keep = false;
        extra -= 1;
    }
    ranks
}

impl Engine<'_> {
    pub(super) fn route_verify(&self, tss: &mut [ThreadState], l: usize, run: &Run) {
        if run.union_budget == 0 || run.exact_copy || run.multi_slot.is_some() {
            return self.route_all(tss, l, run.exact_copy);
        }
        if !(4..=24).contains(&l) {
            return self.route_all(tss, l, true);
        }
        let mut sums = [0.; 16];
        for (i, t) in tss.iter_mut().enumerate() {
            sums[i] = self.route_base(t, l, i)
        }
        let m = self.layer(l).moe();
        // Standard GGUF has one quant per tensor, shared by all experts
        // within a layer. Do not infer per-expert costs from other layers.
        let cost = [m.gate_exps, m.up_exps, m.down_exps]
            .iter()
            .map(|&id| self.w(id).expert_bytes())
            .sum::<usize>();
        let selected = select(
            tss.iter().map(|t| (&t.ids[..16], &t.w[..16])),
            run.survivals,
            self.union_core,
            run.union_budget,
            |_| cost,
        );
        for (i, t) in tss.iter_mut().enumerate() {
            let mut n = 0;
            for j in 0..16 {
                if selected[t.ids[j] as usize].keep {
                    t.ids.swap(n, j);
                    t.w.swap(n, j);
                    n += 1;
                }
            }
            debug_assert!(n > 0);
            self.route_finalize(t, sums[i], 16, n);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn core_and_cost() {
        let ids: [i32; 48] = std::array::from_fn(|i| i as i32);
        let w = [1.; 16];
        let r = select(
            ids.chunks(16).map(|row| (row, &w[..])),
            Some(&[1.; 3]),
            12,
            32,
            |i| if i >= 44 { 144 } else { 210 },
        );
        assert!(r[..28].iter().chain(&r[44..48]).all(|r| r.keep));
        assert_eq!(r.iter().filter(|r| r.keep).count(), 32);
    }
    #[test]
    fn disjoint_lanes_keep_coverage_and_ties_are_stable() {
        let ids: [i32; 128] = std::array::from_fn(|i| i as i32);
        let w = [1.; 16];
        let r = select(
            ids.chunks(16).map(|row| (row, &w[..])),
            Some(&[1.; 8]),
            12,
            34,
            |_| 144,
        );
        assert_eq!(r.iter().filter(|r| r.keep).count(), 34);
        for i in 2..8 {
            assert!(r[i * 16].keep);
        }
        assert!(r[..28].iter().all(|r| r.keep));
    }

    #[test]
    fn governor_fails_open() {
        assert!(!FastModeV2Config::strict().adaptive_verify);
        assert!(!FastModeV2Config::turbo().adaptive_verify);
        let mut g = Governor::default();
        g.configure("on");
        for b in [34, 42, 48, 0] {
            assert_eq!(g.budget.load(Relaxed), b);
            for _ in 0..4 {
                g.pending.store(true, Relaxed);
                g.commit(1);
            }
        }
    }
}
