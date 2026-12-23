//! Admission only. A falling limit drains existing sessions without preemption.
#[derive(Clone, Copy)]
pub struct Feedback {
    pub elapsed_us: u64,
    pub tokens: usize,
    pub itl_us: u64,
    pub ttft_us: Option<u64>,
    pub queued: bool,
}
pub struct ConcurrencyController {
    max: usize,
    limit: usize,
    ceiling: usize,
    itl: u64,
    ttft: u64,
    latency: f64,
    rate: f64,
}
impl ConcurrencyController {
    pub fn new(max: usize, ceiling: usize, itl_us: u64, ttft_us: u64) -> Self {
        Self {
            max: max.max(1),
            limit: 1,
            ceiling,
            itl: itl_us.max(1),
            ttft: ttft_us.max(1),
            latency: 0.,
            rate: 0.,
        }
    }
    pub fn limit(&self) -> usize {
        self.limit
    }
    pub fn observe(&mut self, f: Feedback) -> usize {
        if f.elapsed_us == 0 || f.tokens == 0 {
            return self.limit;
        }
        let ewma = |old: f64, x: f64| if old == 0. { x } else { old * 0.75 + x * 0.25 };
        self.latency = ewma(self.latency, f.itl_us as f64);
        self.rate = ewma(self.rate, f.tokens as f64 / f.elapsed_us as f64);
        // L = aggregate tokens/us * allowed residence time per token.
        let target = (self.rate * self.itl as f64).ceil() as usize;
        if self.latency > self.itl as f64
            || f.itl_us >= self.itl.saturating_mul(2)
            || f.ttft_us.is_some_and(|t| t > self.ttft)
        {
            self.limit = (self.limit / 2).max(1);
        } else if f.queued && self.latency <= self.itl as f64 && self.limit < target {
            self.limit = self.limit.saturating_add(1).min(self.max);
        } else if self.limit > target.max(1) {
            self.limit -= 1;
        }
        self.limit
    }
    /// A floor of one allows FIFO progress only when the reservation fits.
    pub fn admits(&mut self, active: usize, used: usize, reserved: usize, extra: usize) -> bool {
        let free = self
            .ceiling
            .checked_sub(used)
            .and_then(|n| n.checked_sub(reserved));
        if !free.is_some_and(|n| n >= extra) {
            self.limit = 1;
            return false;
        }
        let spare = free.unwrap() - extra;
        if spare < self.ceiling / 32 {
            self.limit = 1;
        }
        active < self.limit
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Feedback {
        Feedback {
            elapsed_us: 100,
            tokens: 4,
            itl_us: 100,
            ttft_us: None,
            queued: true,
        }
    }
    #[test]
    fn convergence() {
        for _ in 0..2 {
            let mut c = ConcurrencyController::new(8, 1024, 150, 500);
            assert_eq!(
                (0..8).map(|_| c.observe(sample())).collect::<Vec<_>>(),
                [2, 3, 4, 5, 6, 6, 6, 6]
            );
            assert_eq!(
                c.observe(Feedback {
                    itl_us: 300,
                    ..sample()
                }),
                3
            );
            assert_eq!(
                c.observe(Feedback {
                    ttft_us: Some(501),
                    ..sample()
                }),
                1
            );
        }
    }
    #[test]
    fn drain_and_resume() {
        let mut c = ConcurrencyController::new(4, 1024, 150, 500);
        c.observe(sample());
        assert!(c.admits(1, 500, 100, 100));
        assert!(!c.admits(1, 800, 100, 100));
        assert!(!c.admits(0, usize::MAX, 1, 1));
        assert!(c.admits(0, 800, 100, 100));
        assert!(c.observe(sample()) > 1);
    }
}
