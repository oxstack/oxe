//! Driver-local measurements. Never sleep or revoke an active slot.
use super::*;
use oxe_core::concurrency::{ConcurrencyController, Feedback};
const CEILING: usize = if cfg!(target_os = "macos") {
    33 << 30
} else {
    25 << 30
};

fn rss() -> usize {
    oxe_supervisor::memory::process_rss_bytes(std::process::id())
        .and_then(|v| v.try_into().ok())
        .unwrap_or(usize::MAX)
}

pub(super) fn free() -> usize {
    CEILING.saturating_sub(rss())
}

pub(super) struct Driver {
    controller: ConcurrencyController,
    previous: Option<Instant>,
}
impl Driver {
    pub fn new(max: usize) -> Self {
        Self {
            controller: ConcurrencyController::new(max, CEILING, 100_000, 2_000_000),
            previous: None,
        }
    }
    pub fn limit(&self) -> usize {
        self.controller.limit()
    }
    pub fn fits(&mut self, active: usize, reserved: usize, needed: usize) -> bool {
        active < self.limit() && self.controller.admits(active, rss(), reserved, needed)
    }
    pub fn tick_at(&mut self, slots: &mut [ActiveSlot], queued: bool, now: Instant) {
        if slots.is_empty() {
            self.previous = None;
            return;
        }
        let previous = self.previous.replace(now);
        let mut tokens = 0;
        let mut ttft = None;
        for slot in slots {
            if slot.sampled_n == 0 {
                let us = ((slot.queue_ms + slot.prompt_ms) * 1000.) as u64;
                ttft = Some(us.max(ttft.unwrap_or(0)));
            }
            tokens += slot.n_decoded.saturating_sub(slot.sampled_n);
            slot.sampled_n = slot.n_decoded;
        }
        let Some(t) = previous else { return };
        let elapsed_us = now
            .duration_since(t)
            .as_micros()
            .try_into()
            .unwrap_or(u64::MAX);
        self.controller.observe(Feedback {
            tokens,
            elapsed_us,
            itl_us: elapsed_us,
            ttft_us: ttft,
            queued,
        });
    }
}
