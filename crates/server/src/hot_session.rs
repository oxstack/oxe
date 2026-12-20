//! Engine-local recurrent deltas. KV stays in the live graph. A point
//! cannot outlive its backing rows, even when another session has the same IDs.
use std::collections::VecDeque;

pub(crate) trait Point {
    fn prefix(&self) -> &[u32];
    fn bytes(&self) -> usize;
}

const SLOTS: usize = 4;
pub(crate) struct HotSessionPool<S> {
    budget: usize,
    used: usize,
    points: VecDeque<S>,
}

impl<S: Point> HotSessionPool<S> {
    pub fn configured() -> Self {
        Self::new(Self::configured_bytes())
    }

    pub fn configured_bytes() -> usize {
        let mode = crate::adaptive_drafter::mode("OXE_HOT_REWIND_RING");
        let mb = std::env::var("OXE_HOT_REWIND_RING_MB")
            .map_or(256, |s| s.trim().parse::<usize>().unwrap_or(0))
            .min(2048);
        match mode {
            "on" => mb << 20,
            "auto" => (mb << 20).min(Self::available() / 16),
            _ => 0,
        }
    }

    pub fn new(bytes: usize) -> Self {
        // Charge the deque's entire backing allocation up front.
        Self {
            budget: bytes.saturating_sub(SLOTS * size_of::<S>()),
            used: 0,
            points: VecDeque::new(),
        }
    }

    fn available() -> usize {
        let free = crate::cache::meminfo().1;
        #[cfg(target_os = "linux")]
        let free = free.and_then(crate::cache::launch_available_memory);
        usize::try_from(free.unwrap_or_default())
            .unwrap_or(0)
            .saturating_sub(1 << 30)
    }

    pub fn enabled(&self) -> bool {
        self.budget != 0
    }

    pub fn truncate(&mut self, pos: usize) {
        while self.points.back().is_some_and(|s| s.prefix().len() > pos) {
            self.used -= self.points.pop_back().unwrap().bytes();
        }
    }

    // Evict BEFORE cloning a delta. Never rely on compression or on the OS
    // returning freed pages to satisfy a memory limit.
    pub fn prepare(&mut self, pos: usize, bytes: usize) -> bool {
        if pos == 0 || bytes > self.budget || !self.enabled() {
            return false;
        }
        if self.points.back().is_some_and(|s| s.prefix().len() == pos) {
            return false;
        }
        self.truncate(pos - 1);
        while self.points.len() >= SLOTS || self.used > self.budget - bytes {
            self.used -= self.points.pop_front().unwrap().bytes();
        }
        if bytes.saturating_add(SLOTS * size_of::<S>()) > Self::available() {
            self.truncate(0);
            return false;
        }
        self.points
            .try_reserve_exact(SLOTS - self.points.len())
            .is_ok()
    }

    pub fn put(&mut self, s: S) {
        let bytes = s.bytes();
        if bytes <= self.budget - self.used && self.points.len() < SLOTS {
            self.used += bytes;
            self.points.push_back(s);
        }
    }

    pub fn nearest(&self, prefix: &[u32]) -> usize {
        self.points
            .iter()
            .rev()
            .find(|s| prefix.starts_with(s.prefix()))
            .map_or(0, |s| s.prefix().len())
    }

    pub fn take(&mut self, prefix: &[u32]) -> Option<S> {
        self.truncate(prefix.len());
        if self.points.back()?.prefix() != prefix {
            return None;
        }
        let point = self.points.pop_back()?;
        self.used -= point.bytes();
        Some(point)
    }
}

#[test]
fn hot_rewind_evict_and_release() {
    use std::sync::Arc;
    struct TestPoint(Vec<u32>, Arc<()>);
    impl Point for TestPoint {
        fn prefix(&self) -> &[u32] {
            &self.0
        }
        fn bytes(&self) -> usize {
            64
        }
    }
    let handle = Arc::new(());
    for count in [1, 2, 4, 8] {
        let mut pool = HotSessionPool::new(4 * size_of::<TestPoint>() + 64 * count);
        for pos in 1..=10 {
            assert!(pool.prepare(pos, 64));
            pool.put(TestPoint(vec![7; pos], handle.clone()));
            assert!(pool.used <= pool.budget);
            assert_eq!(Arc::strong_count(&handle), 1 + pos.min(count).min(4));
        }
        let oldest = 11 - count.min(4);
        assert_eq!(pool.nearest(&vec![7; oldest - 1]), 0);
        assert_eq!(pool.nearest(&vec![7; oldest]), oldest);
        assert!(!pool.prepare(11, 64 * count + 1));
        assert!(Arc::ptr_eq(&pool.points[0].1, &handle));
        pool.truncate(0);
        assert_eq!(pool.used, 0);
        assert_eq!(Arc::strong_count(&handle), 1);
    }
}
