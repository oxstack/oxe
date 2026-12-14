//! Host admission on Darwin. No cgroup, PSI or no-swap guarantees.
use crate::lifecycle::MemorySample;
pub(crate) use sched::process_rss_bytes;
use std::io;

#[derive(Clone, Default)]
pub struct MemorySource {
    _private: (),
}
impl MemorySource {
    pub fn sample(&self) -> io::Result<MemorySample> {
        Ok(MemorySample {
            available_bytes: image_headroom()?,
            swap_free_bytes: 0,
            psi_full_avg10: 0.,
            swap_current_bytes: 0,
            swap_limit_zero: false,
            oom_events: 0,
            host_oom_kills: 0,
            pids_max_events: 0,
        })
    }
    pub fn sample_child(&self, _pid: u32) -> io::Result<MemorySample> {
        self.sample()
    }
}
pub fn image_headroom() -> io::Result<u64> {
    sched::available_memory()
}
