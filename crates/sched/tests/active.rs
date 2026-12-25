// SPDX-License-Identifier: MIT
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Duration;

#[test]
fn alternating_widths_resume_after_odd_barrier_counts() {
    let mut cpus = sched::online_allowed_cpus();
    cpus.truncate(12);
    if cpus.len() < 2 {
        return;
    }
    let pool = sched::Pool::new(&cpus, Duration::ZERO).unwrap();
    for rounds in [1, 3, 2, 1, 5] {
        for width in (1..=cpus.len()).rev() {
            let arrivals = AtomicUsize::new(0);
            pool.run_active(width, |ctx| {
                arrivals.fetch_add(1, Relaxed);
                for _ in 0..rounds {
                    ctx.barrier();
                }
                assert_eq!(arrivals.load(Relaxed), width);
            });
        }
    }
}
