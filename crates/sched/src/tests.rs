use super::*;
use std::sync::atomic::AtomicUsize;

fn test_cpus(n: usize) -> Vec<usize> {
    let avail = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    (0..n).map(|i| i % avail).collect::<Vec<_>>()
}

/// Barrier correctness under contention: every thread writes its slot for round r, waits,
/// checks all slots hold r, waits again. 8 threads, a short burst.
#[test]
fn barrier_orders_all_writes_8_threads() {
    let n = 8;
    let rounds = 20_000u64;
    let b = Arc::new(Barrier::new(n));
    let slots: Arc<Vec<Padded<AtomicU64>>> =
        Arc::new((0..n).map(|_| Padded(AtomicU64::new(u64::MAX))).collect());
    let errors = Arc::new(AtomicUsize::new(0));
    let hs: Vec<_> = (0..n)
        .map(|t| {
            let (b, slots, errors) = (b.clone(), slots.clone(), errors.clone());
            std::thread::spawn(move || {
                let mut sense = 0;
                for r in 0..rounds {
                    slots[t].store(r, Relaxed); // Relaxed on purpose: the barrier must order it
                    b.wait(&mut sense);
                    for s in slots.iter() {
                        if s.load(Relaxed) != r {
                            errors.fetch_add(1, Relaxed);
                        }
                    }
                    b.wait(&mut sense);
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
    assert_eq!(errors.load(Relaxed), 0);
    assert_eq!(b.episodes(), 2 * rounds);
}

#[test]
fn barrier_single_thread_counts() {
    let b = Barrier::new(1);
    let mut s = 0;
    for _ in 0..5 {
        b.wait(&mut s);
    }
    assert_eq!(b.episodes(), 5);
}

#[test]
fn barrier_for_cpus_groups_strided_l2_clusters() {
    let root = std::env::temp_dir().join(format!("oxe-sched-barrier-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    for id in 0..12 {
        let dir = root.join(format!("cpu{id}/cache/index2"));
        std::fs::create_dir_all(&dir).unwrap();
        let first = (id / 4) * 4;
        std::fs::write(
            dir.join("shared_cpu_list"),
            format!("{first}-{}", first + 3),
        )
        .unwrap();
    }
    // Cluster-strided 11-core quiet order on a 3x4 SoC: [4,8,1,5,9,2,6,10,3,7,11]
    let cpus = [4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11];
    let b = Barrier::new_for_cpus_from(&root, &cpus);
    let _ = std::fs::remove_dir_all(&root);
    assert_eq!(b.cluster_quorum, 3);
    // Cluster 0 (CPUs 4,5,6,7) -> tids 0,3,6,9 (size 4)
    // Cluster 1 (CPUs 8,9,10,11) -> tids 1,4,7,10 (size 4)
    // Cluster 2 (CPUs 1,2,3) -> tids 2,5,8 (size 3)
    for (tid, &cpu) in cpus.iter().enumerate() {
        let (idx, sz) = b.cluster_map[tid];
        let expected_idx = match cpu / 4 {
            1 => 0,
            2 => 1,
            0 => 2,
            _ => unreachable!(),
        };
        let expected_sz = if expected_idx == 2 { 3 } else { 4 };
        assert_eq!(
            (idx, sz),
            (expected_idx, expected_sz),
            "tid={tid} cpu={cpu}"
        );
    }
}

/// The pool runs every job on every worker exactly once, barriers inside jobs order
/// writes, and the join barrier is counted once per run.
#[test]
fn pool_runs_jobs_and_counts_barriers() {
    let n = 8;
    let pool = Pool::new(&test_cpus(n), Duration::from_micros(200)).unwrap();
    let data: Vec<Padded<AtomicU64>> = (0..n).map(|_| Padded(AtomicU64::new(0))).collect();
    let bad = AtomicUsize::new(0);
    let runs = 200u64;
    let before = pool.barrier_episodes();
    for r in 1..=runs {
        pool.run(|ctx| {
            data[ctx.tid].store(r, Relaxed);
            ctx.barrier();
            let sum: u64 = data.iter().map(|d| d.load(Relaxed)).sum();
            if sum != r * n as u64 {
                bad.fetch_add(1, Relaxed);
            }
            ctx.barrier();
        });
    }
    assert_eq!(bad.load(Relaxed), 0);
    assert_eq!(pool.barrier_episodes() - before, runs * 3);
    // idle long enough for the workers to fall asleep on the futex, then wake them
    std::thread::sleep(Duration::from_millis(5));
    let count = AtomicUsize::new(0);
    pool.run(|_| {
        count.fetch_add(1, Relaxed);
    });
    assert_eq!(count.load(Relaxed), n);
}

/// Affinity: each worker's /proc status shows exactly its assigned CPU.
#[test]
#[cfg(target_os = "linux")]
fn workers_are_pinned() {
    let cpus = test_cpus(2.min(std::thread::available_parallelism().unwrap().get()));
    let cpus: Vec<usize> = if cpus.len() == 2 && cpus[0] == cpus[1] {
        vec![0]
    } else {
        cpus
    };
    let pool = Pool::new(&cpus, Duration::from_micros(50)).unwrap();
    for (i, tid) in pool.thread_ids().iter().enumerate() {
        let status = std::fs::read_to_string(format!("/proc/self/task/{tid}/status")).unwrap();
        let line = status
            .lines()
            .find(|l| l.starts_with("Cpus_allowed_list:"))
            .unwrap();
        assert_eq!(
            line.split_whitespace().nth(1).unwrap(),
            cpus[i].to_string(),
            "worker {i}"
        );
    }
}

#[test]
fn cpu_list_parsing() {
    assert_eq!(parse_cpu_list("0-3").unwrap(), vec![0, 1, 2, 3]);
    assert_eq!(parse_cpu_list("0,1,4,5").unwrap(), vec![0, 1, 4, 5]);
    assert_eq!(parse_cpu_list("0-1,8-9").unwrap(), vec![0, 1, 8, 9]);
    assert!(parse_cpu_list("3-1").is_err());
    assert!(parse_cpu_list("1,1").is_err());
    assert!(parse_cpu_list("").is_err());
}

#[test]
fn cpu_dma_latency_guard_writes_and_silently_noops() {
    let dir = std::env::temp_dir().join(format!("oxe-qos-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("cpu_dma_latency");
    std::fs::File::create(&p).unwrap();
    {
        let g = CpuDmaLatencyGuard::acquire_path(&p, CpuDmaLatencyGuard::DEFAULT_US);
        assert!(g.is_active());
        let bytes = std::fs::read(&p).unwrap();
        assert_eq!(bytes, 10i32.to_le_bytes());
    }
    // Missing / unwritable path silently no-ops without failing.
    let missing = CpuDmaLatencyGuard::acquire_path(&dir.join("does-not-exist"), 10);
    assert!(!missing.is_active());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lpt_balances_moe_units() {
    // 8 routed experts x 2 halves (Q3_K-sized) + shared x 2 (Q6_K-sized), 8 threads
    let mut costs = vec![675_840u64; 16];
    costs.extend([1_290_240, 1_290_240]);
    let mut out = [0u8; 64];
    let mut loads = [0u64; 8];
    lpt_assign(&costs, 8, &mut out, &mut loads);
    let max = *loads.iter().max().unwrap();
    let min = *loads.iter().min().unwrap();
    assert_eq!(loads.iter().sum::<u64>(), costs.iter().sum::<u64>());
    // the two big units go to different threads first
    assert_ne!(out[16], out[17]);
    assert!(max <= 2 * 1_290_240, "max load {max}");
    assert!(min > 0);
}

#[test]
fn detached_pool_runs_jobs_from_any_thread() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let cpus = test_cpus(3);
    let pool = std::sync::Arc::new(DetachedPool::new(&cpus, Duration::from_micros(50)).unwrap());
    let hits = std::sync::Arc::new(AtomicUsize::new(0));
    let mut hs = Vec::new();
    for _ in 0..4 {
        let (p, h) = (pool.clone(), hits.clone());
        hs.push(std::thread::spawn(move || {
            for _ in 0..25 {
                let seen = AtomicUsize::new(0);
                p.run_job(&|c: &mut Ctx| {
                    seen.fetch_add(1, Ordering::SeqCst);
                    c.barrier();
                    assert_eq!(seen.load(Ordering::SeqCst), c.nthreads);
                });
                assert_eq!(seen.load(Ordering::SeqCst), 3);
                h.fetch_add(1, Ordering::SeqCst);
            }
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
    assert_eq!(hits.load(Ordering::SeqCst), 100);
    // 2 barriers per job (one inside + the join)
    assert_eq!(pool.barrier_episodes(), 200);
}

// ---------------------------------------------------------------- REVIEW-v0.1.1 S6 / F15

/// Two threads with `&Pool` call `run` at the same time. Before the busy flag both wrote the
/// job pointer and `senses[0]` (undefined behaviour, typically a hang). Now the second call
/// panics before touching anything and the first one completes normally.
#[test]
fn concurrent_run_is_refused() {
    let pool = Arc::new(Pool::new(&test_cpus(3), Duration::from_millis(1)).unwrap());
    let inside = Arc::new(AtomicBool::new(false));
    let release = Arc::new(AtomicBool::new(false));
    let first = {
        let (pool, inside, release) = (pool.clone(), inside.clone(), release.clone());
        std::thread::spawn(move || {
            pool.run(|c| {
                if c.tid == 0 {
                    inside.store(true, SeqCst);
                    let t0 = Instant::now();
                    while !release.load(SeqCst) && t0.elapsed() < Duration::from_secs(10) {
                        spin_loop();
                    }
                }
            })
        })
    };
    while !inside.load(SeqCst) {
        spin_loop();
    }
    let (tx, rx) = std::sync::mpsc::channel();
    {
        let pool = pool.clone();
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pool.run(|_| {})));
            let _ = tx.send(r.is_err());
        });
    }
    let refused = rx.recv_timeout(Duration::from_secs(5));
    release.store(true, SeqCst);
    assert_eq!(
        refused,
        Ok(true),
        "a second concurrent run must panic up front"
    );
    first.join().unwrap();
    // the pool is still usable
    let n = AtomicUsize::new(0);
    pool.run(|_| {
        n.fetch_add(1, SeqCst);
    });
    assert_eq!(n.load(SeqCst), 3);
}

/// Child-process half of the abort tests: `OXE_SCHED_PANIC_CHILD=caller|worker` runs a job that
/// panics on that thread. The parent expects SIGABRT, not an unwind (F15: the caller's unwind
/// freed the closure under the workers) or a hang (a dead worker left the barrier one short).
#[test]
fn panic_child() {
    let Ok(who) = std::env::var("OXE_SCHED_PANIC_CHILD") else {
        return;
    };
    // This child aborts on purpose: keep the SIGABRT but never write a core dump
    // (a dump per CI run shows up as a "process crashed" notification on dev machines).
    let no_core = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    unsafe { libc::setrlimit(libc::RLIMIT_CORE, &no_core) };
    let pool = Pool::new(&test_cpus(3), Duration::from_millis(1)).unwrap();
    let victim = if who == "caller" { 0 } else { 1 };
    pool.run(|c| {
        if c.tid == victim {
            panic!("synthetic job failure on tid {victim}");
        }
        std::thread::sleep(Duration::from_millis(20));
    });
    // only reached if the panic did not abort: exit differently from SIGABRT
    std::process::exit(3);
}

fn run_panic_child(who: &str) -> std::process::ExitStatus {
    use std::os::unix::process::ExitStatusExt;
    let exe = std::env::current_exe().unwrap();
    let mut child = std::process::Command::new(exe)
        .args([
            "--exact",
            "tests::panic_child",
            "--nocapture",
            "--test-threads",
            "1",
        ])
        .env("OXE_SCHED_PANIC_CHILD", who)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let t0 = Instant::now();
    loop {
        if let Some(s) = child.try_wait().unwrap() {
            return s;
        }
        if t0.elapsed() > Duration::from_secs(20) {
            let _ = child.kill();
            let s = child.wait().unwrap();
            panic!("child ({who} panic) hung: {s:?} (signal {:?})", s.signal());
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn caller_job_panic_aborts() {
    use std::os::unix::process::ExitStatusExt;
    let s = run_panic_child("caller");
    assert_eq!(
        s.signal(),
        Some(libc::SIGABRT),
        "caller-side job panic must abort, got {s:?}"
    );
}

#[test]
fn worker_job_panic_aborts() {
    use std::os::unix::process::ExitStatusExt;
    let s = run_panic_child("worker");
    assert_eq!(
        s.signal(),
        Some(libc::SIGABRT),
        "worker-side job panic must abort, got {s:?}"
    );
}

/// Dropping a pool gives the creating thread its CPU mask back, so threads it spawns later are
/// not all stuck on `cpus[0]` (the oxi VAE ran its 12 threads on one core after the fast DiT).
#[test]
#[cfg(target_os = "linux")]
fn drop_restores_caller_affinity() {
    std::thread::spawn(|| {
        let before = thread_affinity(0).unwrap();
        let n_before = unsafe { libc::CPU_COUNT(&before) } as usize;
        let cpus = test_cpus(2.min(n_before.max(1)));
        let pool = Pool::new(&cpus, Duration::from_micros(50)).unwrap();
        assert_eq!(allowed_cpus(), 1, "Pool::new pins the caller");
        // a thread spawned now inherits the single-CPU mask (the bug)
        let inherited = std::thread::spawn(allowed_cpus).join().unwrap();
        assert_eq!(inherited, 1);
        drop(pool);
        let after = thread_affinity(0).unwrap();
        assert!(
            unsafe { libc::CPU_EQUAL(&before, &after) },
            "mask restored on drop"
        );
        let spawned = std::thread::spawn(allowed_cpus).join().unwrap();
        assert_eq!(spawned, n_before);
    })
    .join()
    .unwrap();
}

#[test]
fn clamp_keeps_order_and_reports_the_missing_cpus() {
    let (kept, dropped) = clamp_to_set(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], |c| c < 8);
    assert_eq!(kept, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(dropped, vec![8, 9, 10, 11]);
    let (kept, dropped) = clamp_to_set(&[3, 1], |_| true);
    assert_eq!((kept, dropped), (vec![3, 1], vec![]));
    assert!(clamp_to_set(&[9], |c| c < 8).0.is_empty());
}

#[test]
fn clamp_to_allowed_keeps_cpu_zero_and_drops_an_impossible_cpu() {
    let (kept, dropped) = clamp_to_allowed(&[0, 100_000]);
    assert!(dropped.contains(&100_000));
    assert!(!kept.contains(&100_000));
}

#[test]
fn detached_pool_lock_free_stress_10000_jobs_mixed_spin_sleep() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let cpus = test_cpus(3);

    // 1. 10,000 rapid hot-spinning jobs across 4 concurrent submitter threads.
    let pool = Arc::new(DetachedPool::new(&cpus, Duration::from_millis(5)).unwrap());
    let total_workers = Arc::new(AtomicUsize::new(0));
    let t0 = Instant::now();
    let mut hs = Vec::new();
    for _ in 0..4 {
        let (p, tw) = (pool.clone(), total_workers.clone());
        hs.push(std::thread::spawn(move || {
            for _ in 0..2_500 {
                let seen = AtomicUsize::new(0);
                p.run_job(&|c: &mut Ctx| {
                    seen.fetch_add(1, Ordering::Relaxed);
                    c.barrier();
                });
                assert_eq!(seen.load(Ordering::Relaxed), 3);
                tw.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
    let hot_dt = t0.elapsed();
    assert_eq!(total_workers.load(Ordering::Relaxed), 10_000);
    assert_eq!(pool.barrier_episodes(), 20_000);
    eprintln!(
        "DetachedPool 10,000 hot-spin jobs: {hot_dt:?} ({:.2} us/job)",
        hot_dt.as_secs_f64() * 1e6 / 10_000.0
    );
    drop(pool);

    // 2. Mixed spin/sleep transitions (idle_spin = 0 and 2us): force both leader-side and
    //    submitter-side condvar sleeps and verify immediate wakeups (no lost wakeups or 50ms stalls).
    for spin in [Duration::ZERO, Duration::from_micros(2)] {
        let pool = Arc::new(DetachedPool::new(&cpus, spin).unwrap());
        let t1 = Instant::now();
        for i in 0..500u32 {
            // Periodically pause so the leader transitions from spin -> sleep on cv.
            if i % 25 == 0 {
                std::thread::sleep(Duration::from_micros(150));
            }
            let seen = AtomicUsize::new(0);
            let slow_job = i % 37 == 0;
            pool.run_job(&|c: &mut Ctx| {
                // Periodically pause inside a job so the submitter transitions from spin -> sleep.
                if slow_job && c.tid == 0 {
                    std::thread::sleep(Duration::from_micros(150));
                }
                seen.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(seen.load(Ordering::Relaxed), 3);
        }
        let dt = t1.elapsed();
        assert_eq!(pool.barrier_episodes(), 500);
        // If even a few wakeups were lost, 50ms condvar timeouts would push this well past 2s.
        assert!(
            dt < Duration::from_secs(2),
            "possible lost wakeup / 50ms stall with spin={spin:?}: took {dt:?}"
        );
        eprintln!("DetachedPool 500 mixed spin/sleep jobs (spin={spin:?}): {dt:?}");
    }
}

#[test]
fn apple_implementer_only() {
    let apple = "CPU implementer\t: 0x61\n";
    assert!(apple_cpuinfo(&apple.repeat(2)));
    assert!(!apple_cpuinfo("CPU part : 0x61"));
    assert!(!apple_cpuinfo("CPU implementer : 0x610"));
    assert!(!apple_cpuinfo(&format!("{apple}CPU implementer : 0x51")));
}

#[test]
fn workers_delayed_until_after_first_publish() {
    let pool = Pool::start(&test_cpus(3), Duration::ZERO, |sh| {
        while sh.epoch.load(Acquire) == 0 && !sh.shutdown.load(Acquire) {
            std::thread::yield_now();
        }
    })
    .unwrap();
    let mask = AtomicUsize::new(0);
    pool.run(|ctx| {
        mask.fetch_or(1 << ctx.tid, Relaxed);
    });
    assert_eq!(mask.load(Relaxed), 7);
}

#[test]
fn oversubscribed_dispatch_and_join() {
    let (tx, rx) = std::sync::mpsc::channel();
    let handle = std::thread::spawn(move || {
        let cpu = online_allowed_cpus()[0];
        // Two participants pinned to the same logical CPU on Linux.
        let pool = DetachedPool::new(&[cpu, cpu], Duration::ZERO).unwrap();
        let calls = AtomicUsize::new(0);
        for round in 0..64 {
            pool.run_job(&|ctx| {
                if ctx.tid == round % 2 {
                    // Force registration on every round, even on fast hosts.
                    while ctx.barrier.sense.load(Acquire) & PARKED == 0 {
                        std::thread::yield_now();
                    }
                }
                calls.fetch_add(1, Relaxed);
                ctx.barrier();
            });
        }
        let episodes = pool.barrier_episodes();
        drop(pool);
        tx.send((calls.load(Relaxed), episodes)).unwrap();
    });
    assert_eq!(
        rx.recv_timeout(Duration::from_secs(10)).unwrap(),
        (128, 128)
    );
    handle.join().unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn delayed_participant_causes_barrier_to_park_and_wake() {
    let barrier = Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| barrier.wait(&mut 0));
        let deadline = Instant::now() + Duration::from_secs(2);
        while barrier.sense.load(Acquire) & PARKED == 0 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        let parked = barrier.sense.load(Acquire) & PARKED != 0;
        // Release the waiter even if registration timed out.
        barrier.wait(&mut 0);
        assert!(parked);
    });
    assert_eq!(barrier.episodes(), 1);
    assert_eq!(barrier.sense.load(Acquire) & PARKED, 0);
}

#[cfg(target_os = "linux")]
#[test]
fn dispatch_and_barrier_with_competing_worker() {
    let cpus = online_allowed_cpus();
    if cpus.len() < 2 {
        return;
    }
    let pool = Pool::new(&cpus[..2], Duration::from_micros(100)).unwrap();
    let stop = AtomicBool::new(false);
    let ready = std::sync::Barrier::new(2);
    let visits = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let pinned = pin_current_thread(cpus[1]);
            ready.wait();
            pinned.unwrap();
            let deadline = Instant::now() + Duration::from_secs(2);
            while !stop.load(Relaxed) && Instant::now() < deadline {
                spin_loop();
            }
        });
        ready.wait();
        for i in 0..800 {
            if i % 100 == 0 {
                std::thread::sleep(Duration::from_millis(1));
            }
            pool.run(|ctx| {
                visits.fetch_add(1, Relaxed);
                ctx.barrier();
            });
        }
        stop.store(true, Relaxed);
    });
    assert_eq!(visits.load(Relaxed), 1600);
    assert_eq!(pool.barrier_episodes(), 1600);
}

#[test]
fn short_phase_and_normal_waits_share_the_same_sense() {
    let pool = Pool::new(&test_cpus(4), Duration::from_micros(100)).unwrap();
    let slots = [const { AtomicUsize::new(0) }; 4];
    let errors = AtomicUsize::new(0);
    for active in [4, 2, 4] {
        pool.run_active(active, |ctx| {
            for round in 1..=256 {
                slots[ctx.tid].store(round, Relaxed);
                ctx.short_phase_barrier();
                for slot in &slots[..active] {
                    if slot.load(Relaxed) != round {
                        errors.fetch_add(1, Relaxed);
                    }
                }
                ctx.barrier();
            }
        });
    }
    for short_phases in [true, false] {
        pool.run(|ctx| {
            if short_phases {
                ctx.use_short_phase_barriers();
            }
            assert_eq!(ctx.short_phases, short_phases);
            for round in 1..=256 {
                slots[ctx.tid].store(round, Relaxed);
                ctx.barrier();
                for slot in &slots {
                    if slot.load(Relaxed) != round {
                        errors.fetch_add(1, Relaxed);
                    }
                }
                ctx.barrier();
            }
        });
    }
    assert_eq!(errors.load(Relaxed), 0);
}

#[test]
fn cluster_quorums_follow_active_prefix() {
    let pool = Pool::new(&test_cpus(12), Duration::ZERO).unwrap();
    let slots: [AtomicUsize; 12] = Default::default();
    let errors = AtomicUsize::new(0);
    for (job, active) in [12, 6, 9, 4, 8, 11, 7, 10, 1, 12].into_iter().enumerate() {
        pool.run_active(active, |ctx| {
            for round in 1..=32 {
                let value = job * 32 + round;
                slots[ctx.tid].store(value, Relaxed);
                ctx.barrier();
                if slots[..active].iter().any(|x| x.load(Relaxed) != value) {
                    errors.fetch_add(1, Relaxed);
                }
                ctx.short_phase_barrier();
            }
        });
    }
    assert_eq!(errors.load(Relaxed), 0);
    // Ten team joins and two full-team jobs with 64 phases each.
    assert_eq!(pool.barrier_episodes(), 138);
}

#[test]
fn partial_teams_reuse_odd_phase_sense() {
    let pool = Pool::new(&test_cpus(12), Duration::ZERO).unwrap();
    let slots: [AtomicUsize; 12] = Default::default();
    let errors = AtomicUsize::new(0);
    for round in 1..=128 {
        for active in [10, 11] {
            pool.run_active(active, |ctx| {
                let value = round * 12 + active;
                slots[ctx.tid].store(value, Relaxed);
                ctx.barrier();
                if slots[..active].iter().any(|x| x.load(Relaxed) != value) {
                    errors.fetch_add(1, Relaxed);
                }
            });
        }
    }
    assert_eq!(errors.load(Relaxed), 0);
    for active in [10, 11] {
        assert_eq!(pool.shared.prefixes[active - 1].episodes(), 128);
    }
}

#[test]
fn cached_active_barriers_resume_after_odd_rounds() {
    let pool = Pool::new(&test_cpus(8), Duration::ZERO).unwrap();
    let slots: [AtomicUsize; 8] = Default::default();
    for (job, width) in [6, 7, 6, 7, 6, 7].into_iter().enumerate() {
        pool.run_active(width, |ctx| {
            slots[ctx.tid].store(job + 1, Relaxed);
            ctx.barrier();
            for slot in &slots[..width] {
                assert_eq!(slot.load(Relaxed), job + 1);
            }
        });
    }
}

#[test]
fn rpc_uses_spare_within_affinity() {
    assert_eq!(
        crate::rpc_cpu(&[0, 1, 2, 3, 4, 5, 6, 7], &[0, 1, 2, 3, 4, 5]),
        Some(6)
    );
    // The calibrated Snapdragon X Plus keeps the first spare even when
    // the synthetic mask is wider than the machine. Other wide hosts
    // prefer a quiet spare over IRQ-bearing CPU 0.
    assert_eq!(
        crate::rpc_cpu(
            &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            &[11, 1, 5, 9, 2, 6, 10, 3]
        ),
        Some(if crate::calibrated_x_plus() { 0 } else { 4 })
    );
    // Fall back to CPU 0 when it is the only spare core outside compute.
    assert_eq!(
        crate::rpc_cpu(&[0, 1, 2, 3, 4, 5, 6, 7], &[4, 1, 5, 2, 6, 3, 7]),
        Some(0)
    );
    assert_eq!(crate::rpc_cpu(&[4, 5, 6, 7], &[4, 5, 6]), Some(7));
    assert_eq!(crate::rpc_cpu(&[4, 5], &[4, 5]), Some(4));
    assert_eq!(crate::rpc_cpu(&[], &[]), None);
}
