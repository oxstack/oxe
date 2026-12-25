//! The decode coordinator owns worker zero. Creating and dropping the team
//! on that thread keeps sched's affinity changes off the calling thread.
use rayon::prelude::*;
use std::cell::{OnceCell, UnsafeCell};

#[repr(align(128))]
struct Slot<T>(UnsafeCell<Option<T>>);

// SAFETY: `Slot` is private to `run`, initialized before `pool.run` publishes the
// epoch with SeqCst, indexed strictly by unique `ctx.tid` once per `pool.run`,
// and dropped only after the `pool.run` join barrier completes.
unsafe impl<T: Send> Sync for Slot<T> {}

thread_local! {
    static ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TEAM: OnceCell<sched::Pool> = const { OnceCell::new() };
}

// Worker zero also owns TEAM. Nested work on every participant must run
// inline, without republishing a job or entering Rayon's global pool.
pub(crate) fn inline<R>(f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.set(self.0);
        }
    }
    let _reset = Reset(ACTIVE.replace(true));
    f()
}

pub fn join<A: Send, B: Send>(
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
    if ACTIVE.get() || TEAM.with(|t| t.get().is_some()) {
        (a(), b())
    } else {
        rayon::join(a, b)
    }
}

#[cfg(all(test, target_os = "linux"))]
pub fn has_team() -> bool {
    TEAM.with(|slot| slot.get().is_some())
}

pub fn start(cpus: &[usize]) -> crate::Result<()> {
    let team = sched::Pool::new(cpus, std::time::Duration::from_micros(50))
        .map_err(|e| format!("Nano spin pool: {e}"))?;
    TEAM.with(|slot| slot.set(team).map_err(|_| "duplicate Nano pool".into()))
}

// Partition before publication. Each worker takes its own unique slice once,
// including when the final tile is short. No raw pointers or heap task list.
fn split<T: Send, U: Send>(
    pool: &sched::Pool,
    a: &mut [T],
    b: &mut [U],
    widths: (usize, usize),
    f: impl Fn(usize, &mut [T], &mut [U]) + Sync,
) {
    if pool.nthreads() <= 8 {
        run::<8, _, _>(pool, a, b, widths, f);
    } else if pool.nthreads() <= 16 {
        run::<16, _, _>(pool, a, b, widths, f);
    } else {
        run::<64, _, _>(pool, a, b, widths, f);
    }
}

fn run<const N: usize, T: Send, U: Send>(
    pool: &sched::Pool,
    a: &mut [T],
    b: &mut [U],
    widths: (usize, usize),
    f: impl Fn(usize, &mut [T], &mut [U]) + Sync,
) {
    let (wa, wb) = widths;
    let count = a.len().div_ceil(wa);
    if count == 0 {
        return;
    }
    let n = pool.nthreads();
    let per = count.div_ceil(n);
    let mut left = a.chunks_mut(wa * per);
    let mut right = b.chunks_mut((wb * per).max(1));
    let parts: [_; N] = std::array::from_fn(|_| {
        Slot(UnsafeCell::new(
            left.next().map(|s| (s, right.next().unwrap_or_default())),
        ))
    });
    pool.run(|ctx| {
        inline(|| {
            // SAFETY: `sched::Pool::run` invokes each unique `tid` in `0..n`
            // (`n <= N`) once per run after the SeqCst epoch publish and joins
            // all workers at the barrier before `parts` is dropped.
            let taken = unsafe { (*parts[ctx.tid].0.get()).take() };
            if let Some((x, y)) = taken {
                let mut right = y.chunks_mut(wb.max(1));
                for (i, dst) in x.chunks_mut(wa).enumerate() {
                    f(ctx.tid * per + i, dst, right.next().unwrap_or_default());
                }
            }
        })
    });
}

pub fn chunks<T: Send>(
    data: &mut [T],
    width: usize,
    grain: usize,
    f: impl Fn(usize, &mut [T]) + Send + Sync,
) {
    // A single grain cannot split. Avoid publishing it to either pool.
    if ACTIVE.get() || data.len().div_ceil(width) <= grain {
        for (i, dst) in data.chunks_mut(width).enumerate() {
            f(i, dst);
        }
        return;
    }
    TEAM.with(|slot| match slot.get() {
        Some(pool) => split(pool, data, &mut [] as &mut [()], (width, 0), |i, x, _| {
            f(i, x)
        }),
        None => data
            .par_chunks_mut(width)
            .with_min_len(grain)
            .enumerate()
            .for_each(|(i, x)| f(i, x)),
    })
}

pub fn chunks_pair<T: Send, U: Send>(
    a: &mut [T],
    b: &mut [U],
    widths: (usize, usize),
    grain: usize,
    f: impl Fn(usize, &mut [T], &mut [U]) + Send + Sync,
) {
    let (wa, wb) = widths;
    if ACTIVE.get() || a.len().div_ceil(wa) <= grain {
        for (i, (x, y)) in a.chunks_mut(wa).zip(b.chunks_mut(wb)).enumerate() {
            f(i, x, y);
        }
        return;
    }
    TEAM.with(|slot| match slot.get() {
        Some(pool) => split(pool, a, b, widths, f),
        None => a
            .par_chunks_mut(wa)
            .zip(b.par_chunks_mut(wb))
            .with_min_len(grain)
            .enumerate()
            .for_each(|(i, (x, y))| f(i, x, y)),
    })
}

pub fn workers() -> usize {
    if ACTIVE.get() {
        return 1;
    }
    TEAM.with(|slot| {
        slot.get()
            .map_or_else(rayon::current_num_threads, sched::Pool::nthreads)
    })
}

pub fn broadcast(f: impl Fn(usize) + Sync) {
    if ACTIVE.get() {
        return f(0);
    }
    TEAM.with(|slot| match slot.get() {
        Some(pool) => pool.run(|ctx| inline(|| f(ctx.tid))),
        None => {
            rayon::broadcast(|ctx| f(ctx.index()));
        }
    })
}

pub fn normalize(rows: &mut crate::Batch, f: impl Fn(&mut [f32]) + Sync) {
    TEAM.with(|slot| {
        if let Some(pool) = slot.get().filter(|_| !ACTIVE.get() && rows.len() > 1) {
            split(pool, rows, &mut [] as &mut [()], (1, 0), |_, row, _| {
                f(&mut row[0])
            });
        } else if !ACTIVE.get() && rows.len() > 1 {
            use rayon::prelude::*;
            rows.par_iter_mut().for_each(|r| f(r));
        } else {
            for row in rows {
                f(row)
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_inline_restores_dispatch() {
        assert!(!ACTIVE.get());
        inline(|| {
            assert_eq!(inline(workers), 1);
            assert!(ACTIVE.get());
        });
        assert!(!ACTIVE.get());
    }

    #[test]
    fn slot_is_128_byte_aligned_and_dispatches_exact_ranges() {
        assert_eq!(std::mem::align_of::<Slot<(&mut [u32], &mut [u32])>>(), 128);
        assert!(std::mem::size_of::<Slot<(&mut [u32], &mut [u32])>>() >= 128);
        let mut cpus = sched::online_allowed_cpus();
        cpus.truncate(8);
        std::thread::spawn(move || {
            start(&cpus).unwrap();
            broadcast(|_| {
                assert_eq!(workers(), 1);
                let mut x = [0; 9];
                chunks(&mut x, 1, 1, |i, v| v[0] = i);
                assert_eq!(x, std::array::from_fn(|i| i));
                broadcast(|id| assert_eq!(id, 0));
            });
            for len in [0usize, 1, 2, 7, 8, 9, 17, 63, 64, 131] {
                let mut a = vec![0usize; len];
                chunks(&mut a, 3, 1, |i, dst| {
                    for (j, x) in dst.iter_mut().enumerate() {
                        *x = i * 100 + j + 1;
                    }
                });
                for (idx, &v) in a.iter().enumerate() {
                    assert_eq!(v, (idx / 3) * 100 + (idx % 3) + 1);
                }
                let mut b = vec![0usize; len];
                let mut c = vec![0usize; len];
                chunks_pair(&mut b, &mut c, (3, 3), 1, |i, x, y| {
                    for j in 0..x.len() {
                        x[j] = i * 10 + j + 1;
                        y[j] = i * 100 + j + 2;
                    }
                });
                for idx in 0..len {
                    assert_eq!(b[idx], (idx / 3) * 10 + (idx % 3) + 1);
                    assert_eq!(c[idx], (idx / 3) * 100 + (idx % 3) + 2);
                }
            }
            let mut rows: crate::Batch = (0..7).map(|i| vec![i as f32; 4]).collect();
            normalize(&mut rows, |r| r.iter_mut().for_each(|v| *v = *v * 2. + 1.));
            for (i, r) in rows.iter().enumerate() {
                assert!(r.iter().all(|&v| v == i as f32 * 2. + 1.));
            }
        })
        .join()
        .unwrap();
    }
}
