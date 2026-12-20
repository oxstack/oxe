//! The decode coordinator owns worker zero. Creating and dropping the team
//! on that thread keeps sched's affinity changes off the calling thread.
use rayon::prelude::*;
use std::{cell::OnceCell, sync::Mutex};

thread_local! {
    static TEAM: OnceCell<sched::Pool> = const { OnceCell::new() };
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
        Mutex::new(left.next().map(|s| (s, right.next().unwrap_or_default())))
    });
    pool.run(|ctx| {
        if let Some((x, y)) = parts[ctx.tid].lock().unwrap().take() {
            let mut right = y.chunks_mut(wb.max(1));
            for (i, dst) in x.chunks_mut(wa).enumerate() {
                f(ctx.tid * per + i, dst, right.next().unwrap_or_default());
            }
        }
    });
}

pub fn chunks<T: Send>(
    data: &mut [T],
    width: usize,
    grain: usize,
    f: impl Fn(usize, &mut [T]) + Send + Sync,
) {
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
    TEAM.with(|slot| {
        slot.get()
            .map_or_else(rayon::current_num_threads, sched::Pool::nthreads)
    })
}

pub fn broadcast(f: impl Fn(usize) + Sync) {
    TEAM.with(|slot| match slot.get() {
        Some(pool) => pool.run(|ctx| f(ctx.tid)),
        None => {
            rayon::broadcast(|ctx| f(ctx.index()));
        }
    })
}

pub fn normalize(rows: &mut crate::Batch, f: impl Fn(&mut [f32]) + Sync) {
    TEAM.with(|slot| {
        if let Some(pool) = slot.get().filter(|_| rows.len() > 1) {
            split(pool, rows, &mut [] as &mut [()], (1, 0), |_, row, _| {
                f(&mut row[0])
            });
        } else {
            for row in rows {
                f(row)
            }
        }
    })
}
