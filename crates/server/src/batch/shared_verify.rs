//! Assign spare physical lanes without reordering owners. Every chain
//! retains its own anchor. Only draft capacity is transferable.
use super::*;

pub(super) fn distribute(demand: &[usize], lanes: usize) -> [usize; MAX_BATCH_SLOTS] {
    let mut grants = [0; MAX_BATCH_SLOTS];
    let mut left = lanes.saturating_sub(demand.len());
    while left != 0 {
        let before = left;
        for (grant, &want) in grants.iter_mut().zip(demand) {
            if *grant < want {
                *grant += 1;
                left -= 1;
                if left == 0 {
                    break;
                }
            }
        }
        if before == left {
            break;
        }
    }
    grants
}

pub(super) fn plan(
    active: &[ActiveSlot],
    engine: &OxeEngine,
    lanes: usize,
    ctx: usize,
) -> [usize; MAX_BATCH_SLOTS] {
    let mut demand = [0; MAX_BATCH_SLOTS];
    let limit = engine.core_engine().chain_capacity().saturating_sub(1);
    for (dst, slot) in demand.iter_mut().zip(active) {
        if slot.greedy_spec_ok() && !slot.gp.cancelled() {
            *dst = limit
                .min(slot.gp.spec_depth.unwrap_or(limit))
                .min(ctx.saturating_sub(slot.kv_pos(engine) + 1))
                .min(
                    usize::try_from(slot.gp.n_predict)
                        .unwrap_or(usize::MAX)
                        .saturating_sub(slot.n_decoded + 1),
                );
        }
    }
    distribute(&demand[..active.len()], lanes)
}

#[test]
fn heterogeneous_tile() {
    assert_eq!(&distribute(&[4, 2, 1, 5], 16)[..4], &[4, 2, 1, 5]);
    for lanes in 4..=32 {
        let grants = distribute(&[31, 0, 1, 31], lanes);
        assert_eq!(grants.iter().sum::<usize>() + 4, lanes);
        assert_eq!(grants[1], 0);
        assert!(grants[0].abs_diff(grants[3]) <= 1);
    }
}

/// Synthetic CPU workload isolating the cost of decoding shared weights.
/// Both paths use the same FITQ reference decoder and ordered integer dots.
/// Timings are diagnostic only and exclude prompts and session management.
#[test]
fn shared_verify_projection_benchmark() {
    use fitq::{code::CodeId, reference};
    use std::hint::black_box;
    let grants = distribute(&[4, 2, 1, 5], 16);
    let mut owners = Vec::new();
    for (i, grant) in grants[..4].iter().enumerate() {
        owners.extend(std::iter::repeat_n(i, grant + 1));
    }
    let mut seed = 73u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let inputs: [[i8; 256]; 16] = std::array::from_fn(|_| std::array::from_fn(|_| next() as i8));
    let weights: Vec<[u8; 64]> = (0..3 * 128)
        .map(|_| std::array::from_fn(|_| next()))
        .collect();
    let run = |shared: bool| {
        let mut logits = [[0i32; 128]; 16];
        for pass in 0..if shared { 1 } else { 4 } {
            for (group, matrix) in weights.as_chunks::<128>().0.iter().enumerate() {
                // One dense projection and two routed expert groups.
                let rows: Vec<_> = (0..16)
                    .filter(|&i| {
                        (shared || owners[i] == pass) && (group == 0 || i % 2 + 1 == group)
                    })
                    .collect();
                if rows.is_empty() {
                    continue;
                }
                for (col, tile) in matrix.iter().enumerate() {
                    let w = reference::decode(CodeId::Fq2, black_box(tile), 256).unwrap();
                    for &r in &rows {
                        logits[r][col] += inputs[r]
                            .iter()
                            .zip(&w)
                            .map(|(&x, &y)| i32::from(x) * (2 * i32::from(y) - 45))
                            .sum::<i32>();
                    }
                }
            }
        }
        logits
    };
    assert_eq!(run(false), run(true));
    let mut times = [Vec::new(), Vec::new()];
    for i in 0..7 {
        for shared in [i % 2 == 0, i % 2 != 0] {
            let start = Instant::now();
            black_box(run(shared));
            times[usize::from(shared)].push(start.elapsed().as_secs_f64());
        }
    }
    let [serial, packed] = times.map(|mut t| {
        t.sort_by(f64::total_cmp);
        t[3]
    });
    eprintln!(
        "FITQ reference rows/s serial={:.1} packed={:.1} speedup={:.3}",
        16. / serial,
        16. / packed,
        serial / packed
    );
}
