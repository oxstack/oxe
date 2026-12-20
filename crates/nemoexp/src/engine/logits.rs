//! Ordered vocabulary scans shared by the CPU decoding paths.

/// First maximum, matching a left-to-right strict comparison from index zero.
/// Empty rows return zero, as in the graph and MTP callers.
pub(super) fn winner(row: &[f32]) -> u32 {
    let Some(&first) = row.first() else { return 0 };
    let mut high = first;
    let mut best = 0;
    let (chunks, tail) = row.as_chunks::<16>();
    for (block, chunk) in chunks.iter().enumerate() {
        // Non-short-circuit comparisons let LLVM vectorize the common case.
        // Replay only record-breaking blocks in token order to resolve ties.
        if chunk.iter().fold(false, |any, &x| any | (x > high)) {
            for (i, &x) in chunk.iter().enumerate() {
                if x > high {
                    high = x;
                    best = block * 16 + i;
                }
            }
        }
    }
    for (i, &x) in tail.iter().enumerate() {
        if x > high {
            high = x;
            best = chunks.len() * 16 + i;
        }
    }
    best as u32
}

// Check every lane before any vocabulary masking. Within a block use
// bitwise AND so the compiler can test independent lanes in parallel.
pub(super) fn finite_logits(row: &[f32]) -> bool {
    let (chunks, tail) = row.as_chunks::<16>();
    chunks
        .iter()
        .all(|chunk| chunk.iter().fold(true, |ok, x| ok & x.is_finite()))
        && tail.iter().all(|x| x.is_finite())
}

#[test]
fn finite_logits_checks_every_lane_and_tail() {
    for n in 0..=49 {
        let mut row = vec![f32::MAX; n];
        assert!(finite_logits(&row));
        for i in 0..n {
            for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                row[i] = x;
                assert!(!finite_logits(&row));
            }
            row[i] = f32::MIN;
        }
    }
}

pub(super) fn draft_winner(row: &[f32]) -> (u32, f32) {
    let best = winner(row);
    (
        best,
        row.iter().map(|x| (*x - row[best as usize]).exp()).sum(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar(row: &[f32]) -> usize {
        let mut best = 0;
        for i in 1..row.len() {
            if row[i] > row[best] {
                best = i;
            }
        }
        best
    }

    #[test]
    fn first_max_across_blocks_and_tails() {
        assert_eq!(winner(&[]), 0);
        for n in 1..=65 {
            for i in 0..n {
                let mut row = vec![f32::NEG_INFINITY; n];
                row[i] = -0.;
                row[n - 1] = 0.;
                assert_eq!(winner(&row) as usize, i);
                for x in [f32::NAN, f32::INFINITY, -1., f32::from_bits(1)] {
                    row[n - i - 1] = x;
                    assert_eq!(winner(&row) as usize, scalar(&row));
                }
            }
        }
    }
}
