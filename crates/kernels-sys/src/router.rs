//! Strict sigmoid routing. Match oxe_sigmoid_f32's expf, including overflow.
//! Approximate vector exponentials can reorder even biased top-k ties.
pub fn sigmoid_in_place(values: &mut [f32]) {
    #[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
    let values = {
        use std::arch::aarch64::*;
        let (groups, tail) = values.as_chunks_mut::<4>();
        for group in groups {
            let e = group.map(|x| (-x).exp());
            // SAFETY: NEON is baseline AArch64. Both arrays have four lanes.
            unsafe {
                let one = vdupq_n_f32(1.);
                vst1q_f32(
                    group.as_mut_ptr(),
                    vdivq_f32(one, vaddq_f32(one, vld1q_f32(e.as_ptr()))),
                );
            }
        }
        tail
    };
    for x in values {
        *x = 1. / (1. + (-*x).exp());
    }
}

/// Expert-major probabilities. Insert only winners, scanning ascending IDs
/// so an equal score always stays behind an earlier expert.
pub fn biased_top10(p: &[f32], bias: &[f32], width: usize, lane: usize) -> Option<[usize; 10]> {
    if lane >= width || bias.len() < 10 || bias.len().checked_mul(width) != Some(p.len()) {
        return None;
    }
    let mut scores = [f32::NEG_INFINITY; 10];
    let mut ids = [0; 10];
    for (id, (&b, row)) in bias.iter().zip(p.chunks_exact(width)).enumerate() {
        let s = row[lane] + b;
        if !s.is_finite() {
            return None;
        }
        if s.total_cmp(&scores[9]).is_le() {
            continue;
        }
        let mut j = 9;
        while j > 0 && s.total_cmp(&scores[j - 1]).is_gt() {
            scores[j] = scores[j - 1];
            ids[j] = ids[j - 1];
            j -= 1;
        }
        scores[j] = s;
        ids[j] = id;
    }
    Some(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parity() {
        let mut seed = 19u32;
        for width in [1, 2, 7, 16] {
            for mode in 0..32 {
                let mut input: Vec<_> = (0..512 * width)
                    .map(|i| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        match mode {
                            0 => 0.,
                            1 => [f32::NEG_INFINITY, f32::INFINITY, -0., 0.][i % 4],
                            2 => f32::NAN,
                            3 => f32::from_bits(seed),
                            _ => seed as i32 as f32 * 1e-8,
                        }
                    })
                    .collect();
                let bias: Vec<_> = (0..512)
                    .map(|i| {
                        if mode < 4 {
                            0.
                        } else {
                            (i % 13) as f32 * 0.012
                        }
                    })
                    .collect();
                let expected: Vec<_> = input.iter().map(|x| 1. / (1. + (-x).exp())).collect();
                sigmoid_in_place(&mut input);
                assert!(input
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                for lane in 0..width {
                    let score = |i: usize| expected[i * width + lane] + bias[i];
                    let mut ids: Vec<_> = (0..512).collect();
                    let got = biased_top10(&input, &bias, width, lane);
                    if ids.iter().any(|&i| !score(i).is_finite()) {
                        assert!(got.is_none());
                        continue;
                    }
                    ids.sort_unstable_by(|&i, &j| score(j).total_cmp(&score(i)).then(i.cmp(&j)));
                    assert_eq!(got.unwrap(), ids[..10]);
                }
            }
        }
    }

    #[test]
    #[ignore = "manual CPU timing, run with --ignored --nocapture"]
    fn bench_sigmoid_top10() {
        use std::hint::black_box;

        let mut seed = 1723u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f32 * 2e-9
        };
        let bias: Vec<_> = (0..512).map(|_| rnd() * 0.03).collect();
        for width in [1, 4, 8, 16] {
            let input: Vec<_> = (0..512 * width).map(|_| rnd()).collect();
            let mut p = input.clone();
            let mut rank = Vec::<usize>::with_capacity(512);
            for new in [false, true, true, false] {
                let start = std::time::Instant::now();
                for _ in 0..20000 / width {
                    p.copy_from_slice(black_box(&input));
                    if new {
                        sigmoid_in_place(&mut p);
                    } else {
                        for x in &mut p {
                            *x = 1. / (1. + (-*x).exp());
                        }
                    }
                    for lane in 0..width {
                        rank.clear();
                        if new {
                            rank.extend(biased_top10(&p, &bias, width, lane).unwrap());
                        } else {
                            let score = |i: usize| p[i * width + lane] + bias[i];
                            rank.extend(0..512);
                            assert!(!rank.iter().any(|&i| !score(i).is_finite()));
                            let cmp = |&i: &usize, &j: &usize| {
                                score(j).total_cmp(&score(i)).then(i.cmp(&j))
                            };
                            rank.select_nth_unstable_by(9, cmp);
                            rank.truncate(10);
                            rank.sort_unstable_by(cmp);
                        }
                        black_box(&rank);
                    }
                }
                eprintln!(
                    "width={width} optimized={new} ns/row={}",
                    start.elapsed().as_nanos() / 20000
                );
            }
        }
    }
}
