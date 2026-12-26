//! Offline OXQSTQ2 calibration on equal-size samples of gate, up and down.
//! The index and records are the same ones used by the profile packer.
use super::{kernel, pack_weighted, store, Format, Rate, FF_EXP, MATRIX, N_EMBD};
use fitq::rco::{distortion, divergence};
use half::f16;
use std::collections::BinaryHeap;

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Score {
    pub kl: f64,
    pub error: f64,
    pub power: f64,
}

impl Score {
    fn loss(self) -> f64 {
        distortion(self.kl, self.error, 4)
    }

    // Compare the actual decoded, signed, FP16-scaled levels with the
    // rotated source. Each column is a one-hot input to four output rows.
    fn measure(
        &mut self,
        rate: Rate,
        bytes: &[u8],
        cols: usize,
        original: impl Fn(usize, usize) -> f32,
    ) {
        for (i, tile) in bytes.chunks_exact(rate.tile()).enumerate() {
            let first = i / (cols / 128) * 4;
            let scales: [f64; 4] = std::array::from_fn(|r| {
                f16::from_le_bytes([tile[2 * r], tile[2 * r + 1]]).to_f64()
            });
            for (j, block) in tile[8..].chunks_exact(rate.bytes()).enumerate() {
                let mut decoded = [[0.; 4]; 32];
                kernel::decode(rate, block, |r, c, q| {
                    decoded[c][r] = scales[r] * f64::from(q)
                });
                for (c, y) in decoded.into_iter().enumerate() {
                    let col = i % (cols / 128) * 128 + j * 32 + c;
                    let x = std::array::from_fn(|r| f64::from(original(first + r, col)));
                    self.kl += divergence(x, y);
                    for (a, b) in x.into_iter().zip(y) {
                        self.power += a * a;
                        self.error += (a - b).powi(2);
                    }
                }
            }
        }
    }
}

pub(super) fn probe(
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    importance: Option<&[f64]>,
) -> Result<[Score; 4], String> {
    let mut scores = [Score::default(); 4];
    for (score, rate) in scores.iter_mut().zip(Rate::ALL) {
        let (mut g, mut u, mut d) = (gate.to_vec(), up.to_vec(), down.to_vec());
        let pair = pack_weighted(Format::V2, rate, &mut g, N_EMBD, Some(&mut u), importance)?;
        score.measure(rate, &pair, N_EMBD, |row, col| {
            let matrix = if row.is_multiple_of(2) { &g } else { &u };
            matrix[row / 2 * N_EMBD + col]
        });
        let bytes = pack_weighted(Format::V2, rate, &mut d, FF_EXP, None, None)?;
        score.measure(rate, &bytes, FF_EXP, |row, col| d[row * FF_EXP + col]);
    }
    Ok(scores)
}

pub(super) fn limit(count: usize, bpw: f64) -> Result<usize, String> {
    let weights = count
        .checked_mul(3 * MATRIX)
        .ok_or("STQ weight count overflow")?;
    fitq::rco::mixed_bytes(weights, bpw).map_err(|e| e.to_string())
}

// A promotion must improve KL without increasing squared error. Allow
// skipping a dominated intermediate code. Keep one offer per expert and
// reconsider smaller jumps when the remaining file budget shrinks.
pub(super) fn allocate(scores: &[[Score; 4]], limit: usize) -> Result<(Vec<Rate>, usize), String> {
    let mut used = store::file_bound(scores.len(), Rate::Two, true)?;
    if used > limit {
        return Err(format!("STQ requires at least {used} bytes"));
    }
    let mut selected = vec![0; scores.len()];
    let mut queue = BinaryHeap::new();
    let offer = |key: usize, current: usize, room: usize| {
        let base = scores[key][current];
        (current + 1..Rate::ALL.len())
            .filter_map(|j| {
                let next = scores[key][j];
                let cost =
                    store::record_bytes(Rate::ALL[j]) - store::record_bytes(Rate::ALL[current]);
                if cost > room || next.kl >= base.kl || next.error > base.error {
                    return None;
                }
                let gain = (base.loss() - next.loss()) / cost as f64;
                (gain > 0.).then_some((gain.to_bits(), key, j, cost))
            })
            .max()
    };
    for (key, row) in scores.iter().enumerate() {
        if !row.iter().all(|s| {
            s.kl >= 0.
                && s.error >= 0.
                && s.loss().is_finite()
                && s.power.is_finite()
                && s.power >= 0.
        }) {
            return Err("invalid STQ calibration".into());
        }
        if let Some(item) = offer(key, 0, limit - used) {
            queue.push(item);
        }
    }
    while let Some((_, key, j, cost)) = queue.pop() {
        if cost <= limit - used {
            used += cost;
            selected[key] = j;
        }
        if let Some(item) = offer(key, selected[key], limit - used) {
            queue.push(item);
        }
    }
    Ok((selected.into_iter().map(|j| Rate::ALL[j]).collect(), used))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stq::{budget, EXPERTS, LAYERS};
    use Rate::*;

    #[test]
    fn full_bank_and_overflow() {
        let count = LAYERS * EXPERTS;
        let scores: Vec<_> = (0..count)
            .map(|key| {
                std::array::from_fn(|j| {
                    let kl = (key % 11 + 1) as f64 / (1 << j) as f64;
                    Score {
                        kl,
                        error: kl,
                        power: 1.,
                    }
                })
            })
            .collect();
        for (target, cap) in [(3., 12_079_595_520usize), (3.5, 14_092_861_440)] {
            assert_eq!(limit(count, target).unwrap(), cap);
            let (rates, bytes) = allocate(&scores, cap).unwrap();
            assert_eq!(store::indexed_bytes(&rates).unwrap(), bytes);
            let step = store::record_bytes(ThreeAndHalf) - store::record_bytes(Three);
            assert!(bytes <= cap && cap - bytes < step);
            assert!(rates.contains(&ThreeAndHalf) && rates.contains(&Three));
            assert_eq!(allocate(&scores, bytes).unwrap(), (rates, bytes));
            assert_eq!(allocate(&scores, bytes - 1).unwrap().1, bytes - step);
        }
        assert!(limit(usize::MAX, 3.5).is_err());
        assert!(store::file_bound(usize::MAX, ThreeAndHalf, true).is_err());
        assert!(allocate(&scores, store::file_bound(count, Two, true).unwrap() - 1).is_err());
        let mut row = scores[0];
        row[3].error = f64::NAN;
        assert!(allocate(&[row], usize::MAX).is_err());
        row[3].error = 0.;
        row[3].kl = row[2].kl + 0.01;
        assert_eq!(allocate(&[row], usize::MAX).unwrap().0, [Three]);
    }

    #[test]
    fn equal_byte_stq() {
        // Separate calibration and evaluation rows. The router survey
        // captures frequency, whereas the matrices also differ in gain.
        let mut seed = 7331u32;
        let mut sample = || {
            [0.04, 0.4, 0.12, 0.22, 0.06, 0.8, 0.09, 0.16].map(|gain| {
                let [g, u, d]: [Vec<_>; 3] = std::array::from_fn(|_| {
                    (0..MATRIX / 128)
                        .map(|_| {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            gain * (seed as i32 as f32 / 2147483648.)
                        })
                        .collect()
                });
                probe(&g, &u, &d, None).unwrap()
            })
        };
        let training = sample();
        let held_out = sample();
        let evaluate = |label: &str, rates: &[Rate]| {
            let bytes = store::indexed_bytes(rates).unwrap();
            let mut total = Score::default();
            for (r, row) in rates.iter().zip(held_out) {
                let s = row[*r as usize - 4];
                total.power += s.power;
                total.error += s.error;
                total.kl += s.kl;
            }
            let kl = total.kl / (rates.len() * 3 * MATRIX / 128 / 4) as f64;
            let sqnr = 10. * (total.power / total.error).log10();
            eprintln!("STQ {label} {bytes} KL={kl:.10} SQNR={sqnr:.6} {rates:?}");
            (bytes, kl, sqnr)
        };
        let compare = |base: Rate| {
            let (cap, kl, sqnr) = evaluate("uniform", &[base; 8]);
            let (rates, used) = allocate(&training, cap).unwrap();
            let result = evaluate("KLD", &rates);
            assert_eq!((result.0, used), (cap, cap));
            assert!(rates.contains(&ThreeAndHalf));
            assert!(result.1 < kl && result.2 > sqnr);
            result
        };
        compare(Three);
        let (cap, kl, sqnr) = compare(TwoAndHalf);
        let mut legacy = [Three, Three, Three, Three, Three, TwoAndHalf, Two, Two];
        let high = [0.3, 0.7, 1.2, 1.0, 0.2]
            .into_iter()
            .enumerate()
            .map(|(i, mass)| (mass, 3, 2, i))
            .collect();
        assert_eq!(
            budget(&mut legacy, high, Some(cap as f64 / 1e9)).unwrap(),
            cap
        );
        let (bytes, old_kl, old_sqnr) = evaluate("keep_mass", &legacy);
        assert_eq!(bytes, cap);
        assert!(kl < old_kl && sqnr > old_sqnr);
    }
}
