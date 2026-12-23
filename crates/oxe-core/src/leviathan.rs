//! One verified position per call. Continue a chain or descend a tree only
//! along the accepted edge. A correction ends the speculative walk.
type Mass = (usize, f64);
#[derive(Debug, Clone, Default)]
pub struct Distribution(Vec<Mass>);
#[derive(Debug, PartialEq, Eq)]
pub struct Decision {
    pub token: usize,
    pub accepted_edge: Option<usize>,
}
pub struct Proposal<'a> {
    pub token: usize,
    /// Actual law for this draw conditional on earlier siblings. For sampling
    /// without replacement exclude previous tokens and renormalize first.
    pub draft: &'a Distribution,
}
fn normalize(v: &mut [Mass]) {
    let z: f64 = v.iter().map(|x| x.1).sum();
    for x in v {
        x.1 /= z
    }
}
impl Distribution {
    /// Replace the law from an existing sampler's filtered weights. Token
    /// IDs must be unique. Keep the allocation for the next verified row.
    pub fn set_weights(&mut self, weights: impl IntoIterator<Item = (usize, f64)>) -> Option<()> {
        self.0.clear();
        let mut total = 0.;
        for (id, weight) in weights {
            if !weight.is_finite() || weight < 0. {
                self.0.clear();
                return None;
            }
            if weight > 0. {
                total += weight;
                self.0.push((id, weight));
            }
        }
        self.0.sort_unstable_by_key(|&(id, _)| id);
        if !(total.is_finite() && total > 0.) || self.0.windows(2).any(|w| w[0].0 == w[1].0) {
            self.0.clear();
            return None;
        }
        for (_, weight) in &mut self.0 {
            *weight /= total;
        }
        self.0.retain(|&(_, weight)| weight > 0.);
        Some(())
    }

    /// Stable softmax, relative min-p, then nucleus truncation. Ties favor
    /// the lowest vocabulary index. Negative infinity masks a token.
    pub fn new(logits: &[f32], temperature: f64, top_p: f64, min_p: f64) -> Option<Self> {
        if !temperature.is_finite()
            || temperature < 0.
            || !(0.0..=1.).contains(&top_p)
            || !(0.0..=1.).contains(&min_p)
            || logits.iter().any(|&x| x.is_nan() || x == f32::INFINITY)
        {
            return None;
        }
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return None;
        }
        if temperature == 0. || top_p == 0. {
            return Some(Self(vec![(logits.iter().position(|&x| x == max)?, 1.)]));
        }
        // Compare in log space so exp rounding cannot admit a lower
        // logit at min_p=1 and extremely high temperature.
        let threshold = min_p.ln();
        let mut v: Vec<_> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &x)| {
                if min_p == 1. && x < max {
                    return None;
                }
                let log_w = (x as f64 - max as f64) / temperature;
                if log_w < threshold {
                    return None;
                }
                let w = log_w.exp();
                (w > 0.).then_some((i, w))
            })
            .collect();
        if top_p < 1. {
            v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let cutoff = top_p * v.iter().map(|x| x.1).sum::<f64>();
            let mut sum = 0.;
            if let Some(i) = v.iter().position(|x| {
                sum += x.1;
                sum >= cutoff
            }) {
                v.truncate(i + 1)
            }
            v.sort_unstable_by_key(|x| x.0);
        }
        normalize(&mut v);
        v.retain(|x| x.1 > 0.);
        v.shrink_to_fit();
        Some(Self(v))
    }
    pub fn sample(&self, rng: &mut impl FnMut() -> u64) -> usize {
        draw(&self.0, rng)
    }
}
fn uniform(rng: &mut impl FnMut() -> u64) -> f64 {
    (rng() >> 11) as f64 / (1u64 << 53) as f64
}
fn draw(v: &[Mass], rng: &mut impl FnMut() -> u64) -> usize {
    if v.len() == 1 {
        return v[0].0;
    }
    let mut u = uniform(rng);
    for &(id, p) in v {
        if u < p {
            return id;
        }
        u -= p
    }
    v.last().unwrap().0
}
fn prob(v: &[Mass], id: usize) -> f64 {
    v.binary_search_by_key(&id, |x| x.0).map_or(0., |i| v[i].1)
}
/// No allocations on acceptance. Reuse scratch across positions. For a
/// degenerate single-support target, returns Some with accepted_edge
/// matched by token ID. Otherwise returns None for an impossible
/// proposal or a numerically empty correction.
pub fn verify(
    target: &Distribution,
    siblings: &[Proposal<'_>],
    scratch: &mut Vec<(usize, f64)>,
    rng: &mut impl FnMut() -> u64,
) -> Option<Decision> {
    scratch.clear();
    if target.0.is_empty() {
        return None;
    }
    if target.0.len() == 1 {
        let token = target.0[0].0;
        return Some(Decision {
            token,
            accepted_edge: siblings.iter().position(|s| s.token == token),
        });
    }
    for (i, s) in siblings.iter().enumerate() {
        let q = prob(&s.draft.0, s.token);
        if q == 0. {
            return None;
        }
        let p = prob(if i == 0 { &target.0 } else { scratch }, s.token);
        if p >= q || uniform(rng) < p / q {
            return Some(Decision {
                token: s.token,
                accepted_edge: Some(i),
            });
        }
        if i == 0 {
            scratch.extend_from_slice(&target.0)
        }
        let mut draft = s.draft.0.iter().peekable();
        scratch.retain_mut(|(id, mass)| {
            while draft.peek().is_some_and(|x| x.0 < *id) {
                draft.next();
            }
            if let Some(x) = draft.next_if(|x| x.0 == *id) {
                *mass -= x.1
            }
            *mass > 0.
        });
        if scratch.is_empty() {
            return None;
        }
        normalize(scratch);
    }
    Some(Decision {
        token: draw(
            if scratch.is_empty() {
                &target.0
            } else {
                scratch
            },
            rng,
        ),
        accepted_edge: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn edges() {
        for t in [0., f64::MIN_POSITIVE, 1., f64::MAX] {
            let p = Distribution::new(&[-f32::MAX, f32::MAX, f32::MAX], t, 0.1, 1.).unwrap();
            assert_eq!(p.sample(&mut || panic!()), 1);
            let siblings = [0, 1].map(|token| Proposal { token, draft: &p });
            assert_eq!(
                verify(&p, &siblings, &mut vec![], &mut || panic!()).unwrap(),
                Decision {
                    token: 1,
                    accepted_edge: Some(1)
                }
            );
        }
        for l in [&[][..], &[f32::NEG_INFINITY], &[f32::NAN], &[f32::INFINITY]] {
            assert!(Distribution::new(l, 1., 1., 0.).is_none())
        }
        let p = Distribution::new(&[0., 0., f32::NEG_INFINITY], 1., 1., 0.).unwrap();
        let q = Distribution::new(&[0., 0., 1.], 0., 1., 0.).unwrap();
        let mut scratch = vec![];
        assert_eq!(
            verify(
                &p,
                &[Proposal {
                    token: 2,
                    draft: &q
                }],
                &mut scratch,
                &mut || u64::MAX
            )
            .unwrap()
            .token,
            1
        );
        assert_eq!(scratch, p.0);
    }
    #[test]
    fn conditional_siblings() {
        // First draw is forced. If rejected, token 0 is excluded, and
        // the second acceptance ratio must use (0, 1/3, 2/3).
        let p = Distribution(vec![(0, 0.25), (1, 0.25), (2, 0.50)]);
        let first = Distribution(vec![(0, 1.)]);
        let second = Distribution(vec![(1, 0.5), (2, 0.5)]);
        let proposals = [
            Proposal {
                token: 0,
                draft: &first,
            },
            Proposal {
                token: 1,
                draft: &second,
            },
        ];
        let mut scratch = Vec::new();
        let d = verify(&p, &proposals, &mut scratch, &mut || u64::MAX).unwrap();
        assert_eq!(
            d,
            Decision {
                token: 2,
                accepted_edge: None
            }
        );
        assert_eq!(scratch, vec![(2, 1.)]);
        let d = verify(&p, &proposals, &mut scratch, &mut || 1 << 63).unwrap();
        assert_eq!(
            d,
            Decision {
                token: 1,
                accepted_edge: Some(1)
            }
        );
        assert_eq!(scratch, vec![(1, 1. / 3.), (2, 2. / 3.)]);
    }
    #[test]
    fn sampling_filters() {
        for t in [0., 1e-300, 0.125, 1., 1e300] {
            for top in [0., 0.01, 0.7, 1.] {
                for min in [0., 0.01, 0.7, 1.] {
                    let p = Distribution::new(&[1., -11., 2., f32::NEG_INFINITY, 0.], t, top, min)
                        .unwrap();
                    assert!((p.0.iter().map(|x| x.1).sum::<f64>() - 1.).abs() < 1e-12);
                    assert!(p.0.iter().all(|&(i, x)| i != 3 && x.is_finite() && x > 0.));
                    if t == 0. {
                        assert_eq!(p.0, vec![(2, 1.)])
                    }
                }
            }
        }
        let extreme = Distribution::new(&[0., f32::MIN_POSITIVE], f64::MAX, 1., 1.).unwrap();
        assert_eq!(extreme.0, vec![(1, 1.)]);
        let extreme_tiny = Distribution::new(&[0., 1e-16], f64::MAX, 1., 1.).unwrap();
        assert_eq!(extreme_tiny.0, vec![(1, 1.)]);
    }
    #[test]
    fn parity() {
        let mut seed = 0xace13u64;
        let mut rng = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        const N: usize = 150_000;
        let mut scratch = vec![];
        let logits = [0., 0.4, -0.6];
        for t in [0.5, 1., 2.] {
            let p = Distribution::new(&logits, t, 1., 0.).unwrap();
            for l in [logits, [2., -1., 0.], [-4., -2., 3.]] {
                let q = Distribution::new(&l, t, 1., 0.).unwrap();
                for count in 1..=2 {
                    let mut a = [0f64; 3];
                    let mut b = a;
                    for _ in 0..N {
                        a[p.sample(&mut rng)] += 1.;
                        let proposals = [&q, &q].map(|draft| Proposal {
                            token: draft.sample(&mut rng),
                            draft,
                        });
                        b[verify(&p, &proposals[..count], &mut scratch, &mut rng)
                            .unwrap()
                            .token] += 1.;
                    }
                    // Two-sample Pearson statistic, equal sizes, df = 2.
                    let chi = (0..3)
                        .map(|i| (a[i] - b[i]).powi(2) / (a[i] + b[i]))
                        .sum::<f64>();
                    let tvd = (0..3).map(|i| (a[i] - b[i]).abs()).sum::<f64>() / (2 * N) as f64;
                    let pv = (-chi / 2.).exp();
                    eprintln!("T={t} siblings={count} chi={chi:.6} tvd={tvd:.6} p={pv:.6}");
                    assert!(pv > 0.01 && tvd < 0.01)
                }
            }
        }
        // Truncated top_p/min_p and disjoint/conditional sibling distributions.
        let p_trunc = Distribution::new(&[0.5, 0.2, -0.4, -10.], 0.8, 0.9, 0.05).unwrap();
        let q0 = Distribution::new(&[-0.3, 0.6, 0.1, 0.2], 0.9, 1., 0.).unwrap();
        let q1 = Distribution::new(&[0.9, -0.5, 0.4, -1.0], 1.1, 0.95, 0.).unwrap();
        let mut a = [0f64; 4];
        let mut b = a;
        const M: usize = 80_000;
        for _ in 0..M {
            a[p_trunc.sample(&mut rng)] += 1.;
            let proposals = [
                Proposal {
                    token: q0.sample(&mut rng),
                    draft: &q0,
                },
                Proposal {
                    token: q1.sample(&mut rng),
                    draft: &q1,
                },
            ];
            b[verify(&p_trunc, &proposals, &mut scratch, &mut rng)
                .unwrap()
                .token] += 1.;
        }
        let tvd = (0..4).map(|i| (a[i] - b[i]).abs()).sum::<f64>() / (2 * M) as f64;
        assert!(tvd < 0.01, "truncated/conditional tvd={tvd}");
        assert_eq!(a[3], 0.);
        assert_eq!(b[3], 0.);
    }
}
