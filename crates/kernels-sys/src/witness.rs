//! One-sided rejection proofs over at most four packed groups per parent.
fn lanes_mask(n: usize) -> u32 {
    assert!((1..=32).contains(&n));
    u32::MAX >> (32 - n)
}

/// Return a conservative mask of reachable lanes in a topologically ordered tree.
/// The caller supplies exact target scores for eight aligned vocabulary rows.
pub fn reachable(
    tokens: &[u32],
    parents: Option<&[i32]>,
    mut group: impl FnMut(usize, usize) -> [f32; 8],
) -> u32 {
    let parent = |i: usize| parents.map_or(i - 1, |p| p[i] as usize);
    let mut live = lanes_mask(tokens.len());
    for p in 0..tokens.len() {
        let children = (p + 1..tokens.len()).filter(|&i| parent(i) == p);
        if live & (1 << p) == 0 {
            for i in children {
                live &= !(1 << i);
            }
            continue;
        }
        if children.clone().next().is_none() {
            continue;
        }
        // Sibling proposals first, then the verified input and other draft
        // tokens. A packed lookup also gives seven exact competitors.
        let mut bases = [usize::MAX; 4];
        let mut logits = [[0.; 8]; 4];
        let mut best = (f32::NEG_INFINITY, usize::MAX);
        let mut n = 0;
        for i in children.clone().chain(0..tokens.len()) {
            let base = tokens[i] as usize & !7;
            if bases[..n].contains(&base) {
                continue;
            }
            bases[n] = base;
            logits[n] = group(p, base);
            for (j, &v) in logits[n].iter().enumerate() {
                if v.is_finite() && (v > best.0 || (v == best.0 && base + j < best.1)) {
                    best = (v, base + j);
                }
            }
            n += 1;
            if n == 4 {
                break;
            }
        }
        for i in children {
            let d = tokens[i] as usize;
            if let Some(k) = bases[..n].iter().position(|&b| b == d & !7) {
                let v = logits[k][d & 7];
                if v.is_finite() && (best.0 > v || (best.0 == v && best.1 < d)) {
                    live &= !(1 << i);
                }
            }
        }
    }
    live
}

#[test]
fn witness_adversarial() {
    let eos = 7;
    let eog = 8;
    let toks = [3, eos, eog, 2, 3, 3, 6, 1];
    for parents in [[-1, 0, 1, 2, 3, 4, 5, 6], [-1, 0, 0, 1, 2, 2, 4, 5]] {
        for reject in 0..=8 {
            for delta in [1f32.next_down(), 1., 1f32.next_up(), f32::NAN] {
                let mut full = [[0.; 16]; 8];
                for i in (1..8).rev() {
                    full[parents[i] as usize][toks[i] as usize] = 1.;
                }
                if reject < 8 {
                    full[reject][0] = delta;
                }
                let live = reachable(&toks, Some(&parents), |p, b| {
                    full[p][b..b + 8].try_into().unwrap()
                });
                let walk = |mask: u32| {
                    let mut path = vec![];
                    let mut p = 0;
                    loop {
                        assert_ne!(mask & (1 << p), 0);
                        let id = (0..16).fold(0, |a, b| {
                            if full[p][b] > full[p][a] || full[p][a].is_nan() {
                                b
                            } else {
                                a
                            }
                        });
                        path.push((p, id, full[p][id].to_bits()));
                        let Some(i) = (1..8).find(|&i| {
                            parents[i] == p as i32 && toks[i] == id as u32 && mask & (1 << i) != 0
                        }) else {
                            break;
                        };
                        p = i;
                    }
                    path
                };
                assert_eq!(walk(live), walk(255));
                if parents[2] == 1 && delta >= 1. && reject < 7 {
                    assert_eq!(live, lanes_mask(reject + 1));
                }
            }
        }
    }
}

#[test]
fn missing_witness_never_accepts_or_rejects() {
    // A higher ID with the same score cannot defeat the draft. A true
    // winner outside the four groups is still found by the full sweep.
    let mut row = [0.; 64];
    row[1] = 1.;
    row[2] = 1.;
    row[48] = 2.;
    let mut reads = 0;
    let mask = reachable(
        &[0, 1, 8, 16, 24, 48],
        Some(&[-1, 0, 0, 0, 0, 0]),
        |_, b| {
            reads += 8;
            row[b..b + 8].try_into().unwrap()
        },
    );
    assert_eq!(reads, 32);
    assert_eq!(mask, 0b100011);
    let mut calls = 0;
    assert_eq!(
        reachable(&[1; 32], None, |_, _| {
            calls += 1;
            [f32::NAN; 8]
        }),
        u32::MAX
    );
    assert_eq!(calls, 31);
}
