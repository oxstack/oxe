use hydra::{replay::*, verify::*, *};
fn dist() -> Vec<Vec<f64>> {
    (0..=4)
        .flat_map(|a| {
            (0..=4 - a).map(move |b| vec![a as f64 / 4., b as f64 / 4., (4 - a - b) as f64 / 4.])
        })
        .collect()
}
#[test]
fn every_quarter_simplex_pair() {
    // All ratios and nonempty residual CDFs on this grid have denominators
    // dividing 12. Integrate the exact discrete law by midpoint quadrature.
    let u = |i| (i as f64 + 0.5) / 12.;
    for p in dist() {
        for q in dist() {
            let mut law = [0.; 3];
            for i in 0..3 {
                if q[i] == 0. {
                    assert!(leviathan(&p, &q, i, 0., 0.).is_err());
                    continue;
                }
                for a in 0..12 {
                    for b in 0..12 {
                        let d = leviathan(&p, &q, i, u(a), u(b)).unwrap();
                        if q[i] == 1. {
                            assert_eq!(d, point(&p, i, u(a), u(b)).unwrap())
                        }
                        law[d.token] += q[i] / 144.;
                    }
                }
            }
            for (x, y) in law.into_iter().zip(&p) {
                assert!((x - y).abs() < 1e-12)
            }
        }
    }
    assert!(point(&[0., 0.], 0, 0., 0.).is_err());
    assert!(point(&[1.], 0, 1., 0.).is_err());
    assert!(point(&[f64::NAN], 0, 0., 0.).is_err());
    assert_eq!(
        point(&[1.], 0, 0.999, 0.).unwrap(),
        Decision {
            token: 0,
            accepted: true
        }
    );
}
#[test]
fn marginal_cost_and_strict_walk() {
    let mut f = trace("- 0 1 1,2 0\n- 1 0.5 1,2 0\n- 2 0.4 3,3 4\n0 3 0.3 1 0").unwrap();
    let c = Curve {
        width: [100.; 65],
        expert: 2.,
        kv: 1.,
        fork: 4.,
    };
    let p = f.plan(&c, 32).unwrap();
    assert_eq!(p.active, [0, 2, 1]);
    assert_eq!(p.unique, [3, 2]);
    assert_eq!(p.forks, 1);
    assert_eq!(p.micros, 118.);
    assert_eq!(
        walk(&f, &p, |parent| Ok(match parent {
            None => 1,
            Some(0) => 3,
            _ => 7,
        }))
        .unwrap(),
        [1, 3, 7]
    );
    assert_eq!(walk(&f, &p, |_| greedy(&[1., 1., 0.])).unwrap(), [0]);
    assert!(greedy(&[f32::NAN]).is_err());
    f.nodes[2].parent = Some(2);
    assert!(f.plan(&c, 32).is_err());
}
#[test]
fn break_even_is_strict() {
    let f = trace("- 0 1 -\n- 1 0.5 -").unwrap();
    let mut c = Curve {
        width: [3.; 65],
        expert: 0.,
        kv: 0.,
        fork: 0.,
    };
    c.width[0] = 2.;
    assert!(f.plan(&c, 1).unwrap().active.is_empty());
    c.width[0] = 3.;
    assert_eq!(f.plan(&c, 1).unwrap().active, [0]);
}
#[test]
fn replay_prunes_only_live_descendants() {
    for (m, model) in MODELS.iter().enumerate() {
        for chip in 0..4 {
            let mut f = synthetic(m);
            let c = scenario(chip);
            let mut rate = 0.;
            for k in 0..=32 {
                let p = f.plan(&c, k).unwrap();
                assert!(p.rate() >= rate);
                rate = p.rate();
                assert!(p.unique.iter().all(|&n| n <= model.1 as usize));
            }
            let p = f.plan(&c, 32).unwrap();
            assert!(!p.active.is_empty());
            assert!(f.prune(&c, &p, 5).is_err());
            for b in &mut f.nodes {
                b.mass = 0.
            }
            let kept = f.prune(&c, &p, 6).unwrap();
            assert!(kept.active.is_empty());
            assert_eq!(kept.unique[..6], p.unique[..6]);
            let next = f.prune(&c, &kept, 8).unwrap();
            assert_eq!(kept.unique, next.unique);
            assert!((kept.micros - next.micros).abs() < 1e-9);
            assert!(f.prune(&c, &next, 6).is_err());
            assert!(kept.micros > f.plan(&c, 0).unwrap().micros);
        }
    }
}

#[test]
fn point_forest_coupling_preserves_target() {
    for p in dist() {
        for children in [&[0, 1, 2][..], &[2, 0], &[1], &[]] {
            let mut hist = [0; 3];
            for i in 0..12 {
                for j in 0..12 {
                    let d = siblings(&p, children, (i as f64 + 0.5) / 12., (j as f64 + 0.5) / 12.)
                        .unwrap();
                    hist[d.token] += 1;
                    assert_eq!(d.accepted, children.contains(&d.token));
                }
            }
            for (count, mass) in hist.iter().zip(&p) {
                assert_eq!(*count, (mass * 144.) as i32)
            }
        }
    }
}

#[test]
fn overlapping_experts_change_the_choice() {
    let mut f = trace("- 0 1 1,2\n- 7 0.4 3,4\n- 8 0.3 1,2").unwrap();
    let c = Curve {
        width: std::array::from_fn(|i| 100. + 10. * i as f64),
        kv: 1.,
        fork: 0.,
        expert: 10.,
    };
    assert_eq!(f.plan(&c, 1).unwrap().active, [1]);
    f.nodes[0].routes = vec![vec![2, 1]];
    assert_eq!(f.plan(&c, 1).unwrap().active, [0]);
    assert!(f.plan(&c, 65).is_err());
    assert!(curve("0 0 0").is_err());
    assert!(trace("- 0 1 -\n- 0 1 -\n- 1 0.2 -")
        .unwrap()
        .plan(&c, 32)
        .is_err());
}
