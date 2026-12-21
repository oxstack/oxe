use oxq2h::{Expert, Profile::*, Rank::*, Weights};

#[test]
fn ranking_and_dead_paths() {
    let mut w = Weights {
        k: 1,
        up: &[1., 3., -0., 1., 1., f32::MIN_POSITIVE],
        gate: Some(&[5., 3., 1., 0., 1., 1.]),
        down: &[1., 1., 1., 1., -0., 1.],
    };
    assert_eq!(w.rank(Sum).unwrap(), [0, 1, 5]);
    assert_eq!(w.rank(Product).unwrap(), [1, 0, 5]);
    w.gate = None;
    assert_eq!(w.rank(Sum).unwrap(), [1, 0, 3, 5]);
    w.up = &[0.; 6];
    let bytes = w.pack(Titan32, Sum, [0; 32]).unwrap();
    let e = Expert::open(&bytes, [0; 32]).unwrap();
    assert_eq!(e.live_neurons(), 0);
    assert_eq!(e.forward(&[3.; 8]).unwrap(), [0.; 8]);
    assert!(e.forward(&[1.; 9]).is_err());
    assert!(e.forward(&[]).is_err());
}
#[test]
fn malformed() {
    let mut w = Weights {
        k: 3,
        up: &[1.; 15],
        gate: None,
        down: &[1.; 15],
    };
    let b = w.pack(Titan48, Sum, [1; 32]).unwrap();
    let check = |v: &[u8]| assert!(Expert::open(v, [1; 32]).is_err());
    assert!(Expert::open(&b, [2; 32]).is_err());
    for n in 0..b.len() {
        check(&b[..n]);
    }
    let mut bad = b.clone();
    bad[64] ^= 1;
    check(&bad);
    for index in [8, 12, 16, 20, 56] {
        let mut bad = b[..b.len() - 4].to_vec();
        bad[index..index + 4].fill(255);
        bad.extend(crc32fast::hash(&bad).to_le_bytes());
        check(&bad);
    }
    w.down = &[f32::NAN; 15];
    assert!(w.rank(Sum).is_err());
    w.down = &[0.; 14];
    assert!(w.rank(Product).is_err());
}
#[test]
fn odd_sizes_and_hessian() {
    let data: Vec<_> = (0..19 * 37).map(|i| (i as f32).cos()).collect();
    for gate in [None, Some(data.as_slice())] {
        let w = Weights {
            k: 19,
            up: &data,
            down: &data,
            gate,
        };
        for profile in [Titan32, Titan48] {
            let b = w
                .pack_with(profile, Sum, [1; 32], |_, _, _| Some([[1.; 16]; 16]))
                .unwrap();
            assert_ne!(b, w.pack(profile, Sum, [1; 32]).unwrap());
            let e = Expert::open(&b, [1; 32]).unwrap();
            assert_eq!(e.shape(), (19, 37));
            assert!(e.forward(&data[..18]).is_err());
            let batch = e.forward(&data[..19 * 8]).unwrap();
            assert!(batch.iter().all(|x| x.is_finite()));
            for (x, y) in data
                .as_chunks::<19>()
                .0
                .iter()
                .zip(batch.as_chunks::<19>().0.iter())
            {
                assert_eq!(e.forward(x).unwrap(), y.as_slice());
            }
        }
        assert!(w
            .pack_with(Titan32, Sum, [0; 32], |_, _, _| Some([[-1.; 16]; 16]))
            .is_err());
    }
}

#[test]
fn rotated_records() {
    use oxq2h::Coding;
    let data: Vec<_> = (0..37 * 19).map(|i| (i as f32).sin()).collect();
    for gate in [None, Some(data.as_slice())] {
        let w = Weights {
            k: 37,
            up: &data,
            gate,
            down: &data,
        };
        let legacy = w.pack(Titan32, Product, [9; 32]).unwrap();
        for coding in [Coding::Legacy, Coding::Vq, Coding::Trellis] {
            let bytes = w
                .pack_coded(Titan32, Product, [9; 32], coding, |_, ids, gains, _| {
                    assert_eq!(ids.len(), gains.len());
                    assert!(gains.iter().all(|&g| g.is_finite() && g > 0.));
                    None
                })
                .unwrap();
            assert_eq!(bytes.len(), legacy.len());
            assert_eq!(bytes == legacy, coding == Coding::Legacy);
            let expert = Expert::open(&bytes, [9; 32]).unwrap();
            let input = &data[..8 * 37];
            let batch = expert.forward(input).unwrap();
            for (x, y) in input
                .as_chunks::<37>()
                .0
                .iter()
                .zip(batch.as_chunks::<37>().0)
            {
                assert_eq!(expert.forward(x).unwrap(), y.as_slice());
            }
            let mut invalid = bytes;
            invalid.truncate(invalid.len() - 4);
            invalid[5] = b'?';
            invalid.extend(crc32fast::hash(&invalid).to_le_bytes());
            assert!(Expert::open(&invalid, [9; 32]).is_err());
        }
    }
}
