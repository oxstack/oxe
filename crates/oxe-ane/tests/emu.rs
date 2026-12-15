use oxe_ane::{emu::Emu, f16, AneBackend, Chip, Program};
#[test]
fn padded_batch_and_surface_round_trip() {
    for chip in [Chip::H13, Chip::H14] {
        let weights: Vec<_> = (0..3 * 23)
            .map(|i| f16::from_f32((i - 20) as f32))
            .collect();
        let p = Program::new(chip, 3, 23, &weights).unwrap();
        let x = [1., 0., -1., 2., 3., 4.].map(f16::from_f32);
        let mut y = [f16::NAN; 46];
        Emu.gemm(&p, &x, &mut y).unwrap();
        for (i, v) in y.into_iter().enumerate() {
            let expected = if i < 23 {
                -46
            } else {
                9 * (i as i32 - 23) + 73
            };
            assert_eq!(v.to_bits(), f16::from_f32(expected as f32).to_bits());
        }
        let mut surface = vec![255; chip.surface_size()];
        p.pack_input(&x[..3], &mut surface).unwrap();
        assert_eq!(surface.iter().filter(|&&b| b != 0).count(), 2);
        let mut row = [f16::NAN; 23];
        p.unpack_output(&surface, &mut row).unwrap();
        assert_eq!(row[..3], x[..3]);
        assert!(row[3..].iter().all(|&v| v == f16::ZERO));
        assert!(p.pack_input(&x[..3], &mut surface[..512]).is_err());
        assert!(Emu.gemm(&p, &x[..5], &mut y).is_err());
    }
}
#[test]
fn rounding_and_rejection() {
    let p = Program::new(Chip::H14, 2, 1, &[f16::ONE; 2]).unwrap();
    let mut y = [f16::ZERO; 3];
    let half_ulp = f16::from_f32(1. / 2048.);
    Emu.gemm(
        &p,
        &[
            f16::ONE,
            half_ulp,
            f16::from_bits(0x3c01),
            half_ulp,
            f16::NAN,
            half_ulp,
        ],
        &mut y,
    )
    .unwrap();
    assert_eq!(y.map(f16::to_bits), [0x3c00, 0x3c02, 0x7e00]);
    for d in [0, 257, usize::MAX] {
        assert!(Program::new(Chip::H14, d, d, &[]).is_err())
    }
}
#[test]
fn signed_extremes() {
    let mut y = [0; 4];
    Emu.int8(2, &[-128, 127, 0, 1], &[-128, 1, 127, -128], &mut y)
        .unwrap();
    assert_eq!(y, [32513, -16384, 127, -128]);
    assert!(Emu.int8(131072, &[], &[], &mut y).is_err());
}

#[test]
fn h14_spatial_blocks_and_bounds() {
    let mut w = vec![f16::ZERO; 256 * 256];
    for i in 0..256 {
        w[257 * i] = f16::ONE;
    }
    for m in [0, 7, 9, usize::MAX] {
        assert!(Program::h14(m, 256, &w).is_err());
    }
    assert!(Program::h14(8, usize::MAX, &w).is_err());
    assert!(Program::h14(8, 512, &w).is_err());
    let p = Program::h14(8, 256, &w).unwrap();
    let x: Vec<_> = (0..16 * 256)
        .map(|i| f16::from_f32((i % 2039) as f32))
        .collect();
    let mut y = vec![f16::NAN; x.len()];
    assert!(Emu.gemm(&p, &x[..256], &mut y[..256]).is_err());
    Emu.gemm(&p, &x, &mut y).unwrap();
    assert_eq!(x, y);
    let mut surface = vec![255; p.surface_size()];
    assert!(p.pack_input(&x, &mut surface).is_err());
    p.pack_input(&x[..2048], &mut surface).unwrap();
    assert!(surface[4096..].iter().all(|&v| v == 0));
    p.unpack_output(&surface, &mut y[2048..]).unwrap();
    assert_eq!(y[2048..], x[..2048]);
}
