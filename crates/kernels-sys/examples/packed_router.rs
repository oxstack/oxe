//! Pass a little-endian F32 router dump. Repeat source rows for the wider shape.
use kernels_sys::{ffi, packed_router::PackedF32Router};
use std::{hint::black_box, time::Instant};

fn main() {
    let data = std::fs::read(std::env::args_os().nth(1).expect("router dump")).unwrap();
    assert!(data.len() >= 160 * 2048 * 4);
    let x: Vec<_> = (0..2048)
        .map(|i| ((i * 19 % 113) as f32 - 56.) / 27.)
        .collect();
    let weights: Vec<_> = data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&v| f32::from_le_bytes(v))
        .collect();
    let mut checked = 0;
    for layer in weights.as_chunks::<{ 160 * 2048 }>().0 {
        let p = PackedF32Router::pack(layer, 2048).expect("unsupported router");
        let mut y = [0.; 160];
        p.project(0, &x, &mut y);
        for (row, v) in layer.as_chunks::<2048>().0.iter().zip(y) {
            assert_eq!(kernels_sys::ops::dot_f32(row, &x).to_bits(), v.to_bits());
        }
        checked += layer.len();
    }
    println!("Verified {checked} weights and {} row dots", checked / 2048);
    for rows in [160, 256] {
        let w: Vec<_> = weights.iter().copied().cycle().take(rows * 2048).collect();
        let p = PackedF32Router::pack(&w, 2048).expect("unsupported router");
        let mut y = vec![0.; rows];
        let mut run = |packed: bool| {
            if packed {
                p.project(0, &x, &mut y);
            } else {
                // SAFETY: w contains rows complete 2048-element rows and y has rows slots.
                unsafe {
                    ffi::oxe_gemv_f32_4r(2048, rows as i32, w.as_ptr(), x.as_ptr(), y.as_mut_ptr())
                }
            }
            black_box(&y);
        };
        let mut times = [vec![], vec![]];
        for i in 0..41 {
            for j in [i % 2, 1 - i % 2] {
                let t = Instant::now();
                for _ in 0..128 {
                    run(j == 1);
                }
                times[j].push(t.elapsed().as_secs_f64() * 1e6 / 128.);
            }
        }
        for ts in &mut times {
            ts.sort_by(f64::total_cmp);
        }
        run(false);
        let raw = y.clone();
        p.project(0, &x, &mut y);
        assert!(raw.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
        println!(
            "{rows}x2048 bytes {} -> {}, median us {:.3} -> {:.3}, all rows bitwise equal",
            w.len() * 4,
            p.bytes(),
            times[0][20],
            times[1][20]
        );
    }
}
