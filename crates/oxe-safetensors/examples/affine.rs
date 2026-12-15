use oxe_safetensors::{
    affine::{mlx_affine_matmul_ref, Matrix},
    Dtype, Tensor,
};
use std::{hint::black_box, time::Instant};
fn main() {
    for bits in [4, 8] {
        let data: Vec<u8> = (0..1024 * 1024 * bits / 8)
            .map(|i| (i * 37 + 13) as u8)
            .collect();
        let scale = 0x2400u16.to_le_bytes().repeat(16384);
        let bias = 0xb400u16.to_le_bytes().repeat(16384);
        let s = Tensor {
            data: &scale,
            dtype: Dtype::F16,
            shape: &[1024, 16],
        };
        let shape = [1024, 1024 * bits / 32];
        let w = Matrix::new(
            Tensor {
                data: &data,
                dtype: Dtype::U32,
                shape: &shape,
            },
            Some((s, Tensor { data: &bias, ..s })),
            1024,
            1024,
            bits,
            64,
        )
        .unwrap();
        for m in [1, 8] {
            let x: Vec<_> = (0..1024 * m).map(|i| (i as f32).sin()).collect();
            assert_eq!(w.mul(&x), mlx_affine_matmul_ref(&w, &x));
            for kernel in ["reference", "strict", "grouped"] {
                let mut samples = [0.; 11];
                for t in &mut samples {
                    let start = Instant::now();
                    black_box(match kernel {
                        "strict" => w.mul(black_box(&x)),
                        "grouped" => w.mul_grouped(black_box(&x)),
                        _ => mlx_affine_matmul_ref(&w, black_box(&x)),
                    });
                    *t = start.elapsed().as_secs_f64() * 1e6;
                }
                samples.sort_by(f64::total_cmp);
                println!(
                    "bits={bits} m={m} kernel={kernel} median {:.1} us",
                    samples[5]
                );
            }
        }
    }
}
