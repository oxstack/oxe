//! Single-core MiniCPM5 down projection. Pin externally to one core.
use kernels_sys::{minicpm5, oxq3p, QType};
use std::time::Instant;
fn main() {
    assert!(minicpm5::expert_supported());
    let mut y = vec![[0f32; 2048]; 8];
    let out: Vec<_> = y.iter_mut().map(|v| v.as_mut_ptr()).collect();
    let a = [1u8; 584];
    let acts = [a.as_ptr(); 8];
    for t in [1, 2, 4, 8] {
        for (name, ty, bytes) in [
            ("Q4_K", Some(QType::Q4K), 144 * 4096),
            ("Q6_K", Some(QType::Q6K), 210 * 4096),
            ("OXQ3P", None, oxq3p::MATRIX),
            ("G32", None, oxq3p::Format::G32.matrix()),
            ("G64", None, oxq3p::Format::G64.matrix()),
        ] {
            let weights = vec![1; bytes * 64];
            let mut times = vec![];
            for _ in 0..10 {
                let start = Instant::now();
                for w in weights.chunks_exact(bytes) {
                    // SAFETY: each matrix is complete, all lanes have two Q8_K
                    // blocks and distinct 2048-float output rows.
                    unsafe {
                        match ty {
                            Some(q) => {
                                assert!(minicpm5::down(q, w.as_ptr(), &acts[..t], &out[..t]))
                            }
                            None => oxq3p::project_format(
                                match name {
                                    "G32" => oxq3p::Format::G32,
                                    "G64" => oxq3p::Format::G64,
                                    _ => oxq3p::Format::V1,
                                },
                                w,
                                512,
                                &acts[..t],
                                &out[..t],
                            ),
                        }
                    }
                }
                times.push(start.elapsed().as_secs_f64() * 1e6 / 64.);
            }
            times.sort_by(f64::total_cmp);
            let us = (times[4] + times[5]) * 0.5;
            println!(
                "{t} {name} {us:.3} us {:.3} GB/s",
                bytes as f64 / us / 1000.
            );
        }
    }
}
