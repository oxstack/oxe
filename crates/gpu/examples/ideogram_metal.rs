//! Compare one Ideogram-width projection with four 1024-row submissions.
//! Run with OXE_METAL=on and the image feature on Apple Silicon.
#[cfg(all(feature = "image", target_os = "macos", target_arch = "aarch64"))]
fn main() {
    use oxe_gpu::image::metal::{project, project_chunked};
    use std::time::Instant;

    let (m, k, n) = (4096, 4608, 4608);
    let data = |len| {
        (0..len)
            .map(|i: usize| ((i * 31 % 997) as f32 - 498.) / 511.)
            .collect::<Vec<_>>()
    };
    let x = data(m * k);
    let weights = data(n * k);
    let reference = project(&x, &weights, k, n).expect("requires Metal");
    assert_eq!(reference.len(), m * n);
    assert!(reference.iter().all(|v| v.is_finite()));
    for split in [true, false, false, true] {
        let run = if split { project_chunked } else { project };
        let mut times = Vec::new();
        for _ in 0..5 {
            let start = Instant::now();
            let output = run(&x, &weights, k, n).expect("Metal dispatch failed");
            times.push(start.elapsed());
            assert_eq!(output.len(), reference.len());
            assert!(output
                .iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        times.sort();
        eprintln!(
            "split={split} median_ms={:.3}",
            times[2].as_secs_f64() * 1000.
        );
    }
}

#[cfg(not(all(feature = "image", target_os = "macos", target_arch = "aarch64")))]
fn main() {
    eprintln!("Requires Apple Silicon and --features image");
}
