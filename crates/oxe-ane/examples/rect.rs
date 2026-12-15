#[cfg(target_os = "linux")]
fn main() -> std::io::Result<()> {
    use oxe_ane::{
        drm::{Device, Projection},
        f16, Chip,
    };
    let device = Device::open(Chip::H14)?;
    for (m, k, n) in [
        (7, 2048, 256),
        (8, 3072, 768),
        (8, 3072, 6144),
        (8, 10752, 3072),
        (8, 3072, 10752),
        (7, 2048, 8192),
        (1, 320, 576),
        (64, 3072, 10752),
        (512, 2048, 2048),
        (512, 4096, 8192),
        (512, 12288, 4096),
    ] {
        let mut w = vec![f16::ZERO; k * n];
        for c in 0..n {
            w[c * k + (c * 31) % k] = f16::ONE;
        }
        let mut p = Projection::load(&device, if m <= 8 { 8 } else { m.min(256) }, k, n, &w)?;
        let x: Vec<_> = (0..k * m)
            .map(|i| ((i * 73 + i / k) % 1021) as f32)
            .collect();
        let mut y = vec![0.; m * n];
        p.run(&x, &mut y)?;
        for (i, &v) in y.iter().enumerate() {
            assert_eq!(v, x[i / n * k + (i % n * 31) % k], "{m}x{k}x{n} {i}");
        }
        let now = std::time::Instant::now();
        for _ in 0..10 {
            p.run(&x, &mut y)?;
        }
        let ms = now.elapsed().as_secs_f64() * 100.;
        println!(
            "{m}x{k}x{n} {ms:.3} ms {:.3} TFLOP/s",
            (2 * m * k * n) as f64 / ms / 1e9
        );
    }
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {}
