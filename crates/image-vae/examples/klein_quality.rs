//! Round trip a square RGB signage PNG through the Klein posterior mean.
//! Usage: klein_quality vae.safetensors input.png output.png
use image_vae::{decoder, png, SafeTensors};
use std::{path::Path, time::Instant};

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("expected VAE, input PNG and output PNG paths".into());
    }
    let path = Path::new(&args[1]);
    let rgb = png::read_png(Path::new(&args[2]))?;
    let size = rgb.width;
    assert!(size == rgb.height && matches!(size, 512 | 1024));
    let n = size / 16;
    let threads = std::thread::available_parallelism().unwrap().get().min(12);
    let mean = decoder::encode_mean(&SafeTensors::open(path)?, &rgb, threads)?;
    let mut z = vec![0.; mean.len()];
    for (i, px) in mean.as_chunks::<32>().0.iter().enumerate() {
        let (y, x) = (i / (2 * n), i % (2 * n));
        for (c, &v) in px.iter().enumerate() {
            z[((4 * c + 2 * (y % 2) + x % 2) * n + y / 2) * n + x / 2] = v;
        }
    }
    let d = image_vae::load_decoder(path)?;
    let warm = d.decode_fast_with_headroom(&z, 128, n, n, threads, 8 << 30)?;
    let mut result = None;
    for _ in 0..3 {
        let start = Instant::now();
        let planes = d.decode_fast_with_headroom(&z, 128, n, n, threads, 8 << 30)?;
        eprintln!(
            "{size} decode {:.3} ms",
            start.elapsed().as_secs_f64() * 1000.
        );
        assert!(warm == planes && planes.iter().all(|v| v.is_finite()));
        result = Some(image_vae::to_rgb(&planes, size, size));
    }
    let actual = result.unwrap();
    png::write_png(Path::new(&args[3]), &actual)?;
    let start = Instant::now();
    let reference = image_vae::to_rgb(&d.decode_cpu(&z, 128, n, n, threads)?, size, size);
    eprintln!("fp32 {:?}", start.elapsed());
    // Sliding window over every possible 64x64 patch, including band boundaries.
    let mut sums = vec![0u64; size];
    let mut worst = 0;
    for y in 0..size {
        for (x, sum) in sums.iter_mut().enumerate() {
            let error = |r| {
                let i: usize = (r * size + x) * 3;
                (0..3)
                    .map(|c: usize| {
                        u64::from(actual.data[i + c].abs_diff(reference.data[i + c])).pow(2)
                    })
                    .sum::<u64>()
            };
            *sum += error(y);
            if y >= 64 {
                *sum -= error(y - 64);
            }
        }
        if y >= 63 {
            let mut s = 0;
            for x in 0..size {
                s += sums[x];
                if x >= 64 {
                    s -= sums[x - 64];
                }
                worst = worst.max(s);
            }
        }
    }
    let patch = 10. * (255f64.powi(2) * 64. * 64. * 3. / worst as f64).log10();
    let full = image_vae::psnr(&actual, &reference)?;
    eprintln!("RGB PSNR {full:.3} worst 64x64 {patch:.3}");
    if full < 55. || patch < 48. {
        return Err("Klein VAE fidelity gate failed".into());
    }
    Ok(())
}
