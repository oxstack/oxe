#![cfg(all(
    feature = "metal-fixtures",
    target_os = "macos",
    target_arch = "aarch64"
))]
use image_dit::{fast::FastConfig, fast_model::FastModel, model::DitBackend};
use image_flow::{full_ref::RefModel, latent};
use std::time::{Duration, Instant};

fn psnr(cpu: &[f32], gpu: &[f32]) -> f64 {
    assert_eq!(cpu.len(), gpu.len());
    let peak = cpu.iter().fold(0f64, |p, x| p.max(f64::from(x.abs())));
    let noise = cpu
        .iter()
        .zip(gpu)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum::<f64>();
    10. * (peak * peak * cpu.len() as f64 / noise).log10()
}

#[test]
#[ignore = "requires Apple GPU and production image scratch"]
fn metal_klein_end_to_end() {
    let (src, input) = image_dit::klein_fixture();
    let pool = sched::Pool::new(&[0, 1, 2, 3, 4, 5, 6, 7], Duration::from_millis(2)).unwrap();
    let cfg = FastConfig {
        chunk1: 32,
        chunk2: 32,
        ..Default::default()
    };
    let mut model = FastModel::from_source(&src, &pool, cfg).unwrap();
    let mut reference = RefModel::from_source(&src, 8).unwrap();
    drop(src);
    let (dec, _) = image_vae::decoder::synthetic_decoder(1024);
    let run = |metal: bool, dit: &mut dyn FnMut() -> Vec<f32>| {
        let start = Instant::now();
        let v = dit();
        let elapsed = start.elapsed().as_secs_f64();
        let tokens: Vec<_> = input
            .img
            .iter()
            .zip(&v)
            .map(|(x, y)| x - input.timestep * y)
            .collect();
        let z = latent::tokens_to_nchw(&tokens, 128, 64, 64).unwrap();
        let z = latent::diffusion_to_vae_latents(&z, 128, 64, 64).unwrap();
        let vae = Instant::now();
        let y = if metal {
            dec.decode_metal(&z, 128, 64, 64, 8)
        } else {
            dec.decode_cpu(&z, 128, 64, 64, 8)
        }
        .unwrap();
        eprintln!(
            "Metal={metal} DiT={elapsed:.4}s VAE={:.4}s total={:.4}s",
            vae.elapsed().as_secs_f64(),
            start.elapsed().as_secs_f64()
        );
        (v, y)
    };
    let (v, y) = run(true, &mut || model.forward_metal(&input).unwrap());
    let (a, b) = run(false, &mut || reference.forward(&input));
    let dit = psnr(&a, &v);
    let rgb = psnr(&b, &y);
    eprintln!("Klein 1024 PSNR DiT={dit:.2} RGB={rgb:.2}");
    assert!(dit >= 48. && rgb >= 48.);
}
