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

use image_dit::fast_model::resident::{allocated_bytes, ResidentKlein};

#[test]
#[ignore = "physical 1024-square FP32 reference"]
fn resident_parity() {
    let (src, input) = image_dit::klein_full_fixture();
    let pool = sched::Pool::new(&[0, 1, 2, 3, 4, 5, 6, 7], Duration::from_millis(2)).unwrap();
    let mut gpu = ResidentKlein::from_source(&src, &pool).unwrap();
    let start = Instant::now();
    let y = gpu.step(&input).unwrap();
    eprintln!("resident step {:?}", start.elapsed());
    let bytes = allocated_bytes();
    let replay = gpu.step(&input).unwrap();
    assert!(replay == y);
    assert_eq!(bytes, allocated_bytes());
    drop(gpu);
    let mut reference = RefModel::from_source(&src, 8).unwrap();
    drop(src);
    let x = reference.forward(&input);
    let peak = x
        .iter()
        .zip(&y)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max);
    let dot = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum::<f64>()
    };
    let cosine = dot(&x, &y) / (dot(&x, &x) * dot(&y, &y)).sqrt();
    let db = psnr(&x, &y);
    eprintln!("DiT PSNR={db:.4} max={peak:.7} cosine={cosine:.9} growth=0 B");
    assert!(db >= 48. && peak < 0.01 && cosine >= 0.9999);
}

#[test]
#[ignore = "full synthetic Klein 4B, requires 48 GiB unified memory"]
fn resident_full_abba() {
    let (src, mut input) = image_dit::klein_full_fixture();
    let pool = sched::Pool::new(&[0, 1, 2, 3, 4, 5, 6, 7], Duration::from_millis(2)).unwrap();
    let mut gpu = ResidentKlein::from_source(&src, &pool).unwrap();
    let cfg = FastConfig {
        chunk1: 32,
        chunk2: 32,
        ..Default::default()
    };
    let mut baseline = FastModel::from_source(&src, &pool, cfg).unwrap();
    drop(src);
    let sigmas = image_flow::schedule::flux2_sigmas(4, 4096);
    let initial = input.img.clone();
    let mut results = [None, None];
    for resident in [false, true, true, false] {
        input.img.clone_from(&initial);
        let bytes = allocated_bytes();
        let start = Instant::now();
        for pair in sigmas.windows(2) {
            input.timestep = pair[0];
            let t = Instant::now();
            let v = if resident {
                gpu.step(&input).unwrap()
            } else {
                baseline.forward_metal(&input).unwrap()
            };
            eprintln!(
                "resident={resident} step {:.3} ms",
                t.elapsed().as_secs_f64() * 1000.
            );
            for (x, v) in input.img.iter_mut().zip(v) {
                *x += (pair[1] - pair[0]) * v;
            }
        }
        eprintln!(
            "resident={resident} 4 steps {:.5} s growth={} B",
            start.elapsed().as_secs_f64(),
            allocated_bytes() as i64 - bytes as i64
        );
        let slot = &mut results[usize::from(resident)];
        if let Some(prev) = slot {
            assert!(*prev == input.img);
            if resident {
                assert_eq!(bytes, allocated_bytes())
            }
        }
        *slot = Some(input.img.clone());
    }
    eprintln!(
        "trajectory PSNR vs baseline {:.3}",
        psnr(results[0].as_ref().unwrap(), results[1].as_ref().unwrap())
    );
}

/// Run alone so the device allocation counter measures only this plan.
/// Log little-endian FP32 digests for comparison with a separate control build.
#[test]
#[ignore = "64 full-size resident Klein and VAE cycles on Apple Silicon"]
fn resident_tile_replay() {
    use sha2::{Digest, Sha256};

    fn replay(label: &str, mut run: impl FnMut() -> Vec<f32>) {
        let expected = run();
        let bytes = allocated_bytes();
        assert!(expected.iter().all(|x| x.is_finite()));
        let mut hash = Sha256::new();
        for value in &expected {
            hash.update(value.to_le_bytes());
        }
        eprintln!("{label} sha256={:x}", hash.finalize());
        for cycle in 1..=64 {
            let start = Instant::now();
            let actual = run();
            let elapsed = start.elapsed();
            assert_eq!(allocated_bytes(), bytes, "{label} cycle {cycle}");
            assert_eq!(actual.len(), expected.len());
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "{label} cycle {cycle}"
            );
            eprintln!("{label} cycle={cycle} elapsed={elapsed:?} growth=0 B");
        }
    }

    {
        let (src, input) = image_dit::klein_full_fixture();
        let pool = sched::Pool::new(&[0, 1, 2, 3, 4, 5, 6, 7], Duration::from_millis(2)).unwrap();
        let mut model = ResidentKlein::from_source(&src, &pool).unwrap();
        drop(src);
        replay("Klein", || model.step(&input).unwrap());
    }
    let (decoder, z) = image_vae::decoder::synthetic_decoder(1024);
    let mut decode = decoder.resident_metal().unwrap();
    replay("VAE", || decode(&z).unwrap());
}

/// Run in separate processes with the 32 and 64 tiles in ABBA order.
/// Compare the digest across all arms, including the final Euler update.
#[test]
#[ignore = "full-size seeded Klein trajectory on Apple Silicon"]
fn resident_projection_trajectory() {
    use sha2::{Digest, Sha256};

    let (src, mut input) = image_dit::klein_full_fixture();
    let pool = sched::Pool::new(&[0, 1, 2, 3, 4, 5, 6, 7], Duration::from_millis(2)).unwrap();
    let mut gpu = ResidentKlein::from_source(&src, &pool).unwrap();
    drop(src);
    let (decoder, _) = image_vae::decoder::synthetic_decoder(1024);
    let mut decode = decoder.resident_metal().unwrap();
    let sigmas = image_flow::schedule::flux2_sigmas(4, 4096);
    let bytes = allocated_bytes();
    let start = Instant::now();
    for pair in sigmas.windows(2) {
        input.timestep = pair[0];
        let v = gpu.step(&input).unwrap();
        assert_eq!(v.len(), input.img.len());
        for (x, v) in input.img.iter_mut().zip(v) {
            *x += (pair[1] - pair[0]) * v;
        }
        assert_eq!(bytes, allocated_bytes());
    }
    let dit = start.elapsed();
    let z = latent::tokens_to_nchw(&input.img, 128, 64, 64).unwrap();
    let z = latent::diffusion_to_vae_latents(&z, 128, 64, 64).unwrap();
    let vae = Instant::now();
    let rgb = decode(&z).unwrap();
    let elapsed = start.elapsed();
    let decode_time = vae.elapsed();
    assert_eq!(bytes, allocated_bytes());
    assert_eq!(rgb.len(), 1024 * 1024 * 3);
    for (name, values) in [("latent", input.img), ("rgb", rgb)] {
        let mut hash = Sha256::new();
        for value in values {
            assert!(value.is_finite());
            hash.update(value.to_le_bytes());
        }
        eprintln!("{name} sha256={:x}", hash.finalize());
    }
    eprintln!("trajectory {elapsed:?} dit={dit:?} vae={decode_time:?} growth=0 B");
}
