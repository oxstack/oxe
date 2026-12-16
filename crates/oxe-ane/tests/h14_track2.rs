//! Synthetic, resident, single-thread latency experiment. No model routing.
#![cfg(target_os = "linux")]
use oxe_ane::{
    drm::{Device, Projection, ResidentGraph},
    f16,
    graph::{Graph, Output},
    Chip,
};
use std::{hint::black_box, io, time::Instant};

struct Samples(u32);
impl Samples {
    fn values(&mut self, n: usize, scale: f32) -> Vec<f16> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
                f16::from_f32(((self.0 >> 16) as f32 - 32768.) * scale / 32768.)
            })
            .collect()
    }
}

// CPU weights are widened before timing. Vectorize across the eight rows.
#[inline(never)]
fn project(x: &[f32], w: &[f32]) -> Vec<f32> {
    let k = x.len() / 8;
    let n = w.len() / k;
    let mut xt = vec![[0.; 8]; k];
    for (i, v) in xt.iter_mut().enumerate() {
        for r in 0..8 {
            v[r] = x[r * k + i];
        }
    }
    let mut y = vec![0.; 8 * n];
    for (c, col) in w.chunks_exact(k).enumerate() {
        let mut sum = [0f32; 8];
        for (&a, v) in col.iter().zip(&xt) {
            for r in 0..8 {
                sum[r] = a.mul_add(v[r], sum[r]);
            }
        }
        for r in 0..8 {
            y[r * n + c] = sum[r];
        }
    }
    y
}

fn median(mut run: impl FnMut() -> io::Result<Vec<f32>>) -> io::Result<(f64, Vec<f32>)> {
    let mut y = run()?;
    let mut times = Vec::new();
    for _ in 0..11 {
        let start = Instant::now();
        y = black_box(run()?);
        times.push(start.elapsed());
    }
    times.sort();
    Ok((times[5].as_secs_f64() * 1000., y))
}
fn report(y: &[f32], cpu: &[f32]) {
    assert_eq!(y.len(), cpu.len());
    let (mut max, mut err, mut norm, mut exact) = (0f32, 0f64, 0f64, 0);
    for (&a, &b) in y.iter().zip(cpu) {
        let e = (a - b).abs();
        max = max.max(e);
        err += f64::from(e).powi(2);
        norm += f64::from(b).powi(2);
        exact += usize::from(a == f16::from_f32(b).to_f32());
    }
    let rel = (err / norm).sqrt();
    println!("max={max} rel={rel} rounded={exact}/{}", y.len());
    assert!(rel < 0.01);
}
fn widen(w: &[f16]) -> Vec<f32> {
    w.iter().map(|v| v.to_f32()).collect()
}

#[test]
#[ignore = "requires live H14 Aurora with room for resident weights"]
fn dense() -> io::Result<()> {
    let dev = Device::open(Chip::H14)?;
    let mut rng = Samples(739);
    for (d, h, tile) in [(2048, 4608, 0), (2048, 8192, 1024), (3072, 10752, 512)] {
        let x = rng.values(8 * d, 1.);
        let xf = widen(&x);
        let gate = rng.values(h * d, 3. / (d as f32).sqrt());
        if tile == 0 {
            let mut p = Projection::load(&dev, 8, d, h, &gate)?;
            let w = widen(&gate);
            let (cpu, reference) = median(|| Ok(project(&xf, &w)))?;
            let (ane, y) = median(|| {
                let mut y = vec![0.; 8 * h];
                p.run(&xf, &mut y)?;
                Ok(y)
            })?;
            println!("QKV {cpu} CPU {ane} ANE mapped {}", p.mapped_bytes());
            report(&y, &reference);
            continue;
        }
        let up = rng.values(h * d, 3. / (d as f32).sqrt());
        let down = rng.values(h * d, 3. / (h as f32).sqrt());
        let mut graphs = Vec::new();
        for i in (0..h).step_by(tile) {
            let slice = i * d..(i + tile) * d;
            let dw: Vec<_> = down
                .chunks_exact(h)
                .flat_map(|r| r[i..i + tile].iter().copied())
                .collect();
            let g = Graph::compile(
                Chip::H14,
                d,
                tile,
                Output::Down,
                &[&gate[slice.clone()], &up[slice], &dw],
            )?;
            graphs.push(ResidentGraph::load(&dev, &g)?);
        }
        println!(
            "mapped {}",
            graphs
                .iter()
                .map(ResidentGraph::mapped_bytes)
                .sum::<usize>()
        );
        let (ane, y) = median(|| {
            let mut sum = vec![0.; 8 * d];
            let mut partial = vec![f16::ZERO; 8 * d];
            for r in &mut graphs {
                r.run(&x, &mut partial)?;
                for (s, v) in sum.iter_mut().zip(&partial) {
                    *s += v.to_f32();
                }
            }
            Ok(sum)
        })?;
        let gate = widen(&gate);
        let up = widen(&up);
        let down = widen(&down);
        let (cpu, reference) = median(|| {
            let mut a = project(&xf, &gate);
            let b = project(&xf, &up);
            for (v, u) in a.iter_mut().zip(b) {
                *v = *v / (1. + (-*v).exp()) * u;
            }
            Ok(project(&a, &down))
        })?;
        println!("FFN {d} {h} {cpu} CPU {ane} ANE {} graphs", graphs.len());
        report(&y, &reference);
    }
    for line in std::fs::read_to_string("/proc/self/status")?
        .lines()
        .filter(|s| s.starts_with("VmHWM") || s.starts_with("VmSwap"))
    {
        println!("{line}");
    }
    Ok(())
}
