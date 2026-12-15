use oxe_ane::{drm::Device, emu::Emu, f16, AneBackend, Chip, Program};
use serde_json::{json, Value};
use std::{io, time::Instant};

const D: usize = 256;

fn errors(y: &[f16], reference: &[f16]) -> Value {
    assert_eq!(y.len(), reference.len());
    let (mut peak, mut sq, mut power, mut exact) = (0f64, 0., 0., 0usize);
    for (&v, &r) in y.iter().zip(reference) {
        assert!(v.is_finite() && r.is_finite());
        exact += usize::from(v.to_bits() == r.to_bits());
        let diff = v.to_f64() - r.to_f64();
        peak = peak.max(diff.abs());
        sq += diff * diff;
        power += r.to_f64().powi(2);
    }
    assert!(power > 0.);
    json!({
        "max_abs_err": peak, "rel_rmse": (sq/power).sqrt(),
        "exact": exact, "bit_match_rate": exact as f64/y.len() as f64
    })
}

fn time(count: usize, flops: usize, mut op: impl FnMut() -> io::Result<()>) -> io::Result<Value> {
    let mut us = Vec::with_capacity(count);
    for _ in 0..count {
        let t = Instant::now();
        op()?;
        us.push(t.elapsed().as_secs_f64() * 1e6);
    }
    let mean = us.iter().sum::<f64>() / count as f64;
    us.sort_by(f64::total_cmp);
    Ok(json!({
        "calls": count, "mean_us": mean,
        "median_us": (us[(count-1)/2]+us[count/2])/2.,
        "p95_us": us[(95*count).div_ceil(100)-1],
        "gflops": flops as f64/mean/1000.
    }))
}

// Fixed benchmark shapes only. Stream tiles through the one-entry device cache.
// Each tile runs all rows before switching programs.
struct Projection {
    m: usize,
    d: usize,
    x: Vec<f16>,
    w: Vec<f16>,
    tiles: Vec<Program>,
}
impl Projection {
    fn new(m: usize, d: usize, integer: bool) -> io::Result<Self> {
        assert!(matches!(d, 256 | 512 | 1024 | 2048) && (1..=256).contains(&m));
        let mut seed = 739u32;
        let mut draw = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            f16::from_f32(if integer {
                (seed >> 30) as f32 - 1.
            } else {
                (seed >> 8) as f32 / 8388608. - 1.
            })
        };
        let x = (0..m * d).map(|_| draw()).collect();
        let w: Vec<_> = (0..d * d).map(|_| draw()).collect();
        let mut tiles = vec![];
        for panel in w.chunks_exact(D * d) {
            for j in (0..d).step_by(D) {
                let b: Vec<_> = panel
                    .chunks_exact(d)
                    .flat_map(|r| r[j..j + D].iter().copied())
                    .collect();
                tiles.push(Program::new(Chip::H14, D, D, &b)?);
            }
        }
        Ok(Self { m, d, x, w, tiles })
    }

    fn project(&self, b: &mut impl AneBackend, y: &mut [f16]) -> io::Result<()> {
        let d = self.d;
        if d == D {
            return b.gemm(&self.tiles[0], &self.x, y);
        }
        let mut x = vec![f16::ZERO; self.m * D];
        let mut partial = x.clone();
        let mut sum = vec![0f32; y.len()];
        for (i, panel) in self.tiles.chunks_exact(d / D).enumerate() {
            for (dst, row) in x
                .as_chunks_mut::<D>()
                .0
                .iter_mut()
                .zip(self.x.chunks_exact(d))
            {
                dst.copy_from_slice(&row[i * D..][..D]);
            }
            for (j, p) in panel.iter().enumerate() {
                b.gemm(p, &x, &mut partial)?;
                for (dst, row) in sum.chunks_exact_mut(d).zip(partial.as_chunks::<D>().0) {
                    for (s, v) in dst[j * D..].iter_mut().zip(row) {
                        *s += v.to_f32()
                    }
                }
            }
        }
        round(&sum, y);
        Ok(())
    }
}

fn round(x: &[f32], y: &mut [f16]) {
    assert_eq!(x.len(), y.len());
    for (s, v) in x.iter().zip(y) {
        *v = f16::from_f32(*s)
    }
}

fn cpu(x: &[f32], w: &[f32], d: usize, out: &mut [f32]) {
    for (a, row) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        row.fill(0.);
        for (&v, b) in a.iter().zip(w.chunks_exact(d)) {
            for (s, &weight) in row.iter_mut().zip(b) {
                *s += v * weight
            }
        }
    }
}

fn measure(device: &mut Device, m: usize, d: usize, integer: bool) -> io::Result<Value> {
    let p = Projection::new(m, d, integer)?;
    let flops = 2 * m * d * d;
    let widen = |a: &[f16]| a.iter().map(|v| v.to_f32()).collect::<Vec<_>>();
    let x = widen(&p.x);
    let w = widen(&p.w);
    let mut full = vec![0.; m * d];
    cpu(&x, &w, d, &mut full);
    let mut reference = vec![f16::ZERO; m * d];
    round(&full, &mut reference);
    let mut emu = reference.clone();
    p.project(&mut Emu, &mut emu)?;
    if d == D {
        assert_eq!(reference, emu)
    }
    let mut y = vec![f16::NAN; m * d];
    p.project(device, &mut y)?;
    let mut result = json!({
        "m": m, "d": d, "integer": integer,
        "ane_vs_emu": errors(&y,&emu), "ane_vs_full": errors(&y,&reference)
    });
    if integer {
        assert_eq!(result["ane_vs_emu"]["exact"], m * d)
    }
    let mut observed = y.clone();
    let calls = if m == 8 && d == D { 100 } else { 5 };
    result["ane"] = time(calls, flops, || {
        p.project(device, &mut observed)?;
        assert_eq!(observed, y);
        Ok(())
    })?;
    result["cpu"] = time(5, flops, || {
        cpu(&x, &w, d, &mut full);
        std::hint::black_box(&full);
        Ok(())
    })?;
    if integer {
        let tile = &p.tiles[0];
        let mut dispatch = vec![];
        for _ in 0..100 {
            let mut start = None;
            let t = device.with_surfaces(
                tile,
                1,
                |s| {
                    tile.pack_input(&p.x[..D], s)?;
                    start = Some(Instant::now());
                    Ok(())
                },
                |s| {
                    let t = Instant::now();
                    tile.unpack_output(s, &mut observed[..D])?;
                    Ok(t)
                },
            )?;
            assert_eq!(observed[..D], y[..D]);
            dispatch.push(t.duration_since(start.unwrap()).as_secs_f64() * 1e6);
        }
        result["dispatch_us"] = json!(dispatch);
        result["repeat_16"] = match device.repeat(tile, &p.x[..D], &mut observed[..D], 16) {
            Err(e) if e.kind() == io::ErrorKind::Unsupported => json!("unsupported"),
            Err(e) => return Err(e),
            Ok(()) => {
                assert_eq!(observed[..D], y[..D]);
                // Legacy drivers may silently ignore the repeat field.
                json!("accepted, execution count unverified")
            }
        };
    }
    #[cfg(feature = "bench-vulkan")]
    {
        let mut a = x;
        a.resize(256 * d, 0.);
        let wt: Vec<_> = (0..d * d).map(|i| w[(i % d) * d + i / d]).collect();
        let gpu = || {
            oxe_gpu::image::project(&a, &wt, d, d)
                .ok_or_else(|| io::Error::other("Vulkan projection unavailable"))
        };
        round(&gpu()?[..m * d], &mut observed);
        result["gpu_vs_full"] = errors(&observed, &reference);
        result["gpu_padded_m256"] = time(5, flops, || {
            std::hint::black_box(gpu()?);
            Ok(())
        })?;
        if m == 256 && d == D {
            // Balance one resident ANE sweep against several synchronous GPU calls.
            let batch = || -> io::Result<()> {
                let mut out = vec![f16::ZERO; m * d];
                for _ in 0..8 {
                    round(&gpu()?, &mut out);
                    assert_eq!(out, reference);
                }
                Ok(())
            };
            let mut ane = || -> io::Result<()> {
                p.project(device, &mut observed)?;
                assert_eq!(observed, y);
                Ok(())
            };
            result["serial_ane1_gpu8"] = time(10, 9 * flops, || {
                ane()?;
                batch()
            })?;
            result["concurrent_ane1_gpu8"] = time(10, 9 * flops, || {
                std::thread::scope(|scope| {
                    let task = scope.spawn(batch);
                    ane()?;
                    task.join().unwrap()
                })
            })?;
        }
    }
    Ok(result)
}

pub fn run() -> io::Result<()> {
    let mut device = Device::open(Chip::H14)?;
    let mut rows = vec![measure(&mut device, 8, D, true)?];
    for d in [256, 512, 1024] {
        for m in [8, 32, 64, 256] {
            eprintln!("M={m} D={d}");
            rows.push(measure(&mut device, m, d, false)?);
        }
    }
    rows.push(measure(&mut device, 7, 2048, false)?);
    println!("{}", serde_json::to_string_pretty(&rows)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tile_order_and_reduction() {
        let p = Projection::new(3, 512, true).unwrap();
        let mut tiled = vec![f16::NAN; 3 * 512];
        p.project(&mut Emu, &mut tiled).unwrap();
        let mut sum = vec![0.; tiled.len()];
        cpu(
            &p.x.iter().map(|x| x.to_f32()).collect::<Vec<_>>(),
            &p.w.iter().map(|w| w.to_f32()).collect::<Vec<_>>(),
            512,
            &mut sum,
        );
        let mut expected = vec![f16::ZERO; tiled.len()];
        round(&sum, &mut expected);
        assert_eq!(errors(&tiled, &expected)["exact"], tiled.len());
    }
}
