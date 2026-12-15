use half::slice::HalfFloatSliceExt;
use oxe_ane::{drm::Device, emu::Emu, f16, AneBackend, Chip, Program};
use serde_json::{json, Value};
use std::{io, time::Instant};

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
    Ok(stats(us, flops))
}

fn stats(mut us: Vec<f64>, flops: usize) -> Value {
    let count = us.len();
    let mean = us.iter().sum::<f64>() / count as f64;
    us.sort_by(f64::total_cmp);
    json!({
        "calls": count, "mean_us": mean,
        "median_us": (us[(count-1)/2]+us[count/2])/2.,
        "p95_us": us[(95*count).div_ceil(100)-1],
        "gflops": flops as f64/mean/1000.
    })
}

struct Projection {
    x: Vec<f16>,
    w: Vec<f16>,
    program: Program,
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
        let program = Program::h14(m, d, &w)?;
        Ok(Self { x, w, program })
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
    let mut emu = vec![f16::NAN; p.x.len()];
    Emu.gemm(&p.program, &p.x, &mut emu)?;
    assert_eq!(reference, emu);
    let mut y = vec![f16::NAN; p.x.len()];
    device.gemm(&p.program, &p.x, &mut y)?;
    let accuracy = errors(&y, &emu);
    eprintln!("M={m} D={d} {accuracy}");
    assert!(accuracy["rel_rmse"].as_f64().unwrap() < 0.001);
    let mut result = json!({
        "m": m, "d": d, "integer": integer,
        "ane_vs_emu": accuracy
    });
    if integer {
        assert_eq!(result["ane_vs_emu"]["exact"], m * d)
    }
    let mut observed = y.clone();
    let calls = 100;
    result["ane"] = time(calls, flops, || {
        device.gemm(&p.program, &p.x, &mut observed)?;
        assert!(observed.reinterpret_cast() == y.reinterpret_cast());
        Ok(())
    })?;
    // Match the old packed-input to readable-output dispatch interval.
    let mut dispatch = Vec::with_capacity(calls);
    for _ in 0..calls {
        let mut start = None;
        let end = device.with_surfaces(
            &p.program,
            1,
            |input| {
                p.program.pack_input(&p.x, input)?;
                start = Some(Instant::now());
                Ok(())
            },
            |output| {
                let end = Instant::now();
                p.program.unpack_output(output, &mut observed)?;
                Ok(end)
            },
        )?;
        assert!(observed.reinterpret_cast() == y.reinterpret_cast());
        dispatch.push(end.duration_since(start.unwrap()).as_secs_f64() * 1e6);
    }
    result["dispatch"] = stats(dispatch, flops);
    result["cpu"] = time(5, flops, || {
        cpu(&x, &w, d, &mut full);
        std::hint::black_box(&full);
        Ok(())
    })?;
    #[cfg(feature = "bench-vulkan")]
    {
        let mut a = x;
        a.resize(256 * d, 0.);
        let wt: Vec<_> = (0..d * d).map(|i| w[(i % d) * d + i / d]).collect();
        let gpu = || {
            oxe_gpu::image::project(&a, &wt, d, d)
                .ok_or_else(|| io::Error::other("Vulkan projection unavailable"))
        };
        let mut gpu_out = vec![f16::NAN; m * d];
        round(&gpu()?[..m * d], &mut gpu_out);
        result["gpu_vs_full"] = errors(&gpu_out, &reference);
        assert_eq!(gpu_out, reference);
        result["gpu_padded_m256"] = time(5, flops, || {
            std::hint::black_box(gpu()?);
            Ok(())
        })?;
        if m == 256 && d >= 1024 {
            // Balance useful work using the measured standalone means.
            let count = (result["gpu_padded_m256"]["mean_us"].as_f64().unwrap()
                / result["ane"]["mean_us"].as_f64().unwrap())
            .round()
            .clamp(1., 128.) as usize;
            result["ane_calls_per_gpu"] = json!(count);
            let gpu_checked = || -> io::Result<()> {
                let mut out = vec![f16::ZERO; m * d];
                round(&gpu()?, &mut out);
                assert!(out.reinterpret_cast() == gpu_out.reinterpret_cast());
                Ok(())
            };
            let mut ane = || -> io::Result<()> {
                for _ in 0..count {
                    device.gemm(&p.program, &p.x, &mut observed)?;
                    assert!(observed.reinterpret_cast() == y.reinterpret_cast());
                }
                Ok(())
            };
            result["serial"] = time(10, (count + 1) * flops, || {
                ane()?;
                gpu_checked()
            })?;
            result["concurrent"] = time(10, (count + 1) * flops, || {
                std::thread::scope(|scope| {
                    let task = scope.spawn(gpu_checked);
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
    let mut rows = vec![measure(&mut device, 8, 256, true)?];
    for d in [256, 512, 1024, 2048] {
        if d == 2048 {
            rows.push(measure(&mut device, 7, d, false)?);
        }
        for m in [8, 32, 64, 256] {
            rows.push(measure(&mut device, m, d, false)?);
        }
    }
    println!("{}", serde_json::to_string_pretty(&rows)?);
    Ok(())
}
