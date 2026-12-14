//! Standalone live-device tests. See docs/lab-notes/TRIPLE-SILICON-EXECUTION.md.
use gguf::Gguf;
use kernels_sys::{self as cpu, QType};
use oxn::{device::Device, linear::*, wfmt::*, *};
use sched::Pool;
use std::time::{Duration, Instant};
type R<T> = Result<T, String>;

#[cfg(feature = "x-elite")]
const CPUS: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
#[cfg(not(feature = "x-elite"))]
const CPUS: &[usize] = &[0, 1, 2, 3, 4, 5];
const NPU_CORE: usize = CPUS.len();
const GPU_CORE: usize = NPU_CORE + 1;

// Odd sample count gives a measured median at integer nanosecond precision.
const CAPTURE_ROWS: usize = 31;
const HEAD_WIDTH: usize = 2048;

fn device() -> R<Device> {
    let d = Device::open(1)?;
    if d.vtcm_bytes() < 8 << 20 {
        return Err("need 8 MiB VTCM".into());
    }
    Ok(d)
}

fn context() -> R<NpuCtx> {
    NpuCtx::new(
        Box::new(device()?),
        NpuConfig {
            budget_bytes: 768 << 20,
            kc_max: 0,
            ycol: true,
            pack_threads: CPUS.len(),
            cpu_rows_pct: 0,
            weights: WFmt::W8,
            // A 96 MiB blob rounds up to a 128 MiB mapping. On X1E80100
            // those mappings exhausted the session before the full Qwen
            // head fit. Eight 64 MiB slabs fit with command slots to spare.
            max_blob_bytes: if cfg!(feature = "x-elite") { 64 } else { 96 } << 20,
            audit: false,
            act_bytes: 2 << 20,
            out_bytes: 16 << 20,
        },
    )
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn us(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e6
}

fn input(m: usize, k: usize) -> Vec<f32> {
    let mut state = 42u32;
    (0..m * k)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 8388608. - 1.
        })
        .collect()
}

use oxe_gpu as adreno;
mod projection;
mod reference;
mod schedule;
mod strict;
mod target;
use model::vk_attn::VkGqaAttn;
use projection::{act, read, top, Matrix};
use qwen4exp::vk_qsa::Qwen4VkQsa;
use schedule::Worker;

fn compare(label: &str, a: &[f32], b: &[f32], stride: usize) -> R<()> {
    if a.len() != b.len() || a.is_empty() || !a.len().is_multiple_of(stride) {
        return Err("shape mismatch".into());
    }
    let mut max = 0;
    let mut exact = 0;
    let mut abs = 0f32;
    for (&x, &y) in a.iter().zip(b) {
        if !x.is_finite() || !y.is_finite() {
            return Err("nonfinite".into());
        }
        exact += usize::from(x.to_bits() == y.to_bits());
        let key = |x: f32| {
            if x.is_sign_negative() {
                !x.to_bits()
            } else {
                x.to_bits() ^ 0x80000000
            }
        };
        max = max.max(key(x).abs_diff(key(y)));
        abs = abs.max((x - y).abs());
    }
    let wins = a
        .chunks_exact(stride)
        .zip(b.chunks_exact(stride))
        .filter(|(x, y)| top(x) == top(y))
        .count();
    println!(
        "{label} bits={exact}/{} maxULP={max} maxAbs={abs:e} top={wins}/{}",
        a.len(),
        a.len() / stride
    );
    Ok(())
}

fn half(x: &[f32]) -> Vec<u16> {
    let mut out = vec![0; x.len()];
    cpu::f32_to_f16(x, &mut out);
    out
}

fn q8(x: &[f32]) -> Vec<u8> {
    let mut out = vec![0; x.len() / 32 * 34];
    for (src, dst) in x.chunks_exact(256).zip(out.chunks_exact_mut(272)) {
        cpu::quantize_act(cpu::ActType::Q8_0, src, dst);
    }
    out
}

fn bench(g: &Gguf, qwen: bool, p: &Pool, head: bool) -> R<()> {
    let (o, ty, id) = if head {
        (if qwen { 248320 } else { 130560 }, QType::Q6K, 14)
    } else if qwen {
        (8192, QType::Q8_0, 8)
    } else {
        (4096, QType::Q4K, 12)
    };
    let name = if head {
        "output.weight"
    } else {
        "blk.3.attn_q.weight"
    };
    let t = g.header.tensor(name).ok_or(name)?;
    if t.shape != [2048, o as u64] || t.ty.0 != id {
        return Err("wrong projection".into());
    }
    let w = Matrix::pack(g.tensor_data(t), ty, 2048, o)?;
    let mut ctx = context()?.with_pack_cpus(p.cpus());
    let lin = ctx
        .add_linear_w8a8_rows(name, &w, 1024, false, false)?
        .ok_or("placement")?;
    let shapes = if head {
        &[(16, 16384)][..]
    } else {
        &[(32, 1024), (8, 4096), (16, 4096), (16, 16384)]
    };
    for &(m, n) in shapes {
        println!("qwen={qwen} {name} m={m} kv={n}");
        let x = input(m, 2048);
        let mut cy = vec![0.; m * o];
        let mut ny = cy.clone();
        let mut gy = vec![0.; m * 4096];
        let q = input(m, 4096);
        let d = if qwen { 256 } else { 128 };
        let kv = input(4 * n, d);
        let (k, v) = kv.split_at(2 * n * d);
        let mut gpu: Box<dyn FnMut() -> R<()> + Send + '_> = if qwen {
            let mut vk = Qwen4VkQsa::open()?;
            let (k, v) = (q8(k), q8(v));
            let out = &mut gy;
            let query = &q;
            Box::new(move || vk.run_qsa(m, 16, 2, n, query, &k, &v, None, n - m, 0.0625, out))
        } else {
            let mut vk = VkGqaAttn::open()?;
            let (k, v) = (half(k), half(v));
            let out = &mut gy;
            let query = &q;
            // SAFETY: fixed D=128, 32 query heads and two complete contiguous KV heads.
            // Each transposed V row has n elements. Buffers live through synchronous wait.
            Box::new(move || unsafe {
                vk.run_gqa_f16_vt(
                    m,
                    32,
                    2,
                    n,
                    n - m,
                    1. / 128f32.sqrt(),
                    query.as_ptr(),
                    k.as_ptr(),
                    n * 128,
                    v.as_ptr(),
                    n,
                    out.as_mut_ptr(),
                )
            })
        };
        ctx.reset_step_stats();
        std::thread::scope(|s| -> R<()> {
            let mut cpu = || w.project(p, &x, &mut cy);
            let gpu = Worker::new(s, GPU_CORE, move |()| gpu());
            let context = &mut ctx;
            let linear = &lin;
            let src = &x;
            let dst = &mut ny;
            let npu = Worker::new(s, NPU_CORE, move |()| {
                read(context.run(linear, &act(context, src, 2048)?)?, dst);
                Ok(())
            });
            let mut runs = [const { Vec::new() }; 8];
            for i in 0..25 {
                for j in 0..7 {
                    let mask = (j + i) % 7 + 1;
                    let row = schedule::run(mask as u8, &mut cpu, &npu, &gpu)?;
                    if i >= 4 {
                        runs[mask].push(row)
                    }
                }
            }
            for (mask, rows) in runs.iter().enumerate().skip(1) {
                print!("{mask}");
                for i in 0..5 {
                    print!(" {:.2}", median(rows.iter().map(|r| r[i]).collect()))
                }
                println!();
            }
            Ok(())
        })?;
        let stats = ctx.stats();
        println!(
            "rpc_calls={} dsp_us={} hmx_cycles={} weight_bytes={} dma_bytes={}",
            stats.calls,
            stats.dsp_us,
            stats.hmx_pcycles,
            stats.weights_bytes,
            stats.allocated_bytes
        );
        if stats.calls == 0 {
            return Err("no DSP calls".into());
        }
        compare("hmx", &cy, &ny, o)?;
        let reference = if qwen {
            reference::qwen
        } else {
            reference::mini
        };
        compare("vk", &reference(m, n, &q, k, v), &gy, d)?;
        if gy.iter().any(|a| !a.is_finite()) || gy.iter().all(|&a| a == 0.) {
            return Err("bad gpu output".into());
        }
    }
    Ok(())
}

fn main() -> R<()> {
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--draft-v1")) {
        return strict::serve();
    }
    if std::env::var("OXE_TRIPLE_SILICON").as_deref() != Ok("1") {
        return Err("set OXE_TRIPLE_SILICON=1 for live lab".into());
    }
    let args: Vec<_> = std::env::args().collect();
    if args.get(1).is_some_and(|v| v == "suffix-check") {
        return strict::suffix::check();
    }
    if args.len() == 4 && matches!(args[1].as_str(), "head-mini" | "head-qwen") {
        return strict::live(&args[2], args[1] == "head-qwen", false, Some(&args[3]));
    }
    if args.len() != 3 {
        return Err("usage: triple suffix-check | triple MINI QWEN_SHARD1 | triple decode|conflict MINI | triple qwen QWEN_SHARD1 | triple head-mini|head-qwen MODEL NEW_DIR".into());
    }
    println!("cpu={CPUS:?} npu={NPU_CORE} gpu={GPU_CORE}");
    let mut dev = device()?;
    let mut samples = vec![];
    for i in 0..505 {
        let t = Instant::now();
        if !dev.has_attn() {
            return Err("INFO missing attention capability".into());
        }
        if i >= 4 {
            samples.push(us(t))
        }
    }
    println!("INFO {:.2}", median(samples));
    dev.close()?;
    if matches!(args[1].as_str(), "decode" | "conflict" | "qwen") {
        return strict::live(&args[2], args[1] == "qwen", args[1] == "conflict", None);
    }
    let p = Pool::new(CPUS, Duration::from_millis(1)).map_err(|e| e.to_string())?;
    for (i, path) in args.iter().skip(1).enumerate() {
        let g = Gguf::open(path).map_err(|e| e.to_string())?;
        bench(&g, i == 1, &p, false)?;
        bench(&g, i == 1, &p, true)?;
    }
    Ok(())
}
