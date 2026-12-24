//! Teacher-forced Nanbeige control. Run the CPU and GPU separately to avoid
//! simultaneous weight residency. Rows on disk are little endian binary32.
//! The CPU creates a new file and the GPU replays it. No state enters a
//! serving engine. See the V011 lab note for mode definitions and timing.
use model::engine::{Engine, EngineConfig, EngineOptions, KvType};
use oxe_gpu::resident;
use std::{
    fs::File,
    io::{BufWriter, Read, Write},
    path::Path,
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CTX: usize = 2560;
const VOCAB: usize = 166144;
const D: usize = 3072;

fn best(row: &[f32]) -> usize {
    assert!(row.iter().all(|x| x.is_finite()));
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .unwrap()
        .0
}

fn kl(x: &[f32], y: &[f32]) -> f64 {
    assert_eq!(x.len(), y.len());
    let log_z = |r: &[f32]| {
        let max = f64::from(r[best(r)]);
        max + r
            .iter()
            .map(|&v| (f64::from(v) - max).exp())
            .sum::<f64>()
            .ln()
    };
    let (a, b) = (log_z(x), log_z(y));
    x.iter()
        .zip(y)
        .map(|(&p, &q)| {
            let l = f64::from(p) - a;
            l.exp() * (l - (f64::from(q) - b))
        })
        .sum::<f64>()
        .max(0.)
}

fn row(f: &mut impl Read, n: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0; 4 * n];
    f.read_exact(&mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect())
}

// Hold the first RMSNorm output fixed. Compare the optimized CPU trace
// against two independent evaluations of each original GGUF row.
fn projection(path: &Path, gguf: &gguf::Gguf) -> Result<()> {
    use kernels_sys::{dequantize_row, quantize_act, vec_dot_generic, QType};
    let pool =
        sched::Pool::new(&[7, 6, 5, 4], Duration::from_micros(50)).map_err(|e| e.to_string())?;
    let loaded = model::load::open(path, 4, CTX, &Default::default())?;
    let eng = Engine::with_options(
        &loaded.plan,
        &loaded.ws,
        EngineConfig {
            n_ctx: CTX,
            logits: true,
            trace: true,
            profile: false,
        },
        EngineOptions {
            kv_type: Some(KvType::KV8),
            ..Default::default()
        },
    )?;
    eng.step(&pool, 1024);
    let trace = eng.trace.as_ref().ok_or("missing trace")?.take();
    let x = trace.get("attn_norm-0").ok_or("missing normalization")?;
    assert_eq!(x.len(), D);
    assert!(x.iter().all(|v| v.is_finite()));
    let ty = QType::Q8_0;
    let mut quant = vec![0; ty.act().bytes(D)];
    quantize_act(ty.act(), x, &mut quant);
    let mut weights = vec![0.; D];
    for (name, key, rows) in [
        ("blk.0.attn_q.weight", "Qcur-0", 6144),
        ("blk.0.attn_v.weight", "Vcur-0", 1024),
    ] {
        let t = gguf.header.tensor(name).ok_or("missing projection")?;
        if t.ty.0 != 8 || t.shape != [3072, rows] {
            return Err("expected Q8_0 projection".into());
        }
        let actual = trace.get(key).ok_or("missing projection trace")?;
        let packed = gguf.tensor_data(t);
        assert_eq!(actual.len(), rows as usize);
        assert_eq!(packed.len(), actual.len() * ty.row_bytes(D));
        let mut int_err = 0f32;
        let mut float_err = 0f64;
        for (w, &v) in packed.chunks_exact(ty.row_bytes(D)).zip(actual) {
            let q = vec_dot_generic(ty, D, w, &quant);
            dequantize_row(ty, w, &mut weights);
            let dot = weights
                .iter()
                .zip(x)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum::<f64>();
            assert!(v.is_finite() && q.is_finite() && dot.is_finite());
            int_err = int_err.max((v - q).abs());
            float_err = float_err.max((f64::from(v) - dot).abs());
        }
        println!("{name} cpu_vs_q8={int_err:e} cpu_vs_f64={float_err:e}");
    }
    Ok(())
}

pub fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() == 3 && args[2] == "projection" {
        let path = Path::new(&args[1]);
        let file = gguf::Gguf::open(path)?;
        if file.header.architecture() != Some("nanbeige") {
            return Err("expected Nanbeige".into());
        }
        return projection(path, &file);
    }
    if args.len() != 7 {
        return Err(
            "GGUF cpu4|cpu8|cpu16|fp32|half|full|act|attn|both FILE PROMPT STEPS TAP_START (44 disables)"
                .into(),
        );
    }
    let path = Path::new(&args[1]);
    let mode = args[2].as_str();
    if !matches!(
        mode,
        "cpu4" | "cpu8" | "cpu16" | "fp32" | "half" | "full" | "act" | "both" | "attn"
    ) {
        return Err("unknown mode".into());
    }
    let n = args[4].parse::<usize>()?;
    let steps = args[5].parse::<usize>()?;
    let start = args[6].parse::<usize>()?;
    if n == 0 || n > CTX || steps > 256 || steps > CTX - n || start > 44 || start < 44 && steps == 0
    {
        return Err("invalid dimensions".into());
    }
    let layers: Vec<_> = (start..44.min(start + 16)).collect();
    let prompt: Vec<_> = (1024..1024 + n as u32).collect();
    let gguf = gguf::Gguf::open(path)?;
    if gguf.header.architecture() != Some("nanbeige")
        || !gguf
            .header
            .tensor("token_embd.weight")
            .is_some_and(|t| t.shape == [3072, 166144])
    {
        return Err("expected Nanbeige 3B".into());
    }
    let sha = model::weights::model_sha256_opt(path, &model::weights::cache_dir(None)?, false)?;
    let header = format!("Nanbeige v1 {sha} {n} {steps} {start}\n");
    let now = Instant::now();
    if matches!(mode, "cpu4" | "cpu8" | "cpu16" | "fp32") {
        let cores = &[7, 6, 5, 4, 3, 2, 1, 0][..if mode == "cpu8" { 8 } else { 4 }];
        let pool = sched::Pool::new(cores, Duration::from_micros(50)).map_err(|e| e.to_string())?;
        let loaded = model::load::open(path, cores.len(), CTX, &Default::default())?;
        let mut eng = Engine::with_options(
            &loaded.plan,
            &loaded.ws,
            EngineConfig {
                n_ctx: CTX,
                logits: true,
                trace: false,
                profile: false,
            },
            EngineOptions {
                kv_type: Some(if matches!(mode, "fp32" | "cpu16") {
                    KvType::F16
                } else {
                    KvType::KV8
                }),
                ..Default::default()
            },
        )?;
        if mode == "fp32" {
            eng.enable_f32_reference(gguf, &sha)?;
        }
        eng.set_hidden_tap(&layers);
        let mut out = BufWriter::new(File::create_new(&args[3])?);
        out.write_all(header.as_bytes())?;
        let load = now.elapsed();
        let now = Instant::now();
        // The original-weight reference uses a sequential shadow KV.
        let mut id = if mode == "fp32" {
            let mut last = 0;
            for &token in &prompt {
                last = eng.step(&pool, token);
            }
            last
        } else {
            eng.prefill(&pool, &prompt, 64).ok_or("prefill")?
        };
        let pp = now.elapsed();
        let mut tg = Duration::ZERO;
        for i in 0..=steps {
            let r = eng.logits();
            assert_eq!(r.len(), VOCAB);
            assert_eq!(id as usize, best(r));
            if i == 21 {
                println!(
                    "step=22 cpu={id} margin_152388_297={:.6}",
                    r[152388] - r[297]
                );
            }
            for x in r {
                out.write_all(&x.to_le_bytes())?
            }
            if i < steps {
                let now = Instant::now();
                id = eng.step(&pool, id);
                tg += now.elapsed();
            }
        }
        if !layers.is_empty() {
            // Engine::step uses single-row prefill for the FP32 shadow KV.
            let taps = if mode == "fp32" {
                eng.tapped_prefill()
            } else {
                eng.tapped_lane(0)
            };
            assert_eq!(taps.len(), layers.len() * D);
            for x in taps {
                assert!(x.is_finite());
                out.write_all(&x.to_le_bytes())?
            }
        }
        out.flush()?;
        println!("{mode} load={load:?} pp={pp:?} tg={tg:?}");
    } else {
        let mut input = File::open(&args[3])?;
        let mut actual = vec![0; header.len()];
        input.read_exact(&mut actual)?;
        if actual != header.as_bytes() {
            return Err("wrong model or schedule".into());
        }
        if input.metadata()?.len()
            != header.len() as u64 + ((VOCAB * (steps + 1) + layers.len() * D) * 4) as u64
        {
            return Err("wrong reference size".into());
        }
        let mem = model::weights::mem_available_bytes().ok_or("MemAvailable")?;
        let mut g = resident::Resident::packed_with(
            &gguf,
            mem.saturating_sub(1536 << 20),
            resident::PackedOptions {
                fp16_kv: mode == "half",
                fp16_prompt: false,
            },
        )?;
        match mode {
            "act" | "both" | "attn" => g.round_inputs(mode != "attn", mode != "act")?,
            "half" | "full" => (),
            _ => return Err("unknown mode".into()),
        }
        if !layers.is_empty() {
            g.tap_layers(&layers)?
        }
        let load = now.elapsed();
        let now = Instant::now();
        let mut y = g.forward(&prompt, false)?;
        let pp = now.elapsed();
        let mut tg = Duration::ZERO;
        let mut first = None;
        let mut peak = 0f64;
        for i in 0..=steps {
            let x = row(&mut input, VOCAB)?;
            let (a, b) = (best(&x), best(&y));
            let k = kl(&x, &y);
            peak = peak.max(k);
            if a != b && first.is_none() {
                first = Some(i + 1)
            }
            if i == 21 || i == 0 || first == Some(i + 1) {
                println!(
                    "step={} cpu={a} gpu={b} kl={k:.8} margin_152388_297={:.6}/{:.6}",
                    i + 1,
                    x[152388] - x[297],
                    y[152388] - y[297]
                );
            }
            if i < steps {
                let now = Instant::now();
                // Preserve the common history even after the first mismatch.
                y = g.greedy(&[a as u32])?;
                tg += now.elapsed()
            }
        }
        assert_eq!(g.taps().len(), layers.len() * D);
        for (&l, ys) in layers.iter().zip(g.taps().as_chunks::<D>().0) {
            let xs = row(&mut input, D)?;
            let mut max = 0f32;
            for (&x, &y) in xs.iter().zip(ys) {
                assert!(x.is_finite() && y.is_finite());
                max = max.max((x - y).abs())
            }
            println!("layer={l} max_abs={max}");
        }
        println!(
            "{mode} load={load:?} pp={pp:?} tg={tg:?} first={first:?} peak_kl={peak:.8} stats={:?}",
            g.stats()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn row_format_and_truncation() {
        let data = [1f32.to_le_bytes(), (-2f32).to_le_bytes()].concat();
        assert_eq!(row(&mut data.as_slice(), 2).unwrap(), [1., -2.]);
        assert!(row(&mut &data[..7], 2).is_err());
    }

    #[test]
    fn full_row_and_ties() {
        assert_eq!(best(&[1., 3., 3.]), 1);
        let x = [0., 0.];
        let y = [0., 3f32.ln()];
        assert!(kl(&x, &x) < 1e-14);
        assert!((kl(&x, &y) - 0.5 * (4f64 / 3.).ln()).abs() < 1e-7);
        assert_ne!(kl(&x, &y), kl(&y, &x));
    }
    #[test]
    #[should_panic]
    fn reject_nonfinite_tail() {
        kl(&[1., 0.], &[1., f32::NAN]);
    }
}
