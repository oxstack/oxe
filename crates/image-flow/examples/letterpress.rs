use image_flow::images::{first_png, parse, Manifest};
use std::{path::Path, sync::Arc, time::Instant};
const PROMPT: &str = "A letterpress card reading OXE";

#[cfg(feature = "npu-device")]
fn check_embeddings(manifest: &Manifest) -> Result<(), String> {
    let Manifest::Ideogram {
        text_encoder,
        hmx: Some(image_flow::images::Hmx::W4A8),
        ..
    } = manifest
    else {
        return Err("expected a W4A8 Ideogram manifest".into());
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(12));
    let mut reference = None;
    for pass in 0..4 {
        let mut device = oxn::device::Device::open(1)?;
        if !oxn::Backend::supports_gemm_w4a8(&mut device) {
            return Err("missing dense W4 capability".into());
        }
        let backend = qwen3_te::TeBackend::NpuGgml {
            backend: Box::new(device),
            opts: qwen3_te::npu::NpuOpts {
                weights: oxn::wfmt::WFmt::W8,
                budget_bytes: 320 << 20,
                kc_max: 0,
                pack_threads: threads,
                io_threads: threads,
            },
        };
        let start = Instant::now();
        let taps = qwen3_te::ideogram46_with_precision(
            text_encoder,
            PROMPT,
            false,
            threads,
            backend,
            true,
        )?;
        let seconds = start.elapsed().as_secs_f64();
        if !taps.iter().all(|v| v.is_finite()) {
            return Err("nonfinite encoder values".into());
        }
        let bits: Vec<_> = taps.iter().map(|v| v.to_bits()).collect();
        if reference.get_or_insert_with(|| bits.clone()) != &bits {
            return Err("encoder mismatch".into());
        }
        println!(
            "{}",
            serde_json::json!({"encoder_pass":pass,"seconds":seconds,"floats":bits.len()})
        );
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let manifest = Manifest::open(Path::new(&std::env::args().nth(1).ok_or("manifest")?))?;
    #[cfg(feature = "npu-device")]
    if std::env::var("OXE_IDEOGRAM_EMBEDDINGS").as_deref() == Ok("1") {
        check_embeddings(&manifest)?;
    }
    for (i, n) in std::env::args().skip(2).enumerate() {
        let steps = n.parse::<usize>().map_err(|_| "steps")?;
        let request = serde_json::json!({"prompt":PROMPT,"model":"ideogram-46","size":"512x512","seed":7,"steps":steps});
        let job = parse("application/json", request.to_string().as_bytes(), false)?;
        let start = Instant::now();
        let response = job.run(&manifest, "turbo", &Arc::default())?;
        let seconds = start.elapsed().as_secs_f64();
        let png = first_png(response.to_string().as_bytes())?;
        std::fs::write(format!("target/letterpress-{i}.png"), png).map_err(|e| e.to_string())?;
        println!(
            "{}",
            serde_json::json!({"pass":i,"seconds":seconds,"steps":steps})
        );
    }
    Ok(())
}
