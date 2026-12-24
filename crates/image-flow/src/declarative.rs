//! CPU reference helpers shared with Images serving.
//!
//! Open a single transformer file with [Runner::open] and an image-spec profile.
//! Supply [z_caption] rows for Turbo, or external T5 rows and a pooled CLIP
//! vector for FLUX.1. Dev also requires a guidance value. For each pair of
//! descending sigmas pass the current latent and sigma in [Step] to [euler].
//! Decode the last latent with [load_decoder] and [decode]. The lower-level
//! [Runner::velocity] takes model time directly.
//!
//! This API does not enable model registration or certify a production checkpoint.
pub use image_dit::declarative::{Runner, Step};

use qwen3_te::{
    config::{KleinSpec, Qwen3Config},
    encoder::{CpuLinears, CpuMode, Encoder},
    prompt,
    weights::TeWeights,
};
use std::path::Path;

/// Z-Image takes the penultimate residual stream without Qwen's final RMSNorm.
pub fn z_caption(path: &Path, user: &str, threads: usize) -> Result<Vec<f32>, String> {
    caption(path, user, threads, false)
}

/// Exercise tokenizer and weight binding without executing the encoder.
pub fn validate_z_encoder(path: &Path) -> Result<(), String> {
    caption(path, "test", 1, true).map(drop)
}
fn caption(
    path: &Path,
    user: &str,
    threads: usize,
    validate_only: bool,
) -> Result<Vec<f32>, String> {
    if user.len() > 65536 || !(1..=64).contains(&threads) {
        return Err("invalid prompt or thread count".into());
    }
    let spec = KleinSpec {
        out_layers: vec![35],
        min_len: 0,
        suffix: "<|im_end|>\n<|im_start|>assistant\n",
        ..KleinSpec::klein()
    };
    let tokenizer = tokenizer::Tokenizer::from_gguf(path).map_err(|e| e.0)?;
    let input = prompt::klein_tokens(&tokenizer, &spec, user).map_err(|e| e.to_string())?;
    if input.n_real > 1024 {
        return Err("caption exceeds 1024 tokens".into());
    }
    let g = gguf::Gguf::open(path).map_err(|e| e.0)?;
    if !cfg!(target_arch = "aarch64")
        && g.header
            .tensors
            .iter()
            .any(|t| matches!(t.ty.0, 8 | 11..=14))
    {
        return Err("quantized Qwen3 conditioning requires aarch64".into());
    }
    if Qwen3Config::from_header(&g.header)? != Qwen3Config::qwen3_4b() {
        return Err("expected Qwen3-4B".into());
    }
    let w = TeWeights::from_gguf(&g, spec.layers_needed())?;
    let encoder = Encoder::new(&w, spec, threads)?;
    if validate_only {
        return Ok(Vec::new());
    }
    let (rows, _) = encoder.encode(
        &CpuLinears {
            w: &w,
            threads,
            mode: CpuMode::F32,
        },
        &input,
    )?;
    Ok(rows)
}

/// Euler update in scheduler sigma coordinates. Z-Image predicts the reverse direction.
pub fn euler(runner: &Runner, step: Step<'_>, next_sigma: f32) -> Result<Vec<f32>, String> {
    runner.euler(step, next_sigma)
}

/// Load a native or Diffusers FLUX.1 decoder. FLUX.1 normally has no
/// post-quantization convolution, so supply an exact 16-channel identity.
pub fn load_decoder(path: &Path) -> Result<image_vae::VaeDecoder, String> {
    use image_vae::decoder::{flux_decoder_name, Tensors, DEFAULT_GROUPS};
    let file = image_vae::SafeTensors::streamed(path)?;
    let mut tensors = Tensors::new();
    let mut remaining = 128usize << 20;
    for name in file
        .names()
        .filter(|n| n.starts_with("decoder.") || n.starts_with("post_quant_conv."))
    {
        let info = file.info(name).ok_or("missing decoder tensor")?;
        if info.shape.iter().any(|&n| n == 0 || n > 512) || info.shape.len() > 4 {
            return Err(format!("unsupported decoder shape for {name}"));
        }
        let count = info
            .shape
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or("decoder shape overflow")?;
        remaining = remaining
            .checked_sub(count)
            .ok_or("decoder exceeds 512 MiB FP32 budget")?;
        let key = flux_decoder_name(name);
        if key.starts_with("decoder.up.")
            && !matches!(key.split('.').nth(2), Some("0" | "1" | "2" | "3"))
        {
            return Err("expected four decoder levels".into());
        }
        let tensor = file.tensor_f32(name)?;
        if !tensor.1.iter().all(|x| x.is_finite()) || tensors.insert(key, tensor).is_some() {
            return Err(format!("invalid or duplicate decoder tensor {name}"));
        }
    }
    if !tensors
        .keys()
        .any(|n| n.starts_with("decoder.post_quant_conv."))
    {
        let mut identity = vec![0.; 256];
        for i in 0..16 {
            identity[i * 17] = 1.
        }
        tensors.insert(
            "decoder.post_quant_conv.weight".into(),
            (vec![16, 16, 1, 1], identity),
        );
        tensors.insert(
            "decoder.post_quant_conv.bias".into(),
            (vec![16], vec![0.; 16]),
        );
    }
    let dec = image_vae::VaeDecoder::from_tensors(tensors, DEFAULT_GROUPS)?;
    if !dec.fits_flux1_budget() || dec.output_size(1, 1) != (16, 16) {
        return Err("expected a FLUX.1 VAE".into());
    }
    Ok(dec)
}

/// The shared decoder accepts channel-major, spatially packed 2x2 tiles.
pub fn decode(
    dec: &image_vae::VaeDecoder,
    x: &[f32],
    h: usize,
    w: usize,
    threads: usize,
) -> Result<image_vae::Rgb, String> {
    decode_latent(dec, x, h, w, threads, false)
}

pub(crate) fn decode_preview(
    dec: &image_vae::VaeDecoder,
    x: &[f32],
    h: usize,
    w: usize,
    threads: usize,
) -> Result<image_vae::Rgb, String> {
    decode_latent(dec, x, h, w, threads, true)
}

fn decode_latent(
    dec: &image_vae::VaeDecoder,
    x: &[f32],
    h: usize,
    w: usize,
    threads: usize,
    preview: bool,
) -> Result<image_vae::Rgb, String> {
    if dec.z_channels() != 16
        || dec.out_channels() != 3
        || h == 0
        || w == 0
        || h > 1024
        || w > 1024
        || h * w > 16384
        || !h.is_multiple_of(2)
        || !w.is_multiple_of(2)
        || x.len() != 16 * h * w
        || !(1..=64).contains(&threads)
        || dec.output_size(h / 2, w / 2) != (8 * h, 8 * w)
    {
        return Err("expected FLUX.1 16-channel VAE and even latent dimensions".into());
    }
    let mut packed = Vec::with_capacity(x.len());
    for plane in x.chunks(h * w) {
        for d in 0..4 {
            for row in plane.chunks(2 * w) {
                for j in 0..w / 2 {
                    packed.push(row[d / 2 * w + 2 * j + d % 2] / 0.3611 + 0.1159)
                }
            }
        }
    }
    if !packed.iter().all(|a| a.is_finite()) {
        return Err("invalid VAE latent".into());
    }
    let pixels = if preview {
        dec.decode_fast(&packed, 64, h / 2, w / 2, threads)?
    } else {
        dec.decode_cpu(&packed, 64, h / 2, w / 2, threads)?
    };
    if pixels.len() != 3 * 64 * h * w || !pixels.iter().all(|v| v.is_finite()) {
        return Err("invalid decoder output".into());
    }
    Ok(image_vae::to_rgb(&pixels, 8 * h, 8 * w))
}

/// Seeded batch-one Euler sampling with externally supplied conditioning.
/// Height and width are unpacked latent dimensions.
pub struct Sample<'a> {
    pub height: usize,
    pub width: usize,
    pub seed: u64,
    pub steps: usize,
    pub context: &'a [f32],
    pub pooled: Option<&'a [f32]>,
}
impl Sample<'_> {
    pub fn run<K: image_dit::declarative::ImageKernels>(
        &self,
        runner: &Runner<K>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<Vec<f32>, String> {
        self.run_observed(runner, cancel, |_, _| {})
    }
    pub(crate) fn run_observed<K: image_dit::declarative::ImageKernels>(
        &self,
        runner: &Runner<K>,
        cancel: &std::sync::atomic::AtomicBool,
        mut observe: impl FnMut(usize, &[f32]),
    ) -> Result<Vec<f32>, String> {
        use image_spec::Variant;
        use std::sync::atomic::Ordering;
        let Self {
            height,
            width,
            seed,
            steps,
            context,
            pooled,
        } = *self;
        let variant = runner.spec().variant;
        if !matches!(
            variant,
            Variant::Schnell | Variant::Dev | Variant::ZImageTurbo
        ) || !(1..=32).contains(&steps)
            || height > 1024
            || width > 1024
            || height * width > 16384
            || height == 0
            || width == 0
            || !(height | width).is_multiple_of(2)
        {
            return Err("invalid sample dimensions, variant or steps".into());
        }
        let mut latent = crate::noise::philox_randn(seed, height * width * 16);
        let sigma = |i: usize| {
            let t = 1. - i as f32 / steps as f32;
            match variant {
                Variant::ZImageTurbo => 3. * t / (1. + 2. * t),
                Variant::Dev if i < steps => crate::schedule::flux_time_shift(
                    0.5 + 0.65 * (height as f32 * width as f32 / 4. - 256.) / 3840.,
                    t,
                ),
                _ => t,
            }
        };
        for i in 0..steps {
            if cancel.load(Ordering::Relaxed) {
                return Err("image job cancelled".into());
            }
            latent = runner.euler(
                Step {
                    latent: &latent,
                    height,
                    width,
                    time: sigma(i),
                    context,
                    pooled,
                    guidance: (variant == Variant::Dev).then_some(3.5),
                },
                sigma(i + 1),
            )?;
            observe(i + 1, &latent);
        }

        Ok(latent)
    }
}
