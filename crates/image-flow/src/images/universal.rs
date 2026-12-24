use super::*;
use crate::declarative::{decode, load_decoder, z_caption, Runner};
use image_dit::declarative::Mode;
use image_npu::{declarative::HmxKernels, plan::ImageFormat};
use image_spec::{families, Variant};
use std::time::Instant;

pub(super) struct Pipeline<'a> {
    variant: Variant,
    transformer: &'a Path,
    text: &'a Path,
    vae: &'a Path,
}

impl Manifest {
    pub(super) fn pipeline(&self) -> Option<Pipeline<'_>> {
        let (variant, transformer, text, vae) = match self {
            Self::ZImageTurbo {
                transformer,
                text_encoder,
                vae,
            } => (Variant::ZImageTurbo, transformer, text_encoder, vae),
            Self::Schnell {
                transformer,
                conditioning,
                vae,
            } => (Variant::Schnell, transformer, conditioning, vae),
            Self::Dev {
                transformer,
                conditioning,
                vae,
            } => (Variant::Dev, transformer, conditioning, vae),
            _ => return None,
        };
        Some(Pipeline {
            variant,
            transformer,
            text,
            vae,
        })
    }
}

pub(super) enum Engine {
    Cpu(Box<Runner>),
    Hmx(Box<Runner<HmxKernels>>),
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    Metal(Box<Runner<image_dit::declarative::MetalKernels>>),
}

impl Engine {
    fn open(variant: Variant, path: &Path, fast: bool) -> Result<Self> {
        let spec = families::spec(variant);
        if fast {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if !matches!(std::env::var("OXE_METAL").as_deref(), Ok("off" | "sme")) {
                return Runner::with_kernels(spec, path, Mode::Fast, |_, _, _| {
                    Ok(image_dit::declarative::MetalKernels)
                })
                .map(Box::new)
                .map(Self::Metal);
            }
            if let Ok(device) = open_hmx() {
                match Runner::with_kernels(spec.clone(), path, Mode::Fast, |w, _, ops| {
                    HmxKernels::new(device, ImageFormat::Fp16, None, w, ops)
                }) {
                    Ok(r) => return Ok(Self::Hmx(Box::new(r))),
                    Err(e) => eprintln!("HMX preparation failed, using CPU ({e})"),
                }
            }
        }
        Runner::open(spec, path).map(Box::new).map(Self::Cpu)
    }
}

impl Pipeline<'_> {
    pub(super) fn steps(&self) -> usize {
        match self.variant {
            Variant::Schnell => 4,
            Variant::Dev => 28,
            _ => 9,
        }
    }

    fn mapped(&self) -> Result<u64> {
        let size = bytes(self.transformer)?;
        if size > 52 << 30 {
            return Err("oversize transformer".into());
        }
        Ok(
            if self.transformer.extension().is_some_and(|s| s == "gguf") {
                size
            } else {
                0
            },
        )
    }
    pub(super) fn required(&self) -> Result<u64> {
        let te = bytes(self.text)?;
        if ![self.transformer, self.text, self.vae]
            .iter()
            .all(|p| p.is_file())
            || bytes(self.vae)? > 512 << 20
            || te
                > if self.variant == Variant::ZImageTurbo {
                    18 << 30
                } else {
                    32 << 20
                }
        {
            return Err("invalid declarative companions".into());
        }
        // Mapped weights, 256 MiB CPU and 1 GiB Metal retention,
        // split-matrix expansion, device panels, and decoder scratch.
        Ok((self.mapped()? + (6 << 30)).max(te + (3 << 30)))
    }

    fn condition(&self, prompt: &str, threads: usize) -> Result<Conditioning> {
        if self.variant == Variant::ZImageTurbo {
            let ctx = z_caption(self.text, prompt, threads)?;
            return Ok(Conditioning {
                n: ctx.len() / 2560,
                ctx_dim: 2560,
                ctx,
            });
        }
        // Fixed-prompt inference only until CLIP + T5 encoding exists.
        let file = SafeTensors::streamed(self.text)?;
        if file.metadata().and_then(|m| m["prompt"].as_str()) != Some(prompt)
            || !matches!(
                file.info("t5").map(|t| t.shape.as_slice()),
                Some([1..=1024, 4096])
            )
            || !matches!(file.info("clip").map(|t| t.shape.as_slice()), Some([768]))
        {
            return Err("expected matching prompt metadata, T5 rows and pooled CLIP".into());
        }
        let mut ctx = file.tensor_f32("t5")?.1;
        let n = ctx.len() / 4096;
        ctx.extend(file.tensor_f32("clip")?.1);
        Ok(Conditioning {
            ctx,
            n,
            ctx_dim: 4096,
        })
    }

    pub(super) fn generate(
        &self,
        job: &Job,
        mode: &str,
        seed: u64,
        threads: usize,
        cancel: &std::sync::Arc<AtomicBool>,
        stages: &mut Stages,
    ) -> Result<Rgb> {
        self.required()?;
        let fast = mode == "fast";
        let key = TextKey {
            file: Some(Stamp::read(self.text)?),
            prompt: job.prompt.clone(),
            mode: mode.into(),
            arithmetic: format!("{:?}", self.variant),
            threads,
            klein: false,
            edit: false,
            w4: false,
        };
        let text = stages.conditioning(key, || self.condition(&job.prompt, threads))?;
        let (context, pool) = text.ctx.split_at(text.n * text.ctx_dim);
        let start = Instant::now();
        let key = Stamp::read(self.transformer)?;
        let (engine, hit) = match stages.transformer.take() {
            Some(Transformer::Universal(k, v, f, r))
                if k == key && v == self.variant && f == fast =>
            {
                (r, true)
            }
            _ => (Engine::open(self.variant, self.transformer, fast)?, false),
        };
        stages.record("dit", hit, start);
        let (height, width) = (job.height / 8, job.width / 8);
        let sample = crate::declarative::Sample {
            height,
            width,
            seed,
            steps: job.steps.unwrap_or_else(|| self.steps()),
            context,
            pooled: (!pool.is_empty()).then_some(pool),
        };
        let decoder_key = (Stamp::read(self.vae)?, "flux1", fast);
        let request_decoder = RequestDecoder::new(decoder_key.clone(), || load_decoder(self.vae));
        let observe = |i, z: &[f32]| {
            job.step(i, sample.steps, None, || {
                let dec = request_decoder.preview(stages, cancel)?;
                crate::declarative::decode_preview(dec, z, height, width, threads)
            })
        };
        let latent = match &engine {
            Engine::Cpu(r) => sample.run_observed(r, cancel, observe),
            Engine::Hmx(r) => sample.run_observed(r, cancel, observe),
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            Engine::Metal(r) => sample.run_observed(r, cancel, observe),
        }?;
        // Keep device sessions request-local. Reserve 2 GiB within the
        // existing 6 GiB DiT allowance for caches and checkpoint metadata.
        if stages.can_keep_transformer()
            && self.mapped()? <= 4 << 30
            && !matches!(engine, Engine::Hmx(_))
        {
            stages.transformer = Some(Transformer::Universal(key, self.variant, fast, engine));
        } else {
            drop(engine)
        }
        job.stage("decoding");
        let dec = request_decoder.finish(stages)?.with_cancel(cancel.clone());
        let rgb = decode(&dec, &latent, height, width, threads)?;
        stages.keep_decoder(decoder_key, dec);
        Ok(rgb)
    }
}

#[test]
fn prompt_and_admission_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed.safetensors");
    let header = json!({
        "__metadata__":{"prompt":"blue"},
        "t5":{"shape":[1,4096],"dtype":"F32","data_offsets":[0,16384]},
        "clip":{"shape":[768],"dtype":"F32","data_offsets":[16384,19456]}
    })
    .to_string();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.resize(file.len() + 19456, 0);
    std::fs::write(&path, file).unwrap();
    let manifest: Manifest = serde_json::from_value(json!({
        "architecture":"flux1-dev","transformer":path,"vae":path,"conditioning":path
    }))
    .unwrap();
    let pipeline = manifest.pipeline().unwrap();
    assert!(pipeline.condition("red", 1).is_err());
    let c = pipeline.condition("blue", 1).unwrap();
    assert_eq!((c.ctx_dim, c.n, c.ctx.len()), (4096, 1, 4864));
    let job = parse(
        "application/json",
        br#"{"model":"art","prompt":"blue","size":"1024x1024"}"#,
        false,
    )
    .unwrap();
    assert_eq!(job.sample_steps(&manifest, "strict"), 28);
    assert!(job.required(&manifest, "strict").unwrap() > 6 << 30);
    assert!(job.validate(&manifest, "turbo").is_err());
    std::fs::File::create(path)
        .unwrap()
        .set_len((32 << 20) + 1)
        .unwrap();
    assert!(job.required(&manifest, "fast").is_err());
}
