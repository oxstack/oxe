//! Bounded checkpoint inspection. A recognized architecture alone never enables registration.
mod companions;
mod remote;
use image_spec::{detect, families, validate, Dtype, ExecutionStatus, Family, Inventory, Variant};
pub use remote::{Http, RemoteReader};
use serde::Serialize;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

#[derive(Debug, Serialize, PartialEq, Eq)]
pub enum Readiness {
    RunnableNow,
    NeedsSetup,
    RecognizedPending,
}
#[derive(Debug, Serialize)]
pub struct ResolvedImageModel {
    pub family: String,
    pub variant: Option<String>,
    pub readiness: Readiness,
    pub weight_bytes: u64,
    pub inventory_verified: bool,
    pub recommended_ram_gib: u64,
    pub text_encoder: String,
    pub vae: String,
    pub next_step: String,
    pub local: bool,
    #[serde(skip)]
    pub manifest: Option<Value>,
    #[serde(skip)]
    pub manifest_path: Option<PathBuf>,
}
impl ResolvedImageModel {
    pub fn needs_setup(&mut self, reason: String) {
        self.readiness = Readiness::NeedsSetup;
        self.next_step = reason;
        self.manifest = None;
    }
}
pub fn resolve(input: &str) -> Result<ResolvedImageModel, String> {
    resolve_with(input, &Http)
}

fn open(path: &Path) -> Result<Inventory, String> {
    Inventory::open(path).map_err(|e| e.to_string())
}

// A pointer to one conventional shard should inspect its complete index.
fn shard_index(path: &Path) -> Option<PathBuf> {
    let stem = path.file_name()?.to_str()?.strip_suffix(".safetensors")?;
    let (left, total) = stem.rsplit_once("-of-")?;
    let (base, part) = left.rsplit_once('-')?;
    if ![part, total]
        .iter()
        .all(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    {
        return None;
    }
    let index = path.with_file_name(format!("{base}.safetensors.index.json"));
    index.is_file().then_some(index)
}

pub fn resolve_with(input: &str, reader: &dyn RemoteReader) -> Result<ResolvedImageModel, String> {
    let path = Path::new(input);
    let local = path.try_exists().map_err(|e| e.to_string())?;
    let mut manifest_path = None;
    let mut manifest = Value::Null;
    let mut transformer = PathBuf::new();
    let inv = if local {
        // Preserve the snapshot filename even when its target is an extensionless blob.
        let path = std::path::absolute(path).map_err(|e| e.to_string())?;
        let file = if path.is_dir() {
            path.join("manifest.json")
        } else {
            path.clone()
        };
        if file.is_file()
            && file.extension().is_some_and(|n| n == "json")
            && !file.to_string_lossy().ends_with(".safetensors.index.json")
        {
            manifest = oxe_safetensors::json(&file, 65536)?;
            transformer = component(&manifest, "transformer")?;
            manifest_path = Some(file);
        } else {
            transformer = if path.is_dir()
                && path.join("dit.gguf").is_file()
                && !path.join("model_index.json").exists()
            {
                path.join("dit.gguf")
            } else {
                shard_index(&path).unwrap_or(path)
            }
        }
        open(&transformer)?
    } else {
        remote::inventory(input, reader).map_err(|e| e.to_string())?
    };
    let weight_bytes = inv.weight_bytes().map_err(|e| e.to_string())?;
    let mut report = ResolvedImageModel {
        family: String::new(),
        variant: None,
        readiness: Readiness::RecognizedPending,
        weight_bytes,
        inventory_verified: false,
        recommended_ram_gib: weight_bytes.div_ceil(1 << 30) + 8,
        text_encoder: String::new(),
        vae: String::new(),
        local,
        next_step: "Runner support pending. Keep the checkpoint for a future release.".into(),
        manifest: None,
        manifest_path,
    };
    // These extensions lack production profiles. Require structural evidence,
    // never infer a runnable Klein from the shared FLUX.2 modulation layers.
    let class = inv.model_index["_class_name"]
        .as_str()
        .or(inv.config["_class_name"].as_str())
        .unwrap_or_default();
    let has = |prefix: &str| inv.tensors.keys().any(|s| s.starts_with(prefix));
    if has("distilled_guidance_layer.")
        || (class.starts_with("Chroma") && has("transformer_blocks."))
    {
        report.family = "Chroma".into();
        report.variant = Some("Chroma1-HD".into());
        report.text_encoder = "T5".into();
        report.vae = "Flux1".into();
        return Ok(report);
    }
    if has("double_stream_modulation_")
        && (class == "Flux2Pipeline"
            || has("guidance_in.")
            || has("time_guidance_embed.guidance_embedder."))
    {
        report.family = "Flux2".into();
        report.variant = Some("FLUX.2 Dev".into());
        report.text_encoder = "Mistral".into();
        report.vae = "Flux2".into();
        return Ok(report);
    }
    let found = detect(&inv).map_err(|e| e.to_string())?;
    report.family = format!("{:?}", found.family);
    let mut variant = found.variant;
    if variant.is_none()
        && found.family == Family::ZImage
        && (inv.config["is_turbo"] == true
            || manifest["architecture"] == "z-image-turbo"
            || input.trim_end_matches('/').ends_with("/Z-Image-Turbo"))
    {
        variant = Some(Variant::ZImageTurbo)
    }
    report.variant = variant.map(|v| format!("{v:?}"));
    // Ambiguous variants within a family share companion contracts.
    let profile = families::spec(variant.unwrap_or(match found.family {
        Family::Flux1 => Variant::Dev,
        Family::QwenImage => Variant::QwenImage,
        _ => Variant::ZImage,
    }));
    report.text_encoder = format!("{:?}", profile.text.encoder);
    report.vae = format!("{:?}", profile.vae.model);
    let verified = validate(&profile, &inv);
    report.inventory_verified = variant.is_some() && verified.is_ok();
    if found.family == Family::Flux1 {
        report.next_step="Registration requires a local T5 and CLIP prompt encoder runner. Fixed-prompt conditioning cannot register a model.".into();
        return Ok(report);
    }
    let explicit_z = local
        && variant == Some(Variant::ZImageTurbo)
        && manifest["architecture"] == "z-image-turbo";
    if found.execution == ExecutionStatus::RecognizedPending && !explicit_z {
        return Ok(report);
    }
    let setup = verified
        .map_err(|e| format!("Check transformer inventory: {e}"))
        .and_then(|_| {
            if !local {
                return Err("Inspect a local checkpoint with its companion files.".into());
            }
            if explicit_z {
                use image_flow::{declarative, images::Manifest};
                let text = component(&manifest, "text_encoder")?;
                let vae = component(&manifest, "vae")?;
                let parsed: Manifest =
                    serde_json::from_value(manifest.clone()).map_err(|e| e.to_string())?;
                parsed.required()?;
                declarative::Runner::open(profile, &transformer)?;
                declarative::validate_z_encoder(&text)?;
                declarative::load_decoder(&vae)?;
                return Ok(manifest);
            }
            prepare_manifest(&profile, &inv, &transformer, manifest)
        });
    match setup {
        Ok(m) => {
            report.manifest = Some(m);
            report.readiness = Readiness::RunnableNow;
            report.next_step = "Register with oxe image add, then restart oxe serve.".into()
        }
        Err(reason) => report.needs_setup(reason),
    }
    Ok(report)
}

fn klein_dtype(name: &str, rank: usize, dtype: &Dtype) -> bool {
    if rank == 2 && (name.starts_with("single_blocks.") || name.starts_with("double_blocks.")) {
        matches!(dtype, Dtype::Ggml(8))
    } else {
        matches!(dtype, Dtype::Ggml(0 | 1 | 30))
    }
}

fn ideogram_supported(profile: &image_spec::ImageSpec, inv: &Inventory) -> bool {
    let is_float = |name: &str| {
        inv.tensors
            .get(name)
            .is_some_and(|t| matches!(t.dtype, Dtype::Safe(d) if d.float()))
    };
    profile.tensors.iter().all(|t| {
        if t.primary.name.ends_with(".feed_forward.gate_up.weight") {
            !inv.tensors.contains_key(&t.primary.name)
                && !t.split.is_empty()
                && t.split.iter().all(|p| is_float(&p.name))
        } else {
            is_float(&t.primary.name)
                || t.aliases.iter().any(|a| is_float(a))
                || (!t.split.is_empty() && t.split.iter().all(|p| is_float(&p.name)))
        }
    })
}

fn prepare_manifest(
    profile: &image_spec::ImageSpec,
    inv: &Inventory,
    transformer: &Path,
    mut manifest: Value,
) -> Result<Value, String> {
    let klein = profile.family == Family::Flux2Klein;
    if klein {
        if !transformer.is_file()
            || transformer.extension().is_none_or(|s| s != "gguf")
            || profile.tensors.iter().any(|t| {
                inv.tensors
                    .get(&t.primary.name)
                    .is_none_or(|v| !klein_dtype(&t.primary.name, t.primary.shape.len(), &v.dtype))
            })
        {
            return Err(
                "Use a native Klein 4B Q8_0 GGUF with qwen3.gguf and vae.safetensors.".into(),
            );
        }
        if manifest.is_null() {
            let root = transformer.parent().ok_or("missing parent")?;
            manifest = image_flow::images::klein_manifest(json!({
                "architecture":"flux2-klein",
                "transformer":transformer,
                "text_encoder":root.join("qwen3.gguf"),
                "vae":root.join("vae.safetensors")
            }));
        }
    } else if manifest.is_null()
        || !transformer.is_dir()
        || !(transformer.join("model.safetensors").is_file()
            || transformer.join("model.safetensors.index.json").is_file())
        || !ideogram_supported(profile, inv)
    {
        return Err(
            "Run tools/prepare_ideogram46.py and inspect its manifest.json (see docs/IMAGES.md)."
                .into(),
        );
    }
    if manifest["architecture"] != if klein { "flux2-klein" } else { "ideogram-4.6" } {
        return Err("Manifest architecture conflicts with transformer".into());
    }
    if !klein {
        for key in ["scale", "shift"] {
            if !manifest["stats"][key].as_array().is_some_and(|v| {
                v.len() == 128
                    && v.iter().all(|n| {
                        n.as_f64().is_some_and(|n| {
                            (n as f32).is_finite() && (key != "scale" || n as f32 > 0.)
                        })
                    })
            }) {
                return Err(
                    "Prepare valid Ideogram latent statistics with tools/prepare_ideogram46.py."
                        .into(),
                );
            }
        }
    }
    let text = component(&manifest, "text_encoder")?;
    let vae = component(&manifest, "vae")?;
    let mut missing = Vec::new();
    if !text.is_file() {
        missing.push(text.display().to_string())
    }
    if !vae.is_file() {
        missing.push(vae.display().to_string())
    }
    if !missing.is_empty() {
        return Err(format!(
            "Provide missing companions: {}",
            missing.join(", ")
        ));
    }
    let encoder = open(&text).map_err(|e| format!("Check text encoder: {e}"))?;
    if !companions::encoder(&encoder, klein) {
        return Err("Provide the matching Qwen3 GGUF text encoder.".into());
    }
    let decoder = open(&vae).map_err(|e| format!("Check VAE: {e}"))?;
    if !companions::decoder(&decoder) {
        return Err("Provide the matching VAE safetensors decoder.".into());
    }
    Ok(manifest)
}

fn component(m: &Value, key: &str) -> Result<PathBuf, String> {
    m[key]
        .as_str()
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .ok_or_else(|| format!("Expected absolute {key} path in manifest"))
}

#[test]
fn klein_only_quantizes_block_matrices() {
    for (name, rank) in [
        ("img_in.weight", 2),
        ("time_in.in_layer.weight", 2),
        ("single_stream_modulation.lin.weight", 2),
        ("final_layer.linear.weight", 2),
        ("single_blocks.0.norm.query_norm.scale", 1),
    ] {
        assert!(!klein_dtype(name, rank, &Dtype::Ggml(8)), "{name}");
        for ty in [0, 1, 30] {
            assert!(klein_dtype(name, rank, &Dtype::Ggml(ty)));
        }
    }
    for name in [
        "single_blocks.0.linear1.weight",
        "double_blocks.0.img_attn.qkv.weight",
    ] {
        assert!(klein_dtype(name, 2, &Dtype::Ggml(8)));
        assert!(!klein_dtype(name, 2, &Dtype::Ggml(1)));
    }
}

#[test]
fn ideogram_requires_split_feed_forward_and_float_safetensors() {
    use image_spec::{SafeDtype, Tensor};
    let profile = families::spec(Variant::Ideogram46);
    let mut split = Inventory::default();
    for spec in &profile.tensors {
        if spec.primary.name.ends_with(".feed_forward.gate_up.weight") {
            for p in &spec.split {
                split
                    .insert(
                        p.name.clone(),
                        Tensor {
                            shape: p.shape.clone(),
                            dtype: Dtype::Safe(SafeDtype::BF16),
                            bytes: 2 * p.shape.iter().product::<u64>(),
                        },
                    )
                    .unwrap();
            }
        } else {
            split
                .insert(
                    spec.primary.name.clone(),
                    Tensor {
                        shape: spec.primary.shape.clone(),
                        dtype: Dtype::Safe(SafeDtype::BF16),
                        bytes: 2 * spec.primary.shape.iter().product::<u64>(),
                    },
                )
                .unwrap();
        }
    }
    assert!(ideogram_supported(&profile, &split));

    let mut fused = split.clone();
    fused.tensors.remove("layers.0.feed_forward.w1.weight");
    fused.tensors.remove("layers.0.feed_forward.w3.weight");
    let gate_up = profile
        .tensors
        .iter()
        .find(|t| t.primary.name == "layers.0.feed_forward.gate_up.weight")
        .unwrap();
    fused
        .insert(
            gate_up.primary.name.clone(),
            Tensor {
                shape: gate_up.primary.shape.clone(),
                dtype: Dtype::Safe(SafeDtype::BF16),
                bytes: 2 * gate_up.primary.shape.iter().product::<u64>(),
            },
        )
        .unwrap();
    assert!(!ideogram_supported(&profile, &fused));

    let mut non_float = split.clone();
    non_float
        .tensors
        .get_mut("input_proj.weight")
        .unwrap()
        .dtype = Dtype::Safe(SafeDtype::I8);
    assert!(!ideogram_supported(&profile, &non_float));
}
