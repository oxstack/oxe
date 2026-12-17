use crate::*;
use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Detection {
    pub family: Family,
    /// None when weights are shared by multiple pipeline variants.
    pub variant: Option<Variant>,
    pub execution: ExecutionStatus,
}
/// Require structural evidence. Metadata can refine or contradict a match,
/// but cannot establish an architecture on its own.
pub fn detect(inv: &Inventory) -> Result<Detection> {
    let view = inv.comfy_view()?;
    let inv = view.as_ref().unwrap_or(inv);
    use Family::*;
    let has = |name: &str| inv.tensors.contains_key(name);
    let prefix = |p: &str| {
        inv.tensors
            .range::<str, _>((std::ops::Bound::Included(p), std::ops::Bound::Unbounded))
            .next()
            .is_some_and(|(k, _)| k.starts_with(p))
    };
    let mut found = None;
    let mixed = || {
        Diagnostic::new(
            Problem::MixedArchitecture,
            "conflicting transformer signatures or configuration",
        )
    };
    for (family, signature) in [
        (
            Flux2Klein,
            prefix("double_stream_modulation_") || prefix("single_stream_modulation."),
        ),
        (
            Ideogram46,
            prefix("llm_cond_proj.") || prefix("ref_latent_proj."),
        ),
        (
            ZImage,
            prefix("all_x_embedder.") || prefix("noise_refiner.") || prefix("context_refiner."),
        ),
        (
            Flux1,
            prefix("time_text_embed.text_embedder.")
                || prefix("vector_in.")
                || prefix("guidance_in.")
                || prefix("double_blocks.0.img_mod."),
        ),
        (
            QwenImage,
            has("txt_norm.weight") || prefix("transformer_blocks.0.img_mod."),
        ),
    ] {
        if signature && found.replace(family).is_some() {
            return Err(mixed());
        }
    }
    let family = found.ok_or_else(|| {
        Diagnostic::new(
            Problem::UnknownArchitecture,
            "no supported transformer signature",
        )
    })?;
    let mut variant = match family {
        Flux2Klein => Some(Variant::Klein4B),
        Ideogram46 => Some(Variant::Ideogram46),
        Flux1 if inv.config["guidance_embeds"].as_bool() == Some(false) => {
            if prefix("guidance_in.") || prefix("time_text_embed.guidance_embedder.") {
                return Err(mixed());
            }
            Some(Variant::Schnell)
        }
        _ => None,
    };
    for obj in [&inv.config, &inv.model_index] {
        let mut hint = None;
        if let Some(class) = obj.get("_class_name") {
            let class = class
                .as_str()
                .ok_or_else(|| Diagnostic::new(Problem::InvalidConfig, "invalid _class_name"))?;
            let expected = if class.starts_with("Flux2") {
                Some(Flux2Klein)
            } else if class.starts_with("Flux") {
                Some(Flux1)
            } else if class.starts_with("QwenImage") {
                Some(QwenImage)
            } else if class.starts_with("ZImage") {
                Some(ZImage)
            } else if class.starts_with("Ideogram") {
                Some(Ideogram46)
            } else {
                None
            };
            if expected.is_some_and(|f| f != family) {
                return Err(mixed());
            }
            hint = match class {
                "FluxKontextPipeline" => Some(Variant::Kontext),
                "QwenImageEditPipeline" | "QwenImageEditPlusPipeline" => {
                    Some(Variant::QwenImageEdit)
                }
                "QwenImagePipeline" => Some(Variant::QwenImage),
                "ZImageTurboPipeline" => Some(Variant::ZImageTurbo),
                _ => None,
            };
        }
        let explicit = obj
            .get("image_variant")
            .map(|v| {
                serde_json::from_value::<Variant>(v.clone())
                    .map_err(|_| Diagnostic::new(Problem::InvalidConfig, "invalid image_variant"))
            })
            .transpose()?;
        for v in [hint, explicit].into_iter().flatten() {
            if v.family() != family || variant.is_some_and(|old| old != v) {
                return Err(mixed());
            }
            variant = Some(v);
        }
    }
    Ok(Detection {
        family,
        variant,
        execution: family.execution(),
    })
}
