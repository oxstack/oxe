use crate::*;
use std::collections::BTreeSet;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedInventory {
    pub certification: Certification,
    pub weight_bytes: u64,
    /// Physical names in descriptor order, including each fused projection's pieces.
    pub mappings: Vec<Vec<String>>,
}
pub fn validate(spec: &ImageSpec, inv: &Inventory) -> Result<VerifiedInventory> {
    if let Some(view) = inv.comfy_view()? {
        let mut checked = validate(spec, &view)?;
        for name in checked.mappings.iter_mut().flatten() {
            if !inv.tensors.contains_key(name) {
                name.insert_str(0, crate::inventory::COMFY);
            }
        }
        return Ok(checked);
    }
    let detected = detect(inv)?;
    if detected.family != spec.family || detected.variant.is_some_and(|v| v != spec.variant) {
        return Err(Diagnostic::new(
            Problem::MixedArchitecture,
            format!("expected {:?}, detected {:?}", spec.variant, detected),
        ));
    }
    let heads = spec
        .hidden
        .checked_div(spec.head_dim)
        .ok_or_else(Diagnostic::overflow)?;
    let channels = if spec.family == Family::ZImage {
        16
    } else {
        spec.vae.packed_width
    };
    for (key, expected) in [
        ("in_channels", channels),
        ("hidden_size", spec.hidden),
        ("intermediate_size", spec.intermediate),
        ("dim", spec.hidden),
        ("num_attention_heads", heads),
        ("n_heads", heads),
        ("attention_head_dim", spec.head_dim),
        ("num_layers", u64::from(spec.blocks)),
        ("n_layers", u64::from(spec.blocks)),
        ("num_single_layers", u64::from(spec.single_blocks)),
        ("joint_attention_dim", spec.text.context_width),
        ("cap_feat_dim", spec.text.context_width),
    ] {
        if inv
            .config
            .get(key)
            .is_some_and(|v| v.as_u64() != Some(expected))
        {
            return Err(Diagnostic::new(
                Problem::InvalidConfig,
                format!("{key}: expected {expected}"),
            ));
        }
    }
    if spec.family == Family::ZImage
        && inv
            .config
            .get("n_refiner_layers")
            .is_some_and(|n| n.as_u64() != Some(2))
    {
        return Err(Diagnostic::new(
            Problem::InvalidConfig,
            "expected two refiner layers",
        ));
    }
    if spec.family == Family::Flux1
        && inv
            .config
            .get("guidance_embeds")
            .is_some_and(|v| v.as_bool() != Some(spec.variant != Variant::Schnell))
    {
        return Err(Diagnostic::new(
            Problem::InvalidConfig,
            "guidance_embeds conflicts with FLUX.1 variant",
        ));
    }
    let mut used = BTreeSet::new();
    let mut mappings = Vec::new();
    for t in &spec.tensors {
        let mut names = Vec::new();
        let mut single = std::iter::once(&t.primary.name)
            .chain(&t.aliases)
            .filter(|n| inv.tensors.contains_key(*n));
        let split = t.split.iter().any(|p| inv.tensors.contains_key(&p.name));
        let mut piece_type = None;
        let mut consume = |name: &String, shape: &[u64]| -> Result<()> {
            let actual = inv.tensors.get(name).ok_or_else(|| {
                Diagnostic::new(
                    Problem::MissingTensor,
                    format!("missing {name} for {:?}", t.role),
                )
            })?;
            if actual.shape != shape {
                return Err(Diagnostic::new(
                    Problem::InvalidShape,
                    format!("{name}: expected {shape:?}, found {:?}", actual.shape),
                ));
            }
            if match &actual.dtype {
                Dtype::Safe(s) => !s.float(),
                Dtype::Ggml(24..=28) => true,
                _ => false,
            } {
                return Err(Diagnostic::new(
                    Problem::InvalidType,
                    format!("{name}: unsupported {:?}", actual.dtype),
                ));
            }
            if piece_type
                .replace(&actual.dtype)
                .is_some_and(|previous| previous != &actual.dtype)
            {
                return Err(Diagnostic::new(
                    Problem::InvalidType,
                    format!("{name}: inconsistent dtype in split projection"),
                ));
            }
            if !used.insert(name.clone()) {
                return Err(Diagnostic::new(
                    Problem::Duplicate,
                    format!("ambiguous mapping for {name}"),
                ));
            }
            names.push(name.clone());
            Ok(())
        };
        if let Some(name) = single.next() {
            if single.next().is_some() || split {
                return Err(Diagnostic::new(
                    Problem::Duplicate,
                    format!("multiple representations of {}", t.primary.name),
                ));
            }
            consume(name, &t.primary.shape)?;
        } else if split {
            for piece in &t.split {
                consume(&piece.name, &piece.shape)?;
            }
        } else {
            return Err(Diagnostic::new(
                Problem::MissingTensor,
                format!("missing {} ({:?})", t.primary.name, t.role),
            ));
        }
        mappings.push(names);
    }
    if let Some(name) = inv.tensors.keys().find(|n| !used.contains(*n)) {
        return Err(Diagnostic::new(
            Problem::UnexpectedTensor,
            format!("unmapped tensor {name}"),
        ));
    }
    Ok(VerifiedInventory {
        certification: Certification::InventoryVerified,
        weight_bytes: inv.weight_bytes()?,
        mappings,
    })
}

/// Validate caller-resolved companion contracts without opening encoder/VAE payloads.
pub fn validate_pipeline(
    spec: &ImageSpec,
    inv: &Inventory,
    text: Option<&TextContract>,
    vae: Option<&VaeContract>,
) -> Result<VerifiedInventory> {
    if text != Some(&spec.text) {
        return Err(Diagnostic::new(
            Problem::MissingComponent,
            format!("requires text encoder {:?}", spec.text),
        ));
    }
    if vae != Some(&spec.vae) {
        return Err(Diagnostic::new(
            Problem::MissingComponent,
            format!("requires VAE {:?}", spec.vae),
        ));
    }
    validate(spec, inv)
}
