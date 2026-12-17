use image_spec::{families::*, *};
use serde_json::json;

#[test]
fn all_variants_round_trip_with_or_without_metadata() {
    for variant in Variant::ALL {
        let profile = miniature(variant);
        let bytes = serde_json::to_vec(&synthetic(variant).unwrap()).unwrap();
        let mut inv: Inventory = serde_json::from_slice(&bytes).unwrap();
        let detected = detect(&inv).unwrap();
        assert_eq!(detected.variant, Some(variant));
        assert_eq!(profile.blocks, 2);
        assert!((128..=256).contains(&profile.hidden));
        let ready = matches!(variant, Variant::Klein4B | Variant::Ideogram46);
        assert_eq!(
            detected.execution,
            if ready {
                ExecutionStatus::ExecutionReady
            } else {
                ExecutionStatus::RecognizedPending
            }
        );
        assert_eq!(profile.execution, detected.execution);
        inv.config = json!({});
        assert_eq!(detect(&inv).unwrap().family, variant.family());
        let checked =
            validate_pipeline(&profile, &inv, Some(&profile.text), Some(&profile.vae)).unwrap();
        assert_eq!(checked.weight_bytes, profile.dense_bytes(2).unwrap());
        assert_eq!(checked.certification, Certification::InventoryVerified);
        assert_eq!(profile.certification, Certification::Recognized);
        assert!(spec(variant).dense_bytes(2).unwrap() > checked.weight_bytes);
    }
}

#[test]
fn ambiguous_variants_require_evidence() {
    for (v, class) in [
        (Variant::Kontext, "FluxKontextPipeline"),
        (Variant::QwenImageEdit, "QwenImageEditPipeline"),
        (Variant::ZImageTurbo, "ZImageTurboPipeline"),
    ] {
        let mut inv = synthetic(v).unwrap();
        inv.config = json!({});
        assert_eq!(detect(&inv).unwrap().variant, None);
        inv.model_index = json!({"_class_name":class});
        assert_eq!(detect(&inv).unwrap().variant, Some(v));
    }
}

#[test]
fn split_and_alias_layouts_cover_all_stacks() {
    for v in Variant::ALL {
        let s = miniature(v);
        let mut inv = synthetic(v).unwrap();
        for t in &s.tensors {
            if !t.split.is_empty() {
                inv.tensors.remove(&t.primary.name).unwrap();
                for part in &t.split {
                    inv.insert(
                        part.name.clone(),
                        Tensor::new(part.shape.clone(), Dtype::Safe(SafeDtype::F16)).unwrap(),
                    )
                    .unwrap();
                }
            } else if let Some(alias) = t.aliases.first() {
                let tensor = inv.tensors.remove(&t.primary.name).unwrap();
                inv.insert(alias.clone(), tensor).unwrap();
            }
        }
        let checked = validate(&s, &inv).unwrap();
        assert_eq!(checked.weight_bytes, s.dense_bytes(2).unwrap());
        assert!(checked.mappings.iter().any(|names| names.len() == 3));
    }
}

#[test]
fn production_shapes_match_runtime_contracts() {
    let shape = |v, name: &str| {
        spec(v)
            .tensors
            .into_iter()
            .find(|t| t.primary.name == name)
            .unwrap()
            .primary
            .shape
    };
    assert_eq!(
        shape(Variant::Klein4B, "single_blocks.19.linear1.weight"),
        [27648, 3072]
    );
    assert_eq!(
        shape(Variant::Klein4B, "double_blocks.4.txt_mlp.0.weight"),
        [18432, 3072]
    );
    assert_eq!(
        shape(Variant::Ideogram46, "llm_cond_proj.weight"),
        [4608, 53248]
    );
    assert_eq!(
        shape(Variant::Ideogram46, "layers.33.attention.qkv.weight"),
        [13824, 4608]
    );
    assert_eq!(
        shape(Variant::Dev, "single_blocks.37.linear1.weight"),
        [21504, 3072]
    );
    assert_eq!(
        shape(Variant::ZImage, "layers.29.feed_forward.w2.weight"),
        [3840, 10240]
    );
    assert_eq!(
        shape(
            Variant::QwenImage,
            "transformer_blocks.59.attn.add_qkv_proj.weight"
        ),
        [9216, 3072]
    );
}

#[test]
fn missing_guidance_in_a_partial_inventory_is_inconclusive() {
    let mut inv = synthetic(Variant::Dev).unwrap();
    inv.tensors
        .retain(|name, _| name == "vector_in.in_layer.weight");
    assert_eq!(detect(&inv).unwrap().variant, Some(Variant::Dev));
    inv.config = json!({});
    assert_eq!(detect(&inv).unwrap().variant, None);
    inv.model_index = json!({"_class_name":"FluxKontextPipeline"});
    assert_eq!(detect(&inv).unwrap().variant, Some(Variant::Kontext));
    inv.model_index = json!({});
    inv.config = json!({"guidance_embeds":false});
    assert_eq!(detect(&inv).unwrap().variant, Some(Variant::Schnell));
}

#[test]
fn comfy_physical_names_and_collisions() {
    for v in Variant::ALL {
        let mut inv = synthetic(v).unwrap();
        let spec = miniature(v);
        let baseline = validate(&spec, &inv).unwrap();
        inv.tensors = inv
            .tensors
            .into_iter()
            .map(|(name, t)| (format!("model.diffusion_model.{name}"), t))
            .collect();
        assert_eq!(detect(&inv).unwrap().variant, Some(v));
        let checked = validate(&spec, &inv).unwrap();
        assert_eq!(baseline.weight_bytes, checked.weight_bytes);
        for (physical, canonical) in checked
            .mappings
            .iter()
            .flatten()
            .zip(baseline.mappings.iter().flatten())
        {
            assert_eq!(physical, &format!("model.diffusion_model.{canonical}"));
            assert!(inv.tensors.contains_key(physical));
        }
        let name = &baseline.mappings[0][0];
        let tensor = inv.tensors[&checked.mappings[0][0]].clone();
        for conflict in [
            tensor,
            Tensor::new(vec![1], Dtype::Safe(SafeDtype::F32)).unwrap(),
        ] {
            inv.tensors.insert(name.clone(), conflict);
            assert_eq!(detect(&inv).unwrap_err().problem, Problem::Duplicate);
            assert_eq!(
                validate(&spec, &inv).unwrap_err().problem,
                Problem::Duplicate
            );
        }
    }
}

#[test]
fn comfy_split_alias_and_malformed_prefixes() {
    for v in Variant::ALL {
        let spec = miniature(v);
        let mut inv = synthetic(v).unwrap();
        for t in &spec.tensors {
            let tensor = inv.tensors.remove(&t.primary.name).unwrap();
            if t.split.is_empty() {
                let name = t.aliases.first().unwrap_or(&t.primary.name);
                inv.insert(format!("model.diffusion_model.{name}"), tensor)
                    .unwrap();
            } else {
                for piece in &t.split {
                    inv.insert(
                        format!("model.diffusion_model.{}", piece.name),
                        Tensor::new(piece.shape.clone(), Dtype::Safe(SafeDtype::F16)).unwrap(),
                    )
                    .unwrap();
                }
            }
        }
        let checked = validate(&spec, &inv).unwrap();
        assert!(checked
            .mappings
            .iter()
            .flatten()
            .all(|n| inv.tensors.contains_key(n)));
        for malformed in [
            "model.diffusion_model.",
            "model.diffusion_model..x",
            "model.diffusion_model.model.diffusion_model.x",
        ] {
            inv.insert(
                malformed.to_owned(),
                Tensor::new(vec![1], Dtype::Safe(SafeDtype::F16)).unwrap(),
            )
            .unwrap();
            assert_eq!(detect(&inv).unwrap_err().problem, Problem::InvalidHeader);
            inv.tensors.remove(malformed);
        }
    }
}
