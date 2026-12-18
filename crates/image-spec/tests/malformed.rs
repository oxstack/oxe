use image_spec::{families::*, *};
use serde_json::json;

#[test]
fn i64_is_reserved_for_scalar_counters() {
    let i64_tensor = |shape| Tensor::new(shape, Dtype::Safe(SafeDtype::I64)).unwrap();
    for (name, shape) in [
        ("bn.num_batches_tracked", vec![2]),
        ("bn.num_batches_tracked", vec![1, 1]),
        ("bn.running_mean", vec![1]),
        ("decoder.norm_out.weight", vec![1]),
        ("decoder.conv_in.bias", vec![1]),
        ("other", vec![]),
        ("ema.num_updates", vec![2]),
    ] {
        assert_eq!(
            Inventory::default()
                .insert(name.into(), i64_tensor(shape))
                .unwrap_err()
                .problem,
            Problem::InvalidType
        );
    }
    let s = miniature(Variant::Klein4B);
    let mut inv = synthetic(s.variant).unwrap();
    let linear = inv.tensors.get_mut("img_in.weight").unwrap();
    *linear = i64_tensor(linear.shape.clone());
    assert_eq!(
        validate(&s, &inv).unwrap_err().problem,
        Problem::InvalidType
    );
}

#[test]
fn conflicts_are_not_silently_prioritized() {
    let mut inv = synthetic(Variant::ZImage).unwrap();
    inv.model_index = json!({"_class_name":"FluxPipeline"});
    assert_eq!(
        detect(&inv).unwrap_err().problem,
        Problem::MixedArchitecture
    );
    inv.model_index = json!({});
    inv.tensors
        .extend(synthetic(Variant::Schnell).unwrap().tensors);
    assert_eq!(
        detect(&inv).unwrap_err().problem,
        Problem::MixedArchitecture
    );
    inv.tensors.clear();
    assert_eq!(
        detect(&inv).unwrap_err().problem,
        Problem::UnknownArchitecture
    );
}

#[test]
fn reject_missing_extra_duplicate_and_invalid_shape() {
    let s = miniature(Variant::Klein4B);
    let mut inv = synthetic(s.variant).unwrap();
    let error = |inv: &Inventory| validate(&s, inv).unwrap_err().problem;
    let t = inv.tensors.remove("img_in.weight").unwrap();
    assert_eq!(error(&inv), Problem::MissingTensor);
    inv.insert("x_embedder.weight".into(), t.clone()).unwrap();
    inv.insert("img_in.weight".into(), t.clone()).unwrap();
    assert_eq!(error(&inv), Problem::Duplicate);
    inv.tensors.remove("x_embedder.weight");
    inv.insert("double_blocks.7.unknown".into(), t).unwrap();
    assert_eq!(error(&inv), Problem::UnexpectedTensor);
    inv.tensors.remove("double_blocks.7.unknown");
    inv.tensors
        .get_mut("single_blocks.1.linear1.weight")
        .unwrap()
        .shape
        .reverse();
    assert_eq!(error(&inv), Problem::InvalidShape);
}

#[test]
fn partial_split_and_fused_collisions() {
    let s = miniature(Variant::Ideogram46);
    for role in [Role::Qkv, Role::GateUp] {
        let mut inv = synthetic(s.variant).unwrap();
        let t = s.tensors.iter().find(|t| t.role == role).unwrap();
        let p = &t.split[0];
        inv.insert(
            p.name.clone(),
            Tensor::new(p.shape.clone(), Dtype::Safe(SafeDtype::F32)).unwrap(),
        )
        .unwrap();
        assert_eq!(validate(&s, &inv).unwrap_err().problem, Problem::Duplicate);
        inv.tensors.remove(&t.primary.name);
        let error = validate(&s, &inv).unwrap_err();
        assert_eq!(error.problem, Problem::MissingTensor);
        assert!(error.message.contains(&t.split[1].name));
    }
}

#[test]
fn checked_sizes_and_storage() {
    for dims in [vec![u64::MAX, 2], vec![u64::MAX]] {
        assert_eq!(
            Tensor::new(dims, Dtype::Safe(SafeDtype::F32))
                .unwrap_err()
                .problem,
            Problem::Overflow
        );
    }
    for dims in [vec![], vec![0], vec![32, 1]] {
        assert!(Tensor::new(dims, Dtype::Ggml(8)).is_err());
    }
    let mut inv = Inventory::default();
    for n in ["a", "b"] {
        inv.insert(
            n.into(),
            Tensor::new(vec![1 << 62], Dtype::Safe(SafeDtype::F16)).unwrap(),
        )
        .unwrap();
    }
    assert_eq!(inv.weight_bytes().unwrap_err().problem, Problem::Overflow);
    assert!(spec(Variant::Dev).dense_bytes(u64::MAX).is_err());
}

#[test]
fn missing_components_config_and_dtype() {
    let s = miniature(Variant::QwenImage);
    let mut inv = synthetic(s.variant).unwrap();
    for (text, vae) in [(None, Some(&s.vae)), (Some(&s.text), None)] {
        assert_eq!(
            validate_pipeline(&s, &inv, text, vae).unwrap_err().problem,
            Problem::MissingComponent
        );
    }
    inv.config = json!({"num_layers":u64::MAX});
    assert_eq!(
        validate(&s, &inv).unwrap_err().problem,
        Problem::InvalidConfig
    );
    inv.config = json!({});
    inv.tensors.get_mut("img_in.weight").unwrap().dtype = Dtype::Safe(SafeDtype::U32);
    assert_eq!(
        validate(&s, &inv).unwrap_err().problem,
        Problem::InvalidType
    );
}

#[test]
fn split_projection_requires_consistent_storage() {
    let s = miniature(Variant::ZImage);
    let mut inv = synthetic(s.variant).unwrap();
    inv.tensors
        .remove("layers.0.feed_forward.gate_up.weight")
        .unwrap();
    for (name, dtype) in [("w1", SafeDtype::BF16), ("w3", SafeDtype::F16)] {
        inv.insert(
            format!("layers.0.feed_forward.{name}.weight"),
            Tensor::new(vec![256, 128], Dtype::Safe(dtype)).unwrap(),
        )
        .unwrap();
    }
    assert_eq!(
        validate(&s, &inv).unwrap_err().problem,
        Problem::InvalidType
    );
}

#[test]
fn scalar_metadata_cannot_replace_weights() {
    let spec = miniature(Variant::Klein4B);
    let mut inv = synthetic(spec.variant).unwrap();
    *inv.tensors.get_mut("img_in.weight").unwrap() =
        Tensor::new(vec![], Dtype::Safe(SafeDtype::F32)).unwrap();
    assert_eq!(
        validate(&spec, &inv).unwrap_err().problem,
        Problem::InvalidShape
    );
}
