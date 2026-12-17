use image_spec::{Dtype, Inventory};

// Match qwen3-te's Mat::from_tensor. Inventory checks row block alignment.
fn encoder_dtype(dtype: &Dtype) -> bool {
    // F32, F16, Q8_0, Q3_K through Q6_K, BF16.
    matches!(dtype, Dtype::Ggml(0 | 1 | 8 | 11..=14 | 30))
}

#[test]
fn qwen3_encoder_accepts_runner_k_quants() {
    for id in 11..=14 {
        assert!(encoder_dtype(&Dtype::Ggml(id)));
    }
    assert!(!encoder_dtype(&Dtype::Ggml(10))); // Q2_K
}

fn encoder_dims(klein: bool) -> (u64, u64) {
    if klein {
        (2560, 9728)
    } else {
        (4096, 12288)
    }
}

fn encoder_config(inv: &Inventory, klein: bool) -> bool {
    let (hidden, ff) = encoder_dims(klein);
    // Mirror Qwen3Config::from_header defaults and its f32 comparisons.
    let head_dim = inv.config["qwen3.attention.key_length"]
        .as_u64()
        .unwrap_or(hidden / 32);
    let theta = inv.config["qwen3.rope.freq_base"]
        .as_f64()
        .unwrap_or(1_000_000.) as f32;
    let eps = inv.config["qwen3.attention.layer_norm_rms_epsilon"]
        .as_f64()
        .unwrap_or(1e-6) as f32;
    inv.config["gguf_architecture"] == "qwen3"
        && inv.config["qwen3.embedding_length"] == hidden
        && inv.config["qwen3.block_count"] == 36
        && inv.config["qwen3.attention.head_count"] == 32
        && inv.config["qwen3.attention.head_count_kv"] == 8
        && inv.config["qwen3.feed_forward_length"] == ff
        && head_dim == 128
        && theta == (if klein { 1_000_000. } else { 5_000_000. })
        && eps == 1e-6
}

pub fn encoder(inv: &Inventory, klein: bool) -> bool {
    let (hidden, ff) = encoder_dims(klein);
    let has = |name: &str, shape: &[u64]| {
        inv.tensors
            .get(name)
            .is_some_and(|t| t.shape == shape && encoder_dtype(&t.dtype))
    };
    encoder_config(inv, klein)
        && has("token_embd.weight", &[151936, hidden])
        && (0..36).all(|i| {
            let layer =
                |suffix: &str, shape: &[u64]| has(&format!("blk.{i}.{suffix}.weight"), shape);
            layer("attn_q", &[4096, hidden])
                && layer("attn_k", &[1024, hidden])
                && layer("attn_v", &[1024, hidden])
                && layer("attn_output", &[hidden, 4096])
                && layer("attn_q_norm", &[128])
                && layer("attn_k_norm", &[128])
                && layer("ffn_gate", &[ff, hidden])
                && layer("ffn_up", &[ff, hidden])
                && layer("ffn_down", &[hidden, ff])
                && layer("attn_norm", &[hidden])
                && layer("ffn_norm", &[hidden])
        })
}

fn float_shape<'a>(inv: &'a Inventory, name: &str) -> Option<&'a [u64]> {
    let t = inv.tensors.get(name)?;
    matches!(t.dtype, Dtype::Safe(d) if d.float()).then_some(t.shape.as_slice())
}

fn pair_shape<'a>(inv: &'a Inventory, base: &str) -> Option<&'a [u64]> {
    let weight = float_shape(inv, &format!("{base}.weight"))?;
    let bias = float_shape(inv, &format!("{base}.bias"))?;
    (bias == [*weight.first()?]).then_some(weight)
}

// Match image_vae::load_resblock, including flattened 1x1 projections.
fn residual(inv: &Inventory, base: &str, shortcut: &str) -> bool {
    let shape = |suffix: &str| pair_shape(inv, &format!("{base}.{suffix}"));
    let Some(&[out, input, 3, 3]) = shape("conv1") else {
        return false;
    };
    if shape("norm1") != Some(&[input])
        || shape("norm2") != Some(&[out])
        || shape("conv2") != Some(&[out, out, 3, 3])
    {
        return false;
    }
    if let Some(w) = shape(shortcut) {
        return w == [out, input, 1, 1] || w == [out, input];
    }
    input == out
        && !["weight", "bias"].iter().any(|part| {
            inv.tensors
                .contains_key(&format!("{base}.{shortcut}.{part}"))
        })
}

// Both layouts consumed by image-vae. Check the input/output channels and
// required decoder stages without unpacking any of their convolution weights.
pub fn decoder(inv: &Inventory) -> bool {
    let has = |name: &str| float_shape(inv, name);
    let pair = |base: &str| pair_shape(inv, base).is_some();
    let either = |a: &str, b: &str| pair(a) || pair(b);
    if !["post_quant_conv", "decoder.post_quant_conv"]
        .iter()
        .any(|k| {
            pair(k)
                && has(&format!("{k}.weight")).is_some_and(|t| t == [32, 32, 1, 1] || t == [32, 32])
        })
        || !pair("decoder.conv_in")
        || !pair("decoder.conv_out")
        || !has("decoder.conv_in.weight").is_some_and(|t| matches!(t, [_, 32, 3, 3]))
        || !has("decoder.conv_out.weight").is_some_and(|t| matches!(t, [3, _, 3, 3]))
        || !either("decoder.norm_out", "decoder.conv_norm_out")
    {
        return false;
    }
    let resnet =
        |a: &str, b: &str| residual(inv, a, "nin_shortcut") || residual(inv, b, "conv_shortcut");
    (0..2).all(|i| {
        resnet(
            &format!("decoder.mid.block_{}", i + 1),
            &format!("decoder.mid_block.resnets.{i}"),
        )
    }) && [
        ("norm", "group_norm"),
        ("q", "to_q"),
        ("k", "to_k"),
        ("v", "to_v"),
        ("proj_out", "to_out.0"),
    ]
    .iter()
    .all(|(a, b)| {
        either(
            &format!("decoder.mid.attn_1.{a}"),
            &format!("decoder.mid_block.attentions.0.{b}"),
        )
    }) && (0..4).all(|i| {
        let native = format!("decoder.up.{}", 3 - i);
        let diff = format!("decoder.up_blocks.{i}");
        (i == 3
            || either(
                &format!("{native}.upsample.conv"),
                &format!("{diff}.upsamplers.0.conv"),
            ))
            && (0..3).all(|j| {
                resnet(
                    &format!("{native}.block.{j}"),
                    &format!("{diff}.resnets.{j}"),
                )
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image_spec::{SafeDtype, Tensor};
    use serde_json::json;

    #[test]
    fn qwen3_header_matches_runner_defaults_and_overrides() {
        fn string(bytes: &mut Vec<u8>, s: &str) {
            bytes.extend((s.len() as u64).to_le_bytes());
            bytes.extend(s.as_bytes());
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(9u64.to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend(8u32.to_le_bytes());
        string(&mut bytes, "qwen3");
        for (key, ty, value) in [
            ("embedding_length", 4u32, 4096),
            ("block_count", 4, 36),
            ("attention.head_count", 4, 32),
            ("attention.head_count_kv", 4, 8),
            ("feed_forward_length", 4, 12288),
            ("attention.key_length", 4, 128),
            ("rope.freq_base", 6, 5_000_000f32.to_bits()),
            ("attention.layer_norm_rms_epsilon", 6, 1e-6f32.to_bits()),
        ] {
            string(&mut bytes, &format!("qwen3.{key}"));
            bytes.extend(ty.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        string(&mut bytes, "w");
        bytes.extend(1u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32) + 4, 0);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("encoder.gguf");
        std::fs::write(&path, bytes).unwrap();
        let mut inv = Inventory::open(path).unwrap();
        let theta = "qwen3.rope.freq_base";
        let eps = "qwen3.attention.layer_norm_rms_epsilon";
        let dim = "qwen3.attention.key_length";
        assert!(encoder_config(&inv, false));
        for (key, bad) in [
            (theta, json!(1_000_000)),
            (eps, json!(1e-5)),
            (dim, json!(64)),
        ] {
            let original = inv.config[key].take();
            assert!(original.is_number());
            inv.config[key] = bad;
            assert!(!encoder_config(&inv, false));
            inv.config[key] = original;
        }
        inv.config[eps].take();
        inv.config[dim].take();
        assert!(encoder_config(&inv, false));
        inv.config[theta].take();
        assert!(!encoder_config(&inv, false));
        inv.config["qwen3.embedding_length"] = json!(2560);
        inv.config["qwen3.feed_forward_length"] = json!(9728);
        assert!(!encoder_config(&inv, true));
        inv.config[dim] = json!(128);
        assert!(encoder_config(&inv, true));
        inv.config[theta] = json!(5_000_000);
        assert!(!encoder_config(&inv, true));
    }

    #[test]
    fn residual_requires_matching_shortcut_for_channel_changes() {
        for (base, shortcut) in [
            ("decoder.up.1.block.0", "nin_shortcut"),
            ("decoder.up_blocks.2.resnets.0", "conv_shortcut"),
        ] {
            let add = |inv: &mut Inventory, name: &str, shape: &[u64]| {
                inv.insert(
                    format!("{base}.{name}"),
                    Tensor {
                        shape: shape.to_vec(),
                        dtype: Dtype::Safe(SafeDtype::F32),
                        bytes: 4 * shape.iter().product::<u64>(),
                    },
                )
                .unwrap();
            };
            let block = |input| {
                let mut inv = Inventory::default();
                for (name, shape) in [
                    ("norm1", &[input][..]),
                    ("conv1", &[2, input, 3, 3]),
                    ("norm2", &[2]),
                    ("conv2", &[2, 2, 3, 3]),
                ] {
                    add(&mut inv, &format!("{name}.weight"), shape);
                    add(&mut inv, &format!("{name}.bias"), &[shape[0]]);
                }
                inv
            };
            assert!(residual(&block(2), base, shortcut));
            let mut inv = block(4);
            assert!(!residual(&inv, base, shortcut));
            add(&mut inv, &format!("{shortcut}.weight"), &[2, 4, 1, 1]);
            assert!(!residual(&inv, base, shortcut));
            add(&mut inv, &format!("{shortcut}.bias"), &[2]);
            assert!(residual(&inv, base, shortcut));
            let key = format!("{base}.{shortcut}.weight");
            inv.tensors.get_mut(&key).unwrap().shape = vec![2, 4];
            assert!(residual(&inv, base, shortcut));
            inv.tensors.get_mut(&key).unwrap().shape = vec![2, 3];
            assert!(!residual(&inv, base, shortcut));
        }
    }
}
