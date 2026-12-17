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

pub fn encoder(inv: &Inventory, klein: bool) -> bool {
    let (hidden, ff) = if klein { (2560, 9728) } else { (4096, 12288) };
    let has = |name: &str, shape: &[u64]| {
        inv.tensors
            .get(name)
            .is_some_and(|t| t.shape == shape && encoder_dtype(&t.dtype))
    };
    inv.config["gguf_architecture"] == "qwen3"
        && inv.config["qwen3.embedding_length"] == hidden
        && inv.config["qwen3.block_count"] == 36
        && inv.config["qwen3.attention.head_count"] == 32
        && inv.config["qwen3.attention.head_count_kv"] == 8
        && inv.config["qwen3.feed_forward_length"] == ff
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

// Both layouts consumed by image-vae. Check the input/output channels and
// required decoder stages without unpacking any of their convolution weights.
pub fn decoder(inv: &Inventory) -> bool {
    let has = |name: &str| {
        inv.tensors
            .get(name)
            .filter(|t| matches!(t.dtype,Dtype::Safe(d) if d.float()))
    };
    let pair = |base: &str| {
        let Some(weight) = has(&format!("{base}.weight")) else {
            return false;
        };
        has(&format!("{base}.bias")).is_some_and(|b| b.shape == [weight.shape[0]])
    };
    let either = |a: &str, b: &str| pair(a) || pair(b);
    if !["post_quant_conv", "decoder.post_quant_conv"]
        .iter()
        .any(|k| {
            pair(k)
                && has(&format!("{k}.weight"))
                    .is_some_and(|t| t.shape == [32, 32, 1, 1] || t.shape == [32, 32])
        })
        || !pair("decoder.conv_in")
        || !pair("decoder.conv_out")
        || !has("decoder.conv_in.weight")
            .is_some_and(|t| matches!(t.shape.as_slice(), [_, 32, 3, 3]))
        || !has("decoder.conv_out.weight")
            .is_some_and(|t| matches!(t.shape.as_slice(), [3, _, 3, 3]))
        || !either("decoder.norm_out", "decoder.conv_norm_out")
    {
        return false;
    }
    let resnet = |a: &str, b: &str| {
        ["norm1", "conv1", "norm2", "conv2"]
            .iter()
            .all(|suffix| either(&format!("{a}.{suffix}"), &format!("{b}.{suffix}")))
    };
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
