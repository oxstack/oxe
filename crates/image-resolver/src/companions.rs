use image_spec::{Dtype, Inventory};
use std::collections::BTreeMap;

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

// Match tokenizer::Tokenizer::from_metadata header requirements.
fn encoder_tokenizer(inv: &Inventory) -> bool {
    let model = inv.config["tokenizer.ggml.model"].as_str().unwrap_or("");
    let model_ok = match model {
        "llama" => true,
        "gpt2" => matches!(
            inv.config["tokenizer.ggml.pre"].as_str().unwrap_or(""),
            "qwen2"
                | "deepseek-r1-qwen"
                | "kormo"
                | "f2llmv2"
                | "qwen35"
                | "qwen4"
                | "llama-bpe"
                | "llama3"
                | "minicpm5"
        ),
        _ => false,
    };
    let tokens_ok = inv.config["tokenizer.ggml.token_count"]
        .as_u64()
        .is_some_and(|n| n > 0 && n <= 151_936);
    model_ok && tokens_ok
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
        && encoder_tokenizer(inv)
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

// Mirror image_vae::decoder::flux_decoder_name so native and Diffusers layouts
// share one channel-continuity verifier and alias collisions are rejected.
fn canonical_decoder_name(name: &str) -> String {
    if name.starts_with("post_quant_conv.") {
        return format!("decoder.{name}");
    }
    let mut key = name
        .replace("decoder.conv_norm_out.", "decoder.norm_out.")
        .replace("mid_block.resnets.0.", "mid.block_1.")
        .replace("mid_block.resnets.1.", "mid.block_2.")
        .replace("mid_block.attentions.0.", "mid.attn_1.")
        .replace(".group_norm.", ".norm.")
        .replace(".to_out.0.", ".proj_out.")
        .replace(".to_q.", ".q.")
        .replace(".to_k.", ".k.")
        .replace(".to_v.", ".v.")
        .replace(".conv_shortcut.", ".nin_shortcut.")
        .replace(".upsamplers.0.", ".upsample.")
        .replace(".resnets.", ".block.");
    for i in 0..4 {
        key = key.replace(
            &format!("decoder.up_blocks.{i}."),
            &format!("decoder.up.{}.", 3 - i),
        );
    }
    key
}

fn canonical_pair<'a>(map: &'a BTreeMap<String, &'a [u64]>, base: &str) -> Option<&'a [u64]> {
    let weight = *map.get(&format!("{base}.weight"))?;
    let bias = *map.get(&format!("{base}.bias"))?;
    (bias == [*weight.first()?]).then_some(weight)
}

fn canonical_norm(map: &BTreeMap<String, &[u64]>, base: &str, expected: u64) -> bool {
    expected > 0 && expected.is_multiple_of(32) && canonical_pair(map, base) == Some(&[expected])
}

fn canonical_conv1x1(map: &BTreeMap<String, &[u64]>, base: &str, out: u64, input: u64) -> bool {
    canonical_pair(map, base).is_some_and(|w| w == [out, input, 1, 1] || w == [out, input])
}

fn canonical_conv3x3(map: &BTreeMap<String, &[u64]>, base: &str, out: u64, input: u64) -> bool {
    canonical_pair(map, base) == Some(&[out, input, 3, 3])
}

// Match image_vae::load_resblock, returning (in_channels, out_channels).
fn canonical_residual(map: &BTreeMap<String, &[u64]>, base: &str) -> Option<(u64, u64)> {
    let &[out, input, 3, 3] = canonical_pair(map, &format!("{base}.conv1"))? else {
        return None;
    };
    if !canonical_norm(map, &format!("{base}.norm1"), input)
        || !canonical_norm(map, &format!("{base}.norm2"), out)
        || !canonical_conv3x3(map, &format!("{base}.conv2"), out, out)
    {
        return None;
    }
    let sc = format!("{base}.nin_shortcut");
    let has_w = map.contains_key(&format!("{sc}.weight"));
    let has_b = map.contains_key(&format!("{sc}.bias"));
    if has_w || has_b {
        if !canonical_conv1x1(map, &sc, out, input) {
            return None;
        }
    } else if input != out {
        return None;
    }
    Some((input, out))
}

// Match VaeDecoder::from_safetensors(&st, 32) and VaeDecoder::fits_flux2_budget
// without unpacking convolution weights.
pub fn decoder(inv: &Inventory) -> bool {
    let mut map: BTreeMap<String, &[u64]> = BTreeMap::new();
    for (name, tensor) in &inv.tensors {
        if !(name.starts_with("decoder.") || name.starts_with("post_quant_conv.")) {
            continue;
        }
        if !matches!(tensor.dtype, Dtype::Safe(d) if d.float()) {
            return false;
        }
        if map
            .insert(canonical_decoder_name(name), tensor.shape.as_slice())
            .is_some()
        {
            return false;
        }
    }
    if !canonical_conv1x1(&map, "decoder.post_quant_conv", 32, 32) {
        return false;
    }
    let Some(&[mut ch, 32, 3, 3]) = canonical_pair(&map, "decoder.conv_in") else {
        return false;
    };
    if ch == 0 || ch > 512 || !ch.is_multiple_of(32) {
        return false;
    }
    if canonical_residual(&map, "decoder.mid.block_1") != Some((ch, ch))
        || canonical_residual(&map, "decoder.mid.block_2") != Some((ch, ch))
        || !canonical_norm(&map, "decoder.mid.attn_1.norm", ch)
        || !["q", "k", "v", "proj_out"]
            .iter()
            .all(|p| canonical_conv1x1(&map, &format!("decoder.mid.attn_1.{p}"), ch, ch))
    {
        return false;
    }
    // Runner discovers n_levels via decoder.up.{n}.block.0.conv1.weight and requires n_levels == 4.
    if map.contains_key("decoder.up.4.block.0.conv1.weight") {
        return false;
    }
    for (idx, max_ch) in [512u64, 512, 256, 128].into_iter().enumerate() {
        let level = 3 - idx;
        let mut blocks = 0usize;
        while map.contains_key(&format!("decoder.up.{level}.block.{blocks}.conv1.weight")) {
            let Some((cin, cout)) =
                canonical_residual(&map, &format!("decoder.up.{level}.block.{blocks}"))
            else {
                return false;
            };
            if cin != ch || cout > max_ch {
                return false;
            }
            ch = cout;
            blocks += 1;
        }
        if blocks == 0 {
            return false;
        }
        if level != 0
            && !canonical_conv3x3(&map, &format!("decoder.up.{level}.upsample.conv"), ch, ch)
        {
            return false;
        }
    }
    canonical_norm(&map, "decoder.norm_out", ch)
        && canonical_conv3x3(&map, "decoder.conv_out", 3, ch)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image_spec::{SafeDtype, Tensor};
    use serde_json::json;

    fn string(bytes: &mut Vec<u8>, s: &str) {
        bytes.extend((s.len() as u64).to_le_bytes());
        bytes.extend(s.as_bytes());
    }
    fn qwen_header(klein: bool) -> Vec<u8> {
        let (hidden, ff) = encoder_dims(klein);
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(1u64.to_le_bytes());
        bytes.extend(12u64.to_le_bytes());
        string(&mut bytes, "general.architecture");
        bytes.extend(8u32.to_le_bytes());
        string(&mut bytes, "qwen3");
        for (key, value) in [
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.pre", "qwen2"),
        ] {
            string(&mut bytes, key);
            bytes.extend(8u32.to_le_bytes());
            string(&mut bytes, value);
        }
        string(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend(9u32.to_le_bytes()); // array
        bytes.extend(8u32.to_le_bytes()); // string
        bytes.extend(1u64.to_le_bytes());
        string(&mut bytes, "<|endoftext|>");
        for (key, ty, value) in [
            ("embedding_length", 4u32, hidden as u32),
            ("block_count", 4, 36),
            ("attention.head_count", 4, 32),
            ("attention.head_count_kv", 4, 8),
            ("feed_forward_length", 4, ff as u32),
            ("attention.key_length", 4, 128),
            (
                "rope.freq_base",
                6,
                (if klein { 1_000_000f32 } else { 5_000_000f32 }).to_bits(),
            ),
            ("attention.layer_norm_rms_epsilon", 6, 1e-6f32.to_bits()),
        ] {
            string(&mut bytes, &format!("qwen3.{key}"));
            bytes.extend(ty.to_le_bytes());
            bytes.extend(value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn qwen3_header_matches_runner_defaults_and_overrides() {
        let mut bytes = qwen_header(false);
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
            ("tokenizer.ggml.model", json!("bpe")),
            ("tokenizer.ggml.pre", json!("unsupported")),
            ("tokenizer.ggml.token_count", json!(0)),
            ("tokenizer.ggml.token_count", json!(200_000)),
        ] {
            let original = inv.config[key].take();
            inv.config[key] = bad;
            assert!(!encoder_config(&inv, false), "{key}");
            inv.config[key] = original;
        }
        let saved_pre = inv.config["tokenizer.ggml.pre"].take();
        assert!(!encoder_config(&inv, false));
        inv.config["tokenizer.ggml.model"] = json!("llama");
        assert!(encoder_config(&inv, false));
        inv.config["tokenizer.ggml.model"] = json!("gpt2");
        inv.config["tokenizer.ggml.pre"] = saved_pre;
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

    fn insert_pair(inv: &mut Inventory, base: &str, shape: &[u64]) {
        for (suffix, dims) in [("weight", shape), ("bias", &shape[..1])] {
            inv.insert(
                format!("{base}.{suffix}"),
                Tensor {
                    shape: dims.to_vec(),
                    dtype: Dtype::Safe(SafeDtype::F32),
                    bytes: 4 * dims.iter().product::<u64>(),
                },
            )
            .unwrap();
        }
    }

    fn valid_vae(diffusers: bool) -> Inventory {
        let mut inv = Inventory::default();
        insert_pair(
            &mut inv,
            if diffusers {
                "post_quant_conv"
            } else {
                "decoder.post_quant_conv"
            },
            &[32, 32, 1, 1],
        );
        insert_pair(&mut inv, "decoder.conv_in", &[32, 32, 3, 3]);
        insert_pair(
            &mut inv,
            if diffusers {
                "decoder.conv_norm_out"
            } else {
                "decoder.norm_out"
            },
            &[64],
        );
        insert_pair(&mut inv, "decoder.conv_out", &[3, 64, 3, 3]);
        if diffusers {
            insert_pair(&mut inv, "decoder.mid_block.attentions.0.group_norm", &[32]);
            for p in ["to_q", "to_k", "to_v", "to_out.0"] {
                insert_pair(
                    &mut inv,
                    &format!("decoder.mid_block.attentions.0.{p}"),
                    &[32, 32, 1, 1],
                );
            }
        } else {
            insert_pair(&mut inv, "decoder.mid.attn_1.norm", &[32]);
            for p in ["q", "k", "v", "proj_out"] {
                insert_pair(
                    &mut inv,
                    &format!("decoder.mid.attn_1.{p}"),
                    &[32, 32, 1, 1],
                );
            }
        }
        let mut blocks = if diffusers {
            vec![
                "decoder.mid_block.resnets.0".to_owned(),
                "decoder.mid_block.resnets.1".to_owned(),
            ]
        } else {
            vec![
                "decoder.mid.block_1".to_owned(),
                "decoder.mid.block_2".to_owned(),
            ]
        };
        for i in 0..4 {
            if diffusers {
                if i < 3 {
                    insert_pair(
                        &mut inv,
                        &format!("decoder.up_blocks.{i}.upsamplers.0.conv"),
                        &[32, 32, 3, 3],
                    );
                }
                for j in 0..3 {
                    blocks.push(format!("decoder.up_blocks.{i}.resnets.{j}"));
                }
            } else {
                if i > 0 {
                    insert_pair(
                        &mut inv,
                        &format!("decoder.up.{i}.upsample.conv"),
                        &[32, 32, 3, 3],
                    );
                }
                for j in 0..3 {
                    blocks.push(format!("decoder.up.{i}.block.{j}"));
                }
            }
        }
        let widen = if diffusers {
            "decoder.up_blocks.3.resnets.2"
        } else {
            "decoder.up.0.block.2"
        };
        for block in blocks {
            let out = if block == widen { 64 } else { 32 };
            insert_pair(&mut inv, &format!("{block}.norm1"), &[32]);
            insert_pair(&mut inv, &format!("{block}.conv1"), &[out, 32, 3, 3]);
            insert_pair(&mut inv, &format!("{block}.norm2"), &[out]);
            insert_pair(&mut inv, &format!("{block}.conv2"), &[out, out, 3, 3]);
            if out != 32 {
                let sc = if diffusers {
                    "conv_shortcut"
                } else {
                    "nin_shortcut"
                };
                insert_pair(&mut inv, &format!("{block}.{sc}"), &[64, 32, 1, 1]);
            }
        }
        inv
    }

    // Inspection reads headers only. Use sparse payloads even for the full 4B profile.
    fn sparse_gguf(
        path: &std::path::Path,
        mut bytes: Vec<u8>,
        tensors: Vec<(String, Vec<u64>, u32)>,
    ) {
        bytes[8..16].copy_from_slice(&(tensors.len() as u64).to_le_bytes());
        let mut offset = 0u64;
        for (name, shape, ty) in tensors {
            string(&mut bytes, &name);
            bytes.extend((shape.len() as u32).to_le_bytes());
            for dim in shape.iter().rev() {
                bytes.extend(dim.to_le_bytes());
            }
            bytes.extend(ty.to_le_bytes());
            bytes.extend(offset.to_le_bytes());
            offset += Tensor::new(shape, Dtype::Ggml(ty))
                .unwrap()
                .bytes
                .next_multiple_of(32);
        }
        std::fs::write(path, &bytes).unwrap();
        std::fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_len(bytes.len().next_multiple_of(32) as u64 + offset)
            .unwrap();
    }

    #[test]
    fn klein_manifest_with_batch_norm_counter() {
        use crate::{resolve, Readiness};
        use image_spec::{families, Variant};
        let dir = tempfile::tempdir().unwrap();
        let dit = dir.path().join("dit.gguf");
        let text = dir.path().join("qwen3.gguf");
        let vae = dir.path().join("vae.safetensors");
        let manifest = dir.path().join("manifest.json");
        std::fs::write(
            &manifest,
            json!({"architecture":"flux2-klein","transformer":dit,"text_encoder":text,"vae":vae})
                .to_string(),
        )
        .unwrap();

        let tensors = families::spec(Variant::Klein4B)
            .tensors
            .into_iter()
            .map(|t| {
                let p = t.primary;
                let ty = if crate::klein_dtype(&p.name, p.shape.len(), &Dtype::Ggml(8)) {
                    8
                } else {
                    1
                };
                (p.name, p.shape, ty)
            })
            .collect();
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.resize(24, 0);
        sparse_gguf(&dit, header, tensors);
        let (h, ff) = encoder_dims(true);
        let mut encoder = vec![("token_embd.weight".into(), vec![151936, h], 1)];
        for i in 0..36 {
            for (key, shape) in [
                ("attn_q", vec![4096, h]),
                ("attn_k", vec![1024, h]),
                ("attn_v", vec![1024, h]),
                ("attn_output", vec![h, 4096]),
                ("attn_q_norm", vec![128]),
                ("attn_k_norm", vec![128]),
                ("ffn_gate", vec![ff, h]),
                ("ffn_up", vec![ff, h]),
                ("ffn_down", vec![h, ff]),
                ("attn_norm", vec![h]),
                ("ffn_norm", vec![h]),
            ] {
                encoder.push((format!("blk.{i}.{key}.weight"), shape, 1));
            }
        }
        sparse_gguf(&text, qwen_header(true), encoder);

        for (shape, bad_weight) in [(vec![], false), (vec![1], false), (vec![], true)] {
            let mut header = json!({});
            let mut offset = 8u64;
            header["bn.num_batches_tracked"] =
                json!({"shape":shape,"dtype":"I64","data_offsets":[0,8]});
            for (name, t) in valid_vae(false).tensors {
                let dtype = if bad_weight && name == "decoder.conv_in.weight" {
                    SafeDtype::I64
                } else {
                    SafeDtype::F32
                };
                let end = offset + dtype.size() as u64 * t.shape.iter().product::<u64>();
                header[name] = json!({"shape":t.shape,"dtype":dtype,"data_offsets":[offset,end]});
                offset = end;
            }
            let data = header.to_string();
            let mut bytes = (data.len() as u64).to_le_bytes().to_vec();
            bytes.extend(data.as_bytes());
            std::fs::write(&vae, &bytes).unwrap();
            std::fs::File::options()
                .write(true)
                .open(&vae)
                .unwrap()
                .set_len(bytes.len() as u64 + offset)
                .unwrap();
            let report = resolve(manifest.to_str().unwrap()).unwrap();
            let expected = if bad_weight {
                Readiness::NeedsSetup
            } else {
                Readiness::RunnableNow
            };
            assert_eq!(report.readiness, expected, "{}", report.next_step);
        }
    }

    #[test]
    fn decoder_checks_channel_continuity_attention_and_group_norm() {
        for diffusers in [false, true] {
            let base = valid_vae(diffusers);
            assert!(decoder(&base), "diffusers={diffusers}");

            // Mid-block channel mismatch (conv_in emits 64 while mid blocks expect 32).
            let mut mid_bad = base.clone();
            mid_bad
                .tensors
                .get_mut("decoder.conv_in.weight")
                .unwrap()
                .shape = vec![64, 32, 3, 3];
            mid_bad
                .tensors
                .get_mut("decoder.conv_in.bias")
                .unwrap()
                .shape = vec![64];
            assert!(!decoder(&mid_bad));

            // Attention projection shape mismatch.
            let mut attn_bad = base.clone();
            let q = if diffusers {
                "decoder.mid_block.attentions.0.to_q.weight"
            } else {
                "decoder.mid.attn_1.q.weight"
            };
            attn_bad.tensors.get_mut(q).unwrap().shape = vec![32, 64, 1, 1];
            assert!(!decoder(&attn_bad));

            // Missing channel-changing shortcut.
            let mut sc_bad = base.clone();
            let sc = if diffusers {
                "decoder.up_blocks.3.resnets.2.conv_shortcut.weight"
            } else {
                "decoder.up.0.block.2.nin_shortcut.weight"
            };
            sc_bad.tensors.remove(sc);
            assert!(!decoder(&sc_bad));

            // GroupNorm channels not divisible by 32.
            let mut gn_bad = base.clone();
            let norm_out = if diffusers {
                "decoder.conv_norm_out"
            } else {
                "decoder.norm_out"
            };
            let widen = if diffusers {
                "decoder.up_blocks.3.resnets.2"
            } else {
                "decoder.up.0.block.2"
            };
            let sc_name = if diffusers {
                "conv_shortcut"
            } else {
                "nin_shortcut"
            };
            for (k, s) in [
                (format!("{widen}.conv1.weight"), vec![48, 32, 3, 3]),
                (format!("{widen}.conv1.bias"), vec![48]),
                (format!("{widen}.norm2.weight"), vec![48]),
                (format!("{widen}.norm2.bias"), vec![48]),
                (format!("{widen}.conv2.weight"), vec![48, 48, 3, 3]),
                (format!("{widen}.conv2.bias"), vec![48]),
                (format!("{widen}.{sc_name}.weight"), vec![48, 32, 1, 1]),
                (format!("{widen}.{sc_name}.bias"), vec![48]),
                (format!("{norm_out}.weight"), vec![48]),
                (format!("{norm_out}.bias"), vec![48]),
                ("decoder.conv_out.weight".into(), vec![3, 48, 3, 3]),
            ] {
                gn_bad.tensors.get_mut(&k).unwrap().shape = s;
            }
            assert!(!decoder(&gn_bad));

            // Conflicting native + Diffusers aliases.
            let mut conflict = base.clone();
            insert_pair(
                &mut conflict,
                if diffusers {
                    "decoder.post_quant_conv"
                } else {
                    "post_quant_conv"
                },
                &[32, 32, 1, 1],
            );
            assert!(!decoder(&conflict));
        }
    }
}
