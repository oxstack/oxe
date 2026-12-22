//! Checked geometry for the Nano 95B preview only. GGUF encodes the stage
//! pattern via three per-block arrays. Rank, clamp, shortcut and draft depth
//! are architecture constants there, not separate converter metadata.
use gguf::{Header, Value};
use serde_json::Value as Json;

const PATTERN: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    Gdp,
    Dsa,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ffn {
    None,
    Dense,
    Moe,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub mixer: Mixer,
    pub ffn: Ffn,
}
#[derive(Debug, PartialEq, Eq)]
pub struct Descriptor {
    pub trunk: [Block; 40],
    pub mtp: Block,
}

fn layout(pattern: &str) -> Result<Descriptor, String> {
    if pattern.len() != 72 {
        return Err("expected 72 stages".into());
    }
    let mut stages = pattern.bytes().peekable();
    let mtp = Block {
        mixer: Mixer::Dsa,
        ffn: Ffn::Moe,
    };
    let mut trunk = [mtp; 40];
    for block in &mut trunk {
        let mixer = match stages.next() {
            Some(b'M') => Mixer::Gdp,
            Some(b'*') => Mixer::Dsa,
            _ => return Err("expected mixer".into()),
        };
        let ffn = match stages.peek() {
            Some(b'-') => Ffn::Dense,
            Some(b'E') => Ffn::Moe,
            _ => Ffn::None,
        };
        if ffn != Ffn::None {
            stages.next();
        }
        *block = Block { mixer, ffn };
    }
    if stages.next().is_some() || pattern != PATTERN {
        return Err("unsupported Nano stage order".into());
    }
    Ok(Descriptor { trunk, mtp })
}
const PARAMS: &[(&str, u64)] = &[
    ("/dim", 3072),
    ("/max_position_embeddings", 1048576),
    ("/n_layers", 72),
    ("/hidden_dim", 12288),
    ("/n_heads", 16),
    ("/n_kv_heads", 1),
    ("/head_dim", 256),
    ("/vocab_size", 262144),
    ("/dsa/topk", 2048),
    ("/dsa/n_heads", 4),
    ("/dsa/head_dim", 128),
    ("/gdp/n_qk_heads", 24),
    ("/gdp/n_v_heads", 24),
    ("/gdp/qk_head_dim", 128),
    ("/gdp/v_head_dim", 64),
    ("/gdp/num_householder", 3),
    ("/gdp/conv_kernel_size", 4),
    ("/residual/wide_residual/num_residuals", 3),
    ("/moe/num_experts", 512),
    ("/moe/num_experts_per_tok", 10),
    ("/moe/expert_latent_dim", 768),
    ("/moe/expert_hidden_dim", 4096),
    ("/moe/num_shared_experts", 1),
    ("/mtp/depth", 3),
    ("/mtp/n_layers", 1),
    ("/mtp/dsa/topk", 2048),
    ("/mtp/dsa/n_heads", 4),
    ("/mtp/dsa/head_dim", 128),
    ("/quantization/block_size_in", 32),
    ("/quantization/block_size_out", 1),
];
const GGUF: &[(&str, u64)] = &[
    ("block_count", 41),
    ("context_length", 1048576),
    ("nextn_predict_layers", 1),
    ("embedding_length", 3072),
    ("attention.head_count", 16),
    ("attention.key_length", 256),
    ("attention.value_length", 256),
    ("attention.indexer.head_count", 4),
    ("attention.indexer.key_length", 128),
    ("attention.indexer.top_k", 2048),
    ("ssm.group_count", 24),
    ("ssm.time_step_rank", 24),
    ("ssm.state_size", 128),
    ("ssm.inner_size", 1536),
    ("ssm.conv_kernel", 4),
    ("hyper_connection.count", 3),
    ("expert_count", 512),
    ("expert_used_count", 10),
    ("expert_shared_count", 1),
    ("moe_latent_size", 768),
    ("expert_gating_func", 2),
];

impl Descriptor {
    pub(crate) fn nano() -> Self {
        layout(PATTERN).expect("fixed Nano layout")
    }
    pub const MTP_DEPTH: usize = 3;
    pub const DIM: usize = 3072;
    pub const LATENT: usize = 768;
    pub const HIDDEN: usize = 4096;
    pub const VOCAB: usize = 262144;
    /// Bound allocation planning to a checked number of two-matrix experts.
    pub fn expert_bytes(count: usize) -> Option<usize> {
        count
            .checked_mul(Self::LATENT)?
            .checked_mul(Self::HIDDEN / 32)?
            .checked_mul(17 * 2)
    }
    pub fn from_params(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > 1 << 20 {
            return Err("oversize params.json".into());
        }
        let p: Json = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        for &(key, n) in PARAMS {
            if p.pointer(key).and_then(Json::as_u64) != Some(n) {
                return Err(format!("invalid {key}"));
            }
        }
        for (key, v) in [
            ("/gdp/output_gate", "mamba2"),
            ("/ffn_type", "squared_relu"),
            ("/moe/renorm_strategy", "NORMALIZED_SIGMOID"),
            ("/moe/router_bias_space", "score"),
            ("/mtp/norm_strategy", "megatron"),
            ("/quantization/qformat_weight", "fp8_e4m3"),
            ("/moe/experts_fake_quant", "mxfp4"),
        ] {
            if p.pointer(key).and_then(Json::as_str) != Some(v) {
                return Err(format!("invalid {key}"));
            }
        }
        for key in [
            "/moe/shortcut_moe_pos1",
            "/moe/use_load_balancing_bias",
            "/moe/expert_latent_rms_norm",
            "/mtp/is_moe",
            "/mtp/shortcut_moe",
            "/quantization/use_ue8m0_for_qscales",
        ] {
            if p.pointer(key).and_then(Json::as_bool) != Some(true) {
                return Err(format!("invalid {key}"));
            }
        }
        for (key, v) in [
            ("/squared_relu_tanh_clamp_scale", 16.),
            ("/residual/wide_residual/retention/max_forget", 0.1),
            ("/moe/routed_scale", 3.16),
            ("/norm_eps", 1e-5),
            ("/dsa/norm_eps", 1e-6),
            ("/mtp/dsa/norm_eps", 1e-6),
        ] {
            if p.pointer(key).and_then(Json::as_f64) != Some(v) {
                return Err(format!("invalid {key}"));
            }
        }
        if p.pointer("/gdp/decay/lower_bound")
            .is_some_and(|v| !v.is_null())
            || ["/nope", "/mtp/nope"]
                .iter()
                .any(|key| p.pointer(key).is_some_and(|v| v != "nope"))
            || p.pointer("/gdp/decay/activation")
                .is_some_and(|v| v != "softplus")
        {
            return Err("unsupported attention or GDP decay".into());
        }
        layout(
            p["hybrid_layer_pattern"]
                .as_str()
                .ok_or("missing pattern")?,
        )
    }
    pub fn from_gguf(h: &Header) -> Result<Self, String> {
        if h.architecture() != Some("nemochonk") {
            return Err("expected nemochonk".into());
        }
        let get = |k: &str| h.get(&format!("nemochonk.{k}"));
        if get("ssm.decay_min").is_some_and(|v| v.as_f64() != Some(0.)) {
            return Err("unsupported GDP decay clamp".into());
        }
        for &(key, n) in GGUF {
            if get(key).and_then(Value::as_u64) != Some(n) {
                return Err(format!("invalid {key}"));
            }
        }
        if get("expert_weights_norm").and_then(Value::as_bool) != Some(true)
            || get("router_bias_space").and_then(Value::as_str) != Some("score")
        {
            return Err("invalid routing".into());
        }
        for (key, v) in [
            ("expert_weights_scale", 3.16f32),
            ("attention.layer_norm_rms_epsilon", 1e-5),
            ("attention.layer_norm_epsilon", 1e-6),
        ] {
            if get(key).and_then(Value::as_f64).map(|f| f as f32) != Some(v) {
                return Err(format!("invalid {key}"));
            }
        }
        if get("vocab_size").is_some_and(|n| n.as_u64() != Some(Self::VOCAB as u64)) {
            return Err("inconsistent vocab_size".into());
        }
        let vocab = match h.get("tokenizer.ggml.tokens") {
            Some(Value::LongArray { item_type: 8, len }) => Some(*len),
            Some(Value::Array(a)) => Some(a.len() as u64),
            None => get("vocab_size").and_then(Value::as_u64),
            _ => None,
        };
        if vocab != Some(Self::VOCAB as u64) {
            return Err("invalid vocab".into());
        }
        let desc = layout(PATTERN)?;
        for key in [
            "attention.head_count_kv",
            "feed_forward_length",
            "expert_feed_forward_length",
        ] {
            let Some(Value::Array(a)) = get(key) else {
                return Err(format!("missing {key} array"));
            };
            if a.len() != 41 {
                return Err(format!("invalid {key} length"));
            }
            for (i, b) in desc.trunk.iter().chain([&desc.mtp]).enumerate() {
                let n = match key {
                    "attention.head_count_kv" => u64::from(b.mixer == Mixer::Dsa),
                    "feed_forward_length" if b.ffn == Ffn::Dense => 12288,
                    "expert_feed_forward_length" if b.ffn == Ffn::Moe => 4096,
                    _ => 0,
                };
                if a[i].as_u64() != Some(n) {
                    return Err(format!("invalid {key}[{i}]"));
                }
            }
        }
        Ok(desc)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    const NANO: &[u8] = include_bytes!("../tests/nano.json");
    pub(crate) fn header() -> Header {
        let mut metadata = vec![(
            "general.architecture".into(),
            Value::Str("nemochonk".into()),
        )];
        let mut push = |key: &str, v| metadata.push((format!("nemochonk.{key}"), v));
        for &(key, n) in GGUF {
            push(key, Value::U64(n))
        }
        push("vocab_size", Value::U32(262144));
        push("expert_weights_norm", Value::Bool(true));
        push("router_bias_space", Value::Str("score".into()));
        push("expert_weights_scale", Value::F32(3.16));
        push("attention.layer_norm_rms_epsilon", Value::F32(1e-5));
        push("attention.layer_norm_epsilon", Value::F32(1e-6));
        let array = |f: fn(usize) -> u32| Value::Array((0..41).map(|i| Value::U32(f(i))).collect());
        push(
            "attention.head_count_kv",
            array(|i| u32::from(matches!(i, 3 | 7 | 12 | 17 | 22 | 27 | 32 | 36 | 40))),
        );
        push(
            "feed_forward_length",
            array(|i| {
                if matches!(i, 0 | 1 | 38 | 39) {
                    12288
                } else {
                    0
                }
            }),
        );
        push(
            "expert_feed_forward_length",
            array(|i| {
                if matches!(i, 0..=2 | 6 | 11 | 16 | 21 | 26 | 31 | 35 | 38 | 39) {
                    0
                } else {
                    4096
                }
            }),
        );
        Header {
            version: 3,
            metadata,
            tensors: vec![],
            data_offset: 0,
            header_bytes_read: 0,
        }
    }
    #[test]
    fn same_geometry() {
        let d = Descriptor::from_params(NANO).unwrap();
        assert_eq!(Descriptor::from_gguf(&header()).unwrap(), d);
        assert_eq!(d.trunk.iter().filter(|b| b.ffn == Ffn::Moe).count(), 28);
        assert_eq!(Descriptor::expert_bytes(1), Some(3342336));
        assert_eq!(Descriptor::expert_bytes(usize::MAX), None);
    }
    #[test]
    fn reject_bad_shapes() {
        for &(path, _) in PARAMS {
            let mut p: Json = serde_json::from_slice(NANO).unwrap();
            *p.pointer_mut(path).unwrap() = Json::from(u64::MAX);
            assert!(Descriptor::from_params(&serde_json::to_vec(&p).unwrap()).is_err());
        }
        assert!(layout(&PATTERN.replacen('M', "E", 1)).is_err());
        assert!(layout(&PATTERN.replacen('M', "*", 1)).is_err());
        let mut h = header();
        let Value::Array(a) = &mut h.metadata.last_mut().unwrap().1 else {
            unreachable!()
        };
        a[40] = Value::U32(0);
        assert!(Descriptor::from_gguf(&h).is_err());
        for i in 0..header().metadata.len() {
            let mut h = header();
            h.metadata.remove(i);
            assert!(Descriptor::from_gguf(&h).is_err());
        }
    }
}
