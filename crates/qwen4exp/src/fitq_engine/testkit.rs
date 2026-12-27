//! Build a signed, self-contained model. All three projection codes run through
//! native kernels. Separate files exercise cold DMA and both logical PLE ranges.
use super::*;

use fitq::code::CodeId;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};
pub(super) const MINI: Shape = Shape {
    layers: 4,
    d: 128,
    ff: 128,
    experts: 2,
    active: 2,
    vocab: 128,
    heads: 1,
    kv: 1,
    keys: 1,
    values: 1,
    rank: 16,
};
fn sha(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
struct Shard {
    header: Value,
    data: Vec<u8>,
}
impl Shard {
    fn new() -> Self {
        Self {
            header: json!({"__metadata__":{"tile_order":"input_major","version":"2.0","format":"fitq","manifest":"fitq_manifest.json"}}),
            data: vec![],
        }
    }
    fn append(&mut self, name: &str, dtype: &str, dims: &[usize], bytes: &[u8]) {
        let start = self.data.len();
        self.data.extend(bytes);
        self.header[name] =
            json!({"dtype":dtype,"shape":dims,"data_offsets":[start,self.data.len()]});
    }
    fn pad(&mut self, align: usize) {
        let n = self.data.len().next_multiple_of(align) - self.data.len();
        if n > 0 {
            self.append(
                &format!("__fitq_pad_{}", self.data.len()),
                "U8",
                &[n],
                &vec![0; n],
            )
        }
    }
    fn write(&mut self, dir: &Path, index: usize) -> Value {
        self.pad(16384);
        let h = self.header.to_string();
        let base = (h.len() + 8).next_multiple_of(16384);
        let mut data = ((base - 8) as u64).to_le_bytes().to_vec();
        data.extend(h.bytes());
        data.resize(base, 32);
        data.extend(&self.data);
        let file = format!("model-{:05}.safetensors", index + 1);
        fs::write(dir.join(&file), &data).unwrap();
        json!({"group":(["core","experts","mtp","tables","tables"][index]),"file":file,"bytes":data.len(),"data_offset":base,"sha256":sha(&data)})
    }
}
pub(super) struct Fixture {
    root: Value,
    files: [Shard; 5],
}
impl Fixture {
    fn put(
        &mut self,
        name: &str,
        mut r: Value,
        shard: usize,
        parts: Vec<(&str, &str, Vec<usize>, Vec<u8>)>,
    ) {
        let mut digest = Sha256::new();
        let file = &mut self.files[shard];
        for (key, dt, d, b) in parts {
            let st = format!("{name}.{key}");
            file.pad(256);
            file.append(&st, dt, &d, &b);
            digest.update(b);
            r["parts"][key] = json!(st)
        }
        r["shard"] = json!(shard);
        r["layer"] = json!(if name.starts_with("mtp.") { 40 } else { 0 });
        self.root["tensors"][name] = r;
        self.root["meta"]["tensor_sha256"][name] = json!(format!("{:x}", digest.finalize()))
    }
    fn bf(&mut self, name: &str, shape: &[usize]) {
        let data = (0..shape.iter().product::<usize>())
            .flat_map(|i| {
                let v = if name.contains("norm") {
                    1.
                } else {
                    ((i * 31 + i / 43 + 17) % 53) as f32 / 1024. - 0.025
                };
                half::bf16::from_f32(v).to_le_bytes()
            })
            .collect();
        self.bf_data(name, shape, data);
    }
    fn bf_data(&mut self, name: &str, shape: &[usize], data: Vec<u8>) {
        self.put(
            name,
            json!({"kind":"exact","dtype":"BF16","shape":shape,"role":"native"}),
            if name.starts_with("mtp.") { 2 } else { 0 },
            vec![("data", "BF16", shape.to_vec(), data)],
        )
    }
    fn matrix(&mut self, name: &str, k: usize, n: usize, code: CodeId) {
        let sign = format!("sign.{k}");
        if self.root["tensors"][&sign].is_null() {
            self.put(
                &sign,
                json!({"kind":"signs","n":k,"block":128,"role":"signs","shape":[k]}),
                0,
                vec![("bits", "U32", vec![k / 32], vec![0x69; k / 8])],
            )
        }
        let bytes = code.spec().tile_bytes;
        let expert = name.contains(".experts.");
        let stream = (0..n * k / 256 * bytes)
            .map(|i| (i * 59 + i / 11 + name.len()) as u8)
            .collect();
        self.put(name,json!({"kind":"packed","shape":[n,k],"role":if expert{"expert"}else{"core"},"code":code.name(),"effort":"1","tile_order":"input_major","rot_in":128,"rot_out":128,"sign_in":sign}),if name.starts_with("mtp."){2}else if expert{1}else{0},vec![("out_signs","U32",vec![n/32],vec![0xa5;n/8]),("s_row","F32",vec![n],0.02f32.to_le_bytes().repeat(n)),("streams","U32",vec![k/16,n/16,bytes/4],stream)])
    }
    fn mix(&mut self, p: &str, inj: bool) {
        self.bf(&format!("{p}.hc_norm.weight"), &[512]);
        self.bf(&format!("{p}.input_mix_weight_down.weight"), &[16, 512]);
        self.bf(&format!("{p}.input_mix_weight_up.weight"), &[512, 16]);
        if inj {
            self.bf(&format!("{p}.block_inject_weight.weight"), &[4, 512])
        }
    }
    fn layer(&mut self, p: &str, qsa: bool) {
        self.mix(&format!("{p}.attn_hyper_connection"), true);
        self.mix(&format!("{p}.mlp_hyper_connection"), true);
        if qsa {
            self.matrix(
                &format!("{p}.self_attn.indexer.index_qk_proj.weight"),
                128,
                640,
                CodeId::Fq6,
            );
            for a in ["q", "k"] {
                self.bf(
                    &format!("{p}.self_attn.indexer.{a}_layernorm.weight"),
                    &[128],
                );
            }
            for (w, k, n) in [
                ("q", 128, 512),
                ("k", 128, 256),
                ("v", 128, 256),
                ("o", 256, 128),
            ] {
                self.matrix(&format!("{p}.self_attn.{w}_proj.weight"), k, n, CodeId::Fq6)
            }
            for a in ["q", "k"] {
                self.bf(&format!("{p}.self_attn.{a}_norm.weight"), &[256])
            }
        } else {
            let a = format!("{p}.linear_attn");
            for (w, n) in [("in_proj_qkv", 384), ("in_proj_z", 128), ("out_proj", 128)] {
                self.matrix(&format!("{a}.{w}.weight"), 128, n, CodeId::Fq6)
            }
            for w in ["a", "b"] {
                self.bf(&format!("{a}.in_proj_{w}.weight"), &[1, 128])
            }
            self.bf(&format!("{a}.conv1d.weight"), &[384, 1, 4]);
            self.bf(&format!("{a}.norm.weight"), &[128]);
            for w in ["A_log", "dt_bias"] {
                self.bf(&format!("{a}.{w}"), &[1])
            }
        }
        self.bf(&format!("{p}.mlp.gate.weight"), &[2, 128]);
        self.bf(&format!("{p}.mlp.shared_expert_gate.weight"), &[1, 128]);
        for w in ["gate", "up", "down"] {
            for (e, c) in [
                ("experts.0", CodeId::Fq2p5),
                ("experts.1", CodeId::Fq3p5),
                ("shared_expert", CodeId::Fq6),
            ] {
                self.matrix(&format!("{p}.mlp.{e}.{w}_proj.weight"), 128, 128, c)
            }
        }
    }
    pub(super) fn write(dir: &Path) {
        Self::build(dir, &[]);
    }
    fn build(dir: &Path, sequence: &[u8]) {
        let mut f = Self {
            root: json!({"format":"FITQ","version":2,"tile_order":"input_major","meta":{"snapshot":"2.0","model":{"config_sha256":"a".repeat(64)},"names":{"layers":"model.language_model.layers.","experts":"mlp.experts","embedding":"model.language_model.embed_tokens.weight","head":"lm_head.weight"},"tensor_sha256":{},"signature":"0".repeat(64)},"tensors":{}}),
            files: std::array::from_fn(|_| Shard::new()),
        };
        let embed = format!("{ROOT}.embed_tokens.weight");
        if sequence.is_empty() {
            f.bf(&embed, &[128, 128]);
            f.matrix("lm_head.weight", 128, 128, CodeId::Fq6);
        } else {
            // A dominant one-hot residual and a sparse readout make the
            // chosen ASCII transitions win through the real causal graph.
            let mut embeddings = vec![half::bf16::ZERO; 128 * 128];
            let mut head = embeddings.clone();
            for i in 0..128 {
                embeddings[129 * i] = half::bf16::from_f32(128.);
            }
            for pair in sequence.windows(2) {
                head[usize::from(pair[1]) * 128 + usize::from(pair[0])] = half::bf16::ONE;
            }
            for (name, data) in [(embed.as_str(), embeddings), ("lm_head.weight", head)] {
                f.bf_data(
                    name,
                    &[128, 128],
                    data.into_iter().flat_map(half::bf16::to_le_bytes).collect(),
                );
            }
        }
        f.mix(&format!("{ROOT}.hyper_connection_mixer"), false);
        for l in 0..4 {
            f.layer(&format!("{ROOT}.layers.{l}"), l == 3)
        }
        f.layer("mtp.layers.0", true);
        f.mix("mtp.hyper_connection_mixer", false);
        for (n, d) in [("embedding", 128), ("hidden", 512)] {
            f.bf(&format!("mtp.pre_fc_norm_{n}.weight"), &[d]);
            f.bf(&format!("mtp.fc_{n}.weight"), &[128, 128])
        }
        let p = format!("{ROOT}.layers.1.ple");
        for a in ["query", "key", "conv"] {
            f.bf(&format!("{p}.norm_{a}.weight"), &[512])
        }
        f.bf(&format!("{p}.key_proj.weight"), &[512, 2048]);
        f.bf(&format!("{p}.value_proj.weight"), &[128, 2048]);
        f.bf(&format!("{p}.conv1d.weight"), &[512, 1, 4]);
        for (name, values) in [
            (
                "ngram_heads_offsets",
                (0u64..16).map(|x| x * 2).collect::<Vec<_>>(),
            ),
            ("ngram_heads_vocab_sizes", vec![2; 16]),
            ("layer_multipliers", vec![23, 31, 43]),
        ] {
            let n = values.len();
            f.put(
                &format!("{p}.ple_embedding.{name}"),
                json!({"shape":[n],"dtype":"I64","kind":"exact","role":"native"}),
                0,
                vec![(
                    "data",
                    "I64",
                    vec![n],
                    values.into_iter().flat_map(u64::to_le_bytes).collect(),
                )],
            )
        }
        for i in 0..2 {
            let bytes = (0..16)
                .flat_map(|j| {
                    half::bf16::from_f32((i * 16 + j) as f32 / 32.)
                        .to_le_bytes()
                        .repeat(128)
                })
                .collect();
            f.put(
                &format!("{p}.ple_embedding.ngram_embedding.shard_{i}.weight"),
                json!({"kind":"exact","role":"table","shape":[16,128],"dtype":"BF16"}),
                3 + i,
                vec![("data", "BF16", vec![16, 128], bytes)],
            )
        }
        f.root["meta"]["shards"] = json!(f
            .files
            .iter_mut()
            .enumerate()
            .map(|(i, s)| s.write(dir, i))
            .collect::<Vec<_>>());
        let mut tensors = f.root["tensors"].clone();
        for r in tensors.as_object_mut().unwrap().values_mut() {
            let r = r.as_object_mut().unwrap();
            r.remove("parts");
            r.remove("shard");
        }
        f.root.sort_all_objects();
        tensors.sort_all_objects();
        f.root["meta"]["weights_sha256"] = json!(sha(
            json!({"tensor_sha256":f.root["meta"]["tensor_sha256"],"tensors":tensors})
                .to_string()
                .as_bytes()
        ));
        f.root.sort_all_objects();
        f.root["meta"]["signature"] = json!(sha(f.root.to_string().as_bytes()));
        fs::write(dir.join("fitq_manifest.json"), f.root.to_string()).unwrap();
        fs::write(dir.join("config.json"),json!({"model_type":"qwen4_moe","text_config":{"num_hidden_layers":4,"hidden_size":128,"num_experts":2,"num_experts_per_tok":2,"moe_intermediate_size":128,"eos_token_id":0}}).to_string()).unwrap();
    }
}

/// Signed synthetic checkpoint for native integration tests, not accepted by new().
pub fn write(dir: &Path) {
    Fixture::write(dir);
}
/// Signed miniature with a reproducible greedy continuation for HTTP tests.
pub fn write_sequence(dir: &Path, sequence: &[u8]) {
    assert!(sequence.is_ascii() && sequence.len() >= 2);
    Fixture::build(dir, sequence);
}
pub fn session<'a>(views: &'a Views<'_>) -> Result<FitqQwen4Engine<'a>> {
    FitqQwen4Engine::load(
        views,
        FitqExpertResidency::Resident,
        None,
        false,
        MINI,
        4096,
    )
}

/// Exercise the same synthetic checkpoint with the independent draft KV.
pub fn mtp_session<'a>(views: &'a Views<'_>) -> Result<FitqQwen4Engine<'a>> {
    FitqQwen4Engine::load(views, FitqExpertResidency::Resident, None, true, MINI, 4096)
}
