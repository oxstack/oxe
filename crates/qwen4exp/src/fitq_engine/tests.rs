//! Build a signed, self-contained model. All three projection codes run through
//! native kernels. Separate files exercise cold DMA and both logical PLE ranges.
use super::*;
use crate::fitq_model::{reply_prior, FitqModel};
use fitq::code::CodeId;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};
const MINI: Shape = Shape {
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
        json!({"file":file,"bytes":data.len(),"data_offset":base,"sha256":sha(&data)})
    }
}
struct Fixture {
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
    fn write(dir: &Path) {
        let mut f = Self {
            root: json!({"format":"FITQ","version":2,"tile_order":"input_major","meta":{"snapshot":"2.0","model":{"config_sha256":"a".repeat(64)},"names":{"layers":"model.language_model.layers.","experts":"mlp.experts","embedding":"model.language_model.embed_tokens.weight","head":"lm_head.weight"},"tensor_sha256":{},"signature":"0".repeat(64)},"tensors":{}}),
            files: std::array::from_fn(|_| Shard::new()),
        };
        f.bf(&format!("{ROOT}.embed_tokens.weight"), &[128, 128]);
        f.matrix("lm_head.weight", 128, 128, CodeId::Fq6);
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
        f.root["meta"]["weights_sha256"] = json!(sha(
            json!({"tensor_sha256":f.root["meta"]["tensor_sha256"],"tensors":tensors})
                .to_string()
                .as_bytes()
        ));
        f.root["meta"]["signature"] = json!(sha(f.root.to_string().as_bytes()));
        fs::write(dir.join("fitq_manifest.json"), f.root.to_string()).unwrap();
        fs::write(dir.join("config.json"),json!({"model_type":"qwen4_moe","text_config":{"num_hidden_layers":4,"hidden_size":128,"num_experts":2,"num_experts_per_tok":2,"moe_intermediate_size":128,"eos_token_id":0}}).to_string()).unwrap();
    }
}
#[test]
fn miniature() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    Fixture::write(path);
    let model = FitqModel::open(path, false).unwrap();
    let views = model.load().unwrap();
    let mut ple = views.ple(4096).unwrap();
    let mut data = [0.; 2048];
    ple.gather(
        std::array::from_fn(|i| if i % 2 == 0 { 15 } else { 16 }),
        &mut data,
    )
    .unwrap();
    assert_eq!(ple.reads(), 2);
    for (i, x) in data.iter().enumerate() {
        assert_eq!(*x, (15 + (i / 128) % 2) as f32 / 32.)
    }
    let mut plain = FitqQwen4Engine::load(
        &views,
        FitqExpertResidency::Resident,
        None,
        false,
        MINI,
        4096,
    )
    .unwrap();
    let mut draft = FitqQwen4Engine::load(
        &views,
        FitqExpertResidency::Streamed { hot_bytes: 1 },
        None,
        true,
        MINI,
        4096,
    )
    .unwrap();
    let prompt: Vec<_> = (1..=17).collect();
    assert!(plain.set_context(4096, 8960 * 2048).is_err());
    plain.set_context(4096, 8960 * 4096).unwrap();
    let mut logits = vec![];
    for &tok in &prompt {
        logits = plain.step(tok).unwrap()
    }
    let batch = draft.prefill(&mut Executor::Cpu, &prompt).unwrap();
    assert_eq!(logits, batch);
    let cpus = sched::online_allowed_cpus();
    if cpus.len() >= 2
        && cpus[..2].iter().all(|&id| {
            sched::placement::read_l2_cluster_from_sysfs(Path::new("/sys/devices/system/cpu"), id)
                .is_some()
        })
    {
        let pool = sched::Pool::new(&cpus[..2], std::time::Duration::ZERO).unwrap();
        let team = crate::fitq_experts::CpuTeam::new(&pool).unwrap();
        let mut parallel = FitqQwen4Engine::load(
            &views,
            FitqExpertResidency::Resident,
            None,
            false,
            MINI,
            4096,
        )
        .unwrap();
        assert_eq!(
            parallel
                .prefill(&mut Executor::CpuTeam(&team), &prompt)
                .unwrap(),
            logits
        );
    }
    assert!(logits.iter().any(|x| *x != 0.));
    let mtp_len = |e: &FitqQwen4Engine<'_>| match &e.mtp.as_ref().unwrap().layer.attention {
        Attention::Qsa(qsa) => qsa.len(),
        Attention::Gdn(_) => unreachable!(),
    };
    assert_eq!(mtp_len(&draft), draft.position());
    assert_eq!(draft.experts.cold_reads(), 24);
    for _ in 0..4 {
        let token = greedy(&logits).unwrap() as u32;
        logits = plain.step(token).unwrap();
        assert_eq!(
            draft.verified_step(token).unwrap().0,
            greedy(&logits).unwrap()
        );
        assert_eq!(mtp_len(&draft), draft.position());
    }
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
    let sampled = draft.sampled_step(3, 0.7, [0.5, 0.25, 0.75]).unwrap();
    assert!(sampled < MINI.vocab);
    let weights = model.active_weights().unwrap();
    drop(draft);
    drop(plain);
    drop(views);
    fs::remove_file(path.join("model-00003.safetensors")).unwrap();
    assert!(FitqModel::with_dflash2(path, &json!({"config_sha256":"b".repeat(64)})).is_err());
    let ext = FitqModel::with_dflash2(path, &json!({"config_sha256":"a".repeat(64)})).unwrap();
    assert!(ext.active_weights().unwrap().fixed < weights.fixed);
    ext.load().unwrap();
    assert!(model.load().is_err());
}
#[test]
fn prior() {
    use std::io::Write;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reply-ref-00001.safetensors");
    let h = json!({"mu":{"shape":[40,256,512],"dtype":"F32","data_offsets":[0,40*256*512*4]}})
        .to_string();
    let mut file = fs::File::create(&path).unwrap();
    file.write_all(&(h.len() as u64).to_le_bytes()).unwrap();
    file.write_all(h.as_bytes()).unwrap();
    file.write_all(&3f32.to_le_bytes()).unwrap();
    file.write_all(&4f32.to_le_bytes()).unwrap();
    file.set_len(8 + h.len() as u64 + 40 * 256 * 512 * 4)
        .unwrap();
    let norms = reply_prior(&path).unwrap();
    assert_eq!(norms[0], 5.);
    assert!(norms[1..].iter().all(|&x| x == 0.))
}

#[cfg(feature = "npu-device")]
#[test]
#[ignore = "requires a Hexagon v73 FITQ skeleton"]
fn live_fitq_prefill() {
    let dir = tempfile::tempdir().unwrap();
    Fixture::write(dir.path());
    let model = FitqModel::open(dir.path(), false).unwrap();
    let views = model.load().unwrap();
    let session = || {
        FitqQwen4Engine::load(
            &views,
            FitqExpertResidency::Resident,
            None,
            false,
            MINI,
            4096,
        )
        .unwrap()
    };
    let prompt: Vec<_> = (1..=17).collect();
    let baseline = session().prefill(&mut Executor::Cpu, &prompt).unwrap();
    let mut device = oxn::device::Device::open(1).unwrap();
    let result = {
        let mut stage =
            oxn::fitq::Staging::new(&mut device, crate::fitq_npu_prefill::CAPACITY).unwrap();
        session().prefill(&mut Executor::Hexagon(&mut stage), &prompt)
    };
    device.close().unwrap();
    let logits = result.unwrap();
    assert_eq!(greedy(&logits).unwrap(), greedy(&baseline).unwrap());
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
}

#[test]
fn frozen_native() {
    // Keep exact tensors but give every compressed matrix a synthetic t3p5
    // output-major stream and an FP16 scale vector in a signed v1 file.
    let dir = tempfile::tempdir().unwrap();
    Fixture::write(dir.path());
    let folder = fitq::container_v2::Folder::open(dir.path()).unwrap();
    let shards: Vec<_> = (0..5).map(|i| folder.load(i).unwrap()).collect();
    let mut root = json!({"format":"FITQ","version":1,"meta":{"snapshot":"1.0","names":folder.manifest()["meta"]["names"],"tensor_sha256":{},"signature":"0".repeat(64)},"tensors":{}});
    let mut body = vec![];
    for (name, r) in folder.manifest()["tensors"]
        .as_object()
        .unwrap()
        .iter()
        .collect::<std::collections::BTreeMap<_, _>>()
    {
        let mut rec = r.clone();
        let shard = &shards[folder.shard_for(name).unwrap()];
        let fields = rec.as_object_mut().unwrap();
        fields.remove("shard");
        fields.remove("tile_order");
        if r["kind"] == "packed" {
            for (key, v) in json!({"code":"t3p5","unit":0.25,"L":24,"kS":14,"V":4,"centre":21.0})
                .as_object()
                .unwrap()
            {
                rec[key] = v.clone()
            }
        }
        let mut digest = Sha256::new();
        for key in r["parts"]
            .as_object()
            .unwrap()
            .keys()
            .collect::<std::collections::BTreeSet<_>>()
        {
            let data = match key.as_str() {
                "streams" => {
                    let p = folder.plan(name).unwrap();
                    vec![0x53; p.n * p.k / 256 * 112]
                }
                "s_row" => half::f16::from_f32(0.005)
                    .to_le_bytes()
                    .repeat(folder.plan(name).unwrap().n),
                _ => shard.part(name, key).unwrap().to_vec(),
            };
            body.resize(body.len().next_multiple_of(64), 0);
            rec["parts"][key] = json!([body.len(), data.len()]);
            digest.update(&data);
            body.extend(data);
        }
        root["meta"]["tensor_sha256"][name] = json!(format!("{:x}", digest.finalize()));
        root["tensors"][name] = rec;
    }
    root["meta"]["weights_sha256"] = json!(sha(
        json!({"tensor_sha256":root["meta"]["tensor_sha256"],"tensors":root["tensors"]})
            .to_string()
            .as_bytes()
    ));
    root["meta"]["signature"] = json!(sha(root.to_string().as_bytes()));
    let h = root.to_string();
    let base = (16 + h.len()).next_multiple_of(64);
    let mut data = b"FITQ\x01\x00\x00\x00".to_vec();
    data.extend(((base - 16) as u64).to_le_bytes());
    data.extend(h.bytes());
    data.resize(base, 32);
    data.extend(body);
    let path = dir.path().join("model.fitq");
    fs::write(&path, data).unwrap();
    let model = FitqModel::open(&path, false).unwrap();
    let views = model.load().unwrap();
    let mut session = FitqQwen4Engine::load(
        &views,
        FitqExpertResidency::Streamed { hot_bytes: 1 },
        None,
        true,
        MINI,
        4096,
    )
    .unwrap();
    let logits = session.prefill(&mut Executor::Cpu, &[1, 2, 3]).unwrap();
    session
        .verified_step(greedy(&logits).unwrap() as u32)
        .unwrap();
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
}
