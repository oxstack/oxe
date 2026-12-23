//! Independently encode the same small matrices as a four-shard Mistral
//! checkpoint and a GGUF. Keep the real stage metadata for descriptor checks,
//! substituting small tensor dimensions only in the internal test plan.
use super::*;
use crate::descriptor::{Descriptor, Ffn, Mixer};
use crate::weights::DenseQuantMode::{self, *};
#[cfg(test)]
use crate::KV_BYTES;
use serde_json::json;
use std::{collections::BTreeMap, fs};

#[cfg(test)]
const DENSE_MODES: [DenseQuantMode; 10] = [
    Bf16,
    Q8,
    Q4Had,
    Q4HadAgg,
    Q4HadK,
    Q45Had,
    Q45HadV,
    Q4HadHead,
    AllQ4HeadQ5,
    KlArbitrage,
];

const S: Shape = Shape {
    d: 32,
    vocab: 16,
    heads: 2,
    dk: 8,
    dv: 4,
    q: 2,
    att: 8,
    idx: 8,
    ih: 2,
    top: 2,
    latent: 32,
    hidden: 32,
    dense: 32,
    experts: 16,
};
type Entry = (Vec<usize>, &'static str, Vec<u8>);
type Map = BTreeMap<String, Entry>;
fn floats(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|a| a.to_le_bytes()).collect()
}
fn fixtures() -> (Map, Map) {
    let mut st = Map::new();
    let mut gg = Map::new();
    let desc = Descriptor::from_params(include_bytes!("../tests/nano.json")).unwrap();
    let mut stage = 0;
    let mut seed = 12345u32;
    for (b, block) in desc.trunk.iter().chain([&desc.mtp]).enumerate() {
        let p = if b == 40 {
            "mtp_layers.0.".to_owned()
        } else {
            format!("layers.{stage}.")
        };
        let ff = if block.ffn == Ffn::Dense {
            format!("layers.{}.", stage + 1)
        } else {
            p.clone()
        };
        stage += 1 + usize::from(block.ffn != Ffn::None);
        let mut conv = vec![];
        let mut tensor = |src: &str, key: &str, r: usize, c: usize| {
            let name = if let Some(root) = src.strip_prefix('/') {
                root.to_owned()
            } else if src.starts_with("mtp_") {
                src.to_owned()
            } else if src.starts_with("ffn") {
                format!("{ff}{src}")
            } else {
                format!("{p}{src}")
            };
            let target = if let Some(root) = key.strip_prefix('/') {
                root.to_owned()
            } else {
                format!("blk.{b}.{key}")
            };
            let shape = if r == 0 { vec![c] } else { vec![r, c] };
            let mut v: Row = (0..r.max(1) * c)
                .map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let z = ((seed >> 28) as f32 - 7.) / 512.;
                    if src.contains("tok_embeddings") {
                        0.4 + z * 12.
                    } else if (src == "/output.weight" && i < 32)
                        || (src == "mtp_linear.weight" && i / 64 == i % 64)
                        || r == 0 && src.ends_with("norm.weight")
                        || src.starts_with("mtp_norm")
                    {
                        1.
                    } else if src.ends_with("logit") || src.ends_with("A_log") {
                        0.
                    } else if src.contains("conv1d") {
                        0.3 + z
                    } else {
                        z
                    }
                })
                .collect();
            if key == "ffn_up.weight" || key == "ffn_up_shexp.weight" {
                let codes: Vec<u8> = v
                    .iter()
                    .map(|&a| if a < 0. { 0xb8 } else { 0x38 })
                    .collect();
                v = codes
                    .iter()
                    .map(|&b| crate::fp8_e4m3::dequant(b, 121))
                    .collect();
                st.insert(
                    name.replace(".weight", ".qscale_weight"),
                    (vec![r, c / 32], "U8", vec![121; r]),
                );
                st.insert(name, (shape.clone(), "F8_E4M3", codes));
            } else {
                if r > 0 && c >= 32 {
                    for a in &mut v {
                        *a = half::bf16::from_f32(*a).to_f32()
                    }
                    st.insert(
                        name,
                        (
                            shape.clone(),
                            "BF16",
                            v.iter()
                                .flat_map(|a| half::bf16::from_f32(*a).to_le_bytes())
                                .collect(),
                        ),
                    );
                } else {
                    st.insert(name, (shape.clone(), "F32", floats(&v)));
                }
            }
            let mut shape = shape;
            if src.ends_with("retention_logit") {
                shape = vec![3, 3];
                v = vec![0.95, 0., 0., 0., 0.95, 0., 0., 0., 0.95]
            }
            if src.ends_with("read_logit") {
                v.fill(0.5)
            }
            if src.ends_with("write_logit") {
                v.fill(1.)
            }
            if src.ends_with("A_log") {
                v.fill(-1.)
            }
            if block.mixer == Mixer::Gdp
                && matches!(
                    src,
                    "attention.wk.weight"
                        | "attention.wv.weight"
                        | "attention.w_beta.weight"
                        | "attention.k_conv1d.weight"
                        | "attention.v_conv1d.weight"
                )
            {
                let parts: Vec<_> = v.chunks(v.len() / 6).collect();
                v = [0, 3, 1, 4, 2, 5]
                    .into_iter()
                    .flat_map(|i| parts[i].iter().copied())
                    .collect();
            }
            if src.contains("conv1d") {
                conv.extend(v);
                return;
            }
            gg.insert(target, (shape, "F32", floats(&v)));
        };
        if b == 0 {
            tensor("/tok_embeddings.weight", "/token_embd.weight", 16, 32);
            tensor("/output.weight", "/output.weight", 16, 32);
            tensor("/norm.weight", "/output_norm.weight", 0, 32);
            tensor(
                "/wide_residual_readout.read_logit",
                "/hc_head_read.weight",
                0,
                3,
            );
        }
        if b == 40 {
            tensor("mtp_linear.weight", "nextn.eh_proj.weight", 32, 64);
            for (a, k) in [
                ("mtp_norm_e", "enorm"),
                ("mtp_norm_h", "hnorm"),
                ("mtp_norm", "shared_head_norm"),
            ] {
                tensor(&format!("{a}.weight"), &format!("nextn.{k}.weight"), 0, 32)
            }
        } else {
            for (a, k) in [("attention", "attn"), ("ffn", "ffn")] {
                if k == "ffn" && block.ffn == Ffn::None {
                    continue;
                }
                for (f, g) in [
                    ("reader.read_logit", "read"),
                    ("writer.write_logit", "write"),
                    ("writer.discount.retention_logit", "mix"),
                ] {
                    tensor(
                        &format!("{a}_connection.{f}"),
                        &format!("hc_{k}_{g}.weight"),
                        0,
                        3,
                    );
                }
            }
        }
        tensor("attention_norm.weight", "attn_norm.weight", 0, 32);
        tensor("attention.wq.weight", "attn_q.weight", 16, 32);
        if block.mixer == Mixer::Gdp {
            for (a, k, r, c) in [
                ("wk.weight", "attn_k.weight", 48, 32),
                ("wv.weight", "attn_v.weight", 24, 32),
                ("wo.weight", "attn_output.weight", 32, 8),
                ("wo_gate.weight", "attn_gate.weight", 8, 32),
                ("w_beta.weight", "ssm_beta.weight", 6, 32),
                ("w_decay.weight", "ssm_alpha.weight", 2, 32),
                ("decay.dt_bias", "ssm_dt.bias", 0, 2),
                ("decay.A_log", "ssm_a.weight", 0, 2),
                ("o_norm.weight", "ssm_norm.weight", 0, 8),
                ("q_conv1d.weight", "", 16, 4),
                ("k_conv1d.weight", "", 48, 4),
                ("v_conv1d.weight", "", 24, 4),
            ] {
                tensor(&format!("attention.{a}"), k, r, c)
            }
        } else {
            tensor("attention.wk.weight", "attn_k.weight", 8, 32);
            tensor("attention.wv.weight", "attn_v.weight", 8, 32);
            tensor("attention.wo.weight", "attn_output.weight", 32, 16);
            for (a, k, r, c) in [
                ("wk", "attn_k", 8, 32),
                ("wq_b", "attn_q_b", 16, 32),
                ("weights_proj", "proj", 2, 32),
                ("k_norm", "k_norm", 0, 8),
                ("q_input_norm", "q_norm", 0, 32),
            ] {
                tensor(
                    &format!("attention.indexer.{a}.weight"),
                    &format!("indexer.{k}.weight"),
                    r,
                    c,
                );
                if r == 0 {
                    tensor(
                        &format!("attention.indexer.{a}.bias"),
                        &format!("indexer.{k}.bias"),
                        r,
                        c,
                    )
                }
            }
        }
        if block.ffn != Ffn::None {
            tensor("ffn_norm.weight", "ffn_norm.weight", 0, 32)
        }
        if block.ffn == Ffn::Dense {
            tensor("ffn.ffn.w1.weight", "ffn_up.weight", 32, 32);
            tensor("ffn.ffn.w2.weight", "ffn_down.weight", 32, 32);
        }
        if block.ffn == Ffn::Moe {
            if b != 40 {
                tensor("shortcut_moe_reader.read_logit", "hc_moe_read.weight", 0, 3)
            }
            for (a, k, r, c) in [
                ("gate.weight", "ffn_gate_inp.weight", 16, 32),
                ("router_biases", "exp_probs_b.bias", 0, 16),
                (
                    "routed_expert_down_proj.weight",
                    "ffn_latent_down.weight",
                    32,
                    32,
                ),
                (
                    "routed_expert_up_proj.weight",
                    "ffn_latent_up.weight",
                    32,
                    32,
                ),
                ("routed_expert_norm.weight", "ffn_routed_norm.weight", 0, 32),
                (
                    "shortcut_moe_pre_norm.weight",
                    "ffn_pre_exp_norm.weight",
                    0,
                    32,
                ),
                ("shared_experts.w1.weight", "ffn_up_shexp.weight", 32, 32),
                ("shared_experts.w2.weight", "ffn_down_shexp.weight", 32, 32),
            ] {
                tensor(a, k, r, c)
            }
            for (a, k) in [("w1", "up"), ("w2", "down")] {
                let mut merged = vec![];
                for id in 0..16 {
                    let mut data = vec![];
                    for i in 0..32 {
                        let codes: [u8; 32] =
                            std::array::from_fn(|j| ((i * 7 + j * 3 + id + j / 5) % 16) as u8);
                        merged.push(122);
                        for j in 0..16 {
                            merged.push(codes[j] | (codes[j + 16] << 4))
                        }
                        data.extend(codes.chunks(2).map(|x| x[0] | (x[1] << 4)));
                    }
                    let key = format!("{p}experts.{id}.{a}.weight");
                    st.insert(format!("{key}_scale"), (vec![32, 1], "U8", vec![122; 32]));
                    st.insert(key, (vec![32, 16], "U8", data));
                }
                gg.insert(
                    format!("blk.{b}.ffn_{k}_exps.weight"),
                    (vec![16, 32, 32], "MX", merged),
                );
            }
        }
        if !conv.is_empty() {
            gg.insert(
                format!("blk.{b}.ssm_conv1d.weight"),
                (vec![88, 4], "F32", floats(&conv)),
            );
        }
    }
    (st, gg)
}
fn write_st(dir: &Path, map: Map) {
    fs::write(
        dir.join("params.json"),
        include_bytes!("../tests/nano.json"),
    )
    .unwrap();
    let mut index = json!({});
    for i in 0..4 {
        let name = format!("consolidated-{:05}-of-00004.safetensors", i + 1);
        let mut h = json!({});
        let mut data = vec![];
        for (k, (shape, dtype, v)) in map.iter().skip(i).step_by(4) {
            h[k] =
                json!({"shape":shape,"dtype":dtype,"data_offsets":[data.len(),data.len()+v.len()]});
            index[k] = json!(name);
            data.extend_from_slice(v);
        }
        let mut header = h.to_string();
        while !header.len().is_multiple_of(8) {
            header.push(' ')
        }
        let mut buf = (header.len() as u64).to_le_bytes().to_vec();
        buf.extend(header.as_bytes());
        buf.extend(data);
        fs::write(dir.join(name), buf).unwrap();
    }
    fs::write(
        dir.join("consolidated.safetensors.index.json"),
        json!({"weight_map":index}).to_string(),
    )
    .unwrap();
}
#[cfg(test)]
fn write_gg(path: &Path, map: Map) {
    use gguf::Value::*;
    let metadata = crate::descriptor::tests::header().metadata;
    let mut buf = b"GGUF".to_vec();
    macro_rules! put {
        ($x:expr) => {
            buf.extend(($x).to_le_bytes())
        };
    }
    macro_rules! string {
        ($s:expr) => {{
            put!($s.len() as u64);
            buf.extend($s.as_bytes())
        }};
    }
    put!(3u32);
    put!(map.len() as u64);
    put!(metadata.len() as u64);
    for (key, v) in metadata {
        string!(key);
        match v {
            U64(x) => {
                put!(10u32);
                put!(x)
            }
            U32(x) => {
                put!(4u32);
                put!(x)
            }
            Str(x) => {
                put!(8u32);
                string!(x)
            }
            F32(x) => {
                put!(6u32);
                put!(x)
            }
            Bool(x) => {
                put!(7u32);
                buf.push(x as u8)
            }
            Array(a) => {
                put!(9u32);
                put!(4u32);
                put!(a.len() as u64);
                for v in a {
                    put!(v.as_u64().unwrap() as u32)
                }
            }
            _ => unreachable!(),
        }
    }
    let mut data = vec![];
    for (name, (shape, kind, bytes)) in map {
        string!(name);
        put!(shape.len() as u32);
        for n in shape.iter().rev() {
            put!(*n as u64)
        }
        put!(match kind {
            "MX" => 39u32,
            "BF16" => 30u32,
            _ => 0u32,
        });
        put!(data.len() as u64);
        data.extend(bytes);
        data.resize(data.len().next_multiple_of(32), 0);
    }
    buf.resize(buf.len().next_multiple_of(32), 0);
    buf.extend(data);
    fs::write(path, buf).unwrap();
}
#[cfg(feature = "testkit")]
pub fn mini_engine() -> Engine {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    model(dir.path(), 256, Bf16)
}

/// Local multi-session fixture with room for eight trajectories.
#[cfg(feature = "testkit")]
pub fn mini_batch_engine() -> Engine {
    let dir = tempfile::tempdir().unwrap();
    let (mut tensors, _) = fixtures();
    // Remove the standard fixture's forced token 0 so seeded draws diverge.
    tensors.get_mut("output.weight").unwrap().2[..2 * S.d].fill(0);
    write_st(dir.path(), tensors);
    let (f, d) = weights::Files::open(dir.path()).unwrap();
    Engine::new(
        (f.plan(&d, S, true, Bf16).unwrap(), 2048),
        S,
        256,
        INITIAL_DEPTH,
        pool(&[]).unwrap(),
        false,
        || Some(u64::MAX),
    )
    .unwrap()
}

/// A real miniature trunk with a cyclic next-token head for server stop tests.
#[cfg(any(feature = "testkit", all(test, target_os = "macos")))]
pub fn mini_copy_engine() -> Engine {
    copy_engine_with_mode(Bf16)
}

#[cfg(any(feature = "testkit", all(test, target_os = "macos")))]
fn copy_engine_with_mode(mode: DenseQuantMode) -> Engine {
    let dir = tempfile::tempdir().unwrap();
    let mut st = fixtures().0;
    // Preserve the cyclic embedding across the residual stream while
    // retaining nonzero contributions from every mixer and expert.
    for (key, (_, _, bytes)) in &mut st {
        if key.ends_with("retention_logit") {
            *bytes = floats(&[8.; 3]);
        } else if key.ends_with("write_logit") {
            *bytes = floats(&[-5.; 3]);
        }
    }
    for (key, shift) in [("tok_embeddings.weight", 0), ("output.weight", S.vocab - 1)] {
        let bytes = &mut st.get_mut(key).unwrap().2;
        bytes.fill(0);
        for i in 0..S.vocab {
            let start = 2 * (i * S.d + (i + shift) % S.vocab);
            bytes[start..start + 2].copy_from_slice(&half::bf16::ONE.to_le_bytes());
        }
    }
    write_st(dir.path(), st);
    let (f, d) = weights::Files::open(dir.path()).unwrap();
    Engine::new(
        (f.plan(&d, S, true, mode).unwrap(), 464),
        S,
        96,
        23,
        pool(&[]).unwrap(),
        false,
        || Some(u64::MAX),
    )
    .unwrap()
}

fn model(path: &Path, slots: usize, compact: DenseQuantMode) -> Engine {
    model_with_depth(path, slots, compact, INITIAL_DEPTH)
}
fn model_with_depth(
    path: &Path,
    slots: usize,
    compact: DenseQuantMode,
    max_depth: usize,
) -> Engine {
    let (f, d) = weights::Files::open(path).unwrap();
    Engine::new(
        (f.plan(&d, S, true, compact).unwrap(), slots),
        S,
        32,
        max_depth,
        pool(&[]).unwrap(),
        false,
        || Some(u64::MAX),
    )
    .unwrap()
}
#[cfg(test)]
fn bits(row: &Row) -> Vec<u32> {
    row.iter().map(|x| x.to_bits()).collect()
}
#[test]
fn eagle3_taps_draft_and_replay() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let open = |overlay| {
        let mut e = model(dir.path(), 464, Bf16);
        if overlay {
            let plan = &mut Arc::get_mut(&mut e.graph.shared).unwrap().plan;
            plan.eagle3 = Some(crate::eagle3::Eagle3Graft::synthetic(S.d));
            plan.fingerprint[0] ^= 1;
        }
        e.draft_conf = Some(0.);
        e.graph.stats.draft_resident = None;
        e
    };
    let prompt = [1, 3, 4, 6];
    let mut reference = open(false);
    reference.prefill(&prompt[..3]).unwrap();
    let taps = {
        let shared = reference.shared();
        let mut arena = shared.lock().unwrap();
        let cache = &mut arena.cache;
        shared.pool.install(|| {
            let mut streams = reference.graph.embed(&prompt[3..]).unwrap();
            let mut journal = Journal::new();
            [0..1, 1..20, 20..40].map(|range| {
                reference
                    .graph
                    .layers(
                        cache,
                        range,
                        &mut streams,
                        &mut reference.bank,
                        &mut journal,
                        None,
                    )
                    .unwrap();
                crate::graph::read(&streams, &shared.plan.root.v["hc_head_read"], None)
                    .0
                    .remove(0)
            })
        })
    };

    let (mut stock, mut serial, mut spec) = (open(false), open(true), open(true));
    assert_eq!(
        bits(&stock.prefill(&prompt).unwrap()),
        bits(&spec.prefill(&prompt).unwrap())
    );
    serial.prefill(&prompt).unwrap();
    for (i, &value) in spec.last_mtp.iter().enumerate() {
        let projected = f64::from(taps[0][i]) * 0.25
            + f64::from(taps[1][i]) * 0.50
            + f64::from(taps[2][i]) * 0.75;
        assert!((f64::from(value) - projected).abs() < 1e-5);
    }
    assert_eq!(spec.graph.kv.len(), 41);
    assert!(!spec.graph.shared.plan.blocks[40].1.experts.is_empty());

    let saved = checkpoint(&spec);
    assert_eq!(saved.len(), spec.state_size());
    let mut restored = open(true);
    restored
        .load_state(&mut saved.as_slice(), prompt.len())
        .unwrap();
    assert_eq!(restored.last_mtp, spec.last_mtp);
    assert!(stock
        .load_state(&mut saved.as_slice(), prompt.len())
        .is_err());
    let snapshot = spec.snapshot();
    let (extra, rows) = spec.burst(0, &[], 3).unwrap();
    assert!(
        !extra.is_empty(),
        "the native draft must contribute a verified row"
    );
    assert_eq!(rows, restored.burst(0, &[], 3).unwrap().1);
    assert!(spec.graph.stats.attempted[0] > 0);
    for (row, token) in rows.iter().zip(std::iter::once(0).chain(extra)) {
        assert_eq!(bits(row), bits(&serial.decode(token).unwrap()));
    }
    spec.rewind(0).unwrap();
    assert_eq!(checkpoint(&spec), saved);
    spec.restore(&snapshot).unwrap();
    let (_, replayed) = spec.burst(0, &[], 3).unwrap();
    assert_eq!(rows, replayed);
    spec.rewind(1).unwrap();
    restored.rewind(1).unwrap();
    assert_eq!(checkpoint(&spec), checkpoint(&restored));
    let mut plain = open(true);
    plain.prefill(&prompt).unwrap();
    plain.decode(0).unwrap();
    assert_eq!(
        bits(&spec.decode(2).unwrap()),
        bits(&plain.decode(2).unwrap())
    );
    assert_eq!(spec.last_mtp, plain.last_mtp);
}

#[test]
fn formats_streaming_and_rollback() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            let dir = tempfile::tempdir().unwrap();
            let gg = dir.path().join("mini.gguf");
            let (a, b) = fixtures();
            write_st(dir.path(), a);
            write_gg(&gg, b);
            let mut plain = model(&gg, 464, Bf16);
            let mut streamed = model(&gg, 116, Bf16);
            let mut st = model(dir.path(), 116, Bf16);
            // The fixed 100+16 slot assertion below exercises demand-loaded
            // MTP without charging the optional seed bank against those slots.
            st.graph.stats.draft_resident = None;
            Arc::get_mut(&mut st.graph.shared).unwrap().prefix_enabled = false;
            let all: Vec<u8> = plain
                .graph
                .shared
                .plan
                .blocks
                .iter()
                .enumerate()
                .flat_map(|(b, (_, w))| {
                    (0..w.experts.len())
                        .flat_map(move |id| ((b * S.experts + id) as u32).to_le_bytes())
                })
                .collect();
            plain.warm(&all).unwrap();
            for (key, bytes) in plain.graph.warm.take().unwrap() {
                plain
                    .graph
                    .shared
                    .arena
                    .lock()
                    .unwrap()
                    .cache
                    .admit_image(key, bytes)
                    .unwrap()
            }
            assert_eq!(plain.hint().len(), 464 * 4);
            streamed.warm(&all).unwrap();
            let prompt = [1, 3, 4, 6];
            let mut logits = vec![];
            for t in prompt {
                logits = plain.prefill(&[t]).unwrap()
            }
            assert_eq!(bits(&logits), bits(&streamed.prefill(&prompt).unwrap()));
            assert_eq!(bits(&logits), bits(&st.prefill(&prompt).unwrap()));
            assert!(plain.bank == st.bank);
            let snap = st.snapshot();
            let (extra, rows) = st.burst(0, &[], 7).unwrap();
            assert_eq!(extra, [0, 0, 0]);
            for row in &rows {
                assert_eq!(bits(row), bits(&plain.prefill(&[0]).unwrap()))
            }
            assert!(plain.bank == st.bank);
            st.rewind(2).unwrap();
            streamed.prefill(&[0, 0]).unwrap();
            assert!(streamed.bank == st.bank);
            st.restore(&snap).unwrap();
            let (extra, rows) = st.burst(0, &[0, 1, 0, 0], 7).unwrap();
            assert_eq!(extra, [0]);
            assert_eq!(rows.len(), 2);
            assert!(streamed.bank == st.bank);
            let (extra, rows) = st.burst(0, &[0; 7], 7).unwrap();
            assert_eq!(extra, [0; 7]);
            for row in &rows {
                assert_eq!(bits(row), bits(&streamed.prefill(&[0]).unwrap()))
            }
            assert!(streamed.bank == st.bank);
            assert!(st.burst(0, &[16], 7).is_err());
            // The fixture routes the same ten MTP experts. Six reserved
            // slots stay unused even when the trunk is full.
            let hint = st.hint();
            let mtp = hint
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|&&id| u32::from_le_bytes(id) as usize >= 40 * S.experts)
                .count();
            assert_eq!((hint.len() / 4 - mtp, mtp), (100, 10));

            // A repeated prompt supplies a real suffix-automaton proposal.
            // The anchor and one predicted token match, then the copy diverges.
            let history = [1, 2, 3, 4, 0, 0, 9, 9, 9, 1, 2, 3, 4];
            st.reset();
            plain.reset();
            let mut sam = ::model::dflash::SuffixAutomaton::new();
            sam.extend_slice(&history);
            let mut copy = vec![];
            assert!(sam.try_draft(0, 5, 4, 7, &mut copy));
            assert_eq!(copy[..2], [0, 9]);
            assert_eq!(
                bits(&st.prefill(&history).unwrap()),
                bits(&plain.prefill(&history).unwrap())
            );
            let (accepted, rows) = st.burst(0, &copy, 7).unwrap();
            assert_eq!(accepted, [0]);
            for row in rows {
                assert_eq!(bits(&row), bits(&plain.prefill(&[0]).unwrap()))
            }
            assert!(st.bank == plain.bank);
            assert_eq!(st.tokens(), plain.tokens());
            assert!(st.restore(&snap).is_err());
            assert_eq!(
                bits(&st.prefill(&[5]).unwrap()),
                bits(&plain.prefill(&[5]).unwrap())
            );
        });
}

#[test]
fn streaming_mtp_all_backends() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for compact in DENSE_MODES {
        let mut plain = model(dir.path(), 464, compact);
        let mut profile = b"NEMOLF01".to_vec();
        for (b, (_, w)) in plain.graph.shared.plan.blocks.iter().enumerate() {
            for id in 0..w.experts.len() {
                profile.extend(((b * S.experts + id) as u32).to_le_bytes());
                profile.extend(1u32.to_le_bytes());
            }
        }
        assert_eq!(plain.preload(&profile).unwrap(), 464);
        Arc::get_mut(&mut plain.graph.shared).unwrap().pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap(),
        );
        let mut spec = model(dir.path(), 80, compact);
        // Exercise demand-loaded drafting explicitly, including cold admission.
        spec.graph.stats.draft_resident = None;
        let prompt = [1, 3, 4, 6];
        for id in prompt {
            plain.prefill(&[id]).unwrap();
        }
        spec.prefill(&prompt).unwrap();
        let prefill = spec.graph.stats.prefill_misses;
        assert_eq!(spec.graph.stats.decode_misses, 0);
        assert_eq!(spec.graph.stats.mtp_misses, 0);
        let (extra, rows) = spec.burst(0, &[], 3).unwrap();
        assert_eq!(extra, [0, 0, 0]);
        for row in rows {
            assert_eq!(bits(&row), bits(&plain.burst(0, &[], 0).unwrap().1[0]));
        }
        assert!(spec.bank == plain.bank);
        assert_eq!(plain.graph.stats.misses, 0);
        let stats = &spec.graph.stats;
        assert_eq!(stats.prefill_misses, prefill);
        assert!(prefill > 0 && stats.decode_misses > 0 && stats.mtp_misses > 0);
        assert_eq!(
            stats.misses,
            stats.prefill_misses + stats.decode_misses + stats.mtp_misses
        );
        assert_eq!(stats.decode_tokens, 4);
        assert_eq!(stats.accepted, 3);
        assert!(
            stats.shared_ffn_ns > 0
                && stats.router_ns > 0
                && stats.latent_proj_ns > 0
                && stats.dense_ffn_ns > 0
        );
        assert!(spec
            .stats()
            .starts_with(&format!("dense={} ", compact.name())));
        spec.rewind(1).unwrap();
        assert_eq!(
            bits(&spec.prefill(&[0, 0, 0, 2]).unwrap()),
            bits(&plain.prefill(&[2]).unwrap())
        );
    }
}

#[test]
fn profile_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut source = model(dir.path(), 464, Bf16);
    let reference = source.prefill(&[1, 2, 3, 4]).unwrap();
    let profile = source.profile();
    let mut restored = model(dir.path(), 464, Bf16);
    assert!(restored.preload(&profile[..profile.len() - 1]).is_err());
    assert!(restored.preload(&profile).unwrap() > 0);
    assert_eq!(
        bits(&reference),
        bits(&restored.prefill(&[1, 2, 3, 4]).unwrap())
    );
    assert_eq!(restored.graph.stats.misses, 0);
    assert_eq!(restored.graph.stats.wait, std::time::Duration::ZERO);
    assert_eq!(restored.graph.stats.routes, restored.graph.stats.hits);
    restored.begin_request();
    assert_eq!(restored.graph.stats.routes, 0);
}

#[test]
fn snapshots_require_matching_dense_mode() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let modes = DENSE_MODES;
    let snapshots = modes.map(|mode| {
        let mut engine = model(dir.path(), 80, mode);
        engine.prefill(&[1, 2]).unwrap();
        engine.snapshot()
    });
    for (i, mode) in modes.into_iter().enumerate() {
        let mut engine = model(dir.path(), 80, mode);
        engine.prefill(&[1, 2, 3]).unwrap();
        for (j, snapshot) in snapshots.iter().enumerate() {
            if i != j {
                assert!(engine.restore(snapshot).is_err());
                assert_eq!(engine.tokens(), &[1, 2, 3]);
            }
        }
        engine.restore(&snapshots[i]).unwrap();
        assert_eq!(engine.tokens(), &[1, 2]);
    }
}

#[test]
fn shared_sessions_isolate_sequences() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut a = model(dir.path(), 464, Bf16);
    let mut b = a.shared().new_session().unwrap();
    assert!(Arc::ptr_eq(&a.graph.shared, &b.graph.shared));
    let mut reference = model(dir.path(), 464, Bf16);
    let (x, y) = std::thread::scope(|scope| {
        let first = scope.spawn(|| a.prefill(&[1, 2, 3]).unwrap());
        let second = b.prefill(&[4, 5]).unwrap();
        (first.join().unwrap(), second)
    });
    assert_eq!(bits(&x), bits(&reference.prefill(&[1, 2, 3]).unwrap()));
    assert!(a.bank == reference.bank);
    a.burst(0, &[], 3).unwrap();
    a.rewind(1).unwrap();
    a.reset();
    reference.reset();
    assert_eq!(bits(&y), bits(&reference.prefill(&[4, 5]).unwrap()));
    assert_eq!(b.tokens(), &[4, 5]);
    assert!(b.bank == reference.bank);
    assert_eq!(b.counters(), (0, 0));
    assert_eq!(
        bits(&b.prefill(&[6]).unwrap()),
        bits(&reference.prefill(&[6]).unwrap())
    );
    drop(a);
    assert_eq!(b.graph.shared.arena.lock().unwrap().cache.capacity(), 464);
}

#[test]
fn decode_batch_interleaved_exact_checkpoints() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let checkpoint = |e: &Engine| {
        let mut bytes = vec![];
        e.save_state(&mut bytes).unwrap();
        bytes
    };
    for mode in [Bf16, Q8, Q45HadV] {
        let make = || {
            let mut engines = vec![model(dir.path(), 464, mode)];
            for _ in 1..4 {
                engines.push(engines[0].shared().new_session().unwrap());
            }
            for (i, e) in engines.iter_mut().enumerate() {
                e.prefill(&vec![i as u32 + 2; 1 + 2 * i]).unwrap();
            }
            engines
        };
        let mut live = make();
        let mut solo = make();
        for (step, mask) in [3, 7, 15, 13, 12, 8, 15, 6, 15].into_iter().enumerate() {
            if step == 3 {
                live[0].reset();
                solo[0].reset();
            }
            let mut rows: Vec<_> = live
                .iter_mut()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .collect();
            if step % 2 == 1 {
                rows.reverse();
            }
            let tokens: Vec<_> = rows
                .iter()
                .map(|(i, _)| ((step * 7 + i * 3) % S.vocab) as u32)
                .collect();
            let mut lanes: Vec<_> = rows.iter_mut().map(|(_, e)| &mut **e).collect();
            let got = Engine::decode_batch(&mut lanes, &tokens).unwrap();
            assert_eq!(got.len(), rows.len());
            for ((i, e), (logits, t)) in rows.into_iter().zip(got.into_iter().zip(tokens)) {
                assert_eq!(
                    bits(&logits),
                    bits(&solo[i].decode(t).unwrap()),
                    "{mode:?} step {step} session {i}"
                );
                assert_eq!(checkpoint(e), checkpoint(&solo[i]));
            }
        }
        for b in [2, 4] {
            let mut chains = vec![];
            let mut expected = vec![];
            for (i, e) in solo.iter_mut().take(b).enumerate() {
                let mut chain = vec![2 + i as u32];
                let mut rows = vec![];
                for j in 0..=i + 1 {
                    let row = e.decode(chain[j]).unwrap();
                    let next = crate::engine::winner_row(&row);
                    rows.push(bits(&row));
                    if j == i + 1 {
                        break;
                    }
                    if i == 1 && j == 0 {
                        chain.push((next + 1) % S.vocab as u32);
                        break;
                    }
                    chain.push(next);
                }
                chains.push(chain);
                expected.push(rows);
            }
            let mut lanes: Vec<_> = live[..b].iter_mut().collect();
            let got = Engine::verify_batch(
                &mut lanes,
                &chains.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            )
            .unwrap();
            for (i, rows) in got.iter().enumerate() {
                assert_eq!(rows.iter().map(bits).collect::<Vec<_>>(), expected[i]);
                assert_eq!(checkpoint(&live[i]), checkpoint(&solo[i]));
            }
        }
        let before: Vec<_> = live.iter().map(checkpoint).collect();
        let mut refs: Vec<_> = live.iter_mut().collect();
        assert!(Engine::decode_batch(&mut refs, &[2, 3, 4, S.vocab as u32]).is_err());
        assert!(Engine::decode_batch(&mut refs, &[2]).is_err());
        assert!(Engine::decode_batch(&mut [&mut live[0], &mut solo[1]], &[2, 3]).is_err());
        assert_eq!(before, live.iter().map(checkpoint).collect::<Vec<_>>());
    }
}

#[cfg(test)]
fn enable_mini_shortlist(e: &mut Engine) {
    let head = AdaptiveDraftShortlist::eligible_head(&e.graph.shared.plan).unwrap();
    e.adaptive = AdaptiveDraftShortlist::with_budget(head, 8).unwrap();
}

#[test]
fn decode_batch_updates_each_adaptive_shortlist() {
    let dir = tempfile::tempdir().unwrap();
    let (mut tensors, _) = fixtures();
    // One replaceable group per lane. Lane 0 needs the committed token,
    // lane 1 needs the verifier winner. Swapping rows must fail this test.
    let bf16 = |x: f32| half::bf16::from_f32(x).to_le_bytes();
    let embeddings = &mut tensors.get_mut("tok_embeddings.weight").unwrap().2;
    *embeddings = bf16(1.).repeat(S.vocab * S.d);
    embeddings[8 * S.d * 2..9 * S.d * 2].copy_from_slice(&bf16(-1.).repeat(S.d));
    let head = &mut tensors.get_mut("output.weight").unwrap().2;
    head.fill(0);
    head[12 * S.d * 2..13 * S.d * 2].copy_from_slice(&bf16(1.).repeat(S.d));
    write_st(dir.path(), tensors);
    let mut a = model(dir.path(), 256, Q8);
    let mut b = a.shared().new_session().unwrap();
    let mut lanes = [&mut a, &mut b];
    for e in &mut lanes {
        enable_mini_shortlist(e);
    }
    let tokens = [8, 1];
    let rows = Engine::decode_batch(&mut lanes, &tokens).unwrap();
    for (i, e) in lanes.into_iter().enumerate() {
        let mut plain = e.shared().new_session().unwrap();
        plain.adaptive = None;
        assert_eq!(bits(&rows[i]), bits(&plain.decode(tokens[i]).unwrap()));
        assert_eq!(winner(&rows[i]), [0, 12][i]);
        let list = e.adaptive.as_ref().unwrap();
        assert_eq!(list.contains(8), i == 0);
        assert_eq!(list.contains(12), i == 1);
    }
}

#[test]
fn fleet_output_partition_bypasses_adaptive_shortlist() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    let plan = files.partition(&desc, S, true, Q8, 20..41, None).unwrap();
    assert!(plan.root.m["output"].supports_subset());
    assert!(AdaptiveDraftShortlist::eligible_head(&plan).is_none());
}

#[test]
fn decode_batch_late_failure_keeps_rewind() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut a = model(dir.path(), 256, Q8);
    a.prefill(&[2, 3]).unwrap();
    a.burst(4, &[5], 1).unwrap();
    // Force an error after all mixers have updated their candidate state.
    Arc::get_mut(&mut a.graph.shared)
        .unwrap()
        .plan
        .root
        .v
        .get_mut("output_norm")
        .unwrap()[0] = f32::NAN;
    let mut b = a.shared().new_session().unwrap();
    for e in [&mut a, &mut b] {
        enable_mini_shortlist(e);
    }
    let before = a.snapshot();
    let err = Engine::decode_batch(&mut [&mut a, &mut b], &[8, 12]).unwrap_err();
    assert!(!a.adaptive.as_ref().unwrap().contains(8));
    assert!(!b.adaptive.as_ref().unwrap().contains(12));
    assert!(err.contains("nonfinite"), "{err}");
    assert_eq!(a.tokens(), before.tokens());
    assert!(a.bank == before.gdp);
    assert!(b.tokens().is_empty() && b.graph.kv.iter().all(crate::graph::Kv::is_empty));
    a.rewind(0).unwrap();
    let mut reference = model(dir.path(), 256, Q8);
    reference.prefill(&[2, 3]).unwrap();
    assert!(a.bank == reference.bank && a.graph.kv == reference.graph.kv);
}

#[test]
fn kv_reservations_and_growth() {
    let ctx = 131072;
    let fixed = weights::slots(0, weights::initial(ctx, false), 26 << 30);
    let lazy = weights::slots(0, weights::initial(ctx, true), 26 << 30);
    // Lazy reservation defers 120 Ki positions with only FP16 index storage.
    assert_eq!(KV_BYTES, 12_032);
    assert_eq!(lazy - fixed, 442);
    assert_eq!(weights::initial(32, true), 32);
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (f, d) = weights::Files::open(dir.path()).unwrap();
    let mut session = Engine::new(
        (f.plan(&d, S, true, Bf16).unwrap(), 116),
        S,
        CHUNK + 1,
        INITIAL_DEPTH,
        pool(&[]).unwrap(),
        true,
        || Some(u64::MAX),
    )
    .unwrap();
    let shared = session.graph.shared.clone();
    let mut arena = shared.arena.lock().unwrap();
    assert_eq!(session.reserved, CHUNK);
    let charged = arena.charged;
    // A second, post-eviction reading is mandatory even after admission.
    fn disappearing_headroom() -> Option<u64> {
        use std::sync::atomic::{AtomicBool, Ordering};
        static PROBED: AtomicBool = AtomicBool::new(false);
        (!PROBED.swap(true, Ordering::Relaxed)).then_some(u64::MAX)
    }
    assert!(arena.charge(KV_BYTES, disappearing_headroom).is_err());
    assert_eq!(arena.charged, charged);
    arena.cache.restore_capacity(116);
    assert!(arena.charge(KV_BYTES, || None).is_err());
    assert!(arena.charge(KV_BYTES, || Some(0)).is_err());
    assert!(arena.charge(37 * SLOT, || Some(u64::MAX)).is_err());
    assert_eq!(arena.charged, charged);
    session.ensure(&mut arena, CHUNK).unwrap();
    assert_eq!(arena.cache.capacity(), 116);
    session.ensure(&mut arena, CHUNK + 1).unwrap();
    assert_eq!(session.reserved, CHUNK + 1);
    assert_eq!(arena.cache.capacity(), 115);
    assert_eq!(arena.charged, charged + KV_BYTES);
}

#[test]
fn disk_embeddings_and_draft_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let gg = dir.path().join("mini.gguf");
    let (a, mut b) = fixtures();
    let expected = a["tok_embeddings.weight"].clone();
    b.insert("token_embd.weight".into(), expected.clone());
    write_st(dir.path(), a);
    write_gg(&gg, b);
    for path in [dir.path(), gg.as_path()] {
        let mut e = model(path, 80, Bf16);
        let root = &e.graph.shared.plan.root;
        for id in 0..S.vocab {
            let row = root.m["token_embd"].embed(id as u32).unwrap();
            let want: Row = expected.2[id * 64..][..64]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| half::bf16::from_le_bytes(*v).to_f32())
                .collect();
            assert_eq!(bits(&row), bits(&want));
        }
        assert!(root.m["token_embd"].embed(S.vocab as u32).is_err());
        let x = vec![vec![0.5; S.d]];
        let head = &root.m["output"];
        assert_eq!(bits(&head.prefix(&x, 3)[0]), bits(&head.apply(&x)[0])[..3]);
        e.draft_vocab = 1;
        let prompt = [3, 4, 5];
        e.prefill(&prompt).unwrap();
        let (extra, rows) = e.burst(0, &[], 3).unwrap();
        assert_eq!(extra.len(), 3);
        e.reset();
        e.prefill(&prompt).unwrap();
        for row in rows {
            assert_eq!(bits(&row), bits(&e.prefill(&[0]).unwrap()));
        }
    }
}

#[test]
fn draft_never_mutates_cache() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut e = model(dir.path(), 80, Q8);
    e.prefill(&[1, 2, 3]).unwrap();
    let shared = e.shared();
    let mut arena = shared.lock().unwrap();
    let cache = &mut arena.cache;
    // Exercise the S6 policy explicitly, including partial and full warm hints.
    e.graph.stats.draft_resident = None;
    let x = vec![e.last.clone()];
    for n in [0, 8, 16] {
        let jobs: Vec<_> = shared.plan.blocks[40]
            .1
            .experts
            .iter()
            .take(n)
            .enumerate()
            .map(|(id, expert)| (40 * S.experts + id, 1, expert.clone()))
            .collect();
        *cache = Cache::new(S, 80).unwrap();
        cache.preload(&jobs).unwrap();
        let before = cache.profile();
        let h = shared
            .pool
            .install(|| e.graph.mtp(cache, &[0], &x, true))
            .unwrap();
        assert!(h[0].iter().all(|x| x.is_finite()));
        assert_eq!(cache.profile(), before);
        e.truncate(3);
        if n == S.experts {
            // Even one slot must reproduce the fully resident draft.
            *cache = Cache::init(S, 80, None, crate::cache::MtpSlots::Fixed(1)).unwrap();
            let streamed = shared
                .pool
                .install(|| e.graph.mtp(cache, &[0], &x, true))
                .unwrap();
            assert_eq!(bits(&streamed[0]), bits(&h[0]));
        }
    }
}

#[test]
fn scratch_reset_and_rejection() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut spec = model(dir.path(), 80, Q8);
    let mut plain = model(dir.path(), 80, Q8);
    spec.draft_vocab = 1;
    for _ in 0..2 {
        spec.reset();
        plain.reset();
        for copy in [&[1, 2][..], &[0, 0, 1], &[0, 0, 0]] {
            spec.burst(0, copy, 3).unwrap();
            spec.rewind(0).unwrap();
            assert!(spec.bank == plain.bank);
            assert_eq!(bits(&spec.last), bits(&plain.last));
            assert_eq!(spec.tokens(), plain.tokens());
            let (_, rows) = spec.burst(0, copy, 3).unwrap();
            for row in rows {
                assert_eq!(bits(&row), bits(&plain.prefill(&[0]).unwrap()));
            }
            assert!(spec.bank == plain.bank);
        }
        let (_, rows) = spec.burst(0, &[], 3).unwrap();
        for row in rows {
            assert_eq!(bits(&row), bits(&plain.prefill(&[0]).unwrap()));
        }
    }
}

#[test]
fn cold_winner_rejects_hot_proposal() {
    let dir = tempfile::tempdir().unwrap();
    let gg = dir.path().join("mini.gguf");
    let (_, mut b) = fixtures();
    let mut head = vec![0.; S.vocab * S.d];
    head[(S.vocab - 1) * S.d..].fill(1.);
    b.get_mut("output.weight").unwrap().2 = floats(&head);
    write_gg(&gg, b);
    let mut e = model(&gg, 80, Bf16);
    let mut plain = model(&gg, 80, Bf16);
    e.draft_vocab = 1;
    e.graph.stats.detail = true;
    e.prefill(&[3, 4, 5]).unwrap();
    plain.prefill(&[3, 4, 5]).unwrap();
    let (extra, rows) = e.burst(0, &[], 3).unwrap();
    assert!(extra.is_empty());
    assert_eq!(e.counters(), (3, 0));
    assert_eq!(e.graph.stats.first_reject_outside_draft_vocab, 1);
    assert_eq!(e.graph.stats.proposals, [1, 1, 1, 0, 0, 0, 0]);
    assert_eq!(e.graph.stats.accepts, [0; 7]);
    assert_eq!(winner(&rows[0]), 15);
    assert_eq!(bits(&rows[0]), bits(&plain.prefill(&[0]).unwrap()));
    assert!(e.bank == plain.bank);
}

#[test]
fn sidecar_matches_safetensors_and_recovers_corruption() {
    use crate::{cache::Image, mxfp4::Input, pack_cache::PackCache, stats::Stats};
    use std::os::unix::fs::FileExt;
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    let mut plan = files.plan(&desc, S, true, Bf16).unwrap();
    let path = dir.path().join("experts.pack");
    let (b, (_, w)) = plan
        .blocks
        .iter()
        .enumerate()
        .find(|(_, (_, w))| !w.experts.is_empty())
        .unwrap();
    let k = b * S.experts;
    let expert = &w.experts[0];
    let original = expert.load(S).unwrap();
    let raw = original.split_at(original.len() / 2);
    let mut cache = Cache::new(S, 1).unwrap();
    let open = || Arc::new(PackCache::open(&path, &plan, S).unwrap());
    cache.sidecar = Some(open());
    assert!(PackCache::open(&path, &plan, S).is_err());
    let run = |cache: &mut Cache, id| {
        let mut stats = Stats::default();
        let p = cache
            .submit(b, &w.experts, &[id], &mut stats)
            .unwrap()
            .unwrap();
        cache.finish(p, &mut stats).unwrap();
        stats
    };
    assert!(cache.sidecar.as_ref().unwrap().span(k).is_none());
    run(&mut cache, 0);
    assert!(cache.sidecar.as_ref().unwrap().span(k).is_some());
    run(&mut cache, 1);
    let sidecar = cache.sidecar.as_ref().unwrap();
    assert_eq!(Arc::strong_count(sidecar), 1);
    // A retained read span must not extend the writer lock's lifetime.
    let span = sidecar.span(k).unwrap();
    cache.sidecar = None;
    cache.sidecar = Some(open());
    drop(span);
    let stats = run(&mut cache, 0);
    assert!(stats.expert_pack.is_zero());
    for compact in [false, true] {
        let x: Row = (0..S.latent).map(|i| i as f32 / 17. - 1.).collect();
        let input = Input::new(&x, compact);
        let expected = crate::mxfp4::expert(raw.0, raw.1, &[&input], S);
        let got = cache.eval(b, 0, &[&input]);
        assert_eq!(got.1, expected.1);
        assert_eq!(bits(&got.0[0]), bits(&expected.0[0]));
    }
    let pack = cache.sidecar.as_deref().unwrap();
    assert!(pack.span(usize::MAX).is_none());
    assert!(pack.store(k, &[]).is_err());
    let file = fs::File::options().write(true).open(&path).unwrap();
    // The 464-entry mini fixture uses one header and six digest pages.
    file.write_all_at(&[original[0] ^ 1], 7 * 4096).unwrap();
    let load = || crate::cache::load_hint(k, expert, S, Some(pack)).unwrap();
    assert!(matches!(load(),Image::Converted(v) if v==original));
    assert!(matches!(load(),Image::Slot(v) if v[..]==original));
    pack.build(&plan, S, &cache.io.readers).unwrap();
    for (b, (_, w)) in plan.blocks.iter().enumerate() {
        for id in 0..w.experts.len() {
            assert!(pack.span(b * S.experts + id).is_some())
        }
    }
    drop(cache);
    use crate::pack_cache::Verify;
    for (mode, offset) in [
        (Verify::Fast, original.len() - 1),
        (Verify::Fast, original.len() / 2),
        (Verify::Crc32, 100),
        (Verify::Full, 100),
    ] {
        let pack = PackCache::open_with(&path, &plan, S, mode).unwrap();
        file.write_all_at(&[original[offset] ^ 1], 7 * 4096 + offset as u64)
            .unwrap();
        let load = || crate::cache::load_hint(k, expert, S, Some(&pack)).unwrap();
        assert!(matches!(load(),Image::Converted(v) if v==original));
        assert!(matches!(load(),Image::Slot(v) if v[..]==original));
    }
    // A v1 header has the same layout and only 32 bytes per digest.
    // Even fast callers must verify the whole slot when sampling is unavailable.
    let legacy = dir.path().join("legacy.pack");
    let mut header = fs::read(&path).unwrap()[..4096].to_vec();
    header[8..12].copy_from_slice(&1u32.to_le_bytes());
    header[128..].fill(0);
    fs::write(&legacy, header).unwrap();
    fs::File::options()
        .write(true)
        .open(&legacy)
        .unwrap()
        .set_len((5 + 464) * 4096)
        .unwrap();
    let old = PackCache::open_with(&legacy, &plan, S, Verify::Fast).unwrap();
    old.store(k, &original).unwrap();
    assert!(old.valid(k, &original));
    let mut broken = original.clone();
    broken[100] ^= 1;
    assert!(!old.valid(k, &broken));
    plan.checkpoint_fingerprint[0] ^= 1;
    assert!(PackCache::open(&path, &plan, S).is_err());
    plan.checkpoint_fingerprint[0] ^= 1;
    for offset in [0, 8, 12, 16, 24] {
        let byte = fs::read(&path).unwrap()[offset];
        file.write_all_at(&[byte ^ 1], offset as u64).unwrap();
        assert!(PackCache::open(&path, &plan, S).is_err());
        file.write_all_at(&[byte], offset as u64).unwrap();
    }
    file.set_len(4096).unwrap();
    assert!(PackCache::open(&path, &plan, S).is_err());
}

#[test]
fn production_sidecar_geometry_and_slot_reuse() {
    use crate::pack_cache::PackCache;
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    let mut plan = files.plan(&desc, S, true, Bf16).unwrap();
    for (_, w) in &mut plan.blocks {
        if let Some(expert) = w.experts.first().cloned() {
            w.experts.resize(NANO.experts, expert)
        }
    }
    let path = dir.path().join("cache");
    let pack = PackCache::open(&path, &plan, NANO).unwrap();
    let stride = 3_342_336;
    assert_eq!(
        fs::metadata(&path).unwrap().len(),
        175 * 4096 + 14_848 * stride
    );
    let b = 40;
    let k = b * NANO.experts;
    let bytes = vec![73; stride as usize];
    pack.store(k, &bytes).unwrap();
    pack.store(k + 1, &bytes).unwrap();
    let trunk = plan
        .blocks
        .iter()
        .position(|(_, w)| !w.experts.is_empty())
        .unwrap();
    pack.store(trunk * NANO.experts, &bytes).unwrap();
    // The fixture's raw experts have mini dimensions. Only sidecar hits can
    // populate both production-sized partitions here.
    let start = std::time::Instant::now();
    for _ in 0..1000 {
        assert!(pack.valid(k, std::hint::black_box(&bytes)))
    }
    println!("slot verification {:?}/read", start.elapsed() / 1000);
    let mut cache = Cache::init(NANO, 2, None, crate::cache::MtpSlots::Fixed(1)).unwrap();
    cache.sidecar = Some(Arc::new(pack));
    cache
        .preload(&[
            (
                trunk * NANO.experts,
                5,
                plan.blocks[trunk].1.experts[0].clone(),
            ),
            (k + 1, 4, plan.blocks[b].1.experts[1].clone()),
        ])
        .unwrap();
    assert!(cache.resident(trunk, 0) && cache.resident(b, 1));
    for id in [0, 1, 0] {
        let mut stats = crate::stats::Stats::default();
        let p = cache
            .submit(b, &plan.blocks[b].1.experts, &[id], &mut stats)
            .unwrap()
            .unwrap();
        cache.finish(p, &mut stats).unwrap();
        assert!(stats.expert_pack.is_zero());
        assert!(cache.resident(b, id));
    }
}

#[cfg(test)]
fn partitioned_model(path: &Path, slots: usize, policy: crate::cache::MtpSlots) -> Engine {
    let e = model(path, slots, Q8);
    e.shared().lock().unwrap().cache = Cache::init(S, slots, None, policy).unwrap();
    e
}

#[test]
fn sidecar_warm_orders_hits_and_bounds_mtp() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut e = partitioned_model(dir.path(), 80, crate::cache::MtpSlots::Fixed(1));
    let shared = e.shared();
    let pack =
        crate::pack_cache::PackCache::open(&dir.path().join("warm.pack"), &shared.plan, S).unwrap();
    let trunk = shared
        .plan
        .blocks
        .iter()
        .position(|(_, w)| !w.experts.is_empty())
        .unwrap()
        * S.experts;
    let mtp = 40 * S.experts;
    let keys = [trunk, mtp, trunk + 1, mtp + 1, trunk + 2];
    for &k in &keys {
        let image = shared.plan.blocks[k / S.experts].1.experts[k % S.experts]
            .load(S)
            .unwrap();
        pack.store(k, &image).unwrap();
    }
    shared.lock().unwrap().cache.sidecar = Some(Arc::new(pack));
    e.warm(&keys.map(|k| (k as u32).to_le_bytes()).concat())
        .unwrap();
    let received: Vec<_> = e
        .graph
        .warm
        .take()
        .unwrap()
        .into_iter()
        .map(|(k, image)| {
            assert!(matches!(image, crate::cache::Image::Slot(_)));
            k
        })
        .collect();
    assert_eq!(received, [trunk, mtp, trunk + 1, trunk + 2]);
}

#[test]
fn mtp_subcache_never_evicts_trunk_experts() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut e = partitioned_model(dir.path(), 80, crate::cache::MtpSlots::Fixed(3));
    // Exercise demand-loaded drafting explicitly, including cold admission.
    e.graph.stats.draft_resident = None;
    e.prefill(&[1, 2, 3]).unwrap();
    let shared = e.shared();
    let mut arena = shared.lock().unwrap();
    let cache = &mut arena.cache;
    let before = cache.profile();
    assert_eq!(before.len(), IDS + 77 * 4);
    let x = vec![e.last.clone()];
    let routes = e.graph.stats.routes;
    for t in 0..32 {
        shared
            .pool
            .install(|| e.graph.mtp(cache, &[t % 16], &x, true))
            .unwrap();
        e.truncate(3);
    }
    assert_eq!(e.graph.stats.routes - routes, 320);
    // Cross the LFU decay boundary on hits without any trunk requests.
    let resident = (0..S.experts).find(|&id| cache.resident(40, id)).unwrap();
    for _ in 0..8192 {
        assert!(cache
            .submit(
                40,
                &shared.plan.blocks[40].1.experts,
                &[resident],
                &mut e.graph.stats
            )
            .unwrap()
            .is_none());
    }
    let after = cache.profile();
    assert_eq!(after.len(), IDS + 80 * 4);
    assert_eq!(
        after[8..8 + 40 * S.experts * 4],
        before[8..8 + 40 * S.experts * 4]
    );
    let trunk: Vec<_> = after[IDS..]
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|r| (u32::from_le_bytes(**r) as usize) < 40 * S.experts)
        .flatten()
        .copied()
        .collect();
    assert_eq!(trunk, before[IDS..]);
}

#[test]
fn mtp_subcache_hotset_roundtrip_and_strict_parity() {
    use crate::cache::MtpSlots::{Auto, Fixed};
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let prompt = [1, 3, 4, 6, 2, 5, 1, 3];
    let mut plain = partitioned_model(dir.path(), 80, Fixed(0));
    let first = plain.prefill(&prompt).unwrap();
    let legacy = plain.profile();
    let expected: Vec<_> = (0..4)
        .map(|_| bits(&plain.prefill(&[0]).unwrap()))
        .collect();
    let mut source = partitioned_model(dir.path(), 80, Auto);
    // Exercise demand-loaded drafting explicitly, including cold admission.
    source.graph.stats.draft_resident = None;
    assert_eq!(source.preload(&legacy).unwrap(), 64);
    source.prefill(&prompt).unwrap();
    source.burst(0, &[], 3).unwrap();
    let file = dir.path().join("hotset.bin");
    fs::write(&file, source.profile()).unwrap();
    let profile = fs::read(file).unwrap();
    let mut restored = partitioned_model(dir.path(), 80, Auto);
    assert_eq!(
        restored.preload(&profile).unwrap(),
        (profile.len() - IDS) / 4
    );
    let records = |bytes: Vec<u8>| {
        let mut rows = bytes[IDS..].as_chunks::<4>().0.to_vec();
        rows.sort();
        (bytes[..IDS].to_vec(), rows)
    };
    let mut expected_profile = profile.clone();
    decay_profile(&mut expected_profile);
    assert_eq!(records(expected_profile), records(restored.profile()));
    assert!(
        (0..S.experts)
            .filter(|&id| restored.shared().lock().unwrap().cache.resident(40, id))
            .count()
            >= 10
    );
    for policy in [Fixed(0), Auto, Fixed(1), Fixed(512)] {
        let mut spec = partitioned_model(dir.path(), 80, policy);
        spec.preload(&profile).unwrap();
        assert_eq!(bits(&spec.prefill(&prompt).unwrap()), bits(&first));
        let (accepted, rows) = spec.burst(0, &[], 3).unwrap();
        assert_eq!(accepted, [0; 3]);
        assert_eq!(rows.iter().map(bits).collect::<Vec<_>>(), expected);
        assert!(spec.bank == plain.bank);
    }
}

#[test]
fn mtp_slots_zero_preserves_resident_only_fallback() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for overlap in [false, true] {
        let mut e = partitioned_model(dir.path(), 80, crate::cache::MtpSlots::Fixed(0));
        Arc::get_mut(&mut e.graph.shared).unwrap().expert_overlap =
            if overlap { Mode::On } else { Mode::Off };
        e.prefill(&[1, 2, 3]).unwrap();
        let shared = e.shared();
        let mut arena = shared.lock().unwrap();
        let cache = &mut arena.cache;
        let before = cache.profile();
        let stats = &e.graph.stats;
        let counters = (stats.routes, stats.misses, stats.activations);
        let x = vec![e.last.clone()];
        let h = shared
            .pool
            .install(|| e.graph.mtp(cache, &[0], &x, true))
            .unwrap();
        assert!(h[0].iter().all(|v| v.is_finite()));
        let stats = &e.graph.stats;
        assert_eq!(counters, (stats.routes, stats.misses, stats.activations));
        assert_eq!(before, cache.profile());
    }
}

#[test]
fn zero_depth_keeps_all_slots_for_trunk_on_replay() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut e = model_with_depth(dir.path(), 80, Bf16, 0);
    assert_eq!(e.shared().lock().unwrap().cache.limits(), [80, 0]);
    let mtp = (40 * S.experts) as u32;
    let mut profile = b"NEMOLF01".to_vec();
    for key in std::iter::once(mtp).chain(
        (0..40)
            .flat_map(|b| {
                (0..e.graph.shared.plan.blocks[b].1.experts.len())
                    .map(move |id| (b * S.experts + id) as u32)
            })
            .take(80),
    ) {
        profile.extend(key.to_le_bytes());
        profile.extend(1u32.to_le_bytes());
    }
    assert_eq!(e.preload(&profile).unwrap(), 80);
    assert!(e
        .hint()
        .as_chunks::<4>()
        .0
        .iter()
        .all(|id| u32::from_le_bytes(*id) < mtp));
    e.warm(&mtp.to_le_bytes()).unwrap();
    assert!(e.graph.warm.take().unwrap().into_iter().next().is_none());
}

#[cfg(test)]
const IDS: usize = 8 + 41 * S.experts * 4;

#[cfg(test)]
fn decay_profile(profile: &mut [u8]) {
    for n in profile[8..IDS].as_chunks_mut::<4>().0 {
        *n = (u32::from_le_bytes(*n) / 2).to_le_bytes();
    }
}

#[test]
fn hint_rank_breaks_lfu_ties() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut e = model_with_depth(dir.path(), 81, Q8, 0);
    let ids: Vec<u8> = e.graph.shared.plan.blocks[..40]
        .iter()
        .enumerate()
        .flat_map(|(b, (_, w))| {
            (0..w.experts.len()).map(move |id| ((b * S.experts + id) as u32).to_le_bytes())
        })
        .take(82)
        .flatten()
        .collect();
    assert_eq!(e.preload(&ids[..81 * 4]).unwrap(), 81);
    assert_eq!(e.hint(), ids[..81 * 4]);
    let shared = e.shared();
    let mut arena = shared.lock().unwrap();
    let cache = &mut arena.cache;
    cache.shrink(80).unwrap();
    assert_eq!(cache.hint(), ids[..80 * 4]);
    // Load a new key. Its first real touch must outrank every
    // seeded age at count one and displace the next coldest hint.
    let key = u32::from_le_bytes(ids[81 * 4..].try_into().unwrap()) as usize;
    let b = key / S.experts;
    let stats = &mut e.graph.stats;
    let pending = cache
        .submit(
            b,
            &shared.plan.blocks[b].1.experts,
            &[key % S.experts],
            stats,
        )
        .unwrap()
        .unwrap();
    cache.finish(pending, stats).unwrap();
    let hint = cache.hint();
    assert_eq!(hint[..4], ids[81 * 4..]);
    assert_eq!(hint[4..], ids[..79 * 4]);
}

#[test]
fn lfu_evicted_keys_and_legacy_ids() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut source = model(dir.path(), 80, Q8);
    // Generate a legacy profile with nonzero block 40 demand counts.
    source.graph.stats.draft_resident = None;
    source.prefill(&[1, 2, 3, 4]).unwrap();
    source.burst(0, &[], 3).unwrap();
    let profile = source.profile();
    assert_eq!(&profile[..8], b"NEMOLF02");
    let counts = &profile[8..IDS];
    let ids = profile[IDS..].as_chunks::<4>().0;
    assert!(counts
        .as_chunks::<4>()
        .0
        .iter()
        .enumerate()
        .any(|(k, c)| u32::from_le_bytes(*c) > 0 && !ids.contains(&(k as u32).to_le_bytes())));
    let mut restored = model(dir.path(), 80, Q8);
    restored.preload(&profile).unwrap();
    let mut decayed = profile.clone();
    decay_profile(&mut decayed);
    assert_eq!(restored.profile()[8..IDS], decayed[8..IDS]);
    let mut plain = model_with_depth(dir.path(), 80, Q8, 0);
    plain.preload(&profile).unwrap();
    let cut = 8 + 40 * S.experts * 4;
    assert_eq!(plain.profile()[8..cut], decayed[8..cut]);
    assert!(profile[cut..IDS].iter().any(|&v| v != 0));
    assert!(plain.profile()[cut..IDS].iter().all(|&v| v == 0));
    let mut raw = model(dir.path(), 80, Q8);
    assert_eq!(raw.preload(&source.hint()).unwrap(), ids.len());
}

#[test]
fn mixed_resident_cold_routes_match_wait_first_bits() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let model = model(dir.path(), 80, Q8);
    let shared = model.shared();
    let (b, (_, w)) = shared
        .plan
        .blocks
        .iter()
        .enumerate()
        .find(|(_, (_, w))| !w.experts.is_empty())
        .unwrap();
    for width in [1, 4] {
        let mut cache = Cache::new(S, 80).unwrap();
        let mut stats = crate::stats::Stats::default();
        let ids: Vec<_> = (0..width * 10).map(|i| (i * 7) % S.experts).collect();
        let x: Batch = (0..width)
            .map(|i| (0..S.latent).map(|j| (i + j) as f32 / 13. - 1.).collect())
            .collect();
        let reads = cache
            .submit(b, &w.experts, &[0, 7, 5, 12], &mut stats)
            .unwrap()
            .unwrap();
        cache.finish(reads, &mut stats).unwrap();
        let pending = cache
            .submit(b, &w.experts, &ids, &mut stats)
            .unwrap()
            .unwrap();
        assert_ne!(pending.cold, 0);
        assert!(stats.hits > 0);
        let run = |cache: &mut Cache, pending| {
            crate::graph::routed(cache, b, &ids, &x, true, &mut Default::default(), pending)
                .unwrap()
                .iter()
                .map(bits)
                .collect::<Vec<_>>()
        };
        let mixed = run(&mut cache, Some(pending));
        assert_eq!(mixed, run(&mut cache, None));
    }
}

#[test]
fn zero_depth_skips_mtp_and_recycles_logits() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for compact in DENSE_MODES {
        let mut plain = model_with_depth(dir.path(), 80, compact, 0);
        let mut spec = model(dir.path(), 80, compact);
        plain.graph.stats.detail = false;
        spec.graph.stats.detail = true;
        let prompt = [1, 2, 3, 4];
        let first = plain.prefill(&prompt).unwrap();
        let addr = first.as_ptr();
        assert_eq!(bits(&first), bits(&spec.prefill(&prompt).unwrap()));
        plain.recycle_logits(first);
        let before = plain.graph.stats.prefill_misses;
        let row = plain.decode(0).unwrap();
        assert_eq!(plain.graph.stats.prefill_misses, before);
        assert!(plain.graph.stats.decode_misses > 0);
        assert_eq!(plain.graph.stats.mtp_misses, 0);
        assert_eq!(row.as_ptr(), addr);
        let (_, rows) = spec.burst(0, &[], 3).unwrap();
        assert_eq!(bits(&row), bits(&rows[0]));
        assert!(plain.graph.kv[40].is_empty());
        assert!(!spec.graph.kv[40].is_empty());
        assert!(plain.burst(0, &[], 3).unwrap().0.is_empty());
        assert!(plain.graph.kv[40].is_empty());
        assert!(!plain.stats().contains("outside_backbone_ns="));
        assert_eq!(plain.graph.stats.shared_ffn, [0, 0]);
        assert!(spec.graph.stats.shared_ffn[1] > 0 && spec.graph.stats.dense_ffn[1] > 0);
        assert!(spec.graph.stats.outside >= spec.graph.stats.head);
        assert_eq!(spec.graph.stats.accepts, [1, 1, 1, 0, 0, 0, 0]);
        spec.rewind(1).unwrap();
        assert_eq!(spec.graph.stats.committed, 5);
    }
}

#[test]
fn dense_plan_bytes_and_fingerprints() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    let mut fingerprints = std::collections::HashSet::new();
    let [_, _, base, _, k, mixed, mixed_v, head, all_q4_q5, kl] = DENSE_MODES.map(|mode| {
        let estimate = files.plan(&desc, S, false, mode).unwrap();
        let loaded = files.plan(&desc, S, true, mode).unwrap();
        assert_eq!(estimate.bytes, loaded.bytes);
        assert_eq!(estimate.fingerprint, loaded.fingerprint);
        assert!(fingerprints.insert(loaded.fingerprint));
        estimate.bytes
    });
    #[cfg(feature = "npu-prefill")]
    {
        let estimate = files
            .plan_with(&desc, S, false, Q8, Some(weights::Accelerator::Emu))
            .unwrap();
        assert!(fingerprints.insert(estimate.fingerprint));
        assert_eq!(
            estimate.bytes,
            files.plan(&desc, S, false, Q8).unwrap().bytes
                + crate::hmx::planned(
                    &crate::hmx::matrices(&desc, S),
                    weights::HmxPolicy::configured().wide
                ) as u64
        );
    }
    let gdp = desc.trunk.iter().filter(|b| b.mixer == Mixer::Gdp).count() as u64;
    assert_eq!(base - k, gdp * 48 * (34 - 18));
    assert_eq!(k - mixed, 16 * (34 - 22));
    assert!(all_q4_q5 < mixed_v);
    assert!(kl > all_q4_q5);
    assert_eq!(mixed - mixed_v, gdp * 24 * (34 - 18));
    assert_eq!(base - head, 16 * (34 - 18));
}

#[test]
fn decode_top1_matches_decode_all_q4_head_q5() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let make = || {
        let (files, desc) = weights::Files::open(dir.path()).unwrap();
        Engine::new(
            (files.plan(&desc, S, true, AllQ4HeadQ5).unwrap(), 464),
            S,
            32,
            INITIAL_DEPTH,
            Pools {
                spin: None,
                decode: compute_pool(&[], 2).unwrap(),
                prefill: None,
            },
            false,
            || Some(u64::MAX),
        )
        .unwrap()
    };
    let mut a = make();
    let mut b = make();
    assert!(a.graph.shared.plan.root.m["output"].q5_planes.is_some());
    for tok in [1u32, 3, 7, 2] {
        let row = a.decode(tok).unwrap();
        let want_id = crate::engine::winner_row(&row);
        let want_score = row[want_id as usize];
        let (got_id, got_score) = b.decode_top1(tok).unwrap();
        assert_eq!(got_id, want_id);
        assert_eq!(got_score.to_bits(), want_score.to_bits());
    }
}

#[test]
fn last_layer_tail_continuation() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let prompt: Vec<_> = (0..19).map(|i| (7 * i + 3) % 16).collect();
    for mode in [Bf16, Q8, Q4Had, Q45Had, Q45HadV] {
        for depth in [0, INITIAL_DEPTH] {
            let run = |tail| {
                let mut e = model_with_depth(dir.path(), 464, mode, depth);
                Arc::get_mut(&mut e.graph.shared).unwrap().batch = 16;
                e.graph.tile = 8;
                e.last_layer_tail = tail;
                let mut rows = vec![bits(&e.prefill(&prompt).unwrap())];
                for token in [2, 7, 11, 5] {
                    rows.push(bits(&e.decode(token).unwrap()));
                }
                let (ids, logits) = e.burst(3, &[], 3).unwrap();
                rows.extend(logits.iter().map(bits));
                (e, rows, ids)
            };
            let (a, reference, expected) = run(false);
            let (b, actual, proposed) = run(true);
            assert_eq!(reference, actual, "{mode:?} depth={depth}");
            assert_eq!(expected, proposed);
            assert_eq!(a.tokens, b.tokens);
            assert!(a.bank == b.bank);
            assert!(a.graph.kv == b.graph.kv);
        }
    }
}

#[test]
fn wide_prefill_bits_and_hotset() {
    compare_prefill(
        256,
        8,
        &[
            (1, 512),
            (32, 512),
            (64, 512),
            (128, 512),
            (256, 512),
            (128, 64),
            (256, 64),
            (256, 63),
        ],
    );
}

#[test]
#[ignore = "full 4096-position mini fixture"]
fn prompt_wide_prefill() {
    compare_prefill(4096, 256, &[(1024, 512), (2048, 512), (4096, 512)]);
}

#[cfg(test)]
fn compare_prefill(len: usize, baseline: usize, schedules: &[(usize, usize)]) {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let prompt: Vec<_> = (0..len as u32).map(|i| (7 * i + 3) % 16).collect();
    for mode in [Q8, Q4Had, Q45Had, Q45HadV] {
        let run = |batch: usize, tile: usize| {
            let (files, desc) = weights::Files::open(dir.path()).unwrap();
            let mut e = Engine::new(
                (files.plan(&desc, S, true, mode).unwrap(), 464),
                S,
                len,
                INITIAL_DEPTH,
                Pools {
                    spin: None,
                    decode: compute_pool(&[], 2).unwrap(),
                    prefill: None,
                },
                false,
                || Some(u64::MAX),
            )
            .unwrap();
            Arc::get_mut(&mut e.graph.shared).unwrap().batch = batch.max(8);
            e.graph.tile = tile;
            e.decode(2).unwrap();
            e.reset();
            let profile = e.profile();
            e.trace = Some(vec![]);
            let mut logits = vec![];
            for chunk in prompt.chunks(if batch == 1 { 1 } else { len }) {
                logits = e.prefill(chunk).unwrap();
            }
            if batch > 8 {
                assert_eq!(profile, e.profile());
                assert!(e.graph.stats.distinct_cold_experts > 0);
                assert_eq!(
                    e.graph.stats.distinct_cold_experts,
                    e.graph.stats.prefill_misses
                );
            }
            let hidden: Vec<_> = e.trace.take().unwrap().iter().map(bits).collect();
            assert_eq!(hidden.len(), len);
            if len == 4096 {
                println!(
                    "{mode:?} B={batch} cold={}",
                    e.graph.stats.distinct_cold_experts
                );
            }
            (e, hidden, bits(&logits))
        };
        let (base, hidden, logits) = run(baseline, 512);
        let mut cold = None;
        for &(batch, tile) in schedules {
            let (e, h, l) = run(batch, tile);
            if batch == len {
                let loads = e.graph.stats.distinct_cold_experts;
                assert_eq!(loads, *cold.get_or_insert(loads));
            }
            assert_eq!(h, hidden, "hidden {mode:?} B={batch}");
            assert!(e.bank == base.bank, "GDP {mode:?} B={batch}");
            assert!(e.graph.kv == base.graph.kv, "DSA {mode:?} B={batch}");
            assert_eq!(l, logits, "logits {mode:?} B={batch}");
        }
    }
}

#[cfg(test)]
fn checkpoint(e: &Engine) -> Vec<u8> {
    let mut data = Vec::new();
    e.save_state(&mut data).unwrap();
    assert_eq!(data.len(), e.state_size());
    data
}

#[test]
fn persistent_continuation_plain_and_mtp() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for depth in [0, 3] {
        let mut direct = model_with_depth(dir.path(), 464, Q8, depth);
        let prompt: Vec<_> = (0..24).map(|i| i % 16).collect();
        let first = winner(&direct.prefill(&prompt).unwrap());
        let bytes = checkpoint(&direct);
        let mut loaded = direct.shared().new_session().unwrap();
        loaded.load_state(&mut bytes.as_slice(), 24).unwrap();
        assert_eq!(checkpoint(&loaded), bytes);
        let run = |e: &mut Engine| {
            let mut token = first;
            let mut out = Vec::new();
            while out.len() < 8 {
                let rows = if depth == 0 {
                    vec![e.decode(token).unwrap()]
                } else {
                    let (extra, rows) = e.burst(token, &[], depth.min(7 - out.len())).unwrap();
                    assert_eq!(rows.len(), extra.len() + 1);
                    rows
                };
                for row in rows {
                    out.push((token, bits(&row)));
                    token = winner(&row);
                }
            }
            out
        };
        assert_eq!(run(&mut direct), run(&mut loaded));
        assert_eq!(checkpoint(&direct), checkpoint(&loaded));
        if depth > 0 {
            assert!(loaded.counters().0 > 0);
        }
    }
}

#[test]
fn persistent_state_rejects_other_dense_modes() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let modes = DENSE_MODES;
    let files = modes.map(|mode| {
        let mut e = model(dir.path(), 116, mode);
        e.prefill(&[1, 2]).unwrap();
        checkpoint(&e)
    });
    for (i, mode) in modes.into_iter().enumerate() {
        let mut e = model(dir.path(), 116, mode);
        for (j, file) in files.iter().enumerate() {
            assert_eq!(e.load_state(&mut file.as_slice(), 2).is_ok(), i == j);
        }
        assert_eq!(checkpoint(&e), files[i]);
    }
}

#[test]
fn persistent_ring_and_transactional_rollback() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut e = model(dir.path(), 464, Q8);
    e.prefill(&[1, 2, 3, 4, 5]).unwrap();
    let bytes = checkpoint(&e);
    let mut live = e.shared().new_session().unwrap();
    live.prefill(&[7, 8]).unwrap();
    let before = checkpoint(&live);
    live.burst(3, &[], 3).unwrap();
    let pending = checkpoint(&live);
    for offset in [0, 11, 15, 47, bytes.len() - 5, bytes.len() - 1] {
        let mut bad = bytes.clone();
        bad[offset] ^= 1;
        assert!(live.load_state(&mut bad.as_slice(), 5).is_err());
        assert_eq!(checkpoint(&live), pending);
    }
    for n in [4, 6, 33, usize::MAX] {
        assert!(live.load_state(&mut bytes.as_slice(), n).is_err());
    }
    for end in [1, bytes.len() / 2, bytes.len() - 1] {
        assert!(live.load_state(&mut &bytes[..end], 5).is_err());
    }
    let mut extra = bytes.clone();
    extra.push(0);
    assert!(live.load_state(&mut extra.as_slice(), 5).is_err());
    assert_eq!(checkpoint(&live), pending);
    live.rewind(0).unwrap();
    assert_eq!(checkpoint(&live), before);
    live.load_state(&mut bytes.as_slice(), 5).unwrap();
    assert_eq!(checkpoint(&live), bytes);
    for g in live.bank.iter().filter(|g| !g.conv.is_empty()) {
        assert_eq!(g.oldest, 2);
    }
    let snap = live.snapshot();
    live.burst(6, &[7, 8, 9], 3).unwrap();
    live.rewind(1).unwrap();
    let expected = e.decode(6).unwrap();
    live.restore(&snap).unwrap();
    assert_eq!(bits(&live.decode(6).unwrap()), bits(&expected));
    assert_eq!(checkpoint(&live), checkpoint(&e));
}

#[test]
fn production_checkpoint_size() {
    // Full-size zero tensors exercise the serializer without needing 95B weights.
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut e = model(dir.path(), 116, Q8);
    e.graph.s = NANO;
    e.tokens.resize(1024, 0);
    e.last.resize(NANO.d, 0.);
    for (i, (block, _)) in e.graph.shared.plan.blocks.iter().enumerate() {
        if block.mixer == Mixer::Gdp {
            let g = &mut e.bank[i];
            g.state.resize(196608, 0.);
            g.conv.resize(50688, 0.);
            g.oldest = 1;
        } else {
            let n = 1024 - usize::from(i == 40);
            e.graph.kv[i].rows.resize(n * 512, half::f16::ZERO);
            e.graph.kv[i].index.resize(n * 128, half::f16::ZERO);
        }
    }
    assert_eq!(e.kv_row_bytes(), 11520);
    let len = checkpoint(&e).len();
    assert_eq!(
        len,
        32 * (786432 + 202752 + 1) + 3072 * 4 + 1024 * 11524 + 131
    );
    for n in [1024, 4096, 32768] {
        e.tokens.resize(n, 0);
        assert_eq!(e.state_size(), len + (n - 1024) * 11524);
        eprintln!("Nano {n}: {} bytes", e.state_size());
    }
}

#[test]
fn checkpoint_growth_and_segment_boundaries() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (f, d) = weights::Files::open(dir.path()).unwrap();
    let n = CHUNK + 1;
    let mut e = Engine::new(
        (f.plan(&d, S, true, Q8).unwrap(), 464),
        S,
        n,
        3,
        pool(&[]).unwrap(),
        true,
        || Some(u64::MAX),
    )
    .unwrap();
    let shared = e.shared();
    let mut fresh = shared.new_session().unwrap();
    // Exercise the production growth boundary without running 8193 trunk steps.
    e.prefill(&[1, 2, 3]).unwrap();
    e.ensure(&mut shared.lock().unwrap(), n - 3).unwrap();
    e.tokens.resize(n, 1);
    for (i, kv) in e.graph.kv.iter_mut().enumerate() {
        if !kv.is_empty() {
            let len = n - usize::from(i == 40);
            kv.rows.resize(2 * S.att * len, half::f16::ONE);
            kv.index.resize(S.idx * len, half::f16::ONE);
        }
    }
    let bytes = checkpoint(&e);
    let charged = shared.lock().unwrap().charged;
    assert!(fresh.load_state(&mut &bytes[..bytes.len() - 1], n).is_err());
    assert_eq!(fresh.reserved, CHUNK);
    assert_eq!(shared.lock().unwrap().charged, charged);
    fresh.load_state(&mut bytes.as_slice(), n).unwrap();
    assert_eq!(shared.lock().unwrap().charged, charged + KV_BYTES);
    assert_eq!(checkpoint(&fresh), bytes);
    let mut suffix = Vec::new();
    e.save_rows(256, n, &mut suffix).unwrap();
    fresh.load_rows(256, n, &mut suffix.as_slice()).unwrap();
    for (i, kv) in fresh.graph.kv.iter().enumerate() {
        if !kv.is_empty() {
            assert_eq!(kv.index.len(), (n - usize::from(i == 40)) * S.idx);
        }
    }
    fresh.reset();
    assert!(fresh.graph.kv.iter().all(|k| k.index.is_empty()));
    let mut snap = Vec::new();
    e.save_live_snapshot(&mut snap).unwrap();
    for (a, b) in [(0, 1), (1, 256), (256, n)] {
        let mut part = Vec::new();
        e.save_rows(a, b, &mut part).unwrap();
        assert_eq!(part.len(), (b - a) * e.kv_row_bytes());
        fresh.load_rows(a, b, &mut part.as_slice()).unwrap();
    }
    assert!(fresh.load_snapshot(&mut snap.as_slice(), n - 1).is_err());
    fresh.load_snapshot(&mut snap.as_slice(), n).unwrap();
    assert_eq!(checkpoint(&fresh), bytes);
}

#[test]
fn prefill_csv() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut e = model(dir.path(), 80, Q8);
    let path = dir.path().join("routes.csv");
    std::fs::File::create(&path).unwrap();
    e.route_path = Some(path.clone());
    Arc::get_mut(&mut e.graph.shared).unwrap().batch = 16;
    e.begin_request();
    for _ in 0..2 {
        e.prefill(&[1; 16]).unwrap();
    }
    let data = std::fs::read_to_string(path).unwrap();
    let mut lines = data.lines();
    assert_eq!(
        lines.next(),
        Some("pass,block,expert,rows,mass,resident,cold_bytes")
    );
    let mut totals = [0; 2];
    for line in lines {
        let fields: Vec<_> = line.split(',').collect();
        assert_eq!(fields.len(), 7);
        assert!(fields[4].parse::<f32>().unwrap() > 0.);
        assert_eq!(
            fields[6],
            if fields[5].parse::<bool>().unwrap() {
                "0"
            } else {
                "3342336"
            }
        );
        totals[fields[0].parse::<usize>().unwrap()] += fields[3].parse::<usize>().unwrap();
    }
    assert!(totals[0] > 0);
    assert_eq!(totals[0], totals[1]);
}

#[test]
fn cancel_between_mixer_tiles() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    let mut e = Engine::new(
        (files.plan(&desc, S, true, Q8).unwrap(), 80),
        S,
        1024,
        INITIAL_DEPTH,
        pool(&[]).unwrap(),
        false,
        || Some(u64::MAX),
    )
    .unwrap();
    Arc::get_mut(&mut e.graph.shared).unwrap().batch = 1024;
    let mut reference = model(dir.path(), 80, Q8);
    for prefix in [false, true] {
        if prefix {
            e.prefill(&[1, 2]).unwrap();
            reference.prefill(&[1, 2]).unwrap();
        }
        e.set_cancel(Some(Arc::new(std::sync::atomic::AtomicBool::new(false))));
        e.graph.cancel_after_tile = true;
        assert!(e.prefill(&[3; 513]).unwrap_err().starts_with("[cancelled]"));
        assert_eq!(e.tokens(), reference.tokens());
        assert!(e.bank == reference.bank);
        assert!(e.graph.kv == reference.graph.kv);
        e.set_cancel(None);
        e.graph.cancel_after_tile = false;
        assert_eq!(
            bits(&e.prefill(&[4]).unwrap()),
            bits(&reference.prefill(&[4]).unwrap())
        );
        e.reset();
        reference.reset();
    }
}

#[test]
fn fused_verify_and_rewind_match_serial_state() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let prompt = [7, 0, 0, 0, 0, 0, 0, 0, 9];
    let mut spec = model(dir.path(), 464, Bf16);
    spec.graph.stats.detail = true;
    for (accepted, keep) in (0..=4).map(|n| (n, n + 1)).chain([(4, 0)]) {
        spec.reset();
        spec.begin_request();
        spec.prefill(&prompt).unwrap();
        let (extra, rows) = spec
            .burst_with_tail(7, &[], 7, |prefix, cap| {
                assert_eq!(prefix, [7, 0, 0, 0]);
                assert_eq!(cap, 4);
                let mut tail = vec![0; 4];
                if accepted < 4 {
                    tail[accepted] = 8;
                }
                tail
            })
            .unwrap();
        assert_eq!(extra, vec![0; 3 + accepted]);
        assert_eq!(rows.len(), 4 + accepted);
        let stats = &spec.graph.stats;
        assert_eq!(stats.proposals, [1, 1, 1, 0, 0, 0, 0]);
        assert_eq!(stats.accepts, [1, 1, 1, 0, 0, 0, 0]);
        assert_eq!(stats.fused_mtp_sam_drafts, 4);
        assert_eq!(stats.fused_mtp_sam_accepted, accepted as u64);
        let mut plain = spec.shared().new_session().unwrap();
        plain.prefill(&prompt).unwrap();
        let mut states = vec![checkpoint(&plain)];
        for (row, token) in rows.iter().zip(std::iter::once(7).chain(extra)) {
            assert_eq!(bits(row), bits(&plain.decode(token).unwrap()));
            states.push(checkpoint(&plain));
        }
        // Serialized bytes include the conv ring, GDP, hidden state and DSA KV.
        assert!(checkpoint(&spec) == states[rows.len()]);
        assert!(spec.graph.kv == plain.graph.kv);
        spec.rewind(keep).unwrap();
        assert!(checkpoint(&spec) == states[keep]);
        for (i, row) in rows.iter().enumerate().skip(keep) {
            let token = if i == 0 { 7 } else { 0 };
            assert_eq!(bits(row), bits(&spec.decode(token).unwrap()));
        }
        assert!(checkpoint(&spec) == checkpoint(&plain));
    }
}

#[test]
fn fused_rejection_inside_mtp_discards_copy() {
    let dir = tempfile::tempdir().unwrap();
    let prompt = [7, 0, 0, 0, 0, 0, 0, 0, 9];
    // Separate the anchor and next hidden vectors with a cold output row.
    // A one-token draft vocabulary still confidently proposes three zeros.
    write_st(dir.path(), fixtures().0);
    let mut probe = model(dir.path(), 464, Bf16);
    probe.prefill(&prompt).unwrap();
    probe.decode(7).unwrap();
    let unit = |h: &[f32]| {
        let norm = h.iter().map(|x| x * x).sum::<f32>().sqrt();
        h.iter().map(|x| x / norm).collect::<Vec<_>>()
    };
    let first = unit(&probe.last);
    probe.decode(0).unwrap();
    let second = unit(&probe.last);
    let mut head = vec![0.; S.vocab * S.d];
    for i in 0..S.d {
        head[S.d + i] = second[i] - first[i];
    }
    let (_, mut b) = fixtures();
    b.get_mut("output.weight").unwrap().2 = floats(&head);
    let gg = dir.path().join("mini.gguf");
    write_gg(&gg, b);
    let mut spec = model(&gg, 464, Bf16);
    let mut plain = spec.shared().new_session().unwrap();
    spec.draft_vocab = 1;
    spec.graph.stats.detail = true;
    spec.prefill(&prompt).unwrap();
    plain.prefill(&prompt).unwrap();
    let (extra, rows) = spec.burst_with_tail(7, &[], 7, |_, _| vec![0; 4]).unwrap();
    assert_eq!(extra, [0]);
    assert_eq!(spec.counters(), (7, 1));
    assert_eq!(spec.graph.stats.fused_mtp_sam_accepted, 0);
    assert_eq!(bits(&rows[0]), bits(&plain.decode(7).unwrap()));
    assert_eq!(bits(&rows[1]), bits(&plain.decode(0).unwrap()));
    assert_eq!(winner(&rows[1]), 1);
    assert_eq!(spec.graph.stats.verified[..3], [1, 1, 0]);
    plain.draft_vocab = 1;
    assert_serial_and_next_draft(&mut spec, &mut plain);
    // Rewind to the hidden state where the next zero loses at the root.
    spec.rewind(1).unwrap();
    plain.reset();
    plain.prefill(&prompt).unwrap();
    plain.decode(7).unwrap();
    assert_serial_and_next_draft(&mut spec, &mut plain);
    // Exercise full rejection independently of machine-specific timing.
    spec.control = Default::default();
    let (extra, rows) = spec.burst(0, &[], 3).unwrap();
    assert!(extra.is_empty());
    assert_eq!(spec.graph.stats.drafted, 6);
    assert_eq!(bits(&rows[0]), bits(&plain.decode(0).unwrap()));
    assert_serial_and_next_draft(&mut spec, &mut plain);
    assert_eq!(
        bits(&spec.decode(1).unwrap()),
        bits(&plain.decode(1).unwrap())
    );
}

#[test]
fn fused_tail_skips_uncertain_prefix_and_pure_copy() {
    let dir = tempfile::tempdir().unwrap();
    let gg = dir.path().join("mini.gguf");
    let (_, mut tensors) = fixtures();
    tensors.get_mut("output.weight").unwrap().2 = floats(&vec![0.; S.vocab * S.d]);
    write_gg(&gg, tensors);
    let mut spec = model(&gg, 80, Bf16);
    spec.draft_vocab = 2;
    spec.draft_conf = Some(0.4);
    spec.prefill(&[3, 4, 5]).unwrap();
    for depth in [1, 3] {
        // At p=0.5 the first proposal clears the neural gate alone.
        spec.control = Default::default();
        spec.depth = depth;
        let (extra, _) = spec
            .burst_with_tail(0, &[], 7, |_, _| panic!("weak prefix"))
            .unwrap();
        assert_eq!(extra, [0]);
    }
    let (extra, _) = spec
        .burst_with_tail(0, &[0; 7], 7, |_, _| panic!("pure copy"))
        .unwrap();
    assert_eq!(extra, [0; 7]);
    assert_eq!(spec.graph.stats.fused_mtp_sam_drafts, 0);
}

#[cfg(all(test, feature = "npu-prefill"))]
#[test]
fn hmx_prefill_isolated_and_lossless_mtp() {
    let _guard = crate::hmx::TEST_LOCK.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    for dense in [Q8, Q45HadV] {
        check_hmx_mtp(&files, &desc, dense);
    }
}

#[cfg(all(test, feature = "npu-prefill"))]
fn check_hmx_mtp(files: &weights::Files, desc: &Descriptor, dense: DenseQuantMode) {
    let make = |mode| {
        let plan = files.plan_with(desc, S, true, dense, mode).unwrap();
        let estimate = files.plan_with(desc, S, false, dense, mode).unwrap();
        assert_eq!(plan.bytes, estimate.bytes);
        if mode.is_some() && std::env::var("OXE_NEMO_HMX_WIDE_KBLK").as_deref() == Ok("1") {
            // A size estimate cannot know the packed weights' certified shifts.
            assert_ne!(plan.fingerprint, estimate.fingerprint);
            let replay = files.plan_with(desc, S, true, dense, mode).unwrap();
            assert_eq!(plan.fingerprint, replay.fingerprint);
        } else {
            assert_eq!(plan.fingerprint, estimate.fingerprint);
        }
        Engine::new((plan, 464), S, 256, 3, pool(&[]).unwrap(), false, || {
            Some(u64::MAX)
        })
        .unwrap()
    };
    let mut cpu = make(None);
    let mut spec = make(Some(weights::Accelerator::Emu));
    let mut plain = spec.shared().new_session().unwrap();
    plain.graph.serial_prep = true;
    let prompt: Vec<_> = (0..65).map(|i| (7 * i + 3) % 16).collect();
    let calls = |e: &Engine| {
        e.graph
            .shared
            .hmx
            .as_ref()
            .unwrap()
            .runtime
            .lock()
            .unwrap()
            .calls()
    };
    assert_eq!(
        bits(&cpu.prefill(&prompt[..63]).unwrap()),
        bits(&spec.prefill(&prompt[..63]).unwrap())
    );
    assert_eq!(calls(&spec), 0);
    cpu.reset();
    spec.reset();
    let a = cpu.prefill(&prompt).unwrap();
    let b = spec.prefill(&prompt).unwrap();
    assert_eq!(calls(&spec), 32 * 2 + 32 * 2 + 28 * 2);
    assert!(b.iter().all(|x| x.is_finite()));
    let dot = |x: &Row, y: &Row| {
        x.iter()
            .zip(y)
            .map(|(&v, &w)| v as f64 * w as f64)
            .sum::<f64>()
    };
    let cosine = dot(&a, &b) / (dot(&a, &a) * dot(&b, &b)).sqrt();
    eprintln!("Emu vs CPU {dense:?} cosine {cosine:.12}");
    assert!(cosine >= 0.999999);
    assert!(cpu
        .load_state(&mut checkpoint(&spec).as_slice(), prompt.len())
        .is_err());
    assert!(cpu.restore(&spec.snapshot()).is_err());
    assert!(spec.restore(&cpu.snapshot()).is_err());
    let mut logits = plain.prefill(&prompt).unwrap();
    assert_eq!(bits(&b), bits(&logits));
    let first = winner(&b);
    let (extra, rows) = spec.burst(first, &[], 3).unwrap();
    assert_eq!(extra.len(), 3);
    for (id, verified) in std::iter::once(first).chain(extra).zip(rows) {
        assert_eq!(winner(&logits), id);
        logits = plain.decode(id).unwrap();
        assert_eq!(bits(&logits), bits(&verified));
    }
    assert_eq!(calls(&spec), 2 * 184);
    drop(plain);
    let shared = Arc::get_mut(&mut spec.graph.shared).unwrap();
    shared.plan.blocks[1].1.v.get_mut("attn_norm").unwrap()[0] = f32::NAN;
    let e = spec.prefill(&prompt).unwrap_err();
    assert!(e.contains("invalid HMX activation"), "{e}");
    assert!(
        spec.tokens().is_empty()
            && spec.last.is_empty()
            && spec.bank.iter().all(|g| g == &Gdp::default())
    );
    let e = spec.prefill(&prompt).unwrap_err();
    assert!(e.contains("disabled"), "{e}");
    crate::hmx::clear_failure();
}

#[cfg(all(test, feature = "npu-prefill"))]
#[test]
fn hmx_tiled_4096_matches_512_and_recovers_from_cancel() {
    let _guard = crate::hmx::TEST_LOCK.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    let plan = files
        .plan_with(&desc, S, true, Q8, Some(weights::Accelerator::Emu))
        .unwrap();
    let mut e = Engine::new(
        (plan, 464),
        S,
        4104,
        INITIAL_DEPTH,
        pool(&[]).unwrap(),
        false,
        || Some(u64::MAX),
    )
    .unwrap();
    Arc::get_mut(&mut e.graph.shared).unwrap().batch = 4096;
    let prompt: Vec<_> = (0..4096).map(|i| (7 * i + 3) % 16).collect();
    e.set_cancel(Some(Arc::new(std::sync::atomic::AtomicBool::new(false))));
    e.graph.cancel_after_tile = true;
    assert!(e.prefill(&prompt).unwrap_err().starts_with("[cancelled]"));
    assert!(e.tokens().is_empty());
    e.set_cancel(None);
    e.graph.cancel_after_tile = false;
    let calls = |e: &Engine| {
        e.graph
            .shared
            .hmx
            .as_ref()
            .unwrap()
            .runtime
            .lock()
            .unwrap()
            .calls()
    };
    let before = calls(&e);
    let a = e.prefill(&prompt).unwrap();
    assert_eq!(calls(&e) - before, (4096 / e.graph.tile) as u64 * 184);
    assert!(
        e.graph.stats.moe_prep_wall_ns > 0
            && e.graph.stats.moe_body_wall_ns > 0
            && e.graph.stats.hmx_marshal_ns > 0
            && e.graph.stats.gdp_scan_ns > 0
            && e.graph.stats.dsa_score_ns > 0
    );
    let mut plain = e.shared().new_session().unwrap();
    let mut b = vec![];
    for chunk in prompt.chunks(512) {
        b = plain.prefill(chunk).unwrap();
    }
    let dot = |x: &Row, y: &Row| {
        x.iter()
            .zip(y)
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum::<f64>()
    };
    let cosine = dot(&a, &b) / (dot(&a, &a) * dot(&b, &b)).sqrt();
    eprintln!("B=4096 vs 512 Emu cosine {cosine:.12}");
    assert!(cosine >= 0.999999);
    assert_eq!(bits(&a), bits(&b));
    assert!(e.bank == plain.bank && e.graph.kv == plain.graph.kv);
    let mut varied = e.shared().new_session().unwrap();
    let mut pos = 0;
    let before = calls(&e);
    for n in [64, 64, 128, 256, 512, 1024, 2048] {
        let logits = varied.prefill(&prompt[pos..pos + n]).unwrap();
        pos += n;
        if pos == prompt.len() {
            assert_eq!(bits(&logits), bits(&a));
        }
    }
    assert_eq!(pos, prompt.len());
    let tiles = if e.graph.tile == 1024 { 8 } else { 11 };
    assert_eq!(calls(&e) - before, tiles * 184);
    let mut cpu = Engine::new(
        (files.plan(&desc, S, true, Q8).unwrap(), 464),
        S,
        4104,
        INITIAL_DEPTH,
        pool(&[]).unwrap(),
        false,
        || Some(u64::MAX),
    )
    .unwrap();
    Arc::get_mut(&mut cpu.graph.shared).unwrap().batch = 4096;
    for n in [64, 512, 1024, 4096] {
        cpu.reset();
        varied.reset();
        let c = cpu.prefill(&prompt[..n]).unwrap();
        let emu = if n == 4096 {
            a.clone()
        } else {
            varied.prefill(&prompt[..n]).unwrap()
        };
        let cosine = dot(&emu, &c) / (dot(&emu, &emu) * dot(&c, &c)).sqrt();
        eprintln!("B={n} Emu vs CPU q8_0 cosine {cosine:.12}");
        assert!(cosine >= 0.999999);
    }
    let first = winner(&a);
    let (extra, rows) = e.burst(first, &[], 3).unwrap();
    for (id, verified) in std::iter::once(first).chain(extra).zip(rows) {
        assert_eq!(winner(&b), id);
        b = plain.decode(id).unwrap();
        assert_eq!(bits(&b), bits(&verified));
    }
}

#[cfg(test)]
fn overlap_model(
    path: &Path,
    mode: DenseQuantMode,
    slots: usize,
    workers: usize,
    overlap: bool,
) -> Engine {
    let mut e = model(path, slots, mode);
    let shared = Arc::get_mut(&mut e.graph.shared).unwrap();
    shared.spin = None;
    shared.prefill_pool = None;
    shared.expert_overlap = if overlap { Mode::On } else { Mode::Off };
    shared.pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap(),
    );
    e.trace = Some(vec![]);
    e.graph.stats.detail = true;
    assert!(e.stats().ends_with(&format!("expert_overlap={overlap}")));
    e
}

#[cfg(test)]
fn assert_overlap_state(a: &Engine, b: &Engine) {
    let hidden = |e: &Engine| {
        e.trace
            .as_ref()
            .unwrap()
            .iter()
            .map(bits)
            .collect::<Vec<_>>()
    };
    assert_eq!(hidden(a), hidden(b));
    assert_eq!(bits(&a.last), bits(&b.last));
    assert_eq!(a.tokens(), b.tokens());
    assert!(a.bank == b.bank);
    assert!(a.graph.kv == b.graph.kv);
    assert_eq!(a.counts, b.counts);
    let counters = |e: &Engine| {
        let s = &e.graph.stats;
        (
            s.drafted,
            s.accepted,
            s.proposals,
            s.accepts,
            s.hits,
            s.misses,
            s.prefill_misses,
            s.decode_misses,
            s.mtp_misses,
        )
    };
    assert_eq!(counters(a), counters(b));
}

#[test]
fn expert_overlap_matches_serial_bits() {
    let dir = tempfile::tempdir().unwrap();
    let gg = dir.path().join("mini.gguf");
    let (st, gguf) = fixtures();
    write_st(dir.path(), st);
    write_gg(&gg, gguf);
    for path in [dir.path(), gg.as_path()] {
        for mode in DENSE_MODES {
            for workers in [1, 4] {
                let [mut a, mut b] =
                    [false, true].map(|on| overlap_model(path, mode, 464, workers, on));
                let prompt = [1, 3, 4, 6];
                assert_eq!(
                    bits(&a.prefill(&prompt).unwrap()),
                    bits(&b.prefill(&prompt).unwrap())
                );
                for e in [&a, &b] {
                    assert!(e.graph.stats.moe_prep_wall_ns > 0);
                    assert!(e.graph.stats.moe_body_wall_ns > 0);
                }
                assert_overlap_state(&a, &b);
                assert_eq!(bits(&a.decode(2).unwrap()), bits(&b.decode(2).unwrap()));
                assert_overlap_state(&a, &b);
                for (copy, accepted) in [(&[][..], 3), (&[0; 7], 7), (&[0, 1, 0, 0], 1)] {
                    let burst = |e: &mut Engine| {
                        let (extra, rows) = e.burst(0, copy, 7).unwrap();
                        assert_eq!(extra, vec![0; accepted]);
                        rows.iter().map(bits).collect::<Vec<_>>()
                    };
                    assert_eq!(burst(&mut a), burst(&mut b));
                    assert_overlap_state(&a, &b);
                }
                a.rewind(1).unwrap();
                b.rewind(1).unwrap();
                assert_overlap_state(&a, &b);
                assert_eq!(bits(&a.decode(3).unwrap()), bits(&b.decode(3).unwrap()));
                assert_overlap_state(&a, &b);
            }
        }
    }
}

#[test]
fn expert_overlap_mixed_cold_routes() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for rows in [1, 2, 4, 8] {
        let mut reference = overlap_model(dir.path(), Q8, 640, 8, false);
        // Half of each block's sixteen experts are resident, guaranteeing
        // hits and misses for every top ten, including both auto probes.
        let blocks = &reference.graph.shared.plan.blocks[..40];
        let mut profile = vec![];
        for mixer in [Mixer::Gdp, Mixer::Dsa] {
            let before = profile.len();
            for (b, (block, _)) in blocks.iter().enumerate() {
                if block.ffn == Ffn::Moe && block.mixer == mixer {
                    for id in 0..8 {
                        profile.extend(((b * S.experts + id) as u32).to_le_bytes());
                    }
                }
            }
            assert!(profile.len() >= before + 2 * 8 * 4);
        }
        let run = |e: &mut Engine| {
            assert_eq!(e.preload(&profile).unwrap(), profile.len() / 4);
            let last = e
                .forward_checked(&[1, 3, 4, 6, 2, 5, 7, 0][..rows], false)
                .unwrap();
            assert!(e.graph.stats.hits > 0 && e.graph.stats.decode_misses > 0);
            let hidden = e.trace.clone().unwrap();
            assert_eq!(hidden.len(), rows);
            let logits = e.head(&hidden, false).unwrap();
            (bits(&last), logits.iter().map(bits).collect::<Vec<_>>())
        };
        let expected = run(&mut reference);
        for mode in [Mode::On, Mode::Auto] {
            let mut e = overlap_model(dir.path(), Q8, 640, 8, false);
            let shared = Arc::get_mut(&mut e.graph.shared).unwrap();
            shared.expert_overlap = mode;
            assert_eq!(run(&mut e), expected);
            assert_overlap_state(&reference, &e);
        }
    }
}

#[test]
fn expert_overlap_read_error_resets_session() {
    use crate::cache::{Source, Span};
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut e = overlap_model(dir.path(), Q8, 100, 4, true);
    Arc::get_mut(&mut e.graph.shared).unwrap().prefix_enabled = true;
    let mut plain = overlap_model(dir.path(), Q8, 80, 4, false);
    // Give only the first routed block a short file after span validation.
    let path = dir.path().join("short");
    let plan = &mut Arc::get_mut(&mut e.graph.shared).unwrap().plan;
    let block = plan
        .blocks
        .iter()
        .position(|(_, w)| !w.experts.is_empty())
        .unwrap();
    let experts = &mut plan.blocks[block].1.experts;
    let saved = experts.clone();
    let len = experts[0].0[0].0.len;
    fs::write(&path, vec![0; len]).unwrap();
    let span = Span::new(&Source::open(&path).unwrap(), 0, len).unwrap();
    for expert in experts {
        expert.0[0].0 = span.clone();
    }
    fs::write(&path, []).unwrap();
    assert!(e.decode(1).is_err());
    assert!(e.tokens().is_empty() && e.last.is_empty());
    assert!(e.bank == plain.bank && e.graph.kv == plain.graph.kv);
    // Load a nonempty base without warming the broken routed block.
    plain.prefill(&[1, 2]).unwrap();
    let before = checkpoint(&plain);
    e.load_state(&mut before.as_slice(), 2).unwrap();
    assert!(e.burst(0, &[0], 1).is_err());
    assert!(e.graph.prefix1.is_some());
    assert!(checkpoint(&e) == before);
    e.reset();
    plain.reset();
    Arc::get_mut(&mut e.graph.shared).unwrap().plan.blocks[block]
        .1
        .experts = saved;
    assert_eq!(
        bits(&e.prefill(&[1, 2]).unwrap()),
        bits(&plain.prefill(&[1, 2]).unwrap())
    );
    assert!(e.bank == plain.bank && e.graph.kv == plain.graph.kv);
}

#[cfg(test)]
fn fleet_parity(mode: mesh_fleet::Mode, compact: bool, quic: bool) {
    run_parity(mode, compact, quic, None);
}

#[cfg(test)]
fn fleet_budget(path: &Path, compact: DenseQuantMode, slots: usize, ctx: usize) -> u64 {
    let (files, desc) = weights::Files::open(path).unwrap();
    let plan = files
        .partition(&desc, S, false, compact, 0..41, None)
        .unwrap();
    plan.bytes
        + ctx as u64 * KV_BYTES
        + mesh_fleet::fleet_reserve(prefill_batch().min(ctx), false, 0).unwrap()
        + (slots * S.latent * S.hidden / 32 * 34) as u64
}

#[cfg(test)]
fn run_parity(mode: mesh_fleet::Mode, compact: bool, quic: bool, local_slots: Option<usize>) {
    use mesh_fleet::Node;
    use oxe_mesh::nemo::{Link, Quic};
    use oxe_mesh::wire::{endpoint, Network, ALPN};
    use std::net::{TcpListener, TcpStream};
    let dir = tempfile::tempdir().unwrap();
    let path = if compact {
        write_st(dir.path(), fixtures().0);
        dir.path().to_owned()
    } else {
        let path = dir.path().join("fleet.gguf");
        write_gg(&path, fixtures().1);
        path
    };
    // The standalone reference can read BF16 embeddings on demand.
    // Give it an independent checkpoint so only the fleet loses access.
    let reference_dir = tempfile::tempdir().unwrap();
    let mut reference = if compact {
        write_st(reference_dir.path(), fixtures().0);
        model(reference_dir.path(), 464, Q8)
    } else {
        model(&path, 464, Bf16)
    };
    let compact = if compact { Q8 } else { Bf16 };
    assert!(Node::load(&path, 32, 0, mode.clone(), false, S, compact).is_err());
    let budget = local_slots.map_or(32 << 30, |n| fleet_budget(&path, compact, n, 32));
    let coordinator = if local_slots.is_some() {
        reference_dir.path()
    } else {
        &path
    };
    let mut a = Node::load(coordinator, 32, budget, mode.clone(), false, S, compact).unwrap();
    let mut b = Node::load(&path, 32, 32 << 30, mode, true, S, compact).unwrap();
    // Any fleet fallback to checkpoint reads after startup must fail.
    for (block, (_, w)) in reference.graph.shared.plan.blocks.iter().enumerate() {
        let mut arena = reference.graph.shared.lock().unwrap();
        for (id, expert) in w.experts.iter().enumerate() {
            arena
                .cache
                .admit_image(
                    block * S.experts + id,
                    crate::cache::Image::Converted(expert.load(S).unwrap()),
                )
                .unwrap();
        }
    }
    // Hybrid coordinators stream from their own copy. The worker loses
    // access to every shard, even before the first request.
    for file in fs::read_dir(dir.path()).unwrap() {
        fs::OpenOptions::new()
            .write(true)
            .open(file.unwrap().path())
            .unwrap()
            .set_len(0)
            .unwrap();
    }
    let runtime;
    let endpoints;
    let connections;
    let (link, worker) = if quic {
        runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        endpoints = runtime.block_on(async {
            (
                endpoint(&Network::Local).await.unwrap(),
                endpoint(&Network::Local).await.unwrap(),
            )
        });
        let (client, server) = runtime.block_on(async {
            tokio::join!(endpoints.0.connect(endpoints.1.addr(), ALPN), async {
                endpoints.1.accept().await.unwrap().await
            })
        });
        connections = (client.unwrap(), server.unwrap());
        let server = connections.1.clone();
        let (tx, rx) = runtime.block_on(connections.0.open_bi()).unwrap();
        let handle = runtime.handle().clone();
        let link = Link::new(Quic(handle.clone(), tx, rx), [7; 32], false);
        // QUIC exposes the incoming stream only after the first write.
        let worker = std::thread::spawn(move || {
            let (tx, rx) = handle.block_on(server.accept_bi()).unwrap();
            b.serve(Link::new(Quic(handle, tx, rx), [7; 32], true))
        });
        (link, worker)
    } else {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let server = listener.accept().unwrap().0;
        for socket in [&client, &server] {
            socket.set_nodelay(true).unwrap();
            socket
                .set_read_timeout(Some(std::time::Duration::from_secs(30)))
                .unwrap();
        }
        let worker = std::thread::spawn(move || b.serve(Link::new(server, [7; 32], true)));
        (Link::new(client, [7; 32], false), worker)
    };
    let mut fleet = a.connect(link).unwrap();
    let prompt = [1, 3, 4, 6, 3, 2, 1, 6, 5];
    assert_eq!(
        bits(&fleet.prefill(&prompt).unwrap()),
        bits(&reference.prefill(&prompt).unwrap())
    );
    if local_slots.is_some() {
        for n in [1, 2, 4, 8] {
            let tokens = &[1, 3, 4, 6, 3, 2, 1, 6][..n];
            let snapshot = reference.snapshot();
            for (row, &id) in fleet.verify(tokens).unwrap().iter().zip(tokens) {
                assert_eq!(bits(row), bits(&reference.prefill(&[id]).unwrap()));
            }
            reference.restore(&snapshot).unwrap();
            fleet.commit(0).unwrap();
        }
    }
    for keep in [2, 0, 4] {
        let t = fleet.propose(0).unwrap();
        assert_eq!(
            t,
            mesh_fleet::compute(&mut reference, |e, cache| e.propose(cache, 0, &[], 3)).unwrap()
        );
        assert_eq!(t.len(), 4);
        let rows = fleet.verify(&t).unwrap();
        assert!(fleet.commit(5).is_err());
        let snapshot = reference.snapshot();
        for (row, &id) in rows.iter().zip(&t) {
            let expected = reference.prefill(&[id]).unwrap();
            assert_eq!(bits(row), bits(&expected));
            assert_eq!(winner(row), winner(&expected));
        }
        reference.restore(&snapshot).unwrap();
        if keep > 0 {
            reference.prefill(&t[..keep]).unwrap();
        }
        fleet.commit(keep).unwrap();
        assert_eq!(fleet.tokens(), reference.tokens());
        assert_eq!(
            bits(&fleet.prefill(&[5]).unwrap()),
            bits(&reference.prefill(&[5]).unwrap())
        );
    }
    let (extra, rows) = reference.burst(0, &[0, 1, 0], 3).unwrap();
    assert_eq!(
        fleet.greedy(&[0, 0, 1, 0]).unwrap(),
        (extra.len() + 1, winner(rows.last().unwrap()))
    );
    assert_eq!(fleet.tokens(), reference.tokens());
    fleet.close().unwrap();
    worker.join().unwrap().unwrap();
    if let Some(slots) = local_slots {
        let misses = a.engine.graph.stats.misses;
        if slots == 80 {
            // More distinct loads than local keys proves eviction and reload.
            assert!(misses > (29 - 16) * S.experts as u64);
        } else {
            assert_eq!(misses, 0);
        }
    }
}

#[test]
fn hybrid_whole_layer_fleet_matches_local_bits() {
    let desc = Descriptor::from_params(include_bytes!("../tests/nano.json")).unwrap();
    for (value, slots) in [
        ("whole:auto", 80),
        ("whole:auto", (29 - 16) * S.experts),
        ("whole:16", 80),
    ] {
        run_parity(
            mesh_fleet::parse_mode(&desc, value).unwrap(),
            true,
            false,
            Some(slots),
        );
    }
}

#[test]
fn hybrid_fleet_never_caches_remote_layers() {
    use mesh_fleet::{Mode, Node};
    use oxe_mesh::nemo::Link;
    use std::os::unix::net::UnixStream;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("hybrid.gguf");
    write_gg(&path, fixtures().1);
    let load = |budget, worker| Node::load(&path, 32, budget, Mode::AutoWhole, worker, S, Bf16);
    let budget = fleet_budget(&path, Bf16, 80, 32);
    let reserve = mesh_fleet::fleet_reserve(prefill_batch().min(32), false, 0).unwrap();
    let bank = (S.experts * S.latent * S.hidden / 32 * 34) as u64;
    assert!(load(budget - 1, false).is_err());
    assert!(load(reserve + bank - 1, true).is_err());
    let mut a = load(budget, false).unwrap();
    let mut b = load(reserve + 11 * bank - 1, true).unwrap();
    let (client, server) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || b.serve(Link::new(server, [3; 32], true)));
    let mut blocks: Vec<_> = a
        .engine
        .graph
        .shared
        .plan
        .blocks
        .iter()
        .enumerate()
        .filter_map(|(i, (b, _))| (b.ffn == Ffn::Moe).then_some(i))
        .collect();
    blocks.sort_by_key(|&i| i == 40 || a.engine.graph.shared.plan.blocks[i].0.mixer != Mixer::Dsa);
    let mut profile = b"NEMOLF01".to_vec();
    for &b in &blocks {
        for id in 0..S.experts {
            profile.extend(((b * S.experts + id) as u32).to_le_bytes());
            profile.extend(7u32.to_le_bytes());
        }
    }
    let mut fleet = a.connect(Link::new(client, [3; 32], false)).unwrap();
    assert_eq!(fleet.preload(&profile).unwrap(), 80);
    fleet.prefill(&[1, 2, 3, 4]).unwrap();
    let saved = fleet.profile();
    assert_eq!(&saved[..8], b"NEMOLF02");
    let offset = 8 + 41 * S.experts * 4;
    assert_eq!(saved.len(), offset + 80 * 4);
    let mut foreign = saved.clone();
    foreign[8..offset].fill(1);
    assert_eq!(fleet.preload(&foreign).unwrap(), 80);
    for record in saved[offset..].as_chunks::<4>().0 {
        let key = u32::from_le_bytes(record[..4].try_into().unwrap());
        assert!(blocks[10..].contains(&(key as usize / S.experts)));
    }
    fleet.close().unwrap();
    worker.join().unwrap().unwrap();
    assert_eq!(a.engine.graph.stats.routes, 18 * 4 * 10);
    let arena = a.engine.graph.shared.lock().unwrap();
    for &b in &blocks[..10] {
        assert!(!arena.cache.touched(b));
    }
    drop(arena);
    // A new count would invalidate the cached ownership and LFU history.
    let mut changed = load(reserve + 11 * bank, true).unwrap();
    let (client, server) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || changed.serve(Link::new(server, [8; 32], true)));
    assert!(
        matches!(a.connect(Link::new(client,[8;32],false)),Err(msg) if msg.contains("ownership changed"))
    );
    assert!(worker.join().unwrap().is_err());
}
#[test]
fn layer_split_bitwise() {
    fleet_parity(mesh_fleet::Mode::LayerSplit { split: 21 }, true, false);
    for quic in [false, true] {
        fleet_parity(mesh_fleet::Mode::LayerSplit { split: 20 }, false, quic)
    }
}

#[test]
fn latent_expert_parallel_bitwise() {
    for quic in [false, true] {
        fleet_parity(
            mesh_fleet::Mode::LatentExpertParallel { first_remote: 8 },
            false,
            quic,
        )
    }
}

#[test]
fn latent_expert_parallel_q8_bitwise() {
    for quic in [false, true] {
        fleet_parity(
            mesh_fleet::Mode::LatentExpertParallel { first_remote: 8 },
            true,
            quic,
        )
    }
}

#[cfg(test)]
fn check_windows(mode: mesh_fleet::Mode, sizes: &[usize]) {
    use std::io::{self, Read, Write};
    use std::sync::atomic::{AtomicUsize, Ordering};
    // Link flushes once per complete frame. Count only traffic inside verify.
    struct Counted(UnixStream, Arc<AtomicUsize>);
    impl Read for Counted {
        fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
            self.0.read(b)
        }
    }
    impl Write for Counted {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            self.0.write(b)
        }
        fn flush(&mut self) -> io::Result<()> {
            self.1.fetch_add(1, Ordering::Relaxed);
            self.0.flush()
        }
    }
    use mesh_fleet::Node;
    use oxe_mesh::nemo::Link;
    use std::os::unix::net::UnixStream;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("windows.gguf");
    write_gg(&path, fixtures().1);
    let mut reference = model(&path, 464, Bf16);
    let node = |worker| Node::load(&path, 32, 32 << 30, mode.clone(), worker, S, Bf16).unwrap();
    let mut a = node(false);
    let mut b = node(true);
    let (client, server) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || b.serve(Link::new(server, [3; 32], true)));
    let count = Arc::new(AtomicUsize::new(0));
    let client = Counted(client, count.clone());
    let mut fleet = a.connect(Link::new(client, [3; 32], false)).unwrap();
    for &size in sizes {
        let tokens = &[1, 3, 4, 6, 3, 2, 1, 6][..size];
        count.store(0, Ordering::Relaxed);
        let rows = fleet.verify(tokens).unwrap();
        // With 16 fixture experts and a cut at 8, every top-10
        // necessarily includes at least two remote experts.
        if matches!(mode, mesh_fleet::Mode::LatentExpertParallel { .. }) {
            assert_eq!(count.load(Ordering::Relaxed), 28);
        }
        assert_eq!(rows.len(), size);
        for (row, &id) in rows.iter().zip(tokens) {
            assert_eq!(bits(row), bits(&reference.prefill(&[id]).unwrap()));
        }
        fleet.commit(size).unwrap();
    }
    fleet.close().unwrap();
    worker.join().unwrap().unwrap();
}

#[test]
fn batched_remote_preserves_expert_order() {
    check_windows(
        mesh_fleet::Mode::LatentExpertParallel { first_remote: 8 },
        &[1, 2, 4, 8],
    );
}

#[test]
fn whole_layer_remote_matches_local_bits() {
    use mesh_fleet::{ExpertOwnership::*, FleetPlan, Mode};
    let mut plan = FleetPlan([Local; 41]);
    plan.0[..16].fill(RemoteWholeLayer);
    plan.0[20..25].fill(SplitAt(8));
    plan.0[40] = RemoteWholeLayer;
    let mode = Mode::Planned(Arc::new(plan));
    check_windows(mode.clone(), &[1, 4]);
    fleet_parity(mode, true, false);
}

#[test]
fn worker_survives_client_reconnect_keeping_weights() {
    reconnect(mesh_fleet::Mode::LatentExpertParallel { first_remote: 8 });
    reconnect(mesh_fleet::Mode::LayerSplit { split: 20 });
    reconnect(mesh_fleet::Mode::AutoWhole);
}

#[cfg(test)]
fn reconnect(mode: mesh_fleet::Mode) {
    use mesh_fleet::Node;
    use oxe_mesh::nemo::Link;
    use std::os::unix::net::UnixStream;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reconnect.gguf");
    write_gg(&path, fixtures().1);
    let node = |worker| Node::load(&path, 32, 32 << 30, mode.clone(), worker, S, Bf16).unwrap();
    let mut a = node(false);
    let mut b = node(true);
    let (first, peer) = UnixStream::pair().unwrap();
    let (second, reconnected) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || {
        assert!(b.serve(Link::new(peer, [4; 32], true)).is_err());
        b.serve(Link::new(reconnected, [4; 32], true))
    });
    let mut fleet = a.connect(Link::new(first, [4; 32], false)).unwrap();
    fs::File::create(path).unwrap();
    let expected = fleet.prefill(&[1, 3, 2]).unwrap();
    fleet.verify(&[6]).unwrap();
    drop(fleet);
    let mut fleet = a.connect(Link::new(second, [4; 32], false)).unwrap();
    assert!(fleet.tokens().is_empty());
    assert_eq!(bits(&expected), bits(&fleet.prefill(&[1, 3, 2]).unwrap()));
    fleet.close().unwrap();
    worker.join().unwrap().unwrap();
}

#[test]
fn early_shortcut_matches_serial_prep_bits() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    for mixer in [Mixer::Gdp, Mixer::Dsa] {
        assert!(desc
            .trunk
            .iter()
            .any(|b| b.mixer == mixer && b.ffn == Ffn::Moe));
    }
    #[cfg(feature = "npu-prefill")]
    let _guard = crate::hmx::TEST_LOCK.lock().unwrap();
    let compare = |backend| {
        for batch in [64, 512, 1024] {
            let prompt: Vec<_> = (0..batch as u32).map(|i| (7 * i + 3) % 16).collect();
            let run = |serial| {
                let mut e = Engine::new(
                    (files.plan_with(&desc, S, true, Q8, backend).unwrap(), 464),
                    S,
                    batch,
                    INITIAL_DEPTH,
                    Pools {
                        spin: None,
                        decode: compute_pool(&[], 4).unwrap(),
                        prefill: None,
                    },
                    false,
                    || Some(u64::MAX),
                )
                .unwrap();
                Arc::get_mut(&mut e.graph.shared).unwrap().batch = batch;
                if backend.is_none() {
                    e.graph.tile = batch / 2;
                }
                e.graph.moe_outputs = Some(Vec::new());
                e.graph.serial_prep = serial;
                e.trace = Some(vec![]);
                let logits = bits(&e.prefill(&prompt).unwrap());
                assert!(e.graph.stats.moe_prep_wall_ns > 0 && e.graph.stats.moe_body_wall_ns > 0);
                (e, logits)
            };
            let (a, x) = run(true);
            let (b, y) = run(false);
            assert_eq!(x, y, "logits B={batch}");
            let out = a.graph.moe_outputs.as_ref().unwrap();
            assert_eq!(
                out.len(),
                desc.trunk.iter().filter(|b| b.ffn == Ffn::Moe).count() * batch * 3 * S.d
            );
            assert_eq!(out, b.graph.moe_outputs.as_ref().unwrap());
            assert_overlap_state(&a, &b);
            assert_eq!(checkpoint(&a), checkpoint(&b), "state B={batch}");
        }
    };
    compare(None);
    #[cfg(feature = "npu-prefill")]
    compare(Some(weights::Accelerator::Emu));
}

#[test]
fn hybrid_wide_prefill_bitwise() {
    use mesh_fleet::{Mode, Node};
    use oxe_mesh::nemo::Link;
    use std::os::unix::net::UnixStream;
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let path = dir.path();
    let (files, desc) = weights::Files::open(path).unwrap();
    let wide = prefill_batch().max(oxe_mesh::nemo::EXPERT_ROWS + 1);
    let ctx = wide + 70;
    let mut reference = Engine::new(
        (files.plan(&desc, S, true, Q8).unwrap(), 464),
        S,
        ctx,
        INITIAL_DEPTH,
        pool(&[]).unwrap(),
        false,
        || Some(u64::MAX),
    )
    .unwrap();
    let budget = fleet_budget(path, Q8, 80, ctx);
    for mode in [
        Mode::AutoWhole,
        Mode::LatentExpertParallel { first_remote: 8 },
    ] {
        let hybrid = matches!(mode, Mode::AutoWhole);
        let mut a = Node::load(
            path,
            ctx,
            if hybrid { budget } else { 32 << 30 },
            mode.clone(),
            false,
            S,
            Q8,
        )
        .unwrap();
        let mut b = Node::load(path, ctx, 32 << 30, mode, true, S, Q8).unwrap();
        // Force a multi-frame pass and a short mixer tile on the mini model.
        for e in [&mut a.engine, &mut b.engine, &mut reference] {
            Arc::get_mut(&mut e.graph.shared).unwrap().batch = wide;
            e.trace = Some(vec![]);
        }
        a.engine.graph.tile = 63;
        let (client, server) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || b.serve(Link::new(server, [42; 32], true)));
        let mut f = a.connect(Link::new(client, [42; 32], false)).unwrap();
        for n in [64, wide] {
            let prompt: Vec<_> = (0..n as u32).map(|i| (7 * i + 3) % 16).collect();
            assert_eq!(
                bits(&f.prefill(&prompt).unwrap()),
                bits(&reference.prefill(&prompt).unwrap())
            );
        }
        assert!(f.verify(&[1; 9]).is_err());
        let rows = f.verify(&[2, 3, 4]).unwrap();
        assert_eq!(bits(&rows[0]), bits(&reference.decode(2).unwrap()));
        f.commit(1).unwrap();
        assert_eq!(
            bits(&f.verify(&[5]).unwrap()[0]),
            bits(&reference.decode(5).unwrap())
        );
        f.commit(0).unwrap();
        f.close().unwrap();
        worker.join().unwrap().unwrap();
        let trace = a.engine.trace.take().unwrap();
        assert_eq!(trace.len(), 64 + wide);
        for (x, y) in trace.iter().zip(reference.trace.as_ref().unwrap()) {
            assert_eq!(bits(x), bits(y));
        }
        reference.reset();
    }
}

// Keep the expert input at production width without allocating 95B weights.
#[cfg(test)]
pub(super) fn wire_fixture(path: &Path) -> Shape {
    let mut gg = fixtures().1;
    for (name, (dims, _, data)) in &mut gg {
        let axis = if name.ends_with("ffn_latent_down.weight")
            || name.ends_with("ffn_routed_norm.weight")
        {
            0
        } else if name.ends_with("ffn_latent_up.weight") || name.ends_with("ffn_down_exps.weight") {
            1
        } else if name.ends_with("ffn_up_exps.weight") {
            2
        } else {
            continue;
        };
        dims[axis] = 768;
        if name.ends_with("_exps.weight") {
            let mut seed = 123u32;
            *data = (0..16 * 768 * 17)
                .map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    if i % 17 == 0 {
                        120 + (seed % 5) as u8
                    } else {
                        (seed >> 24) as u8
                    }
                })
                .collect();
        } else {
            *data = data.repeat(24);
        }
    }
    write_gg(path, gg);
    Shape { latent: 768, ..S }
}

#[cfg(all(test, feature = "npu-prefill"))]
#[test]
fn fleet_hmx_partition_admission_identity_and_execution() {
    use mesh_fleet::{Mode::LayerSplit, Node};
    use oxe_mesh::nemo::Link;
    use std::os::unix::net::UnixStream;
    use weights::Accelerator::Emu;
    let _guard = crate::hmx::TEST_LOCK.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("stage.gguf");
    write_gg(&path, fixtures().1);
    let (files, desc) = weights::Files::open(&path).unwrap();
    let mode = LayerSplit { split: 20 };
    let load = |worker, budget, accel| {
        Node::load_with(&path, 80, budget, mode.clone(), worker, S, Q8, accel)
    };
    for layers in [0..20, 20..41, 0..0] {
        let plan = |accel| {
            files
                .partition(&desc, S, false, Q8, layers.clone(), accel)
                .unwrap()
        };
        let cpu = plan(None);
        let hmx = plan(Some(Emu));
        assert_ne!(hmx.fingerprint, cpu.fingerprint);
        let mut list = crate::hmx::matrices(&desc, S);
        list.retain(|(b, ..)| layers.contains(b));
        if layers.is_empty() {
            assert_eq!(hmx.bytes, 0);
            assert!(files
                .partition(&desc, S, true, Q8, layers, Some(Emu))
                .unwrap()
                .hmx
                .is_none());
            continue;
        }
        assert_eq!(
            hmx.bytes - cpu.bytes,
            crate::hmx::planned(&list, weights::HmxPolicy::configured().wide) as u64
        );
        let slots: usize = hmx.blocks.iter().map(|(_, w)| w.experts.len()).sum();
        let budget = hmx.bytes
            + mesh_fleet::fleet_reserve(prefill_batch().min(80), true, S.d).unwrap()
            + 80 * KV_BYTES
            + (slots * S.latent * S.hidden / 32 * 34) as u64;
        assert!(load(layers.start > 0, budget - 1, Some(Emu)).is_err());
        assert!(load(layers.start > 0, budget, Some(Emu)).is_ok());
    }
    let mut a = load(false, u64::MAX, Some(Emu)).unwrap();
    let mut cpu = load(true, u64::MAX, None).unwrap();
    let (client, server) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || cpu.serve(Link::new(server, [6; 32], true)));
    assert!(a.connect(Link::new(client, [6; 32], false)).is_err());
    assert!(worker.join().unwrap().is_err());
    let mut b = load(true, u64::MAX, Some(Emu)).unwrap();
    let (client, server) = UnixStream::pair().unwrap();
    let calls = |node: &Node| {
        node.engine
            .graph
            .shared
            .hmx
            .as_ref()
            .unwrap()
            .runtime
            .lock()
            .unwrap()
            .calls()
    };
    let worker = std::thread::spawn(move || {
        b.serve(Link::new(server, [7; 32], true)).unwrap();
        calls(&b)
    });
    let mut fleet = a.connect(Link::new(client, [7; 32], false)).unwrap();
    let prompt: Vec<_> = (0..65).map(|i| i % 16).collect();
    let actual = fleet.prefill(&prompt).unwrap();
    let next = fleet.verify(&[3]).unwrap();
    fleet.commit(1).unwrap();
    fleet.close().unwrap();
    assert!(worker.join().unwrap() > 0 && calls(&a) > 0);
    let plan = files.plan_with(&desc, S, true, Q8, Some(Emu)).unwrap();
    let mut reference = Engine::new((plan, 464), S, 80, 3, pool(&[]).unwrap(), false, || {
        Some(u64::MAX)
    })
    .unwrap();
    assert_eq!(bits(&actual), bits(&reference.prefill(&prompt).unwrap()));
    assert_eq!(bits(&next[0]), bits(&reference.decode(3).unwrap()));
}

#[test]
fn prefix_stride_and_edited_suffix_are_bit_exact() {
    let model_dir = tempfile::tempdir().unwrap();
    write_st(model_dir.path(), fixtures().0);
    for depth in [0, 3] {
        let dir = tempfile::tempdir().unwrap();
        let mut store = PrefixStore::new(dir.path().into(), 1 << 28, 8, 4);
        let mut cold = model_with_depth(model_dir.path(), 464, Q8, depth);
        let mut writer = cold.shared().new_session().unwrap();
        let mut prompt: Vec<_> = (0..27).map(|i| i % 16).collect();
        while writer.tokens.len() < prompt.len() {
            let start = writer.tokens.len();
            let end = start + store.chunk_len(&writer, prompt.len() - start);
            writer.prefill(&prompt[start..end]).unwrap();
            store.checkpoint(&writer, end == prompt.len()).unwrap();
        }
        for k in [8, 16, 24, 27] {
            cold.reset();
            let expected = cold.prefill(&prompt[..k]).unwrap();
            let mut warm = cold.shared().new_session().unwrap();
            let (n, row) = store.restore(&mut warm, &prompt[..k], 0).unwrap().unwrap();
            assert_eq!(k, n);
            assert_eq!(bits(&expected), bits(&row.unwrap()));
            assert_eq!(checkpoint(&cold), checkpoint(&warm));
        }
        prompt[25] ^= 1;
        cold.reset();
        let expected = cold.prefill(&prompt).unwrap();
        let mut warm = cold.shared().new_session().unwrap();
        let (n, row) = store.restore(&mut warm, &prompt, 0).unwrap().unwrap();
        assert_eq!(n, 24);
        assert!(row.is_none());
        let mut actual = warm.prefill(&prompt[n..]).unwrap();
        assert_eq!(bits(&expected), bits(&actual));
        // Includes raw convolution ring, GDP, hidden row and every f16 KV word.
        assert_eq!(checkpoint(&cold), checkpoint(&warm));
        assert!(cold.bank == warm.bank && cold.graph.kv == warm.graph.kv);
        let mut next = winner(&expected);
        for _ in 0..4 {
            assert_eq!(winner(&actual), next);
            actual = warm.decode(next).unwrap();
            let expected = cold.decode(next).unwrap();
            assert_eq!(bits(&expected), bits(&actual));
            next = winner(&expected);
        }
        let mut other = model_with_depth(model_dir.path(), 464, Bf16, depth);
        assert!(store.restore(&mut other, &prompt, 0).unwrap().is_none());
        let mut other = model_with_depth(model_dir.path(), 464, Q8, 3 - depth);
        assert!(store.restore(&mut other, &prompt, 0).unwrap().is_none());
    }
}

#[test]
fn prefix_legacy_corruption_fallback_and_lru() {
    let model_dir = tempfile::tempdir().unwrap();
    write_st(model_dir.path(), fixtures().0);
    let mut e = model(model_dir.path(), 464, Q8);
    let dir = tempfile::tempdir().unwrap();
    e.prefill(&[1, 2]).unwrap();
    let legacy = dir.path().join("old.bin");
    fs::write(&legacy, checkpoint(&e)).unwrap();
    e.prefill(&[3, 4]).unwrap();
    let mut bytes = checkpoint(&e);
    // A valid body under a foreign execution key must never rescue a hit.
    fs::write(
        dir.path().join(format!("{}.nemostate", "0".repeat(64))),
        &bytes,
    )
    .unwrap();
    let mut store = PrefixStore::new(dir.path().into(), (bytes.len() * 2) as u64, 0, 2);
    fs::write(dir.path().join("short"), &bytes[..bytes.len() - 1]).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(dir.path().join("bad"), &bytes).unwrap();
    e.reset();
    assert_eq!(
        store.restore(&mut e, &[1, 2, 3, 4], 0).unwrap().unwrap().0,
        2
    );
    assert_eq!(checkpoint(&e), fs::read(&legacy).unwrap());
    for id in [5, 6, 7] {
        e.reset();
        e.prefill(&[id; 4]).unwrap();
        store.checkpoint(&e, true).unwrap();
        if id == 6 {
            for item in fs::read_dir(dir.path()).unwrap().flatten() {
                if item.path().extension().is_some_and(|s| s == "nemostate") {
                    fs::File::open(item.path())
                        .unwrap()
                        .set_modified(std::time::UNIX_EPOCH)
                        .unwrap();
                }
            }
            e.reset();
            assert!(store.restore(&mut e, &[5; 4], 0).unwrap().is_some());
        }
    }
    for id in [5, 6, 7] {
        e.reset();
        assert_eq!(
            store.restore(&mut e, &[id; 4], 0).unwrap().is_some(),
            id != 6
        );
    }
    assert!(legacy.exists());
}

#[cfg(test)]
pub(super) fn stage_fixture(path: &Path) -> Engine {
    write_gg(path, fixtures().1);
    model(path, 464, Bf16)
}

#[cfg(target_os = "linux")]
#[test]
fn spin_decode_matches_rayon_and_burst_bits() {
    let cpus = sched::online_allowed_cpus();
    if cpus.len() < 2 {
        return;
    }
    let cpus = &cpus[..4.min(cpus.len())];
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for mode in [Bf16, Q8, Q45Had] {
        let [mut a, mut b] =
            [cpus.len(), 1].map(|n| overlap_model(dir.path(), mode, 464, n, false));
        b.graph
            .shared
            .pool
            .install(|| crate::dispatch::start(cpus).unwrap());
        let prompt = [1, 3, 4, 6];
        assert_eq!(
            bits(&a.prefill(&prompt).unwrap()),
            bits(&b.prefill(&prompt).unwrap())
        );
        assert_eq!(bits(&a.decode(2).unwrap()), bits(&b.decode(2).unwrap()));
        for copy in [&[][..], &[0; 7], &[0, 1, 0, 0]] {
            let burst = |e: &mut Engine| {
                let (tokens, rows) = e.burst(0, copy, 7).unwrap();
                (tokens, rows.iter().map(bits).collect::<Vec<_>>())
            };
            assert_eq!(burst(&mut a), burst(&mut b));
            assert_overlap_state(&a, &b);
        }
    }
}
#[cfg(target_os = "linux")]
#[test]
fn session_verify_uses_rayon_with_spin_decode() {
    let cpus = sched::online_allowed_cpus();
    if cpus.len() < 2 {
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let make = |spin| {
        let mut a = overlap_model(dir.path(), Q45Had, 464, 2, false);
        if spin {
            let coordinator = compute_pool(&[], 1).unwrap();
            coordinator.install(|| crate::dispatch::start(&cpus[..2]).unwrap());
            Arc::get_mut(&mut a.graph.shared).unwrap().spin = Some(coordinator);
        }
        let mut b = a.shared().new_session().unwrap();
        b.trace = Some(vec![]);
        a.prefill(&[1, 3, 5]).unwrap();
        b.prefill(&[2, 4]).unwrap();
        [a, b]
    };
    let mut spin = make(true);
    assert!(spin[0]
        .graph
        .shared
        .decode_pool(1)
        .install(crate::dispatch::has_team));
    let mut rayon = make(false);
    for width in 2..=16 {
        assert!(!spin[0]
            .graph
            .shared
            .verify_pool(width)
            .install(crate::dispatch::has_team));
        let tokens: Vec<_> = (0..width).map(|i| ((i + width) % S.vocab) as u32).collect();
        let (a, b) = tokens.split_at(width / 2);
        let run = |pair: &mut [Engine; 2]| {
            let [first, second] = pair;
            Engine::verify_batch(&mut [first, second], &[a, b])
                .unwrap()
                .iter()
                .map(|rows| rows.iter().map(bits).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        assert_eq!(run(&mut spin), run(&mut rayon), "width {width}");
        for (a, b) in spin.iter().zip(&rayon) {
            assert_overlap_state(a, b);
        }
    }
}

#[test]
fn subset_head_matches_full_bits_and_ties() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for mode in [Q8, Q4HadHead, Q45Had] {
        let e = model(dir.path(), 80, mode);
        let head = &e.graph.shared.plan.root.m["output"];
        assert!(head.supports_subset());
        let mut scratch = weights::SubsetScratch::new(S.d, 8);
        let mut list = AdaptiveDraftShortlist::new(head, 8);
        list.observe(&[15, 12, 13]);
        for scale in [1., -1., 0.] {
            let x = vec![(0..S.d)
                .map(|i| scale * ((i * 37 % 23) as f32 - 9.))
                .collect()];
            let full = head.apply(&x).pop().unwrap();
            head.project_subset(&x[0], &[0, 3], &mut scratch);
            let expected = [&full[..4], &full[12..]].concat();
            assert_eq!(bits(&scratch.scores), bits(&expected), "{mode:?}");
            let i = winner(&expected);
            let (got, mass) = list.argmax_subset(head, &x[0]).unwrap();
            assert_eq!(mass.to_bits(), draft_winner(&expected).1.to_bits());
            assert_eq!(got, if i < 4 { i } else { i + 8 });
            if scale == 0. {
                assert_eq!(got, 0);
            }
        }
    }
}

#[test]
fn copy_miss_then_flat_shortlist_matches_serial() {
    let dir = tempfile::tempdir().unwrap();
    let (mut tensors, _) = fixtures();
    tensors.get_mut("output.weight").unwrap().2.fill(0);
    write_st(dir.path(), tensors);
    let mut spec = model(dir.path(), 464, Q45Had);
    let mut plain = spec.shared().new_session().unwrap();
    enable_mini_shortlist(&mut spec);
    spec.draft_conf = None;
    let prompt = [1, 2, 3];
    assert_eq!(
        bits(&spec.prefill(&prompt).unwrap()),
        bits(&plain.prefill(&prompt).unwrap())
    );
    // Reject a copied edge. The first neural burst still gets a probe,
    // then its uniform 1/8 probability vetoes even the first draft.
    for copy in [&[1; 7][..], &[]] {
        let (extra, rows) = spec.burst(0, copy, 7).unwrap();
        assert!(extra.is_empty());
        assert_eq!(rows.len(), 1);
        assert_eq!(bits(&rows[0]), bits(&plain.decode(0).unwrap()));
        assert!(spec.graph.kv == plain.graph.kv);
        assert!(spec.bank == plain.bank);
    }
    assert_eq!(spec.graph.stats.mtp_draft_vocab_rows, 8);
    assert_eq!(spec.graph.stats.vetoed, [1, 0, 0, 0, 0, 0, 0]);
}

#[test]
fn adaptive_rejection_then_greedy_replay() {
    let dir = tempfile::tempdir().unwrap();
    let gg = dir.path().join("mini.gguf");
    let (_, mut b) = fixtures();
    // Keep the miniature backbone but exercise every production vocabulary ID.
    let shape = Shape {
        vocab: NANO.vocab,
        ..S
    };
    let embedding = b.get_mut("token_embd.weight").unwrap();
    embedding.0[0] = shape.vocab;
    embedding.2 = embedding.2.repeat(shape.vocab / S.vocab);
    let head = b.get_mut("output.weight").unwrap();
    head.0[0] = shape.vocab;
    head.2 = vec![0; (shape.vocab - 1) * S.d * 4];
    head.2.extend(floats(&[1.; S.d]));
    write_gg(&gg, b);
    let (files, desc) = weights::Files::open(&gg).unwrap();
    let plan = files.plan(&desc, shape, true, Q45Had).unwrap();
    let mut e = Engine::new(
        (plan, 256),
        shape,
        32,
        INITIAL_DEPTH,
        pool(&[]).unwrap(),
        false,
        || Some(u64::MAX),
    )
    .unwrap();
    let mut plain = e.shared().new_session().unwrap();
    let head = &e.graph.shared.plan.root.m["output"];
    for budget in [0, 32768] {
        assert!(AdaptiveDraftShortlist::with_budget(head, budget)
            .unwrap()
            .is_none());
    }
    assert!(AdaptiveDraftShortlist::configured(head, true)
        .unwrap()
        .is_none());
    assert!(AdaptiveDraftShortlist::with_budget(head, 8193).is_err());
    e.adaptive = AdaptiveDraftShortlist::with_budget(head, 1).unwrap();
    e.graph.stats.detail = true;
    e.draft_conf = Some(0.);
    let prompt = [1, 2, 65539];
    let mut next = winner(&plain.prefill(&prompt).unwrap());
    assert_eq!(next, 262143);
    e.prefill(&prompt).unwrap();
    // A restored prefix has token history but no cached verifier candidates.
    e.restore(&e.snapshot()).unwrap();
    assert!(e.adaptive.as_ref().unwrap().contains(65536));
    assert!(!e.adaptive.as_ref().unwrap().contains(next));
    let mut accepted = 0;
    for step in 0..4 {
        // Force an immediate re-probe independent of the wall-time controller.
        e.depth = INITIAL_DEPTH;
        e.control = Default::default();
        let (extra, rows) = e.burst(next, &[], 3).unwrap();
        if step == 0 {
            assert!(extra.is_empty());
            let stats = &e.graph.stats;
            assert_eq!(stats.first_reject_outside_draft_vocab, 1);
            assert_eq!(stats.mtp_draft_vocab_rows, 3 * 8192);
            assert_eq!(stats.verify_bursts, 1);
            assert_eq!(stats.verify_rows_total, 4);
            assert_eq!(stats.verify_cold_misses_total, stats.decode_misses);
            assert_eq!(
                stats.verify_by_width[3],
                [1, stats.verify_unique_experts_total, stats.decode_misses]
            );
            assert!((28 * 10..=28 * 16).contains(&stats.verify_unique_experts_total));
            assert!(e.adaptive.as_ref().unwrap().contains(next));
        }
        accepted += extra.len();
        assert_eq!(rows.len(), extra.len() + 1);
        for (id, row) in std::iter::once(next).chain(extra).zip(rows) {
            assert_eq!(id, next);
            let reference = plain.decode(id).unwrap();
            assert_eq!(bits(&row), bits(&reference));
            next = winner(&reference);
        }
        assert_eq!(e.tokens(), plain.tokens());
        assert!(e.bank == plain.bank);
    }
    assert!(accepted > 0);
}

#[cfg(test)]
fn mtp_bits(e: &Engine) -> Vec<u16> {
    let kv = &e.graph.kv[40];
    kv.rows
        .iter()
        .chain(&kv.index)
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn anchor_matches_batched_teacher_at_every_width() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for mode in DENSE_MODES {
        let mut e = model(dir.path(), 464, mode);
        e.prefill(&[3, 4, 5]).unwrap();
        mesh_fleet::compute(&mut e, |e, cache| {
            let base = e.tokens.len();
            let prev = vec![e.last.clone(); 8];
            let tokens = [7, 1, 2, 3, 4, 5, 6, 0];
            e.graph.mtp(cache, &tokens[..1], &prev[..1], true)?;
            let anchor = mtp_bits(e);
            for width in 1..=8 {
                e.truncate(base);
                e.graph
                    .mtp(cache, &tokens[..width], &prev[..width], false)?;
                let batch = mtp_bits(e);
                e.graph.kv[40].truncate(S, base);
                assert_eq!(mtp_bits(e), anchor, "{mode:?} width {width}");
                if width > 1 {
                    e.graph
                        .mtp(cache, &tokens[1..width], &prev[1..width], false)?;
                }
                assert_eq!(mtp_bits(e), batch);
            }
            Ok(())
        })
        .unwrap();
    }
}

#[cfg(test)]
fn assert_serial_and_next_draft(spec: &mut Engine, plain: &mut Engine) {
    assert_eq!(mtp_bits(spec), mtp_bits(plain));
    assert!(checkpoint(spec) == checkpoint(plain));
    // Compare ungated MTP predictions across the entire vocabulary so a
    // forced one-token proposal cannot hide a change in draft numerics.
    let next = |e: &mut Engine| {
        mesh_fleet::compute(e, |e, cache| {
            let mut token = 0;
            let mut h = vec![e.last.clone()];
            let mut trace = Vec::new();
            for _ in 0..3 {
                h = e.graph.mtp(cache, &[token], &h, true)?;
                let logits = e.head(&h, false)?.pop().unwrap();
                token = winner(&logits);
                trace.push((token, bits(&logits), bits(&h[0])));
            }
            e.truncate(e.tokens.len());
            Ok(trace)
        })
        .unwrap()
    };
    assert_eq!(next(spec), next(plain));
    assert!(checkpoint(spec) == checkpoint(plain));
}

#[test]
fn anchor_transaction_veto_rewind_and_abort() {
    let dir = tempfile::tempdir().unwrap();
    let gg = dir.path().join("mini.gguf");
    let (_, mut tensors) = fixtures();
    tensors.get_mut("output.weight").unwrap().2 = floats(&vec![0.; S.vocab * S.d]);
    write_gg(&gg, tensors);
    for mode in [Q8, Q45HadV] {
        let mut spec = model(&gg, 464, mode);
        let mut plain = spec.shared().new_session().unwrap();
        for (vocab, keep) in [(1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (2, 1)] {
            for e in [&mut spec, &mut plain] {
                e.reset();
                e.begin_request();
                e.draft_vocab = vocab;
                e.draft_conf = Some(0.9);
                e.prefill(&[3, 4, 5]).unwrap();
            }
            let (extra, rows) = spec.burst(7, &[], 3).unwrap();
            let veto = vocab == 2;
            assert_eq!(extra, vec![0; if veto { 0 } else { 3 }]);
            assert_eq!(
                spec.graph.stats.attempted[..3],
                if veto { [1, 0, 0] } else { [1; 3] }
            );
            assert_eq!(spec.graph.stats.vetoed[..3], [u64::from(veto), 0, 0]);
            for (i, row) in rows.iter().enumerate() {
                assert_eq!(
                    bits(row),
                    bits(&plain.decode(if i == 0 { 7 } else { 0 }).unwrap())
                );
            }
            assert_serial_and_next_draft(&mut spec, &mut plain);
            spec.rewind(keep).unwrap();
            plain.reset();
            plain.prefill(&[3, 4, 5]).unwrap();
            for &t in &[7, 0, 0, 0][..keep] {
                plain.decode(t).unwrap();
            }
            assert_serial_and_next_draft(&mut spec, &mut plain);
        }
        spec.reset();
        spec.draft_vocab = 1;
        spec.prefill(&[3, 4, 5]).unwrap();
        let before = checkpoint(&spec);
        assert!(spec.burst_with_tail(7, &[], 7, |_, _| vec![99]).is_err());
        assert!(checkpoint(&spec) == before);
        let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        spec.set_cancel(Some(flag.clone()));
        assert!(spec
            .burst_with_tail(7, &[], 7, |_, _| {
                flag.store(true, std::sync::atomic::Ordering::Relaxed);
                vec![]
            })
            .unwrap_err()
            .starts_with("[cancelled]"));
        assert!(checkpoint(&spec) == before);
    }
}
#[test]
fn wide_verify_and_replay_match_plain_bits() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for (mode, slots, overlap) in [(Bf16, 192, false), (Q8, 464, true), (Q4HadHead, 464, true)] {
        let mut spec = overlap_model(dir.path(), mode, slots, 4, overlap);
        let mut plain = spec.shared().new_session().unwrap();
        let prompt = [1, 2, 3, 4];
        plain.prefill(&prompt).unwrap();
        let mut states = vec![checkpoint(&plain)];
        let mut logits = Vec::new();
        let mut tokens = vec![7];
        for i in 0..24 {
            let row = plain.decode(tokens[i]).unwrap();
            tokens.push(winner(&row));
            logits.push(bits(&row));
            states.push(checkpoint(&plain));
        }
        for width in [16, 24] {
            for accepted in 0..width {
                spec.reset();
                spec.prefill(&prompt).unwrap();
                let mut draft = tokens[1..width].to_vec();
                if accepted < width - 1 {
                    draft[accepted] ^= 1;
                }
                let before = spec.counters().0;
                let (extra, rows) = spec.burst(tokens[0], &draft, width - 1).unwrap();
                assert_eq!(spec.counters().0 - before, (width - 1) as u64);
                assert_eq!(extra, tokens[1..=accepted]);
                assert_eq!(
                    rows.iter().map(bits).collect::<Vec<_>>(),
                    logits[..=accepted]
                );
                assert_eq!(&spec.tokens()[prompt.len()..], &tokens[..=accepted]);
                assert!(
                    checkpoint(&spec) == states[accepted + 1],
                    "width {width} accepted {accepted}"
                );
                // Discard the last committed input, then replay it. Include
                // full-window cancellation and every possible stop boundary.
                spec.rewind(accepted).unwrap();
                assert!(checkpoint(&spec) == states[accepted]);
                assert_eq!(
                    bits(&spec.decode(tokens[accepted]).unwrap()),
                    logits[accepted]
                );
                assert!(checkpoint(&spec) == states[accepted + 1]);
            }
            spec.reset();
            spec.prefill(&prompt).unwrap();
            for i in 0..3 {
                let draft = vec![tokens[i + 1] ^ 1; width - 1];
                let (extra, rows) = spec.burst(tokens[i], &draft, width - 1).unwrap();
                assert!(extra.is_empty());
                assert_eq!(bits(&rows[0]), logits[i]);
                assert!(checkpoint(&spec) == states[i + 1]);
            }
        }
    }
}
#[test]
fn greedy_head_every_rejection() {
    let dir = tempfile::tempdir().unwrap();
    // Repeat the vocabulary across multiple parallel panels. Every
    // winner has duplicates at larger indices, including the all-zero tie.
    let mut tensors = fixtures().0;
    let shape = Shape { vocab: 256, ..S };
    for key in ["tok_embeddings.weight", "output.weight"] {
        let (dims, _, data) = tensors.get_mut(key).unwrap();
        dims[0] = shape.vocab;
        *data = data.repeat(shape.vocab / S.vocab);
    }
    write_st(dir.path(), tensors);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    for mode in [Bf16, Q8, Q4HadHead, Q45Had] {
        let plan = files.plan(&desc, shape, true, mode).unwrap();
        let head = &plan.root.m["output"];
        let mut buffers = weights::Buffers::default();
        for width in (2..=8).chain([16, 24]) {
            let h: Batch = (0..width)
                .map(|lane| {
                    (0..S.d)
                        .map(|j| {
                            if lane == 0 {
                                0.
                            } else {
                                ((lane * 13 + j * 29) % 37) as f32 - 19.
                            }
                        })
                        .collect()
                })
                .collect();
            let input = crate::q8::Shared::new(&h);
            let full = head.shared(&input);
            let winners: Vec<_> = full.iter().map(|r| winner(r)).collect();
            assert_eq!(winners[0], 0);
            assert!(full.iter().flatten().any(|&x| x < 0.));
            for keep in 1..=width {
                let mut draft = winners[..width - 1].to_vec();
                if keep < width {
                    if keep % 2 == 1 {
                        draft[keep - 1] += S.vocab as u32;
                    } else {
                        draft[keep - 1] ^= 1;
                    }
                }
                let rows = head.verify(&input, &draft, &mut buffers);
                assert_eq!(rows.len(), keep, "{mode:?} width={width}");
                for (lane, row) in rows.into_iter().enumerate() {
                    assert_eq!(winner(&row), winners[lane]);
                    assert_eq!(bits(&row), bits(&full[lane]));
                    buffers.recycle(row);
                }
            }
        }
    }
}

#[test]
fn mtp_q4_only_changes_draft_projections() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let build = |enabled| {
        let (files, desc) = weights::Files::open_with_mtp(dir.path(), enabled).unwrap();
        let plan = files.plan(&desc, S, true, Q8).unwrap();
        assert_eq!(plan.bytes, files.plan(&desc, S, false, Q8).unwrap().bytes);
        plan
    };
    let default = build(false);
    let compact = build(true);
    assert!(compact.bytes < default.bytes);
    assert_ne!(compact.fingerprint, default.fingerprint);
    weights::assert_mtp_policies(&default, &compact);
    let engine = |plan| {
        Engine::new(
            (plan, 464),
            S,
            32,
            INITIAL_DEPTH,
            pool(&[]).unwrap(),
            false,
            || Some(u64::MAX),
        )
        .unwrap()
    };
    let mut plain = engine(default);
    let mut spec = engine(compact);
    let prompt = [1, 3, 4, 6];
    let initial = plain.prefill(&prompt).unwrap();
    assert_eq!(bits(&initial), bits(&spec.prefill(&prompt).unwrap()));
    let mut token = winner(&initial);
    for _ in 0..3 {
        let (extra, rows) = spec.burst(token, &[], 3).unwrap();
        for (i, row) in rows.iter().enumerate() {
            let target = plain.decode(token).unwrap();
            assert_eq!(bits(row), bits(&target));
            token = winner(&target);
            if i < extra.len() {
                assert_eq!(extra[i], token);
            }
        }
    }
}

#[test]
fn wide_copy_falls_back_under_memory_pressure() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut spec = model(dir.path(), 80, Bf16);
    spec.prefill(&[1, 2, 3]).unwrap();
    let (extra, _) = spec.burst(7, &[0; 23], 23).unwrap();
    assert_eq!(extra.len(), 7);
    assert_eq!(spec.wide_charge, 0);
}
#[test]
fn greedy_head_rejects_nonfinite_logits() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut engine = model(dir.path(), 80, Bf16);
    let mut h = vec![vec![1.; S.d]; 3];
    h[0][0] = f32::NAN;
    let error = engine.head(&h, false).unwrap_err();
    assert_eq!(error, "nonfinite Nano logits");
    assert_eq!(engine.project_head(&h, false, &[1, 0]).unwrap_err(), error);
}
#[test]
fn gdp_seed_checkpoints_and_rewind() {
    assert_eq!(
        prefix_bytes(NANO) - (40 * size_of::<Gdp>()) as u64,
        31_653_888
    );
    assert!(prefix_bytes(S) < 1 << 20);
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut spec = model(dir.path(), 100, Bf16);
    Arc::get_mut(&mut spec.graph.shared).unwrap().prefix_enabled = true;
    let mut plain = model(dir.path(), 80, Bf16);
    for width in 2..=8 {
        spec.reset();
        plain.reset();
        let prompt = &[2, 3, 4, 5][..1 + width % 4];
        spec.prefill(prompt).unwrap();
        plain.prefill(prompt).unwrap();
        let before = checkpoint(&spec);
        spec.set_cancel(Some(Arc::new(std::sync::atomic::AtomicBool::new(true))));
        assert!(spec.burst(0, &[0; 7], width - 1).is_err());
        spec.set_cancel(None);
        assert!(checkpoint(&spec) == before);
        assert!(spec.graph.prefix1.is_some());
        for keep in 1..=width {
            plain.decode(0).unwrap();
            let mut copy = vec![0; width - 1];
            if keep < width {
                copy[keep - 1] = 1;
            }
            let (extra, _) = spec.burst(0, &copy, 7).unwrap();
            assert_eq!(extra.len() + 1, keep);
            assert!(
                checkpoint(&spec) == checkpoint(&plain),
                "B={width} keep={keep}"
            );
            spec.rewind(0).unwrap();
            assert!(checkpoint(&spec) == before);
            spec.burst(0, &[0; 7], width - 1).unwrap();
            spec.rewind(keep).unwrap();
            assert!(
                checkpoint(&spec) == checkpoint(&plain),
                "rewind B={width} keep={keep}"
            );
            spec.load_state(&mut before.as_slice(), prompt.len())
                .unwrap();
        }
    }
}

#[test]
fn configured_mtp_five_matches_plain() {
    // Isolate the environment from concurrent tests in the same binary.
    if std::env::var("OXE_NEMO_MTP_MAX_DEPTH").as_deref() != Ok("5") {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("configured_mtp_five_matches_plain")
            .env("OXE_NEMO_MTP_MAX_DEPTH", "5")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut spec = model_with_depth(dir.path(), 100, Bf16, 7);
    let mut plain = model_with_depth(dir.path(), 100, Bf16, 0);
    let prompt = [1, 3, 4, 6];
    let mut token = winner(&plain.prefill(&prompt).unwrap());
    assert_eq!(token, winner(&spec.prefill(&prompt).unwrap()));
    for _ in 0..2 {
        let (extra, rows) = spec.burst(token, &[], 7).unwrap();
        assert_eq!(extra.len(), 5);
        for (id, row) in std::iter::once(token).chain(extra).zip(rows) {
            assert_eq!(id, token);
            let expected = plain.decode(token).unwrap();
            assert_eq!(bits(&row), bits(&expected));
            token = winner(&expected);
        }
        assert!(plain.bank == spec.bank);
        let data = checkpoint(&spec);
        let n = spec.tokens.len();
        spec.reset();
        spec.load_state(&mut data.as_slice(), n).unwrap();
        assert_eq!(spec.depth, 5);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn wave_a_greedy_and_sampled_rewind() {
    // Keep the environment local to this test, including the spin coordinator.
    let cpus = sched::online_allowed_cpus();
    if cpus.len() < 2 {
        return;
    }
    let settings = [
        ("OXE_NEMO_SPIN_POOL", "1"),
        ("OXE_NEMO_THREADS", "2"),
        ("OXE_NEMO_MTP_ADAPTIVE_VOCAB", "1"),
        ("OXE_NEMO_MTP_Q4", "1"),
        ("OXE_NEMO_LMHEAD_EARLY_DROP", "1"),
        ("OXE_NEMO_MTP_MAX_DEPTH", "5"),
        ("OXE_NEMO_GDP_PREFIX", "1"),
        ("OXE_NEMO_SAM_MAX_DRAFT", "23"),
    ];
    if settings
        .iter()
        .any(|&(key, v)| std::env::var(key).as_deref() != Ok(v))
    {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("wave_a_greedy_and_sampled_rewind")
            .envs(settings)
            .env_remove("OXE_NEMO_DRAFT_VOCAB")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let gg = dir.path();
    let shape = Shape { vocab: 16384, ..S };
    let (mut tensors, _) = fixtures();
    let emb = tensors.get_mut("tok_embeddings.weight").unwrap();
    emb.0[0] = shape.vocab;
    emb.2 = emb.2.repeat(shape.vocab / S.vocab);
    // The only nonzero head row starts outside the 8K shortlist.
    let head = tensors.get_mut("output.weight").unwrap();
    head.0[0] = shape.vocab;
    head.2 = vec![0; (shape.vocab - 1) * shape.d * 2];
    head.2
        .extend(half::bf16::from_f32(0.125).to_le_bytes().repeat(S.d));
    write_st(gg, tensors);
    let (files, desc) = weights::Files::open(gg).unwrap();
    let compact = files.plan(&desc, shape, true, Q8).unwrap();
    let (files, desc) = weights::Files::open_with_mtp(gg, false).unwrap();
    let default = files.plan(&desc, shape, true, Q8).unwrap();
    weights::assert_mtp_policies(&default, &compact);
    let build = |plan, depth, pools| {
        Engine::new((plan, 464), shape, 96, depth, pools, false, || {
            Some(u64::MAX)
        })
        .unwrap()
    };
    let mut spec = build(compact, 23, pool(&cpus[..2]).unwrap());
    let mut plain = build(
        default,
        0,
        Pools {
            decode: compute_pool(&[], 2).unwrap(),
            prefill: None,
            spin: None,
        },
    );
    assert!(spec.early_drop);
    assert_eq!(
        spec.graph
            .shared
            .decode_pool(1)
            .install(crate::dispatch::workers),
        2
    );
    assert_eq!(spec.graph.shared.decode_pool(1).current_num_threads(), 1);
    for rows in 1..=16 {
        assert!(!spec
            .graph
            .shared
            .verify_pool(rows)
            .install(crate::dispatch::has_team));
    }
    for rows in [17, 64, 512] {
        let rayon = spec.graph.shared.decode_pool(rows);
        assert_eq!(rayon.current_num_threads(), 2);
        assert!(!rayon.install(crate::dispatch::has_team));
    }
    assert!(spec
        .graph
        .shared
        .decode_pool(1)
        .install(crate::dispatch::has_team));
    assert_eq!(spec.adaptive.as_ref().unwrap().rows(), 8192);
    spec.draft_conf = Some(0.); // Force all five probes irrespective of measured timing.
    let prompt = [1, 2, 3];
    assert_eq!(
        bits(&spec.prefill(&prompt).unwrap()),
        bits(&plain.prefill(&prompt).unwrap())
    );
    spec.restore(&spec.snapshot()).unwrap();
    let cold = shape.vocab as u32 - 1;
    assert!(!spec.adaptive.as_ref().unwrap().contains(cold));
    let (extra, rows) = spec.burst(0, &[], 7).unwrap();
    assert_eq!(spec.graph.stats.mtp_draft_vocab_rows, 5 * 8192);
    assert!(spec.graph.prefix1.is_some());
    assert!(extra.is_empty());
    assert_eq!(rows.len(), 1);
    assert_eq!(bits(&rows[0]), bits(&plain.decode(0).unwrap()));
    assert_eq!(winner(&rows[0]), cold);
    assert!(spec.adaptive.as_ref().unwrap().contains(cold));
    assert!(spec.bank == plain.bank);

    // Build SAM-length proposals from plain greedy steps, then reject
    // inside the second panel of eight. Only complete logits may escape.
    for width in [24, 16] {
        let mut reference = Vec::new();
        let mut ids = vec![cold];
        let keep = if width == 24 { width } else { 10 };
        for i in 0..keep {
            let row = plain.decode(ids[i]).unwrap();
            ids.push(winner(&row));
            reference.push(bits(&row));
        }
        if keep < width {
            ids[keep] ^= 1;
        }
        ids.resize(width, 0);
        let (extra, rows) = spec.burst(ids[0], &ids[1..], width - 1).unwrap();
        assert_eq!(spec.graph.stats.verify_by_width[width - 1][0], 1);
        assert_eq!(extra, ids[1..keep]);
        assert_eq!(rows.iter().map(bits).collect::<Vec<_>>(), reference);
        assert!(spec.bank == plain.bank);
    }

    // Sample from the complete target distribution at T=0.8. A sampled
    // disagreement consumes just its input and rolls back the greedy tail.
    let sample = |row: &Row, u: f64| {
        let peak = row[winner(row) as usize];
        let weight = |v: f32| (f64::from(v - peak) / 0.8).exp();
        let mut left = u * row.iter().copied().map(weight).sum::<f64>();
        row.iter()
            .position(|&v| {
                left -= weight(v);
                left <= 0.
            })
            .unwrap() as u32
    };
    let mut token = cold;
    for u in [0.12, 0.51, 0.83] {
        let target = plain.decode(token).unwrap();
        let proposed = winner(&target);
        let (extra, rows) = spec.burst(token, &[proposed; 7], 7).unwrap();
        assert!(!extra.is_empty());
        assert_eq!(bits(&rows[0]), bits(&target));
        token = sample(&target, u);
        assert_eq!(sample(&rows[0], u), token);
        assert_ne!(token, proposed);
        spec.rewind(1).unwrap();
        assert_eq!(spec.tokens(), plain.tokens());
        assert!(spec.bank == plain.bank);
    }
    assert_eq!(
        bits(&spec.decode(token).unwrap()),
        bits(&plain.decode(token).unwrap())
    );
}

#[cfg(feature = "npu-prefill")]
#[test]
fn hmx_fused_experts() {
    use crate::{
        graph::{stream_outputs, weighted_routed_sum, Routes},
        weights::Accelerator,
    };
    // Isolate environment changes from other plans built by the test harness.
    let Some(root) = std::env::var_os("NEMO_EXPERT_TEST_CHILD") else {
        let dir = tempfile::tempdir().unwrap();
        let (st, gg) = fixtures();
        write_st(dir.path(), st);
        write_gg(&dir.path().join("mini.gguf"), gg);
        let mut fingerprints = std::collections::HashSet::new();
        for (enabled, frac, min) in [
            ("0", "40", "64"),
            ("1", "60", "64"),
            ("1", "40", "65"),
            ("1", "40", "64"),
        ] {
            let output = dir.path().join("fingerprint");
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "engine::mini::hmx_fused_experts", "--nocapture"])
                .env("NEMO_EXPERT_TEST_CHILD", dir.path())
                .env("OXE_NEMO_HMX_EXPERTS", enabled)
                .env("OXE_NEMO_HMX_EXPERT_FRAC", frac)
                .env("OXE_NEMO_HMX_EXPERT_MIN_ROWS", min)
                .status()
                .unwrap();
            assert!(status.success());
            assert!(fingerprints.insert(fs::read(&output).unwrap()));
            fs::remove_file(output).unwrap();
        }
        return;
    };
    let root = std::path::PathBuf::from(root);
    let path = root.join("mini.gguf");
    let (files, desc) = weights::Files::open(&root).unwrap();
    let estimate = files
        .plan_with(&desc, S, false, Bf16, Some(Accelerator::Emu))
        .unwrap();
    fs::write(root.join("fingerprint"), estimate.fingerprint).unwrap();
    if std::env::var("OXE_NEMO_HMX_EXPERTS").unwrap() != "1"
        || std::env::var("OXE_NEMO_HMX_EXPERT_FRAC").unwrap() != "40"
        || std::env::var("OXE_NEMO_HMX_EXPERT_MIN_ROWS").unwrap() != "64"
    {
        return;
    }
    let make = |mode| files.plan_with(&desc, S, true, Bf16, Some(mode)).unwrap();
    let plan = make(Accelerator::Emu);
    assert_eq!(plan.bytes, estimate.bytes);
    if !weights::HmxPolicy::configured().wide {
        assert_eq!(plan.fingerprint, estimate.fingerprint);
    }

    let b = plan
        .blocks
        .iter()
        .position(|(_, w)| !w.experts.is_empty())
        .unwrap();
    let w = &plan.blocks[b].1;
    let mut cache = Cache::new(S, 80).unwrap();
    cache.admit_hint(b * S.experts, &w.experts[0].load(S).unwrap());
    let routes = Routes {
        ids: (0..65)
            .flat_map(|t| (0..10).map(move |r| if r == 9 && t < 2 { 10 } else { r }))
            .collect(),
        weights: (0..650).map(|i| (10 - i % 10) as f32 / 55.).collect(),
        latent: (0..65)
            .map(|i| {
                (0..32)
                    .map(|j| (((i * 17 + j * 23 + i * j * 3) % 101) as f32 - 50.) / 51.)
                    .collect()
            })
            .collect(),
    };
    let mut run = |p: &weights::Plan, enabled: bool, expected: u64| {
        let mut stats = crate::stats::Stats::default();
        let slot = p.hmx.as_ref().unwrap();
        let calls = || slot.runtime.lock().unwrap().calls();
        let epoch = || slot.with_draft_ctx(|_, epoch| Ok(epoch)).unwrap();
        let initial = epoch();
        let start = calls();
        let out = stream_outputs(
            &p.blocks[b].1,
            b,
            &mut cache,
            &routes,
            &crate::mxfp4::Input::batch(&routes.latent, false),
            &mut stats,
            None,
            enabled.then_some(crate::hmx::Layer(slot, b)),
            0..S.experts,
        )
        .unwrap();
        assert_eq!(stats.hmx_experts, expected);
        assert_eq!(calls() - start, expected);
        assert_eq!(initial != epoch(), expected != 0);
        assert_eq!(!stats.hmx_expert.is_zero(), expected != 0);
        assert_eq!(stats.routes, 650);
        assert_eq!(stats.hits, 65);
        out
    };
    let cpu = run(&plan, false, 0);
    // Nine eligible experts, three offloaded. Rank nine has only 63 rows.
    let mixed = run(&plan, true, 3);
    let bitwise = |rows: &Batch| rows.iter().map(bits).collect::<Vec<_>>();
    assert_eq!(bitwise(&mixed), bitwise(&run(&plan, true, 3)));
    let (gg_files, gg_desc) = weights::Files::open(&path).unwrap();
    let gg_plan = gg_files
        .plan_with(&gg_desc, S, true, Bf16, Some(Accelerator::Emu))
        .unwrap();
    assert_eq!(bitwise(&mixed), bitwise(&run(&gg_plan, true, 3)));
    let cosine = |a: &Row, b: &Row| {
        let dot = |a: &Row, b: &Row| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
        dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
    };
    for (i, (x, y)) in mixed.iter().zip(&cpu).enumerate() {
        if i % 10 >= 3 {
            assert_eq!(bits(x), bits(y));
        } else {
            let cos = cosine(x, y);
            assert!(cos >= 0.999, "route {i}: {cos}");
        }
    }
    for missing in [oxn::CAP_W8A8_RELU2, oxn::CAP_W8A8_XU8] {
        let fallback = make(Accelerator::EmuCaps(
            (oxn::CAP_VTCM_FFN | oxn::CAP_W8A8_RELU2 | oxn::CAP_W8A8_XU8) & !missing,
        ));
        assert_ne!(plan.fingerprint, fallback.fingerprint);
        assert_eq!(bitwise(&cpu), bitwise(&run(&fallback, true, 0)));
    }
    let reference = weighted_routed_sum(cpu, &routes.weights);
    let actual = weighted_routed_sum(mixed, &routes.weights);
    for (i, (a, b)) in reference.iter().zip(&actual).enumerate() {
        let cos = cosine(a, b);
        assert!(cos >= 0.999, "row {i}: {cos}");
    }

    let mut engine = Engine::new((plan, 464), S, 256, 3, pool(&[]).unwrap(), false, || {
        Some(u64::MAX)
    })
    .unwrap();
    let prompt = vec![3; 128];
    let first = bits(&engine.prefill(&prompt).unwrap());
    assert!(engine.graph.stats.hmx_experts > 0);
    engine.reset();
    assert_eq!(first, bits(&engine.prefill(&prompt).unwrap()));
}

#[cfg(all(test, feature = "npu-prefill"))]
#[test]
fn vtcm_target_parity_and_recovery() {
    use oxn::vdraft::*;
    // A zero INT8 model always emits shortlist index zero. Exercise both
    // mappings so a leaked shortlist index cannot silently pass the test.
    if std::env::var_os("NEMO_TEST_DRAFT_ID").is_none() {
        let mut payload = vec![128; VDRAFT_PAYLOAD_BYTES];
        for m in VDRAFT_MATRICES {
            payload[m.scales_off..][..m.rows * 4]
                .copy_from_slice(&1f32.to_le_bytes().repeat(m.rows));
        }
        payload[VDRAFT_PACKED_BYTES..]
            .copy_from_slice(&1f32.to_le_bytes().repeat(VDRAFT_NORM_BYTES / 4));
        for id in [0, 7, 8] {
            let mut map = std::array::from_fn(|i| i as u32);
            map.swap(0, id);
            let pack = OxvdPack::from_payload_and_vocab(&payload, map).unwrap();
            let file = tempfile::NamedTempFile::new().unwrap();
            let bytes = if id == 8 {
                crate::vdraft_train::Trainer::new((0..8192).collect())
                    .unwrap()
                    .export()
                    .unwrap()
            } else {
                pack.to_bytes()
            };
            fs::write(file.path(), bytes).unwrap();
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.env_remove("OXE_NEMO_ONLINE_DISTILL");
            if id == 8 {
                child.env("OXE_NEMO_ONLINE_DISTILL", "1");
            }
            assert!(child
                .arg("vtcm_target_parity_and_recovery")
                .env("NEMO_TEST_DRAFT_ID", id.to_string())
                .env("OXE_NEMO_ONLINE_DISTILL_INTERVAL", "2")
                .env_remove("OXE_NEMO_ONLINE_DISTILL_SAVE")
                .env("OXE_NEMO_HMX_DSA", "1")
                .env("OXE_NEMO_VTCM_DRAFTER", file.path())
                .env("OXE_NEMO_MTP_MAX_DEPTH", "4")
                .status()
                .unwrap()
                .success());
        }
        return;
    }
    let id = std::env::var("NEMO_TEST_DRAFT_ID")
        .unwrap()
        .parse::<u32>()
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let shape = Shape { vocab: 16384, ..S };
    let (mut tensors, _) = fixtures();
    let emb = tensors.get_mut("tok_embeddings.weight").unwrap();
    emb.0[0] = shape.vocab;
    emb.2 = emb.2.repeat(shape.vocab / S.vocab);
    let head = tensors.get_mut("output.weight").unwrap();
    head.0[0] = shape.vocab;
    // A nonuniform target with a known winner and a long sampled tail.
    head.2 = vec![0; shape.vocab * S.d * 2];
    head.2[..S.d * 2].copy_from_slice(&half::bf16::from_f32(0.125).to_le_bytes().repeat(S.d));
    write_st(dir.path(), tensors);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    let plan = files
        .plan_with(&desc, shape, true, Q8, Some(weights::Accelerator::Emu))
        .unwrap();
    let mut spec = Engine::new(
        (plan, 464),
        shape,
        128,
        4,
        pool(&[]).unwrap(),
        false,
        || Some(u64::MAX),
    )
    .unwrap();
    let mut plain = spec.shared().new_session().unwrap();
    let shared = spec.shared();
    let slot = shared.hmx.as_ref().unwrap();
    let pos = || slot.with_draft_ctx(|ctx, _| ctx.vtcm_draft_crc().map(|r| r.kv_pos));
    assert_eq!(pos().unwrap(), 0);
    let epoch = || slot.with_draft_ctx(|_, epoch| Ok(epoch)).unwrap();
    let drafter = shared.drafter.as_ref().unwrap();
    if id == 8 {
        let online = drafter.online().unwrap();
        let prompt = [1; 64];
        assert_eq!(
            bits(&spec.prefill(&prompt).unwrap()),
            bits(&plain.prefill(&prompt).unwrap())
        );
        let mut hidden = [0.; crate::vdraft_train::H];
        hidden[..shape.d].copy_from_slice(spec.last_hidden());
        let (_, rows) = spec.burst(1, &[0, 0], 2).unwrap();
        let mut edge = Edge::default();
        online::capture(&mut edge, 1, &rows[0]);
        assert_eq!(bits(&rows[0]), bits(&plain.decode(1).unwrap()));
        spec.rewind(1).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(90);
        while online.latest(0).is_none() {
            assert!(std::time::Instant::now() < deadline, "{}", spec.stats());
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let score = |bytes: &[u8]| {
            crate::vdraft_train::Trainer::load(bytes)
                .unwrap()
                .score(&hidden, std::slice::from_ref(&edge))
                .unwrap()
        };
        let base = fs::read(std::env::var_os("OXE_NEMO_VTCM_DRAFTER").unwrap()).unwrap();
        let before = score(&base);
        let after = score(&online.latest(0).unwrap().1.to_bytes());
        eprintln!("target edge loss {before:.6} -> {after:.6}");
        assert!(after < before);
        assert!(!online.live());
        assert_eq!(spec.graph.stats.vtcm_steps, 0, "cold pack stays in shadow");
        // Isolate the live-bank parity check from worker timing. The Qwen4
        // integration test drives the same gate through real queued samples.
        let _pause = online.enter();
        online.simulate_agreement(&[true; 64]);
        spec.control = Default::default();
        let (extra, rows) = spec.burst(0, &[], 2).unwrap();
        assert!(spec.stats().contains("online_swaps=1"));
        assert!(spec.graph.stats.vtcm_steps > 0);
        let mut seed = 0;
        for (i, row) in rows.iter().enumerate() {
            let reference = plain.decode(seed).unwrap();
            assert_eq!(bits(row), bits(&reference));
            seed = winner(&reference);
            if let Some(token) = extra.get(i) {
                assert_eq!(*token, seed)
            }
        }
        return;
    }
    assert!(drafter.online().is_none() && spec.pending_edges.is_none());
    let loaded = epoch();
    assert_eq!(drafter.loaded_epoch(), Some(loaded));
    let prompt = [1; 64];
    assert_eq!(
        bits(&spec.prefill(&prompt).unwrap()),
        bits(&plain.prefill(&prompt).unwrap())
    );
    // Never probe the evicted payload, even with CRC. There is no retry on
    // RESET/STEP failure, so the first burst must reload before either command.
    assert_ne!(loaded, epoch());
    assert_ne!(drafter.loaded_epoch(), Some(epoch()));
    let mut token = 1;
    let mut expected = 0;
    for steps in 1..=4 {
        spec.control = Default::default();
        let before = spec.graph.stats.vtcm_steps;
        let (extra, rows) = spec.burst(token, &[], steps).unwrap();
        assert_eq!(spec.graph.stats.vtcm_steps - before, steps as u64);
        assert_eq!(drafter.loaded_epoch(), Some(epoch()));
        if id == 0 {
            assert_eq!(extra, vec![0; steps]);
        } else {
            assert!(extra.is_empty());
            assert_eq!(spec.rejection().unwrap().0, id);
        }
        assert_eq!(pos().unwrap(), expected + extra.len() as u32);
        let sampled = steps == 3;
        for (i, row) in rows.iter().enumerate() {
            let reference = plain.decode(token).unwrap();
            assert_eq!(bits(row), bits(&reference));
            if sampled {
                // Inverse CDF on complete target logits with the same draw.
                let sample = |v: &Row| {
                    let peak = v[winner(v) as usize];
                    let weights: Vec<_> = v
                        .iter()
                        .map(|&x| (f64::from(x - peak) / 0.8).exp())
                        .collect();
                    let mut left = 0.31 * weights.iter().sum::<f64>();
                    weights
                        .iter()
                        .position(|w| {
                            left -= w;
                            left <= 0.
                        })
                        .unwrap() as u32
                };
                token = sample(&reference);
                assert_eq!(token, sample(row));
                assert_ne!(token, 0);
                spec.rewind(1).unwrap();
                break;
            }
            token = winner(&reference);
            if i < extra.len() {
                assert_eq!(extra[i], token)
            }
        }
        if !sampled {
            expected += extra.len() as u32
        }
        assert_eq!(pos().unwrap(), expected);
        assert_eq!(spec.tokens(), plain.tokens());
        assert!(spec.bank == plain.bank);
    }
    if id == 0 {
        let mut other = shared.new_session().unwrap();
        let loaded = epoch();
        other.prefill(&prompt).unwrap();
        assert_ne!(loaded, epoch());
        let (extra, _) = other.burst(1, &[], 2).unwrap();
        assert_eq!(extra.len(), 2);
        assert_eq!(pos().unwrap(), 2, "a different session must start fresh");
        spec.restore(&spec.snapshot()).unwrap();
        assert_eq!(
            pos().unwrap(),
            2,
            "a stale owner must not rewind another sequence"
        );
        // The mini shape skips DSA. Submit a real Nano DSA tile on this
        // same device between a proposal and its owner's reset.
        let kv = crate::graph::Kv {
            rows: vec![half::f16::ZERO; 512],
            index: vec![half::f16::ZERO; 128],
            ..Default::default()
        };
        crate::hmx::Layer(slot, 0)
            .dsa(
                &kv,
                &mut vec![vec![1.; 4096]],
                &vec![],
                &vec![],
                &mut other.graph.stats,
            )
            .unwrap();
        assert_ne!(drafter.loaded_epoch(), Some(epoch()));
        other.reset();
        assert_eq!(drafter.loaded_epoch(), Some(epoch()));
        assert_eq!(pos().unwrap(), 0);
    }
    // An out-of-shortlist input must still have usable native teacher KV.
    spec.control = Default::default();
    let before = spec.graph.stats.vtcm_steps;
    let (_, rows) = spec.burst(9000, &[], 1).unwrap();
    assert_eq!(bits(&rows[0]), bits(&plain.decode(9000).unwrap()));
    assert_eq!(spec.graph.stats.vtcm_steps, before);
    spec.reset();
    assert_eq!(pos().unwrap(), 0);
}

#[test]
fn wide_overlap_under_eviction_and_reversed_completions() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for workers in [1, 4] {
        let [mut serial, mut joined] =
            [false, true].map(|on| overlap_model(dir.path(), Q8, 192, workers, on));
        // Force opposite completion orders independently of kernel scheduling.
        serial.shared().lock().unwrap().cache.completion_order = Some(false);
        joined.shared().lock().unwrap().cache.completion_order = Some(true);
        for width in [4, 8, 16, 24] {
            let run = |e: &mut Engine| {
                e.reset();
                e.prefill(&[1, 2, 3]).unwrap();
                let misses = e.graph.stats.decode_misses;
                let before = e.counters().0;
                let (tokens, rows) = e.burst(0, &vec![0; width - 1], width - 1).unwrap();
                assert_eq!(e.counters().0 - before, (width - 1) as u64);
                assert!(e.graph.stats.decode_misses - misses > 80);
                (tokens, rows.iter().map(bits).collect::<Vec<_>>())
            };
            assert_eq!(run(&mut serial), run(&mut joined));
            assert_overlap_state(&serial, &joined);
        }
    }
}

#[cfg(test)]
pub(crate) fn stq_plan() -> Plan {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    let mut plan = files.plan(&desc, S, false, Q8).unwrap();
    let mut keep = true;
    for (_, w) in &mut plan.blocks {
        if !w.experts.is_empty() && keep {
            w.experts.truncate(12);
            keep = false;
        } else {
            w.experts.clear();
        }
    }
    plan
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn stq_wide_charge_does_not_rebudget_the_retained_prefix() {
    let mut cache = Cache::new(NANO, 120).unwrap();
    cache.stq = Some(Box::new(crate::stq::Store::test_ring_with_count(240)));
    let (store, bytes) = cache.stq_ring();
    store.fill_test_ring(bytes);
    let mut arena = Arena {
        prefill_scratch: Default::default(),
        cache,
        budget: 120 * SLOT,
        charged: 0,
        oracle_charged: 0,
    };
    // Enough for the wide journal, but paying for the retained pages
    // a second time would make the post-shrink check fail.
    let live = || Some(RESERVE + 20 * SLOT + WIDE_SESSION);
    arena.charge(WIDE_SESSION, live).unwrap();
    let retained = 120 - WIDE_SESSION.div_ceil(SLOT) as usize;
    assert_eq!(arena.cache.capacity(), retained);
    assert_eq!(arena.cache.limits(), [2 * retained, 0]);
    arena.charge(SLOT, live).unwrap();
    assert_eq!(arena.cache.capacity(), retained - 1);
    arena.release(WIDE_SESSION + SLOT, live);
    assert_eq!(arena.cache.capacity(), 120);
    assert_eq!(
        arena.cache.uncommitted_bytes(),
        (121 - retained) as u64 * SLOT
    );
}

#[test]
fn xray_counts_every_trunk_route_including_short_tails() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut engine = model_with_depth(dir.path(), 256, Bf16, 0);
    let probes = [(0, vec![1, 2, 3]), (5, vec![4; 12])];
    for _ in 0..2 {
        let layers = xray::survey(&mut engine, &probes).unwrap();
        assert_eq!(layers.len(), 29);
        for (layer, experts) in layers {
            assert_eq!(experts.len(), S.experts);
            assert_eq!(
                experts.iter().map(|s| s.hits).sum::<u64>(),
                if layer == 40 { 0 } else { 150 },
                "layer {layer}"
            );
        }
    }
}

#[test]
fn compact_target_matches_plain_compact_decode() {
    use crate::vocab_mask::{Class, CompactVocab};
    let dir = tempfile::tempdir().unwrap();
    let gg = dir.path().join("latin.gguf");
    let (_, b) = fixtures();
    write_gg(&gg, b);
    let open = |depth| {
        let (mut f, d) = weights::Files::open(&gg).unwrap();
        let classes: Vec<_> = (0..S.vocab)
            .map(|i| {
                if i % 4 == 3 {
                    Class::Arabic
                } else {
                    Class::Latin
                }
            })
            .collect();
        f.latin = Some(Arc::new(CompactVocab::new(&classes).unwrap()));
        Engine::new(
            (f.plan(&d, S, true, Bf16).unwrap(), 80),
            S,
            32,
            depth,
            pool(&[]).unwrap(),
            false,
            || Some(u64::MAX),
        )
        .unwrap()
    };
    let mut spec = open(3);
    let mut plain = open(0);
    let mut full = model(&gg, 80, Bf16);
    assert_ne!(spec.state_id(), full.state_id());
    for _ in 0..2 {
        spec.reset();
        plain.reset();
        full.reset();
        let prompt = &[3, 4, 5];
        let y = spec.prefill(prompt).unwrap();
        assert_eq!(bits(&y), bits(&plain.prefill(prompt).unwrap()));
        for (i, v) in full.prefill(prompt).unwrap().iter().enumerate() {
            assert_eq!(
                y[i].to_bits(),
                if i % 4 == 3 { f32::NEG_INFINITY } else { *v }.to_bits()
            );
        }
        let (extra, rows) = spec.burst(0, &[], 3).unwrap();
        for (row, id) in rows.iter().zip(std::iter::once(0).chain(extra)) {
            assert_eq!(bits(row), bits(&plain.decode(id).unwrap()));
        }
        assert!(spec.bank == plain.bank);
    }
}

/// One routed trunk block plus the MTP block, with full-size STQ records.
#[cfg(feature = "testkit")]
pub fn mini_stq_engine(path: &Path, format: crate::stq::Format) -> Engine {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    let mut plan = files.plan(&desc, S, true, Bf16).unwrap();
    let mut routed = false;
    for (block, w) in &mut plan.blocks[..40] {
        if block.ffn == Ffn::Moe {
            if routed {
                block.ffn = Ffn::None;
                w.experts.clear();
            }
            routed = true;
        }
    }
    crate::stq::write_mini_pack(path, &plan, format);
    Engine::new((plan, 256), S, 32, 3, pool(&[]).unwrap(), false, || {
        Some(u64::MAX)
    })
    .unwrap()
}

#[cfg(any(test, feature = "testkit"))]
pub fn mini_vq_engine(path: &Path) -> Engine {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    let mut plan = files.plan(&desc, S, true, Bf16).unwrap();
    let mut routed = false;
    for (block, w) in &mut plan.blocks[..40] {
        if block.ffn == Ffn::Moe {
            if routed {
                block.ffn = Ffn::None;
                w.experts.clear();
            }
            routed = true;
        }
    }
    crate::vq::write_mini_pack(path, &plan);
    Engine::new((plan, 256), S, 32, 3, pool(&[]).unwrap(), false, || {
        Some(u64::MAX)
    })
    .unwrap()
}

#[cfg(test)]
pub(crate) fn stq_survey() -> (Plan, serde_json::Value) {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut engine = model_with_depth(dir.path(), 256, Bf16, 0);
    let mut probes: Vec<_> = (0..5).map(|i| (i, vec![1])).collect();
    probes.extend([(5, vec![4; 12]), (6, vec![5; 12])]);
    let survey = xray::survey(&mut engine, &probes).unwrap();
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    let plan = files.plan(&desc, S, false, Q8).unwrap();
    let profile = xray::report(
        survey,
        blake3::Hash::from(engine.shared().plan.checkpoint_fingerprint)
            .to_hex()
            .to_string(),
        Bf16.name(),
        [1, 1, 1, 1, 1, 12, 12, 0],
        xray::builtin(),
        xray::Thresholds {
            purity: 0.92,
            max_keep_mass: 0.001,
        },
    )
    .unwrap();
    (plan, profile)
}

#[test]
fn adaptive_pool_defaults() {
    for (wide, expected) in [(1, 1), (8, 8), (9, 7), (12, 10), (16, 14)] {
        assert_eq!(default_decode_threads(wide, false), expected);
        assert_eq!(default_decode_threads(wide, true), wide);
    }
}

#[test]
fn adaptive_pool_decode_mtp_and_sam_match_plain_bits() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let prompt = [1, 2, 3, 4];
    let fixture = |decode, wide| {
        let mut e = overlap_model(dir.path(), Q8, 464, decode, false);
        let shared = Arc::get_mut(&mut e.graph.shared).unwrap();
        shared.prefill_pool = Some(compute_pool(&[], wide).unwrap());
        for width in [1, 2, 3, 4, 16, 24] {
            assert_eq!(
                shared.decode_pool(width).current_num_threads(),
                if width < 4 { decode } else { wide }
            );
        }
        e
    };
    let mut plain = fixture(1, 1);
    let prefill = bits(&plain.prefill(&prompt).unwrap());
    let mut tokens = vec![0];
    let mut logits = Vec::new();
    let mut states = Vec::new();
    for i in 0..24 {
        let row = plain.decode(tokens[i]).unwrap();
        tokens.push(winner(&row));
        logits.push(bits(&row));
        states.push(checkpoint(&plain));
    }
    for decode in [1, 2, 4, 8] {
        for wide in [4, 8] {
            let mut e = fixture(decode, wide);
            // A one-entry draft vocabulary keeps all three confidence gates open.
            e.draft_vocab = 1;
            for width in [1, 2, 4, 16, 24] {
                e.reset();
                assert_eq!(bits(&e.prefill(&prompt).unwrap()), prefill);
                let rows = if width == 1 {
                    vec![e.decode(tokens[0]).unwrap()]
                } else {
                    let copy = if width == 4 {
                        &[][..]
                    } else {
                        &tokens[1..width]
                    };
                    let before = e.counters().0;
                    let (extra, rows) = e.burst(tokens[0], copy, width - 1).unwrap();
                    assert_eq!(e.counters().0 - before, (width - 1) as u64);
                    assert_eq!(rows.len(), width);
                    assert_eq!(extra, tokens[1..width]);
                    rows
                };
                assert_eq!(
                    rows.iter().map(bits).collect::<Vec<_>>(),
                    logits[..rows.len()]
                );
                assert!(
                    checkpoint(&e) == states[rows.len() - 1],
                    "decode={decode} wide={wide} width={width}"
                );
            }
        }
    }
}

#[test]
fn attn_prefetch_exact_routes() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for overlap in [false, true] {
        for scale in [0., -8.] {
            let run = |mode| {
                let mut e = overlap_model(dir.path(), Q8, 100, 4, overlap);
                // Suppress or amplify the mixer contribution. The current
                // route is independent of it, subsequent layers are not.
                for (_, w) in &mut Arc::get_mut(&mut e.graph.shared).unwrap().plan.blocks[..40] {
                    for x in w.v.get_mut("hc_attn_write").unwrap() {
                        *x *= scale;
                    }
                }
                e.graph.shared.lock().unwrap().cache.attn_prefetch = mode;
                let mut result = Vec::new();
                for token in [1, 3, 2] {
                    result.push((bits(&e.decode(token).unwrap()), checkpoint(&e)));
                }
                let s = &e.graph.stats;
                assert!(s.decode_misses > 0);
                let expected = if mode == Mode::Off {
                    0
                } else {
                    s.decode_misses
                };
                assert_eq!(s.attn_prefetch_submitted, expected);
                assert_eq!(s.attn_prefetch_hits, expected);
                eprintln!(
                    "scale={scale} overlap={overlap} mode={mode} selected={}/{} misses={}",
                    s.attn_prefetch_hits, s.attn_prefetch_submitted, s.decode_misses
                );
                (result, s.decode_misses)
            };
            let baseline = run(Mode::Off);
            for mode in [Mode::On, Mode::Auto] {
                assert!(baseline == run(mode));
            }
        }
    }
}

#[test]
fn attn_prefetch_auto_gate() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for slots in [100, 464] {
        let mut e = overlap_model(dir.path(), Q8, slots, 2, false);
        e.graph.shared.lock().unwrap().cache.attn_prefetch = Mode::Auto;
        e.graph.stats.attn_hit_streak = 16;
        e.decode(1).unwrap();
        let s = &e.graph.stats;
        assert!(s.decode_misses > 0);
        // First cold layer wakes auto, unless the entire trunk fits.
        assert_eq!(s.attn_prefetch_layers, if slots == 100 { 27 } else { 0 });
    }
}

#[cfg(all(target_os = "linux", feature = "testkit"))]
#[test]
fn attn_prefetch_stq_bits() {
    use crate::stq::Format;
    for format in [Format::Stq1, Format::Stq2] {
        // Keep the exact same checkpoint identity across runs. Release
        // the ring between modes so each starts with ten cold records.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mini.stq");
        let mut e = mini_stq_engine(&path, format);
        e.attach_fast_stq(&path).unwrap();
        let mut run = |mode| {
            e.reset();
            e.release_fast_stq_ring().unwrap();
            e.begin_request();
            e.set_fast_stq_decode(true);
            e.graph.shared.lock().unwrap().cache.attn_prefetch = mode;
            let direct = e.graph.shared.lock().unwrap().cache.stq_has_direct();
            let out = bits(&e.decode(1).unwrap());
            let s = &e.graph.stats;
            assert_eq!(s.stq_misses, 10);
            assert_eq!(
                s.attn_prefetch_submitted,
                if mode == Mode::On && !direct { 10 } else { 0 }
            );
            assert_eq!(s.attn_prefetch_hits, s.attn_prefetch_submitted);
            let saved = checkpoint(&e);
            e.reset();
            e.begin_request();
            e.set_fast_stq_decode(true);
            assert_eq!(bits(&e.decode(1).unwrap()), out);
            assert_eq!(e.graph.stats.stq_misses, 0);
            assert_eq!(e.graph.stats.attn_prefetch_submitted, 0);
            (out, saved)
        };
        let baseline = run(Mode::Off);
        for mode in [Mode::Auto, Mode::On] {
            assert!(baseline == run(mode));
        }
    }
}

#[test]
fn oracle_prefetch_bit_exact_greedy_sampled_and_hits() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let sample_token = |logits: &[f32], state: &mut u64| -> u32 {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = logits.iter().map(|&x| (x - max).exp()).collect();
        let sum: f32 = weights.iter().sum();
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        let target = (*state as f64 / u64::MAX as f64) as f32 * sum;
        let mut acc = 0.0f32;
        for (i, &w) in weights.iter().enumerate() {
            acc += w;
            if acc >= target {
                return i as u32;
            }
        }
        (logits.len() - 1) as u32
    };
    let argmax = |logits: &[f32]| -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32
    };
    for overlap in [false, true] {
        let run = |mode, horizon, sampled: bool| {
            let mut e = overlap_model(dir.path(), Q8, 100, 4, overlap);
            {
                let shared = e.shared();
                let mut arena = shared.lock().unwrap();
                arena
                    .configure_oracle(mode, horizon, &shared.plan.blocks, shared.available)
                    .unwrap();
            }
            let mut rng = 0x5EED_CAFE_u64;
            let mut outputs = Vec::new();
            let mut chosen = Vec::new();
            // Repeated structured trajectory triggers token hotset + cross-layer transitions.
            let trajectory = [1u32, 3, 2, 1, 3, 2, 1, 3, 2, 1, 3, 2];
            for &tok in &trajectory {
                let logits = e.decode(tok).unwrap();
                let pick = if sampled {
                    sample_token(&logits, &mut rng)
                } else {
                    argmax(&logits)
                };
                chosen.push(pick);
                outputs.push(bits(&logits));
            }
            let saved = checkpoint(&e);
            let s = &e.graph.stats;
            let stats_line = e.stats();
            if mode == Mode::On {
                assert!(s.oracle_enqueued > 0, "expected oracle_enqueued > 0");
                assert!(
                    s.oracle_hits > 0,
                    "expected oracle_hits > 0 on repeated trajectory (enqueued={}, evicted={})",
                    s.oracle_enqueued,
                    s.oracle_evicted_unused
                );
                assert!(stats_line.contains("oracle_enqueued="));
                assert!(stats_line.contains("oracle_hits="));
                assert!(stats_line.contains("oracle_evicted_unused="));
                assert!(stats_line.contains("oracle_hit_rate="));
            } else {
                assert_eq!(s.oracle_enqueued, 0);
                assert_eq!(s.oracle_hits, 0);
                assert!(!stats_line.contains("oracle_enqueued="));
            }
            (outputs, chosen, saved)
        };
        for sampled in [false, true] {
            let baseline = run(Mode::Off, 2, sampled);
            for horizon in [1, 2, 4] {
                assert!(
                    baseline == run(Mode::On, horizon, sampled),
                    "parity mismatch overlap={overlap} sampled={sampled} horizon={horizon}"
                );
            }
        }
    }
}

#[test]
fn oracle_prefetch_burst_presweep_and_anti_thrash() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let run_burst = |mode| {
        let mut e = overlap_model(dir.path(), Q8, 100, 4, false);
        {
            let shared = e.shared();
            let mut arena = shared.lock().unwrap();
            arena
                .configure_oracle(mode, 2, &shared.plan.blocks, shared.available)
                .unwrap();
        }
        let mut results = Vec::new();
        for _ in 0..3 {
            let (toks, rows) = e.burst(1, &[3, 2, 4], 4).unwrap();
            results.push((toks, rows.iter().map(bits).collect::<Vec<_>>()));
        }
        if mode == Mode::On {
            assert!(e.graph.stats.oracle_enqueued > 0);
        }
        (results, checkpoint(&e))
    };
    assert!(run_burst(Mode::Off) == run_burst(Mode::On));

    // Anti-thrash: prefetches never touch LFU counts/ages or evict resident slots.
    let mut e = overlap_model(dir.path(), Q8, 100, 4, false);
    e.decode(1).unwrap();
    let shared = e.shared();
    let mut arena = shared.lock().unwrap();
    arena
        .configure_oracle(Mode::On, 2, &shared.plan.blocks, shared.available)
        .unwrap();
    let before_profile = arena.cache.profile();
    let before_resident = arena.cache.resident_count();
    let mut stats = crate::stats::Stats::default();
    // Run oracle_begin_step + oracle_after_route with cold ids that are not demanded.
    arena
        .cache
        .oracle_begin_step(&[7], &shared.plan.blocks, &mut stats);
    for (b, (block, _)) in shared.plan.blocks.iter().enumerate().take(40) {
        if block.ffn == Ffn::Moe {
            arena
                .cache
                .oracle_after_route(b, &[0, 1, 2, 3], &shared.plan.blocks, &mut stats);
        }
    }
    // Second step for token 7 triggers cold prefetches without any demand submit.
    arena
        .cache
        .oracle_begin_step(&[7], &shared.plan.blocks, &mut stats);
    assert!(stats.oracle_enqueued > 0);
    assert_eq!(arena.cache.profile(), before_profile);
    // Shrinking clears queued/ready speculative entries without disturbing kept LFU slots.
    arena.cache.shrink(90).unwrap();
    assert_eq!(
        arena.cache.resident_count(),
        before_resident.min(arena.cache.limits()[0])
    );
    arena.cache.oracle_sync_stats(&mut stats);
    assert!(stats.oracle_evicted_unused <= stats.oracle_enqueued);
}

#[test]
fn oracle_prefetch_auto_gate() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    // 465 gives 464 slots after charging the oracle reservation, fitting all 448 trunk experts.
    for slots in [100, 465] {
        let mut e = overlap_model(dir.path(), Q8, slots, 2, false);
        {
            let shared = e.shared();
            let mut arena = shared.lock().unwrap();
            arena
                .configure_oracle(Mode::Auto, 2, &shared.plan.blocks, shared.available)
                .unwrap();
        }
        e.graph.stats.oracle_hit_streak = crate::oracle::AUTO_PAUSE_STREAK;
        for &tok in &[1u32, 3, 2, 1, 3, 2] {
            e.decode(tok).unwrap();
        }
        let s = &e.graph.stats;
        if slots == 100 {
            assert!(s.oracle_enqueued > 0);
        } else {
            assert_eq!(s.oracle_enqueued, 0);
        }
    }
}

#[test]
fn oracle_arena_budget_accounts_for_worker_and_retains_charge() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    // Full Nano shape accounting on an arena with 120 slots: worker + tables + staging
    // reserves ~20 slots and retains that charge across subsequent charge/release cycles.
    let e = overlap_model(dir.path(), Q8, 100, 2, false);
    let blocks = &e.shared().plan.blocks;
    let n_moe = blocks
        .iter()
        .take(40)
        .filter(|(_, w)| !w.experts.is_empty())
        .count();
    let probe = || Some(64u64 << 30);
    let initial = 128u64 << 20;
    let expected =
        crate::oracle::reserved_bytes(NANO, n_moe, 2, crate::oracle::MAX_READY_SLOTS, true);
    let mut arena = Arena {
        prefill_scratch: Default::default(),
        cache: Cache::init(NANO, 120, None, crate::cache::MtpSlots::Fixed(0)).unwrap(),
        budget: 120 * SLOT + initial,
        charged: initial,
        oracle_charged: 0,
    };
    arena.configure_oracle(Mode::On, 2, blocks, probe).unwrap();
    assert_eq!(arena.oracle_charged, expected);
    assert_eq!(arena.charged, initial + expected);
    let cap_after_oracle = arena.cache.capacity();
    let max_allowed = ((arena.budget - arena.charged) / SLOT) as usize;
    assert_eq!(cap_after_oracle, max_allowed);
    assert!(cap_after_oracle < 120);

    // Subsequent charge + release must retain the oracle reservation.
    let extra = 10 * SLOT;
    arena.charge(extra, probe).unwrap();
    assert_eq!(arena.cache.capacity(), cap_after_oracle - 10);
    arena.release(extra, probe);
    assert_eq!(arena.cache.capacity(), cap_after_oracle);
    assert_eq!(arena.oracle_charged, expected);

    // Disabling oracle releases the reserved charge cleanly.
    arena.configure_oracle(Mode::Off, 2, blocks, probe).unwrap();
    assert_eq!(arena.oracle_charged, 0);
    assert_eq!(arena.charged, initial);
    assert_eq!(arena.cache.capacity(), 120);

    // Under tight memory (only 8 slots above min 80), ready budget degrades cleanly.
    let mut tight = Arena {
        prefill_scratch: Default::default(),
        cache: Cache::init(NANO, 88, None, crate::cache::MtpSlots::Fixed(0)).unwrap(),
        budget: 88 * SLOT + initial,
        charged: initial,
        oracle_charged: 0,
    };
    tight.configure_oracle(Mode::On, 2, blocks, probe).unwrap();
    assert!(tight.cache.capacity() >= 80);
    assert!(tight.oracle_charged < expected);
    assert!(tight.cache.capacity() as u64 * SLOT <= tight.budget - tight.charged);
}

#[test]
fn oracle_prefetch_batched_sessions_and_mode_switch() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let run = |mode| {
        let mut s1 = overlap_model(dir.path(), Q8, 160, 4, false);
        let shared = s1.shared();
        let mut s2 = shared.new_session().unwrap();
        {
            let mut arena = shared.lock().unwrap();
            arena
                .configure_oracle(mode, 2, &shared.plan.blocks, shared.available)
                .unwrap();
        }
        let mut results = Vec::new();
        // Fresh batched workload before any single-session decode.
        for pair in [[1u32, 3], [2, 4], [1, 3], [2, 4], [1, 3], [2, 4]] {
            let rows = NemoSession::decode_batch(&mut [&mut s1, &mut s2], &pair).unwrap();
            results.push(rows.iter().map(bits).collect::<Vec<_>>());
            if mode == Mode::On {
                let arena = shared.lock().unwrap();
                let rt = arena.cache.oracle.as_ref().unwrap();
                assert_eq!(rt.oracle.step_tokens(), &pair);
            }
        }
        // Interleave single-session decode and batched decode; step_tokens must refresh each time.
        results.push(vec![bits(&s1.decode(5).unwrap())]);
        if mode == Mode::On {
            let arena = shared.lock().unwrap();
            let rt = arena.cache.oracle.as_ref().unwrap();
            assert_eq!(rt.oracle.step_tokens(), &[5]);
        }
        let pair = [6u32, 7];
        let rows = NemoSession::decode_batch(&mut [&mut s1, &mut s2], &pair).unwrap();
        results.push(rows.iter().map(bits).collect::<Vec<_>>());
        if mode == Mode::On {
            let arena = shared.lock().unwrap();
            let rt = arena.cache.oracle.as_ref().unwrap();
            assert_eq!(rt.oracle.step_tokens(), &pair);
            assert!(s1.graph.stats.oracle_enqueued > 0);
            assert!(
                s1.graph.stats.oracle_hits > 0,
                "expected batched oracle_hits > 0 (enqueued={})",
                s1.graph.stats.oracle_enqueued
            );
        }
        (results, checkpoint(&s1), checkpoint(&s2))
    };
    assert!(run(Mode::Off) == run(Mode::On));
}

#[cfg(all(target_os = "linux", feature = "testkit"))]
#[test]
fn oracle_prefetch_stq_parity() {
    use crate::stq::Format;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("mini_oracle.stq");
    let mut e = mini_stq_engine(&path, Format::Stq2);
    e.attach_fast_stq(&path).unwrap();
    let mut run = |mode| {
        e.reset();
        e.release_fast_stq_ring().unwrap();
        e.begin_request();
        e.set_fast_stq_decode(true);
        {
            let shared = e.shared();
            let mut arena = shared.lock().unwrap();
            arena
                .configure_oracle(mode, 2, &shared.plan.blocks, shared.available)
                .unwrap();
        }
        let mut outputs = Vec::new();
        for &tok in &[1u32, 1, 1, 1] {
            outputs.push(bits(&e.decode(tok).unwrap()));
        }
        (outputs, checkpoint(&e))
    };
    let baseline = run(Mode::Off);
    assert!(baseline == run(Mode::On));
}

#[cfg(test)]
pub(crate) fn attn_prefetch_fixture() -> (Arc<NemoShared>, Shape) {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    (overlap_model(dir.path(), Q8, 100, 2, false).shared(), S)
}

#[cfg(test)]
fn check_resident_vq_draft(e: &mut Engine) {
    e.graph.stats.draft_resident = Some(4);
    let shared = e.shared();
    let mut arena = shared.lock().unwrap();
    let cache = &mut arena.cache;
    let before = e.graph.stats.stq_routes;
    shared
        .pool
        .install(|| {
            e.graph
                .mtp(cache, &[3], std::slice::from_ref(&e.last), true)
        })
        .unwrap();
    assert_eq!(e.graph.stats.mtp_draft_resident_hits, 4);
    assert_eq!(e.graph.stats.mtp_draft_cold_skipped, 0);
    assert_eq!(e.graph.stats.stq_routes - before, 4);
    assert_eq!(e.graph.stats.stq_misses, 0);
}

#[test]
fn resident_vq_draft_uses_only_active_sidecar() {
    let dir = tempfile::tempdir().unwrap();
    let pack = dir.path().join("model.oxq2h");
    let mut e = mini_vq_engine(&pack);
    e.attach_fast_stq(&pack).unwrap();
    e.prefill(&[1, 2]).unwrap();
    assert_eq!(e.graph.stats.stq_routes, 0);
    e.set_fast_stq_decode(true);
    e.decode(3).unwrap();
    check_resident_vq_draft(&mut e);
    let shared = e.shared();
    let mut arena = shared.lock().unwrap();
    assert!(!arena.cache.stq_draft_resident(false, 0));
    arena.cache.release_ring();
    assert!(!arena.cache.stq_draft_resident(true, 0));
}

#[test]
fn resident_draft_never_loads_or_evicts() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for k in [0, 4, 10] {
        let mut e = partitioned_model(dir.path(), 80, crate::cache::MtpSlots::Fixed(16));
        e.graph.stats.draft_resident = Some(k);
        e.prefill(&[1, 2, 3]).unwrap();
        let shared = e.shared();
        let mut arena = shared.lock().unwrap();
        let cache = &mut arena.cache;
        for warm in [false, true] {
            if warm {
                for (id, expert) in shared.plan.blocks[40].1.experts.iter().enumerate() {
                    let key = 40 * S.experts + id;
                    cache
                        .admit_image(key, crate::cache::load_hint(key, expert, S, None).unwrap())
                        .unwrap();
                }
            }
            let before = cache.profile();
            let h = shared
                .pool
                .install(|| {
                    e.graph
                        .mtp(cache, &[0], std::slice::from_ref(&e.last), true)
                })
                .unwrap();
            assert!(h[0].iter().all(|x| x.is_finite()));
            assert_eq!(cache.profile(), before);
            assert_eq!(e.graph.stats.mtp_misses, 0);
            assert_eq!(e.graph.stats.mtp_draft_cold_skipped, 10);
            assert_eq!(
                e.graph.stats.mtp_draft_resident_hits,
                if warm { k as u64 } else { 0 }
            );
        }
    }
}

#[cfg(test)]
fn cohort_fixture(path: &Path, width: usize, rendezvous: bool, hybrid: bool) -> Vec<Engine> {
    let (f, d) = weights::Files::open(path).unwrap();
    let mut first = Engine::new(
        (f.plan(&d, S, true, Q8).unwrap(), 800),
        S,
        4096,
        INITIAL_DEPTH,
        Pools {
            decode: compute_pool(&[], 2).unwrap(),
            prefill: None,
            spin: None,
        },
        false,
        || Some(u64::MAX),
    )
    .unwrap();
    let shared = Arc::get_mut(&mut first.graph.shared).unwrap();
    shared.rendezvous = rendezvous;
    shared.hybrid = hybrid;
    let mut engines = vec![first];
    for _ in 1..width {
        engines.push(engines[0].shared().new_session().unwrap());
    }
    engines
}

#[test]
fn cohort_fork_preserves_packed_prefix_and_tail() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut live = cohort_fixture(dir.path(), 2, true, true);
    let shared = live[0].shared();
    let mut solo = shared.new_session().unwrap();
    let prompt: Vec<_> = (0..24).map(|i| i % 16).collect();
    for e in live.iter_mut().chain([&mut solo]) {
        e.prefill(&prompt).unwrap();
    }
    Engine::decode_batch(&mut live.iter_mut().collect::<Vec<_>>(), &[2, 3]).unwrap();
    assert!(live[0].cohort);
    solo.decode(2).unwrap();
    let seam = live[0].snapshot();
    let mut fork = live[0].fork_prefix(64).unwrap();
    assert_eq!(checkpoint(&live[0]), checkpoint(&solo));
    assert_eq!(checkpoint(&fork), checkpoint(&solo));
    let expected = bits(&solo.decode(4).unwrap());
    assert_eq!(bits(&fork.decode(4).unwrap()), expected);
    assert_eq!(bits(&live[0].decode(4).unwrap()), expected);
    let tokens = live[0].tokens().to_vec();
    let mut inserted = tokens.clone();
    inserted.insert(12, 5);
    let mut deleted = tokens.clone();
    deleted.remove(12);
    for shifted in [inserted, deleted] {
        assert_eq!(live[0].stitch_at(&shifted, None, &seam, None), None);
        assert_eq!(checkpoint(&live[0]), checkpoint(&solo));
    }
    assert_eq!(live[0].stitch_at(&tokens, None, &seam, None), Some(25));
    assert_eq!(checkpoint(&live[0]), checkpoint(&solo));
    drop((live, fork, solo));
    assert_eq!(shared.lock().unwrap().charged, 0);

    if !weights::kv_fp8() {
        assert!(std::process::Command::new(std::env::current_exe().unwrap())
            .arg("cohort_fork_preserves_packed_prefix_and_tail")
            .env("OXE_NEMO_KV_FP8", "1")
            .status()
            .unwrap()
            .success());
    }
}

#[test]
fn rendezvous_cohort_exact() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut base = cohort_fixture(dir.path(), 1, false, false).pop().unwrap();
    base.prefill(&[1, 2, 3]).unwrap();
    let early = base.snapshot();
    base.prefill(&vec![5; 2050]).unwrap();
    let prefix = checkpoint(&base);
    for width in [2, 4, 8] {
        let mut live = cohort_fixture(dir.path(), width, true, true);
        let mut solo = cohort_fixture(dir.path(), width, false, false);
        for engines in [&mut live, &mut solo] {
            for (i, e) in engines.iter_mut().enumerate() {
                e.load_state(&mut prefix.as_slice(), 2053).unwrap();
                e.decode(i as u32).unwrap();
            }
        }
        let shared = live[0].shared();
        let before = shared.lock().unwrap().charged;
        let mark = live[0].snapshot();
        for step in 0..3 {
            let tokens: Vec<_> = (0..width).map(|i| ((step + i) % S.vocab) as u32).collect();
            let rows =
                Engine::decode_batch(&mut live.iter_mut().collect::<Vec<_>>(), &tokens).unwrap();
            for (i, got) in rows.iter().enumerate() {
                let expected = solo[i].decode(tokens[i]).unwrap();
                assert_eq!(bits(got), bits(&expected));
                assert_eq!(winner(got), winner(&expected));
                assert_eq!(checkpoint(&live[i]), checkpoint(&solo[i]));
            }
            if step == 0 {
                let s = &live[0].graph.stats;
                assert!(s.rendezvous_expert_reuses > 0 && s.rendezvous_weight_bytes_saved > 0);
                let saved = (2053 * base.kv_row_bytes() - 2 * (2 * S.att + S.idx)) as u64
                    * (width - 1) as u64;
                assert_eq!(s.cohort_hybrid_shared_tokens, 2053);
                assert_eq!(s.cohort_hybrid_kv_bytes_saved, saved);
                assert_eq!(before - shared.lock().unwrap().charged, saved);
                for k in &live[0].graph.kv {
                    if let Some(p) = &k.prefix {
                        assert_eq!(Arc::strong_count(p), width);
                    }
                }
                eprintln!(
                    "B={width} saved={saved} prefix_and_tail_bytes={}",
                    width * (2055 * base.kv_row_bytes() - 2 * (2 * S.att + S.idx))
                );
                live[0].restore(&mark).unwrap();
                solo[0].restore(&mark).unwrap();
            } else if step == 1 {
                live[0].restore(&early).unwrap();
                solo[0].restore(&early).unwrap();
            }
        }
        drop(live);
        assert_eq!(shared.lock().unwrap().charged, 0);
    }
}

#[test]
#[ignore = "timed miniature Nano decode, run on an idle machine"]
fn rendezvous_benchmark() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for width in [1, 2, 4, 8] {
        let mut reference = None;
        let mut cold = 0;
        for mode in 0..3 {
            let mut engines = if mode == 0 {
                (0..width)
                    .map(|_| cohort_fixture(dir.path(), 1, false, false).pop().unwrap())
                    .collect()
            } else {
                cohort_fixture(dir.path(), width, mode == 2, false)
            };
            let start = std::time::Instant::now();
            let mut digest = vec![];
            for step in 0..12 {
                let ids: Vec<_> = (0..width)
                    .map(|i| ((i * 3 + step * 7) % S.vocab) as u32)
                    .collect();
                let rows = if mode == 0 {
                    engines
                        .iter_mut()
                        .zip(ids)
                        .map(|(e, t)| e.decode(t).unwrap())
                        .collect()
                } else {
                    Engine::decode_batch(&mut engines.iter_mut().collect::<Vec<_>>(), &ids).unwrap()
                };
                digest.extend(rows.iter().map(bits));
            }
            let rate = (12 * width) as f64 / start.elapsed().as_secs_f64();
            let s = &engines[0].graph.stats;
            eprintln!(
                "B={width} mode={mode} tok/s={rate:.2} cold={} unique={} reuse={} saved={}",
                engines
                    .iter()
                    .map(|e| e.graph.stats.decode_misses)
                    .sum::<u64>(),
                s.rendezvous_unique_experts,
                s.rendezvous_expert_reuses,
                s.rendezvous_weight_bytes_saved
            );
            let misses = engines
                .iter()
                .map(|e| e.graph.stats.decode_misses)
                .sum::<u64>();
            if let Some(expected) = &reference {
                assert_eq!(&digest, expected);
                if mode == 2 && width > 1 {
                    assert!(misses < cold);
                    assert_eq!(
                        s.rendezvous_unique_experts + s.rendezvous_expert_reuses,
                        s.rendezvous_tokens * 10
                    );
                }
            } else {
                cold = misses;
                reference = Some(digest);
            }
        }
    }
}

#[test]
fn miss_gate_matches_serial_state() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut spec = model(dir.path(), 160, Q8);
    let mut plain = model(dir.path(), 160, Q8);
    let prompt = [7, 0, 9];
    spec.prefill(&prompt).unwrap();
    plain.prefill(&prompt).unwrap();
    spec.graph.stats.miss_budget = Some(0);
    for token in 1..16 {
        let (extra, rows) = spec.burst(token, &[0, 0, 0], 3).unwrap();
        let initial = checkpoint(&plain);
        for (row, id) in rows.iter().zip(std::iter::once(token).chain(extra)) {
            assert_eq!(bits(row), bits(&plain.decode(id).unwrap()));
        }
        assert!(checkpoint(&spec) == checkpoint(&plain));
        assert!(spec.graph.kv == plain.graph.kv);
        if spec.graph.stats.miss_gate_truncations > 0 {
            assert!(spec.graph.stats.miss_gate_cold_reads_saved > 0);
            spec.rewind(0).unwrap();
            assert!(checkpoint(&spec) == initial);
            return;
        }
        spec.reset();
        plain.reset();
        spec.prefill(&prompt).unwrap();
        plain.prefill(&prompt).unwrap();
    }
    panic!("gate never truncated");
}

#[test]
fn rendezvous_cold_union_exact() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for width in [2, 4, 8] {
        let mut engines = cohort_fixture(dir.path(), width, true, false);
        let ids: Vec<_> = (0..width as u32).collect();
        let got = Engine::decode_batch(&mut engines.iter_mut().collect::<Vec<_>>(), &ids).unwrap();
        let mut cold = 0;
        for (row, t) in got.iter().zip(ids) {
            let mut solo = cohort_fixture(dir.path(), 1, false, false).pop().unwrap();
            assert_eq!(bits(row), bits(&solo.decode(t).unwrap()));
            cold += solo.graph.stats.decode_misses;
        }
        let s = &engines[0].graph.stats;
        assert!(s.decode_misses < cold);
        assert_eq!(cold - s.decode_misses, s.rendezvous_expert_reuses);
        assert_eq!(s.rendezvous_unique_experts, s.decode_misses);
        assert_eq!(
            s.rendezvous_weight_bytes_saved,
            (cold - s.decode_misses) * 1088
        );
    }
}

#[test]
fn cohort_rejects_different_kv_and_token_ids() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut engines = cohort_fixture(dir.path(), 3, false, true);
    for (i, e) in engines.iter_mut().enumerate() {
        e.prefill(&[if i == 2 { 2 } else { 1 }, 4, 5]).unwrap();
    }
    let cell = &mut engines[1]
        .graph
        .kv
        .iter_mut()
        .find(|k| !k.index.is_empty())
        .unwrap()
        .index[0];
    *cell = half::f16::from_bits(cell.to_bits() ^ 1);
    Engine::decode_batch(&mut engines.iter_mut().collect::<Vec<_>>(), &[2, 3, 4]).unwrap();
    assert!(engines.iter().all(|e| !e.cohort));
}

#[test]
fn kv_fp8_checkpoint_identity() {
    // Set the switch in a child so concurrent engine fixtures remain strict.
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut e = model(dir.path(), 256, Bf16);
    let prompt: Vec<_> = (0..20).map(|i| i % 16).collect();
    let _ = e.prefill(&prompt).unwrap();
    let data = checkpoint(&e);
    if let Some(path) = std::env::var_os("NANO_TEST_REFERENCE") {
        assert!(e.kv_fp8_enabled());
        assert!(e.state_id().contains("kv_fp8"));
        let reference = fs::read(path).unwrap();
        assert!(e
            .load_state(&mut reference.as_slice(), prompt.len())
            .is_err());
        let mut loaded = e.shared().new_session().unwrap();
        loaded
            .load_state(&mut data.as_slice(), prompt.len())
            .unwrap();
        assert_eq!(checkpoint(&loaded), data);
        assert_eq!(
            bits(&e.decode(2).unwrap()),
            bits(&loaded.decode(2).unwrap())
        );
        return;
    }
    assert!(!e.kv_fp8_enabled());
    assert!(e.state_id().contains("kv=f16-index-v1"));
    let path = dir.path().join("reference.bin");
    fs::write(&path, data).unwrap();
    assert!(std::process::Command::new(std::env::current_exe().unwrap())
        .arg("kv_fp8_checkpoint_identity")
        .env("NANO_TEST_REFERENCE", path)
        .env("OXE_NEMO_KV_FP8", "1")
        .status()
        .unwrap()
        .success());
}

#[test]
fn kv_tq4_checkpoint_identity() {
    // Set the switch in a child so concurrent engine fixtures remain strict.
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut e = model(dir.path(), 256, Bf16);
    let prompt: Vec<_> = (0..20).map(|i| i % 16).collect();
    let _ = e.prefill(&prompt).unwrap();
    let data = checkpoint(&e);
    if let Some(path) = std::env::var_os("NANO_TEST_REFERENCE") {
        assert!(e.kv_tq4_enabled());
        assert!(!e.kv_fp8_enabled());
        assert!(e.state_id().contains("kv_tq4-v1"));
        let reference = fs::read(path).unwrap();
        assert!(e
            .load_state(&mut reference.as_slice(), prompt.len())
            .is_err());
        let mut loaded = e.shared().new_session().unwrap();
        loaded
            .load_state(&mut data.as_slice(), prompt.len())
            .unwrap();
        assert_eq!(checkpoint(&loaded), data);
        assert_eq!(
            bits(&e.decode(2).unwrap()),
            bits(&loaded.decode(2).unwrap())
        );
        return;
    }
    assert!(!e.kv_tq4_enabled());
    assert!(e.state_id().contains("kv=f16-index-v1"));
    let path = dir.path().join("reference.bin");
    fs::write(&path, data).unwrap();
    assert!(std::process::Command::new(std::env::current_exe().unwrap())
        .arg("kv_tq4_checkpoint_identity")
        .env("NANO_TEST_REFERENCE", path)
        .env("OXE_KV_TQ4", "1")
        .status()
        .unwrap()
        .success());
}

#[cfg(all(test, target_os = "macos"))]
fn compact_verify_parity() {
    use crate::metal::tests::OVERLAP_CALLS;
    use std::sync::atomic::Ordering::Relaxed;
    let mut plain = copy_engine_with_mode(KlArbitrage);
    let prompt = [1, 2, 3, 4];
    let mut tokens = vec![winner(&plain.prefill(&prompt).unwrap())];
    let mut expected = Vec::new();
    for i in 0..33 {
        let row = plain.decode(tokens[i]).unwrap();
        tokens.push(winner(&row));
        expected.push(row);
    }
    let shared = plain.shared();
    // Bypass adaptive copy depth so M=33 really enters wide CPU fallback.
    for m in [1, 4, 33] {
        let mut spec = shared.new_session().unwrap();
        spec.prefill(&prompt).unwrap();
        let mut arena = shared.lock().unwrap();
        spec.ensure(&mut arena, m).unwrap();
        let proposal = DraftProposal {
            tokens: tokens[..m].to_vec(),
            mtp: 0,
            attempts: 0,
            episodic: false,
            confidence: [0.; 7],
            verify_start: std::time::Instant::now(),
        };
        let before = OVERLAP_CALLS.load(Relaxed);
        let (accepted, rows) = spec
            .verify_burst(&mut arena.cache, &tokens[1..m], proposal)
            .unwrap();
        assert_eq!(OVERLAP_CALLS.load(Relaxed) > before, m <= 32);
        assert_eq!(accepted, tokens[1..m]);
        assert_eq!(
            crate::metal::tests::metrics(&format!("compact M={m}"), &expected[..m], &rows).1,
            0
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "invoked in isolated processes by metal_decode_parity"]
fn metal_sequence() {
    use crate::metal::tests::{OVERLAP_CALLS, OVERLAP_NS};
    use std::sync::atomic::Ordering::Relaxed;
    let mut elapsed = std::time::Duration::ZERO;
    let mut overlap = 0;
    for sampled in [false, true] {
        let mut engine = if crate::metal::experimental() {
            copy_engine_with_mode(KlArbitrage)
        } else {
            mini_copy_engine()
        };
        assert_eq!(
            engine.state_id().starts_with("nano-metal-fp32-"),
            crate::metal::enabled()
        );
        let mut logits = engine.prefill(&[1, 2, 3, 4]).unwrap();
        let mut ids = Vec::new();
        let mut rows = Vec::new();
        let before = OVERLAP_NS.load(Relaxed);
        let start = std::time::Instant::now();
        for draw in [0.31, 0.7, 0.95, 0.02, 0.51, 0.38, 0.82, 0.12] {
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let id = if sampled {
                let p: Vec<_> = logits.iter().map(|v| ((v - max) / 2.5).exp()).collect();
                let mut u = draw * p.iter().sum::<f32>();
                p.iter()
                    .position(|v| {
                        u -= v;
                        u <= 0.
                    })
                    .unwrap()
            } else {
                logits.iter().position(|&v| v == max).unwrap()
            };
            ids.push(id);
            rows.push(logits);
            logits = engine.decode(id as u32).unwrap();
        }
        elapsed += start.elapsed();
        overlap += OVERLAP_NS.load(Relaxed) - before;
        println!("sequence {}", json!([ids, rows]));
    }
    let calls = crate::metal::DISPATCHES.load(std::sync::atomic::Ordering::Relaxed);
    let async_calls = OVERLAP_CALLS.load(Relaxed);
    if crate::metal::experimental() && async_calls > 0 {
        compact_verify_parity();
    }
    assert_eq!(
        async_calls > 0,
        crate::metal::enabled() && std::env::var("OXE_NEMO_METAL_ASYNC").as_deref() == Ok("on")
    );
    println!(
        "dispatches {calls} async={async_calls} mini_tok_s={:.2} overlap_us_per_token={:.3}",
        16. / elapsed.as_secs_f64(),
        overlap as f64 / 16000.
    );
    assert_eq!(
        calls > 0,
        matches!(
            std::env::var("OXE_NEMO_METAL").as_deref(),
            Ok("on" | "experimental")
        )
    );
}

#[cfg(all(test, target_os = "macos"))]
#[test]
#[ignore = "physical Apple GPU"]
fn metal_decode_parity() {
    let run = |mode: &str, overlap: &str| {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["metal_sequence", "--ignored", "--nocapture"])
            .env("OXE_NEMO_METAL", mode)
            .env("OXE_NEMO_METAL_ASYNC", overlap)
            .output()
            .unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(
            output.status.success(),
            "{stdout} {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut data = vec![];
        for line in stdout.lines() {
            if let Some((_, sequence)) = line.split_once("sequence [") {
                data.push(
                    serde_json::from_str::<(Vec<usize>, Batch)>(&format!("[{sequence}")).unwrap(),
                );
            } else if line.contains("dispatches") || line.contains("compact M=") {
                println!("{mode} {line}")
            }
        }
        assert_eq!(data.len(), 2);
        data
    };
    let sync = run("on", "off");
    for ((ids, a), (other, b)) in sync.iter().zip(run("on", "on")) {
        assert_eq!(ids, &other);
        assert_eq!(crate::metal::tests::metrics("async", a, &b).1, 0);
    }
    let reference = run("off", "off");
    for ((ids, a), (other, b)) in reference.iter().zip(run("experimental", "on")) {
        assert_eq!(ids, &other);
        let log_probs = |row: &Row| {
            assert!(row.iter().all(|v| v.is_finite()));
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let z = row
                .iter()
                .map(|&x| (f64::from(x) - max).exp())
                .sum::<f64>()
                .ln();
            row.iter()
                .map(|&x| f64::from(x) - max - z)
                .collect::<Vec<_>>()
        };
        for (p, q) in a.iter().zip(&b) {
            let kl = log_probs(p)
                .into_iter()
                .zip(log_probs(q))
                .map(|(p, q)| p.exp() * (p - q))
                .sum::<f64>();
            println!("compact mini KL={kl:e}");
            assert!(kl.is_finite() && kl < 0.015);
        }
    }
    for ((ids, a), (other, b)) in reference.into_iter().zip(sync) {
        println!("tokens={ids:?}");
        assert_eq!(ids, other);
        assert!(crate::metal::tests::metrics("mini", &a, &b).0 < 1e-5);
    }
}

/// Long-context test fixture. Two vocabulary IDs intentionally share one
/// embedding so a replacement can provably leave every causal row unchanged.
#[cfg(feature = "testkit")]
pub fn mini_stitch_engine() -> Engine {
    let dir = tempfile::tempdir().unwrap();
    let (mut tensors, _) = fixtures();
    let row = 2 * S.d;
    tensors
        .get_mut("tok_embeddings.weight")
        .unwrap()
        .2
        .copy_within(row..2 * row, 2 * row);
    write_st(dir.path(), tensors);
    let (f, d) = weights::Files::open(dir.path()).unwrap();
    Engine::new(
        (f.plan(&d, S, true, Bf16).unwrap(), 2048),
        S,
        2048,
        0,
        pool(&[]).unwrap(),
        false,
        || Some(u64::MAX),
    )
    .unwrap()
}

#[test]
fn thin_bundle_packed_roundtrip() {
    check_thin_bundle_roundtrip("model.oxstq");
}

#[test]
fn thin_bundle_oxq2h_roundtrip() {
    check_thin_bundle_roundtrip("model.oxq2h");
}

#[cfg(test)]
fn check_thin_bundle_roundtrip(filename: &str) {
    use crate::stq::{Format, Store};
    let source = tempfile::tempdir().unwrap();
    write_st(source.path(), fixtures().0);
    for name in [
        "tekken.json",
        "generation_config.json",
        "tokenizer_config.json",
        "unrelated.json",
    ] {
        fs::write(source.path().join(name), b"{}").unwrap();
    }
    let dest = tempfile::tempdir().unwrap();
    let thin = dest.path().join("bundle");
    let pack = dest.path().join(filename);
    let plan = |dir: &Path| {
        let (files, desc) = weights::Files::open_dense_only(dir).unwrap();
        files.plan(&desc, S, true, Bf16).unwrap()
    };
    let run = |mut plan: Plan| {
        let pool = pool(&[]).unwrap();
        let store =
            Store::open_sized(&pack, &mut plan, pool.decode.current_num_threads(), 32).unwrap();
        let mut e = Engine::create(
            (plan, 32768),
            S,
            32,
            3,
            pool,
            false,
            || Some(u64::MAX),
            Some(Box::new(store)),
            0,
        )
        .unwrap();
        let rows = [1, 2].map(|id| bits(&e.decode(id).unwrap()));
        // Fully resident OXQ2H packs serve every route without a cache miss.
        assert!(e.graph.stats.stq_routes > 0);
        if filename == "model.oxstq" {
            assert!(e.graph.stats.stq_misses > 0);
        } else {
            check_resident_vq_draft(&mut e);
        }
        rows
    };
    let full = plan(source.path());
    let fingerprint = full.checkpoint_fingerprint;
    match filename {
        "model.oxq2h" => crate::vq::write_mini_pack(&pack, &full),
        "model.oxstq" => crate::stq::write_mini_pack(&pack, &full, Format::Stq2),
        _ => unreachable!(),
    }
    let expected = run(full);
    weights::thin::export(source.path(), &thin, S).unwrap();
    assert!(weights::thin::export(source.path(), &thin, S).is_err());
    source.close().unwrap();
    assert_eq!(fs::read_dir(&thin).unwrap().count(), 6);
    for name in [
        "params.json",
        "tekken.json",
        "generation_config.json",
        "tokenizer_config.json",
    ] {
        assert!(thin.join(name).is_file());
    }
    let dense = thin.join("dense.safetensors");
    let mut data = fs::read(&dense).unwrap();
    let n = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
    let header = std::str::from_utf8(&data[8..8 + n]).unwrap();
    assert!(header.contains(".shared_experts."));
    assert!(!header.contains(".experts."));
    let mut loaded = plan(&thin);
    assert_eq!(loaded.checkpoint_fingerprint, fingerprint);
    assert!(loaded.blocks.iter().all(|(_, w)| w.experts.is_empty()));
    loaded.checkpoint_fingerprint[0] ^= 1;
    assert!(Store::validated(&pack, &loaded, 1, 32).is_err());
    loaded.checkpoint_fingerprint = fingerprint;
    assert_eq!(run(loaded), expected);
    let error = Engine::open(&thin, 32, 1 << 34).err().unwrap();
    assert!(
        error.contains("thin bundle lacks MXFP4") && error.contains("open_stq"),
        "{error}"
    );
    let manifest = thin.join("thin_manifest.json");
    let original = fs::read(&manifest).unwrap();
    let mut value: serde_json::Value = serde_json::from_slice(&original).unwrap();
    value["checkpoint_fingerprint"] = json!("00".repeat(32));
    fs::write(&manifest, value.to_string()).unwrap();
    assert!(weights::Files::open_dense_only(&thin).is_err());
    fs::write(&manifest, original).unwrap();
    *data.last_mut().unwrap() ^= 1;
    fs::write(&dense, &data).unwrap();
    assert!(weights::Files::open_dense_only(&thin).is_err());
    fs::remove_file(dense).unwrap();
    assert!(weights::Files::open_dense_only(&thin).is_err());
}

#[test]
fn ultra_wide_copy_replay() {
    let dir = tempfile::tempdir().unwrap();
    let gg = dir.path().join("wide.gguf");
    write_gg(&gg, fixtures().1);
    let (files, d) = weights::Files::open(&gg).unwrap();
    let mut spec = Engine::new(
        (files.plan(&d, S, true, Bf16).unwrap(), 464),
        S,
        160,
        3,
        pool(&[]).unwrap(),
        false,
        || Some(u64::MAX),
    )
    .unwrap();
    let mut plain = spec.shared().new_session().unwrap();
    let mut tokens = vec![7];
    let mut logits = vec![];
    for i in 0..129 {
        let row = plain.decode(tokens[i]).unwrap();
        tokens.push(winner(&row));
        logits.push(bits(&row));
    }
    for width in [16, 24, 32, 64, 104, 128] {
        spec.reset();
        for rung in [24, 32, 64, 104] {
            if rung >= width {
                break;
            }
            spec.control.observe_copy(rung - 1, rung - 1);
        }
        // Cover a short seam as well as every full controller rung.
        let end = if width == 16 { 16 } else { 128 };
        let (extra, rows) = spec.burst(tokens[0], &tokens[1..end], 127).unwrap();
        assert_eq!(extra, tokens[1..width]);
        assert_eq!(rows.iter().map(bits).collect::<Vec<_>>(), logits[..width]);
        let keep = width / 2 + 1;
        spec.rewind(keep).unwrap();
        assert_eq!(bits(&spec.decode(tokens[keep]).unwrap()), logits[keep]);
    }
}

#[test]
fn curated_groups_survive_churn_without_widening_the_head() {
    let dir = tempfile::tempdir().unwrap();
    let mut tensors = fixtures().0;
    let shape = Shape { vocab: 256, ..S };
    for key in ["tok_embeddings.weight", "output.weight"] {
        let (dims, _, data) = tensors.get_mut(key).unwrap();
        dims[0] = shape.vocab;
        *data = data.repeat(shape.vocab / S.vocab);
    }
    write_st(dir.path(), tensors);
    let (files, desc) = weights::Files::open(dir.path()).unwrap();
    let plan = files.plan(&desc, shape, true, Q8).unwrap();
    let head = &plan.root.m["output"];
    let mut list = AdaptiveDraftShortlist::with_budget(head, 32)
        .unwrap()
        .unwrap();
    // Warm the thread pool before measuring per-round shortlist work.
    list.argmax_subset(head, &[0.; S.d]).unwrap();
    let before = crate::test_alloc::local_count();
    list.curate(&[u32::MAX, 256, 7, 252, 255, 31, 240]);
    for prompt in [&[9, 8][..], &[], &[11, 4, 7]] {
        list.reset(prompt);
        for id in 32..224 {
            list.observe(&[id, 256, u32::MAX]);
            assert!(list.contains(id));
            assert!(list.contains(31));
            assert!(list.contains(255));
            assert!(!list.contains(240));
        }
        assert_eq!((0..256).filter(|&id| list.contains(id)).count(), 32);
        assert_eq!(list.argmax_subset(head, &[0.; S.d]).unwrap().0, 0);
    }
    list.curate(&[]);
    list.reset(&[]);
    assert!(!list.contains(255));
    assert!((0..32).all(|id| list.contains(id)));
    assert_eq!(crate::test_alloc::local_count(), before);
}

#[test]
fn shortlist_empty_invalid_and_tiny_inputs() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let e = model(dir.path(), 80, Q8);
    let head = &e.graph.shared.plan.root.m["output"];
    for rows in [0, 16, 20, 32768] {
        assert!(AdaptiveDraftShortlist::with_budget(head, rows)
            .unwrap()
            .is_none());
    }
    for rows in [2, 4, 7, 9, usize::MAX] {
        assert!(AdaptiveDraftShortlist::with_budget(head, rows).is_err());
    }
    let mut list = AdaptiveDraftShortlist::with_budget(head, 8)
        .unwrap()
        .unwrap();
    list.curate(&[15; 300]);
    list.reset(&[u32::MAX, 16, 255]);
    list.learn(&[]);
    list.learn(&[f32::NAN; 16]);
    assert!(!list.contains(u32::MAX));
    assert!(!list.contains(16));
    assert!(!list.contains(15));
    list.observe(&[15, 8]);
    assert!(list.contains(0));
    assert!(list.contains(8));
    assert!(!list.contains(15));
    assert_eq!(list.rows(), 8);
    assert_eq!(list.argmax_subset(head, &[0.; S.d]).unwrap().0, 0);
}

#[test]
fn sequential_veto_and_copy_bypass_preserve_target_and_mtp_state() {
    let dir = tempfile::tempdir().unwrap();
    let mut tensors = fixtures().0;
    tensors.get_mut("output.weight").unwrap().2.fill(0);
    write_st(dir.path(), tensors);
    let mut spec = model(dir.path(), 256, Q8);
    let mut plain = spec.shared().new_session().unwrap();
    // Two equally likely IDs trigger the native veto before the request gate.
    for (vocab, allow) in [(2, 0), (1, 0), (1, 1), (1, 2), (1, 3)] {
        for e in [&mut spec, &mut plain] {
            e.reset();
            e.begin_request();
            e.draft_vocab = vocab;
            e.draft_conf = Some(0.9);
            e.prefill(&[3, 4, 5]).unwrap();
        }
        let mut offers = 0;
        let (extra, rows, ran_mtp) = spec
            .burst_gated(
                7,
                (&[], false),
                3,
                |_, _| panic!("unexpected tail"),
                |id, p, cap| {
                    assert_eq!((id, p, cap), (0, 1., 3));
                    offers += 1;
                    offers <= allow
                },
            )
            .unwrap();
        assert!(ran_mtp);
        assert_eq!(offers, if vocab == 2 { 0 } else { (allow + 1).min(3) });
        assert_eq!(extra, vec![0; allow]);
        for (&id, row) in [7, 0, 0, 0].iter().zip(&rows) {
            assert_eq!(bits(row), bits(&plain.decode(id).unwrap()));
        }
        assert_serial_and_next_draft(&mut spec, &mut plain);

        let (extra, rows, ran_mtp) = spec
            .burst_gated(
                2,
                (&[0, 0, 9], false),
                3,
                |_, _| panic!("copy launched tail"),
                |_, _, _| panic!("copy launched MTP"),
            )
            .unwrap();
        assert!(!ran_mtp);
        assert_eq!(extra, [0, 0]);
        for (&id, row) in [2, 0, 0].iter().zip(&rows) {
            assert_eq!(bits(row), bits(&plain.decode(id).unwrap()));
        }
        assert_serial_and_next_draft(&mut spec, &mut plain);
    }
}
