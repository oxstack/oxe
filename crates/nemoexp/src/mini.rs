//! Independently encode the same small matrices as a four-shard Mistral
//! checkpoint and a GGUF. Keep the real stage metadata for descriptor checks,
//! substituting small tensor dimensions only in the internal test plan.
use super::*;
use crate::descriptor::{self, Descriptor, Ffn, Mixer};
use serde_json::json;
use std::{collections::BTreeMap, fs};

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
fn write_gg(path: &Path, map: Map) {
    use gguf::Value::*;
    let metadata = descriptor::tests::header().metadata;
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
fn model(path: &Path, slots: usize, compact: bool) -> Engine {
    let (f, d) = weights::Files::open(path).unwrap();
    Engine::new(
        f.plan(&d, S, true, compact).unwrap(),
        S,
        32,
        slots,
        pool().unwrap(),
        false,
        || Some(u64::MAX),
    )
    .unwrap()
}
fn bits(row: &Row) -> Vec<u32> {
    row.iter().map(|x| x.to_bits()).collect()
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
            let mut plain = model(&gg, 464, false);
            let mut streamed = model(&gg, 116, false);
            let mut st = model(dir.path(), 116, false);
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
            assert_eq!(st.hint().len(), 116 * 4);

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
fn streaming_mtp_both_backends() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    for compact in [false, true] {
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
        let prompt = [1, 3, 4, 6];
        for id in prompt {
            plain.prefill(&[id]).unwrap();
        }
        spec.prefill(&prompt).unwrap();
        let (extra, rows) = spec.burst(0, &[], 3).unwrap();
        assert_eq!(extra, [0, 0, 0]);
        for row in rows {
            assert_eq!(bits(&row), bits(&plain.burst(0, &[], 0).unwrap().1[0]));
        }
        assert!(spec.bank == plain.bank);
        assert_eq!(plain.graph.stats.misses, 0);
        assert!(spec.graph.stats.misses > 0);
        assert_eq!(spec.graph.stats.accepted, 3);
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
    let mut source = model(dir.path(), 464, false);
    let reference = source.prefill(&[1, 2, 3, 4]).unwrap();
    let profile = source.profile();
    let mut restored = model(dir.path(), 464, false);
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
fn shared_sessions_isolate_sequences() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut a = model(dir.path(), 464, false);
    let mut b = a.shared().new_session().unwrap();
    assert!(Arc::ptr_eq(&a.graph.shared, &b.graph.shared));
    let mut reference = model(dir.path(), 464, false);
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
fn kv_reservations_and_growth() {
    let ctx = 131072;
    let fixed = weights::slots(0, weights::initial(ctx, false), 32 << 30);
    let lazy = weights::slots(0, weights::initial(ctx, true), 32 << 30);
    assert!((442..=443).contains(&(lazy - fixed)));
    assert_eq!(weights::initial(32, true), 32);
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let (f, d) = weights::Files::open(dir.path()).unwrap();
    let mut session = Engine::new(
        f.plan(&d, S, true, false).unwrap(),
        S,
        CHUNK + 1,
        116,
        pool().unwrap(),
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
        let mut e = model(path, 80, false);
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
    let mut e = model(dir.path(), 80, true);
    e.prefill(&[1, 2, 3]).unwrap();
    let shared = e.shared();
    let mut arena = shared.lock().unwrap();
    let cache = &mut arena.cache;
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
        if n > 0 {
            *cache = Cache::new(S, 80).unwrap();
            cache.preload(&jobs).unwrap();
        }
        let before = cache.profile();
        let h = shared
            .pool
            .install(|| e.graph.mtp(cache, &[0], &x, true))
            .unwrap();
        assert!(h[0].iter().all(|x| x.is_finite()));
        assert_eq!(cache.profile(), before);
        e.truncate(3);
    }
}

#[test]
fn scratch_reset_and_rejection() {
    let dir = tempfile::tempdir().unwrap();
    write_st(dir.path(), fixtures().0);
    let mut spec = model(dir.path(), 80, true);
    let mut plain = model(dir.path(), 80, true);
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
    let mut e = model(&gg, 80, false);
    let mut plain = model(&gg, 80, false);
    e.draft_vocab = 1;
    e.prefill(&[3, 4, 5]).unwrap();
    plain.prefill(&[3, 4, 5]).unwrap();
    let (extra, rows) = e.burst(0, &[], 3).unwrap();
    assert!(extra.is_empty());
    assert_eq!(e.counters(), (3, 0));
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
    let mut plan = files.plan(&desc, S, true, false).unwrap();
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
    // The 464-entry mini fixture uses one header and four digest pages.
    file.write_all_at(&[original[0] ^ 1], 5 * 4096).unwrap();
    let load = || crate::cache::load_hint(k, expert, S, Some(pack)).unwrap();
    assert!(matches!(load(),Image::Converted(v) if v==original));
    assert!(matches!(load(),Image::Slot(v) if v[..]==original));
    pack.build(&plan, S, &cache.readers).unwrap();
    for (b, (_, w)) in plan.blocks.iter().enumerate() {
        for id in 0..w.experts.len() {
            assert!(pack.span(b * S.experts + id).is_some())
        }
    }
    drop(cache);
    plan.fingerprint[0] ^= 1;
    assert!(PackCache::open(&path, &plan, S).is_err());
    plan.fingerprint[0] ^= 1;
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
    let mut plan = files.plan(&desc, S, true, false).unwrap();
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
        117 * 4096 + 14_848 * stride
    );
    let b = 40;
    let k = b * NANO.experts;
    let bytes = vec![73; stride as usize];
    pack.store(k, &bytes).unwrap();
    pack.store(k + 1, &bytes).unwrap();
    let mut cache = Cache::new(NANO, 1).unwrap();
    cache.sidecar = Some(Arc::new(pack));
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

fn fleet_parity(mode: mesh_fleet::Mode, compact: bool, quic: bool) {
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
        model(reference_dir.path(), 464, true)
    } else {
        model(&path, 464, false)
    };
    assert!(Node::load(&path, 32, 0, mode.clone(), false, S, compact).is_err());
    let node = |worker| Node::load(&path, 32, 32 << 30, mode.clone(), worker, S, compact).unwrap();
    let mut a = node(false);
    let mut b = node(true);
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
}
#[test]
fn layer_split_bitwise() {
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
    let mut reference = model(&path, 464, false);
    let node = |worker| Node::load(&path, 32, 32 << 30, mode.clone(), worker, S, false).unwrap();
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
}

fn reconnect(mode: mesh_fleet::Mode) {
    use mesh_fleet::Node;
    use oxe_mesh::nemo::Link;
    use std::os::unix::net::UnixStream;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("reconnect.gguf");
    write_gg(&path, fixtures().1);
    let node = |worker| Node::load(&path, 32, 32 << 30, mode.clone(), worker, S, false).unwrap();
    let mut a = node(false);
    let mut b = node(true);
    fs::File::create(path).unwrap();
    let (first, peer) = UnixStream::pair().unwrap();
    let (second, reconnected) = UnixStream::pair().unwrap();
    let worker = std::thread::spawn(move || {
        assert!(b.serve(Link::new(peer, [4; 32], true)).is_err());
        b.serve(Link::new(reconnected, [4; 32], true))
    });
    let mut fleet = a.connect(Link::new(first, [4; 32], false)).unwrap();
    let expected = fleet.prefill(&[1, 3, 2]).unwrap();
    fleet.verify(&[6]).unwrap();
    drop(fleet);
    let mut fleet = a.connect(Link::new(second, [4; 32], false)).unwrap();
    assert!(fleet.tokens().is_empty());
    assert_eq!(bits(&expected), bits(&fleet.prefill(&[1, 3, 2]).unwrap()));
    fleet.close().unwrap();
    worker.join().unwrap().unwrap();
}
