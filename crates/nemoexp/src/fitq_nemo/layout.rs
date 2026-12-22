use super::*;
use half::{bf16, f16};
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Kind {
    Vector,
    Conv,
    Matrix,
    Expert,
    Embedding,
}
pub(super) struct Spec {
    pub key: String,
    pub name: String,
    pub n: usize,
    pub k: usize,
    pub kind: Kind,
}

// The source numbers mixers and FFNs as separate stages. Dense FFNs live
// at stage + 1; the shortcut MoE is attached to its mixer instead.
pub(super) fn schema(s: Shape, block: Option<Block>, stage: usize, mtp: bool) -> Vec<Spec> {
    use Kind::*;
    let mut list = vec![];
    let prefix = if block.is_none() {
        String::new()
    } else if mtp {
        "mtp_layers.0.".into()
    } else {
        format!("layers.{stage}.")
    };
    let mut add = |key: &str, name: &str, n, k, kind| {
        let name = if name.starts_with("mtp_") {
            name.to_string()
        } else if block.is_some_and(|b| b.ffn == Ffn::Dense) && name.starts_with("ffn") {
            format!("layers.{}.{name}", stage + 1)
        } else {
            format!("{prefix}{name}")
        };
        list.push(Spec {
            key: key.to_string(),
            name,
            n,
            k,
            kind,
        });
    };
    let d = s.d;
    let Some(b) = block else {
        add("embedding", "tok_embeddings.weight", s.vocab, d, Embedding);
        add("head", "output.weight", s.vocab, d, Matrix);
        add("output_norm", "norm.weight", 1, d, Vector);
        add(
            "head_read",
            "wide_residual_readout.read_logit",
            1,
            3,
            Vector,
        );
        return list;
    };
    if mtp {
        add("eh", "mtp_linear.weight", d, 2 * d, Matrix);
        for (key, name) in [
            ("enorm", "mtp_norm_e.weight"),
            ("hnorm", "mtp_norm_h.weight"),
            ("final", "mtp_norm.weight"),
        ] {
            add(key, name, 1, d, Vector)
        }
    } else {
        for (key, name) in [("attn", "attention"), ("ffn", "ffn")] {
            if key == "ffn" && b.ffn == Ffn::None {
                continue;
            }
            for (suffix, src) in [
                ("read", "reader.read_logit"),
                ("write", "writer.write_logit"),
                ("mix", "writer.discount.retention_logit"),
            ] {
                add(
                    &format!("{key}_{suffix}"),
                    &format!("{name}_connection.{src}"),
                    1,
                    3,
                    Vector,
                );
            }
        }
    }
    add("attn_norm", "attention_norm.weight", 1, d, Vector);
    match b.mixer {
        Mixer::Gdp => {
            let h = s.heads;
            let k = h * s.dk;
            let v = h * s.dv;
            for (key, name, n, c) in [
                ("q", "wq", k, d),
                ("k", "wk", 3 * k, d),
                ("v", "wv", 3 * v, d),
                ("o", "wo", d, v),
                ("gate", "wo_gate", v, d),
                ("alpha", "w_decay", h, d),
                ("beta", "w_beta", 3 * h, d),
            ] {
                add(key, &format!("attention.{name}.weight"), n, c, Matrix)
            }
            for (key, name, c) in [
                ("ssm_a", "decay.A_log", h),
                ("ssm_dt.bias", "decay.dt_bias", h),
                ("ssm_norm", "o_norm.weight", v),
            ] {
                add(key, &format!("attention.{name}"), 1, c, Vector)
            }
            for (key, n) in [("q", k), ("k", 3 * k), ("v", 3 * v)] {
                add(key, &format!("attention.{key}_conv1d.weight"), n, 4, Conv)
            }
        }
        Mixer::Dsa => {
            for (key, name, n, k) in [
                ("q", "wq", s.att * s.q, d),
                ("k", "wk", s.att, d),
                ("v", "wv", s.att, d),
                ("o", "wo", d, s.att * s.q),
                ("ip", "indexer.weights_proj", s.ih, d),
                ("iq", "indexer.wq_b", s.ih * s.idx, d),
                ("ik", "indexer.wk", s.idx, d),
            ] {
                add(key, &format!("attention.{name}.weight"), n, k, Matrix)
            }
            for (key, name, k) in [("ik_norm", "k_norm", s.idx), ("iq_norm", "q_input_norm", d)] {
                add(
                    key,
                    &format!("attention.indexer.{name}.weight"),
                    1,
                    k,
                    Vector,
                );
                add(
                    &format!("{key}_bias"),
                    &format!("attention.indexer.{name}.bias"),
                    1,
                    k,
                    Vector,
                );
            }
        }
    }
    if b.ffn != Ffn::None {
        add("ffn_norm", "ffn_norm.weight", 1, d, Vector)
    }
    match b.ffn {
        Ffn::Dense => {
            add("up", "ffn.ffn.w1.weight", s.dense, d, Matrix);
            add("down", "ffn.ffn.w2.weight", d, s.dense, Matrix)
        }
        Ffn::Moe => {
            if !mtp {
                add("moe_read", "shortcut_moe_reader.read_logit", 1, 3, Vector)
            }
            for (key, name, k) in [
                ("pre", "shortcut_moe_pre_norm.weight", d),
                ("bias", "router_biases", s.experts),
                ("routed", "routed_expert_norm.weight", s.latent),
            ] {
                add(key, name, 1, k, Vector)
            }
            for (key, name, n, k) in [
                ("router", "gate", s.experts, d),
                ("ld", "routed_expert_down_proj", s.latent, d),
                ("lu", "routed_expert_up_proj", d, s.latent),
                ("up", "shared_experts.w1", s.hidden, d),
                ("down", "shared_experts.w2", d, s.hidden),
            ] {
                add(key, &format!("{name}.weight"), n, k, Matrix)
            }
            for i in 0..s.experts {
                add(
                    "w1",
                    &format!("experts.{i}.w1.weight"),
                    s.hidden,
                    s.latent,
                    Expert,
                );
                add(
                    "w2",
                    &format!("experts.{i}.w2.weight"),
                    s.latent,
                    s.hidden,
                    Expert,
                );
            }
        }
        Ffn::None => {}
    }
    list
}

pub(super) fn rank_major(row: &mut Row, h: usize) {
    let stride = row.len() / (3 * h);
    let src = row.clone();
    for (i, dst) in row.chunks_exact_mut(stride).enumerate() {
        let j = (i % h) * 3 + i / h;
        dst.copy_from_slice(&src[j * stride..][..stride]);
    }
}
fn widen(dtype: &str, data: &[u8], out: &mut Row) -> Result<()> {
    out.clear();
    match dtype {
        "F32" => out.extend(
            data.as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b)),
        ),
        "F16" => out.extend(
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16::from_le_bytes(b).to_f32()),
        ),
        "BF16" => out.extend(
            data.as_chunks::<2>()
                .0
                .iter()
                .map(|&b| bf16::from_le_bytes(b).to_f32()),
        ),
        _ => return Err(invalid()),
    }
    Ok(())
}
fn exact(dtype: &str, data: &[u8]) -> Result<Row> {
    let mut row = vec![];
    widen(dtype, data, &mut row)?;
    finite(row)
}
#[derive(Default)]
pub(super) struct Layer {
    pub w: Weights,
    pub m: HashMap<String, usize>,
    pub controls: HashMap<String, String>,
    pub first: usize,
    pub embedding: String,
    pub gdp: Gdp,
    pub kv: Kv,
}
impl Layer {
    pub fn load(store: &mut Store, s: Shape, specs: Vec<Spec>) -> Result<Self> {
        let mut l = Self {
            kv: Kv::new(crate::KvMode::Tq4),
            ..Self::default()
        };
        let names = &store.root()["meta"]["names"];
        let emb = names["embedding"].as_str().ok_or_else(invalid)?.to_string();
        let head = names["head"].as_str().ok_or_else(invalid)?.to_string();
        let layers = names["layers"]
            .as_str()
            .ok_or_else(invalid)?
            .trim_end_matches('.')
            .to_owned();
        let experts = names["experts"].as_str().ok_or_else(invalid)?.to_owned();
        if layers.is_empty() {
            return Err(invalid());
        }
        let prefix = emb
            .strip_suffix("embed_tokens.weight")
            .or_else(|| emb.strip_suffix("tok_embeddings.weight"))
            .unwrap_or("");
        let mut start = None;
        for Spec {
            key,
            name,
            n,
            k,
            kind,
        } in specs
        {
            let name = if kind == Kind::Expert {
                name.replacen(".experts.", &format!(".{experts}."), 1)
            } else {
                name
            };
            let name = match key.as_str() {
                "embedding" => emb.clone(),
                "head" => head.clone(),
                _ => match name.strip_prefix("layers.") {
                    Some(rest) => format!("{layers}.{rest}"),
                    None => format!("{prefix}{name}"),
                },
            };
            let r = &store.root()["tensors"][&name];
            let dims = if kind == Kind::Vector {
                vec![k]
            } else {
                vec![n, k]
            };
            if r["shape"] != serde_json::json!(dims) {
                return Err(Error::new(
                    ErrorKind::InvalidData,
                    format!("missing or wrong FITQ shape: {name}"),
                ));
            }
            match kind {
                Kind::Embedding => {
                    match r["kind"].as_str() {
                        Some("exact")
                            if matches!(r["dtype"].as_str(), Some("F32" | "F16" | "BF16")) =>
                        {
                            store.part(&name, "data")?;
                        }
                        Some("packedrow") if k.is_multiple_of(256) => {
                            store.part(&name, "streams")?;
                        }
                        Some("int8row") => {
                            store.part(&name, "scale")?;
                        }
                        Some("plain8") if r["rot_in"] == 1 && r["rot_out"] == 1 => {
                            store.part(&name, "s_row")?;
                        }
                        _ => return Err(invalid()),
                    }
                    l.embedding = name;
                }
                Kind::Expert => {
                    let id = store.bind(name, true)?;
                    l.first = *start.get_or_insert(id);
                }
                Kind::Matrix if r["kind"] != "exact" => {
                    l.m.insert(key, store.bind(name, false)?);
                }
                Kind::Matrix => {
                    if !matches!(key.as_str(), "alpha" | "beta" | "ip" | "router")
                        || !matches!(r["dtype"].as_str(), Some("F32" | "F16" | "BF16"))
                    {
                        return Err(invalid());
                    }
                    store.part(&name, "data")?;
                    l.controls.insert(key, name);
                }
                Kind::Vector | Kind::Conv => {
                    if r["kind"] != "exact" {
                        return Err(invalid());
                    }
                    let mut x = exact(
                        r["dtype"].as_str().ok_or_else(invalid)?,
                        store.part(&name, "data")?,
                    )?;
                    if kind == Kind::Conv {
                        if key != "q" {
                            rank_major(&mut x, s.heads)
                        }
                        l.w.v.entry("ssm_conv1d".into()).or_default().extend(x);
                    } else {
                        for a in &mut x {
                            if key.ends_with("_read") {
                                *a = 1. / (1. + (-*a).exp())
                            } else if key.ends_with("_write") {
                                *a = 2. / (1. + (-*a).exp())
                            } else if key.ends_with("_mix") {
                                *a = 1. - 0.1 / (1. + a.exp())
                            } else if key == "ssm_a" {
                                *a = -a.exp()
                            }
                        }
                        l.w.v.insert(key, finite(x)?);
                    }
                }
            }
        }
        Ok(l)
    }
    // These exact controls have no FITQ code. Keep their original mapping,
    // including the router, and widen only the current row during the dot.
    pub fn control(&self, store: &Store, key: &str, x: &Batch) -> Result<Batch> {
        let name = self.controls.get(key).ok_or_else(invalid)?;
        let r = &store.root()["tensors"][name];
        let data = store.part(name, "data")?;
        let n = r["shape"][0].as_u64().ok_or_else(invalid)? as usize;
        let dtype = r["dtype"].as_str().ok_or_else(invalid)?;
        let mut out: Batch = x.iter().map(|_| Vec::with_capacity(n)).collect();
        let mut w = vec![];
        for bytes in data.chunks_exact(data.len() / n) {
            widen(dtype, bytes, &mut w)?;
            for (dst, src) in out.iter_mut().zip(x) {
                let dot = w.iter().zip(src).map(|(a, b)| a * b).sum::<f32>();
                if !dot.is_finite() {
                    return Err(invalid());
                }
                dst.push(dot);
            }
        }
        Ok(out)
    }
    pub fn embed(&self, store: &Store, s: Shape, token: u32) -> Result<Row> {
        let id = token as usize;
        if id >= s.vocab {
            return Err(invalid());
        }
        let name = &self.embedding;
        let r = &store.root()["tensors"][name];
        if r["kind"] == "exact" {
            let data = store.part(name, "data")?;
            let stride = data.len() / s.vocab;
            return exact(
                r["dtype"].as_str().ok_or_else(invalid)?,
                &data[id * stride..][..stride],
            );
        }
        let scales = store.part(
            name,
            if r["kind"] == "int8row" || r["kind"] == "packedrow" {
                "scale"
            } else {
                "s_row"
            },
        )?;
        let scale = if scales.len() == s.vocab * 2 {
            f16::from_le_bytes(scales.as_chunks::<2>().0[id]).to_f32()
        } else {
            f32::from_le_bytes(scales.as_chunks::<4>().0[id])
        };
        if r["kind"] == "packedrow" {
            let data = store.part(name, "streams")?;
            let stride = data.len() / s.vocab;
            let code = r["code"].as_str().ok_or_else(invalid)?.parse()?;
            let unit = r["unit"].as_f64().ok_or_else(invalid)? as f32;
            return packed_row(&data[id * stride..][..stride], code, unit, scale);
        }
        finite(
            store.part(name, "u8")?[id * s.d..][..s.d]
                .iter()
                .map(|&x| (x as f32 - 128.) * scale)
                .collect(),
        )
    }
}

// A 3072-wide frozen lookup row consists of twelve independent tile rings.
// Apply each 16x16 tile to the sixteen basis vectors in one native call;
// zero activation lanes ignore the seven padding tiles. No scalar trellis
// decoder or full-table expansion is needed.
fn packed_row(data: &[u8], code: fitq::code::CodeId, unit: f32, scale: f32) -> Result<Row> {
    use fitq::{
        activation::Activation128,
        cpu::{Backend, Projection},
        descriptor::{MatrixPlan, TileOrder},
    };
    let plan = MatrixPlan {
        n: 16,
        k: 128,
        code,
        order: TileOrder::OutputMajor,
        unit,
    };
    let mut panel = vec![0; plan.bytes()?];
    let basis: [_; 16] = std::array::from_fn(|i| {
        let mut q = [0; 128];
        q[i] = 1;
        Activation128 {
            q,
            sum: 1,
            scale: 1.,
        }
    });
    let mut row = Vec::new();
    for tile in data.chunks_exact(code.spec().tile_bytes) {
        panel[..tile.len()].copy_from_slice(tile);
        let mut columns = [0.; 256];
        Projection {
            plan,
            weights: &panel,
            scales: &[scale; 16],
            out_signs: None,
        }
        .project(&basis, &mut columns, Backend::Auto)?;
        for i in 0..16 {
            row.extend(columns[i..].iter().step_by(16).copied())
        }
    }
    finite(row)
}
