//! Test kit (feature `testkit`, and the crate's own tests): the tiny synthetic qwen35moe (and
//! dense qwen35) GGUF writer, so server-side tests can drive a real `OxeEngine` (recurrent + KV
//! + MTP state) model-free. Not part of the production build.

use gguf::{GgmlType, TensorInfo};
use kernels_sys::QType;

pub fn rng_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

pub fn fix_scales(q: QType, v: &mut [u8]) {
    let one = [0x00u8, 0x20]; // f16 0.0078125
    for blk in v.chunks_mut(q.block_bytes()) {
        match q {
            QType::Q4K | QType::Q5K => {
                blk[0..2].copy_from_slice(&one);
                blk[2..4].copy_from_slice(&one);
            }
            QType::Q3K => blk[108..110].copy_from_slice(&one),
            QType::Q6K => blk[208..210].copy_from_slice(&one),
            QType::Q2K => {
                blk[80..82].copy_from_slice(&one);
                blk[82..84].copy_from_slice(&one);
            }
            _ => blk[0..2].copy_from_slice(&one),
        }
    }
}

pub struct GgufWriter {
    pub kv: Vec<u8>,
    pub n_kv: u64,
    pub tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
}

impl GgufWriter {
    pub fn key(&mut self, k: &str, vtype: u32) {
        self.kv.extend((k.len() as u64).to_le_bytes());
        self.kv.extend(k.as_bytes());
        self.kv.extend(vtype.to_le_bytes());
        self.n_kv += 1;
    }
    pub fn u32(&mut self, k: &str, v: u32) {
        self.key(k, 4);
        self.kv.extend(v.to_le_bytes());
    }
    pub fn f32(&mut self, k: &str, v: f32) {
        self.key(k, 6);
        self.kv.extend(v.to_le_bytes());
    }
    pub fn bool(&mut self, k: &str, v: bool) {
        self.key(k, 7);
        self.kv.push(v as u8);
    }
    pub fn arr_i32(&mut self, k: &str, v: &[i32]) {
        self.key(k, 9);
        self.kv.extend(5u32.to_le_bytes());
        self.kv.extend((v.len() as u64).to_le_bytes());
        v.iter().for_each(|x| self.kv.extend(x.to_le_bytes()));
    }
    pub fn str(&mut self, k: &str, v: &str) {
        self.key(k, 8);
        self.kv.extend((v.len() as u64).to_le_bytes());
        self.kv.extend(v.as_bytes());
    }
    pub fn tensor(&mut self, name: &str, shape: &[u64], ty: GgmlType, seed: u64) {
        let t = TensorInfo {
            name: name.into(),
            shape: shape.to_vec(),
            ty,
            offset: 0,
        };
        let n = t.bytes() as usize;
        let data = if ty == GgmlType(30) {
            // BF16: small finite values
            (0..n / 2)
                .flat_map(|i| {
                    ((((((i * 7 + seed as usize) % 19) as f32) * 0.01 - 0.09).to_bits() >> 16)
                        as u16)
                        .to_le_bytes()
                })
                .collect()
        } else {
            match crate::desc::qtype(ty) {
                Some(q) => {
                    let mut v = rng_bytes(n, seed);
                    fix_scales(q, &mut v);
                    v
                }
                None => (0..n / 4)
                    .flat_map(|i| {
                        (((i * 7 + seed as usize) % 19) as f32 * 0.01 - 0.09).to_le_bytes()
                    })
                    .collect(),
            }
        };
        self.tensors.push((name.into(), shape.to_vec(), ty, data));
    }
    pub fn write(&self, path: &std::path::Path) {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((self.tensors.len() as u64).to_le_bytes());
        b.extend(self.n_kv.to_le_bytes());
        b.extend(&self.kv);
        let mut off = 0u64;
        let mut offs = Vec::new();
        for (name, shape, ty, data) in &self.tensors {
            b.extend((name.len() as u64).to_le_bytes());
            b.extend(name.as_bytes());
            b.extend((shape.len() as u32).to_le_bytes());
            shape.iter().for_each(|d| b.extend(d.to_le_bytes()));
            b.extend(ty.0.to_le_bytes());
            b.extend(off.to_le_bytes());
            offs.push(off);
            off = (off + data.len() as u64).div_ceil(32) * 32;
        }
        b.resize(b.len().div_ceil(32) * 32, 0);
        let base = b.len();
        for ((_, _, _, data), o) in self.tensors.iter().zip(offs) {
            b.resize(base + o as usize, 0);
            b.extend(data);
        }
        std::fs::write(path, b).unwrap();
    }
}

/// A 4-layer qwen35moe with tiny dims (3 delta-net + 1 attention, 8 experts top-2,
/// Q3_K / Q4_K / Q5_K experts, Q6_K and Q8_0 shared experts, Q6_K head, F32 beta/alpha).
pub fn mini_model(path: &std::path::Path) {
    mini_model_ext(path, false)
}

/// The mini model (GQA: 4 query heads over 2 KV heads), optionally with an MTP block `blk.4` (attention + MoE with Q8_0 experts
/// like Ornith's head, BF16 router like Qwen3.6's, nextn eh_proj/enorm/hnorm/shared_head_norm).
pub fn mini_model_ext(path: &std::path::Path, mtp: bool) {
    mini_model_ctx(path, mtp, 4096)
}

/// [`mini_model_ext`] with GGUF `context_length` = `ctx_len` (LONG-CTX tests: 262144 like Ornith / Qwen3.6).
pub fn mini_model_ctx(path: &std::path::Path, mtp: bool, ctx_len: u32) {
    mini_model_full(path, mtp, ctx_len, 2, 64)
}

/// The mini model with a vocabulary of `vocab` tokens (server tests that drive the chat routes with
/// a real tokenizer of that size; the weights stay random filler).
pub fn mini_model_vocab(path: &std::path::Path, mtp: bool, vocab: u64) {
    mini_model_full(path, mtp, 4096, 2, vocab)
}

/// The mini model with `expert_used_count` = `used` (8 experts; 8 = every expert routed,
/// OXE-TOPK-EQ-N; above 8 = a malformed GGUF the loader must refuse).
pub fn mini_model_used(path: &std::path::Path, used: u32) {
    mini_model_full(path, false, 4096, used, 64)
}

fn mini_model_full(path: &std::path::Path, mtp: bool, ctx_len: u32, used: u32, vocab: u64) {
    mini_writer(mtp, ctx_len, used, vocab).write(path);
}

pub(crate) fn mini_writer(mtp: bool, ctx_len: u32, used: u32, vocab: u64) -> GgufWriter {
    let mut w = GgufWriter {
        kv: vec![],
        n_kv: 0,
        tensors: vec![],
    };
    let a = "qwen35moe";
    w.str("general.architecture", a);
    w.u32("general.alignment", 32);
    for (k, v) in [
        ("block_count", if mtp { 5 } else { 4 }),
        ("nextn_predict_layers", mtp as u32),
        ("full_attention_interval", 4),
        ("embedding_length", 256),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
        ("expert_count", 8),
        ("expert_used_count", used),
        ("expert_feed_forward_length", 256),
        ("expert_shared_feed_forward_length", 256),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 1),
        ("ssm.time_step_rank", 2),
        ("ssm.inner_size", 256),
    ] {
        w.u32(&format!("{a}.{k}"), v);
    }
    w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
    w.u32(&format!("{a}.rope.dimension_count"), 64);
    w.u32(&format!("{a}.context_length"), ctx_len);
    w.f32(&format!("{a}.rope.freq_base"), 1e7);
    w.arr_i32(&format!("{a}.rope.dimension_sections"), &[11, 11, 10, 0]);
    let (e, f32_, q3, q4, q6) = (
        256u64,
        GgmlType::F32,
        GgmlType::Q3_K,
        GgmlType::Q4_K,
        GgmlType::Q6_K,
    );
    w.tensor("token_embd.weight", &[e, vocab], q4, 1);
    w.tensor("output_norm.weight", &[e], f32_, 2);
    w.tensor("output.weight", &[e, vocab], q6, 3);
    for il in 0..4u64 {
        let p = |s: &str| format!("blk.{il}.{s}");
        let s = 100 * (il + 1);
        mini_backbone_layer(&mut w, il);
        let xt = [q3, q4, GgmlType::Q5_K, q4][il as usize];
        w.tensor(&p("ffn_gate_inp.weight"), &[e, 8], f32_, s + 11);
        w.tensor(&p("ffn_gate_inp_shexp.weight"), &[e], f32_, s + 12);
        w.tensor(&p("ffn_gate_exps.weight"), &[e, 256, 8], xt, s + 13);
        w.tensor(&p("ffn_up_exps.weight"), &[e, 256, 8], xt, s + 14);
        w.tensor(&p("ffn_down_exps.weight"), &[256, e, 8], xt, s + 15);
        let st = if il == 1 { GgmlType::Q8_0 } else { q6 };
        w.tensor(&p("ffn_gate_shexp.weight"), &[e, 256], st, s + 16);
        w.tensor(&p("ffn_up_shexp.weight"), &[e, 256], st, s + 17);
        w.tensor(&p("ffn_down_shexp.weight"), &[256, e], q6, s + 18);
    }
    if mtp {
        let p = |s: &str| format!("blk.4.{s}");
        let (q8, bf) = (GgmlType::Q8_0, GgmlType(30));
        w.tensor(&p("attn_norm.weight"), &[e], f32_, 901);
        w.tensor(&p("post_attention_norm.weight"), &[e], f32_, 902);
        w.tensor(&p("attn_q.weight"), &[e, 512], q8, 903);
        w.tensor(&p("attn_k.weight"), &[e, 128], q8, 904);
        w.tensor(&p("attn_v.weight"), &[e, 128], q8, 905);
        w.tensor(&p("attn_q_norm.weight"), &[128], f32_, 906);
        w.tensor(&p("attn_k_norm.weight"), &[128], f32_, 907);
        w.tensor(&p("attn_output.weight"), &[256, e], q8, 908);
        w.tensor(&p("ffn_gate_inp.weight"), &[e, 8], bf, 911);
        w.tensor(&p("ffn_gate_inp_shexp.weight"), &[e], bf, 912);
        w.tensor(&p("ffn_gate_exps.weight"), &[e, 256, 8], q8, 913);
        w.tensor(&p("ffn_up_exps.weight"), &[e, 256, 8], q8, 914);
        w.tensor(&p("ffn_down_exps.weight"), &[256, e, 8], q8, 915);
        w.tensor(&p("ffn_gate_shexp.weight"), &[e, 256], q8, 916);
        w.tensor(&p("ffn_up_shexp.weight"), &[e, 256], q8, 917);
        w.tensor(&p("ffn_down_shexp.weight"), &[256, e], q8, 918);
        w.tensor(&p("nextn.eh_proj.weight"), &[2 * e, e], q8, 919);
        w.tensor(&p("nextn.enorm.weight"), &[e], f32_, 920);
        w.tensor(&p("nextn.hnorm.weight"), &[e], f32_, 921);
        w.tensor(&p("nextn.shared_head_norm.weight"), &[e], f32_, 922);
    }
    w
}

/// Norms and mixer of layer `il` of the mini models (embedding 256): layer 3 full attention
/// (4 query heads over 2 KV heads, head_dim 128, q + gate), the others gated delta-net (1 key
/// head, 2 value heads of 128, conv kernel 4). Tensor seeds `100 * (il + 1) + 0..=10`.
fn mini_backbone_layer(w: &mut GgufWriter, il: u64) {
    let (e, f32_, q4) = (256u64, GgmlType::F32, GgmlType::Q4_K);
    let p = |s: &str| format!("blk.{il}.{s}");
    let s = 100 * (il + 1);
    w.tensor(&p("attn_norm.weight"), &[e], f32_, s);
    w.tensor(&p("post_attention_norm.weight"), &[e], f32_, s + 1);
    if il == 3 {
        w.tensor(&p("attn_q.weight"), &[e, 1024], q4, s + 2);
        w.tensor(&p("attn_k.weight"), &[e, 256], q4, s + 3);
        w.tensor(&p("attn_v.weight"), &[e, 256], q4, s + 4);
        w.tensor(&p("attn_q_norm.weight"), &[128], f32_, s + 5);
        w.tensor(&p("attn_k_norm.weight"), &[128], f32_, s + 6);
        w.tensor(&p("attn_output.weight"), &[512, e], q4, s + 7);
    } else {
        w.tensor(&p("attn_qkv.weight"), &[e, 512], q4, s + 2);
        w.tensor(&p("attn_gate.weight"), &[e, 256], q4, s + 3);
        w.tensor(&p("ssm_beta.weight"), &[e, 2], f32_, s + 4);
        w.tensor(&p("ssm_alpha.weight"), &[e, 2], f32_, s + 5);
        w.tensor(&p("ssm_conv1d.weight"), &[4, 512], f32_, s + 6);
        w.tensor(&p("ssm_a"), &[2], f32_, s + 7);
        w.tensor(&p("ssm_dt.bias"), &[2], f32_, s + 8);
        w.tensor(&p("ssm_norm.weight"), &[128], f32_, s + 9);
        w.tensor(&p("ssm_out.weight"), &[256, e], q4, s + 10);
    }
}

/// Dense FFN width of [`mini_dense_model`]: two 256-row blocks (so a 3-thread plan has a thread
/// without gate/up rows).
pub const MINI_DENSE_FF: u64 = 512;

/// A 4-layer dense `qwen35` (the architecture of the Qwen3.5 small models) with the mini model's
/// backbone (3 delta-net + 1 attention layer, GQA 4/2) and a dense SwiGLU FFN of width
/// [`MINI_DENSE_FF`] per layer: gate/up Q4_K, Q5_K, Q8_0, Q4_K and down Q6_K, Q4_K, Q8_0, Q6_K
/// by layer (the mixed quants of a Q4_K_M file, and an all-Q8_0 layer). No `output.weight`: the
/// head is tied to the Q6_K token embedding, as in the real small models. No MTP block.
pub fn mini_dense_model(path: &std::path::Path) {
    mini_dense_model_vocab(path, 64)
}

/// [`mini_dense_model`] with a vocabulary of `vocab` tokens (a multiple of 8).
pub fn mini_dense_model_vocab(path: &std::path::Path, vocab: u64) {
    let mut w = GgufWriter {
        kv: vec![],
        n_kv: 0,
        tensors: vec![],
    };
    let a = "qwen35";
    w.str("general.architecture", a);
    w.u32("general.alignment", 32);
    for (k, v) in [
        ("block_count", 4),
        ("full_attention_interval", 4),
        ("embedding_length", 256),
        ("feed_forward_length", MINI_DENSE_FF as u32),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 1),
        ("ssm.time_step_rank", 2),
        ("ssm.inner_size", 256),
        ("rope.dimension_count", 64),
        ("context_length", 4096),
    ] {
        w.u32(&format!("{a}.{k}"), v);
    }
    w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
    w.f32(&format!("{a}.rope.freq_base"), 1e7);
    w.arr_i32(&format!("{a}.rope.dimension_sections"), &[11, 11, 10, 0]);
    let (e, ff) = (256u64, MINI_DENSE_FF);
    w.tensor("token_embd.weight", &[e, vocab], GgmlType::Q6_K, 1);
    w.tensor("output_norm.weight", &[e], GgmlType::F32, 2);
    let (q4, q5, q6, q8) = (
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q8_0,
    );
    for il in 0..4u64 {
        let p = |s: &str| format!("blk.{il}.{s}");
        let s = 100 * (il + 1);
        mini_backbone_layer(&mut w, il);
        let (gu, dn) = [(q4, q6), (q5, q4), (q8, q8), (q4, q6)][il as usize];
        w.tensor(&p("ffn_gate.weight"), &[e, ff], gu, s + 11);
        w.tensor(&p("ffn_up.weight"), &[e, ff], gu, s + 12);
        w.tensor(&p("ffn_down.weight"), &[ff, e], dn, s + 13);
    }
    w.write(path);
}

/// A 3-layer synthetic `minicpm5_moe` GGUF mirroring MiniCPM5-15B-A2.5B's exact structure:
/// - All layers are full GQA attention (4 Q heads, 2 KV heads, head_dim 128, full NeoX RoPE 128)
///   with separate `attn_gate.weight` and NO QK-norm.
/// - Layer 0 (`leading_dense_block_count = 1`) has a dense SwiGLU FFN of width 512.
/// - Layers 1..=2 are sparse MoE blocks: 8 experts, top-2, 1 un-gated shared expert (width 256),
///   `expert_gating_func = 2` (sigmoid), `exp_probs_b.bias`, `expert_weights_norm = true`,
///   `expert_weights_scale = 3.66`.
/// - Separate `token_embd.weight` (Q4_K) and `output.weight` (Q6_K), `ffn_norm.weight` per layer.
pub fn mini_minicpm5_model(path: &std::path::Path) {
    mini_minicpm5_model_vocab(path, 64)
}

/// [`mini_minicpm5_model`] with a vocabulary of `vocab` tokens (a multiple of 8).
pub fn mini_minicpm5_model_vocab(path: &std::path::Path, vocab: u64) {
    mini_minicpm5_context(path, vocab, 4096)
}

pub fn mini_minicpm5_context(path: &std::path::Path, vocab: u64, ctx: u32) {
    let mut w = GgufWriter {
        kv: vec![],
        n_kv: 0,
        tensors: vec![],
    };
    let a = "minicpm5_moe";
    w.str("general.architecture", a);
    w.u32("general.alignment", 32);
    for (k, v) in [
        ("block_count", 3),
        ("leading_dense_block_count", 1),
        ("embedding_length", 256),
        ("feed_forward_length", MINI_DENSE_FF as u32),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
        ("rope.dimension_count", 128),
        ("context_length", ctx),
        ("expert_count", 8),
        ("expert_used_count", 2),
        ("expert_shared_count", 1),
        ("expert_feed_forward_length", 256),
        ("expert_gating_func", 2),
    ] {
        w.u32(&format!("{a}.{k}"), v);
    }
    w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
    w.f32(&format!("{a}.rope.freq_base"), 5_000_000.0);
    w.bool(&format!("{a}.expert_weights_norm"), true);
    w.f32(&format!("{a}.expert_weights_scale"), 3.66);

    let (e, aw, kvw) = (256u64, 4 * 128u64, 2 * 128u64);
    let (q4, q6, f32_) = (GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::F32);
    w.tensor("token_embd.weight", &[e, vocab], q4, 1);
    w.tensor("output_norm.weight", &[e], f32_, 2);
    w.tensor("output.weight", &[e, vocab], q6, 3);

    for il in 0..3u64 {
        let p = |s: &str| format!("blk.{il}.{s}");
        let s = 200 * (il + 1);
        w.tensor(&p("attn_norm.weight"), &[e], f32_, s);
        w.tensor(&p("attn_q.weight"), &[e, aw], q4, s + 1);
        w.tensor(&p("attn_gate.weight"), &[e, aw], q4, s + 2);
        w.tensor(&p("attn_k.weight"), &[e, kvw], q4, s + 3);
        w.tensor(&p("attn_v.weight"), &[e, kvw], q6, s + 4);
        w.tensor(&p("attn_output.weight"), &[aw, e], q4, s + 5);
        w.tensor(&p("ffn_norm.weight"), &[e], f32_, s + 6);
        if il == 0 {
            w.tensor(&p("ffn_gate.weight"), &[e, MINI_DENSE_FF], q4, s + 7);
            w.tensor(&p("ffn_up.weight"), &[e, MINI_DENSE_FF], q4, s + 8);
            w.tensor(&p("ffn_down.weight"), &[MINI_DENSE_FF, e], q6, s + 9);
        } else {
            w.tensor(&p("ffn_gate_inp.weight"), &[e, 8], f32_, s + 10);
            w.tensor(&p("exp_probs_b.bias"), &[8], f32_, s + 11);
            w.tensor(&p("ffn_gate_exps.weight"), &[e, 256, 8], q4, s + 12);
            w.tensor(&p("ffn_up_exps.weight"), &[e, 256, 8], q4, s + 13);
            w.tensor(&p("ffn_down_exps.weight"), &[256, e, 8], q6, s + 14);
            w.tensor(&p("ffn_gate_shexp.weight"), &[e, 256], q4, s + 15);
            w.tensor(&p("ffn_up_shexp.weight"), &[e, 256], q4, s + 16);
            w.tensor(&p("ffn_down_shexp.weight"), &[256, e], q6, s + 17);
        }
    }
    w.write(path);
}

/// Synthetic `general.architecture = "dflash"` (DSpark) draft GGUF paired with [`mini_minicpm5_model`]
/// (2 layers, `n_embd=256`, `block_size=7`, `target_layers=[1, 3]`, `markov_rank=32`, `vocab=64`,
/// confidence head included).
pub fn mini_dspark_model(path: &std::path::Path) {
    mini_dspark_context(path, 4096)
}

pub fn mini_dspark_context(path: &std::path::Path, ctx: u32) {
    let mut w = GgufWriter {
        kv: vec![],
        n_kv: 0,
        tensors: vec![],
    };
    let n_layer = 2u64;
    let e = 256u64;
    let ff = 512u64;
    let nh = 4u64;
    let nkvh = 2u64;
    let hd = 64u64;
    let rank = 32u64;
    let vocab = 64u64;
    let taps = [1i32, 3i32];

    w.str("general.architecture", "dflash");
    w.u32("general.alignment", 32);
    w.u32("dflash.block_count", n_layer as u32);
    w.u32("dflash.context_length", ctx);
    w.u32("dflash.embedding_length", e as u32);
    w.u32("dflash.feed_forward_length", ff as u32);
    w.u32("dflash.attention.head_count", nh as u32);
    w.u32("dflash.attention.head_count_kv", nkvh as u32);
    w.u32("dflash.attention.key_length", hd as u32);
    w.f32("dflash.rope.freq_base", 5_000_000.0);
    w.f32("dflash.attention.layer_norm_rms_epsilon", 1e-6);
    w.u32("dflash.block_size", 7);
    w.arr_i32("dflash.target_layers", &taps);
    w.bool("dflash.sample_from_anchor", true);
    w.bool("dflash.has_confidence_head", true);
    w.u32("tokenizer.ggml.mask_token_id", 5);

    let bf16 = GgmlType(30);
    let f32_ = GgmlType::F32;
    w.tensor("fc.weight", &[taps.len() as u64 * e, e], bf16, 10);
    w.tensor("enc.output_norm.weight", &[e], f32_, 11);
    let q_dim = nh * hd;
    let kv_dim = nkvh * hd;
    for l in 0..n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        let s = 100 * (l + 1);
        w.tensor(&p("attn_norm.weight"), &[e], f32_, s);
        w.tensor(&p("ffn_norm.weight"), &[e], f32_, s + 1);
        w.tensor(&p("attn_q_norm.weight"), &[hd], f32_, s + 2);
        w.tensor(&p("attn_k_norm.weight"), &[hd], f32_, s + 3);
        w.tensor(&p("attn_q.weight"), &[e, q_dim], bf16, s + 4);
        w.tensor(&p("attn_k.weight"), &[e, kv_dim], bf16, s + 5);
        w.tensor(&p("attn_v.weight"), &[e, kv_dim], bf16, s + 6);
        w.tensor(&p("attn_output.weight"), &[q_dim, e], bf16, s + 7);
        w.tensor(&p("ffn_gate.weight"), &[e, ff], bf16, s + 8);
        w.tensor(&p("ffn_up.weight"), &[e, ff], bf16, s + 9);
        w.tensor(&p("ffn_down.weight"), &[ff, e], bf16, s + 10);
    }
    w.tensor("output_norm.weight", &[e], f32_, 500);
    w.tensor("markov_w1.weight", &[rank, vocab], bf16, 501);
    w.tensor("markov_w2.weight", &[rank, vocab], bf16, 502);
    w.tensor("conf_proj.weight", &[e + rank, 1], bf16, 503);
    // Positive bias (+2.0 -> sigmoid ~0.88) so the synthetic random model drafts tokens above
    // default_conf_thresh (0.65) in unit tests.
    w.tensors.push((
        "conf_proj.bias".into(),
        vec![1],
        f32_,
        2.0f32.to_le_bytes().to_vec(),
    ));
    w.write(path);
}

/// Like [`mini_minicpm5_model`], with mixed MoE down-projection quants across layers:
/// - Layer 0: leading dense SwiGLU (`Q4_K` gate/up, `Q6_K` down)
/// - Layer 1: MoE with `Q4_K` gate/up/down experts and `Q4_K` shared expert (`MOE_KIND_Q4K_8X8`)
/// - Layer 2: MoE with `Q4_K` gate/up + `Q6_K` down experts and `Q6_K` shared expert (`MOE_KIND_Q6K_8X8`)
pub fn mini_minicpm5_mixed_model(path: &std::path::Path) {
    mixed_moe_fixture(path, 256);
}

pub(crate) fn mixed_moe_fixture(path: &std::path::Path, width: u32) {
    let vocab = 64u64;
    let mut w = GgufWriter {
        kv: vec![],
        n_kv: 0,
        tensors: vec![],
    };
    let a = "minicpm5_moe";
    w.str("general.architecture", a);
    w.u32("general.alignment", 32);
    for (k, v) in [
        ("block_count", 3),
        ("leading_dense_block_count", 1),
        ("embedding_length", width),
        ("feed_forward_length", MINI_DENSE_FF as u32),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 128),
        ("attention.value_length", 128),
        ("rope.dimension_count", 128),
        ("context_length", 4096),
        ("expert_count", 8),
        ("expert_used_count", 2),
        ("expert_shared_count", 1),
        ("expert_feed_forward_length", width),
        ("expert_gating_func", 2),
    ] {
        w.u32(&format!("{a}.{k}"), v);
    }
    w.f32(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
    w.f32(&format!("{a}.rope.freq_base"), 5_000_000.0);
    w.bool(&format!("{a}.expert_weights_norm"), true);
    w.f32(&format!("{a}.expert_weights_scale"), 3.66);

    let (e, aw, kvw) = (u64::from(width), 4 * 128u64, 2 * 128u64);
    let (q4, q6, f32_) = (GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::F32);
    w.tensor("token_embd.weight", &[e, vocab], q4, 1);
    w.tensor("output_norm.weight", &[e], f32_, 2);
    w.tensor("output.weight", &[e, vocab], q6, 3);

    for il in 0..3u64 {
        let p = |s: &str| format!("blk.{il}.{s}");
        let s = 200 * (il + 1);
        w.tensor(&p("attn_norm.weight"), &[e], f32_, s);
        w.tensor(&p("attn_q.weight"), &[e, aw], q4, s + 1);
        w.tensor(&p("attn_gate.weight"), &[e, aw], q4, s + 2);
        w.tensor(&p("attn_k.weight"), &[e, kvw], q4, s + 3);
        w.tensor(&p("attn_v.weight"), &[e, kvw], q6, s + 4);
        w.tensor(&p("attn_output.weight"), &[aw, e], q4, s + 5);
        w.tensor(&p("ffn_norm.weight"), &[e], f32_, s + 6);
        if il == 0 {
            w.tensor(&p("ffn_gate.weight"), &[e, MINI_DENSE_FF], q4, s + 7);
            w.tensor(&p("ffn_up.weight"), &[e, MINI_DENSE_FF], q4, s + 8);
            w.tensor(&p("ffn_down.weight"), &[MINI_DENSE_FF, e], q6, s + 9);
        } else {
            let down_ty = if il == 1 { q4 } else { q6 };
            w.tensor(&p("ffn_gate_inp.weight"), &[e, 8], f32_, s + 10);
            w.tensor(&p("exp_probs_b.bias"), &[8], f32_, s + 11);
            w.tensor(&p("ffn_gate_exps.weight"), &[e, e, 8], q4, s + 12);
            w.tensor(&p("ffn_up_exps.weight"), &[e, e, 8], q4, s + 13);
            w.tensor(&p("ffn_down_exps.weight"), &[e, e, 8], down_ty, s + 14);
            w.tensor(&p("ffn_gate_shexp.weight"), &[e, e], q4, s + 15);
            w.tensor(&p("ffn_up_shexp.weight"), &[e, e], q4, s + 16);
            w.tensor(&p("ffn_down_shexp.weight"), &[e, e], down_ty, s + 17);
        }
    }
    w.write(path);
}

/// Two-layer GQA fixtures with quantized matrices and nonconstant learned norms.
pub fn transformer_fixture(
    path: &std::path::Path,
    arch: &str,
    tied: bool,
    moe: bool,
    windowed: bool,
) {
    transformer_writer(arch, tied, moe, windowed).write(path);
}

pub(crate) fn transformer_writer(arch: &str, tied: bool, moe: bool, windowed: bool) -> GgufWriter {
    transformer_layers(arch, tied, moe, windowed, 2)
}
pub fn transformer_layers(
    arch: &str,
    tied: bool,
    moe: bool,
    windowed: bool,
    layers: u32,
) -> GgufWriter {
    let mut w = GgufWriter {
        kv: vec![],
        n_kv: 0,
        tensors: vec![],
    };
    w.str("general.architecture", arch);
    // A tiny independent SPM vocabulary also makes the fixtures usable in
    // end-to-end admission and chat-template smoke tests.
    w.str("tokenizer.ggml.model", "llama");
    w.str(
        "tokenizer.chat_template",
        "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}",
    );
    w.u32("tokenizer.ggml.bos_token_id", 1);
    w.u32("tokenizer.ggml.eos_token_id", 2);
    w.u32("tokenizer.ggml.unknown_token_id", 0);
    w.bool("tokenizer.ggml.add_bos_token", false);
    let mut words = vec!["<unk>".to_owned(), "<s>".into(), "</s>".into(), "▁".into()];
    words.extend(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ01234567"
            .chars()
            .map(|c| c.to_string()),
    );
    assert_eq!(words.len(), 64);
    w.key("tokenizer.ggml.tokens", 9);
    w.kv.extend(8u32.to_le_bytes());
    w.kv.extend(64u64.to_le_bytes());
    for word in words {
        w.kv.extend((word.len() as u64).to_le_bytes());
        w.kv.extend(word.as_bytes());
    }
    let mut types = [1; 64];
    types[..3].copy_from_slice(&[2, 3, 3]);
    w.arr_i32("tokenizer.ggml.token_type", &types);
    w.key("tokenizer.ggml.scores", 9);
    w.kv.extend(6u32.to_le_bytes());
    w.kv.extend(64u64.to_le_bytes());
    w.kv.extend([0u8; 64 * 4]);
    for (key, value) in [
        ("block_count", layers),
        ("context_length", 512),
        ("embedding_length", 32),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 16),
        ("attention.value_length", 16),
        ("rope.dimension_count", 16),
        ("feed_forward_length", 256),
        ("vocab_size", 64),
    ] {
        w.u32(&format!("{arch}.{key}"), value);
    }
    w.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-5);
    w.f32(&format!("{arch}.rope.freq_base"), 10000.);
    if moe {
        for (k, v) in [
            ("expert_count", 3),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 256),
        ] {
            w.u32(&format!("{arch}.{k}"), v);
        }
    }
    let gemma = arch.starts_with("gemma");
    if gemma || windowed {
        w.u32(&format!("{arch}.attention.sliding_window"), 4);
    }
    if arch == "gemma3" {
        w.u32("gemma3.attention.sliding_window_pattern", 2);
        w.f32("gemma3.rope.freq_base_swa", 5000.);
    }
    if arch == "gemma2" {
        w.f32("gemma2.attn_logit_softcapping", 2.);
        w.f32("gemma2.final_logit_softcapping", 3.);
    }
    if arch == "llama" && !tied && !moe {
        w.str("llama.rope.scaling.type", "linear");
        w.f32("llama.rope.scaling.factor", 2.);
    }
    let mut add = |name: &str, shape: &[u64]| {
        let vector = shape.len() == 1 || name.ends_with("gate_inp.weight");
        let seed = 12347 * (w.tensors.len() as u64 + 1);
        w.tensor(
            name,
            shape,
            if vector {
                GgmlType::F32
            } else {
                GgmlType::Q8_0
            },
            seed,
        );
        let data = &mut w.tensors.last_mut().unwrap().3;
        if name.ends_with("norm.weight") {
            for x in data.as_chunks_mut::<4>().0 {
                let v = f32::from_le_bytes(*x);
                x.copy_from_slice(&(1. + v).to_le_bytes());
            }
        }
        if !vector {
            for block in data.as_chunks_mut::<34>().0 {
                block[..2].copy_from_slice(&0x1400u16.to_le_bytes());
            }
        }
    };
    add("token_embd.weight", &[32, 64]);
    if !tied {
        add("output.weight", &[32, 64]);
    }
    add("output_norm.weight", &[32]);
    for l in 0..layers {
        let mut t = |name: &str, shape: &[u64]| add(&format!("blk.{l}.{name}"), shape);
        for name in ["attn_norm.weight", "ffn_norm.weight"] {
            t(name, &[32]);
        }
        if gemma {
            for name in ["post_attention_norm.weight", "post_ffw_norm.weight"] {
                t(name, &[32]);
            }
        }
        if matches!(arch, "qwen3" | "qwen3moe" | "gemma3") {
            for name in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                t(name, &[16]);
            }
        }
        if arch == "phi3" {
            t("attn_qkv.weight", &[32, 64]);
        } else {
            for (name, n) in [("q", 32), ("k", 16), ("v", 16)] {
                t(&format!("attn_{name}.weight"), &[32, n]);
                if arch == "qwen2" {
                    t(&format!("attn_{name}.bias"), &[n]);
                }
            }
        }
        t("attn_output.weight", &[32, 32]);
        if moe {
            t("ffn_gate_inp.weight", &[32, 3]);
            for name in ["gate", "up"] {
                t(&format!("ffn_{name}_exps.weight"), &[32, 256, 3]);
            }
            t("ffn_down_exps.weight", &[256, 32, 3]);
        } else {
            if arch == "phi3" {
                t("ffn_up.weight", &[32, 512]);
            } else {
                t("ffn_gate.weight", &[32, 256]);
                t("ffn_up.weight", &[32, 256]);
            }
            t("ffn_down.weight", &[256, 32]);
        }
    }
    w
}

/// Tiny HF decoder with signed affine biases, deliberately split across shards.
pub fn mlx_fixture(dir: &std::path::Path, arch: &str, bits: usize, split: bool) {
    mlx_fixture_with_bias(dir, arch, bits, split, false);
}

pub(crate) fn mlx_fixture_with_bias(
    dir: &std::path::Path,
    arch: &str,
    bits: usize,
    split: bool,
    bias: bool,
) {
    mlx_fixture_layers(dir, arch, bits, split, bias, 2)
}
pub fn mlx_fixture_layers(
    dir: &std::path::Path,
    arch: &str,
    bits: usize,
    split: bool,
    bias: bool,
    layers: usize,
) {
    use serde_json::json;
    use std::fs::write;
    std::fs::create_dir_all(dir).unwrap();
    write(dir.join("config.json"),json!({"model_type":arch,"num_experts":4,"num_experts_per_tok":3,"moe_intermediate_size":64,"hidden_size":64,"intermediate_size":64,"vocab_size":64,"num_hidden_layers":layers,"num_attention_heads":2,"num_key_value_heads":1,"max_position_embeddings":128,"quantization_config":{"bits":bits,"group_size":64},"tie_word_embeddings":true,"eos_token_id":63}).to_string()).unwrap();
    let pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let tokenizer = json!({
        "pre_tokenizer": {"type":"Sequence", "pretokenizers":[
            {"type":"Split", "pattern":{"Regex":pattern}, "behavior":"Isolated", "invert":false},
            {"type":"ByteLevel", "add_prefix_space":false, "use_regex":false}
        ]},
        "model":{"type":"BPE", "vocab":{"a":0,"b":1,"ab":2}, "merges":[["a","b"]]},
        "added_tokens":[{"id":63,"content":"<|im_end|>","special":true}]
    });
    write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    let mut tensors = vec![];
    let mut vector = |name: String, n: usize, v: f32| {
        tensors.push((name, "F32", vec![n], v.to_le_bytes().repeat(n)))
    };
    vector("model.norm.weight".into(), 64, 1.);
    let mut matrices = vec![("model.embed_tokens".to_owned(), 64)];
    for l in 0..layers {
        let p = format!("model.layers.{l}");
        for name in ["input", "post_attention"] {
            vector(format!("{p}.{name}_layernorm.weight"), 64, 1.);
        }
        for (n, r) in [("q", 64), ("k", 32), ("v", 32), ("o", 64)] {
            let a = format!("{p}.self_attn.{n}_proj");
            if arch == "qwen2" && n != "o" {
                vector(format!("{a}.bias"), r, 0.02);
            }
            if arch.starts_with("qwen3") && matches!(n, "q" | "k") {
                vector(format!("{p}.self_attn.{n}_norm.weight"), 32, 1.);
            }
            matrices.push((a, r));
        }
        if bias {
            vector(format!("{p}.mlp.gate_proj.bias"), 64, 0.25);
        }
        if arch == "qwen3_moe" {
            matrices.push((format!("{p}.mlp.gate"), 4));
            for i in 0..4 {
                for n in ["gate", "up", "down"] {
                    matrices.push((format!("{p}.mlp.experts.{i}.{n}_proj"), 64));
                }
            }
        } else {
            for n in ["gate", "up", "down"] {
                matrices.push((format!("{p}.mlp.{n}_proj"), 64));
            }
        }
    }
    let mut seed = 17u32;
    for (name, r) in matrices {
        let packed = (0..r * 64 * bits / 8)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            })
            .collect();
        tensors.push((
            format!("{name}.weight"),
            "U32",
            vec![r, 64 * bits / 32],
            packed,
        ));
        for (suffix, v) in [
            ("scales", if bits == 4 { 0x3c00u16 } else { 0x3a00 }),
            ("biases", 0xbd80),
        ] {
            tensors.push((
                format!("{name}.{suffix}"),
                "BF16",
                vec![r, 1],
                v.to_le_bytes().repeat(r),
            ));
        }
    }
    let mut map = json!({});
    let count = if split { 2 } else { 1 };
    for shard in 0..count {
        let file = if split {
            format!("model-0000{}-of-00002.safetensors", shard + 1)
        } else {
            "model.safetensors".into()
        };
        let mut h = json!({});
        let mut data = vec![];
        for (name, dtype, shape, b) in tensors.iter().skip(shard).step_by(count) {
            map[name] = json!(file);
            h[name] =
                json!({"dtype":dtype,"shape":shape,"data_offsets":[data.len(),data.len()+b.len()]});
            data.extend_from_slice(b);
        }
        let mut header = h.to_string().into_bytes();
        header.resize(header.len().next_multiple_of(8), b' ');
        write(
            dir.join(file),
            [
                (header.len() as u64).to_le_bytes().as_slice(),
                &header,
                &data,
            ]
            .concat(),
        )
        .unwrap();
    }
    if split {
        write(
            dir.join("model.safetensors.index.json"),
            json!({"weight_map":map}).to_string(),
        )
        .unwrap();
    }
}
