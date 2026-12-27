//! The `minicpm5_moe` architecture (MiniCPM5-15B-A2.5B) on the synthetic mini GGUF, model-free:
//! - descriptor, mixed leading dense + MoE plan coverage, zero-recurrent admission report
//! - standalone f32 reference check for MiniCPM5's exact equations:
//!   - separate `attn_gate` applied as `attn_out * sigmoid(attn_gate)` before `attn_output`,
//!     no QK-norm, standard NeoX RoPE (`is_imrope = false`)
//!   - MoE routing: `probs = sigmoid(x @ router)`, top-k by `probs + exp_probs_b.bias`,
//!     weights from unbiased `probs`, normalized, multiplied by `expert_weights_scale = 3.66`,
//!     plus un-gated shared expert
//! - thread-count determinism (1 vs 2 vs 3 threads)
//! - decode step-by-step == multi-lane verify == batched prefill (f16 KV and KV8)
//! - snapshot / restore and state save / load round-trip with 0 recurrent layers

use super::*;
use crate::desc::{ExpertGating, FfnKind, LayerKind};
use crate::engine::{EngineOptions, KvType};

fn mcpm_paths(tag: &str) -> (PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("oxe-minicpm5-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("minicpm5.gguf");
    mini_minicpm5_model(&path);
    (dir, path)
}

fn cfg(trace: bool) -> EngineConfig {
    EngineConfig {
        n_ctx: 512,
        logits: true,
        trace,
        profile: false,
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x as f64) * (*y as f64))
        .sum::<f64>() as f32
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let scale = 1.0f32 / ((ss as f32 / x.len() as f32) + eps).sqrt();
    x.iter().zip(w).map(|(&a, &b)| a * scale * b).collect()
}

fn rows_2d_f32(g: &gguf::Gguf, name: &str) -> Vec<Vec<f32>> {
    let t = g.header.tensor(name).unwrap();
    let (k, rows) = (t.shape[0] as usize, t.shape[1] as usize);
    let data = g.tensor_data(t);
    if t.ty == GgmlType::F32 {
        (0..rows)
            .map(|r| {
                (0..k)
                    .map(|c| {
                        let o = (r * k + c) * 4;
                        f32::from_le_bytes(data[o..o + 4].try_into().unwrap())
                    })
                    .collect()
            })
            .collect()
    } else {
        let q = crate::desc::qtype(t.ty).unwrap();
        let rb = q.row_bytes(k);
        (0..rows)
            .map(|r| {
                let mut out = vec![0f32; k];
                kernels_sys::dequantize_row(q, &data[r * rb..(r + 1) * rb], &mut out);
                out
            })
            .collect()
    }
}

#[expect(clippy::chunks_exact_to_as_chunks)]
fn vec_f32(g: &gguf::Gguf, name: &str) -> Vec<f32> {
    let t = g.header.tensor(name).unwrap();
    let data = g.tensor_data(t);
    data.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn rows_3d_f32(g: &gguf::Gguf, name: &str, expert: usize) -> Vec<Vec<f32>> {
    let t = g.header.tensor(name).unwrap();
    let (k, rows) = (t.shape[0] as usize, t.shape[1] as usize);
    let q = crate::desc::qtype(t.ty).unwrap();
    let rb = q.row_bytes(k);
    let eb = rows * rb;
    let data = &g.tensor_data(t)[expert * eb..(expert + 1) * eb];
    (0..rows)
        .map(|r| {
            let mut out = vec![0f32; k];
            kernels_sys::dequantize_row(q, &data[r * rb..(r + 1) * rb], &mut out);
            out
        })
        .collect()
}

fn act_roundtrip(at: kernels_sys::ActType, x: &[f32]) -> Vec<f32> {
    let mut q = vec![0u8; at.bytes(x.len())];
    kernels_sys::quantize_act(at, x, &mut q);
    let mut out = vec![0f32; x.len()];
    match at {
        kernels_sys::ActType::Q8K => {
            let qk = kernels_sys::QK_K;
            let bb = q.len() / (x.len() / qk);
            for (b, o) in q.chunks_exact(bb).zip(out.chunks_exact_mut(qk)) {
                let d = f32::from_le_bytes(b[0..4].try_into().unwrap());
                for (v, &c) in o.iter_mut().zip(&b[4..4 + qk]) {
                    *v = d * (c as i8) as f32;
                }
            }
        }
        kernels_sys::ActType::Q8_0 => kernels_sys::dequantize_row(QType::Q8_0, &q, &mut out),
    }
    out
}

fn rel_gap(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let sc = b.iter().fold(1e-30f32, |m, x| m.max(x.abs()));
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
        / sc
}

#[test]
fn minicpm5_descriptor_plan_and_admission() {
    let (dir, path) = mcpm_paths("desc");
    let g = gguf::Gguf::open(&path).unwrap();
    let d = ModelDesc::from_header(&g.header).unwrap();
    assert_eq!(d.arch, "minicpm5_moe");
    assert!(!d.is_dense());
    assert!(d.has_dense_ffn());
    assert!(d.has_moe_ffn());
    assert_eq!(d.n_layer, 3);
    assert_eq!(d.n_recurrent(), 0);
    assert_eq!(d.n_attention(), 3);
    assert_eq!(d.layers, vec![LayerKind::Attention; 3]);
    assert_eq!(
        d.ffn_layers,
        vec![FfnKind::Dense, FfnKind::Moe, FfnKind::Moe]
    );
    assert!(!d.has_qk_norm);
    assert!(d.attn_gate_separate);
    assert!(!d.is_imrope);
    assert_eq!(d.rope_sections, [64, 0, 0, 0]);
    assert_eq!(d.expert_gating, ExpertGating::Sigmoid);
    assert!(d.expert_weights_norm);
    assert!((d.expert_weights_scale - 3.66).abs() < 1e-6);
    assert!(!d.has_shexp_gate);
    assert!(d.has_exp_probs_b);
    assert_eq!(d.ff_dense, MINI_DENSE_FF as usize);
    assert_eq!(d.ff_exp, 256);
    assert_eq!(d.ff_shexp, 256);
    assert_eq!(d.ssm_head_v_dim(), 0);
    assert_eq!(d.recurrent_state_bytes_per_layer(), 0);

    let plan = Plan::build(&g.header, &d, 3, 512).unwrap();
    plan.check_coverage().unwrap();
    assert!(matches!(plan.layers[0].ffn, crate::plan::Ffn::Dense(_)));
    assert!(matches!(plan.layers[1].ffn, crate::plan::Ffn::Moe(_)));
    assert!(matches!(plan.layers[2].ffn, crate::plan::Ffn::Moe(_)));
    assert!(plan
        .phases
        .iter()
        .any(|p| p.layer == 0 && p.kind == PhaseKind::DenseGateUp));
    assert!(plan
        .phases
        .iter()
        .any(|p| p.layer == 1 && p.kind == PhaseKind::MoeRouter));

    // Admission report adds up exactly with 0 recurrent layers.
    let rep = crate::admission::report(
        &g.header,
        &crate::admission::Request {
            n_ctx: 1000,
            kv: KvType::F16,
            mtp_depth: 2,
            head: None,
            decode_threads: 2,
            prefill_threads: 2,
            margin_bytes: crate::admission::DEFAULT_MARGIN_BYTES,
        },
    )
    .unwrap();
    assert_eq!(rep.architecture, "minicpm5_moe");
    assert_eq!(rep.recurrent_layers, 0);
    assert_eq!(rep.attention_layers, 3);
    assert_eq!(rep.mtp_depth, 0);
    let b = rep.budget;
    assert_eq!(
        b.kv_bytes_per_position * rep.n_ctx_capacity as u64 + b.scratch_bytes,
        rep.engine.total(2, 2) as u64
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// Standalone reference check of MiniCPM5's exact equations on pos=0 (single token):
/// - Layer 0: attn_norm -> Q/gate/K/V -> NeoX RoPE (no QK-norm) -> attn_out * sigmoid(gate) ->
///   attn_output + residual -> ffn_norm -> dense SwiGLU + residual
/// - Layer 1: MoE router with sigmoid + exp_probs_b.bias selection, unbiased prob weights,
///   normalized and scaled by 3.66, plus un-gated shared expert!
#[test]
#[expect(clippy::excessive_precision)]
fn minicpm5_matches_standalone_f32_equations() {
    let (dir, path) = mcpm_paths("ref");
    let g = gguf::Gguf::open(&path).unwrap();
    let d = ModelDesc::from_header(&g.header).unwrap();
    let opt = mini_opts(&dir);
    let (plan, ws, pool) = mini_engine_parts(&path, &opt, 2);
    let eng = Engine::new(&plan, &ws, cfg(true)).unwrap();

    let tok = 5u32;
    eng.step(&pool, tok);
    let tr = eng.trace.as_ref().unwrap().take();

    // Check layer 0 attention gating (pos = 0: attention output of head h is V[kvh])
    let x0 = tr.get("model.input_embed").unwrap();
    let xn0 = rms_norm(x0, &vec_f32(&g, "blk.0.attn_norm.weight"), d.rms_eps);
    assert!(rel_gap(tr.get("attn_norm-0").unwrap(), &xn0) < 1e-5);

    let xn0_q8k = act_roundtrip(kernels_sys::ActType::Q8K, &xn0);
    let v_rows = rows_2d_f32(&g, "blk.0.attn_v.weight");
    let gate_rows = rows_2d_f32(&g, "blk.0.attn_gate.weight");
    let v_ref: Vec<f32> = v_rows.iter().map(|r| dot(r, &xn0_q8k)).collect();
    let gate_ref: Vec<f32> = gate_rows.iter().map(|r| dot(r, &xn0_q8k)).collect();
    // At pos=0, softmax weight on pos=0 is 1.0, so attn_out for head h = V[h / group].
    let hd = d.head_dim;
    let group = d.n_head / d.n_head_kv;
    let mut gated_ref = vec![0f32; d.n_head * hd];
    for h in 0..d.n_head {
        let kvh = h / group;
        for j in 0..hd {
            let sig = 1.0 / (1.0 + (-gate_ref[h * hd + j]).exp());
            gated_ref[h * hd + j] = v_ref[kvh * hd + j] * sig;
        }
    }
    assert!(
        rel_gap(tr.get("attn_gated-0").unwrap(), &gated_ref) < 2e-3,
        "attn_gated mismatch"
    );

    // Check layer 1 MoE routing: sigmoid + exp_probs_b.bias -> top-2 -> unbiased probs ->
    // normalize -> * 3.66, plus un-gated shared expert!
    let ffn_in = tr.get("attn_post_norm-1").unwrap();
    let router_w = rows_2d_f32(&g, "blk.1.ffn_gate_inp.weight");
    let bias = vec_f32(&g, "blk.1.exp_probs_b.bias");
    let logits: Vec<f32> = router_w.iter().map(|r| dot(r, ffn_in)).collect();
    let probs: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
    let mut order: Vec<usize> = (0..d.n_expert).collect();
    order.sort_by(|&a, &b| {
        (probs[b] + bias[b])
            .partial_cmp(&(probs[a] + bias[a]))
            .unwrap()
    });
    let topk = &order[..d.n_expert_used];
    let sum_w: f32 = topk.iter().map(|&e| probs[e]).sum();
    let weights: Vec<f32> = topk
        .iter()
        .map(|&e| (probs[e] / sum_w.max(6.103515625e-5)) * d.expert_weights_scale)
        .collect();

    let tr_ids: Vec<usize> = tr
        .get("ffn_moe_topk-1")
        .unwrap()
        .iter()
        .map(|&v| v as usize)
        .collect();
    assert_eq!(tr_ids, topk, "MoE top-k selection (sigmoid + exp_probs_b)");
    assert!(
        rel_gap(tr.get("ffn_moe_weights_norm-1").unwrap(), &weights) < 1e-5,
        "MoE normalized+scaled weights"
    );

    // Check MoE output + un-gated shared expert = ffn_out
    let ffn_in_q = act_roundtrip(kernels_sys::ActType::Q8K, ffn_in);
    let mut moe_ref = vec![0f32; d.n_embd];
    for (&e, &w) in topk.iter().zip(&weights) {
        let ge = rows_3d_f32(&g, "blk.1.ffn_gate_exps.weight", e);
        let ue = rows_3d_f32(&g, "blk.1.ffn_up_exps.weight", e);
        let de = rows_3d_f32(&g, "blk.1.ffn_down_exps.weight", e);
        let h: Vec<f32> = ge
            .iter()
            .zip(&ue)
            .map(|(gr, ur)| {
                let a = dot(gr, &ffn_in_q);
                a / (1.0 + (-a).exp()) * dot(ur, &ffn_in_q)
            })
            .collect();
        let hq = act_roundtrip(kernels_sys::ActType::Q8K, &h);
        for (i, dr) in de.iter().enumerate() {
            moe_ref[i] += dot(dr, &hq) * w;
        }
    }
    let sg = rows_2d_f32(&g, "blk.1.ffn_gate_shexp.weight");
    let su = rows_2d_f32(&g, "blk.1.ffn_up_shexp.weight");
    let sd = rows_2d_f32(&g, "blk.1.ffn_down_shexp.weight");
    let sh: Vec<f32> = sg
        .iter()
        .zip(&su)
        .map(|(gr, ur)| {
            let a = dot(gr, &ffn_in_q);
            a / (1.0 + (-a).exp()) * dot(ur, &ffn_in_q)
        })
        .collect();
    let shq = act_roundtrip(kernels_sys::ActType::Q8K, &sh);
    let shexp_ref: Vec<f32> = sd.iter().map(|dr| dot(dr, &shq)).collect();
    let ffn_out_ref: Vec<f32> = moe_ref.iter().zip(&shexp_ref).map(|(a, b)| a + b).collect();
    assert!(
        rel_gap(tr.get("ffn_moe_out-1").unwrap(), &moe_ref) < 2e-3,
        "ffn_moe_out mismatch"
    );
    assert!(
        rel_gap(tr.get("ffn_out-1").unwrap(), &ffn_out_ref) < 2e-3,
        "ffn_out (moe + un-gated shared expert) mismatch"
    );

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn minicpm5_determinism_prefill_verify_kv8_and_state_roundtrip() {
    let (dir, path) = mcpm_paths("invariants");
    let opt = mini_opts(&dir);
    let toks: Vec<u32> = (0..17).map(|i| (i * 11 + 3) % 64).collect();

    // 1. Thread-count determinism (1 vs 2 vs 3 threads)
    let mut ref_logits: Option<Vec<f32>> = None;
    for nth in [1usize, 2, 3] {
        let (plan, ws, pool) = mini_engine_parts(&path, &opt, nth);
        let eng = Engine::new(&plan, &ws, cfg(false)).unwrap();
        for &t in &toks[..5] {
            eng.step(&pool, t);
        }
        let lg = eng.logits().to_vec();
        assert!(lg.iter().all(|v| v.is_finite()));
        match &ref_logits {
            None => ref_logits = Some(lg),
            Some(w) => assert!(same_bits(&lg, w), "minicpm5 {nth} threads differ"),
        }
    }

    // 2. Decode == verify (multi-lane) == prefill (short, < 4 tokens, bitwise)
    let (plan, ws, pool) = mini_engine_parts(&path, &opt, 2);

    let dec = Engine::new(&plan, &ws, cfg(false)).unwrap();
    for &t in &toks[..3] {
        dec.step(&pool, t);
    }
    let ver = Engine::with_options(
        &plan,
        &ws,
        cfg(false),
        EngineOptions {
            verify_lanes: 4,
            ..Default::default()
        },
    )
    .unwrap();
    ver.verify(&pool, &toks[..3]);
    ver.commit(3);
    assert!(
        same_bits(dec.logits(), ver.logits_lane(2)),
        "minicpm5 verify differs from decode"
    );

    let pf = Engine::new(&plan, &ws, cfg(false)).unwrap();
    pf.prefill(&pool, &toks[..3], crate::engine::UBATCH)
        .unwrap();
    assert!(
        same_bits(dec.logits(), pf.logits()),
        "minicpm5 3-token prefill differs from decode"
    );
    assert!(same_state(&dec.dump_state(), &pf.dump_state()));

    // 3. Batched prefill (>4 tokens) + KV8 + snapshot/restore + write_state/read_state
    for kv in [KvType::F16, KvType::KV8, KvType::K8V4] {
        let e1 = Engine::with_options(
            &plan,
            &ws,
            cfg(false),
            EngineOptions {
                kv_type: Some(kv),
                ..Default::default()
            },
        )
        .unwrap();
        let e2 = Engine::with_options(
            &plan,
            &ws,
            cfg(false),
            EngineOptions {
                kv_type: Some(kv),
                ..Default::default()
            },
        )
        .unwrap();
        e1.prefill(&pool, &toks[..10], 8).unwrap();
        let snap = e1.save_recurrent();
        assert_eq!(snap.bytes(), 0);
        let mut buf = Vec::new();
        e1.write_state(&mut buf).unwrap();
        e2.read_state(&mut buf.as_slice(), 10).unwrap();
        e1.prefill(&pool, &toks[10..], 8).unwrap();
        e2.prefill(&pool, &toks[10..], 8).unwrap();
        assert!(
            same_bits(e1.logits(), e2.logits()),
            "minicpm5 {kv:?} state restore mismatch"
        );
        // Rewind via snapshot and replay suffix
        e1.restore_recurrent(&snap);
        e1.prefill(&pool, &toks[10..], 8).unwrap();
        assert!(
            same_bits(e1.logits(), e2.logits()),
            "minicpm5 {kv:?} snapshot restore mismatch"
        );
    }

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn minicpm5_f16_kq_f32_avoids_fp16_product_overflow() {
    // Without QK-norm, individual K/Q values fit in FP16 (e.g. K=800, Q=200), while a single
    // product K[j]*Q[j] = 160000 > FP16 max (65504) overflows FP16 FMLA accumulation to +-inf.
    let hd = 128usize;
    let n_kv = 32usize;
    let mut k_f32 = vec![0.0f32; 2 * hd];
    let mut q_f32 = vec![0.0f32; 2 * hd];
    for j in 0..hd {
        k_f32[j] = if j == 0 { 800.0 } else { (j as f32) * 0.1 };
        k_f32[hd + j] = if j == 0 { -400.0 } else { -(j as f32) * 0.05 };
        q_f32[j] = if j == 0 { 200.0 } else { 0.25 };
        q_f32[hd + j] = if j == 0 { 100.0 } else { -0.5 };
    }
    let mut k16 = vec![0u16; 2 * hd];
    let mut q16 = vec![0u16; 2 * hd];
    unsafe {
        kernels_sys::ffi::oxe_f32_to_f16(k_f32.as_ptr(), k16.as_mut_ptr(), (2 * hd) as i64);
        kernels_sys::ffi::oxe_f32_to_f16(q_f32.as_ptr(), q16.as_mut_ptr(), (2 * hd) as i64);
    }

    // Standard f16-accumulating dot overflows to +inf on row 0, col 0.
    let mut out_f16 = vec![0.0f32; 4];
    let mut out_f32 = vec![0.0f32; 4];
    unsafe {
        kernels_sys::ffi::oxe_dot_f16_tile(
            hd as i32,
            k16.as_ptr(),
            hd as i64,
            2,
            q16.as_ptr(),
            hd as i64,
            2,
            out_f16.as_mut_ptr(),
            1,
            2,
            std::ptr::null(),
        );
        kernels_sys::ffi::oxe_dot_f16_tile_f32(
            hd as i32,
            k16.as_ptr(),
            hd as i64,
            2,
            q16.as_ptr(),
            hd as i64,
            2,
            out_f32.as_mut_ptr(),
            1,
            2,
            std::ptr::null(),
        );
    }
    assert!(
        !out_f16[0].is_finite(),
        "expected fp16 dot to overflow on 800*200, got {}",
        out_f16[0]
    );
    assert!(
        out_f32.iter().all(|v| v.is_finite()),
        "f32-accumulated tile produced non-finite: {out_f32:?}"
    );
    let expected00: f32 = k_f32[..hd]
        .iter()
        .zip(&q_f32[..hd])
        .map(|(a, b)| a * b)
        .sum();
    assert!(
        (out_f32[0] - expected00).abs() / expected00.abs() < 1e-3,
        "expected ~{expected00}, got {}",
        out_f32[0]
    );

    // Single-head attention kernel must stay finite and match the tiled score bits identically.
    let mut vt16 = vec![0u16; hd * n_kv];
    let v_row: Vec<f32> = (0..hd).map(|d| (d as f32 + 1.0) * 0.01).collect();
    let mut v16 = vec![0u16; hd];
    unsafe {
        kernels_sys::ffi::oxe_f32_to_f16(v_row.as_ptr(), v16.as_mut_ptr(), hd as i64);
    }
    for d in 0..hd {
        vt16[d * n_kv] = v16[d];
        vt16[d * n_kv + 1] = v16[d];
    }
    let mut q16_scr = vec![0u16; hd];
    let mut kq = vec![0.0f32; n_kv];
    let mut mask = vec![0.0f32; n_kv];
    let mut wp = vec![0.0f32; n_kv];
    let mut p16 = vec![0u16; n_kv];
    let mut aout = vec![0.0f32; hd];
    unsafe {
        kernels_sys::ffi::oxe_attn_head_f16_f32(
            q_f32.as_ptr(),
            k16.as_ptr(),
            hd as i64,
            k16[hd..].as_ptr(),
            vt16.as_ptr(),
            n_kv as i64,
            n_kv as i32,
            1,
            hd as i32,
            1.0 / (hd as f32).sqrt(),
            q16_scr.as_mut_ptr(),
            kq.as_mut_ptr(),
            mask.as_mut_ptr(),
            wp.as_mut_ptr(),
            p16.as_mut_ptr(),
            aout.as_mut_ptr(),
            0,
            0.,
        );
    }
    assert!(
        aout.iter().all(|v| v.is_finite()),
        "oxe_attn_head_f16_f32 produced non-finite output"
    );
    assert!(
        (aout[0] - v_row[0]).abs() < 1e-2,
        "expected ~{}, got {}",
        v_row[0],
        aout[0]
    );
}

/// P1a + P1b: on MiniCPM5, `OXE_VL` default (`VL_MV | VL_HEAD | VL_Q6K_ONE`), 8-lane verify,
/// and L1-fused expert-parallel `MoeFused` (`set_moe_fused(true)`) are 100% bit-identical to
/// `OXE_VL=0` + `set_moe_fused(false)` across 1/2/3/4 threads, and `MoeFused` eliminates
/// 1 barrier per MoE layer.
#[test]
#[expect(clippy::needless_range_loop)]
fn minicpm5_moe_fused_and_vl_default_bitwise() {
    let (dir, path) = mcpm_paths("moefused");
    let opt = mini_opts(&dir);
    let toks: Vec<u32> = (0..16).map(|i| (i * 9 + 5) % 64).collect();

    // Baseline: OXE_VL=0, MoeFused=false, 2 threads
    let (plan, ws, pool) = mini_engine_parts(&path, &opt, 2);
    let mut base = Engine::new(&plan, &ws, cfg(false)).unwrap();
    base.set_verify_lane_kernels(0);
    base.set_moe_fused(false);
    let b0 = pool.barrier_episodes();
    let mut ref_logits = Vec::new();
    for &t in &toks {
        base.step(&pool, t);
        ref_logits.push(base.logits().to_vec());
    }
    let base_barriers = (pool.barrier_episodes() - b0) / toks.len() as u64;

    // Candidate: default VL (VL_MV | VL_HEAD | VL_Q6K_ONE) + MoeFused=true across 1, 2, 3, 4 threads
    for nth in [1usize, 2, 3, 4] {
        let (plan_n, ws_n, pool_n) = mini_engine_parts(&path, &opt, nth);
        let eng = Engine::new(&plan_n, &ws_n, cfg(false)).unwrap();
        assert_eq!(eng.verify_lane_kernels(), crate::engine::VL_DEFAULT);
        assert!(eng.moe_fused());
        let b0 = pool_n.barrier_episodes();
        for (i, &t) in toks.iter().enumerate() {
            eng.step(&pool_n, t);
            assert!(
                same_bits(eng.logits(), &ref_logits[i]),
                "minicpm5 MoeFused+VL {nth}t step {i} differs from unfused VL=0"
            );
        }
        let fused_barriers = (pool_n.barrier_episodes() - b0) / toks.len() as u64;
        // MiniCPM5 synthetic has 1 dense + 2 MoE layers -> 2 fewer barriers/token
        assert_eq!(
            fused_barriers + 2,
            base_barriers,
            "minicpm5 MoeFused {nth}t barrier savings mismatch"
        );
        assert_eq!(eng.barriers_per_token() as u64, fused_barriers);

        // Multi-lane verify up to 8 lanes (exercises VL_MAX_LANES=8 + MoeFused work-stealing!)
        eng.reset();
        let mut v = Engine::with_options(
            &plan_n,
            &ws_n,
            cfg(false),
            EngineOptions {
                verify_lanes: 8,
                mtp: None,
                kv_type: None,
            },
        )
        .unwrap();
        v.set_moe_fused(true);
        v.verify(&pool_n, &toks[..8]);
        for ln in 0..8 {
            assert!(
                same_bits(v.logits_lane(ln), &ref_logits[ln]),
                "minicpm5 8-lane verify MoeFused {nth}t lane {ln} differs"
            );
        }
        v.commit(5);
        v.verify(&pool_n, &toks[5..12]); // 7 lanes (DSpark block_size=7!)
        for ln in 0..7 {
            assert!(
                same_bits(v.logits_lane(ln), &ref_logits[5 + ln]),
                "minicpm5 7-lane verify MoeFused {nth}t lane {ln} differs"
            );
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// P1c: single-pass `fattn_q8` (`KvType::KV8` + `set_attn_fused(true)`) on MiniCPM5:
/// - `attn_fused()` is enabled for KV8
/// - saves 2 internal barriers per attention layer vs tiled KV8 (1 internal barrier instead of 3)
/// - thread-count invariant (1 vs 2 vs 3 threads bit-identical)
/// - batch invariant (`verify` lanes equal 1-lane `step` bit-for-bit across chunk boundaries)
/// - closely matches tiled KV8 attention
#[test]
fn minicpm5_kv8_fattn_q8_parity_and_invariance() {
    let (dir, path) = mcpm_paths("kv8fattn");
    let opt = mini_opts(&dir);
    let steps = 150usize; // crosses chunk=128 boundary
    let toks: Vec<u32> = (0..steps).map(|i| (i as u32 * 13 + 7) % 64).collect();

    // Tiled KV8 reference (2 threads)
    let (plan2, ws2, pool2) = mini_engine_parts(&path, &opt, 2);
    let mut tiled = Engine::with_options(
        &plan2,
        &ws2,
        cfg(false),
        EngineOptions {
            verify_lanes: 1,
            mtp: None,
            kv_type: Some(KvType::KV8),
        },
    )
    .unwrap();
    tiled.set_attn_tiled_min_kv(0);
    tiled.set_attn_fused(false);
    let b0 = pool2.barrier_episodes();
    let mut tiled_logits = Vec::new();
    for &t in &toks {
        tiled.step(&pool2, t);
        tiled_logits.push(tiled.logits().to_vec());
    }
    let tiled_barriers = (pool2.barrier_episodes() - b0) / steps as u64;
    // Measure tiled KV8 attention error directly against exact f32 attention ref (separate pass
    // so attn_check's internal barrier does not affect tiled_barriers).
    tiled.reset();
    tiled.set_attn_check(true);
    for &t in &toks {
        tiled.step(&pool2, t);
    }
    let (te2, tr2) = tiled.take_attn_check().unwrap();
    let tiled_attn_err = (te2 / tr2.max(1e-30)).sqrt();

    // Fused single-pass KV8 (`fattn_q8`) across 1, 2, 3 threads
    let mut fused_ref: Option<Vec<Vec<f32>>> = None;
    let mut fused_barriers = 0u64;
    let mut fused_attn_err = 0.0f64;
    for nth in [1usize, 2, 3] {
        let (plan_n, ws_n, pool_n) = mini_engine_parts(&path, &opt, nth);
        let mut eng = Engine::with_options(
            &plan_n,
            &ws_n,
            cfg(false),
            EngineOptions {
                verify_lanes: 4,
                mtp: None,
                kv_type: Some(KvType::KV8),
            },
        )
        .unwrap();
        eng.set_attn_tiled_min_kv(0);
        eng.set_attn_fused(true);
        eng.set_attn_fused_min_kv(0, 0);
        eng.set_attn_fused_chunk(128);
        assert!(eng.attn_fused(), "KV8 fused attention must be active");
        let b0 = pool_n.barrier_episodes();
        let mut lg = Vec::new();
        for &t in &toks {
            eng.step(&pool_n, t);
            let cur = eng.logits().to_vec();
            assert!(cur.iter().all(|v| v.is_finite()));
            lg.push(cur);
        }
        let b = (pool_n.barrier_episodes() - b0) / steps as u64;
        assert_eq!(eng.barriers_per_token() as u64, b);
        if nth == 1 {
            eng.reset();
            eng.set_attn_check(true);
            for &t in &toks {
                eng.step(&pool_n, t);
            }
            let (fe2, fr2) = eng.take_attn_check().unwrap();
            fused_attn_err = (fe2 / fr2.max(1e-30)).sqrt();
        }
        match &fused_ref {
            None => {
                fused_ref = Some(lg);
                fused_barriers = b;
            }
            Some(want) => {
                assert_eq!(b, fused_barriers);
                for (s, (a, w)) in lg.iter().zip(want).enumerate() {
                    assert!(
                        same_bits(a, w),
                        "fattn_q8 {nth}t step {s} differs from 1 thread"
                    );
                }
            }
        }
    }
    // 3 attention layers x 2 fewer internal barriers per layer = 6 barriers saved!
    assert_eq!(
        fused_barriers + 2 * 3,
        tiled_barriers,
        "fattn_q8 must save 2 barriers per attention layer vs tiled kv8"
    );
    // Attention-level accuracy vs exact f32 ref must match tiled KV8 (no MoE routing tie-flip noise).
    assert!(
        fused_attn_err < 5e-3 && fused_attn_err <= tiled_attn_err * 1.25 + 5e-4,
        "fattn_q8 attn rel_L2 {fused_attn_err:.3e} worse than tiled kv8 {tiled_attn_err:.3e}"
    );
    // Step 0 (single token, no cache ambiguity) is bit-identical to tiled KV8.
    let fused_ref = fused_ref.unwrap();
    assert!(
        same_bits(&fused_ref[0], &tiled_logits[0]),
        "fattn_q8 step 0 should be bit-identical to tiled kv8"
    );

    // Batch invariance across chunk=128 boundary (pos 125..131 with rollback)
    let mut ver = Engine::with_options(
        &plan2,
        &ws2,
        cfg(false),
        EngineOptions {
            verify_lanes: 4,
            mtp: None,
            kv_type: Some(KvType::KV8),
        },
    )
    .unwrap();
    ver.set_attn_tiled_min_kv(0);
    ver.set_attn_fused(true);
    ver.set_attn_fused_min_kv(0, 0);
    ver.set_attn_fused_chunk(128);
    let mut p = 0usize;
    let mut it = 0usize;
    while p < steps {
        let n = (1 + (it * 3) % 4).min(steps - p);
        let m = 1 + (it * 5 + 1) % n;
        let mut batch: Vec<u32> = toks[p..p + n].to_vec();
        for (i, t) in batch.iter_mut().enumerate().skip(m) {
            *t = ((it * 19 + i * 7 + 1) % 64) as u32;
        }
        ver.verify(&pool2, &batch);
        for ln in 0..m {
            assert!(
                same_bits(ver.logits_lane(ln), &fused_ref[p + ln]),
                "fattn_q8 verify lane {ln} at pos {} differs from 1-lane step",
                p + ln
            );
        }
        ver.commit(m);
        p += m;
        it += 1;
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn hidden_tap_matches_trace_step_verify_and_prefill() {
    let (dir, path) = mcpm_paths("tap");
    let opt = mini_opts(&dir);
    let (plan, ws, pool) = mini_engine_parts(&path, &opt, 2);
    let de = plan.desc.n_embd;
    // Tap dense layer 0 and MoE layer 2 (out of 4 layers in the synthetic mini MiniCPM5 model).
    let tap_layers = [0usize, 2usize];

    // 1. step(): tapped_lane(0) must be bit-identical to Trace l_out-{0,2}.
    let mut eng = Engine::with_options(
        &plan,
        &ws,
        cfg(true),
        EngineOptions {
            verify_lanes: 4,
            ..Default::default()
        },
    )
    .unwrap();
    eng.set_hidden_tap(&tap_layers);
    eng.step(&pool, 5);
    let tr = eng.trace.as_ref().unwrap().take();
    let got_step = eng.tapped_lane(0).to_vec();
    assert_eq!(got_step.len(), tap_layers.len() * de);
    for (slot, &l) in tap_layers.iter().enumerate() {
        let want = &tr[&format!("l_out-{l}")];
        assert_eq!(
            &got_step[slot * de..(slot + 1) * de],
            want.as_slice(),
            "step tap mismatch at layer {l}"
        );
    }

    // 2. verify(): tapped_lane(ln) for 3 lanes must match sequential step() taps bit-for-bit.
    let seq_toks = [11u32, 17, 23];
    let mut seq_taps = Vec::new();
    for &t in &seq_toks {
        eng.step(&pool, t);
        seq_taps.push(eng.tapped_lane(0).to_vec());
    }
    eng.reset();
    eng.step(&pool, 5);
    eng.verify(&pool, &seq_toks);
    for (ln, want) in seq_taps.iter().enumerate() {
        assert_eq!(
            eng.tapped_lane(ln),
            want.as_slice(),
            "verify tap mismatch at lane {ln}"
        );
    }

    // 3. prefill(): tapped_prefill() must match Trace l_out-{0,2} for every prompt token.
    let mut eng_pf = Engine::new(&plan, &ws, cfg(true)).unwrap();
    eng_pf.set_hidden_tap(&tap_layers);
    let prompt = [5u32, 11, 17, 23, 31, 41];
    eng_pf.prefill(&pool, &prompt, 4);
    let pf_taps = eng_pf.tapped_prefill().to_vec();
    assert_eq!(pf_taps.len(), prompt.len() * tap_layers.len() * de);

    // Compare each token in the last ubatch (tokens 4..6) by taking Trace of a two-call prefill
    // (Trace keeps the first ubatch's allocation when the second ubatch is smaller, so take()
    // between chunks gives exact Trace for both chunks!).
    eng_pf.trace.as_ref().unwrap().take();
    eng_pf.reset();
    eng_pf.prefill(&pool, &prompt[..4], 4);
    let tr_ub0 = eng_pf.trace.as_ref().unwrap().take();
    eng_pf.prefill(&pool, &prompt[4..], 4);
    let tr_ub1 = eng_pf.trace.as_ref().unwrap().take();
    for (slot, &l) in tap_layers.iter().enumerate() {
        let ub0 = &tr_ub0[&format!("l_out-{l}")];
        let ub1 = &tr_ub1[&format!("l_out-{l}")];
        assert_eq!(ub0.len(), 4 * de);
        assert_eq!(ub1.len(), 2 * de);
        for tok in 0..4 {
            let got = &pf_taps[tok * tap_layers.len() * de + slot * de
                ..tok * tap_layers.len() * de + (slot + 1) * de];
            assert_eq!(
                got,
                &ub0[tok * de..(tok + 1) * de],
                "prefill multi-ubatch tap mismatch at tok {tok} layer {l}"
            );
        }
        for u in 0..2 {
            let tok = 4 + u;
            let got = &pf_taps[tok * tap_layers.len() * de + slot * de
                ..tok * tap_layers.len() * de + (slot + 1) * de];
            assert_eq!(
                got,
                &ub1[u * de..(u + 1) * de],
                "prefill multi-ubatch tap mismatch at tok {tok} layer {l}"
            );
        }
    }

    // Also verify single-ubatch prefill tap against Trace for all 6 tokens!
    eng_pf.reset();
    eng_pf.prefill(&pool, &prompt, 16);
    let pf_taps_all = eng_pf.tapped_prefill().to_vec();
    let tr_all = eng_pf.trace.as_ref().unwrap().take();
    for (slot, &l) in tap_layers.iter().enumerate() {
        let all_l = &tr_all[&format!("l_out-{l}")];
        assert_eq!(all_l.len(), prompt.len() * de);
        for tok in 0..prompt.len() {
            let got = &pf_taps_all[tok * tap_layers.len() * de + slot * de
                ..tok * tap_layers.len() * de + (slot + 1) * de];
            assert_eq!(
                got,
                &all_l[tok * de..(tok + 1) * de],
                "prefill single-ubatch tap mismatch at tok {tok} layer {l}"
            );
        }
    }

    // A suffix may start inside a microbatch and after a cached prefix.
    // Use the production path without Trace's fixed per-pass row capacity.
    let mut eng_pf = Engine::new(&plan, &ws, cfg(false)).unwrap();
    eng_pf.set_hidden_tap(&tap_layers);
    for state_only in [false, true] {
        eng_pf.reset();
        eng_pf.prefill_state_only(&pool, &prompt[..1], 2);
        eng_pf.prefill_tap_suffix(&pool, &prompt[1..], 2, state_only, 2);
        let suffix = eng_pf.tapped_prefill().to_vec();
        assert_eq!(eng_pf.pos(), prompt.len());
        eng_pf.reset();
        eng_pf.prefill_state_only(&pool, &prompt[..1], 2);
        eng_pf.prefill(&pool, &prompt[1..], 2);
        assert_eq!(suffix, eng_pf.tapped_prefill()[3 * tap_layers.len() * de..]);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64, y as f64);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa.sqrt() * bb.sqrt()).max(1e-30)
}

#[cfg(feature = "npu-prefill")]
fn argmax_id(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i)
        .unwrap()
}

/// Stage 4: Verify `oxe_pfg_unit_kq_f32` (packed 8x16 panels with F32-accumulated KQ + standard PV)
/// matches `oxe_dot_f16_tile_f32` (`max_abs < 1e-4`), avoids FP16 product overflow for no-QK-norm
/// outliers (`K=800, Q=200`), and stays enabled as `PfKernel::Pfg` on `minicpm5_moe`.
#[test]
fn minicpm5_pfg_kq_f32_matches_tiled_f32_and_avoids_overflow() {
    use crate::engine::pfattn::{GParams, PfAttn, PfKernel, PgMk, Scratch, Tile};

    let hd = 128usize;
    let group = 16usize;
    let nt = 4usize;
    let ncol = nt * group; // 64 columns
    let pos0 = 64usize;
    let n_ctx = 128usize;
    let rows = pos0 + nt;
    let scale = 1.0 / (hd as f32).sqrt();

    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_f = || -> f32 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((seed >> 40) as f32) * (2.0 / 16_777_216.0) - 1.0
    };

    // Build K [n_ctx, hd], V^T [hd, n_ctx], Q [ncol, hd] with no-QK-norm outlier channel
    // where K*Q = 800 * 200 = 160,000 > FP16 max (65,504)!
    let mut k_f32 = vec![0.0f32; n_ctx * hd];
    let mut vt_f32 = vec![0.0f32; hd * n_ctx];
    let mut q_f32 = vec![0.0f32; ncol * hd];
    for p in 0..rows {
        for d in 0..hd {
            k_f32[p * hd + d] = if p == 0 && d == 0 {
                800.0
            } else if p == 1 && d == 0 {
                -750.0
            } else {
                next_f() * 0.5
            };
            vt_f32[d * n_ctx + p] = next_f() * 0.5;
        }
    }
    for c in 0..ncol {
        for d in 0..hd {
            q_f32[c * hd + d] = if d == 0 && c % 4 == 0 {
                200.0
            } else if d == 0 && c % 4 == 1 {
                -180.0
            } else {
                next_f() * 0.5
            };
        }
    }
    let mut k16 = vec![0u16; n_ctx * hd];
    let mut vt16 = vec![0u16; hd * n_ctx];
    let mut q16 = vec![0u16; ncol * hd];
    unsafe {
        kernels_sys::ffi::oxe_f32_to_f16(k_f32.as_ptr(), k16.as_mut_ptr(), (n_ctx * hd) as i64);
        kernels_sys::ffi::oxe_f32_to_f16(vt_f32.as_ptr(), vt16.as_mut_ptr(), (hd * n_ctx) as i64);
        kernels_sys::ffi::oxe_f32_to_f16(q_f32.as_ptr(), q16.as_mut_ptr(), (ncol * hd) as i64);
    }

    // Reference 1: `oxe_dot_f16_tile_f32` KQ scores + exact F32 softmax & F32 PV (proves exact
    // F32 KQ/PV parity of `oxe_pfg_unit_kq_f32` within `< 1e-4` without FP16 PV rounding noise!).
    let tile = Tile {
        hd,
        ncol,
        group,
        pos0,
        scale,
        k: k16.as_ptr(),
        vt: vt16.as_ptr(),
        v_stride: n_ctx,
        n_ctx,
        q16: q16.as_ptr(),
    };
    let mut ref_s = vec![0.0f32; ncol * n_ctx];
    unsafe {
        kernels_sys::ffi::oxe_dot_f16_tile_f32(
            hd as i32,
            k16.as_ptr(),
            hd as i64,
            rows as i32,
            q16.as_ptr(),
            hd as i64,
            ncol as i32,
            ref_s.as_mut_ptr(),
            1,
            n_ctx as i64,
            std::ptr::null(),
        );
    }
    let mut ref_f32_out = vec![0.0f32; ncol * hd];
    let mut vt_deq = vec![0.0f32; hd * n_ctx];
    for d in 0..hd {
        for p in 0..rows {
            vt_deq[d * n_ctx + p] = oxn::tiles::half_to_f32(vt16[d * n_ctx + p]);
        }
    }
    for c in 0..ncol {
        let pos = pos0 + c / group;
        let mut mx = f32::NEG_INFINITY;
        for p in 0..=pos {
            mx = mx.max(ref_s[c * n_ctx + p] * scale);
        }
        let mut w = vec![0.0f32; pos + 1];
        let mut l = 0.0f32;
        for p in 0..=pos {
            let e = (ref_s[c * n_ctx + p] * scale - mx).exp();
            // Match FP16 P quantization of flash-attention-2
            let h = oxn::tiles::f32_to_half(e);
            let ef = oxn::tiles::half_to_f32(h);
            w[p] = ef;
            l += ef;
        }
        for d in 0..hd {
            let mut acc = 0.0f32;
            for p in 0..=pos {
                acc += vt_deq[d * n_ctx + p] * w[p];
            }
            ref_f32_out[c * hd + d] = acc / l;
        }
    }

    // Reference 2: `Tile::run_kq_f32(..., true)` (FA2 with FP16 PV)
    let mut fa2_scr = Scratch::new(ncol, hd);
    unsafe { tile.run_kq_f32(&mut fa2_scr, true) };

    // Both packings must keep the exact FP32 reduction order, including
    // across a chunk boundary. Only Ld1r selects the M2 widening kernel.
    for ch in [32, 128] {
        let run = |mk| {
            let gp = GParams::new(16, 32, ch, 16, mk).unwrap();
            let mut scr = Scratch::new_pfg(hd, group);
            // SAFETY: tile inputs cover all positions and columns. Scratch
            // holds one complete packed unit for this head and group.
            unsafe { tile.run_g_kq_f32(&mut scr, gp, None, true) };
            scr
        };
        let reference = run(PgMk::Elem);
        let actual = run(PgMk::Ld1r);
        for c in 0..ncol {
            for d in 0..hd {
                let v = actual.out(c)[d];
                assert!(v.is_finite());
                assert_eq!(
                    v.to_bits(),
                    reference.out(c)[d].to_bits(),
                    "ch={ch} col={c} d={d}"
                );
            }
        }
    }

    for mk in [PgMk::Ld1r, PgMk::Elem] {
        let gp = GParams::new(16, 32, 128, 16, mk).unwrap();
        let mut scr = Scratch::new_pfg(hd, group);
        unsafe { tile.run_g_kq_f32(&mut scr, gp, None, true) };
        let mut max_abs_f32 = 0.0f32;
        let mut max_abs_fa2 = 0.0f32;
        for c in 0..ncol {
            let got = scr.out(c);
            assert!(
                got.iter().all(|v| v.is_finite()),
                "pfg_kq_f32 ({mk:?}) produced non-finite at col {c}"
            );
            let want_fa2 = fa2_scr.out(c);
            for d in 0..hd {
                max_abs_f32 = max_abs_f32.max((got[d] - ref_f32_out[c * hd + d]).abs());
                max_abs_fa2 = max_abs_fa2.max((got[d] - want_fa2[d]).abs());
            }
        }
        assert!(
            max_abs_f32 < 1e-4,
            "pfg_kq_f32 ({mk:?}) max_abs {max_abs_f32} >= 1e-4 vs oxe_dot_f16_tile_f32"
        );
        assert!(
            max_abs_fa2 < 1e-3,
            "pfg_kq_f32 ({mk:?}) max_abs {max_abs_fa2} >= 1e-3 vs fa2 (fp16 PV)"
        );
    }

    // Engine integration: `minicpm5_moe` with `PfAttn::Pfg` keeps `PfKernel::Pfg` (not downgraded).
    let (dir, path) = mcpm_paths("pfg");
    let opt = mini_opts(&dir);
    let (plan, ws, pool) = mini_engine_parts(&path, &opt, 2);
    let mut eng = Engine::new(&plan, &ws, cfg(false)).unwrap();
    eng.set_pf_attn(PfAttn::Pfg);
    assert_eq!(eng.pf_attn_path().kernel, PfKernel::Pfg);
    let toks: Vec<u32> = (0..16).map(|i| (i * 5 + 1) % 64).collect();
    let got_tok = eng.prefill(&pool, &toks, 16).unwrap();
    assert_eq!(
        eng.prefill_ctx_bytes_allocated(),
        Some(eng.ctx_mem().prefill_per_thread)
    );
    let eng_ref = Engine::new(&plan, &ws, cfg(false)).unwrap();
    let ref_tok = eng_ref.prefill(&pool, &toks, 16).unwrap();
    assert_eq!(got_tok, ref_tok);

    // Wave 2B: on minicpm5_moe with n_ctx > 1024 and default PfAttn::Auto, Pfg activates
    // automatically above cut = 1024 (f16 KV, no trace), runs pfg units on a 1280-token prefill,
    // matches tiled prefill logits, and matches ctx_mem accounting; KV8 stays tiled for prefill
    // while enabling single-pass fattn_q8 by default above 4096.
    let cfg_2k = EngineConfig {
        n_ctx: 2048,
        logits: true,
        trace: false,
        profile: false,
    };
    let mut auto_pfg = Engine::new(&plan, &ws, cfg_2k.clone()).unwrap();
    assert_eq!(
        auto_pfg.pf_attn_path(),
        crate::engine::PfPath {
            kernel: PfKernel::Pfg,
            cut: crate::engine::pfattn::PFA_MINICPM5_AUTO_MIN_KV,
        }
    );
    let toks_1280: Vec<u32> = (0..1280).map(|i| ((i * 7 + 3) % 64) as u32).collect();
    auto_pfg.set_pf_check(Some(vec![1024, 1152, 1279]));
    let tok_pfg = auto_pfg.prefill(&pool, &toks_1280, 256).unwrap();
    let pfg_errs = auto_pfg.take_pf_check();
    let max_pfg_err = pfg_errs
        .iter()
        .map(|&(_, e2, r2)| (e2 / r2.max(1e-30)).sqrt())
        .fold(0.0f64, f64::max);
    assert!(
        max_pfg_err < 2e-3,
        "auto Pfg attention rel_L2 vs exact f32 ref too high: {max_pfg_err:.3e} ({pfg_errs:?})"
    );
    assert!(
        auto_pfg.pf_kernel_units().pfg > 0,
        "minicpm5_moe auto prefill beyond 1024 must execute pfg units"
    );
    assert_eq!(
        auto_pfg.prefill_ctx_bytes_allocated(),
        Some(auto_pfg.ctx_mem().prefill_per_thread)
    );
    let mut tiled_2k = Engine::new(&plan, &ws, cfg_2k.clone()).unwrap();
    tiled_2k.set_pf_attn(PfAttn::Tiled);
    let tok_tiled = tiled_2k.prefill(&pool, &toks_1280, 256).unwrap();
    let cos = cosine_sim(auto_pfg.logits(), tiled_2k.logits());
    assert_eq!(
        tok_pfg, tok_tiled,
        "auto Pfg top-1 mismatch vs tiled at 1280 (cos={cos:.6})"
    );
    assert!(
        cos > 0.99,
        "auto Pfg logits drifted from tiled at 1280 (cos={cos:.6})"
    );
    let kv8_eng = Engine::with_options(
        &plan,
        &ws,
        cfg_2k,
        EngineOptions {
            kv_type: Some(KvType::KV8),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(kv8_eng.pf_attn_path(), crate::engine::PfPath::TILED);
    assert!(
        kv8_eng.attn_fused(),
        "minicpm5_moe + KvType::KV8 should enable single-pass fattn_q8 by default"
    );
    assert_eq!(kv8_eng.attn_fused_min_kv(), (1024, 1024));
    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(feature = "npu-prefill")]
#[test]
fn minicpm5_npu_stage1_stage2_mixed_q4k_q6k_parity() {
    let dir = std::env::temp_dir().join(format!("oxe-minicpm5-npu-s12-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("minicpm5_mixed.gguf");
    mini_minicpm5_mixed_model(&path);
    let opt = mini_opts(&dir);
    let (plan, ws, pool) = mini_engine_parts(&path, &opt, 2);
    let toks: Vec<u32> = (0..64).map(|i| ((i * 13 + 7) % 64) as u32).collect();

    // Pure CPU reference (`prefill_ext` runs all 64 rows through the last Q6_K MoE layer too!)
    let cpu = Engine::new(&plan, &ws, cfg(false)).unwrap();
    let mut cpu_hid = Vec::new();
    let cpu_tok = cpu
        .prefill_ext(&pool, &toks, 64, Some(&mut cpu_hid))
        .unwrap();
    let cpu_logits = cpu.logits().to_vec();

    let run_arm = |caps: u32| -> (u32, Vec<f32>, crate::npu_prefill::Stats) {
        let mut eng = Engine::new(&plan, &ws, cfg(false)).unwrap();
        let backend: Box<dyn oxn::Backend> =
            Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, caps));
        eng.enable_npu_prefill(
            &gguf::Gguf::open(&path).unwrap(),
            &ws.info.model_sha256,
            backend,
            crate::npu_prefill::Config {
                pack_threads: 2,
                ..Default::default()
            },
            pool.cpus(),
        )
        .unwrap();
        let mut hid = Vec::new();
        let tok = eng.prefill_ext(&pool, &toks, 64, Some(&mut hid)).unwrap();
        let logits = eng.logits().to_vec();
        let st = eng.npu_prefill_stats().unwrap();
        // Verify decode step does NOT invoke NPU!
        eng.step(&pool, tok);
        let st_after = eng.npu_prefill_stats().unwrap();
        assert_eq!(st_after.calls, st.calls, "decode must not call dense NPU");
        assert_eq!(
            st_after.moe_calls, st.moe_calls,
            "decode must not call MoE NPU"
        );
        (tok, logits, st)
    };

    // Arm 1: Stage 1 only (W8 + attn_q+gate fusion + ffn_gate+up fusion + CPU+HMX split, no MoE)
    let (t1, l1, s1) = run_arm(0);
    let c1 = cosine_sim(&l1, &cpu_logits);
    assert_eq!(s1.weights_fmt, "w8");
    assert!(!s1.moe_enabled);
    assert!(s1.calls > 0 && s1.first_error.is_none());
    assert_eq!(t1, cpu_tok, "Stage 1 top-1 mismatch (cos={c1:.6})");
    assert!(c1 > 0.999, "Stage 1 cosine {c1:.6} <= 0.999");

    // Arm 2: Stage 2 legacy v0.4.1 skel (Q4_K MoE + hot tier, NO Q6_K cap -> Layer 2 CPU fallback!)
    let (t2, l2, s2) = run_arm(oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT);
    let c2 = cosine_sim(&l2, &cpu_logits);
    assert!(s2.moe_enabled && !s2.moe_q6k_supported);
    assert!(s2.moe_calls >= 1 && s2.first_error.is_none());
    assert_eq!(t2, cpu_tok, "Stage 2 legacy top-1 mismatch (cos={c2:.6})");
    assert!(c2 > 0.999, "Stage 2 legacy cosine {c2:.6} <= 0.999");

    // Arm 3: Stage 2 full (Q4_K + Q6_K MoE + shexp slot 0 + hot tier!)
    let (t3, l3, s3) =
        run_arm(oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT | oxn::MOE_CAP_Q6K_8X8);
    let c3 = cosine_sim(&l3, &cpu_logits);
    assert!(s3.moe_enabled && s3.moe_q6k_supported && s3.moe_slab_supported);
    assert!(s3.moe_hot_slots_per_layer > 0);
    assert!(
        s3.moe_calls >= 2,
        "both Q4_K and Q6_K layers must run on HMX"
    );
    assert!(s3.moe_zero_copy_experts > 0);
    assert!(s3.first_error.is_none());
    assert_eq!(t3, cpu_tok, "Stage 2 full top-1 mismatch (cos={c3:.6})");
    assert!(c3 > 0.999, "Stage 2 full cosine {c3:.6} <= 0.999");

    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(feature = "npu-prefill")]
#[test]
fn minicpm5_npu_stage3_dualpipe_causality_parity() {
    let dir = std::env::temp_dir().join(format!("oxe-minicpm5-npu-s3-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("minicpm5_mixed_dual.gguf");
    mini_minicpm5_mixed_model(&path);
    let opt = mini_opts(&dir);
    let (plan, ws, pool) = mini_engine_parts(&path, &opt, 2);
    let n = 256usize;
    let toks: Vec<u32> = (0..n).map(|i| ((i * 19 + 5) % 64) as u32).collect();
    let de = plan.desc.n_embd;

    // Pure CPU single-batch reference (capturing all 256 hidden rows + final logits!)
    let cpu = Engine::new(&plan, &ws, cfg(false)).unwrap();
    let mut cpu_hid = Vec::new();
    let cpu_tok = cpu
        .prefill_ext(&pool, &toks, 256, Some(&mut cpu_hid))
        .unwrap();
    let cpu_logits = cpu.logits().to_vec();

    // Stage 3 DualPipe (uA = [0..128), uB = [128..256)) on full Q4_K+Q6_K Emu!
    let mut dual = Engine::new(&plan, &ws, cfg(false)).unwrap();
    dual.set_dual_microbatch(Some(true));
    let backend: Box<dyn oxn::Backend> = Box::new(oxn::emu::Emu::with_moe_caps(
        8 << 20,
        1,
        oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT | oxn::MOE_CAP_Q6K_8X8,
    ));
    dual.enable_npu_prefill(
        &gguf::Gguf::open(&path).unwrap(),
        &ws.info.model_sha256,
        backend,
        crate::npu_prefill::Config {
            pack_threads: 2,
            ..Default::default()
        },
        pool.cpus(),
    )
    .unwrap();
    let mut dual_hid = Vec::new();
    let dual_tok = dual
        .prefill_ext(&pool, &toks, 256, Some(&mut dual_hid))
        .unwrap();
    let dual_logits = dual.logits().to_vec();
    let st = dual.npu_prefill_stats().unwrap();

    assert!(
        st.first_error.is_none(),
        "unexpected NPU error: {:?}",
        st.first_error
    );
    assert!(
        st.calls >= 12,
        "expected dense DualPipe calls, got {}",
        st.calls
    );
    assert!(
        st.moe_calls >= 4,
        "expected >=4 MoE calls (2 layers x uA/uB), got {}",
        st.moe_calls
    );
    assert!(st.moe_zero_copy_experts > 0);

    let logits_cos = cosine_sim(&dual_logits, &cpu_logits);
    assert_eq!(
        dual_tok,
        cpu_tok,
        "DualPipe top-1 mismatch (cos={logits_cos:.6}, dual={} cpu={})",
        argmax_id(&dual_logits),
        argmax_id(&cpu_logits)
    );
    assert!(
        logits_cos > 0.999,
        "DualPipe logits cosine {logits_cos:.6} <= 0.999"
    );

    // Verify strict causal KV parity across BOTH uA and uB:
    // 1. Compare DualPipe against pure CPU on mean hidden cosine (> 0.999) + final logits (> 0.999).
    let mut sum_cos_cpu = 0.0f64;
    for pos in 0..n {
        sum_cos_cpu += cosine_sim(
            &dual_hid[pos * de..(pos + 1) * de],
            &cpu_hid[pos * de..(pos + 1) * de],
        );
    }
    let mean_cos_cpu = sum_cos_cpu / n as f64;
    assert!(
        mean_cos_cpu > 0.999,
        "DualPipe mean hidden cosine vs CPU {mean_cos_cpu:.6} <= 0.999"
    );

    // 2. Compare DualPipe (uA + uB) vs sequential single-batch NPU (2x128 ubatches) on the exact
    // same W8+MoE Emu backend across ALL 256 positions: proves ZERO data-race or causal KV leakage!
    let mut seq_npu = Engine::new(&plan, &ws, cfg(false)).unwrap();
    let seq_be: Box<dyn oxn::Backend> = Box::new(oxn::emu::Emu::with_moe_caps(
        8 << 20,
        1,
        oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT | oxn::MOE_CAP_Q6K_8X8,
    ));
    seq_npu
        .enable_npu_prefill(
            &gguf::Gguf::open(&path).unwrap(),
            &ws.info.model_sha256,
            seq_be,
            crate::npu_prefill::Config {
                pack_threads: 2,
                ..Default::default()
            },
            pool.cpus(),
        )
        .unwrap();
    // ubatch=128 forces 2 sequential single-batch passes (n=128 < 256 -> non-DualPipe!).
    let mut seq_hid = Vec::new();
    let seq_tok = seq_npu
        .prefill_ext(&pool, &toks, 128, Some(&mut seq_hid))
        .unwrap();
    assert_eq!(
        dual_tok, seq_tok,
        "DualPipe vs sequential NPU top-1 mismatch"
    );
    let seq_logits_cos = cosine_sim(&dual_logits, seq_npu.logits());
    assert!(
        seq_logits_cos > 0.999,
        "DualPipe vs sequential NPU logits cosine {seq_logits_cos:.6} <= 0.999"
    );
    let mut sum_cos_seq = 0.0f64;
    for pos in 0..n {
        sum_cos_seq += cosine_sim(
            &dual_hid[pos * de..(pos + 1) * de],
            &seq_hid[pos * de..(pos + 1) * de],
        );
    }
    let mean_cos_seq = sum_cos_seq / n as f64;
    assert!(
        mean_cos_seq > 0.999,
        "DualPipe vs sequential NPU mean hidden cosine {mean_cos_seq:.6} <= 0.999"
    );
    for pos in [0usize, 63, 127, 128, 191, 255] {
        let c = cosine_sim(
            &dual_hid[pos * de..(pos + 1) * de],
            &seq_hid[pos * de..(pos + 1) * de],
        );
        assert!(
            c > 0.998,
            "DualPipe vs sequential NPU causality parity failed at pos {pos}: cosine {c:.6}"
        );
    }

    // 3. Bit-exact causal isolation check: mutating uB ([128..256)) MUST leave ALL uA ([0..128))
    // hidden states bit-identical — proves zero future-to-past KV leakage or double-buffer aliasing!
    let mut toks_mut = toks.clone();
    for t in &mut toks_mut[128..] {
        *t = (*t + 17) % 64;
    }
    let mut dual_mut = Engine::new(&plan, &ws, cfg(false)).unwrap();
    let mut_be: Box<dyn oxn::Backend> = Box::new(oxn::emu::Emu::with_moe_caps(
        8 << 20,
        1,
        oxn::MOE_CAP_FFN | oxn::MOE_CAP_PER_EXPERT_WSLOT | oxn::MOE_CAP_Q6K_8X8,
    ));
    dual_mut
        .enable_npu_prefill(
            &gguf::Gguf::open(&path).unwrap(),
            &ws.info.model_sha256,
            mut_be,
            crate::npu_prefill::Config {
                pack_threads: 2,
                ..Default::default()
            },
            pool.cpus(),
        )
        .unwrap();
    let mut mut_hid = Vec::new();
    let _ = dual_mut
        .prefill_ext(&pool, &toks_mut, 256, Some(&mut mut_hid))
        .unwrap();
    for pos in 0..128 {
        let a = &dual_hid[pos * de..(pos + 1) * de];
        let b = &mut_hid[pos * de..(pos + 1) * de];
        let same_bits = a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        assert!(
            same_bits,
            "DualPipe causal isolation violation at uA pos {pos}: mutating uB altered uA!"
        );
    }

    // Follow-up decode step after DualPipe prefill stays aligned and uses 0 NPU calls.
    let calls_before = st.calls;
    let moe_before = st.moe_calls;
    let cpu_next = cpu.step(&pool, cpu_tok);
    let dual_next = dual.step(&pool, dual_tok);
    let next_cos = cosine_sim(dual.logits(), cpu.logits());
    assert_eq!(dual_next, cpu_next, "post-DualPipe decode top-1 mismatch");
    assert!(
        next_cos > 0.999,
        "post-DualPipe decode cosine {next_cos:.6} <= 0.999"
    );
    let st_after = dual.npu_prefill_stats().unwrap();
    assert_eq!(st_after.calls, calls_before);
    assert_eq!(st_after.moe_calls, moe_before);

    std::fs::remove_dir_all(&dir).ok();
}

/// v0.5.2: T=1 `AttnCore + AttnOut` fusion saves 1 barrier per attention layer on both
/// `fattn_q8` / `fattn` and tiled `KV8` while staying 100% bit-identical to unfused across
/// 1..=4 threads, and T=1 unchunked LM-head matches `logits=true` / `logits=false` argmax.
#[test]
fn minicpm5_attn_core_out_fusion_bitwise_and_barrier_savings() {
    let (dir, path) = mcpm_paths("attnoutfuse");
    let opt = mini_opts(&dir);
    let toks: Vec<u32> = (0..24).map(|i| (i * 11 + 3) % 64).collect();

    for &(kv_type, attn_fused) in &[
        (KvType::KV8, true),
        (KvType::KV8, false),
        (KvType::F16, true),
    ] {
        // Reference: unfused AttnCore + AttnOut on 1 thread
        let (plan1, ws1, pool1) = mini_engine_parts(&path, &opt, 1);
        let n_att = plan1.desc.n_attention();
        let mut ref_eng = Engine::with_options(
            &plan1,
            &ws1,
            cfg(false),
            EngineOptions {
                verify_lanes: 1,
                mtp: None,
                kv_type: Some(kv_type),
            },
        )
        .unwrap();
        ref_eng.set_attn_tiled_min_kv(0);
        ref_eng.set_attn_fused(attn_fused);
        if attn_fused {
            ref_eng.set_attn_fused_min_kv(0, 0);
            ref_eng.set_attn_fused_chunk(128);
        }
        ref_eng.set_attn_out_fused(false);
        let b0 = pool1.barrier_episodes();
        let mut ref_logits = Vec::new();
        let mut ref_ids = Vec::new();
        for &t in &toks {
            ref_ids.push(ref_eng.step(&pool1, t));
            ref_logits.push(ref_eng.logits().to_vec());
        }
        let unfused_barriers = (pool1.barrier_episodes() - b0) / toks.len() as u64;
        assert_eq!(ref_eng.barriers_per_token() as u64, unfused_barriers);

        // Candidate: fused AttnCore + AttnOut across 1, 2, 3, 4 threads
        for nth in [1usize, 2, 3, 4] {
            let (plan_n, ws_n, pool_n) = mini_engine_parts(&path, &opt, nth);
            let mut eng = Engine::with_options(
                &plan_n,
                &ws_n,
                cfg(false),
                EngineOptions {
                    verify_lanes: 4,
                    mtp: None,
                    kv_type: Some(kv_type),
                },
            )
            .unwrap();
            eng.set_attn_tiled_min_kv(0);
            eng.set_attn_fused(attn_fused);
            if attn_fused {
                eng.set_attn_fused_min_kv(0, 0);
                eng.set_attn_fused_chunk(128);
            }
            assert!(eng.attn_out_fused());
            let b0 = pool_n.barrier_episodes();
            for (i, &t) in toks.iter().enumerate() {
                let got_id = eng.step(&pool_n, t);
                assert_eq!(
                    got_id, ref_ids[i],
                    "kv={kv_type:?} fused={attn_fused} nt={nth} step={i} argmax mismatch"
                );
                assert!(
                    same_bits(eng.logits(), &ref_logits[i]),
                    "kv={kv_type:?} fused={attn_fused} nt={nth} step={i} logits not bit-identical"
                );
            }
            let fused_barriers = (pool_n.barrier_episodes() - b0) / toks.len() as u64;
            assert_eq!(
                fused_barriers + n_att as u64,
                unfused_barriers,
                "kv={kv_type:?} fused={attn_fused} nt={nth}: must save {n_att} barriers/token"
            );
            assert_eq!(eng.barriers_per_token() as u64, fused_barriers);

            // Also verify greedy-only (`logits = false`) unchunked T=1 LM head gives identical IDs.
            let mut fast_cfg = cfg(false);
            fast_cfg.logits = false;
            let mut greedy = Engine::with_options(
                &plan_n,
                &ws_n,
                fast_cfg,
                EngineOptions {
                    verify_lanes: 1,
                    mtp: None,
                    kv_type: Some(kv_type),
                },
            )
            .unwrap();
            greedy.set_attn_tiled_min_kv(0);
            greedy.set_attn_fused(attn_fused);
            if attn_fused {
                greedy.set_attn_fused_min_kv(0, 0);
                greedy.set_attn_fused_chunk(128);
            }
            for (i, &t) in toks.iter().enumerate() {
                assert_eq!(
                    greedy.step(&pool_n, t),
                    ref_ids[i],
                    "greedy unchunked head mismatch kv={kv_type:?} fused={attn_fused} nt={nth} step={i}"
                );
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn diet_roundtrip_router_and_head() {
    let (dir, path) = mcpm_paths("diet");
    let out = dir.join("diet.gguf");
    crate::diet::pack(&path, &out, true, true).unwrap();
    let a = gguf::Gguf::open(&path).unwrap();
    let b = gguf::Gguf::open(&out).unwrap();
    for t in &a.header.tensors {
        let u = b.header.tensor(&t.name).unwrap();
        assert_eq!(t.shape, u.shape);
        if t.name.ends_with(".ffn_gate_inp.weight") {
            assert_eq!(u.ty, GgmlType::Q8_0)
        } else if t.name == "output.weight" || t.name.ends_with(".ffn_down_exps.weight") {
            assert_eq!(u.ty, GgmlType::Q4_K)
        } else {
            assert_eq!(a.tensor_data(t), b.tensor_data(u));
            continue;
        }
        if !cfg!(target_arch = "aarch64") {
            continue;
        }
        let mut x = vec![0.; t.elements() as usize];
        let mut y = x.clone();
        if t.ty == GgmlType::F32 {
            for (v, s) in x.iter_mut().zip(a.tensor_data(t).as_chunks::<4>().0) {
                *v = f32::from_le_bytes(*s)
            }
        } else {
            kernels_sys::dequantize_row(kernels_sys::QType::Q6K, a.tensor_data(t), &mut x)
        }
        kernels_sys::dequantize_row(crate::desc::qtype(u.ty).unwrap(), b.tensor_data(u), &mut y);
        let cosine = dot(&x, &y) / (dot(&x, &x) * dot(&y, &y)).sqrt();
        assert!(cosine >= 0.995, "{} cosine {cosine}", t.name);
    }
    if cfg!(target_arch = "aarch64") {
        let (plan, ws, pool) = mini_engine_parts(&out, &mini_opts(&dir), 2);
        let eng = Engine::new(&plan, &ws, cfg(false)).unwrap();
        eng.prefill(&pool, &[3; 16], 16).unwrap();
        eng.step(&pool, 4);
        assert!(eng.logits().iter().all(|v| v.is_finite()));
    }
    std::fs::remove_dir_all(dir).unwrap();
}
