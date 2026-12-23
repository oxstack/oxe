//! Opt-in 512-token Klein graph, with a single readback after the final block.
use crate::{
    config::Qwen3Config,
    cpu::rope_tables,
    encoder::{Encoder, Timings},
    prompt::Encoded,
    weights::Kind,
};
use oxn::linear::WeightRows;
use std::time::Instant;

pub(super) fn encode(
    enc: &Encoder<'_, '_>,
    e: &Encoded,
) -> Result<(Vec<f32>, Timings, serde_json::Value), String> {
    let start = Instant::now();
    let w = enc.w;
    let c = &w.cfg;
    if *c != Qwen3Config::qwen3_4b()
        || e.tokens.len() != 512
        || e.mask.len() != 512
        || e.mask.iter().enumerate().any(|(i, &m)| m != (i < e.n_real))
        || enc.spec.out_layers.len() > 3
    {
        return Err(
            "Adreno requires Qwen3-4B, 512 right-padded tokens and up to three taps".into(),
        );
    }
    let mut x = vec![0.; 512 * c.hidden];
    for (&id, row) in e.tokens.iter().zip(x.chunks_exact_mut(c.hidden)) {
        w.embd.read_row(id as usize, row)?;
    }
    let embed_s = start.elapsed().as_secs_f64();
    let (cos, sin) = rope_tables(512, 128, c.rope_theta);
    let mut gpu = oxe_gpu::te::Klein::new(&x, e.n_real, &cos, &sin)?;
    let layers = enc.spec.layers_needed();
    for (l, lw) in w.layers[..layers].iter().enumerate() {
        gpu.layer(
            [&lw.attn_norm, &lw.q_norm, &lw.k_norm, &lw.ffn_norm],
            enc.spec.out_layers.contains(&(l + 1)),
            |i, r, row| lw.mat(Kind::ALL[i]).read_row(r, row),
        )?;
    }
    let stats = serde_json::json!({"submits":gpu.submits,"peak_submit_ms":gpu.peak_ms});
    let taps = gpu.finish()?;
    let dim = enc.spec.ctx_dim(c);
    let mut out = vec![0.; 512 * dim];
    for (slot, tap) in taps.chunks_exact(x.len()).enumerate() {
        for (dst, src) in out.chunks_exact_mut(dim).zip(tap.chunks_exact(c.hidden)) {
            dst[slot * c.hidden..][..c.hidden].copy_from_slice(src);
        }
    }
    Ok((
        out,
        Timings {
            embed_s,
            total_s: start.elapsed().as_secs_f64(),
            layers,
            ..Default::default()
        },
        stats,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::KleinSpec,
        encoder::{CpuLinears, CpuMode},
        prompt,
        weights::TeWeights,
    };
    fn compare(out_layers: Vec<usize>) {
        let path = std::path::Path::new("../../target/qwen.gguf");
        let mut spec = KleinSpec::klein();
        spec.out_layers = out_layers;
        let tok = tokenizer::Tokenizer::from_gguf(path).unwrap();
        let e = prompt::klein_tokens(&tok, &spec, "A red kite above a green field").unwrap();
        let g = gguf::Gguf::open(path).unwrap();
        let w = TeWeights::from_gguf(&g, spec.layers_needed()).unwrap();
        let enc = Encoder::new(&w, spec, 8).unwrap();
        let (a, t, stats) = encode(&enc, &e).unwrap();
        eprintln!(
            "layers={} real={} gpu={} {stats}",
            t.layers, e.n_real, t.total_s
        );
        let (b, t) = enc
            .encode(
                &CpuLinears {
                    w: &w,
                    threads: 8,
                    mode: CpuMode::F32,
                },
                &e,
            )
            .unwrap();
        let dot = |x: &[f32], y: &[f32]| {
            x.iter()
                .zip(y)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum::<f64>()
        };
        let cosine = dot(&a, &b) / (dot(&a, &a) * dot(&b, &b)).sqrt();
        eprintln!("cpu={} cosine={cosine}", t.total_s);
        assert!(cosine >= 0.999);
    }
    #[test]
    #[ignore = "requires Adreno and Qwen3-4B Q8_0"]
    fn single_layer() {
        compare(vec![1]);
    }
    #[test]
    #[ignore = "run only after single_layer"]
    fn full_graph() {
        compare(vec![9, 18, 27]);
    }
}
