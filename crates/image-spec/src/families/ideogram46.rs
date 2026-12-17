use super::*;
pub(super) fn declare(s: &mut ImageSpec) {
    let (h, c) = (s.hidden, s.text.context_width);
    let ada = h.min(512);
    s.linear(ImageInput, "input_proj", h, 128, true);
    s.linear(ImageInput, "ref_latent_proj", h, 512, true);
    s.add(Normalization, "llm_cond_norm.weight", [c]);
    s.linear(TextInput, "llm_cond_proj", h, c, true);
    for name in ["embed_image_indicator", "reference_latent_indicator"] {
        s.add(Embedding, format!("{name}.weight"), [2, h]);
    }
    for name in ["t_embedding.mlp_in", "t_embedding.mlp_out"] {
        s.linear(Time, name, h, h, true);
    }
    s.linear(Modulation, "adaln_proj", ada, h, true);
    for i in 0..s.blocks {
        let p = format!("layers.{i}");
        s.linear(
            Modulation,
            &format!("{p}.adaln_modulation"),
            4 * h,
            ada,
            true,
        );
        block(s, &p);
    }
    s.linear(Modulation, "final_layer.adaln_modulation", h, ada, true);
    s.linear(Output, "final_layer.linear", 128, h, true);
}
pub(super) fn block(s: &mut ImageSpec, p: &str) {
    let (h, m) = (s.hidden, s.intermediate);
    s.projection(
        &format!("{p}.attention.qkv"),
        ["q", "k", "v"].map(|a| format!("{p}.attention.to_{a}")),
        false,
    );
    s.linear(AttentionOutput, &format!("{p}.attention.o"), h, h, false)
        .alias(format!("{p}.attention.to_out.0.weight"));
    for n in ["q", "k"] {
        s.add(
            Normalization,
            format!("{p}.attention.norm_{n}.weight"),
            [s.head_dim],
        );
    }
    for n in [
        "attention_norm1",
        "attention_norm2",
        "ffn_norm1",
        "ffn_norm2",
    ] {
        s.add(Normalization, format!("{p}.{n}.weight"), [h]);
    }
    s.linear(
        GateUp,
        &format!("{p}.feed_forward.gate_up"),
        2 * m,
        h,
        false,
    )
    .pieces(
        ["w1", "w3"].map(|w| format!("{p}.feed_forward.{w}.weight")),
        m,
    );
    s.linear(MlpOutput, &format!("{p}.feed_forward.w2"), h, m, false);
}
