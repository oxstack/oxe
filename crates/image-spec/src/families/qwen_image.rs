use super::*;
pub(super) fn declare(s: &mut ImageSpec) {
    let (h, c, m) = (s.hidden, s.text.context_width, s.intermediate);
    s.linear(ImageInput, "img_in", h, 64, true);
    s.add(Normalization, "txt_norm.weight", [c]);
    s.linear(TextInput, "txt_in", h, c, true);
    s.linear(
        Time,
        "time_text_embed.timestep_embedder.linear_1",
        h,
        256,
        true,
    );
    s.linear(
        Time,
        "time_text_embed.timestep_embedder.linear_2",
        h,
        h,
        true,
    );
    for i in 0..s.blocks {
        let p = format!("transformer_blocks.{i}");
        for stream in ["img", "txt"] {
            s.linear(Modulation, &format!("{p}.{stream}_mod.1"), 6 * h, h, true);
            s.linear(
                MlpInput,
                &format!("{p}.{stream}_mlp.net.0.proj"),
                m,
                h,
                true,
            );
            s.linear(MlpOutput, &format!("{p}.{stream}_mlp.net.2"), h, m, true);
        }
        for n in ["q", "k", "added_q", "added_k"] {
            s.add(
                Normalization,
                format!("{p}.attn.norm_{n}.weight"),
                [s.head_dim],
            );
        }
        s.projection(
            &format!("{p}.attn.qkv"),
            ["q", "k", "v"].map(|a| format!("{p}.attn.to_{a}")),
            true,
        );
        s.projection(
            &format!("{p}.attn.add_qkv_proj"),
            ["q", "k", "v"].map(|a| format!("{p}.attn.add_{a}_proj")),
            true,
        );
        for out in ["to_out.0", "to_add_out"] {
            s.linear(AttentionOutput, &format!("{p}.attn.{out}"), h, h, true);
        }
    }
    s.linear(Modulation, "norm_out.linear", 2 * h, h, true);
    s.linear(Output, "proj_out", 64, h, true);
}
