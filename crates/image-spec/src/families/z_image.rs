use super::*;
pub(super) fn declare(s: &mut ImageSpec) {
    let (h, c) = (s.hidden, s.text.context_width);
    let ada = h.min(256);
    let mid = h.min(1024);
    s.linear(ImageInput, "all_x_embedder.2-1", h, 64, true);
    s.add(Normalization, "cap_embedder.0.weight", [c]);
    s.linear(TextInput, "cap_embedder.1", h, c, true);
    s.linear(Time, "t_embedder.mlp.0", mid, 256, true);
    s.linear(Time, "t_embedder.mlp.2", ada, mid, true);
    for token in ["cap_pad_token", "x_pad_token"] {
        s.add(Embedding, token, [1, h]);
    }
    for (stack, count) in [
        ("noise_refiner", 2),
        ("context_refiner", 2),
        ("layers", s.blocks),
    ] {
        for i in 0..count {
            let p = format!("{stack}.{i}");
            if stack != "context_refiner" {
                s.linear(
                    Modulation,
                    &format!("{p}.adaLN_modulation.0"),
                    4 * h,
                    ada,
                    true,
                );
            }
            ideogram46::block(s, &p);
        }
    }
    s.linear(
        Modulation,
        "all_final_layer.2-1.adaLN_modulation.1",
        h,
        ada,
        true,
    );
    s.linear(Output, "all_final_layer.2-1.linear", 64, h, true);
}
