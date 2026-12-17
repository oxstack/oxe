use super::*;

pub(super) fn declare(s: &mut ImageSpec) {
    let h = s.hidden;
    for stream in ["img", "txt"] {
        let p = format!("double_stream_modulation_{stream}");
        s.linear(Modulation, &format!("{p}.lin"), 6 * h, h, false)
            .alias(format!("{p}.linear.weight"));
    }
    s.linear(Modulation, "single_stream_modulation.lin", 3 * h, h, false)
        .alias("single_stream_modulation.linear.weight");
    streams(s, false);
}

impl ImageSpec {
    // The two FLUX generations use native BFL names or Diffusers names.
    // These are shape mappings only. Row permutations remain a loader concern.
    fn flux_linear(
        &mut self,
        role: Role,
        native: &str,
        diffusers: &str,
        out: u64,
        input: u64,
    ) -> &mut TensorSpec {
        if self.family == Family::Flux1 {
            self.add(Bias, format!("{native}.bias"), [out])
                .alias(format!("{diffusers}.bias"));
        }
        self.linear(role, native, out, input, false)
            .alias(format!("{diffusers}.weight"))
    }
    pub(super) fn embedding(&mut self, role: Role, native: &str, diffusers: &str, input: u64) {
        let root = if self.family == Family::Flux1 {
            "time_text_embed"
        } else {
            "time_guidance_embed"
        };
        for (suffix, n, width) in [("in_layer", 1, input), ("out_layer", 2, self.hidden)] {
            self.flux_linear(
                role.clone(),
                &format!("{native}.{suffix}"),
                &format!("{root}.{diffusers}.linear_{n}"),
                self.hidden,
                width,
            );
        }
    }
}

/// FLUX.1 has biases, per-block modulation and an ungated MLP.
pub(super) fn streams(s: &mut ImageSpec, first: bool) {
    let (h, m, hd) = (s.hidden, s.intermediate, s.head_dim);
    let expanded = if first { m } else { 2 * m };
    s.flux_linear(ImageInput, "img_in", "x_embedder", h, s.vae.packed_width);
    s.flux_linear(
        TextInput,
        "txt_in",
        "context_embedder",
        h,
        s.text.context_width,
    );
    s.embedding(Time, "time_in", "timestep_embedder", 256);
    s.flux_linear(
        Modulation,
        "final_layer.adaLN_modulation.1",
        "norm_out.linear",
        2 * h,
        h,
    );
    s.flux_linear(
        Output,
        "final_layer.linear",
        "proj_out",
        s.vae.packed_width,
        h,
    );
    for i in 0..s.blocks {
        let d = format!("transformer_blocks.{i}");
        for (stream, ctx, added, out) in [
            ("img", "", "", "to_out.0"),
            ("txt", "_context", "added_", "to_add_out"),
        ] {
            let p = format!("double_blocks.{i}.{stream}");
            if first {
                s.flux_linear(
                    Modulation,
                    &format!("{p}_mod.lin"),
                    &format!("{d}.norm1{ctx}.linear"),
                    6 * h,
                    h,
                );
            }
            let pieces = ["q", "k", "v"].map(|a| {
                if stream == "img" {
                    format!("{d}.attn.to_{a}")
                } else {
                    format!("{d}.attn.add_{a}_proj")
                }
            });
            s.projection(&format!("{p}_attn.qkv"), pieces, first);
            s.flux_linear(
                AttentionOutput,
                &format!("{p}_attn.proj"),
                &format!("{d}.attn.{out}"),
                h,
                h,
            );
            for (n, a) in [("query", "q"), ("key", "k")] {
                s.add(Normalization, format!("{p}_attn.norm.{n}_norm.scale"), [hd])
                    .alias(format!("{d}.attn.norm_{added}{a}.weight"));
            }
            let (up, down) = if first {
                ("net.0.proj", "net.2")
            } else {
                ("linear_in", "linear_out")
            };
            let mlp = s.flux_linear(
                if first { MlpInput } else { GateUp },
                &format!("{p}_mlp.0"),
                &format!("{d}.ff{ctx}.{up}"),
                expanded,
                h,
            );
            if !first {
                mlp.pieces(
                    ["gate", "up"].map(|a| format!("{p}_mlp.{a}_proj.weight")),
                    m,
                );
            }
            s.flux_linear(
                MlpOutput,
                &format!("{p}_mlp.2"),
                &format!("{d}.ff{ctx}.{down}"),
                h,
                m,
            );
        }
    }
    for i in 0..s.single_blocks {
        let p = format!("single_blocks.{i}");
        let d = format!("single_transformer_blocks.{i}");
        if first {
            s.flux_linear(
                Modulation,
                &format!("{p}.modulation.lin"),
                &format!("{d}.norm.linear"),
                3 * h,
                h,
            );
            for suffix in ["bias", "weight"] {
                let shape = |n| {
                    if suffix == "bias" {
                        vec![n]
                    } else {
                        vec![n, h]
                    }
                };
                let role = if suffix == "bias" { Bias } else { MlpInput };
                let t = s.add(role, format!("{p}.linear1.{suffix}"), shape(3 * h + m));
                for (part, rows) in [
                    ("attn.to_q", h),
                    ("attn.to_k", h),
                    ("attn.to_v", h),
                    ("proj_mlp", m),
                ] {
                    t.split.push(Mapping {
                        name: format!("{d}.{part}.{suffix}"),
                        shape: shape(rows),
                    });
                }
            }
        } else {
            s.flux_linear(
                MlpInput,
                &format!("{p}.linear1"),
                &format!("{d}.attn.to_qkv_mlp_proj"),
                3 * h + expanded,
                h,
            );
        }
        let out = if first { "proj_out" } else { "attn.to_out" };
        s.flux_linear(
            MlpOutput,
            &format!("{p}.linear2"),
            &format!("{d}.{out}"),
            h,
            h + m,
        );
        for (n, a) in [("query", "q"), ("key", "k")] {
            s.add(Normalization, format!("{p}.norm.{n}_norm.scale"), [hd])
                .alias(format!("{d}.attn.norm_{a}.weight"));
        }
    }
}
