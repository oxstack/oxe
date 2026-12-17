//! Fixed registers keep activation storage independent of block count.
//! X/T hold image/text, A/B scratch, P/R modulation, F parallel MLP.
use super::*;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reg {
    X,
    T,
    A,
    B,
    P,
    R,
    F,
    Time,
    J,
}
use Reg::*;
#[derive(Clone, Copy, Debug)]
pub enum Layout {
    SpatialFirst,
    ChannelFirst,
    Packed,
    Centered,
}
#[derive(Clone, Copy, Debug)]
pub enum Attention {
    SelfOnly,
    Joint,
    Cross,
}
#[derive(Clone, Copy, Debug)]
pub enum Input {
    TimeStep,
    Guidance,
    Pooled,
}
#[derive(Clone, Debug)]
pub enum Embedding {
    Project(Input, String, String),
    Pad(Reg, String, usize),
    Activate,
}
#[derive(Clone, Copy, Debug)]
pub enum Join {
    Tokens,
    Qkv,
    Features,
}
#[derive(Clone, Debug)]
pub enum Op {
    Patchify(Layout),
    /// Source, destination and logical projection path (without suffix).
    Linear(Reg, Reg, String),
    Embed(Embedding),
    Norm(Reg, Reg, String, f64),
    Modulate {
        src: Reg,
        dst: Reg,
        params: Reg,
        offset: usize,
        scale_only: bool,
    },
    QkNorm(Reg, [String; 2], f64),
    Rope {
        reg: Reg,
        positions: Reg,
        axes: [usize; 4],
        theta: f32,
    },
    /// Self and joint use packed QKV. Cross takes Q and packed KV from
    /// independent projections. The query register receives the output.
    Attention(Attention, Reg, Reg),
    Mlp {
        reg: Reg,
        gated: bool,
        qkv: Option<Reg>,
    },
    Residual(Reg, Reg, Option<(Reg, usize, bool)>),
    StreamConcat(Reg, Reg, Reg, Join),
    StreamSplit(Reg, Reg, Reg),
    FinalLayer(String, String, bool),
    Scheduler {
        reverse: bool,
    },
}
use Op::*;
fn modulation(src: Reg, dst: Reg, params: Reg, offset: usize, scale_only: bool) -> Op {
    Modulate {
        src,
        dst,
        params,
        offset,
        scale_only,
    }
}
fn refiner(ops: &mut Vec<Op>, p: String, x: Reg, conditioned: bool, d: usize) {
    if conditioned {
        ops.push(Linear(Time, P, format!("{p}.adaLN_modulation.0")));
    }
    for (i, kind) in ["attention", "ffn"].iter().enumerate() {
        ops.push(Norm(x, A, format!("{p}.{kind}_norm1.weight"), 1e-5));
        if conditioned {
            ops.push(modulation(A, A, P, i * 2, true));
        }
        if i == 0 {
            ops.extend([
                Linear(A, A, format!("{p}.attention.qkv")),
                QkNorm(
                    A,
                    ["q", "k"].map(|n| format!("{p}.attention.norm_{n}.weight")),
                    1e-5,
                ),
                Rope {
                    reg: A,
                    positions: x,
                    axes: [d / 4, d * 3 / 8, d * 3 / 8, 0],
                    theta: 256.,
                },
                Attention(self::Attention::SelfOnly, A, A),
                Linear(A, A, format!("{p}.attention.o")),
            ]);
        } else {
            ops.extend([
                Linear(A, A, format!("{p}.feed_forward.gate_up")),
                Mlp {
                    reg: A,
                    gated: true,
                    qkv: None,
                },
                Linear(A, A, format!("{p}.feed_forward.w2")),
            ]);
        }
        ops.extend([
            Norm(A, A, format!("{p}.{kind}_norm2.weight"), 1e-5),
            Residual(x, A, conditioned.then_some((P, i * 2 + 1, true))),
        ]);
    }
}
fn scales(p: &str) -> [String; 2] {
    ["query", "key"].map(|n| format!("{p}.norm.{n}_norm.scale"))
}
pub(super) fn compile(s: &ArchitectureSpec) -> Result<Vec<Op>> {
    let d = s.head_dim as usize;
    if s.variant == Variant::ZImageTurbo {
        let mut ops = vec![
            Patchify(Layout::SpatialFirst),
            Embed(Embedding::Project(
                Input::TimeStep,
                "t_embedder.mlp.0".into(),
                "t_embedder.mlp.2".into(),
            )),
            Linear(X, X, "all_x_embedder.2-1".into()),
            Norm(T, T, "cap_embedder.0.weight".into(), 1e-5),
            Linear(T, T, "cap_embedder.1".into()),
            Embed(Embedding::Pad(T, "cap_pad_token".into(), 32)),
            Embed(Embedding::Pad(X, "x_pad_token".into(), 32)),
        ];
        for i in 0..2 {
            refiner(&mut ops, format!("noise_refiner.{i}"), X, true, d);
            refiner(&mut ops, format!("context_refiner.{i}"), T, false, d);
        }
        ops.push(StreamConcat(X, T, X, Join::Tokens));
        for i in 0..s.blocks {
            refiner(&mut ops, format!("layers.{i}"), X, true, d);
        }
        ops.extend([
            Embed(Embedding::Activate),
            FinalLayer(
                "all_final_layer.2-1.adaLN_modulation.1".into(),
                "all_final_layer.2-1.linear".into(),
                true,
            ),
            Scheduler { reverse: true },
        ]);
        return Ok(ops);
    }
    let (layout, axes, theta) = match s.variant {
        Variant::Klein4B => (Layout::Packed, [d / 4; 4], 2000.),
        Variant::QwenImage => (Layout::Centered, [d / 8, 7 * d / 16, 7 * d / 16, 0], 10000.),
        Variant::Schnell | Variant::Dev => (
            Layout::ChannelFirst,
            [d / 8, 7 * d / 16, 7 * d / 16, 0],
            10000.,
        ),
        _ => return Err("unsupported DiT profile".into()),
    };
    let klein = s.variant == Variant::Klein4B;
    let qwen = s.variant == Variant::QwenImage;
    let rope = |reg, positions| Rope {
        reg,
        positions,
        axes,
        theta,
    };
    let embed = |input, p: &str| {
        Embed(Embedding::Project(
            input,
            format!("{p}.in_layer"),
            format!("{p}.out_layer"),
        ))
    };
    let mut ops = vec![Patchify(layout)];
    if qwen {
        ops.extend([
            Norm(T, T, "txt_norm.weight".into(), 1e-6),
            Embed(Embedding::Project(
                Input::TimeStep,
                "time_text_embed.timestep_embedder.linear_1".into(),
                "time_text_embed.timestep_embedder.linear_2".into(),
            )),
        ]);
    } else {
        ops.push(embed(Input::TimeStep, "time_in"));
    }
    if s.variant == Variant::Dev {
        ops.push(embed(Input::Guidance, "guidance_in"));
    }
    if s.text.pooled_width.is_some() {
        ops.push(embed(Input::Pooled, "vector_in"));
    }
    ops.extend([
        Embed(Embedding::Activate),
        Linear(T, T, "txt_in".into()),
        Linear(X, X, "img_in".into()),
    ]);
    let streams = [("txt", T, B, R), ("img", X, A, P)];
    if klein {
        for (name, _, _, params) in streams {
            ops.push(Linear(
                Time,
                params,
                format!("double_stream_modulation_{name}.lin"),
            ));
        }
    }
    for i in 0..s.blocks {
        let block = format!("transformer_blocks.{i}");
        for (name, x, a, b) in streams {
            let p = format!("double_blocks.{i}.{name}");
            let (params, qkv, norm) = if qwen {
                let (proj, add) = if name == "txt" {
                    ("add_qkv_proj", "added_")
                } else {
                    ("qkv", "")
                };
                (
                    format!("{block}.{name}_mod.1"),
                    format!("{block}.attn.{proj}"),
                    ["q", "k"].map(|n| format!("{block}.attn.norm_{add}{n}.weight")),
                )
            } else {
                (
                    format!("{p}_mod.lin"),
                    format!("{p}_attn.qkv"),
                    scales(&format!("{p}_attn")),
                )
            };
            if !klein {
                ops.push(Linear(Time, b, params));
            }
            ops.extend([
                modulation(x, a, b, 0, false),
                Linear(a, a, qkv),
                QkNorm(a, norm, 1e-6),
                rope(a, x),
            ]);
        }
        ops.extend([
            StreamConcat(B, A, J, Join::Qkv),
            Attention(self::Attention::Joint, J, J),
            StreamSplit(J, B, A),
        ]);
        for (name, x, a, b) in streams {
            let (proj, up, down) = if qwen {
                let out = if name == "txt" {
                    "to_add_out"
                } else {
                    "to_out.0"
                };
                (
                    format!("{block}.attn.{out}"),
                    format!("{block}.{name}_mlp.net.0.proj"),
                    format!("{block}.{name}_mlp.net.2"),
                )
            } else {
                let p = format!("double_blocks.{i}.{name}");
                (
                    format!("{p}_attn.proj"),
                    format!("{p}_mlp.0"),
                    format!("{p}_mlp.2"),
                )
            };
            ops.extend([
                Linear(a, a, proj),
                Residual(x, a, Some((b, 2, false))),
                modulation(x, a, b, 3, false),
                Linear(a, a, up),
                Mlp {
                    reg: a,
                    gated: klein,
                    qkv: None,
                },
                Linear(a, a, down),
                Residual(x, a, Some((b, 5, false))),
            ]);
        }
    }
    if s.single_blocks > 0 {
        ops.push(StreamConcat(T, X, X, Join::Tokens));
        if klein {
            ops.push(Linear(Time, P, "single_stream_modulation.lin".into()));
        }
        for i in 0..s.single_blocks {
            let p = format!("single_blocks.{i}");
            if !klein {
                ops.push(Linear(Time, P, format!("{p}.modulation.lin")));
            }
            ops.extend([
                modulation(X, A, P, 0, false),
                Linear(A, F, format!("{p}.linear1")),
                Mlp {
                    reg: F,
                    gated: klein,
                    qkv: Some(A),
                },
                QkNorm(A, scales(&p), 1e-6),
                rope(A, X),
                Attention(self::Attention::SelfOnly, A, A),
                StreamConcat(A, F, A, Join::Features),
                Linear(A, A, format!("{p}.linear2")),
                Residual(X, A, Some((P, 2, false))),
            ]);
        }
        ops.push(StreamSplit(X, T, X));
    }
    let (params, out) = if qwen {
        ("norm_out.linear", "proj_out")
    } else {
        ("final_layer.adaLN_modulation.1", "final_layer.linear")
    };
    ops.extend([
        FinalLayer(params.into(), out.into(), false),
        Scheduler { reverse: false },
    ]);
    Ok(ops)
}
