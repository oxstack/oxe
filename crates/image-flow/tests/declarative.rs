//! Independent token-at-a-time FP32 oracle. No image-dit arithmetic or file reads.
use image_flow::declarative::{euler, Runner, Step};
use image_spec::{families, ExecutionStatus, ImageSpec, Role, Variant};
use std::{collections::HashMap, fs, path::Path};
type Row = Vec<f32>;
type Batch = Vec<Row>;
const H: usize = 128;
type State = HashMap<String, Row>;

fn values(n: usize, seed: &mut u32) -> Row {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (*seed as i32 as f32) / (i32::MAX as f32)
        })
        .collect()
}
fn fixture(spec: &ImageSpec) -> State {
    let mut seed = 42;
    spec.tensors
        .iter()
        .map(|t| {
            let n = t.primary.shape.iter().product::<u64>() as usize;
            let mut row = values(n, &mut seed);
            for v in &mut row {
                *v = match t.role {
                    Role::Normalization => 1. + 0.1 * *v,
                    Role::Bias | Role::Embedding => 0.15 * *v,
                    _ => 0.03 * *v,
                }
            }
            (t.primary.name.clone(), row)
        })
        .collect()
}
fn save(path: &Path, spec: &ImageSpec, w: &State) {
    let mut header = serde_json::json!({});
    let mut bytes = Vec::new();
    for t in &spec.tensors {
        let Some(v) = w.get(&t.primary.name) else {
            continue;
        };
        let mut offset = 0;
        let mut append = |name: &str, shape: &[u64]| {
            let start = bytes.len();
            let count = shape.iter().product::<u64>() as usize;
            let piece = &v[offset..offset + count];
            let swap = if name.starts_with("norm_out.linear.") {
                count / 2
            } else {
                0
            };
            for x in piece[swap..].iter().chain(&piece[..swap]) {
                bytes.extend(x.to_le_bytes())
            }
            offset += count;
            header[name] =
                serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,bytes.len()]});
        };
        if t.split.is_empty() {
            append(
                t.aliases.first().unwrap_or(&t.primary.name),
                &t.primary.shape,
            )
        } else {
            for p in &t.split {
                append(&p.name, &p.shape)
            }
        }
    }
    let json = header.to_string();
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend(json.as_bytes());
    file.extend(bytes);
    fs::write(path, file).unwrap();
}
fn save_native(path: &Path, spec: &ImageSpec, w: &State) {
    let mut header = b"GGUF".to_vec();
    header.extend(3u32.to_le_bytes());
    header.extend((spec.tensors.len() as u64).to_le_bytes());
    header.extend(0u64.to_le_bytes());
    let mut data = Vec::new();
    for t in &spec.tensors {
        let name = &t.primary.name;
        header.extend((name.len() as u64).to_le_bytes());
        header.extend(name.as_bytes());
        header.extend((t.primary.shape.len() as u32).to_le_bytes());
        for n in t.primary.shape.iter().rev() {
            header.extend(n.to_le_bytes())
        }
        header.extend(0u32.to_le_bytes());
        header.extend((data.len() as u64).to_le_bytes());
        for x in &w[name] {
            data.extend(x.to_le_bytes())
        }
        data.resize(data.len().next_multiple_of(32), 0);
    }
    header.resize(header.len().next_multiple_of(32), 0);
    header.extend(data);
    fs::write(path, header).unwrap();
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn lin(w: &State, key: &str, x: &[f32]) -> Row {
    let b = w.get(&format!("{key}.bias"));
    w[&format!("{key}.weight")]
        .chunks(x.len())
        .enumerate()
        .map(|(i, row)| dot(row, x) + b.map_or(0., |b| b[i]))
        .collect()
}
fn rms(x: &[f32], scale: &[f32], eps: f32) -> Row {
    let d = (dot(x, x) / x.len() as f32 + eps).sqrt();
    x.iter().zip(scale).map(|(v, s)| v * s / d).collect()
}
fn ln(x: &[f32], shift: &[f32], scale: &[f32]) -> Row {
    let mu = x.iter().sum::<f32>() / H as f32;
    let d = (x.iter().map(|a| (a - mu).powi(2)).sum::<f32>() / H as f32 + 1e-6).sqrt();
    (0..H)
        .map(|i| (x[i] - mu) / d * (1. + scale[i]) + shift[i])
        .collect()
}
fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}
fn map(x: Row, f: fn(f32) -> f32) -> Row {
    x.into_iter().map(f).collect()
}
fn gelu(x: f32) -> f32 {
    x * 0.5 * (1. + ((2. / std::f32::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh())
}
fn time(t: f32) -> Row {
    (0..256)
        .map(|i| {
            let a = t * 1000. * 10000f32.powf(-((i % 128) as f32) / 128.);
            if i < 128 {
                a.cos()
            } else {
                a.sin()
            }
        })
        .collect()
}
fn rotate(w: &State, p: &str, mut qkv: Row, pos: [usize; 3], z: bool) -> Row {
    for (i, name) in ["query", "key"].iter().enumerate() {
        let key = if z {
            format!("{p}.norm_{}.weight", &name[..1])
        } else {
            format!("{p}.norm.{name}_norm.scale")
        };
        for head in qkv[i * H..(i + 1) * H].chunks_mut(32) {
            let a = rms(head, &w[&key], if z { 1e-5 } else { 1e-6 });
            let mut j = 0;
            for (n, k) in pos
                .into_iter()
                .zip(if z { [8, 12, 12] } else { [4, 14, 14] })
            {
                for b in 0..k / 2 {
                    let angle = n as f32
                        / (if z { 256f32 } else { 10000f32 }).powf(2. * b as f32 / k as f32);
                    head[j] = a[j] * angle.cos() - a[j + 1] * angle.sin();
                    head[j + 1] = a[j] * angle.sin() + a[j + 1] * angle.cos();
                    j += 2;
                }
            }
        }
    }
    qkv
}
fn sdpa(qkv: &Batch) -> Batch {
    qkv.iter()
        .map(|q| {
            let mut out = vec![0.; H];
            for j in (0..H).step_by(32) {
                let logits: Row = qkv
                    .iter()
                    .map(|k| dot(&q[j..j + 32], &k[H + j..H + j + 32]) / 32f32.sqrt())
                    .collect();
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp: Row = logits.iter().map(|v| (v - max).exp()).collect();
                let sum = exp.iter().sum::<f32>();
                for (v, e) in qkv.iter().zip(exp) {
                    for k in j..j + 32 {
                        out[k] += v[2 * H + k] * (e / sum)
                    }
                }
            }
            out
        })
        .collect()
}

fn z_stack(w: &State, stack: &str, rows: &mut Batch, pos: &[[usize; 3]], t: &[f32]) {
    for l in 0..2 {
        let p = format!("{stack}.{l}");
        let b = if stack == "context_refiner" {
            None
        } else {
            Some(lin(w, &format!("{p}.adaLN_modulation.0"), t))
        };
        for (index, key) in ["attention", "ffn"].iter().enumerate() {
            let mut projected = Batch::new();
            for (x, &id) in rows.iter().zip(pos) {
                let mut a = rms(x, &w[&format!("{p}.{key}_norm1.weight")], 1e-5);
                if let Some(v) = &b {
                    for i in 0..H {
                        a[i] *= 1. + v[index * 2 * H + i]
                    }
                }
                projected.push(if index == 0 {
                    rotate(
                        w,
                        &format!("{p}.attention"),
                        lin(w, &format!("{p}.attention.qkv"), &a),
                        id,
                        true,
                    )
                } else {
                    let pair = lin(w, &format!("{p}.feed_forward.gate_up"), &a);
                    (0..256).map(|i| pair[i + 256] * silu(pair[i])).collect()
                });
            }
            if index == 0 {
                projected = sdpa(&projected)
            }
            for (row, y) in rows.iter_mut().zip(projected) {
                let path = if index == 0 {
                    "attention.o"
                } else {
                    "feed_forward.w2"
                };
                let a = rms(
                    &lin(w, &format!("{p}.{path}"), &y),
                    &w[&format!("{p}.{key}_norm2.weight")],
                    1e-5,
                );
                for i in 0..H {
                    row[i] += a[i] * b.as_ref().map_or(1., |v| v[(2 * index + 1) * H + i].tanh())
                }
            }
        }
    }
}
fn z_ref(w: &State, patches: &Batch, ctx: &[f32]) -> Batch {
    let t = lin(
        w,
        "t_embedder.mlp.2",
        &map(lin(w, "t_embedder.mlp.0", &time(0.625)), silu),
    );
    let mut img: Batch = patches
        .iter()
        .map(|x| lin(w, "all_x_embedder.2-1", x))
        .collect();
    let mut cap: Batch = ctx
        .chunks(256)
        .map(|x| {
            lin(
                w,
                "cap_embedder.1",
                &rms(x, &w["cap_embedder.0.weight"], 1e-5),
            )
        })
        .collect();
    img.resize(32, w["x_pad_token"].clone());
    cap.resize(32, w["cap_pad_token"].clone());
    let mut ip = vec![[33, 0, 0], [33, 0, 1], [33, 1, 0], [33, 1, 1]];
    ip.resize(32, [0; 3]);
    let cp: Vec<_> = (1..=32).map(|i| [i, 0, 0]).collect();
    z_stack(w, "noise_refiner", &mut img, &ip, &t);
    z_stack(w, "context_refiner", &mut cap, &cp, &t);
    img.extend(cap);
    ip.extend(cp);
    z_stack(w, "layers", &mut img, &ip, &t);
    let b = lin(w, "all_final_layer.2-1.adaLN_modulation.1", &map(t, silu));
    img[..4]
        .iter()
        .map(|x| lin(w, "all_final_layer.2-1.linear", &ln(x, &[0.; H], &b)))
        .collect()
}

fn flux_ref(w: &State, patches: &Batch, ctx: &[f32], pool: &[f32], dev: bool) -> Batch {
    let embed = |p: &str, x: &[f32]| {
        lin(
            w,
            &format!("{p}.out_layer"),
            &map(lin(w, &format!("{p}.in_layer"), x), silu),
        )
    };
    let mut t = embed("time_in", &time(0.5));
    for v in [
        if dev {
            embed("guidance_in", &time(3.5))
        } else {
            vec![0.; H]
        },
        embed("vector_in", pool),
    ] {
        for i in 0..H {
            t[i] += v[i]
        }
    }
    let t = map(t, silu);
    // Image first here, exercising permutation invariance of joint attention.
    let mut rows: Batch = patches.iter().map(|x| lin(w, "img_in", x)).collect();
    rows.extend(ctx.chunks(256).map(|x| lin(w, "txt_in", x)));
    let pos = |i: usize| if i < 4 { [0, i / 2, i % 2] } else { [0; 3] };
    for l in 0..2 {
        let prefix = |i: usize| format!("double_blocks.{l}.{}", if i < 4 { "img" } else { "txt" });
        let params: Batch = (0..rows.len())
            .map(|i| lin(w, &format!("{}_mod.lin", prefix(i)), &t))
            .collect();
        let qkv = rows
            .iter()
            .enumerate()
            .map(|(i, x)| {
                let b = &params[i];
                let path = format!("{}_attn", prefix(i));
                rotate(
                    w,
                    &path,
                    lin(w, &format!("{path}.qkv"), &ln(x, b, &b[H..])),
                    pos(i),
                    false,
                )
            })
            .collect();
        for (i, a) in sdpa(&qkv).iter().enumerate() {
            let p = prefix(i);
            let x = &mut rows[i];
            let b = &params[i];
            let y = lin(w, &format!("{p}_attn.proj"), a);
            for j in 0..H {
                x[j] += y[j] * b[2 * H + j]
            }
            let y = lin(w, &format!("{p}_mlp.0"), &ln(x, &b[3 * H..], &b[4 * H..]));
            let y = lin(w, &format!("{p}_mlp.2"), &map(y, gelu));
            for j in 0..H {
                x[j] += y[j] * b[5 * H + j]
            }
        }
    }
    for l in 0..2 {
        let p = format!("single_blocks.{l}");
        let b = lin(w, &format!("{p}.modulation.lin"), &t);
        let all: Batch = rows
            .iter()
            .enumerate()
            .map(|(i, x)| {
                rotate(
                    w,
                    &p,
                    lin(w, &format!("{p}.linear1"), &ln(x, &b, &b[H..])),
                    pos(i),
                    false,
                )
            })
            .collect();
        for (i, mut a) in sdpa(&all).into_iter().enumerate() {
            a.extend(all[i][3 * H..].iter().copied().map(gelu));
            let y = lin(w, &format!("{p}.linear2"), &a);
            for j in 0..H {
                rows[i][j] += b[2 * H + j] * y[j]
            }
        }
    }
    let b = lin(w, "final_layer.adaLN_modulation.1", &t);
    rows[..4]
        .iter()
        .map(|x| lin(w, "final_layer.linear", &ln(x, &b, &b[H..])))
        .collect()
}

fn parity(variant: Variant) {
    let spec = families::miniature(variant);
    let w = fixture(&spec);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.safetensors");
    save(&path, &spec, &w);
    let runner = Runner::open(spec, &path).unwrap();
    let mut seed = 123;
    let x = values(256, &mut seed);
    let ctx = values(3 * 256, &mut seed);
    let pool = values(H, &mut seed);
    let z = variant == Variant::ZImageTurbo;
    let dev = variant == Variant::Dev;
    let input = || Step {
        latent: &x,
        height: 4,
        width: 4,
        time: if z { 0.625 } else { 0.5 },
        context: &ctx,
        pooled: (!z).then_some(&pool),
        guidance: dev.then_some(3.5),
    };
    assert_eq!(
        runner.dit_status(),
        if dev {
            ExecutionStatus::RecognizedPending
        } else {
            ExecutionStatus::ExecutionReady
        }
    );
    let actual = runner.velocity(input()).unwrap();
    use image_dit::declarative::{Cpu, Mode};
    use image_npu::{declarative::HmxKernels, plan::ImageFormat};
    let strict = Runner::with_kernels(runner.spec().clone(), &path, Mode::Strict, |_, _, _| {
        Ok(Cpu)
    })
    .unwrap();
    assert!(actual
        .iter()
        .zip(strict.velocity(input()).unwrap())
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    assert!(Runner::<HmxKernels>::with_kernels(
        runner.spec().clone(),
        &path,
        Mode::Strict,
        |_, _, _| unreachable!()
    )
    .is_err());
    let fast = Runner::with_kernels(
        runner.spec().clone(),
        &path,
        Mode::Fast,
        |weights, _, ops| {
            let device = Box::new(oxn::emu::Emu::with_moe_caps(8 << 20, 1, oxn::CAP_GEMM_W8A8));
            HmxKernels::new(device, ImageFormat::Fp16, None, weights, ops)
        },
    )
    .unwrap();
    let accelerated = fast.velocity(input()).unwrap();
    assert_eq!(accelerated.len(), actual.len());
    assert!(actual
        .iter()
        .zip(accelerated)
        .all(|(a, b)| (a - b).abs() < 0.01));
    assert_eq!(actual.len(), x.len());
    assert!(actual.iter().all(|v| v.is_finite()));
    let native = dir.path().join("native.gguf");
    save_native(&native, runner.spec(), &w);
    let other = Runner::open(runner.spec().clone(), &native).unwrap();
    assert_eq!(actual, other.velocity(input()).unwrap());
    let repeat = runner.velocity(input()).unwrap();
    assert!(actual
        .iter()
        .zip(repeat)
        .all(|(a, b)| a.to_bits() == b.to_bits()));
    let mut patches = vec![vec![0.; 64]; 4];
    let mut indices = Vec::new();
    for c in 0..16 {
        for r in 0..4 {
            for col in 0..4 {
                let p = r / 2 * 2 + col / 2;
                let d = (r % 2) * 2 + col % 2;
                let j = if z { d * 16 + c } else { c * 4 + d };
                patches[p][j] = x[indices.len()];
                indices.push((p, j));
            }
        }
    }
    let reference = if z {
        z_ref(&w, &patches, &ctx)
    } else {
        flux_ref(&w, &patches, &ctx, &pool, dev)
    };
    let mut err = 0f32;
    for (a, (p, j)) in actual.iter().zip(indices) {
        assert!(reference[p][j].is_finite());
        err = err.max((a - reference[p][j]).abs());
    }
    println!("{variant:?} max_abs_err={err:e}");
    assert!(err < 1e-5);
    let updated = euler(
        &runner,
        Step {
            time: if z { 0.375 } else { 0.5 },
            ..input()
        },
        if z { 0.125 } else { 0.25 },
    )
    .unwrap();
    assert!(runner
        .velocity(Step {
            guidance: if dev { None } else { Some(1.) },
            ..input()
        })
        .is_err());
    for i in 0..x.len() {
        assert_eq!(updated[i], x[i] + if z { 0.25 } else { -0.25 } * actual[i])
    }
    assert!(runner
        .velocity(Step {
            height: usize::MAX,
            ..input()
        })
        .is_err());
    assert!(runner
        .velocity(Step {
            pooled: if z { Some(&pool) } else { None },
            ..input()
        })
        .is_err());
}
#[test]
fn z_image() {
    parity(Variant::ZImageTurbo)
}
#[test]
fn schnell() {
    parity(Variant::Schnell)
}
#[test]
fn dev() {
    parity(Variant::Dev)
}
#[test]
fn corrupt_checkpoint() {
    let spec = families::miniature(Variant::Schnell);
    let mut w = fixture(&spec);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bad.safetensors");
    w.remove("img_in.weight");
    save(&path, &spec, &w);
    assert!(Runner::open(spec.clone(), &path)
        .err()
        .unwrap()
        .contains("img_in.weight"));
    w.insert("img_in.weight".into(), vec![f32::NAN; 64 * H]);
    save(&path, &spec, &w);
    let runner = Runner::open(spec, &path).unwrap();
    let error = runner
        .velocity(Step {
            latent: &[0.; 64],
            height: 2,
            width: 2,
            time: 1.,
            context: &[0.; 256],
            pooled: Some(&[0.; 128]),
            guidance: None,
        })
        .unwrap_err();
    assert!(error.contains("x_embedder.weight"));
}

#[test]
fn flux_vae_without_post_quant() {
    let dir = tempfile::tempdir().unwrap();
    let dec = mini_decoder(dir.path());
    assert_eq!(dec.z_channels(), 16);
    let rgb = image_flow::declarative::decode(&dec, &[0.; 64], 2, 2, 1).unwrap();
    assert_eq!((rgb.width, rgb.height), (16, 16));
    assert_eq!(rgb.data, vec![128; 16 * 16 * 3]);
}
fn mini_decoder(dir: &Path) -> image_vae::VaeDecoder {
    let path = dir.join("vae.safetensors");
    let mut header = serde_json::json!({});
    let mut size = 0;
    let mut layer = |path: &str, shape: &[usize]| {
        for (part, dims) in [("weight", shape), ("bias", &shape[..1])] {
            let start = size;
            size += dims.iter().product::<usize>() * 4;
            header[format!("decoder.{path}.{part}")] =
                serde_json::json!({"dtype":"F32","shape":dims,"data_offsets":[start,size]});
        }
    };
    layer("conv_in", &[32, 16, 3, 3]);
    layer("conv_out", &[3, 32, 3, 3]);
    layer("conv_norm_out", &[32]);
    layer("mid_block.attentions.0.group_norm", &[32]);
    for name in ["to_q", "to_k", "to_v", "to_out.0"] {
        layer(&format!("mid_block.attentions.0.{name}"), &[32, 32]);
    }
    for i in 0..3 {
        layer(&format!("up_blocks.{i}.upsamplers.0.conv"), &[32, 32, 3, 3])
    }
    for base in (0..4)
        .map(|i| format!("up_blocks.{i}.resnets.0"))
        .chain((0..2).map(|i| format!("mid_block.resnets.{i}")))
    {
        for i in 1..=2 {
            layer(&format!("{base}.norm{i}"), &[32]);
            layer(&format!("{base}.conv{i}"), &[32, 32, 3, 3]);
        }
    }
    let json = header.to_string();
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend(json.as_bytes());
    file.resize(file.len() + size, 0);
    fs::write(&path, file).unwrap();
    image_flow::declarative::load_decoder(&path).unwrap()
}

#[test]
fn miniature_generation_through_vae() {
    use std::sync::atomic::AtomicBool;
    let dir = tempfile::tempdir().unwrap();
    let dec = mini_decoder(dir.path());
    for variant in [Variant::ZImageTurbo, Variant::Schnell, Variant::Dev] {
        let spec = families::miniature(variant);
        let path = dir.path().join("transformer.safetensors");
        save(&path, &spec, &fixture(&spec));
        let runner = Runner::open(spec, &path).unwrap();
        let sample = image_flow::declarative::Sample {
            height: 4,
            width: 4,
            steps: 2,
            seed: 37,
            context: &[0.25; 768],
            pooled: (variant != Variant::ZImageTurbo).then_some(&[0.5; 128]),
        };
        assert!(sample.run(&runner, &AtomicBool::new(true)).is_err());
        let generate = || sample.run(&runner, &AtomicBool::new(false)).unwrap();
        let latent = generate();
        assert_eq!(latent, generate());
        let rgb = image_flow::declarative::decode(&dec, &latent, 4, 4, 2).unwrap();
        let png = image_vae::png::encode_png(&rgb).unwrap();
        assert_eq!(image::load_from_memory(&png).unwrap().width(), 32);
    }
}

#[test]
fn additional_ir_profiles() {
    for variant in [Variant::Klein4B, Variant::QwenImage] {
        let spec = families::miniature(variant);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        save(&path, &spec, &fixture(&spec));
        let runner = Runner::open(spec, &path).unwrap();
        assert_eq!(runner.dit_status(), ExecutionStatus::RecognizedPending);
        let latent = values(if variant == Variant::Klein4B { 512 } else { 64 }, &mut 5);
        let run = |context: &[f32]| {
            runner
                .velocity(Step {
                    latent: &latent,
                    height: 2,
                    width: 2,
                    time: 0.4,
                    context,
                    pooled: None,
                    guidance: None,
                })
                .unwrap()
        };
        let first = run(&values(3 * 256, &mut 1));
        assert_eq!(first.len(), latent.len());
        assert_ne!(first, run(&[0.; 3 * 256]));
    }
}
