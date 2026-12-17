use super::*;
use image_spec::{families, validate, Dtype, Inventory, SafeDtype};
use kernels_sys::QType;
use std::{collections::HashMap, path::Path};

enum Source {
    Safe(image_vae::SafeTensors),
    Gguf(gguf::Gguf),
}

struct Binding {
    pieces: Vec<(String, usize)>,
    width: usize,
}

/// Only the current projection is expanded to FP32.
pub(super) struct Weights {
    source: Source,
    bindings: HashMap<String, Binding>,
}

impl Runner {
    /// Compile a fixed production or miniature profile against a single local file.
    pub fn open(spec: ArchitectureSpec, path: &Path) -> Result<Self> {
        if !matches!(
            spec.variant,
            Variant::ZImageTurbo | Variant::Schnell | Variant::Dev
        ) || (spec != families::miniature(spec.variant) && spec != families::spec(spec.variant))
        {
            return Err("unsupported DiT profile".into());
        }
        if !path.is_file() {
            return Err("expected a GGUF or safetensors file".into());
        }
        let inv = Inventory::open(path).map_err(|e| e.to_string())?;
        let verified = validate(&spec, &inv).map_err(|e| e.to_string())?;
        let source = if path.extension().is_some_and(|s| s == "gguf") {
            Source::Gguf(gguf::Gguf::open(path).map_err(|e| e.0)?)
        } else {
            Source::Safe(image_vae::SafeTensors::streamed(path)?)
        };
        let mut bindings = HashMap::new();
        for (desc, names) in spec.tensors.iter().zip(verified.mappings) {
            let mut pieces = Vec::new();
            for name in names {
                let t = &inv.tensors[&name];
                let valid = match (&source, &t.dtype) {
                    (Source::Safe(f), Dtype::Safe(dtype)) => f.info(&name).is_some_and(|i| {
                        i.shape
                            .iter()
                            .map(|&n| n as u64)
                            .eq(t.shape.iter().copied())
                            && i.dtype == format!("{dtype:?}")
                    }),
                    (Source::Gguf(g), Dtype::Ggml(id)) => g.header.tensor(&name).is_some_and(|i| {
                        (matches!(id, 0 | 1 | 8 | 30)
                            || (cfg!(target_arch = "aarch64") && matches!(id, 11..=14)))
                            && i.ty.0 == *id
                            && i.shape.iter().rev().eq(&t.shape)
                    }),
                    _ => false,
                };
                if !valid {
                    return Err(format!(
                        "{name}: unsupported or changed tensor {:?}",
                        t.dtype
                    ));
                }
                pieces.push((name, t.shape.iter().product::<u64>() as usize));
            }
            bindings.insert(
                desc.primary.name.clone(),
                Binding {
                    pieces,
                    width: *desc.primary.shape.last().unwrap() as usize,
                },
            );
        }
        let h = spec.hidden as usize;
        let hd = spec.head_dim as usize;
        let dims = Dims {
            hidden: h,
            heads: h / hd,
            head_dim: hd,
            mlp: spec.intermediate as usize,
        };
        Ok(Self {
            plan: Plan::compile(&spec)?,
            spec,
            dims,
            w: Weights { source, bindings },
        })
    }
}

impl Weights {
    pub(super) fn get(&self, name: &str) -> Result<Vec<f32>> {
        let b = self
            .bindings
            .get(name)
            .ok_or_else(|| format!("missing binding {name}"))?;
        let mut out = Vec::new();
        for (key, n) in &b.pieces {
            let start = out.len();
            match &self.source {
                Source::Safe(f) => {
                    let (_, v) = f.tensor_f32(key)?;
                    if start == 0 {
                        out = v
                    } else {
                        out.extend(v)
                    }
                }
                Source::Gguf(g) => {
                    let t = g.header.tensor(key).unwrap();
                    let data = g.tensor_data(t);
                    let quant = match t.ty.0 {
                        11 => Some(QType::Q3K),
                        12 => Some(QType::Q4K),
                        13 => Some(QType::Q5K),
                        14 => Some(QType::Q6K),
                        _ => None,
                    };
                    if t.ty.0 == 8 {
                        out.extend(crate::weights::dequant_q8_0(data, n / b.width, b.width))
                    } else if let Some(q) = quant {
                        out.resize(start + n, 0.);
                        for (row, bytes) in out[start..]
                            .chunks_mut(b.width)
                            .zip(data.chunks(q.row_bytes(b.width)))
                        {
                            kernels_sys::dequantize_row(q, bytes, row)
                        }
                    } else {
                        let dtype = match t.ty.0 {
                            0 => SafeDtype::F32,
                            1 => SafeDtype::F16,
                            _ => SafeDtype::BF16,
                        };
                        let view = oxe_safetensors::Tensor {
                            dtype,
                            shape: &[],
                            data,
                        };
                        out.extend((0..*n).map(|i| view.value(i)))
                    }
                }
            }
            // Diffusers AdaLayerNormContinuous stores scale then shift.
            // Native BFL modulation consumes shift then scale (including bias).
            if key.starts_with("norm_out.linear.") {
                out[start..].rotate_left(n / 2);
            }
            if out.len() != start + n || !finite(&out[start..]) {
                return Err(format!("{key}: invalid tensor data"));
            }
        }
        Ok(out)
    }

    pub(super) fn linear(&self, path: &str, x: &[f32]) -> Result<Vec<f32>> {
        let name = format!("{path}.weight");
        let w = self.get(&name)?;
        let k = self.bindings[&name].width;
        let bias = format!("{path}.bias");
        let b = if self.bindings.contains_key(&bias) {
            self.get(&bias)?
        } else {
            vec![0.; w.len() / k]
        };
        // Reuse a weight row across a small token group, as in the native reference.
        let mut out = vec![0.; x.len() / k * b.len()];
        for (inputs, outputs) in x.chunks(8 * k).zip(out.chunks_mut(8 * b.len())) {
            for (i, r) in w.chunks(k).enumerate() {
                for (row, dst) in inputs.chunks(k).zip(outputs.chunks_mut(b.len())) {
                    dst[i] = reference::dot(r, row) + b[i];
                }
            }
        }
        Ok(out)
    }
}
