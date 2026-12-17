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
pub struct Weights {
    source: Source,
    bindings: HashMap<String, Binding>,
}

impl Runner {
    pub fn open(spec: ArchitectureSpec, path: &Path) -> Result<Self> {
        Self::with_backend(spec, path)
    }
}
impl<K: ImageKernels> Runner<K> {
    /// Compile a fixed production or miniature profile against a single local file.
    pub fn with_backend(spec: ArchitectureSpec, path: &Path) -> Result<Self> {
        Self::with_kernels(spec, path, Mode::Strict, |w, format, _| {
            K::prepare(w, format)
        })
    }

    /// Bind device resources after checkpoint validation and IR compilation.
    pub fn with_kernels(
        spec: ArchitectureSpec,
        path: &Path,
        mode: Mode,
        build: impl FnOnce(&Weights, Format, &[Op]) -> Result<K>,
    ) -> Result<Self> {
        if K::FAST_ONLY && mode != Mode::Fast {
            return Err("accelerated image projections require :fast".into());
        }
        if !matches!(
            spec.variant,
            Variant::ZImageTurbo
                | Variant::Schnell
                | Variant::Dev
                | Variant::Klein4B
                | Variant::QwenImage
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
        let format = match source {
            Source::Safe(_) => Format::SafeTensors,
            Source::Gguf(_) => Format::Gguf,
        };
        let w = Weights { source, bindings };
        let ops = ir::compile(&spec)?;
        Ok(Self {
            kernels: build(&w, format, &ops)?,
            ops,
            spec,
            dims,
            w,
        })
    }
}

impl Weights {
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.bindings.keys().map(String::as_str)
    }
    /// Logical matrix dimensions without materializing a projection.
    pub fn matrix_shape(&self, name: &str) -> Option<[usize; 2]> {
        let binding = self.bindings.get(name)?;
        let count: usize = binding.pieces.iter().map(|(_, n)| n).sum();
        Some([count / binding.width, binding.width])
    }
    pub fn get(&self, name: &str) -> Result<Vec<f32>> {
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
        if !x.len().is_multiple_of(k) {
            return Err(format!("invalid input for {path}"));
        }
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

#[cfg(any(
    feature = "test-fixtures",
    all(test, target_os = "macos", target_arch = "aarch64")
))]
impl Weights {
    /// Deterministic biased projection for device parity tests.
    pub fn projection_fixture(k: usize, o: usize) -> Self {
        let mut header = serde_json::json!({});
        let mut data = Vec::new();
        let mut bindings = HashMap::new();
        for (name, shape, width, count) in [
            ("p.weight", vec![o, k], k, k * o),
            ("p.bias", vec![o], o, o),
        ] {
            let start = data.len();
            for i in 0..count {
                let v = if name == "p.bias" {
                    (i % 13) as f32 / 32.
                } else {
                    (((i * 31 + i / k) % 15) as f32 - 7.) / 128.
                };
                data.extend(v.to_le_bytes());
            }
            header[name] =
                serde_json::json!({"dtype":"F32","shape":shape,"data_offsets":[start,data.len()]});
            bindings.insert(
                name.into(),
                Binding {
                    pieces: vec![(name.into(), count)],
                    width,
                },
            );
        }
        let json = header.to_string();
        let mut file = (json.len() as u64).to_le_bytes().to_vec();
        file.extend(json.as_bytes());
        file.extend(data);
        Self {
            source: Source::Safe(image_vae::SafeTensors::from_bytes(file).unwrap()),
            bindings,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cross_attention_program() {
        // Two 64-wide image queries, three independent text K/V pairs.
        // Zero queries give uniform weights. Identity V and output projections
        // make the update exactly the mean of the three context rows.
        let mut data = Vec::new();
        let mut header = serde_json::json!({});
        let mut bindings = HashMap::new();
        for (path, n) in [("query", 64), ("memory", 128), ("out", 64)] {
            let name = format!("{path}.weight");
            let start = data.len();
            for i in 0..n * n {
                data.extend((if i / n == i % n { 1f32 } else { 0. }).to_le_bytes());
            }
            header[&name] =
                serde_json::json!({"dtype":"F32","shape":[n,n],"data_offsets":[start,data.len()]});
            bindings.insert(
                name.clone(),
                Binding {
                    pieces: vec![(name, n * n)],
                    width: n,
                },
            );
        }
        let json = header.to_string();
        let mut file = (json.len() as u64).to_le_bytes().to_vec();
        file.extend(json.as_bytes());
        file.extend(data);
        let w = Weights {
            source: Source::Safe(image_vae::SafeTensors::from_bytes(file).unwrap()),
            bindings,
        };
        let mut spec = families::miniature(Variant::QwenImage);
        spec.text.context_width = 128;
        let runner = Runner {
            spec,
            dims: Dims {
                hidden: 64,
                head_dim: 32,
                heads: 2,
                mlp: 128,
            },
            ops: vec![
                Op::Patchify(Layout::ChannelFirst),
                Op::Linear(X, A, "query".into()),
                Op::Linear(T, B, "memory".into()),
                Op::Attention(Attention::Cross, A, B),
                Op::Linear(A, A, "out".into()),
                Op::Residual(X, A, None),
                Op::Scheduler { reverse: false },
            ],
            kernels: Cpu,
            w,
        };
        let mut context = vec![17.; 3 * 128];
        for (row, v) in context.chunks_mut(128).zip([1., 3., 8.]) {
            row[64..].fill(v);
        }
        let step = || Step {
            height: 2,
            width: 4,
            latent: &[0.; 128],
            time: 0.75,
            context: &context,
            pooled: None,
            guidance: None,
        };
        assert_eq!(runner.velocity(step()).unwrap(), vec![4.; 128]);
        assert_eq!(runner.euler(step(), 0.25).unwrap(), vec![-2.; 128]);
    }
}
