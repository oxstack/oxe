//! One graph per cache. The graph owns all shared buffers and the queue.
//! Only the synchronous step borrows host token and result slices.
use super::{Model, Result};
use oxe_safetensors::Dtype;
use std::{ffi::c_void, ptr::NonNull};

#[repr(C)]
struct Config {
    h: u32,
    q: u32,
    k: u32,
    d: u32,
    f: u32,
    pos: u32,
    window: u32,
    eps: f32,
    scale: f32,
    layers: u32,
    vocab: u32,
    capacity: u32,
    bits: u32,
    group: u32,
    tied: u32,
    qknorm: u32,
}
#[repr(C)]
struct Tensor {
    data: *const u8,
    bytes: usize,
    bf: u32,
}
unsafe extern "C" {
    fn oxe_mlx_open(config: &Config, tensors: *const Tensor, source: *const u8) -> *mut c_void;
    fn oxe_mlx_step(
        graph: *mut c_void,
        tokens: *const u32,
        m: u32,
        pos: u32,
        rows: u32,
        out: *mut f32,
        argmax: *mut u32,
    ) -> bool;
    fn oxe_mlx_drop(graph: *mut c_void);
}
pub(super) struct Graph {
    ptr: NonNull<c_void>,
    pub(super) vocab: usize,
    capacity: usize,
}
// SAFETY: Metal queues and resources may move between threads. All submissions
// require exclusive access, and wait for completion before returning.
unsafe impl Send for Graph {}
impl Drop for Graph {
    fn drop(&mut self) {
        // SAFETY: sole owner of the live handle returned by oxe_mlx_open.
        unsafe { oxe_mlx_drop(self.ptr.as_ptr()) }
    }
}

enum Data<'a> {
    Packed(&'a [u8], bool),
    Vector(Vec<f32>),
}
impl Model {
    /// Shape and storage prerequisites, also used for serve admission.
    pub fn metal_eligible(&self) -> bool {
        let d = &self.desc;
        let h = d.n_embd;
        let q = d.n_head.saturating_mul(d.head_dim);
        let f = d.ff_dense;
        !(self.gemma()
            || d.n_expert != 0
            || d.ff_exp != 0
            || self.bits == 0
            || self.cap != 0.
            || self.attn_cap != 0.
            || !matches!(d.head_dim, 32 | 64 | 128)
            || !h.is_multiple_of(self.group)
            || !q.is_multiple_of(self.group)
            || !f.is_multiple_of(self.group)
            || d.n_vocab
                .checked_mul(h)
                .is_none_or(|n| n > u32::MAX as usize)
            || h.max(q)
                .checked_mul(h.max(f))
                .is_none_or(|n| n > u32::MAX as usize))
            && self
                .weights
                .names()
                .filter(|n| n.ends_with(".weight") && !n.contains("norm"))
                .all(|n| self.weights.get(n).is_some_and(|t| t.dtype == Dtype::U32))
    }
}
impl Graph {
    pub(super) fn select(model: &Model, capacity: usize) -> Result<Option<Self>> {
        #[cfg(any(test, feature = "testkit"))]
        if model.scalar {
            return Ok(None);
        }
        if !kernels_sys::metal::enabled(std::env::var_os("OXE_METAL").as_deref()) {
            return Ok(None);
        }
        Self::open(model, capacity, kernels_sys::metal::forced())
    }

    fn open<'a>(model: &'a Model, capacity: usize, required: bool) -> Result<Option<Self>> {
        let d = &model.desc;
        let h = d.n_embd;
        let q = d.n_head.saturating_mul(d.head_dim);
        let k = d.n_head_kv.saturating_mul(d.head_dim);
        let f = d.ff_dense;
        if !model.metal_eligible() {
            return Ok(None);
        }
        // Revalidate the public descriptor before converting dimensions to the GPU ABI.
        if d.n_layer > 256
            || d.n_vocab > 1048576
            || h > 65536
            || q > 65536
            || f > 262144
            || d.n_head_kv == 0
            || !d.n_head.is_multiple_of(d.n_head_kv)
            || model.global_freq.len() != d.head_dim / 2
        {
            return Err("invalid Metal dimensions".into());
        }
        model.validate()?;
        // Direct launches may bypass admission. Allow for simultaneous
        // mapped and uploaded weights, KV and the launcher's scratch budget.
        if !required {
            let peak = model
                .bytes()
                .saturating_mul(2)
                .saturating_add(256 << 20)
                .saturating_add((capacity as u64).saturating_mul(model.kv_bytes() as u64));
            if crate::weights::mem_available_bytes().is_none_or(|free| free < peak) {
                return Ok(None);
            }
        }
        let config = Config {
            h: h as _,
            q: q as _,
            k: k as _,
            d: d.head_dim as _,
            f: f as _,
            pos: 0,
            window: model.window.min(capacity) as _,
            eps: d.rms_eps,
            scale: model.scale,
            layers: d.n_layer as _,
            vocab: d.n_vocab as _,
            capacity: capacity as _,
            bits: model.bits as _,
            group: model.group as _,
            tied: model.tied as _,
            qknorm: d.has_qk_norm as _,
        };
        let mut data = vec![
            Data::Vector(model.global_freq.clone()),
            Data::Vector(model.vector("model.norm.weight", h)?),
        ];
        let matrix = |data: &mut Vec<Data<'a>>, name: &str, n: usize| -> Result<bool> {
            for suffix in ["weight", "scales", "biases"] {
                let Some(t) = model.weights.get(&format!("{name}.{suffix}")) else {
                    return Ok(false);
                };
                data.push(Data::Packed(t.data, t.dtype == Dtype::BF16));
            }
            let bias = format!("{name}.bias");
            data.push(Data::Vector(
                if name.contains(".self_attn.") && model.weights.get(&bias).is_some() {
                    model.vector(&bias, n)?
                } else {
                    vec![0.; n]
                },
            ));
            Ok(true)
        };
        if !matrix(&mut data, "model.embed_tokens", d.n_vocab)?
            || (!model.tied && !matrix(&mut data, "lm_head", d.n_vocab)?)
        {
            return Ok(None);
        }
        for l in 0..d.n_layer {
            let p = format!("model.layers.{l}");
            for name in ["input", "post_attention"] {
                data.push(Data::Vector(
                    model.vector(&format!("{p}.{name}_layernorm.weight"), h)?,
                ));
            }
            if d.has_qk_norm {
                for name in ["q", "k"] {
                    data.push(Data::Vector(model.vector(
                        &format!("{p}.self_attn.{name}_norm.weight"),
                        d.head_dim,
                    )?));
                }
            }
            for (name, n) in [
                ("self_attn.q", q),
                ("self_attn.k", k),
                ("self_attn.v", k),
                ("self_attn.o", h),
                ("mlp.gate", f),
                ("mlp.up", f),
                ("mlp.down", h),
            ] {
                if !matrix(&mut data, &format!("{p}.{name}_proj"), n)? {
                    return Ok(None);
                }
            }
        }
        let tensors: Vec<_> = data
            .iter()
            .map(|t| match t {
                Data::Packed(v, bf) => Tensor {
                    data: v.as_ptr(),
                    bytes: v.len(),
                    bf: *bf as _,
                },
                Data::Vector(v) => Tensor {
                    data: v.as_ptr().cast(),
                    bytes: v.len() * 4,
                    bf: 0,
                },
            })
            .collect();
        const SOURCE: &str = concat!(include_str!("../../../metal/src/mlx.metal"), "\0");
        // SAFETY: validated matrices supply four descriptors in w/s/b/bias order.
        // Vectors and checkpoint slices stay live until open finishes copying them.
        let Some(ptr) =
            NonNull::new(unsafe { oxe_mlx_open(&config, tensors.as_ptr(), SOURCE.as_ptr()) })
        else {
            if required {
                return Err("Metal MLX initialization or working-set allocation failed".into());
            }
            return Ok(None);
        };
        Ok(Some(Self {
            ptr,
            vocab: d.n_vocab,
            capacity,
        }))
    }
    pub(super) fn run(
        &mut self,
        mut pos: usize,
        tokens: &[u32],
        all: bool,
        winner: Option<&mut u32>,
    ) -> Result<Vec<f32>> {
        if tokens.is_empty()
            || pos > self.capacity
            || tokens.len() > self.capacity - pos
            || tokens.iter().any(|&id| id as usize >= self.vocab)
            || (all && tokens.len() > 16)
        {
            return Err("invalid Metal tokens or context".into());
        }
        let rows = if all { tokens.len() } else { 1 };
        let mut output = if winner.is_some() {
            vec![]
        } else {
            vec![0.; rows * self.vocab]
        };
        let argmax = winner.map_or(std::ptr::null_mut(), |v| v as *mut _);
        let mut chunks = tokens.chunks(128).peekable();
        while let Some(batch) = chunks.next() {
            let last = chunks.peek().is_none();
            // SAFETY: bounds above cover the graph's allocated KV, 128 input IDs,
            // and up to 16 output rows. Only the last chunk writes a result.
            if !unsafe {
                oxe_mlx_step(
                    self.ptr.as_ptr(),
                    batch.as_ptr(),
                    batch.len() as _,
                    pos as _,
                    if last { rows as _ } else { 0 },
                    output.as_mut_ptr(),
                    if last { argmax } else { std::ptr::null_mut() },
                )
            } {
                return Err("Metal MLX command failed".into());
            }
            pos += batch.len();
        }
        if output.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite logits".into());
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    unsafe extern "C" {
        fn oxe_mlx_test_project(
            g: *mut c_void,
            input: *const f32,
            output: *mut f32,
            m: u32,
        ) -> bool;
    }
    fn compare(a: &[f32], b: &[f32], limit: f32) {
        assert_eq!(a.len(), b.len());
        let top = |x: &[f32]| (0..x.len()).max_by(|&i, &j| x[i].total_cmp(&x[j])).unwrap();
        for (x, y) in a.as_chunks::<64>().0.iter().zip(b.as_chunks::<64>().0) {
            assert!(x.iter().all(|v| v.is_finite()));
            let err = x
                .iter()
                .zip(y)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max);
            assert!(err < limit, "maximum absolute error {err}");
            assert_eq!(top(x), top(y));
        }
    }
    #[test]
    fn ineligible_model_skips_metal_before_graph_creation() {
        let dir = std::env::temp_dir().join(format!("mlx-ineligible-{}", std::process::id()));
        crate::testkit::mlx_fixture(&dir, "qwen2", 4, true);
        let mut model = Model::open(&dir).unwrap();
        assert!(model.metal_eligible());
        model.bits = 0;
        assert!(!model.metal_eligible());
        assert!(Graph::select(&model, 128).unwrap().is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    #[ignore = "requires a physical Apple Silicon GPU"]
    fn mlx_metal_scalar_and_replay() {
        for (arch, bits) in [("qwen2", 4), ("qwen3", 8)] {
            let path =
                std::env::temp_dir().join(format!("mlx-metal-{arch}-{}", std::process::id()));
            crate::testkit::mlx_fixture(&path, arch, bits, true);
            let mut model = Model::open(&path).unwrap();
            let mut graph = Graph::open(&model, 128, true).unwrap().unwrap();
            let mat = model.matrix("model.embed_tokens", 64, 64).unwrap();
            for m in [1, 7, 8, 9, 12, 13, 15, 16, 35] {
                let x: Vec<_> = (0..m * 64)
                    .map(|i| ((i * 31 % 97) as f32 - 48.) / 53.)
                    .collect();
                let mut y = vec![0.; x.len()];
                // SAFETY: the fixture's square projection reads and writes m*64 floats.
                assert!(unsafe {
                    oxe_mlx_test_project(graph.ptr.as_ptr(), x.as_ptr(), y.as_mut_ptr(), m as _)
                });
                compare(&y, &mat.portable(&x), 1e-5);
                if (8..=16).contains(&m) {
                    let mut plain = [0.; 64];
                    for (input, row) in std::iter::zip(x.as_chunks::<64>().0, y.as_chunks::<64>().0)
                    {
                        // SAFETY: both slices hold one complete 64-element row.
                        assert!(unsafe {
                            oxe_mlx_test_project(
                                graph.ptr.as_ptr(),
                                input.as_ptr(),
                                plain.as_mut_ptr(),
                                1,
                            )
                        });
                        assert!(plain
                            .iter()
                            .zip(row)
                            .all(|(a, b)| a.to_bits() == b.to_bits()));
                    }
                }
            }
            model.scalar = true;
            let mut cpu = model.cache(128).unwrap();
            let prompt: Vec<_> = (0..71).map(|i| (i * 17) % 64).collect();
            let row = graph.run(0, &prompt, false, None).unwrap();
            compare(&row, &model.forward(&mut cpu, &prompt).unwrap(), 1e-4);
            let ids = [1, 9, 33, 17, 0, 3, 8];
            let rows = graph.run(prompt.len(), &ids, true, None).unwrap();
            compare(&rows, &model.verify(&mut cpu, &ids).unwrap(), 1e-4);
            for (i, &id) in ids.iter().enumerate() {
                let plain = graph.run(prompt.len() + i, &[id], false, None).unwrap();
                assert_eq!(plain, rows[i * 64..(i + 1) * 64]);
            }
            assert_eq!(row, graph.run(0, &prompt, false, None).unwrap());
            std::fs::remove_dir_all(path).unwrap();
        }
    }
}
