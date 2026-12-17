//! Prepared backend boundary. Weight names are logical (after alias resolution).
use super::*;
#[derive(Clone, Copy, Debug)]
pub enum Format {
    Gguf,
    SafeTensors,
}
pub enum Normalization<'a> {
    Rms(&'a [f32], f64),
    Adaptive(&'a [f32]),
    Scale(&'a [f32]),
    /// Normalize Q and K by head in packed [token, 3, hidden] rows.
    Qk {
        hidden: usize,
        scales: [&'a [f32]; 2],
        eps: f64,
    },
}
/// Row-major input and output. Backends can retain device resources across steps.
pub trait ImageKernels: Sized {
    const FAST_ONLY: bool = false;
    fn prepare(weights: &Weights, format: Format) -> Result<Self>;
    fn linear_group(&self, weights: &Weights, group: &[(&str, &[f32])]) -> Result<Vec<Rows>>;
    fn attention(&self, kind: Attention, d: Dims, q: &[f32], k: &[f32], v: &[f32]) -> Result<Rows>;
    fn norm_mod(&self, x: &mut [f32], norm: Normalization<'_>) -> Result<()>;
    /// Same-padding stride-one convolution. CHW input, OIHW weights.
    fn conv(
        &self,
        input: &[f32],
        shape: [usize; 3],
        weights: &[f32],
        bias: &[f32],
        kernel: usize,
    ) -> Result<Rows>;
}
/// Same lanes and final FP64 reduction as reference::dot. Separate multiply
/// and add are intentional. FMA would change strict-mode rounding.
#[inline]
pub(super) fn projection_dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    if a.len() == b.len() && a.len().is_multiple_of(8) {
        #[cfg(target_arch = "aarch64")]
        use std::arch::aarch64::{
            vaddq_f32 as add, vld1q_f32 as load, vmulq_f32 as mul, vst1q_f32 as store,
        };
        #[cfg(target_arch = "x86_64")]
        use std::arch::x86_64::{
            _mm_add_ps as add, _mm_loadu_ps as load, _mm_mul_ps as mul, _mm_storeu_ps as store,
        };
        let mut lanes = [0f32; 8];
        // SAFETY: SSE is baseline on x86_64 and NEON is feature gated.
        // Each unaligned load/store touches four floats within an eight-float array.
        unsafe {
            let mut lo = load(lanes.as_ptr());
            let mut hi = lo;
            for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
                lo = add(lo, mul(load(x.as_ptr()), load(y.as_ptr())));
                hi = add(hi, mul(load(x[4..].as_ptr()), load(y[4..].as_ptr())));
            }
            store(lanes.as_mut_ptr(), lo);
            store(lanes[4..].as_mut_ptr(), hi);
        }
        return lanes.iter().map(|&v| v as f64).sum::<f64>() as f32;
    }
    reference::dot(a, b)
}

#[test]
fn projection_dot_preserves_reference_order() {
    let data: Vec<_> = (0..4097)
        .map(|i| ((i * 367 % 103) as f32 - 51.) / 37.)
        .collect();
    for n in [1, 7, 8, 16, 65, 256, 4096] {
        let (a, b) = (&data[..n], &data[1..=n]);
        assert_eq!(
            projection_dot(a, b).to_bits(),
            reference::dot(a, b).to_bits()
        );
    }
}

pub struct Cpu;
impl ImageKernels for Cpu {
    fn prepare(_: &Weights, _: Format) -> Result<Self> {
        Ok(Self)
    }
    fn linear_group(&self, w: &Weights, group: &[(&str, &[f32])]) -> Result<Vec<Rows>> {
        group.iter().map(|(p, x)| w.linear(p, x)).collect()
    }
    fn attention(&self, kind: Attention, d: Dims, q: &[f32], k: &[f32], v: &[f32]) -> Result<Rows> {
        if d.hidden == 0
            || d.head_dim == 0
            || d.heads.checked_mul(d.head_dim) != Some(d.hidden)
            || k.is_empty()
            || k.len() != v.len()
            || !k.len().is_multiple_of(d.hidden)
            || !q.len().is_multiple_of(d.hidden)
            || (!matches!(kind, Attention::Cross) && q.len() != k.len())
        {
            return Err("invalid attention shape".into());
        }
        Ok(reference::attn_stage(
            d,
            q,
            k,
            v,
            k.len() / d.hidden,
            0,
            q.len() / d.hidden,
        ))
    }
    fn norm_mod(&self, x: &mut [f32], norm: Normalization<'_>) -> Result<()> {
        use Normalization::*;
        let width = match norm {
            Qk {
                hidden,
                scales,
                eps,
            } => {
                let stride = hidden.checked_mul(3).ok_or("invalid QKV stride")?;
                if hidden == 0
                    || !x.len().is_multiple_of(stride)
                    || scales
                        .iter()
                        .any(|scale| scale.is_empty() || !hidden.is_multiple_of(scale.len()))
                {
                    return Err("invalid QK norm shape".into());
                }
                for row in x.chunks_mut(stride) {
                    for (part, scale) in row.chunks_mut(hidden).zip(scales) {
                        for head in part.chunks_mut(scale.len()) {
                            rms_with_eps(head, scale, eps);
                        }
                    }
                }
                return Ok(());
            }
            Rms(w, _) | Scale(w) => w.len(),
            Adaptive(m) if m.len().is_multiple_of(2) => m.len() / 2,
            Adaptive(_) => return Err("expected shift and scale".into()),
        };
        if width == 0 || !x.len().is_multiple_of(width) {
            return Err("invalid normalization shape".into());
        }
        let mut tmp = if matches!(norm, Adaptive(_)) {
            vec![0.; width]
        } else {
            Vec::new()
        };
        for row in x.chunks_mut(width) {
            match norm {
                Qk { .. } => unreachable!(),
                Rms(w, eps) => rms_with_eps(row, w, eps),
                Adaptive(m) => {
                    reference::layer_norm_modulate(row, &m[..width], &m[width..], &mut tmp);
                    row.copy_from_slice(&tmp)
                }
                Scale(w) => {
                    for (v, s) in row.iter_mut().zip(w) {
                        *v *= 1. + s
                    }
                }
            }
        }
        Ok(())
    }
    fn conv(
        &self,
        input: &[f32],
        [c, h, w]: [usize; 3],
        weights: &[f32],
        bias: &[f32],
        kernel: usize,
    ) -> Result<Rows> {
        let size = |a: [usize; 4]| a.into_iter().try_fold(1usize, usize::checked_mul);
        if [c, h, w, bias.len()].contains(&0)
            || !matches!(kernel, 1 | 3)
            || size([c, h, w, 1]) != Some(input.len())
            || size([bias.len(), c, kernel, kernel]) != Some(weights.len())
        {
            return Err("invalid convolution".into());
        }
        let n = size([bias.len(), h, w, 1])
            .filter(|&n| n <= 1 << 27)
            .ok_or("convolution output exceeds 512 MiB")?;
        let mut out = vec![0.; n];
        for (i, y) in out.iter_mut().enumerate() {
            let o = i / (h * w);
            *y = bias[o];
            for a in 0..c {
                for r in 0..kernel {
                    for s in 0..kernel {
                        let row = (i / w % h + r).wrapping_sub(kernel / 2);
                        let col = (i % w + s).wrapping_sub(kernel / 2);
                        if row < h && col < w {
                            *y += input[(a * h + row) * w + col]
                                * weights[((o * c + a) * kernel + r) * kernel + s];
                        }
                    }
                }
            }
        }
        Ok(out)
    }
}

#[test]
fn convolution_padding_and_channels() {
    let input = [1., 2., 3., 4., 5., 6., 7., 8.];
    assert_eq!(
        Cpu.conv(&input, [2, 2, 2], &[2., -1.], &[1.], 1).unwrap(),
        [-2., -1., 0., 1.]
    );
    assert_eq!(
        Cpu.conv(&input, [2, 2, 2], &[1.; 18], &[0.], 3).unwrap(),
        [36.; 4]
    );
    assert!(Cpu
        .conv(&input, [2, usize::MAX, 2], &[1.; 18], &[0.], 3)
        .is_err());
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Strict,
    Fast,
}

/// Opt-in devices accelerate token projections only. Returning None selects CPU.
pub trait FastProjection: Sized {
    fn project(
        &self,
        weights: &Weights,
        name: &str,
        x: &[f32],
        k: usize,
        o: usize,
    ) -> Result<Option<Vec<f32>>>;
}

impl<T: FastProjection> ImageKernels for T {
    const FAST_ONLY: bool = true;
    fn prepare(_: &Weights, _: Format) -> Result<Self> {
        Err("use Runner::with_kernels in :fast mode".into())
    }
    fn linear_group(&self, w: &Weights, group: &[(&str, &[f32])]) -> Result<Vec<Rows>> {
        group
            .iter()
            .map(|&(path, x)| {
                let name = format!("{path}.weight");
                let [o, k] = w
                    .matrix_shape(&name)
                    .ok_or_else(|| format!("missing {name}"))?;
                if !x.len().is_multiple_of(k) {
                    return Err(format!("invalid input for {path}"));
                }
                if k < 128 || x.len() <= k || path.contains("modulation") || path.contains("_mod.")
                {
                    return w.linear(path, x);
                }
                let Some(mut y) = self.project(w, &name, x, k, o)? else {
                    return w.linear(path, x);
                };
                if (x.len() / k).checked_mul(o) != Some(y.len()) {
                    return Err("invalid projection result".into());
                }
                let bias = format!("{path}.bias");
                if w.matrix_shape(&bias).is_some() {
                    let b = w.get(&bias)?;
                    if b.len() != o {
                        return Err("invalid projection bias".into());
                    }
                    for (v, b) in y.iter_mut().zip(b.iter().cycle()) {
                        *v += b
                    }
                }
                if !finite(&y) {
                    return Err(format!("nonfinite projection {path}"));
                }
                Ok(y)
            })
            .collect()
    }
    fn attention(&self, kind: Attention, d: Dims, q: &[f32], k: &[f32], v: &[f32]) -> Result<Rows> {
        Cpu.attention(kind, d, q, k, v)
    }
    fn norm_mod(&self, x: &mut [f32], norm: Normalization<'_>) -> Result<()> {
        Cpu.norm_mod(x, norm)
    }
    fn conv(
        &self,
        x: &[f32],
        shape: [usize; 3],
        w: &[f32],
        b: &[f32],
        kernel: usize,
    ) -> Result<Rows> {
        Cpu.conv(x, shape, w, b, kernel)
    }
}

/// Apple Silicon :fast projections, with checkpoint-local resident buffers.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub struct MetalKernels;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
impl FastProjection for MetalKernels {
    fn project(
        &self,
        w: &Weights,
        name: &str,
        x: &[f32],
        k: usize,
        o: usize,
    ) -> Result<Option<Vec<f32>>> {
        if w.matrix_shape(name) != Some([o, k])
            || k == 0
            || x.len() / k < 256
            || k > 16384
            || !(k | o).is_multiple_of(8)
            || matches!(std::env::var("OXE_METAL").as_deref(), Ok("off" | "sme"))
        {
            return Ok(None);
        }
        w.metal
            .lock()
            .map_err(|_| "Metal cache poisoned")?
            .project(name, x, k, o, || w.get(name))
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
#[test]
fn metal_projection_parity() {
    let w = Weights::projection_fixture(128, 32);
    let x = (0..1025 * 128)
        .map(|i| ((i % 31) as f32 - 15.) / 32.)
        .collect::<Vec<_>>();
    let group = [("p", x.as_slice())];
    let expected = Cpu.linear_group(&w, &group).unwrap();
    let actual = MetalKernels.linear_group(&w, &group).unwrap();
    assert_eq!(actual[0].len(), expected[0].len());
    assert!(actual[0]
        .iter()
        .zip(&expected[0])
        .all(|(a, b)| (a - b).abs() < 1e-4));
    if oxe_gpu::image::metal::forced() {
        assert!(MetalKernels
            .project(&w, "p.weight", &x, 128, 32)
            .unwrap()
            .is_some());
    }
}
