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
