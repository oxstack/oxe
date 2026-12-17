//! Batch-one CPU reference runner. CHW latents (16 channels, or 128 packed channels for Klein).
//! [Runner::open] compiles a trusted profile once. [Runner::with_backend] selects
//! a prepared [ImageKernels] implementation. Both default to [Mode::Strict].
//! For accelerated projections, pass [Mode::Fast] to [Runner::with_kernels]
//! and construct the device from the validated weights and compiled program.
//! Attention, normalization, RoPE and one-row conditioning remain on CPU.
//! [Runner::program] exposes the
//! instruction stream for inspection. Only the compiler creates runnable programs.
//! Klein and Qwen-Image are experimental and have miniature smoke coverage.
//! Cross-attention is exercised with synthetic projections.
//!
//! For [Runner::velocity] the caller supplies model time (1 - sigma for Z-Image, sigma for FLUX).
use crate::{
    reference::{self, rms_with_eps, silu},
    types::Dims,
};
use image_spec::{ArchitectureSpec, ExecutionStatus, Variant};
mod weights;
type Result<T> = std::result::Result<T, String>;
type Rows = Vec<f32>;
type Position = [i32; 4];
pub mod ir;
mod kernels;
use ir::{Attention, Embedding, Input, Join, Layout, Op, Reg};
pub use kernels::*;
pub use weights::Weights;
use Reg::*;

pub struct Runner<K = Cpu> {
    spec: ArchitectureSpec,
    dims: Dims,
    ops: Vec<Op>,
    w: Weights,
    kernels: K,
}
pub struct Step<'a> {
    pub latent: &'a [f32],
    pub height: usize,
    pub width: usize,
    pub time: f32,
    /// Unpadded Qwen3 or T5 rows.
    pub context: &'a [f32],
    pub pooled: Option<&'a [f32]>,
    pub guidance: Option<f32>,
}
fn finite(x: &[f32]) -> bool {
    x.iter().all(|v| v.is_finite())
}
fn activate(mut x: Rows, f: fn(f32) -> f32) -> Rows {
    for v in &mut x {
        *v = f(*v)
    }
    x
}
fn gelu(x: f32) -> f32 {
    0.5 * x * (1. + (0.7978846 * x * (1. + 0.044715 * x * x)).tanh())
}
fn sinusoid(t: f32) -> Rows {
    let mut v = vec![0.; 256];
    for i in 0..128 {
        let a = t * 1000. * (-10000f32.ln() * i as f32 / 128.).exp();
        (v[i + 128], v[i]) = a.sin_cos();
    }
    v
}
fn residual(x: &mut [f32], y: &[f32], gate: &[f32]) {
    for ((v, a), g) in x.iter_mut().zip(y).zip(gate.iter().cycle()) {
        *v += a * g
    }
}
fn patch_indices(h: usize, w: usize, layout: Layout) -> impl Iterator<Item = usize> {
    if matches!(layout, Layout::Packed) {
        return Box::new((0..h * w * 128).map(move |i| i % 128 * h * w + i / 128))
            as Box<dyn Iterator<Item = usize>>;
    }
    let z = matches!(layout, Layout::SpatialFirst);
    Box::new((0..h * w * 16).map(move |i| {
        let (p, j) = (i / 64, i % 64);
        let (c, d) = if z { (j % 16, j / 16) } else { (j / 4, j % 4) };
        (c * h + 2 * (p / (w / 2)) + d / 2) * w + 2 * (p % (w / 2)) + d % 2
    }))
}
impl<K: ImageKernels> Runner<K> {
    pub fn spec(&self) -> &ArchitectureSpec {
        &self.spec
    }
    /// Scope is the loaded transformer with external conditioning, never pipeline registration.
    pub fn dit_status(&self) -> ExecutionStatus {
        match self.spec.variant {
            Variant::ZImageTurbo | Variant::Schnell => ExecutionStatus::ExecutionReady,
            _ => ExecutionStatus::RecognizedPending,
        }
    }
    pub fn program(&self) -> &[Op] {
        &self.ops
    }
    pub fn velocity(&self, s: Step<'_>) -> Result<Rows> {
        self.run(s, None)
    }
    pub fn euler(&self, mut s: Step<'_>, next: f32) -> Result<Rows> {
        let sigma = s.time;
        if !(0.0..=1.).contains(&sigma) || !(0.0..=sigma).contains(&next) {
            return Err("expected descending sigmas".into());
        }
        if matches!(self.ops.last(), Some(Op::Scheduler { reverse: true })) {
            s.time = 1. - sigma;
        }
        self.run(s, Some(next - sigma))
    }
    fn linear(&self, p: &str, x: &[f32]) -> Result<Rows> {
        self.kernels
            .linear_group(&self.w, &[(p, x)])?
            .pop()
            .ok_or_else(|| "missing projection".into())
    }
    fn run(&self, s: Step<'_>, dt: Option<f32>) -> Result<Rows> {
        let Some(Op::Patchify(layout)) = self.ops.first().cloned() else {
            return Err("missing patch layout".into());
        };
        let packed = matches!(layout, Layout::Packed);
        let tile = if packed { 1 } else { 2 };
        let (h, w) = (s.height, s.width);
        let c = self.spec.text.context_width as usize;

        if h == 0
            || w == 0
            || h > 1024
            || w > 1024
            || !h.is_multiple_of(tile)
            || !w.is_multiple_of(tile)
            || h * w / (tile * tile) > 4096
            || s.latent.len() != h * w * if packed { 128 } else { 16 }
            || s.context.is_empty()
            || !s.context.len().is_multiple_of(c)
            || s.context.len() / c > 1024
            || !finite(s.latent)
            || !finite(s.context)
            || !(0.0..=1.).contains(&s.time)
        {
            return Err(
                "invalid latent, time or context (max 4096 patches, 1024 text rows)".into(),
            );
        }
        if s.pooled.map(|p| p.len() as u64) != self.spec.text.pooled_width
            || s.pooled.is_some_and(|p| !finite(p))
            || s.guidance.is_some() != (self.spec.variant == Variant::Dev)
            || s.guidance.is_some_and(|g| !g.is_finite())
        {
            return Err("expected pooled CLIP for FLUX.1 and guidance only for Dev".into());
        }
        let (width, m, d) = (self.dims.hidden, self.dims.mlp, self.dims.head_dim);
        let (gh, gw) = (h / tile, w / tile);
        let real = gh * gw;
        let nt = s.context.len() / c;
        let mut pos: [Vec<Position>; 9] = Default::default();
        let mut rows: [Rows; 9] = Default::default();
        let mut split = 0;

        let mut program = self.ops.iter().peekable();
        while let Some(op) = program.next() {
            match op {
                Op::Patchify(layout) => {
                    rows[X as usize] = patch_indices(h, w, *layout).map(|i| s.latent[i]).collect();
                    rows[T as usize] = s.context.to_vec();
                    let base = gh.max(gw).div_ceil(2) as i32;
                    pos[T as usize] = (0..nt)
                        .map(|i| match layout {
                            Layout::Packed => [0, 0, 0, i as i32],
                            Layout::Centered => {
                                [base + i as i32, base + i as i32, base + i as i32, 0]
                            }
                            Layout::SpatialFirst => [i as i32 + 1, 0, 0, 0],
                            _ => [0; 4],
                        })
                        .collect();
                    pos[X as usize] = (0..real)
                        .map(|i| {
                            let (r, c) = ((i / gw) as i32, (i % gw) as i32);
                            match layout {
                                Layout::Centered => {
                                    [0, r - (gh / 2) as i32, c - (gw / 2) as i32, 0]
                                }
                                _ => [0, r, c, 0],
                            }
                        })
                        .collect();
                }
                Op::Embed(Embedding::Project(input, p, q)) => {
                    let v = match input {
                        Input::TimeStep => sinusoid(s.time),
                        Input::Guidance => sinusoid(s.guidance.ok_or("missing guidance")?),
                        Input::Pooled => s.pooled.ok_or("missing pool")?.to_vec(),
                    };
                    let y = self.linear(q, &activate(self.linear(p, &v)?, silu))?;
                    let t = &mut rows[Time as usize];
                    if t.is_empty() {
                        *t = y
                    } else {
                        residual(t, &y, &[1.])
                    }
                }
                Op::Embed(Embedding::Activate) => {
                    for v in &mut rows[Time as usize] {
                        *v = silu(*v)
                    }
                }
                Op::Embed(Embedding::Pad(dst, key, multiple)) => {
                    let y = &mut rows[*dst as usize];
                    let pad = self.w.get(key)?;
                    if matches!(dst, X) {
                        let start = pos[T as usize].len() as i32 + 1;
                        for p in &mut pos[X as usize] {
                            p[0] = start;
                        }
                    }
                    let p = &mut pos[*dst as usize];
                    while !y.len().is_multiple_of(multiple * width) {
                        y.extend_from_slice(&pad);
                        p.push(if matches!(dst, X) {
                            [0; 4]
                        } else {
                            [p.len() as i32 + 1, 0, 0, 0]
                        });
                    }
                }
                Op::Linear(src, dst, path) => {
                    // A group ends at the first dependency on an earlier output.
                    let mut group = vec![(path.as_str(), rows[*src as usize].as_slice())];
                    let mut destinations = vec![*dst];
                    while let Some(Op::Linear(input, output, name)) = program.peek() {
                        if destinations.contains(input) || destinations.contains(output) {
                            break;
                        }
                        group.push((name.as_str(), rows[*input as usize].as_slice()));
                        destinations.push(*output);
                        program.next();
                    }
                    let outputs = self.kernels.linear_group(&self.w, &group)?;
                    if outputs.len() != destinations.len() {
                        return Err("wrong projection count".into());
                    }
                    for (reg, y) in destinations.into_iter().zip(outputs) {
                        rows[reg as usize] = y;
                    }
                }
                Op::Norm(src, dst, key, eps) => {
                    let mut y = if src == dst {
                        std::mem::take(&mut rows[*src as usize])
                    } else {
                        rows[*src as usize].clone()
                    };
                    self.kernels
                        .norm_mod(&mut y, Normalization::Rms(&self.w.get(key)?, *eps))?;
                    rows[*dst as usize] = y;
                }
                Op::Modulate {
                    src,
                    dst,
                    params,
                    offset,
                    scale_only,
                } => {
                    let mut y = if src == dst {
                        std::mem::take(&mut rows[*src as usize])
                    } else {
                        rows[*src as usize].clone()
                    };
                    let b = &rows[*params as usize][offset * width..];
                    self.kernels.norm_mod(
                        &mut y,
                        if *scale_only {
                            Normalization::Scale(&b[..width])
                        } else {
                            Normalization::Adaptive(&b[..2 * width])
                        },
                    )?;
                    rows[*dst as usize] = y;
                }
                Op::QkNorm(reg, keys, eps) => {
                    let [q, k] = keys;
                    self.kernels.norm_mod(
                        &mut rows[*reg as usize],
                        Normalization::Qk {
                            hidden: width,
                            scales: [&self.w.get(q)?, &self.w.get(k)?],
                            eps: *eps,
                        },
                    )?;
                }
                Op::Rope {
                    reg,
                    positions,
                    axes,
                    theta,
                } => {
                    let mut pe = Vec::with_capacity(2 * d);
                    for (r, p) in rows[*reg as usize]
                        .chunks_mut(3 * width)
                        .zip(&pos[*positions as usize])
                    {
                        pe.clear();
                        for (&id, &n) in p.iter().zip(axes) {
                            for j in (0..n).step_by(2) {
                                let (s, c) =
                                    (id as f32 * theta.powf(-(j as f32) / n as f32)).sin_cos();
                                pe.extend([c, -s, s, c]);
                            }
                        }
                        for head in r[..2 * width].chunks_mut(d) {
                            reference::rope(head, &pe)
                        }
                    }
                }
                Op::Attention(kind, q, kv) => {
                    rows[*q as usize] = attend(
                        &self.kernels,
                        *kind,
                        self.dims,
                        &rows[*q as usize],
                        &rows[*kv as usize],
                    )?;
                }
                Op::Mlp { reg, gated, qkv } => {
                    let y = std::mem::take(&mut rows[*reg as usize]);
                    let prefix = if qkv.is_some() { 3 * width } else { 0 };
                    if let Some(dst) = qkv {
                        rows[*dst as usize].clear();
                    }
                    let mut result = Vec::new();
                    for r in y.chunks(prefix + if *gated { 2 * m } else { m }) {
                        if let Some(dst) = qkv {
                            rows[*dst as usize].extend_from_slice(&r[..prefix]);
                        }
                        let up = &r[prefix..];
                        if *gated {
                            result.extend((0..m).map(|i| silu(up[i]) * up[m + i]))
                        } else {
                            result.extend(up.iter().copied().map(gelu))
                        }
                    }
                    rows[*reg as usize] = result;
                }
                Op::Residual(dst, src, gate) => {
                    let y = std::mem::take(&mut rows[*src as usize]);
                    let g = if let Some((b, i, tanh)) = gate {
                        let v = rows[*b as usize][i * width..(i + 1) * width].to_vec();
                        if *tanh {
                            activate(v, f32::tanh)
                        } else {
                            v
                        }
                    } else {
                        vec![1.]
                    };
                    residual(&mut rows[*dst as usize], &y, &g);
                }
                Op::StreamConcat(left, right, dst, join) => {
                    let (l, r, o) = (*left as usize, *right as usize, *dst as usize);
                    let mut a = std::mem::take(&mut rows[l]);
                    let b = std::mem::take(&mut rows[r]);
                    if matches!(join, Join::Features) {
                        rows[o] = a
                            .chunks(width)
                            .zip(b.chunks(m))
                            .flat_map(|(x, y)| x.iter().chain(y).copied())
                            .collect();
                    } else {
                        split = if matches!(join, Join::Qkv) {
                            a.len() / 3
                        } else {
                            a.len()
                        };
                        a.extend(b);
                        rows[o] = a;
                        let mut p = std::mem::take(&mut pos[l]);
                        p.append(&mut pos[r]);
                        pos[o] = p;
                    }
                }
                Op::StreamSplit(src, left, right) => {
                    let mut a = std::mem::take(&mut rows[*src as usize]);
                    rows[*right as usize] = a.split_off(split);
                    rows[*left as usize] = a;
                }
                Op::FinalLayer(params, out, scale_only) => {
                    let t = std::mem::take(&mut rows[Time as usize]);
                    let mut b = if *scale_only { vec![0.; width] } else { vec![] };
                    b.extend(self.linear(params, &t)?);
                    let x = &mut rows[X as usize][..real * width];
                    self.kernels.norm_mod(x, Normalization::Adaptive(&b))?;
                    rows[X as usize] = self.linear(out, x)?;
                }
                Op::Scheduler { reverse } => {
                    let y = &rows[X as usize];
                    if y.len() != s.latent.len() {
                        return Err("invalid velocity size".into());
                    }
                    let mut v = vec![0.; y.len()];
                    for (i, &a) in patch_indices(h, w, layout).zip(y) {
                        v[i] = match dt {
                            Some(step) => s.latent[i] + (if *reverse { -step } else { step }) * a,
                            None => a,
                        };
                    }
                    if !finite(&v) {
                        return Err("invalid velocity".into());
                    }
                    return Ok(v);
                }
            }
        }
        Err("missing scheduler".into())
    }
}
fn attend(
    kernels: &impl ImageKernels,
    kind: Attention,
    d: Dims,
    queries: &[f32],
    memory: &[f32],
) -> Result<Rows> {
    let h = d.hidden;
    if matches!(kind, Attention::Cross) {
        let mut k = Vec::with_capacity(memory.len() / 2);
        let mut v = Vec::with_capacity(memory.len() / 2);
        for row in memory.chunks(2 * h) {
            k.extend_from_slice(&row[..h]);
            v.extend_from_slice(&row[h..]);
        }
        return kernels.attention(kind, d, queries, &k, &v);
    }
    let part = |x: &[f32], i: usize| {
        x.chunks(3 * h)
            .flat_map(|r| r[i * h..(i + 1) * h].iter().copied())
            .collect::<Rows>()
    };
    kernels.attention(
        kind,
        d,
        &part(queries, 0),
        &part(memory, 1),
        &part(memory, 2),
    )
}
