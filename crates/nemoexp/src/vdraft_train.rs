//! In-process Nano distillation. The tape stores only three positions.
//! Weight gradients are rank <= 3 plus sparse tied embedding contributions.
//! Reconstruct them one row at a time for clipping and AdamW.
#[cfg(feature = "vdraft")]
pub(crate) mod online;
#[cfg(feature = "vdraft")]
pub use crate::engine::vtcm::Standalone;
#[cfg(feature = "vdraft")]
pub use online::{capture, Active};
mod pack;
mod warm;
pub use warm::WarmKv;
mod simd;
use half::f16;
use rayon::prelude::*;
use simd::{axpy, dot};

pub const H: usize = 3072;
pub const V: usize = 8192;
pub const K: usize = 32;
const D: usize = 384;
const T: usize = 3;
const SHAPES: [(usize, usize); 10] = [
    (D, H + D),
    (640, D),
    (D, D),
    (1024, D),
    (D, 1024),
    (640, D),
    (D, D),
    (1024, D),
    (D, 1024),
    (V, D),
];

#[derive(Clone, Default)]
pub struct Edge {
    pub seed: u32,
    pub top: [(u32, f32); K],
}

struct Param {
    w: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}
impl Param {
    fn new(w: Vec<f32>) -> Self {
        Self {
            m: vec![0.; w.len()],
            v: vec![0.; w.len()],
            w,
        }
    }
}

struct Matrix {
    fake: Vec<f32>,
    quantized: Option<Quantized>,
    param: Param,
    cols: usize,
    rows: usize,
    x: Vec<f32>,
    y: Vec<f32>,
    dx: Vec<f32>,
    dy: Vec<f32>,
}

// Keep the two projection scales separate. The DSP computes the hidden
// contribution once and consumes the exact signed embedding bytes.
struct Quantized {
    weights: Vec<i8>,
    scales: Vec<f32>,
}
impl Quantized {
    fn project(&self, x: &mut [f32], y: &mut [f32], embedding: Option<(&Self, usize)>) {
        let mut q = [0i8; H + D];
        let k = x.len();
        let split = if embedding.is_some() { H } else { k };
        let max = x[..split].iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = max * (1. / 127.);
        if max > 0. {
            let inv = 127. / max;
            for (out, &v) in q.iter_mut().zip(&x[..split]) {
                *out = (v * inv).round_ties_even().clamp(-127., 127.) as i8
            }
        }
        let mut extra = 0.;
        if let Some((head, id)) = embedding {
            q[H..].copy_from_slice(&head.weights[id * D..][..D]);
            extra = head.scales[id];
        }
        // Retain the actual operands for the straight-through weight gradient.
        for (i, v) in x.iter_mut().enumerate() {
            *v = q[i] as f32 * if i < split { scale } else { extra };
        }
        // At most 3072 products of signed bytes, well within i32.
        let product = |a: &[i8], b: &[i8]| {
            a.iter()
                .zip(b)
                .map(|(&u, &v)| i32::from(u) * i32::from(v))
                .sum::<i32>() as f32
        };
        y.par_iter_mut().enumerate().for_each(|(r, dst)| {
            let row = &self.weights[r * k..][..k];
            *dst = product(&row[..split], &q[..split]) * self.scales[r] * scale;
            if split < k {
                *dst += product(&row[split..], &q[split..k]) * self.scales[r] * extra
            }
        });
    }
}
impl Matrix {
    fn new((rows, cols): (usize, usize), seed: &mut u64, eval: bool) -> Self {
        let scale = (3. / cols as f32).sqrt();
        let w = if eval {
            vec![0.; rows * cols]
        } else {
            (0..rows * cols)
                .map(|_| {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((*seed >> 32) as i32 as f32 / 2147483648.) * scale
                })
                .collect()
        };
        Self {
            param: if eval {
                Param {
                    w,
                    m: vec![],
                    v: vec![],
                }
            } else {
                Param::new(w)
            },
            fake: vec![],
            quantized: None,
            cols,
            rows,
            x: vec![0.; T * cols],
            dx: vec![0.; T * cols],
            y: vec![0.; T * rows],
            dy: vec![0.; T * rows],
        }
    }
    fn forward(&mut self, n: usize, embed: Option<(&Quantized, &[usize])>) {
        let k = self.cols;
        if let Some(q) = &self.quantized {
            for t in 0..n {
                q.project(
                    &mut self.x[t * k..][..k],
                    &mut self.y[t * self.rows..][..self.rows],
                    embed.map(|(head, ids)| (head, ids[t])),
                )
            }
            return;
        }
        // Process a cache tile across all RHS before moving to the next.
        let (y0, tail) = self.y.split_at_mut(self.rows);
        let (y1, y2) = tail.split_at_mut(self.rows);
        y0.par_chunks_mut(16)
            .zip(y1.par_chunks_mut(16))
            .zip(y2.par_chunks_mut(16))
            .enumerate()
            .for_each(|(block, ((a, b), c))| {
                for i in 0..a.len() {
                    let start = (16 * block + i) * k;
                    let row = &self.param.w[start..start + k];
                    if n == 3 {
                        [a[i], b[i], c[i]] = simd::triple(row, &self.x);
                        continue;
                    }
                    a[i] = dot(row, &self.x[..k]);
                    if n > 1 {
                        b[i] = dot(row, &self.x[k..2 * k])
                    }
                }
            });
    }
    fn refresh(&mut self) {
        let q = self.quantized.as_mut().unwrap();
        self.param
            .w
            .par_chunks_exact(self.cols)
            .zip(q.weights.par_chunks_exact_mut(self.cols))
            .zip(q.scales.par_iter_mut())
            .zip(self.fake.par_chunks_exact_mut(self.cols))
            .for_each(|(((row, bytes), scale), fake)| {
                *scale = pack::scale(row);
                simd::fake_quant(row, bytes, fake, *scale);
            });
    }
    fn backward(&mut self, n: usize) {
        let weights = if self.fake.is_empty() {
            &self.param.w
        } else {
            &self.fake
        };
        let k = self.cols;
        self.dx[..n * k]
            .par_chunks_mut(k)
            .enumerate()
            .for_each(|(t, dx)| {
                dx.fill(0.);
                for (row, &g) in weights.chunks_exact(k).zip(&self.dy[t * self.rows..]) {
                    axpy(dx, row, g)
                }
            });
    }
}

struct Gradient<'a> {
    x: &'a [f32],
    dy: &'a [f32],
    rows: usize,
    seeds: &'a [usize],
    embed_dx: &'a [f32],
}
impl Gradient<'_> {
    fn row(&self, r: usize, out: &mut [f32]) {
        out.fill(0.);
        let k = out.len();
        for (t, &id) in self.seeds.iter().enumerate() {
            axpy(out, &self.x[t * k..][..k], self.dy[t * self.rows + r]);
            if self.rows == V && r == id {
                axpy(out, &self.embed_dx[t * (H + D) + H..][..D], 1.)
            }
        }
    }
}
struct Adam {
    rate: f32,
    clip: f32,
    m_corr: f32,
    v_corr: f32,
}
impl Adam {
    fn update(&self, w: &mut [f32], m: &mut [f32], v: &mut [f32], grad: &[f32]) {
        for i in 0..w.len() {
            let g = grad[i] * self.clip;
            m[i] = 0.9 * m[i] + 0.1 * g;
            v[i] = 0.999 * v[i] + 0.001 * g * g;
            w[i] -= self.rate
                * (0.01 * w[i] + m[i] * self.m_corr / ((v[i] * self.v_corr).sqrt() + 1e-8));
        }
    }
}

fn inv(x: &[f32]) -> f32 {
    (dot(x, x) / D as f32 + 1e-6).sqrt().recip()
}

fn rope(qkv: &mut [f32], sign: f64, base: u32) {
    for (t, row) in qkv.as_chunks_mut::<640>().0.iter_mut().enumerate() {
        for head in row[..512].as_chunks_mut::<64>().0 {
            let mut freq = 1.;
            for pair in head.as_chunks_mut::<2>().0 {
                let pos = base + t as u32;
                let (s, c) = (sign * f64::from(pos % 512) * freq).sin_cos();
                let (mut s, mut c) = (s as f32, c as f32);
                if pos >= 512 {
                    let (hs, hc) = (sign * f64::from(pos & !511) * freq).sin_cos();
                    let (hs, hc) = (hs as f32, hc as f32);
                    (s, c) = (hs * c + hc * s, hc * c - hs * s);
                }
                (pair[0], pair[1]) = (pair[0] * c - pair[1] * s, pair[0] * s + pair[1] * c);
                freq *= 0.749_894_209_332_455_9;
            }
        }
    }
}

fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for v in &mut *x {
        *v = (*v - max).exp();
        sum += *v
    }
    for v in x {
        *v /= sum
    }
}

// Mirror the single-chunk v73 attention path (at most three positions).
// The denominator uses FP32 probabilities, but PV consumes their FP16 copies.
fn probabilities(p: &mut [f32], max: f32) -> f32 {
    for x in p.iter_mut() {
        let y = (*x - max) * std::f32::consts::LOG2_E;
        let n = y.round_ties_even();
        let f = y - n;
        let poly = [
            0.009_618_129,
            0.055_504_11,
            0.240_226_5,
            std::f32::consts::LN_2,
            1.,
        ]
        .into_iter()
        .fold(0.001_333_355_8f32, |acc, c| acc.mul_add(f, c));
        *x = if y <= -126. {
            0.
        } else {
            poly * f32::from_bits(((n as i32 + 127) as u32) << 23)
        };
    }
    let mut lanes = [0.; 32];
    for (i, &v) in p.iter().enumerate() {
        lanes[i % 32] += v
    }
    for stride in [16, 8, 4, 2, 1] {
        for i in 0..stride {
            lanes[i] += lanes[i + stride]
        }
    }
    let sum = lanes[0];
    for x in p {
        *x = f16::from_f32(*x).to_f32()
    }
    sum
}
fn reciprocal(sum: f32) -> f32 {
    let mut r = f32::from_bits(0x7ef311c3u32.wrapping_sub(sum.to_bits()));
    for _ in 0..3 {
        r *= (-sum).mul_add(r, 2.)
    }
    r
}

fn device_inv(x: &[f32]) -> f32 {
    let mut lanes = [0f32; 32];
    for block in x.as_chunks::<32>().0 {
        for (a, &v) in lanes.iter_mut().zip(block) {
            *a = v.mul_add(v, *a)
        }
    }
    for stride in [16, 8, 4, 2, 1] {
        for i in 0..stride {
            lanes[i] += lanes[i + stride]
        }
    }
    let ms = lanes[0] * (1. / D as f32) + 1e-6;
    let mut y = f32::from_bits(0x5f375a86u32.wrapping_sub(ms.to_bits() >> 1));
    for _ in 0..3 {
        y *= 1.5 - 0.5 * ms * y * y
    }
    y
}

// Recompute the tiny causal softmax in reverse. Three query heads share each KV head.
fn attention(qkv: &mut Matrix, out: &mut Matrix, n: usize, back: bool, quant: bool) {
    if back {
        qkv.dy.fill(0.)
    } else {
        rope(&mut qkv.y[..640 * n], 1., 0);
        if quant {
            for row in qkv.y.as_chunks_mut::<640>().0.iter_mut().take(n) {
                for v in row {
                    *v = f16::from_f32(*v).to_f32()
                }
            }
        }
        out.x.fill(0.)
    }
    for t in 0..n {
        for h in 0..6 {
            let q = t * 640 + h * 64;
            let key = D + h / 3 * 64;
            let o = t * D + h * 64;
            let mut p = [0.; T];
            let mut dp = [0.; T];
            for j in 0..=t {
                let k = j * 640 + key;
                p[j] = dot(&qkv.y[q..][..64], &qkv.y[k..][..64]) / 8.;
                if back {
                    dp[j] = dot(&out.dx[o..][..64], &qkv.y[k + 128..][..64])
                }
            }
            let factor = if quant {
                let max = p[..=t].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                reciprocal(probabilities(&mut p[..=t], max))
            } else {
                softmax(&mut p[..=t]);
                1.
            };
            let mean = p.iter().zip(dp).map(|(a, b)| a * b).sum::<f32>();
            for j in 0..=t {
                let k = j * 640 + key;
                if back {
                    let ds = p[j] * (dp[j] - mean) / 8.;
                    axpy(&mut qkv.dy[q..][..64], &qkv.y[k..][..64], ds);
                    axpy(&mut qkv.dy[k..][..64], &qkv.y[q..][..64], ds);
                    axpy(&mut qkv.dy[k + 128..][..64], &out.dx[o..][..64], p[j]);
                } else {
                    axpy(&mut out.x[o..][..64], &qkv.y[k + 128..][..64], p[j])
                }
            }
            if quant {
                for v in &mut out.x[o..][..64] {
                    *v *= factor
                }
            }
        }
    }
    if back {
        rope(&mut qkv.dy[..640 * n], -1., 0)
    }
}

pub struct Trainer {
    layers: Vec<Matrix>,
    norm: Param,
    dnorm: Vec<f32>,
    ids: Vec<u32>,
    lookup: Vec<usize>,
    seeds: [usize; T],
    updates: usize,
}
impl Trainer {
    pub fn new(ids: Vec<u32>) -> Result<Self, String> {
        Self::allocate(ids, false)
    }
    /// Allocate once before entering the update loop. Adam always owns FP32 masters.
    pub fn enable_qat(&mut self) -> Result<(), String> {
        if self.layers[0].quantized.is_some() {
            return Err("expected FP32 trainer".into());
        }
        for a in &mut self.layers {
            a.fake = vec![0.; a.param.w.len()];
            a.quantized = Some(Quantized {
                weights: vec![0; a.param.w.len()],
                scales: vec![0.; a.rows],
            });
        }
        Ok(())
    }
    fn allocate(ids: Vec<u32>, eval: bool) -> Result<Self, String> {
        if ids.len() != V {
            return Err("expected 8192 shortlist ids".into());
        }
        let mut lookup = vec![V; 262144];
        for (i, &id) in ids.iter().enumerate() {
            let slot = lookup.get_mut(id as usize).ok_or("id outside Nano vocab")?;
            if *slot != V {
                return Err("duplicate shortlist id".into());
            }
            *slot = i;
        }
        let mut seed = 17;
        Ok(Self {
            layers: SHAPES
                .into_iter()
                .map(|s| Matrix::new(s, &mut seed, eval))
                .collect(),
            norm: Param::new(vec![1.; 5 * D]),
            dnorm: vec![0.; 5 * D],
            ids,
            lookup,
            seeds: [0; T],
            updates: 0,
        })
    }

    fn forward(&mut self, h: &[f32], n: usize, quant: bool, mut warm: Option<&mut WarmKv>) {
        let (proj, rest) = self.layers.split_at_mut(1);
        for (t, x) in proj[0]
            .x
            .as_chunks_mut::<{ H + D }>()
            .0
            .iter_mut()
            .take(n)
            .enumerate()
        {
            x[..H].copy_from_slice(h);
            x[H..].copy_from_slice(&rest[8].param.w[self.seeds[t] * D..][..D]);
        }
        proj[0].forward(n, rest[8].quantized.as_ref().map(|q| (q, &self.seeds[..])));
        for i in 0..5 {
            let (before, after) = self.layers.split_at_mut(2 * i + 1);
            let residual = &before[2 * i].y[..n * D];
            let (first, tail) = after.split_at_mut(1);
            let a = &mut first[0];
            for (x, y) in residual
                .as_chunks::<D>()
                .0
                .iter()
                .zip(a.x.as_chunks_mut::<D>().0)
            {
                let scale = if quant { device_inv(x) } else { inv(x) };
                for j in 0..D {
                    y[j] = x[j] * scale * self.norm.w[i * D + j]
                }
            }
            a.forward(n, None);
            if i == 4 {
                break;
            }
            let b = &mut tail[0];
            if i % 2 == 0 {
                if let Some(kv) = warm.as_deref_mut() {
                    kv.attend(i / 2, a, b)
                } else {
                    attention(a, b, n, false, quant)
                }
            } else {
                for (x, y) in b.x.iter_mut().zip(&a.y) {
                    *x = y.max(0.).powi(2)
                }
            }
            b.forward(n, None);
            axpy(&mut b.y[..n * D], residual, 1.);
        }
    }

    fn backward(&mut self, n: usize) {
        self.dnorm.fill(0.);
        for i in (0..5).rev() {
            let (before, after) = self.layers.split_at_mut(2 * i + 1);
            let prev = &mut before[2 * i];
            let (first, tail) = after.split_at_mut(1);
            let a = &mut first[0];
            if i < 4 {
                let b = &mut tail[0];
                prev.dy[..n * D].copy_from_slice(&b.dy[..n * D]);
                b.backward(n);
                if i % 2 == 0 {
                    attention(a, b, n, true, false)
                } else {
                    for j in 0..n * 1024 {
                        a.dy[j] = b.dx[j] * 2. * a.y[j].max(0.)
                    }
                }
            } else {
                prev.dy.fill(0.)
            }
            a.backward(n);
            for t in 0..n {
                let x = &prev.y[t * D..][..D];
                let dx = &mut prev.dy[t * D..][..D];
                let du = &mut a.dx[t * D..][..D];
                let scale = inv(x);
                for j in 0..D {
                    self.dnorm[i * D + j] += du[j] * x[j] * scale;
                    du[j] *= self.norm.w[i * D + j];
                }
                let corr = dot(du, x) * scale * scale / D as f32;
                for j in 0..D {
                    dx[j] += scale * (du[j] - x[j] * corr)
                }
            }
        }
        self.layers[0].backward(n);
    }

    fn gradients(&mut self, n: usize, adam: Option<&Adam>) -> f32 {
        let mut total = dot(&self.dnorm, &self.dnorm);
        let (proj, rest) = self.layers.split_at_mut(1);
        let mut apply = |a: &mut Matrix, embed_dx: &[f32]| {
            let g = Gradient {
                x: &a.x,
                dy: &a.dy,
                rows: a.rows,
                seeds: &self.seeds[..n],
                embed_dx,
            };
            let k = a.cols;
            let p = &mut a.param;
            total +=
                p.w.par_chunks_mut(k)
                    .zip(p.m.par_chunks_mut(k))
                    .zip(p.v.par_chunks_mut(k))
                    .enumerate()
                    .map(|(r, ((w, m), v))| {
                        let mut scratch = [0.; H + D];
                        let grad = &mut scratch[..k];
                        g.row(r, grad);
                        if let Some(opt) = adam {
                            opt.update(w, m, v, grad);
                            0.
                        } else {
                            dot(grad, grad)
                        }
                    })
                    .sum::<f32>();
        };
        apply(&mut proj[0], &[]);
        for a in rest {
            apply(a, &proj[0].dx)
        }
        if let Some(opt) = adam {
            let p = &mut self.norm;
            opt.update(&mut p.w, &mut p.m, &mut p.v, &self.dnorm)
        }
        total
    }
    fn index(&self, id: u32) -> usize {
        self.lookup.get(id as usize).copied().unwrap_or(V)
    }

    // Normalize only over representable teacher mass. top[0] is the greedy label.
    fn loss(&mut self, h: &[f32], edges: &[Edge]) -> f64 {
        let n = edges.len();
        let quant = self.layers[0].quantized.is_some();
        self.forward(h, n, quant, None);
        let mut loss = 0.;
        for (t, edge) in edges.iter().enumerate() {
            let mut p = [f32::NEG_INFINITY; K];
            for (s, &(id, l)) in p.iter_mut().zip(&edge.top) {
                if self.index(id) != V {
                    *s = l
                }
            }
            softmax(&mut p);
            let head = &mut self.layers[9];
            let logits = &head.y[t * V..][..V];
            let grad = &mut head.dy[t * V..][..V];
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let z = logits
                .iter()
                .map(|&v| f64::from(v - max).exp())
                .sum::<f64>()
                .ln()
                + max as f64;
            loss += z;
            for (g, &v) in grad.iter_mut().zip(logits) {
                *g = (v as f64 - z).exp() as f32
            }
            for (i, (&(id, _), prob)) in edge.top.iter().zip(p).enumerate() {
                if prob > 0. {
                    let col = self.lookup[id as usize];
                    let target = 0.5 * prob + if i == 0 { 0.5 } else { 0. };
                    grad[col] -= target;
                    loss += 0.5 * f64::from(prob) * f64::from(prob).ln()
                        - f64::from(target) * f64::from(logits[col]);
                }
            }
            for g in grad {
                *g /= n as f32
            }
        }
        loss / n as f64
    }

    pub fn train(
        &mut self,
        h: &[f32; H],
        edges: &[Edge],
        steps: usize,
        lr: f32,
    ) -> Result<Option<f64>, String> {
        self.train_cooperatively(h, edges, steps, lr, || Ok(()))
    }

    // Offline training compiles away these checkpoints. The online worker
    // can yield between expensive phases without holding any engine lock.
    fn train_cooperatively(
        &mut self,
        h: &[f32; H],
        edges: &[Edge],
        steps: usize,
        lr: f32,
        pause: impl Fn() -> Result<(), String>,
    ) -> Result<Option<f64>, String> {
        if !(1..=T).contains(&edges.len())
            || self.updates >= steps
            || self.layers[0].param.m.is_empty()
            || !(0.0..=0.1).contains(&lr)
            || lr == 0.
        {
            return Err("invalid training settings".into());
        }
        for (i, e) in edges.iter().enumerate() {
            self.seeds[i] = self.index(e.seed);
            if self.seeds[i] == V || self.index(e.top[0].0) == V {
                return Ok(None);
            }
        }
        if !self.layers[0].fake.is_empty() {
            for a in &mut self.layers {
                pause()?;
                a.refresh()
            }
        }
        pause()?;
        let loss = self.loss(h, edges);
        pause()?;
        self.backward(edges.len());
        pause()?;
        let length = self.gradients(edges.len(), None).sqrt();
        if !length.is_finite() || !loss.is_finite() {
            return Err("nonfinite training state".into());
        }
        pause()?;
        self.updates += 1;
        let t = self.updates as f32;
        let warm = (steps / 10).clamp(1, 100) as f32;
        let fraction = (t - warm).max(0.) / (steps as f32 - warm + 1.);
        let rate = lr * (t / warm).min(1.) * 0.5 * (1. + (std::f32::consts::PI * fraction).cos());
        self.gradients(
            edges.len(),
            Some(&Adam {
                rate,
                clip: 1. / length.max(1.),
                m_corr: 1. / (1. - 0.9f32.powf(t)),
                v_corr: 1. / (1. - 0.999f32.powf(t)),
            }),
        );
        Ok(Some(loss))
    }

    /// Score FP32 masters or a reloaded pack on a fully representable trace.
    pub fn score(&mut self, h: &[f32; H], edges: &[Edge]) -> Result<f64, String> {
        if !(1..=T).contains(&edges.len()) || !self.layers[0].fake.is_empty() {
            return Err("expected FP32 or loaded pack".into());
        }
        for (i, e) in edges.iter().enumerate() {
            self.seeds[i] = self.index(e.seed);
            if self.seeds[i] == V || self.index(e.top[0].0) == V {
                return Err("unlisted edge".into());
            }
        }
        Ok(self.loss(h, edges))
    }
    pub fn disable_qat(&mut self) {
        for a in &mut self.layers {
            if !a.fake.is_empty() {
                a.fake = vec![];
                a.quantized = None;
            }
        }
    }
    /// Causality permits scoring all positions together. Stop at the first
    /// mismatch, before a teacher-forced token could influence acceptance.
    pub fn accepted(&mut self, h: &[f32; H], edges: &[Edge]) -> Result<usize, String> {
        if !(1..=T).contains(&edges.len()) {
            return Err("bad burst length".into());
        }
        if !self.layers[0].param.m.is_empty() {
            return Err("evaluate an exported pack".into());
        }
        let mut n = 0;
        for e in edges {
            let id = self.index(e.seed);
            if id == V {
                break;
            }
            self.seeds[n] = id;
            n += 1;
        }
        if n == 0 {
            return Ok(0);
        }
        self.forward(h, n, true, None);
        self.prefix(&edges[..n])
    }
    fn prefix(&self, edges: &[Edge]) -> Result<usize, String> {
        let n = edges.len();
        for (i, (row, e)) in self.layers[9]
            .y
            .as_chunks::<V>()
            .0
            .iter()
            .take(n)
            .zip(edges)
            .enumerate()
        {
            if !row.iter().all(|v| v.is_finite()) {
                return Err("nonfinite draft logits".into());
            }
            let winner = (0..V)
                .reduce(|a, b| if row[b] > row[a] { b } else { a })
                .unwrap();
            if self.ids[winner] != e.top[0].0 {
                return Ok(i);
            }
        }
        Ok(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn student() -> Trainer {
        Trainer::new((0..V as u32).collect()).unwrap()
    }
    fn trace() -> [Edge; 3] {
        std::array::from_fn(|t| Edge {
            seed: t as u32,
            top: std::array::from_fn(|j| ((t + j + 1) as u32, -(j as f32))),
        })
    }

    #[test]
    fn finite_difference() {
        let mut model = student();
        let h = std::array::from_fn::<_, H, _>(|i| (i % 7) as f32 / 3. - 1.);
        let edges = trace();
        model.seeds = [0, 1, 2];
        model.loss(&h, &edges);
        model.backward(3);
        // Perturb a projection weight upstream of both attention/FF blocks.
        // Choose a well-conditioned derivative to avoid cancellation in f32.
        let a = &model.layers[0];
        let (r, analytic) = (0..D)
            .map(|r| (r, -(a.dy[r] + a.dy[D + r] + a.dy[2 * D + r])))
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        let index = r * (H + D);
        let old = a.param.w[index];
        let mut at = |step: f32| {
            model.layers[0].param.w[index] = old + step;
            model.loss(&h, &edges)
        };
        let eps = 0.003;
        let numeric = (at(eps) - at(-eps)) / (2. * eps as f64);
        let relative = (numeric - analytic as f64).abs() / numeric.abs();
        eprintln!("analytic={analytic} numeric={numeric} rel_err={relative}");
        assert!(relative < 1e-3);
    }

    #[test]
    fn qat_forward_and_smooth_head_derivative() {
        let mut m = student();
        let mut packed = Trainer::load(&m.export().unwrap()).unwrap();
        let h = [0.01; H];
        let edges = trace();
        let reference = packed.score(&h, &edges).unwrap();
        m.enable_qat().unwrap();
        for a in &mut m.layers {
            a.refresh()
        }
        m.seeds = [0, 1, 2];
        assert_eq!(m.loss(&h, &edges), reference);
        assert_eq!(m.layers[9].y, packed.layers[9].y);
        m.backward(3);
        // Hold the quantization errors fixed. A perturbation of one untied
        // output row then shifts its logits by delta times the saved input.
        let head = &m.layers[9];
        let mut grad = [0.; D];
        Gradient {
            x: &head.x,
            dy: &head.dy,
            rows: V,
            seeds: &m.seeds,
            embed_dx: &m.layers[0].dx,
        }
        .row(3, &mut grad);
        let (j, &analytic) = grad
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
            .unwrap();
        let at = |step: f64| {
            let mut loss = 0.;
            for (t, e) in edges.iter().enumerate() {
                let mut logits: Vec<_> = head.y[t * V..][..V]
                    .iter()
                    .copied()
                    .map(f64::from)
                    .collect();
                logits[3] += step * f64::from(head.x[t * D + j]);
                let z = logits.iter().map(|x| x.exp()).sum::<f64>().ln();
                let sum = e.top.iter().map(|x| f64::from(x.1).exp()).sum::<f64>();
                loss += z
                    - 0.5 * logits[e.top[0].0 as usize]
                    - 0.5
                        * e.top
                            .iter()
                            .map(|&(id, l)| f64::from(l).exp() / sum * logits[id as usize])
                            .sum::<f64>();
            }
            loss / 3.
        };
        let numeric = (at(1e-4) - at(-1e-4)) / 2e-4;
        assert!((numeric - f64::from(analytic)).abs() < 1e-5);
    }
    #[test]
    fn quantized_roundtrip_and_learning() {
        let mut model = student();
        let h = [0.01; H];
        let edges = trace();
        let before = Trainer::load(&model.export().unwrap())
            .unwrap()
            .accepted(&h, &edges)
            .unwrap();
        let mut losses = vec![];
        for _ in 0..10 {
            losses.push(model.train(&h, &edges, 10, 0.0002).unwrap().unwrap())
        }
        assert!(losses[9] < losses[0]);
        let mut bytes = model.export().unwrap();
        assert_eq!(bytes.len(), 6_926_464);
        let mut loaded = Trainer::load(&bytes).unwrap();
        assert!(model.verify(&loaded).unwrap() > 0.9995);
        assert_eq!(before, 0);
        assert_eq!(loaded.accepted(&h, &edges).unwrap(), 3);
        bytes[40000] ^= 1;
        assert!(Trainer::load(&bytes).is_err());
    }
    #[test]
    fn missing_seeds_are_misses() {
        let mut model = student();
        let mut edges = trace();
        edges[0].seed = 9000;
        assert_eq!(
            Trainer::load(&model.export().unwrap())
                .unwrap()
                .accepted(&[0.; H], &edges)
                .unwrap(),
            0
        );
        assert!(model.train(&[0.; H], &edges, 1, 0.001).unwrap().is_none());
    }
}
