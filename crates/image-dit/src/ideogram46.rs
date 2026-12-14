//! Compact, single-sample Ideogram 4.6 forward. Padding never enters the graph.
use crate::reference::dot;
type Result<T> = std::result::Result<T, String>;
pub trait Weights {
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>>;
    /// Optional device backend for block linears, in [tokens, channels] order.
    fn project(&self, _name: &str, _x: &[f32], _k: usize, _o: usize) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }
}
#[derive(Clone, Copy)]
pub struct Graph {
    d: usize,
    heads: usize,
    ff: usize,
    layers: usize,
    cond: usize,
    ada: usize,
    threads: usize,
}
pub struct Context {
    prefix: Vec<f32>,
    rope: Vec<(f32, f32)>,
    outputs: usize,
    d: usize,
}
fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}
fn norm(x: &mut [f32], w: &[f32], eps: f32) {
    for row in x.chunks_mut(w.len()) {
        let r = (dot(row, row) / row.len() as f32 + eps).sqrt().recip();
        for (v, s) in row.iter_mut().zip(w) {
            *v = *v * r * s
        }
    }
}
fn parallel(y: &mut [f32], width: usize, threads: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let n = y.len().div_ceil(width);
    if n <= 1 || threads == 1 {
        for (i, r) in y.chunks_mut(width).enumerate() {
            f(i, r)
        }
        return;
    }
    let chunk = n.div_ceil(threads);
    std::thread::scope(|s| {
        for (i, b) in y.chunks_mut(chunk * width).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (j, r) in b.chunks_mut(width).enumerate() {
                    f(i * chunk + j, r)
                }
            });
        }
    });
}
/// Three full evaluations, on actual scheduler times. Predictions never enter history.
#[derive(Default)]
pub struct Cache {
    probe: Vec<f32>,
    history: std::collections::VecDeque<(f32, Vec<f32>)>,
    refresh: bool,
    active: Vec<bool>,
    pub skips: usize,
    pub rejected: usize,
    pub frozen: usize,
    pub last_relative_l1: f32,
}
impl Cache {
    /// RAS mask applies only to output rows. The prefix is always active.
    pub fn select_regions(&mut self, velocity: &[f32], keep: usize) {
        let mut rank: Vec<_> = velocity
            .as_chunks::<128>()
            .0
            .iter()
            .enumerate()
            .map(|(i, row)| (i, dot(row, row)))
            .collect();
        rank.sort_by(|a, b| b.1.total_cmp(&a.1));
        self.active = vec![false; rank.len()];
        for (i, _) in rank.into_iter().take(keep) {
            self.active[i] = true
        }
    }
    fn record(&mut self, t: f32, x: &[f32]) {
        if self
            .history
            .back()
            .is_some_and(|(last, v)| *last >= t || v.len() != x.len())
        {
            self.history.clear()
        }
        if self.history.len() == 3 {
            self.history.pop_front();
        }
        self.history
            .push_back((t, x.iter().zip(&self.probe).map(|(a, b)| a - b).collect()));
    }
    fn forecast(&self, t: f32) -> Option<Vec<f32>> {
        if self.history.len() != 3 {
            return None;
        }
        let (a, u) = &self.history[0];
        let (b, v) = &self.history[1];
        let (c, w) = &self.history[2];
        let dt = t - c;
        if dt <= 0. || dt > 3. * (c - b) {
            return None;
        }
        // Divided differences on non-uniform knots. The quadratic coefficient
        // is half the second derivative. Evaluate the first derivative at c.
        let pred: Vec<_> = u
            .iter()
            .zip(v)
            .zip(w)
            .map(|((&x, &y), &z)| {
                let slope = (z - y) / (c - b);
                let half_accel = (slope - (y - x) / (b - a)) / (c - a);
                z + dt * (slope + (c - b) * half_accel) + dt * dt * half_accel
            })
            .collect();
        pred.iter().all(|v| v.is_finite()).then_some(pred)
    }
    fn verify(&mut self, x: &mut [f32], t: f32, limit: f32, ctx: &Context) -> bool {
        if self.probe.len() == x.len() && !self.refresh && limit > 0. {
            if let Some(pred) = self.forecast(t) {
                let delta: f32 = x.iter().zip(&self.probe).map(|(a, b)| (a - b).abs()).sum();
                let base: f32 = self.probe.iter().map(|a| a.abs()).sum();
                self.last_relative_l1 = delta / base;
                if self.last_relative_l1.is_finite() && self.last_relative_l1 < limit {
                    for (i, row) in x.chunks_mut(ctx.d).enumerate() {
                        let frozen = i
                            .checked_sub(ctx.prefix.len() / ctx.d)
                            .and_then(|j| self.active.get(j))
                            == Some(&false);
                        let offset = i * ctx.d;
                        if frozen {
                            self.frozen += 1;
                            for (j, v) in row.iter_mut().enumerate() {
                                *v = self.probe[offset + j] + self.history[2].1[offset + j]
                            }
                        } else {
                            for (v, r) in row.iter_mut().zip(&pred[offset..]) {
                                *v += r
                            }
                        }
                    }
                    self.skips += 1;
                    self.refresh = true;
                    return true;
                }
                self.rejected += 1;
            }
        }
        self.refresh = false;
        self.probe = x.to_vec();
        false
    }
}
impl Graph {
    pub fn native(threads: usize) -> Self {
        Self {
            d: 4608,
            heads: 18,
            ff: 12288,
            layers: 34,
            cond: 53248,
            ada: 512,
            threads: threads.clamp(1, 16),
        }
    }
    fn linear(
        &self,
        w: &dyn Weights,
        name: &str,
        x: &[f32],
        k: usize,
        o: usize,
        bias: bool,
    ) -> Result<Vec<f32>> {
        if x.is_empty() {
            return Ok(vec![]);
        }
        let key = format!("{name}.weight");
        if let Some(y) = if bias {
            None
        } else {
            w.project(&key, x, k, o)?
        } {
            if y.len() != x.len() / k * o {
                return Err("backend shape mismatch".into());
            }
            return Ok(y);
        }
        let mat = w.tensor(&key, &[o, k])?;
        let b = if bias {
            w.tensor(&format!("{name}.bias"), &[o])?
        } else {
            vec![0.; o]
        };
        let mut y = vec![0.; x.len() / k * o];
        // Reuse an output weight row across a panel of tokens without
        // changing the reduction tree of any dot product.
        let rows = (x.len() / k).div_ceil(self.threads).clamp(1, 16);
        parallel(&mut y, o * rows, self.threads, |i, panel| {
            let input = &x[i * rows * k..];
            for (col, (m, bias)) in mat.chunks(k).zip(&b).enumerate() {
                for (dst, src) in panel.chunks_mut(o).zip(input.chunks(k)) {
                    dst[col] = dot(src, m) + bias;
                }
            }
        });
        Ok(y)
    }
    fn indicate(&self, w: &dyn Weights, x: &mut [f32], out: bool, reference: bool) -> Result<()> {
        for (key, flag) in [
            ("embed_image_indicator.weight", out),
            ("reference_latent_indicator.weight", reference),
        ] {
            let table = w.tensor(key, &[2, self.d])?;
            for (i, v) in x.iter_mut().enumerate() {
                *v += table[usize::from(flag) * self.d + i % self.d]
            }
        }
        Ok(())
    }
    /// Grids are (height,width) in packed token units. References precede output.
    pub fn prepare(
        &self,
        w: &dyn Weights,
        mut text: Vec<f32>,
        refs: &[f32],
        grids: &[(usize, usize)],
        output: (usize, usize),
    ) -> Result<Context> {
        let t = text.len() / self.cond;
        if !(1..=2048).contains(&t) || text.len() != t * self.cond || grids.len() > 16 {
            return Err("invalid conditioning".into());
        }
        let mut pos: Vec<_> = (0..t).map(|i| [i; 3]).collect();
        let mut base = t;
        for (i, &(h, width)) in grids.iter().chain([&output]).enumerate() {
            if !(1..=512).contains(&h)
                || !(1..=512).contains(&width)
                || pos.len() + h * width > 8192
            {
                return Err("packed row limit".into());
            }
            if i == grids.len() {
                base = 65536
            }
            for y in 0..h {
                for x in 0..width {
                    pos.push([base, base + y, base + x])
                }
            }
            base += 1 + h.max(width);
        }
        let outputs = output.0 * output.1;
        if refs.len() != (pos.len() - t - outputs) * 512 {
            return Err("reference shape".into());
        }
        let half = self.d / self.heads / 2;
        let mut rope = Vec::with_capacity(pos.len() * half);
        for p in pos {
            for j in 0..half {
                let axis = if j < 60 { j % 3 } else { 0 };
                rope.push(
                    (p[axis] as f32 * 5_000_000f32.powf(j as f32 / half as f32).recip()).sin_cos(),
                );
            }
        }
        norm(
            &mut text,
            &w.tensor("llm_cond_norm.weight", &[self.cond])?,
            1e-6,
        );
        let mut prefix = self.linear(w, "llm_cond_proj", &text, self.cond, self.d, true)?;
        drop(text);
        self.indicate(w, &mut prefix, false, false)?;
        let mut r = self.linear(w, "ref_latent_proj", refs, 512, self.d, true)?;
        self.indicate(w, &mut r, false, true)?;
        prefix.extend(r);
        Ok(Context {
            prefix,
            rope,
            outputs,
            d: self.d,
        })
    }
    fn attention(&self, w: &dyn Weights, key: &str, h: &[f32], ctx: &Context) -> Result<Vec<f32>> {
        let d = self.d;
        let hd = d / self.heads;
        let half = hd / 2;
        let n = h.len() / d;
        let mut qkv = self.linear(w, &format!("{key}.qkv"), h, d, 3 * d, false)?;
        for (a, s) in ["q", "k"].iter().enumerate() {
            let gain = w.tensor(&format!("{key}.norm_{s}.weight"), &[hd])?;
            for (i, row) in qkv.chunks_mut(3 * d).enumerate() {
                let v = &mut row[a * d..][..d];
                norm(v, &gain, 1e-5);
                for head in v.chunks_mut(hd) {
                    for j in 0..half {
                        let (sin, cos) = ctx.rope[i * half + j];
                        let (x, y) = (head[j], head[j + half]);
                        head[j] = x * cos - y * sin;
                        head[j + half] = y * cos + x * sin;
                    }
                }
            }
        }
        let mut att = vec![0.; h.len()];
        parallel(&mut att, d, self.threads, |i, r| {
            let mut scores = vec![0.; n];
            for (a, out) in r.chunks_mut(hd).enumerate() {
                let off = a * hd;
                let q = &qkv[i * 3 * d + off..][..hd];
                let mut max = f32::NEG_INFINITY;
                for (s, row) in scores.iter_mut().zip(qkv.chunks(3 * d)) {
                    *s = dot(q, &row[d + off..][..hd]) / (hd as f32).sqrt();
                    max = max.max(*s)
                }
                let mut sum = 0.;
                for s in &mut scores {
                    *s = (*s - max).exp();
                    sum += *s
                }
                for (s, row) in scores.iter().zip(qkv.chunks(3 * d)) {
                    for (y, v) in out.iter_mut().zip(&row[2 * d + off..]) {
                        *y += s / sum * v
                    }
                }
            }
        });
        self.linear(w, &format!("{key}.o"), &att, d, d, false)
    }
    pub fn velocity(
        &self,
        w: &dyn Weights,
        ctx: &Context,
        z: &[f32],
        time: f32,
        mut cache: Option<(&mut Cache, f32)>,
    ) -> Result<Vec<f32>> {
        let d = self.d;
        if ctx.d != d || z.len() != ctx.outputs * 128 {
            return Err("latent shape".into());
        }
        let mut x = ctx.prefix.clone();
        let mut tokens = self.linear(w, "input_proj", z, 128, d, true)?;
        self.indicate(w, &mut tokens, true, false)?;
        x.extend(tokens);
        let mut emb = vec![0.; d];
        for i in 0..d / 2 {
            (emb[i], emb[i + d / 2]) =
                (1e4 * time * (-(i as f32) * (1e4f32.ln() / (d / 2 - 1) as f32)).exp()).sin_cos()
        }
        let mut e = self.linear(w, "t_embedding.mlp_in", &emb, d, d, true)?;
        e.iter_mut().for_each(|v| *v = silu(*v));
        let e = self.linear(w, "t_embedding.mlp_out", &e, d, d, true)?;
        let mut c = self.linear(w, "adaln_proj", &e, d, self.ada, true)?;
        c.iter_mut().for_each(|v| *v = silu(*v));
        let mut reused = false;
        for l in 0..self.layers {
            let key = format!("layers.{l}");
            let m = self.linear(
                w,
                &format!("{key}.adaln_modulation"),
                &c,
                self.ada,
                4 * d,
                true,
            )?;
            for (a, branch) in ["attention", "ffn"].iter().enumerate() {
                let mut h = x.clone();
                norm(
                    &mut h,
                    &w.tensor(&format!("{key}.{branch}_norm1.weight"), &[d])?,
                    1e-5,
                );
                for (i, v) in h.iter_mut().enumerate() {
                    *v *= 1. + m[2 * a * d + i % d]
                }
                let mut y = if a == 0 {
                    self.attention(w, &format!("{key}.attention"), &h, ctx)?
                } else {
                    let mut g =
                        self.linear(w, &format!("{key}.feed_forward.w1"), &h, d, self.ff, false)?;
                    let u =
                        self.linear(w, &format!("{key}.feed_forward.w3"), &h, d, self.ff, false)?;
                    for (v, b) in g.iter_mut().zip(u) {
                        *v = silu(*v) * b
                    }
                    self.linear(w, &format!("{key}.feed_forward.w2"), &g, self.ff, d, false)?
                };
                norm(
                    &mut y,
                    &w.tensor(&format!("{key}.{branch}_norm2.weight"), &[d])?,
                    1e-5,
                );
                for (i, (v, b)) in x.iter_mut().zip(y).enumerate() {
                    *v += m[(2 * a + 1) * d + i % d].tanh() * b
                }
            }
            if l == 0
                && cache
                    .as_mut()
                    .is_some_and(|(state, limit)| state.verify(&mut x, time, *limit, ctx))
            {
                reused = true;
                break;
            }
        }
        if let Some((state, _)) = cache.filter(|_| !reused) {
            state.record(time, &x)
        }
        c.iter_mut().for_each(|v| *v = silu(*v));
        let scale = self.linear(w, "final_layer.adaln_modulation", &c, self.ada, d, true)?;
        let out = &mut x[ctx.prefix.len()..];
        for row in out.chunks_mut(d) {
            let mean = row.iter().sum::<f32>() / d as f32;
            row.iter_mut().for_each(|v| *v -= mean);
            let inv = (dot(row, row) / d as f32 + 1e-6).sqrt().recip();
            for (v, s) in row.iter_mut().zip(&scale) {
                *v = *v * inv * (1. + s)
            }
        }
        self.linear(w, "final_layer.linear", out, d, 128, true)
    }
}

/// Test graph with the same 128/512 patch widths and 13 taps of width 4.
pub fn miniature(threads: usize) -> Graph {
    Graph {
        d: 16,
        heads: 2,
        ff: 32,
        layers: 2,
        cond: 52,
        ada: 8,
        threads: threads.clamp(1, 4),
    }
}
pub struct Fixture;
impl Weights for Fixture {
    fn tensor(&self, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let seed = key
            .bytes()
            .fold(1u32, |a, b| a.wrapping_mul(31).wrapping_add(b.into()));
        Ok((0..shape.iter().product::<usize>())
            .map(|i| {
                if key.contains("norm") {
                    1.
                } else {
                    ((seed.wrapping_add(i as u32).wrapping_mul(2654435761) >> 24) as f32 - 128.)
                        / 1024.
                }
            })
            .collect())
    }
}
#[test]
fn strict_projection_parity() {
    let g = Graph {
        d: 64,
        heads: 2,
        ff: 128,
        ..miniature(1)
    };
    let fast = Graph { threads: 2, ..g };
    let text = vec![0.13; 3 * 52];
    let refs = vec![-0.4; 3 * 512];
    let prepare = |graph: Graph| {
        graph
            .prepare(&Fixture, text.clone(), &refs, &[(1, 2), (1, 1)], (2, 2))
            .unwrap()
    };
    let cached = prepare(fast);
    let mut z = vec![0.5; 512];
    for i in 0..12 {
        let t = i as f32 / 12.;
        let a = g.velocity(&Fixture, &prepare(g), &z, t, None).unwrap();
        if i == 0 {
            let oracle: Vec<f32> =
                serde_json::from_str(include_str!("../tests/fixtures/ideogram46.json")).unwrap();
            assert_eq!(oracle.len(), a.len());
            let max = a
                .iter()
                .zip(oracle)
                .map(|(v, r)| (v - r).abs())
                .fold(0f32, f32::max);
            eprintln!("pinned PyTorch max abs error {max:e}");
            assert!(max < 1e-5);
        }
        let b = fast.velocity(&Fixture, &cached, &z, t, None).unwrap();
        for ((v, x), y) in z.iter_mut().zip(a).zip(b) {
            assert!(x.is_finite());
            assert_eq!(x.to_bits(), y.to_bits());
            *v += x / 12.
        }
    }
    assert!(g
        .prepare(&Fixture, text, &refs, &[], (usize::MAX, 1))
        .is_err())
}

#[test]
fn forecast_verify_and_region_refresh() {
    let mut state = Cache {
        probe: vec![1.; 4],
        ..Default::default()
    };
    for t in [0., 0.125, 0.375] {
        state.record(t, &[1. + t * t; 4]);
    }
    assert_eq!(state.forecast(0.5).unwrap(), vec![0.25; 4]);
    let mut v = vec![0.; 256];
    v[128] = 1.;
    state.select_regions(&v, 1);
    let ctx = Context {
        prefix: vec![1.; 2],
        d: 1,
        outputs: 2,
        rope: vec![],
    };
    let mut x = [1.; 4];
    assert!(state.verify(&mut x, 0.5, 0.01, &ctx));
    assert_eq!(x, [1.25, 1.25, 1.140625, 1.25]);
    assert!(!state.verify(&mut [1.; 4], 0.625, 0.01, &ctx));
    state.record(0.625, &[1.390625; 4]);
    assert!(!state.verify(&mut [9.; 4], 0.75, 0.01, &ctx));
    assert_eq!((state.skips, state.rejected, state.frozen), (1, 1, 1));
}
