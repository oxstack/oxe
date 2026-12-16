//! Small seeded decoder. Each row follows the same arithmetic order for every batch size.
use crate::Result;
use std::ops::Range;
pub const D: usize = 32;
pub const V: usize = 64;
pub const L: usize = 6;
pub const CTX: usize = 2048;
const H: usize = 8; // four query heads, two KV heads
const KV: usize = D / 2;
type Row = [f32; D];

fn weights(seed: u32, n: usize) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state as i32 as f32 / 2147483648.) * 0.19
        })
        .collect()
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn project<const N: usize>(w: &[f32], x: &[f32]) -> [f32; N] {
    std::array::from_fn(|i| dot(&w[i * x.len()..][..x.len()], x))
}
fn norm(x: &Row) -> Row {
    let r = (dot(x, x) / D as f32 + 1e-5).sqrt();
    x.map(|v| v / r)
}
fn rope(x: &mut [f32], pos: usize) {
    for (i, pair) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let (s, c) = (pos as f32 * [1., 0.1, 0.01, 0.001][i % 4]).sin_cos();
        let (a, b) = (pair[0], pair[1]);
        pair[0] = a * c - b * s;
        pair[1] = a * s + b * c;
    }
}
struct Layer {
    w: [Vec<f32>; 7],
    cache: Vec<([f32; KV], [f32; KV])>,
}
impl Layer {
    fn run(&mut self, x: &mut Row) {
        let [q, k, v, o, g, u, d] = &self.w;
        let a = norm(x);
        let mut query: Row = project(q, &a);
        let mut key = project::<KV>(k, &a);
        rope(&mut query, self.cache.len());
        rope(&mut key, self.cache.len());
        self.cache.push((key, project(v, &a)));
        let mut att = [0.; D];
        let mut scores = Vec::with_capacity(self.cache.len());
        for (h, q) in query.as_chunks::<H>().0.iter().enumerate() {
            let off = h / 2 * H;
            scores.clear();
            scores.extend(
                self.cache
                    .iter()
                    .map(|(k, _)| dot(q, &k[off..off + H]) / (H as f32).sqrt()),
            );
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.;
            for s in &mut scores {
                *s = (*s - max).exp();
                sum += *s
            }
            for ((_, v), s) in self.cache.iter().zip(&scores) {
                for j in 0..H {
                    att[h * H + j] += s / sum * v[off + j]
                }
            }
        }
        for (t, y) in x.iter_mut().zip(project::<D>(o, &att)) {
            *t += y
        }
        let a = norm(x);
        let mut gate = project::<64>(g, &a);
        for (t, y) in gate.iter_mut().zip(project::<64>(u, &a)) {
            *t = *t / (1. + (-*t).exp()) * y
        }
        for (t, y) in x.iter_mut().zip(project::<D>(d, &gate)) {
            *t += y
        }
    }
}

pub struct Stage {
    layers: Vec<Layer>,
    head: Vec<f32>,
    embed: Vec<f32>,
}
impl Stage {
    pub fn new(range: Range<usize>) -> Result<Self> {
        if range.is_empty() || range.end > L {
            return Err("bad layer partition".into());
        }
        let head = if range.end == L {
            weights(77, V * D)
        } else {
            vec![]
        };
        let embed = if range.start == 0 {
            weights(91, V * D)
        } else {
            vec![]
        };
        let layers = range
            .map(|l| Layer {
                w: std::array::from_fn(|i| {
                    weights((100 + l * 7 + i) as u32, D * [D, KV, KV, D, 64, 64, 64][i])
                }),
                cache: Vec::with_capacity(CTX),
            })
            .collect();
        Ok(Self {
            layers,
            head,
            embed,
        })
    }
    pub fn pos(&self) -> usize {
        self.layers[0].cache.len()
    }
    pub fn rewind(&mut self, pos: usize) {
        for l in &mut self.layers {
            l.cache.truncate(pos)
        }
    }
    pub fn tokens(&mut self, ids: &[u8]) -> Result<Vec<f32>> {
        if self.embed.is_empty() || ids.len() > CTX || ids.iter().any(|&id| id as usize >= V) {
            return Err("invalid token batch".into());
        }
        let mut x = Vec::with_capacity(ids.len() * D);
        for &id in ids {
            x.extend_from_slice(&self.embed[id as usize * D..][..D])
        }
        self.run(&x)
    }
    pub fn run(&mut self, input: &[f32]) -> Result<Vec<f32>> {
        if input.is_empty() || !input.len().is_multiple_of(D) || input.len() / D > CTX - self.pos()
        {
            return Err("bad activation shape".into());
        }
        let mut out = Vec::new();
        for row in input.as_chunks::<D>().0 {
            let mut x: Row = *row;
            for l in &mut self.layers {
                l.run(&mut x)
            }
            if self.head.is_empty() {
                out.extend(x)
            } else {
                out.extend(project::<V>(&self.head, &norm(&x)))
            }
        }
        Ok(out)
    }
}
pub fn winner(row: &[f32]) -> u8 {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u8
}

/// Hash the actual seeded parameters once, in canonical layer and byte order.
pub(crate) fn model_digest() -> &'static String {
    use sha2::{Digest, Sha256};
    static DIGEST: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    DIGEST.get_or_init(|| {
        let model = Stage::new(0..L).expect("fixed decoder");
        let mut h = Sha256::new();
        h.update(b"rope-rms-gqa-swiglu-v1");
        for value in model
            .embed
            .iter()
            .chain(model.layers.iter().flat_map(|l| l.w.iter().flatten()))
            .chain(&model.head)
        {
            h.update(value.to_le_bytes())
        }
        format!("{:x}", h.finalize())
    })
}
