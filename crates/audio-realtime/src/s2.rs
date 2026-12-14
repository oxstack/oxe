//! Research-only S2-Pro Q8 code generator. Input is an already templated
//! sequence of token IDs. This path has no tokenizer, codec or HTTP exposure.
use sched::Pool;
use sha2::{Digest, Sha256};
use std::sync::atomic::{AtomicU32, Ordering};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufReader, Read},
    path::Path,
};

const D: usize = 2560;
const HEAD: usize = 128;
const QUERY: usize = 4096;
const KV: usize = 1024;
const FF: usize = 9728;
const BOOK: usize = 4096;
const FIRST: usize = 151678;
const END: usize = 151645;
const SLOW: &str = "text_model.model";
const FAST: &str = "audio_decoder";
const SHARDS: [(usize, u64, &str, &str); 2] = [
    (
        23184,
        4986872984,
        "f52b23f4d6b9c7b75c73459b56a7b34ec7d2b12c1ec4e972d58ff6ebc26f9436",
        "c4218e8ac93be83b35eee30b4f94cb2e9b5ecff40f3e21611438d2f4f8804aad",
    ),
    (
        21056,
        4136876104,
        "56c2e1a58c4601d44a6aee2ac2458459130b0a6332da4b4fe81f952939356cd6",
        "76738d23465deaac431433232c0762908cc99a6eddc3d49f67307d92680827be",
    ),
];

fn quantize(x: &[f32], q: &mut [i8]) -> f32 {
    let peak = x.iter().fold(0f32, |a, &b| a.max(b.abs()));
    if peak == 0. {
        q.fill(0);
        return 0.;
    }
    let scale = peak / 127.;
    for (out, &v) in q.iter_mut().zip(x) {
        *out = (v / scale).round() as i8;
    }
    scale
}
fn dot(a: &[i8], b: &[i8]) -> i32 {
    // Largest projection has 9728 columns. The reduction fits i32.
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
}
struct Matrix {
    cols: usize,
    values: Vec<i8>,
    scales: Vec<f32>,
}
impl Matrix {
    fn row(&self, r: usize) -> &[i8] {
        &self.values[r * self.cols..(r + 1) * self.cols]
    }
    fn embed(&self, r: usize) -> Vec<f32> {
        self.row(r)
            .iter()
            .map(|&v| v as f32 * self.scales[r])
            .collect()
    }
    fn project(
        &self,
        inputs: &[&[f32]],
        pool: &Pool,
        rows: std::ops::Range<usize>,
    ) -> Vec<Vec<f32>> {
        let q: Vec<_> = inputs
            .iter()
            .map(|x| {
                assert_eq!(x.len(), self.cols);
                let mut q = vec![0; self.cols];
                let scale = quantize(x, &mut q);
                (q, scale)
            })
            .collect();
        let out: Vec<Vec<_>> = inputs
            .iter()
            .map(|_| (0..rows.len()).map(|_| AtomicU32::new(0)).collect())
            .collect();
        // A worker owns the same rows across all input positions. Consume
        // the weight row while hot, preserving the serial dot reduction.
        pool.run(|ctx| {
            let step = rows.len().div_ceil(ctx.nthreads);
            let start = ctx.tid * step;
            for i in start..(start + step).min(rows.len()) {
                let row = rows.start + i;
                let w = self.row(row);
                for ((x, scale), dst) in q.iter().zip(&out) {
                    let v = dot(w, x) as f32 * scale * self.scales[row];
                    dst[i].store(v.to_bits(), Ordering::Relaxed);
                }
            }
        });
        out.into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|v| f32::from_bits(v.into_inner()))
                    .collect()
            })
            .collect()
    }
    fn logits(&self, x: &[f32], pool: &Pool, slow: bool) -> usize {
        let start = if slow { FIRST } else { 0 };
        let mut rows = self.project(&[x], pool, start..start + BOOK);
        let logits = rows.pop().unwrap();
        let mut best = if slow {
            (END, self.project(&[x], pool, END..END + 1)[0][0])
        } else {
            (0, f32::NEG_INFINITY)
        };
        for (r, v) in logits.into_iter().enumerate() {
            if v > best.1 {
                best = (start + r, v);
            }
        }
        best.0
    }
}
enum Tensor {
    Weight(Matrix),
    Gamma(Vec<f32>),
}
type Tensors = BTreeMap<String, Tensor>;
fn geometry() -> BTreeMap<String, (usize, usize)> {
    let mut shapes = BTreeMap::new();
    for (prefix, n, vocab) in [(SLOW, 36, 155776), (FAST, 4, BOOK)] {
        shapes.insert(format!("{prefix}.embeddings.weight"), (vocab, D));
        shapes.insert(format!("{prefix}.norm.weight"), (1, D));
        for l in 0..n {
            let mut add = |name: &str, r, c| {
                shapes.insert(format!("{prefix}.layers.{l}.{name}.weight"), (r, c));
            };
            add("attention.wqkv", QUERY + 2 * KV, D);
            add("attention.wo", D, QUERY);
            if prefix == SLOW {
                add("attention.q_norm", 1, HEAD);
                add("attention.k_norm", 1, HEAD);
            }
            add("attention_norm", 1, D);
            add("ffn_norm", 1, D);
            add("feed_forward.w1", FF, D);
            add("feed_forward.w2", D, FF);
            add("feed_forward.w3", FF, D);
        }
    }
    shapes.insert("audio_decoder.output.weight".into(), (BOOK, D));
    shapes.insert(
        "audio_decoder.codebook_embeddings.weight".into(),
        (10 * BOOK, D),
    );
    shapes
}

// Pin the header itself before parsing. No alternate names, duplicate JSON
// keys, offsets or allocation sizes can be introduced by a supplied file.
fn read_shards(root: &Path) -> io::Result<Tensors> {
    let mut shapes = geometry();
    let mut tensors = Tensors::new();
    for (i, (hlen, size, header_hash, file_hash)) in SHARDS.into_iter().enumerate() {
        let file = File::open(root.join(format!("model-0000{}-of-00002.safetensors", i + 1)))?;
        if file.metadata()?.len() != size {
            return Err(io::Error::other("wrong S2 shard length"));
        }
        let mut file = BufReader::new(file);
        let mut header = vec![0; 8 + hlen];
        file.read_exact(&mut header)?;
        if header[..8] != (hlen as u64).to_le_bytes()
            || format!("{:x}", Sha256::digest(&header[8..])) != header_hash
        {
            return Err(io::Error::other("unexpected S2 header"));
        }
        let mut digest = Sha256::new();
        digest.update(&header);
        let map: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header[8..])?;
        let mut entries: Vec<_> = map
            .into_iter()
            .filter(|(k, _)| k != "__metadata__")
            .collect();
        entries.sort_by_key(|(_, v)| v["data_offsets"][0].as_u64());
        let mut offset = 0;
        for (name, info) in entries {
            let (rows, cols) = shapes
                .remove(&name)
                .ok_or_else(|| io::Error::other("unexpected S2 tensor"))?;
            let shape = if rows == 1 {
                vec![cols]
            } else {
                vec![rows, cols]
            };
            let end = offset + rows * cols * 2;
            if info["dtype"] != "BF16"
                || info["shape"] != serde_json::json!(shape)
                || info["data_offsets"] != serde_json::json!([offset, end])
            {
                return Err(io::Error::other(format!("invalid tensor {name}")));
            }
            offset = end;
            let mut m = Matrix {
                cols,
                values: vec![0; rows * cols],
                scales: vec![0.; rows],
            };
            let mut bytes = vec![0; 2 * cols];
            let mut x = vec![0.; cols];
            for (q, s) in m.values.chunks_exact_mut(cols).zip(&mut m.scales) {
                file.read_exact(&mut bytes)?;
                digest.update(&bytes);
                for (v, pair) in x.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *v = f32::from_le_bytes([0, 0, pair[0], pair[1]]);
                    if !v.is_finite() {
                        return Err(io::Error::other("nonfinite BF16"));
                    }
                }
                *s = quantize(&x, q);
            }
            tensors.insert(
                name,
                if rows == 1 {
                    Tensor::Gamma(x)
                } else {
                    Tensor::Weight(m)
                },
            );
        }
        if offset + header.len() != size as usize || format!("{:x}", digest.finalize()) != file_hash
        {
            return Err(io::Error::other("wrong S2 payload"));
        }
    }
    if !shapes.is_empty() {
        return Err(io::Error::other("missing S2 tensors"));
    }
    Ok(tensors)
}

fn rms(x: &mut [f32], gamma: &[f32]) {
    let scale = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-6)
        .sqrt()
        .recip();
    for (a, g) in x.iter_mut().zip(gamma) {
        *a *= scale * g;
    }
}
fn rope(x: &mut [f32], pos: usize) {
    for (i, p) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let (s, c) = (pos as f32 * 1e6_f32.powf(-(2. * i as f32) / HEAD as f32)).sin_cos();
        (p[0], p[1]) = (p[0] * c - p[1] * s, p[1] * c + p[0] * s);
    }
}
#[derive(Default)]
struct Cache {
    rows: Vec<Vec<f32>>,
}
impl Cache {
    fn attend(&mut self, qkv: &mut [f32], gamma: Option<(&[f32], &[f32])>) -> Vec<f32> {
        let (q, kv) = qkv.split_at_mut(QUERY);
        let pos = self.rows.len();
        for key in kv[..KV].as_chunks_mut::<HEAD>().0 {
            if let Some((_, g)) = gamma {
                rms(key, g);
            }
            rope(key, pos);
        }
        self.rows.push(kv.to_vec());
        let mut out = vec![0.; QUERY];
        let mut scores = vec![0.; pos + 1];
        for (h, query) in q.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
            if let Some((g, _)) = gamma {
                rms(query, g);
            }
            rope(query, pos);
            let k = h / 4 * HEAD;
            for (score, row) in scores.iter_mut().zip(&self.rows) {
                *score = query
                    .iter()
                    .zip(&row[k..k + HEAD])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    / (HEAD as f32).sqrt();
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.;
            for score in &mut scores {
                *score = (*score - max).exp();
                sum += *score;
            }
            for (score, row) in scores.iter().zip(&self.rows) {
                let weight = score / sum;
                for (o, v) in out[h * HEAD..(h + 1) * HEAD].iter_mut().zip(&row[KV + k..]) {
                    *o += weight * v;
                }
            }
        }
        out
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Depth {
    Serial,
    Paired,
    Verify,
}

pub struct Model {
    tensors: Tensors,
}
impl Model {
    /// About 4.6 GB of resident Q8 weights. Call only after memory admission.
    pub fn open(root: &Path) -> io::Result<Self> {
        Ok(Self {
            tensors: read_shards(root)?,
        })
    }
    /// Same shapes and DRAM traffic, generated parameters. Explicit opt-in only.
    pub fn synthetic() -> Self {
        let mut seed = 123u32;
        let tensors = geometry()
            .into_iter()
            .map(|(name, (rows, cols))| {
                let t = if rows == 1 {
                    Tensor::Gamma(vec![1.; cols])
                } else {
                    let mut values = vec![0i8; rows * cols];
                    for v in &mut values {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        *v = (seed >> 24) as i8;
                    }
                    Tensor::Weight(Matrix {
                        cols,
                        values,
                        scales: vec![0.01 / (cols as f32).sqrt(); rows],
                    })
                };
                (name, t)
            })
            .collect();
        Self { tensors }
    }
    fn matrix(&self, key: &str) -> &Matrix {
        let Tensor::Weight(m) = &self.tensors[key] else {
            unreachable!()
        };
        m
    }
    fn gamma(&self, key: &str) -> &[f32] {
        let Tensor::Gamma(v) = &self.tensors[key] else {
            unreachable!()
        };
        v
    }
    fn batch(
        &self,
        pool: &Pool,
        prefix: &str,
        cache: &mut [Cache],
        mut inputs: Vec<Vec<f32>>,
    ) -> Vec<Vec<f32>> {
        for (i, kv) in cache.iter_mut().enumerate() {
            let key = |name: &str| format!("{prefix}.layers.{i}.{name}.weight");
            let gamma = |name: &str| self.gamma(&key(name));
            let project = |name: &str, z: &[Vec<f32>]| {
                let m = self.matrix(&key(name));
                let refs: Vec<_> = z.iter().map(Vec::as_slice).collect();
                m.project(&refs, pool, 0..m.scales.len())
            };
            let mut z = inputs.clone();
            let att_norm = gamma("attention_norm");
            for row in &mut z {
                rms(row, att_norm);
            }
            let g =
                (prefix == SLOW).then(|| (gamma("attention.q_norm"), gamma("attention.k_norm")));
            let att: Vec<_> = project("attention.wqkv", &z)
                .into_iter()
                .map(|mut row| kv.attend(&mut row, g))
                .collect();
            for (r, v) in inputs
                .iter_mut()
                .flatten()
                .zip(project("attention.wo", &att).into_iter().flatten())
            {
                *r += v;
            }
            z.clone_from(&inputs);
            let ffn_norm = gamma("ffn_norm");
            for row in &mut z {
                rms(row, ffn_norm);
            }
            let mut gate = project("feed_forward.w1", &z);
            for (v, u) in gate
                .iter_mut()
                .flatten()
                .zip(project("feed_forward.w3", &z).into_iter().flatten())
            {
                *v = *v / (1. + (-*v).exp()) * u;
            }
            for (r, v) in inputs
                .iter_mut()
                .flatten()
                .zip(project("feed_forward.w2", &gate).into_iter().flatten())
            {
                *r += v;
            }
        }
        let g = self.gamma(&format!("{prefix}.norm.weight"));
        for row in &mut inputs {
            rms(row, g);
        }
        inputs
    }

    // Position zero and the slow winner are both known. Additional
    // positions can be verified together, but only a matching prefix
    // and the target correction may influence subsequent rows.
    fn depth(
        &self,
        pool: &Pool,
        state: Vec<f32>,
        primary: usize,
        draft: Option<[usize; 10]>,
        mode: Depth,
    ) -> [usize; 10] {
        let fast = self.matrix("audio_decoder.embeddings.weight");
        let head = self.matrix("audio_decoder.output.weight");
        let mut cache: [Cache; 4] = std::array::from_fn(|_| Cache::default());
        let mut codes = [0; 10];
        codes[0] = primary;
        let mut pos = 1;
        let mut prefix = vec![state];
        if mode == Depth::Serial {
            self.batch(pool, FAST, &mut cache, std::mem::take(&mut prefix));
        }
        while pos < 10 {
            let skip = prefix.len();
            prefix.push(fast.embed(codes[pos - 1]));
            if let Some(d) = draft {
                for &id in d.iter().take(9).skip(pos).take(2) {
                    prefix.push(fast.embed(id));
                }
            }
            let rows = self.batch(pool, FAST, &mut cache, std::mem::take(&mut prefix));
            for row in rows.iter().skip(skip) {
                let token = head.logits(row, pool, false);
                codes[pos] = token;
                let miss = draft.is_some_and(|d| d[pos] != token);
                pos += 1;
                if miss {
                    for kv in &mut cache {
                        kv.rows.truncate(pos);
                    }
                    break;
                }
            }
        }
        codes
    }
    /// Greedy generation for a pre-tokenized prompt without reference audio.
    /// No cross-call reuse. Cap KV to 1024 positions for the research runner.
    pub fn generate(
        &self,
        pool: &Pool,
        prompt: &[usize],
        limit: usize,
        mode: Depth,
        mut emit: impl FnMut([usize; 10]) -> bool,
    ) -> io::Result<()> {
        if prompt.is_empty()
            || prompt.len() > 1024
            || limit > 1024 - prompt.len()
            || prompt.iter().any(|&id| id >= 155776)
        {
            return Err(io::Error::other("invalid S2 prompt or length"));
        }
        let text = self.matrix("text_model.model.embeddings.weight");
        let audio = self.matrix("audio_decoder.codebook_embeddings.weight");

        let mut slow: [Cache; 36] = std::array::from_fn(|_| Cache::default());
        let mut state = Vec::new();
        for chunk in prompt.chunks(if mode == Depth::Serial { 1 } else { 8 }) {
            state = self
                .batch(
                    pool,
                    SLOW,
                    &mut slow,
                    chunk.iter().map(|&token| text.embed(token)).collect(),
                )
                .pop()
                .unwrap();
        }
        let mut draft = None;
        for frame in 0..limit {
            let primary = text.logits(&state, pool, true);
            if primary == END {
                break;
            }
            let codes = self.depth(
                pool,
                std::mem::take(&mut state),
                primary - FIRST,
                draft,
                mode,
            );
            if mode == Depth::Verify {
                draft = Some(codes);
            }
            if !emit(codes) {
                break;
            }
            if frame + 1 < limit {
                let mut x = text.embed(primary);
                for (i, id) in codes.into_iter().enumerate() {
                    for (v, r) in x.iter_mut().zip(audio.embed(i * BOOK + id)) {
                        *v += r;
                    }
                }
                state = self.batch(pool, SLOW, &mut slow, vec![x]).pop().unwrap();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn layout() {
        assert_eq!(
            geometry().values().map(|(r, c)| r * c).sum::<usize>(),
            4561852416
        );
    }
    #[test]
    fn grouped_attention() {
        let mut cache = Cache::default();
        for t in 0..2 {
            let mut row = vec![0.; QUERY + 2 * KV];
            for (i, v) in row[QUERY + KV..].iter_mut().enumerate() {
                *v = (i / HEAD + t) as f32;
            }
            let output = cache.attend(&mut row, None);
            for (i, v) in output.iter().enumerate() {
                assert_eq!(*v, (i / HEAD / 4) as f32 + t as f32 * 0.5);
            }
        }
    }
}
