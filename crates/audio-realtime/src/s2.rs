//! Research-only S2-Pro Q8 code generator. Input is an already templated
//! sequence of token IDs. The speech backend adds Fish embedding scaling.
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
#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code)]
#[target_feature(enable = "dotprod")]
unsafe fn sdot(a: &[i8], b: &[i8]) -> i32 {
    use std::arch::aarch64::*;
    let mut sums = [vdupq_n_s32(0); 4];
    for (x, y) in a.as_chunks::<64>().0.iter().zip(b.as_chunks::<64>().0) {
        for (i, sum) in sums.iter_mut().enumerate() {
            // SAFETY: each 64-byte chunk contains four full unaligned loads.
            unsafe {
                *sum = vdotq_s32(
                    *sum,
                    vld1q_s8(x.as_ptr().add(i * 16)),
                    vld1q_s8(y.as_ptr().add(i * 16)),
                );
            }
        }
    }
    vaddvq_s32(vaddq_s32(
        vaddq_s32(sums[0], sums[1]),
        vaddq_s32(sums[2], sums[3]),
    ))
}

#[allow(unsafe_code)]
fn dot(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    if a.len().is_multiple_of(64)
        && a.len() == b.len()
        && std::arch::is_aarch64_feature_detected!("dotprod")
    {
        // SAFETY: runtime CPU feature check above.
        return unsafe { sdot(a, b) };
    }
    scalar_dot(a, b)
}

fn scalar_dot(a: &[i8], b: &[i8]) -> i32 {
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
    fn embed(&self, r: usize, dst: &mut [f32]) {
        for (out, &v) in dst.iter_mut().zip(self.row(r)) {
            *out = v as f32 * self.scales[r];
        }
    }
}

// One preallocated workspace for all prompt, slow and depth projections.
// The row layout is shared by serial, paired and verified execution.
const BATCH: usize = 8;
struct Projection {
    q: Vec<i8>,
    out: Vec<AtomicU32>,
}
impl Projection {
    fn project(
        &mut self,
        pool: &Pool,
        m: &Matrix,
        input: &[f32],
        gate: Option<&Matrix>,
        rows: std::ops::Range<usize>,
    ) {
        let n = input.len() / m.cols;
        let mut scales = [0.; BATCH];
        for ((x, q), scale) in input
            .chunks_exact(m.cols)
            .zip(self.q.chunks_exact_mut(m.cols))
            .zip(&mut scales)
        {
            *scale = quantize(x, q);
        }
        // Reuse the same quantized activation for W1 and W3. Fuse SiLU
        // before publishing each row so W2 consumes one gate buffer.
        pool.run(|ctx| {
            let step = rows.len().div_ceil(ctx.nthreads);
            let start = ctx.tid * step;
            for i in start..(start + step).min(rows.len()) {
                let r = rows.start + i;
                let w = m.row(r);
                for (j, (&scale, q)) in scales[..n]
                    .iter()
                    .zip(self.q.chunks_exact(m.cols))
                    .enumerate()
                {
                    let mut v = dot(w, q) as f32 * scale * m.scales[r];
                    if let Some(up) = gate {
                        let u = dot(up.row(r), q) as f32 * scale * up.scales[r];
                        v = v / (1. + (-v).exp()) * u;
                    }
                    self.out[j * rows.len() + i].store(v.to_bits(), Ordering::Relaxed);
                }
            }
        });
    }
    fn values(&self) -> impl Iterator<Item = f32> + '_ {
        self.out
            .iter()
            .map(|v| f32::from_bits(v.load(Ordering::Relaxed)))
    }
    fn logits(&mut self, pool: &Pool, m: &Matrix, x: &[f32], slow: bool) -> usize {
        let start = if slow { FIRST } else { 0 };
        self.project(pool, m, x, None, start..start + BOOK);
        let mut best = if slow {
            let scale = quantize(x, &mut self.q[..D]);
            (
                END,
                dot(m.row(END), &self.q[..D]) as f32 * scale * m.scales[END],
            )
        } else {
            (0, f32::NEG_INFINITY)
        };
        for (i, v) in self.values().take(BOOK).enumerate() {
            if v > best.1 {
                best = (start + i, v);
            }
        }
        best.0
    }
}

struct Layer<'a> {
    cache: Cache,
    attention_norm: &'a [f32],
    qk: Option<(&'a [f32], &'a [f32])>,
    ffn_norm: &'a [f32],
    qkv: &'a Matrix,
    wo: &'a Matrix,
    w1: &'a Matrix,
    w2: &'a Matrix,
    w3: &'a Matrix,
}
struct Stack<'a> {
    layers: Vec<Layer<'a>>,
    norm: &'a [f32],
}
struct Scratch {
    proj: Projection,
    z: Vec<f32>,
    qkv: Vec<f32>,
    scores: Vec<f32>,
}
impl Scratch {
    fn new() -> Self {
        Self {
            proj: Projection {
                q: vec![0; BATCH * FF],
                out: (0..BATCH * FF).map(|_| AtomicU32::new(0)).collect(),
            },
            z: vec![0.; BATCH * FF],
            qkv: vec![0.; QUERY + 2 * KV],
            scores: vec![0.; 1024],
        }
    }
    fn batch(&mut self, pool: &Pool, stack: &mut Stack<'_>, x: &mut [f32]) {
        let n = x.len() / D;
        for layer in &mut stack.layers {
            let z = &mut self.z[..x.len()];
            z.copy_from_slice(x);
            for row in z.as_chunks_mut::<D>().0 {
                rms(row, layer.attention_norm);
            }
            self.proj
                .project(pool, layer.qkv, z, None, 0..QUERY + 2 * KV);
            let att = &mut self.z[..n * QUERY];
            {
                let mut values = self.proj.values();
                for row in att.as_chunks_mut::<QUERY>().0 {
                    for (v, a) in self.qkv.iter_mut().zip(&mut values) {
                        *v = a;
                    }
                    layer
                        .cache
                        .attend(&mut self.qkv, layer.qk, row, &mut self.scores);
                }
            }
            self.proj.project(pool, layer.wo, att, None, 0..D);
            for (v, a) in x.iter_mut().zip(self.proj.values()) {
                *v += a;
            }
            let z = &mut self.z[..x.len()];
            z.copy_from_slice(x);
            for row in z.as_chunks_mut::<D>().0 {
                rms(row, layer.ffn_norm);
            }
            self.proj.project(pool, layer.w1, z, Some(layer.w3), 0..FF);
            let gate = &mut self.z[..n * FF];
            for (v, a) in gate.iter_mut().zip(self.proj.values()) {
                *v = a;
            }
            self.proj.project(pool, layer.w2, gate, None, 0..D);
            for (v, a) in x.iter_mut().zip(self.proj.values()) {
                *v += a;
            }
        }
        for row in x.as_chunks_mut::<D>().0 {
            rms(row, stack.norm);
        }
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
    static TABLE: std::sync::OnceLock<Vec<[(f32, f32); HEAD / 2]>> = std::sync::OnceLock::new();
    let angles = &TABLE.get_or_init(|| {
        (0..1024)
            .map(|pos| {
                std::array::from_fn(|i| {
                    (pos as f32 * 1e6_f32.powf(-(2. * i as f32) / HEAD as f32)).sin_cos()
                })
            })
            .collect()
    })[pos];
    for (i, p) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let (s, c) = angles[i];
        (p[0], p[1]) = (p[0] * c - p[1] * s, p[1] * c + p[0] * s);
    }
}
#[derive(Default)]
struct Cache {
    rows: Vec<f32>,
}
impl Cache {
    fn attend(
        &mut self,
        qkv: &mut [f32],
        gamma: Option<(&[f32], &[f32])>,
        out: &mut [f32],
        scores: &mut [f32],
    ) {
        let (q, kv) = qkv.split_at_mut(QUERY);
        let pos = self.rows.len() / (2 * KV);
        for key in kv[..KV].as_chunks_mut::<HEAD>().0 {
            if let Some((_, g)) = gamma {
                rms(key, g);
            }
            rope(key, pos);
        }
        self.rows.extend_from_slice(kv);
        out.fill(0.);
        let scores = &mut scores[..pos + 1];
        for (h, query) in q.as_chunks_mut::<HEAD>().0.iter_mut().enumerate() {
            if let Some((g, _)) = gamma {
                rms(query, g);
            }
            rope(query, pos);
            let k = h / 4 * HEAD;
            for (score, row) in scores.iter_mut().zip(self.rows.as_chunks::<{ 2 * KV }>().0) {
                *score = query
                    .iter()
                    .zip(&row[k..k + HEAD])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    / (HEAD as f32).sqrt();
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.;
            for score in scores.iter_mut() {
                *score = (*score - max).exp();
                sum += *score;
            }
            for (score, row) in scores.iter().zip(self.rows.as_chunks::<{ 2 * KV }>().0) {
                let weight = score / sum;
                for (o, v) in out[h * HEAD..(h + 1) * HEAD].iter_mut().zip(&row[KV + k..]) {
                    *o += weight * v;
                }
            }
        }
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
    scale_audio: bool,
}
impl Model {
    /// About 4.6 GB of resident Q8 weights. Call only after memory admission.
    pub fn open(root: &Path) -> io::Result<Self> {
        Ok(Self {
            tensors: read_shards(root)?,
            scale_audio: false,
        })
    }
    pub(crate) fn for_speech(root: &Path) -> io::Result<Self> {
        Ok(Self {
            tensors: read_shards(root)?,
            scale_audio: true,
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
        Self {
            tensors,
            scale_audio: false,
        }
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
    fn stack(&self, prefix: &str, count: usize, capacity: usize) -> Stack<'_> {
        let layers = (0..count)
            .map(|i| {
                let key = |name: &str| format!("{prefix}.layers.{i}.{name}.weight");
                let gamma = |name: &str| self.gamma(&key(name));
                let matrix = |name: &str| self.matrix(&key(name));
                Layer {
                    cache: Cache {
                        rows: Vec::with_capacity(capacity * 2 * KV),
                    },
                    attention_norm: gamma("attention_norm"),
                    qk: (prefix == SLOW)
                        .then(|| (gamma("attention.q_norm"), gamma("attention.k_norm"))),
                    ffn_norm: gamma("ffn_norm"),
                    qkv: matrix("attention.wqkv"),
                    wo: matrix("attention.wo"),
                    w1: matrix("feed_forward.w1"),
                    w2: matrix("feed_forward.w2"),
                    w3: matrix("feed_forward.w3"),
                }
            })
            .collect();
        Stack {
            layers,
            norm: self.gamma(&format!("{prefix}.norm.weight")),
        }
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

        let fast = self.matrix("audio_decoder.embeddings.weight");
        let head = self.matrix("audio_decoder.output.weight");
        let mut slow = self.stack(SLOW, 36, prompt.len() + limit);
        let mut depth = self.stack(FAST, 4, 10);
        let mut scratch = Scratch::new();
        let mut batch = vec![0.; D * BATCH];
        for chunk in prompt.chunks(if mode == Depth::Serial { 1 } else { BATCH }) {
            for (&id, row) in chunk.iter().zip(batch.as_chunks_mut::<D>().0) {
                text.embed(id, row);
            }
            let end = chunk.len() * D;
            scratch.batch(pool, &mut slow, &mut batch[..end]);
            batch.copy_within(end - D..end, 0);
        }
        let mut draft: Option<[usize; 10]> = None;
        for frame in 0..limit {
            let primary = scratch.proj.logits(pool, text, &batch[..D], true);
            if primary == END {
                break;
            }
            for layer in &mut depth.layers {
                layer.cache.rows.clear();
            }
            let mut codes = [0; 10];
            codes[0] = primary - FIRST;
            let mut pos = 1;
            let mut skip = 1;
            if mode == Depth::Serial {
                scratch.batch(pool, &mut depth, &mut batch[..D]);
                skip = 0;
            }
            // Position zero and the primary are known. Draft at most two
            // additional rows and rewind to the verified prefix on mismatch.
            while pos < 10 {
                fast.embed(codes[pos - 1], &mut batch[skip * D..][..D]);
                let mut n = skip + 1;
                if let Some(d) = draft {
                    for &id in d.iter().take(9).skip(pos).take(2) {
                        fast.embed(id, &mut batch[n * D..][..D]);
                        n += 1;
                    }
                }
                scratch.batch(pool, &mut depth, &mut batch[..n * D]);
                for row in batch[skip * D..n * D].as_chunks::<D>().0 {
                    let token = scratch.proj.logits(pool, head, row, false);
                    codes[pos] = token;
                    let miss = draft.is_some_and(|d| d[pos] != token);
                    pos += 1;
                    if miss {
                        for layer in &mut depth.layers {
                            layer.cache.rows.truncate(pos * 2 * KV);
                        }
                        break;
                    }
                }
                skip = 0;
            }
            if mode == Depth::Verify {
                draft = Some(codes);
            }
            if !emit(codes) {
                break;
            }
            if frame + 1 < limit {
                let x = &mut batch[..D];
                text.embed(primary, x);
                for (i, id) in codes.into_iter().enumerate() {
                    let r = i * BOOK + id;
                    for (v, &a) in x.iter_mut().zip(audio.row(r)) {
                        *v += a as f32 * audio.scales[r];
                    }
                }
                if self.scale_audio {
                    for v in x.iter_mut() {
                        *v /= 11_f32.sqrt();
                    }
                }
                scratch.batch(pool, &mut slow, x);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_integer_reduction() {
        for n in [63, 64, 128, D, FF] {
            let a: Vec<_> = (0..n).map(|i| i as i8).collect();
            let b: Vec<_> = a.iter().copied().rev().collect();
            assert_eq!(dot(&a, &b), scalar_dot(&a, &b));
        }
    }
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
            let mut output = vec![0.; QUERY];
            cache.attend(&mut row, None, &mut output, &mut [0.; 2]);
            for (i, v) in output.iter().enumerate() {
                assert_eq!(*v, (i / HEAD / 4) as f32 + t as f32 * 0.5);
            }
        }
    }
}
