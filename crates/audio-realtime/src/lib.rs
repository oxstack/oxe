//! S2-Pro research speech and deterministic Dual-AR transport fixtures.
//! A frequency pilot carries one UTF-8 byte per frame for loopback testing.
#![deny(unsafe_code)]
use std::array::from_fn;

const D: usize = 16;
type Row = [f32; D];
pub const MAX_FRAMES: usize = 128;
pub const RATE: usize = 24000;
pub const HOP: usize = 2048;
pub fn samples(frames: usize) -> usize {
    frames * HOP * RATE / 44100
}

fn dot(a: &Row, b: &Row) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn norm(x: Row) -> Row {
    let scale = (dot(&x, &x) / D as f32 + 1e-5).sqrt().recip();
    x.map(|v| v * scale)
}
fn embedding(book: usize, id: usize) -> Row {
    let mut seed = ((book + 1) * 65537 + id) as u32;
    from_fn(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as f32 / 128. - 1.
    })
}

// Quantize activations once per projection. Fixed-width integer reductions
// are vectorizable, with worst-case accumulator magnitude 16 * 128 * 128.
struct Matrix(Vec<[i8; D]>);
impl Matrix {
    fn new(seed: usize, rows: usize) -> Self {
        Self(
            (0..rows)
                .map(|i| embedding(seed, i).map(|x| (x * 127.) as i8))
                .collect(),
        )
    }
    fn project(&self, x: Row, out: &mut [f32]) {
        let q = x.map(|v| (v * 32.).round() as i8);
        for (y, w) in out.iter_mut().zip(&self.0) {
            let sum: i32 = w
                .iter()
                .zip(q)
                .map(|(&a, b)| i32::from(a) * i32::from(b))
                .sum();
            *y = sum as f32 / (32. * 127. * 4.);
        }
    }
    fn apply(&self, x: Row) -> Row {
        let mut out = [0.; D];
        self.project(x, &mut out);
        out
    }
}
struct Layer {
    projections: [Matrix; 7],
    kv: Vec<(Row, Row)>,
}
fn rotate(mut v: Row, pos: usize) -> Row {
    for (i, pair) in v.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let (s, c) = (pos as f32 / 1e6_f32.powf((2 * i) as f32 / D as f32)).sin_cos();
        (pair[0], pair[1]) = (pair[0] * c - pair[1] * s, pair[1] * c + pair[0] * s);
    }
    v
}
impl Layer {
    fn forward(&mut self, mut x: Row, slow: bool) -> Row {
        let [q, k, v, o, gate, up, down] = &self.projections;
        let z = norm(x);
        let qk = |m: &Matrix| {
            let a = m.apply(z);
            rotate(if slow { norm(a) } else { a }, self.kv.len())
        };
        let q = qk(q);
        self.kv.push((qk(k), v.apply(z)));
        let mut scores = [0.; MAX_FRAMES];
        let scores = &mut scores[..self.kv.len()];
        for (s, (key, _)) in scores.iter_mut().zip(&self.kv) {
            *s = dot(&q, key) / 4.;
        }
        let high = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut a = [0.; D];
        let mut sum = 0.;
        for (&s, (_, value)) in scores.iter().zip(&self.kv) {
            let w = (s - high).exp();
            sum += w;
            for (t, v) in a.iter_mut().zip(value) {
                *t += w * v;
            }
        }
        let y = o.apply(a.map(|v| v / sum));
        for (v, t) in x.iter_mut().zip(y) {
            *v += t;
        }
        let z = norm(x);
        let g = gate.apply(z);
        let u = up.apply(z);
        let y = down.apply(from_fn(|i| u[i] * g[i] / (1. + (-g[i]).exp())));
        from_fn(|i| x[i] + y[i])
    }
}

struct Transformer {
    layers: Vec<Layer>,
    head: Matrix,
    slow: bool,
}
impl Transformer {
    fn new(slow: bool) -> Self {
        let count = if slow { 36 } else { 4 };
        Self {
            slow,
            layers: (0..count)
                .map(|l| Layer {
                    kv: Vec::with_capacity(if slow { MAX_FRAMES } else { 11 }),
                    projections: from_fn(|i| Matrix::new(100 + count * 10 + l * 7 + i, D)),
                })
                .collect(),
            head: Matrix::new(count, 4096),
        }
    }
    fn step(&mut self, x: Row) -> Row {
        norm(
            self.layers
                .iter_mut()
                .fold(x, |x, l| l.forward(x, self.slow)),
        )
    }
    fn rewind(&mut self, len: usize) {
        for l in &mut self.layers {
            l.kv.truncate(len);
        }
    }
    fn winner(&self, h: Row, range: std::ops::Range<usize>) -> usize {
        let mut scores = [0.; 4096];
        self.head.project(h, &mut scores);
        range
            .reduce(|a, b| if scores[b] > scores[a] { b } else { a })
            .unwrap()
    }
    // Verify the preceding frame's residuals in causal order. Keep the
    // mismatching row (its input was valid), discard all later KV.
    fn depth(&mut self, h: Row, primary: usize, draft: Option<[usize; 10]>) -> [usize; 10] {
        self.rewind(0);
        self.step(h);
        let mut codes = [0; 10];
        codes[0] = primary;
        let mut i = 1;
        while i < 10 {
            let width = if draft.is_some() { (10 - i).min(3) } else { 1 };
            let mut rows = [[0.; D]; 3];
            for (j, row) in rows.iter_mut().enumerate().take(width) {
                let token = if j == 0 {
                    codes[i - 1]
                } else {
                    draft.unwrap()[i + j - 1]
                };
                *row = embedding(50, token);
            }
            for layer in &mut self.layers {
                for row in &mut rows[..width] {
                    *row = layer.forward(*row, false);
                }
            }
            for row in &rows[..width] {
                codes[i] = self.winner(norm(*row), 0..4096);
                let miss = draft.is_some_and(|d| d[i] != codes[i]);
                i += 1;
                if miss {
                    self.rewind(i);
                    break;
                }
            }
        }
        codes
    }
}

pub mod codec;

#[derive(Default)]
struct Decoder {
    dac: codec::Decoder,
    phase: usize,
}
impl Decoder {
    fn frame(&mut self, codes: [usize; 10], index: usize, pilot_byte: u8) -> Vec<u8> {
        let native = self.dac.frame(codes);
        let n = samples(index + 1) - samples(index);
        let mut buf = Vec::with_capacity(2 * n);
        for noise in native {
            self.phase += RATE;
            if self.phase >= 44100 {
                self.phase -= 44100;
                let j = buf.len() / 2;
                let phase = std::f32::consts::TAU * j as f32 / n as f32;
                let pilot = ((f32::from(pilot_byte) + 16.) * phase).sin();
                let sample = (pilot * 4000. + noise as f32 / 128.) as i16;
                buf.extend(sample.to_le_bytes());
            }
        }
        buf
    }
}

pub struct Synthesis {
    slow: Transformer,
    fast: Transformer,
    text: Vec<u8>,
    index: usize,
    last: Option<[usize; 10]>,
    decoder: Decoder,
}
pub fn validate(text: &str) -> Result<(), &'static str> {
    if text.is_empty() || text.len() > MAX_FRAMES || text.chars().any(char::is_control) {
        return Err("expected 1-128 printable UTF-8 bytes");
    }
    Ok(())
}
impl Synthesis {
    pub fn new(text: &str) -> Result<Self, &'static str> {
        validate(text)?;
        Ok(Self {
            slow: Transformer::new(true),
            fast: Transformer::new(false),
            text: text.as_bytes().to_vec(),
            index: 0,
            last: None,
            decoder: Decoder::default(),
        })
    }
}
impl Iterator for Synthesis {
    type Item = Vec<u8>;
    fn next(&mut self) -> Option<Vec<u8>> {
        let byte = usize::from(*self.text.get(self.index)?);
        let mut input = embedding(51, byte);
        if let Some(last) = self.last {
            for (i, id) in last.into_iter().enumerate() {
                for (x, y) in input.iter_mut().zip(embedding(i, id)) {
                    *x += y;
                }
            }
        }
        let h = self.slow.step(input);
        let primary = self.slow.winner(h, byte * 16..byte * 16 + 16);
        let codes = self.fast.depth(h, primary, self.last);
        self.last = Some(codes);
        let pcm = self.decoder.frame(codes, self.index, byte as u8);
        self.index += 1;
        Some(pcm)
    }
}

pub fn transcribe(pcm: &[u8]) -> Result<String, &'static str> {
    let err = "expected complete fixture PCM16 frames";
    let mut bytes = Vec::new();
    let mut start = 0;
    while start < pcm.len() && bytes.len() < MAX_FRAMES {
        let end = 2 * samples(bytes.len() + 1);
        let frame = pcm.get(start..end).ok_or(err)?;
        let mut prev = 0;
        let mut crossings = 0usize;
        let mut correlation = 0.;
        for p in frame.as_chunks::<2>().0 {
            let v = i16::from_le_bytes([p[0], p[1]]);
            if !(-1200..=1200).contains(&v) {
                if prev <= 0 && v > 0 {
                    crossings += 1;
                }
                prev = v;
            }
        }
        let byte = u8::try_from(crossings.checked_sub(16).ok_or(err)?).map_err(|_| err)?;
        for (j, p) in frame.as_chunks::<2>().0.iter().enumerate() {
            let phase = std::f32::consts::TAU * j as f32 / (frame.len() / 2) as f32;
            let residual =
                i16::from_le_bytes([p[0], p[1]]) as f32 - 4000. * (crossings as f32 * phase).sin();
            correlation += residual * residual;
        }
        if correlation > 500. * 500. * (frame.len() / 2) as f32 {
            return Err(err);
        }
        bytes.push(byte);
        start = end;
    }
    if start != pcm.len() || bytes.is_empty() {
        return Err(err);
    }
    String::from_utf8(bytes).map_err(|_| err)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn verify_matches_serial() {
        let mut model = Transformer::new(false);
        for id in [0, 16, 4095] {
            let h = embedding(0, id);
            let target = model.depth(h, id, None);
            for i in 1..10 {
                let mut draft = target;
                draft[i] ^= 1;
                assert_eq!(target, model.depth(h, id, Some(draft)));
                assert!(model.layers.iter().all(|l| l.kv.len() == 10));
            }
        }
    }
    #[test]
    fn loopback() {
        let text = "Timer på!";
        let pcm: Vec<_> = Synthesis::new(text).unwrap().flatten().collect();
        assert_eq!(pcm.len(), samples(text.len()) * 2);
        assert_eq!(transcribe(&pcm), Ok(text.to_owned()));
        assert!(transcribe(&pcm[1..]).is_err());
        assert!(transcribe(&vec![0; 2 * samples(1)]).is_err());
    }
}
mod dac;
pub mod fish;
pub mod s2;

/// Full-size bandwidth fixture. The side channel is independent of the model
/// output so the complete 4097-row constrained slow head can be evaluated.
pub fn loopback_full(
    model: &s2::Model,
    pool: &sched::Pool,
    text: &str,
    mut emit: impl FnMut(Vec<u8>) -> bool,
) -> std::io::Result<()> {
    validate(text).map_err(std::io::Error::other)?;
    let mut decoder = Decoder::default();
    let mut i = 0;
    model.generate(pool, &[151677], text.len(), s2::Depth::Paired, |codes| {
        let data = decoder.frame(codes, i, text.as_bytes()[i]);
        i += 1;
        emit(data)
    })
}
pub mod listener;
