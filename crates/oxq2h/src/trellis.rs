//! Row rotations and competing 24-bit block encoders.
use crate::{
    codec::{syav, Block, Metric},
    Weights,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coding {
    Legacy,
    Vq,
    Trellis,
}

impl Weights<'_> {
    /// Multiplier on the hidden activation of a live neuron for the two
    /// rotated formats. Call after rank validates the shapes and indices.
    fn balanced_gain(&self, i: usize) -> f32 {
        let k = self.k;
        let norm = |w: &[f32]| {
            w[i * k..][..k]
                .iter()
                .map(|&x| f64::from(x).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        // Equalize the down norm and a proxy for hidden RMS. Absorb this
        // gain in up (sqrt for squared ReLU), leaving the gate unchanged.
        let up = norm(self.up);
        let hidden = up * self.gate.map_or(up, norm);
        let gain = (norm(self.down) / hidden).sqrt();
        (gain as f32).clamp(f32::MIN_POSITIVE, f32::MAX)
    }
}

pub(crate) fn gains(w: &Weights<'_>, group: &[usize], coding: Coding) -> Vec<f32> {
    if coding == Coding::Legacy {
        return vec![1.; group.len()];
    }
    group.iter().map(|&i| w.balanced_gain(i)).collect()
}

// Lloyd centroids for 262144 standard Gaussian 4-vectors, 80 iterations,
// rounded at 48 units per sigma. These bytes define the VQ wire format.
pub(crate) static BOOK: [[i8; 4]; 64] = [
    [-41, 86, -22, -6],
    [25, -15, -13, 38],
    [4, 58, -83, 43],
    [51, -10, 13, -3],
    [-65, 14, 42, 70],
    [-18, -53, 72, -31],
    [52, 37, -21, 71],
    [35, -86, 21, 32],
    [-34, 32, 85, -38],
    [-73, 57, 37, 2],
    [20, -24, 47, 42],
    [-81, 24, -22, -49],
    [-26, -66, 2, -77],
    [12, -22, -36, -19],
    [-75, -57, -14, 55],
    [25, 26, -13, -32],
    [-33, 70, 15, -80],
    [12, 3, 50, -15],
    [-80, -25, 45, 0],
    [-13, -3, 102, 26],
    [-29, -20, -72, -55],
    [93, -16, 21, -44],
    [41, -25, -64, 68],
    [0, -43, 12, 1],
    [59, 43, -5, -75],
    [-3, -76, -37, 47],
    [-56, 28, -84, 4],
    [91, -27, 13, 48],
    [18, -1, 58, -87],
    [24, -30, -100, 4],
    [-35, 53, -14, 52],
    [-86, -50, -36, -28],
    [12, 80, 33, -30],
    [58, 26, 61, 45],
    [-5, -84, -48, -24],
    [-23, 26, 15, -35],
    [-28, 5, -46, 87],
    [-9, 7, -21, -94],
    [41, -81, 22, -41],
    [-42, -91, 16, -4],
    [-29, 8, 34, 16],
    [16, -40, 10, 99],
    [15, -21, 15, -51],
    [81, 56, 17, 3],
    [56, -44, 80, -3],
    [49, -36, -41, -72],
    [42, 25, -82, -41],
    [83, 14, -47, 5],
    [16, 36, 10, 18],
    [-28, -18, -4, 42],
    [-14, 54, -57, -50],
    [16, 98, 9, 46],
    [-28, 19, -24, -1],
    [39, 82, -38, -9],
    [66, -60, -37, 2],
    [-31, -58, 56, 53],
    [-60, -12, 37, -71],
    [53, 35, 77, -30],
    [-39, -25, -6, -22],
    [-89, 14, -20, 26],
    [-9, 64, 67, 30],
    [3, 28, 31, 85],
    [-37, -31, -67, 22],
    [14, 20, -50, 17],
];

pub(crate) fn block_signs() -> impl Iterator<Item = bool> {
    let mut state = 0x3ab17219u32;
    std::iter::from_fn(move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        Some(state >> 31 != 0)
    })
}

/// Orthonormal signed FWHT. Split non-power-of-two padded rows into
/// descending powers of two so that padding never exceeds 15 floats.
pub fn rotate(row: &[f32]) -> Vec<f32> {
    let mut v = Vec::new();
    rotate_into(row, &mut v);
    v
}

fn rotate_into(row: &[f32], v: &mut Vec<f32>) {
    v.clear();
    v.reserve(row.len().next_multiple_of(16));
    v.extend_from_slice(row);
    v.resize(row.len().next_multiple_of(16), 0.);
    for (block, flip) in v.as_chunks_mut::<16>().0.iter_mut().zip(block_signs()) {
        // A bent 4-bit sign sequence spreads the common component
        // equally over the 16 coordinates of each LDLQ block.
        for (i, a) in block.iter_mut().enumerate() {
            if flip ^ (0x7888 & (1 << i) != 0) {
                *a = -*a;
            }
        }
    }
    let mut tail = &mut v[..];
    while !tail.is_empty() {
        let n = tail.len().ilog2();
        let (chunk, rest) = tail.split_at_mut(1 << n);
        for level in 0..n {
            let half = 1 << level;
            for pair in chunk.chunks_exact_mut(2 * half) {
                let (a, b) = pair.split_at_mut(half);
                for (x, y) in a.iter_mut().zip(b) {
                    (*x, *y) = (*x + *y, *x - *y);
                }
            }
        }
        let s = 1. / (chunk.len() as f32).sqrt();
        for a in chunk {
            *a *= s;
        }
        tail = rest;
    }
}

pub(crate) fn batch(input: &[f32], m: usize, x: &mut Vec<Block>, temp: &mut Vec<f32>) {
    let width = input.len() / m;
    x.resize(width.div_ceil(16) * m, [0.; 16]);
    for (t, row) in input.chunks_exact(width).enumerate() {
        rotate_into(row, temp);
        for (i, b) in temp.as_chunks::<16>().0.iter().enumerate() {
            x[i * m + t] = *b;
        }
    }
}

// For a fixed suffix, project the target once per transition group.
// Only the four local triangular columns vary with the incoming code.
fn target(w: Block, q: Block, start: usize, s: f32, h: &Metric) -> [f32; 4] {
    std::array::from_fn(|lane| {
        let i = start + lane;
        if let Some(l) = &h.0 {
            (i..16).map(|j| (w[j] - s * q[j]) * l[j][i]).sum()
        } else {
            w[i]
        }
    })
}

fn distance(t: [f32; 4], v: [f32; 4], start: usize, s: f32, h: &Metric) -> f32 {
    let mut cost = 0.;
    for i in 0..4 {
        let x = if let Some(l) = &h.0 {
            (i..4).map(|j| v[j] * l[start + j][start + i]).sum()
        } else {
            v[i]
        };
        let e = t[i] - s * x;
        cost += e * e;
    }
    cost
}

pub(crate) fn vq(w: Block, s: f32, h: &Metric, out: &mut Vec<u8>) -> Block {
    let mut q = [0.; 16];
    let mut bits = 0u32;
    // Without feedback the four codes are independent. Keep the same
    // operation order per code and let LLVM vectorize across sub-vectors.
    if h.0.is_none() {
        let mut best = [f32::INFINITY; 4];
        let mut indices = [0usize; 4];
        for (code, entry) in BOOK.iter().enumerate() {
            let scaled = entry.map(|x| s * f32::from(x));
            for lane in 0..4 {
                let mut cost = 0.;
                for j in 0..4 {
                    let delta = w[lane * 4 + j] - scaled[j];
                    cost += delta * delta;
                }
                if cost < best[lane] {
                    best[lane] = cost;
                    indices[lane] = code;
                }
            }
        }
        for (lane, index) in indices.into_iter().enumerate() {
            bits |= (index as u32) << (lane * 6);
            q[lane * 4..lane * 4 + 4].copy_from_slice(&BOOK[index].map(f32::from));
        }
        out.extend_from_slice(&bits.to_le_bytes()[..3]);
        return q;
    }
    for start in [12, 8, 4, 0] {
        let t = target(w, q, start, s, h);
        let mut best = f32::INFINITY;
        let mut index = 0;
        for (code, entry) in BOOK.iter().enumerate() {
            let v = entry.map(f32::from);
            let cost = distance(t, v, start, s, h);
            if cost < best {
                best = cost;
                index = code;
                q[start..start + 4].copy_from_slice(&v);
            }
        }
        bits = (bits << 6) | index as u32;
    }
    out.extend_from_slice(&bits.to_le_bytes()[..3]);
    q
}

#[derive(Clone, Copy)]
struct Path {
    cost: f32,
    bits: u32,
    q: Block,
}

// Reverse Viterbi beam. Each transition prepends six bits, retaining ten
// bits of suffix state. The final vector starts from a zero suffix.
pub(crate) fn beam(w: Block, s: f32, h: &Metric, out: &mut Vec<u8>) -> Block {
    const WIDTH: usize = 12;
    let empty = Path {
        cost: f32::INFINITY,
        bits: 0,
        q: [0.; 16],
    };
    let mut paths = [empty; WIDTH];
    paths[0].cost = 0.;
    let mut count = 1;
    for start in [12, 8, 4, 0] {
        let mut next = [empty; WIDTH];
        let limit = if start == 0 { 1 } else { WIDTH };
        for p in &paths[..count] {
            let t = target(w, p.q, start, s, h);
            for code in 0..64 {
                let bits = (p.bits << 6) | code;
                let v = syav(bits & 65535).map(f32::from);
                let cost = p.cost + distance(t, v, start, s, h);
                if cost < next[limit - 1].cost {
                    let mut q = p.q;
                    q[start..start + 4].copy_from_slice(&v);
                    let mut j = limit - 1;
                    while j > 0 && cost < next[j - 1].cost {
                        next[j] = next[j - 1];
                        j -= 1;
                    }
                    next[j] = Path { cost, bits, q };
                }
            }
        }
        paths = next;
        count = limit;
    }
    out.extend(&paths[0].bits.to_le_bytes()[..3]);
    paths[0].q
}

#[cfg(any(test, not(oxq2h_asm)))]
pub(crate) fn decode(data: &[u8], coding: Coding) -> Block {
    let word = u32::from_le_bytes([data[0], data[1], data[2], 0]);
    let mut q = [0.; 16];
    for (i, v) in q.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let bits = word >> (6 * i);
        *v = match coding {
            Coding::Legacy => syav(bits & 63),
            Coding::Vq => BOOK[(bits & 63) as usize],
            Coding::Trellis => syav(bits & 65535),
        }
        .map(f32::from);
    }
    q
}

#[test]
fn orthogonal_and_interleaved() {
    for width in [1, 16, 37, 512, 768, 2048, 4096] {
        let x: Vec<_> = (0..2 * width).map(|i| (0.15 * i as f32).sin()).collect();
        let (a, b) = x.split_at(width);
        let dot = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum::<f64>()
        };
        let (u, v) = (rotate(a), rotate(b));
        assert!((dot(a, b) - dot(&u, &v)).abs() < 1e-6 * width as f64);
        let mut packed = Vec::new();
        batch(&x, 2, &mut packed, &mut Vec::new());
        for (i, pair) in packed.as_chunks::<2>().0.iter().enumerate() {
            assert_eq!(pair[0], u.as_chunks::<16>().0[i]);
            assert_eq!(pair[1], v.as_chunks::<16>().0[i]);
        }
    }
}

#[test]
fn exact_codewords() {
    for coding in [Coding::Vq, Coding::Trellis] {
        for data in [[0; 3], [255; 3], [17, 128, 93], [13, 45, 67]] {
            let w = decode(&data, coding);
            let mut out = Vec::new();
            let encode = if coding == Coding::Vq { vq } else { beam };
            let q = encode(w, 1., &Metric(None), &mut out);
            assert_eq!(q, w);
            assert_eq!(decode(&out, coding), q);
        }
    }
}
