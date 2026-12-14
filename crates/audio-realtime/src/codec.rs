//! Reduced, deterministic RVQ codec for testing causal boundaries. These
//! filters and books are synthetic and do not represent a trained Fish DAC.
use super::{embedding, HOP};
use std::array::from_fn;

type Vector = [f32; 8];
const STRIDES: [usize; 6] = [2, 2, 8, 8, 4, 2];

fn vector(book: usize, id: usize) -> Vector {
    let row = embedding(book, id);
    let gain = 0.65f32.powi(book as i32);
    from_fn(|i| row[i] * gain)
}
fn decode(codes: [usize; 10]) -> Vector {
    let mut v = [0.; 8];
    for (book, id) in codes.into_iter().enumerate() {
        let id = if book == 0 {
            id.min(4095)
        } else {
            id.min(1023)
        };
        for (x, y) in v.iter_mut().zip(vector(book, id)) {
            *x += y;
        }
    }
    v
}

/// Encode one native-rate frame by successive nearest-residual search.
pub fn encode(pcm: &[i16; HOP]) -> [usize; 10] {
    let mut residual = [0.; 8];
    for (i, &v) in pcm.iter().enumerate() {
        residual[i % 8] += v as f32 / (32768. * (HOP / 8) as f32);
    }
    from_fn(|book| {
        let size = if book == 0 { 4096 } else { 1024 };
        let mut best = (0, f32::INFINITY);
        for id in 0..size {
            let v = vector(book, id);
            let d = residual
                .iter()
                .zip(v)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>();
            if d < best.1 {
                best = (id, d);
            }
        }
        for (x, r) in residual.iter_mut().zip(vector(book, best.0)) {
            *x -= r;
        }
        best.0
    })
}

// A stride-s transposed convolution with 2s taps leaves exactly s pending
// samples. Carry them across calls, cropping the final tail once at EOS.
#[derive(Default)]
struct Stage {
    overlap: [Vector; 8],
    history: [f32; 10],
    cursor: usize,
}
impl Stage {
    fn expand(&mut self, x: Vector, out: &mut [Vector]) {
        let stride = out.len();
        for (j, row) in out.iter_mut().enumerate() {
            let w = (j + 1) as f32 / stride as f32;
            for (i, y) in row.iter_mut().enumerate() {
                let tap = x[(i + j) % 8];
                *y = tap * w + self.overlap[j][i];
                self.overlap[j][i] = tap * (1. - w);
            }
            let k = self.cursor;
            let delayed = |d: usize| self.history[(k + 10 - d) % 10];
            let h = row[0] + 0.1 * (delayed(1) + delayed(3) + delayed(9));
            self.history[k] = row[0];
            self.cursor = (k + 1) % 10;
            row[0] = h + h.sin().powi(2);
        }
    }
}

#[derive(Default)]
pub struct Decoder {
    stages: [Stage; 6],
}
impl Decoder {
    /// Decode one hop, preserving overlap and dilation histories. Drop the
    /// decoder at EOS to apply the causal right crop.
    pub fn frame(&mut self, codes: [usize; 10]) -> [i16; HOP] {
        let mut x = vec![decode(codes)];
        for (stage, stride) in self.stages.iter_mut().zip(STRIDES) {
            let mut y = vec![[0.; 8]; x.len() * stride];
            for (input, out) in x.into_iter().zip(y.chunks_exact_mut(stride)) {
                stage.expand(input, out);
            }
            x = y;
        }
        from_fn(|i| (x[i][0].tanh() * 32767.) as i16)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_matches_contiguous() {
        for stride in STRIDES {
            let mut split = Stage::default();
            let mut expected = vec![[0.; 8]; stride * 3];
            let inputs = [[1.; 8], [0.; 8], [-0.5; 8]];
            // Offline reference with direct indexing, no ring or carry.
            let mut history = vec![0.; 9 + expected.len()];
            for (i, row) in expected.iter_mut().enumerate() {
                let n = i / stride;
                let j = i % stride;
                let w = (j + 1) as f32 / stride as f32;
                let prev = if n == 0 { 0. } else { inputs[n - 1][0] };
                row.fill(inputs[n][0] * w + prev * (1. - w));
                history[9 + i] = row[0];
                let h = row[0] + 0.1 * (history[i + 8] + history[i + 6] + history[i]);
                row[0] = h + h.sin().powi(2);
            }
            let mut frame = vec![[0.; 8]; stride];
            for (i, v) in inputs.into_iter().enumerate() {
                split.expand(v, &mut frame);
                assert_eq!(frame, expected[i * stride..(i + 1) * stride]);
            }
        }
    }
    #[test]
    fn rvq_and_causal_tail() {
        let mut impulse = [0; HOP];
        impulse[0] = i16::MAX;
        let codes = encode(&impulse);
        assert!(codes[0] < 4096 && codes[1..].iter().all(|&id| id < 1024));
        let mut d = Decoder::default();
        let first = d.frame(codes);
        let second = d.frame(codes);
        assert_ne!(first, second);
        assert_eq!(first, Decoder::default().frame(codes));
        let mut high = [4095; 10];
        let a = decode(high);
        high[1..].fill(1023);
        assert_eq!(a, decode(high));
    }
}
