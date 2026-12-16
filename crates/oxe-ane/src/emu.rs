//! Portable reference semantics. FP32 in increasing K order, one ties-even
//! conversion to binary16, canonical NaN. Device accumulation is unqualified.
use super::*;

pub struct Emu;
impl AneBackend for Emu {
    fn gemm(&mut self, p: &Program, x: &[f16], y: &mut [f16]) -> io::Result<()> {
        p.check(x, y)?;
        let d = p.width;
        let mut sums = vec![0f32; p.n];
        for (row, out) in x.chunks_exact(p.k).zip(y.chunks_exact_mut(p.n)) {
            sums.fill(0.);
            for (r, a) in row.iter().enumerate() {
                let a = a.to_f32();
                for (group, acc) in sums.chunks_mut(16).enumerate() {
                    let at = index(p.panel(), d, r, group * 16);
                    for (sum, w) in acc.iter_mut().zip(&p.weights[at..]) {
                        *sum += a * w.to_f32();
                    }
                }
            }
            for (v, &sum) in out.iter_mut().zip(&sums) {
                *v = if sum.is_nan() {
                    f16::from_bits(0x7e00)
                } else {
                    f16::from_f32(sum)
                };
            }
        }
        Ok(())
    }
}
impl Emu {
    /// Signed INT8 reference with exact i32 sums. M and N derive from lengths.
    pub fn int8(&mut self, k: usize, x: &[i8], b: &[i8], y: &mut [i32]) -> io::Result<()> {
        if !(1..=131071).contains(&k)
            || x.is_empty()
            || b.is_empty()
            || !x.len().is_multiple_of(k)
            || !b.len().is_multiple_of(k)
            || (x.len() / k).checked_mul(b.len() / k) != Some(y.len())
        {
            return Err(invalid());
        }
        let n = b.len() / k;
        for (row, out) in x.chunks_exact(k).zip(y.chunks_exact_mut(n)) {
            out.fill(0);
            for (&a, w) in row.iter().zip(b.chunks_exact(n)) {
                for (v, &z) in out.iter_mut().zip(w) {
                    *v += i32::from(a) * i32::from(z)
                }
            }
        }
        Ok(())
    }
}

impl Emu {
    /// Mathematical SiLU reference, with FP16 materialization between tasks.
    pub fn graph(&mut self, g: &graph::Graph, x: &[f16], y: &mut [f16]) -> io::Result<()> {
        use graph::Op;
        let p = &g.program;
        if x.len() != 8 * p.k || y.len() != 8 * p.n {
            return Err(invalid());
        }
        let mut values = Vec::<Vec<f16>>::new();
        for node in &g.nodes {
            let n = node.channels;
            let result = match node.op {
                Op::Stage => x.to_vec(),
                Op::Mul(a, b) => values[a]
                    .iter()
                    .zip(&values[b])
                    .map(|(a, b)| f16::from_f32(a.to_f32() * b.to_f32()))
                    .collect(),
                Op::Dot {
                    input,
                    silu,
                    offset,
                } => {
                    let k = g.nodes[input].channels;
                    let mut weights = Vec::with_capacity(k * n);
                    let skip = if silu { 64 } else { 0 };
                    let lane = k * n / 16 + skip;
                    for bytes in p.weights[offset / 2..].chunks_exact(lane).take(16) {
                        weights.extend_from_slice(&bytes[skip..]);
                    }
                    let mut out = vec![f16::ZERO; 8 * n];
                    for (src, dst) in values[input].chunks_exact(k).zip(out.chunks_exact_mut(n)) {
                        let mut sums = vec![0f32; n];
                        for (r, a) in src.iter().enumerate() {
                            for (c, s) in sums.iter_mut().enumerate() {
                                *s += a.to_f32() * weights[index(n, k, r, c)].to_f32();
                            }
                        }
                        for (v, s) in dst.iter_mut().zip(sums) {
                            *v = f16::from_f32(if silu { s / (1. + (-s).exp()) } else { s });
                        }
                    }
                    out
                }
            };
            values.push(result);
        }
        y.copy_from_slice(values.last().unwrap());
        Ok(())
    }
}
