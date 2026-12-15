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
