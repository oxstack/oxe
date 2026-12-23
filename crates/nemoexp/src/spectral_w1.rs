//! Optional CPU MXFP4 decode. W_down maps 3072 channels to 768 latent
//! channels, so use its *left* singular vectors. No activation calibration.
use crate::{
    mxfp4,
    weights::{MatrixPolicy, Plan},
    Shape,
};
use half::f16;
use std::{collections::HashMap, sync::OnceLock};

const K: usize = 768;
const D: usize = 3072;
const STRIDE: usize = K / 32 * 17;

fn dot(x: &[f32], y: &[f32]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let mut sums = [0.; 8];
    let (xc, xr) = x.as_chunks::<8>();
    let (yc, yr) = y.as_chunks::<8>();
    for (a, b) in xc.iter().zip(yc) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    let mut tail = 0.;
    for (&a, &b) in xr.iter().zip(yr) {
        tail += a * b;
    }
    sums.iter().sum::<f32>() + tail
}
fn f16_ceil(v: f32) -> f16 {
    if v <= 0. {
        return f16::ZERO;
    }
    if !v.is_finite() || v > f16::MAX.to_f32() {
        return f16::INFINITY;
    }
    let h = f16::from_f32(v);
    if h.to_f32() < v {
        f16::from_bits(h.to_bits() + 1)
    } else {
        h
    }
}
fn add(dst: &mut [f32], src: &[f32], factor: f32) {
    for (v, w) in dst.iter_mut().zip(src) {
        *v += factor * w;
    }
}
fn random(seed: &mut u64) -> f32 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 32) as i32 as f32 / 2147483648.
}
fn orthogonalize(q: &mut [Vec<f32>]) -> Option<()> {
    for i in 0..q.len() {
        let (prev, tail) = q.split_at_mut(i);
        let v = &mut tail[0];
        let mut n = 0.;
        for attempt in 0..2 {
            if attempt == 1 {
                // An exactly low-rank block can exhaust its range before
                // the oversampling lanes. Complete the orthogonal frame.
                let mut seed = 31 + i as u64;
                for a in v.iter_mut() {
                    *a = random(&mut seed);
                }
            }
            let before = dot(v, v).sqrt();
            for _ in 0..2 {
                for u in prev.iter() {
                    let proj = dot(v, u);
                    add(v, u, -proj);
                }
            }
            n = dot(v, v).sqrt();
            if !n.is_finite() {
                return None;
            }
            if n > before * 1e-6 {
                break;
            }
        }
        if n == 0. {
            return None;
        }
        for a in v {
            *a /= n;
        }
    }
    Some(())
}
fn rotate(rows: &mut [Vec<f32>], i: usize, j: usize, c: f32, s: f32) {
    let (left, right) = rows.split_at_mut(j);
    for (a, b) in left[i].iter_mut().zip(&mut right[0]) {
        (*a, *b) = (c * *a - s * *b, s * *a + c * *b);
    }
}
struct Basis {
    v: Vec<Vec<f32>>,
    captured: f32,
}
impl Basis {
    fn build(w: &[f32], rank: usize) -> Option<Self> {
        if w.len() != K * D || !matches!(rank, 8 | 16) {
            return None;
        }
        let total = dot(w, w);
        if !total.is_finite() || total <= 0. {
            return None;
        }
        let mut seed = 17;
        let mut q: Vec<Vec<_>> = (0..rank + 4)
            .map(|_| (0..K).map(|_| random(&mut seed)).collect())
            .collect();
        let mut y = vec![vec![0.; D]; q.len()];
        for step in 0..=3 {
            orthogonalize(&mut q)?;
            for (u, r) in q.iter_mut().zip(&mut y) {
                r.fill(0.);
                for (&a, row) in u.iter().zip(w.as_chunks::<D>().0.iter()) {
                    add(r, row, a);
                }
                if step < 3 {
                    for (a, row) in u.iter_mut().zip(w.as_chunks::<D>().0.iter()) {
                        *a = dot(row, r);
                    }
                }
            }
        }
        // Rayleigh-Ritz: cyclic Jacobi rotations diagonalize Y Y^T and
        // simultaneously rotate the trial basis, without a full K x K Gram.
        for _ in 0..16 {
            let mut changed = false;
            for j in 1..q.len() {
                for i in 0..j {
                    let a = dot(&y[i], &y[i]);
                    let b = dot(&y[j], &y[j]);
                    let h = dot(&y[i], &y[j]);
                    if h.abs() <= 1e-6 * a.sqrt() * b.sqrt() {
                        continue;
                    }
                    let t = (b - a) / (2. * h);
                    let u = t.signum() / (t.abs() + t.hypot(1.));
                    let c = 1. / u.hypot(1.);
                    rotate(&mut y, i, j, c, c * u);
                    rotate(&mut q, i, j, c, c * u);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut pairs: Vec<_> = q
            .into_iter()
            .zip(y)
            .map(|(v, row)| (dot(&row, &row), v))
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        pairs.truncate(rank);
        let captured = pairs.iter().map(|p| p.0).sum::<f32>() / total;
        let mut v: Vec<_> = pairs.into_iter().map(|p| p.1).collect();
        orthogonalize(&mut v)?;
        Some(Self { v, captured })
    }
    fn project(&self, x: &[f32]) -> Projection {
        let mut z = [0.; 16];
        let mut rem = [0.; K];
        rem.copy_from_slice(x);
        for (a, v) in z.iter_mut().zip(&self.v) {
            *a = dot(x, v);
            add(&mut rem, v, -*a);
        }
        Projection {
            z,
            perp: dot(&rem, &rem).sqrt(),
        }
    }
}
pub(crate) struct Projection {
    z: [f32; 16],
    perp: f32,
}

#[repr(C)]
// Keep the largest-variance coefficient in FP32. Remaining projections
// share a symmetric signed four-bit scale. Quantization makes the skip
// approximate even at c=1. Only an all-zero W1 row gets a dead sentinel.
struct Row<const B: usize> {
    p0: f32,
    alpha: f16,
    scale: f16,
    codes: [u8; B],
}
impl<const B: usize> Row<B> {
    fn pack(basis: &Basis, bytes: &[u8]) -> Self {
        let mut w = [0.; K];
        for (block, dst) in bytes
            .as_chunks::<17>()
            .0
            .iter()
            .zip(w.as_chunks_mut::<32>().0)
        {
            for (i, v) in dst.iter_mut().enumerate() {
                *v = mxfp4::dequant(block[0], mxfp4::nibble(block, i));
            }
        }
        let dead = w.iter().all(|&a| a == 0.);
        let p = basis.project(&w);
        let peak = p.z[1..2 * B].iter().fold(0f32, |a, x| a.max(x.abs()));
        let scale = f16_ceil((peak / 7.).max(f16::MIN_POSITIVE.to_f32()));
        let mut codes = [0; B];
        for (i, &a) in p.z.iter().enumerate().take(2 * B).skip(1) {
            let q = (a / scale.to_f32()).round().clamp(-7., 7.) as i8;
            codes[i / 2] |= (q as u8 & 15) << (4 * (i % 2));
        }
        Self {
            p0: p.z[0],
            alpha: if dead {
                f16::from_f32(-1.)
            } else {
                f16_ceil(p.perp)
            },
            scale,
            codes,
        }
    }
    #[inline]
    fn skip(&self, p: &Projection, c: f32, tau: f32) -> bool {
        let a = self.alpha.to_f32();
        if a < 0. {
            return c.is_finite()
                && p.perp.is_finite()
                && p.z[..2 * B].iter().all(|v| v.is_finite());
        }
        let mut sum = 0.;
        let mut abs_z = 0.;
        for (i, &code) in self.codes.iter().enumerate() {
            sum += ((code << 4) as i8 >> 4) as f32 * p.z[i * 2]
                + (code as i8 >> 4) as f32 * p.z[i * 2 + 1];
            if i > 0 {
                abs_z += p.z[i * 2].abs();
            }
            abs_z += p.z[i * 2 + 1].abs();
        }
        let scale = self.scale.to_f32();
        self.p0 * p.z[0] + scale * sum + 0.5 * scale * abs_z + c * a * p.perp <= tau
    }
}
enum Sketch {
    Eight(Vec<Row<4>>),
    Sixteen(Vec<Row<8>>),
}
impl Sketch {
    fn build(b: &Basis, w: &[u8]) -> Self {
        let rows = w.as_chunks::<STRIDE>().0.iter();
        if b.v.len() == 8 {
            Self::Eight(rows.map(|r| Row::pack(b, r)).collect())
        } else {
            Self::Sixteen(rows.map(|r| Row::pack(b, r)).collect())
        }
    }
}
fn apply<const B: usize>(
    rows: &[Row<B>],
    p: &Projection,
    c: f32,
    w: &[u8],
    x: &mxfp4::Input<'_>,
    out: &mut [f32],
) -> usize {
    // The single-row tail aliases four cursors on ARM. Compact only
    // surviving rows into complete NEON groups to avoid repeated reads.
    let mut indices = [0; 4];
    let mut packed = [[0; STRIDE]; 4];
    let mut sums = [0.; 4];
    let mut n = 0;
    let mut skipped = 0;
    for (i, row) in rows.iter().enumerate() {
        if row.skip(p, c, 0.) {
            out[i] = 0.;
            skipped += 1;
            continue;
        }
        indices[n] = i;
        packed[n].copy_from_slice(&w[i * STRIDE..][..STRIDE]);
        n += 1;
        if n == 4 {
            mxfp4::up_rows(packed.as_flattened(), STRIDE, &[x], &mut [&mut sums]);
            for (idx, v) in indices.into_iter().zip(sums) {
                out[idx] = v;
            }
            n = 0;
        }
    }
    if n != 0 {
        mxfp4::up_rows(packed.as_flattened(), STRIDE, &[x], &mut [&mut sums]);
        for i in 0..n {
            out[indices[i]] = sums[i];
        }
    }
    skipped
}
#[derive(Default)]
pub(crate) struct Spectral {
    hidden: usize,
    experts: usize,
    row_bytes: usize,
    bases: HashMap<usize, Basis>,
    rows: HashMap<usize, OnceLock<Sketch>>,
}
impl Spectral {
    pub fn load(plan: Option<&Plan>, s: Shape) -> Self {
        let mut state = Self::default();
        if s.latent != K || s.d != D || s.experts == 0 || s.hidden == 0 {
            return state;
        }
        let rank = match std::env::var("OXE_NEMO_SPECTRAL_W1").as_deref() {
            Ok("8") => 8,
            Ok("1" | "16") => 16,
            _ => return state,
        };
        let Some(plan) = plan else { return state };
        state.hidden = s.hidden;
        state.experts = s.experts;
        state.row_bytes = if rank == 8 {
            size_of::<Row<4>>()
        } else {
            size_of::<Row<8>>()
        };
        for (b, (_, layer)) in plan.blocks.iter().enumerate().take(37).skip(4) {
            let Some(m) = layer.m.get("ffn_latent_down") else {
                continue;
            };
            if (m.rows, m.cols) != (K, D) {
                continue;
            }
            let mut w = vec![0.; K * D];
            match m.policy {
                MatrixPolicy::Native if !m.data.is_empty() => {
                    for (i, r) in w.as_chunks_mut::<D>().0.iter_mut().enumerate() {
                        m.row(i, r);
                    }
                }
                MatrixPolicy::PeakQ8 if m.packed.codes.len() == K * D / 32 => {
                    for (i, dst) in w.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                        let (codes, peak) = m.packed.block(i / (D / 32), D / 32, i % (D / 32));
                        let scale = f32::from_bits(u32::from(peak) << 16) / 127.;
                        for (a, v) in dst.iter_mut().zip(codes) {
                            *a = v as f32 * scale;
                        }
                    }
                }
                _ => continue,
            }
            if let Some(basis) = Basis::build(&w, rank).filter(|v| v.captured >= 0.58) {
                state.bases.insert(b, basis);
            }
        }
        state
    }
    pub fn charge(&self) -> usize {
        if self.bases.is_empty() {
            0
        } else {
            self.hidden * self.row_bytes + 256
        }
    }
    pub fn remove(&mut self, k: usize) {
        self.rows.remove(&k);
    }
    pub fn admit(&mut self, k: usize) {
        if self.experts > 0 && self.bases.contains_key(&(k / self.experts)) {
            self.rows.insert(k, OnceLock::new());
        }
    }
    pub fn project(&self, b: usize, x: &mxfp4::Input<'_>) -> Option<Projection> {
        let basis = self.bases.get(&b)?;
        let p = if x.blocks.is_empty() {
            basis.project(x.x)
        } else {
            let mut v = [0.; K];
            for (dst, block) in v.as_chunks_mut::<32>().0.iter_mut().zip(&x.blocks) {
                for (a, q) in dst.iter_mut().zip(block.values) {
                    *a = q as f32 * block.scale;
                }
            }
            basis.project(&v)
        };
        Some(p)
    }
    pub fn prepare<'a>(
        &'a self,
        b: usize,
        id: usize,
        w: &[u8],
        p: &'a Projection,
    ) -> Option<Prepared<'a>> {
        let basis = self.bases.get(&b)?;
        let rows = self
            .rows
            .get(&(b * self.experts + id))?
            .get_or_init(|| Sketch::build(basis, w));
        Some(Prepared { rows, p })
    }
}
pub(crate) struct Prepared<'a> {
    rows: &'a Sketch,
    p: &'a Projection,
}
impl Prepared<'_> {
    pub fn run(&self, offset: usize, w: &[u8], x: &mxfp4::Input<'_>, out: &mut [f32]) {
        let range = offset..offset + out.len();
        match self.rows {
            Sketch::Eight(rows) => apply(&rows[range], self.p, 1., w, x, out),
            Sketch::Sixteen(rows) => apply(&rows[range], self.p, 1., w, x, out),
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{hint::black_box, time::Instant};
    fn sign(i: usize, j: usize) -> f32 {
        if (i & j).count_ones().is_multiple_of(2) {
            1.
        } else {
            -1.
        }
    }
    fn fixture() -> (Vec<f32>, Vec<u8>) {
        let mut seed = 48;
        // Dense orthogonal sign patterns with decreasing energy and full-rank noise.
        let mut down = vec![0.; K * D];
        for (i, row) in down.as_chunks_mut::<D>().0.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                let axis = j % 16 + 1;
                *v = sign(i, axis) * (18 - axis) as f32 + random(&mut seed) * 0.15;
            }
        }
        let mut w = vec![0; 4096 * STRIDE];
        for row in w.as_chunks_mut::<STRIDE>().0.iter_mut() {
            let a = random(&mut seed).signum();
            let b = random(&mut seed).signum();
            let axis = (random(&mut seed).abs() * 6.) as usize + 2;
            for (j, block) in row.as_chunks_mut::<17>().0.iter_mut().enumerate() {
                block[0] = 121;
                for i in 0..32 {
                    let k = j * 32 + i;
                    let z = 2. * a * sign(k, 1) + b * sign(k, axis) + random(&mut seed) * 0.62;
                    let q = z.abs().round() as u8 + if z < 0. { 8 } else { 0 };
                    block[1 + i % 16] |= q << (i / 16 * 4);
                }
            }
        }
        (down, w)
    }
    fn measure<const B: usize>(basis: &Basis, w: &[u8]) {
        let mut seed = 555;
        let mut x = vec![0.; K];
        let rows: Vec<Row<B>> = w
            .as_chunks::<STRIDE>()
            .0
            .iter()
            .map(|r| Row::pack(basis, r))
            .collect();
        assert!(Row::<B>::pack(basis, &[0; STRIDE]).alpha.to_f32() < 0.);
        let mut y = vec![0.; 4096];
        let mut ref_y = y.clone();
        let mut skipped = 0;
        let mut max_error = 0f32;
        let mut max_kl = 0f64;
        for _ in 0..16 {
            for a in &mut x {
                *a = random(&mut seed) * 0.003;
            }
            for (i, v) in basis.v.iter().enumerate() {
                add(&mut x, v, random(&mut seed) * if i == 0 { 1. } else { 0.4 });
            }
            let input = mxfp4::Input::new(&x, false);
            let p = basis.project(&x);
            mxfp4::up_rows(w, STRIDE, &[&input], &mut [&mut ref_y]);
            apply(&rows, &p, f32::INFINITY, w, &input, &mut y);
            assert!(ref_y
                .iter()
                .zip(&y)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            skipped += apply(&rows, &p, 1., w, &input, &mut y);
            // Synthetic activation softmax only. Model logits require an
            // end-to-end checkpoint evaluation.
            let mass = |v: &[f32]| v.iter().map(|&a| f64::from(a).exp()).sum::<f64>();
            let z = mass(&ref_y);
            let kl = ref_y
                .iter()
                .zip(&y)
                .map(|(&a, &b)| f64::from(a).exp() * (f64::from(a) - f64::from(b)))
                .sum::<f64>()
                / z
                + (mass(&y) / z).ln();
            assert!(kl.is_finite() && kl.abs() < 1e-8);
            max_kl = max_kl.max(kl);
            for (&a, &b) in ref_y.iter().zip(&y) {
                max_error = max_error.max((a - b).abs());
                assert!(a < 0.01 || b > 0.);
            }
        }
        let rate = skipped as f32 / 65536.;
        println!(
            "rank={} captured={:.5} skip={rate:.5} max_error={max_error} activation_KL={max_kl:e}",
            2 * B,
            basis.captured
        );
        assert!(rate >= 0.4 && max_error < 1e-4);
        let input = mxfp4::Input::new(&x, false);
        let compact = mxfp4::Input::new(&x, true);
        mxfp4::up_rows(w, STRIDE, &[&compact], &mut [&mut ref_y]);
        apply(
            &rows,
            &basis.project(&x),
            f32::INFINITY,
            w,
            &compact,
            &mut y,
        );
        assert!(ref_y
            .iter()
            .zip(&y)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let mut times = [Vec::new(), Vec::new()];
        for iter in 0..21 {
            for j in 0..2 {
                let mode = (iter + j) % 2;
                let t = Instant::now();
                for _ in 0..8 {
                    if mode == 0 {
                        mxfp4::up_rows(black_box(w), STRIDE, &[&input], &mut [&mut y]);
                    } else {
                        apply(&rows, &basis.project(black_box(&x)), 1., w, &input, &mut y);
                    }
                    black_box(&y);
                }
                times[mode].push(t.elapsed().as_nanos() / 8);
            }
        }
        let [a, b] = times.map(|mut t| {
            t.sort_unstable();
            t[10]
        });
        println!(
            "rank={} dense_ns={a} spectral_ns={b} speedup={:.3}",
            2 * B,
            a as f64 / b as f64
        );
    }
    #[test]
    fn variance_gate_and_rank_deficiency() {
        let mut w = vec![0.; K * D];
        assert!(Basis::build(&w, 8).is_none());
        w[0] = 1.;
        let rank_one = Basis::build(&w, 8).unwrap();
        assert!((rank_one.captured - 1.).abs() < 1e-5);
        for i in 1..K {
            w[i * D + i] = 1.;
        }
        assert!(Basis::build(&w, 16).unwrap().captured < 0.58);
    }
    #[test]
    fn spectral_tiles() {
        assert_eq!(size_of::<Row<4>>(), 12);
        assert_eq!(size_of::<Row<8>>(), 16);
        let (w, up) = fixture();
        for r in [8, 16] {
            let basis = Basis::build(&w, r).unwrap();
            assert!(basis.captured >= 0.58);
            for (i, v) in basis.v.iter().enumerate() {
                for (j, u) in basis.v.iter().enumerate() {
                    assert!((dot(v, u) - f32::from(i == j)).abs() < 1e-5);
                }
            }
            if r == 8 {
                measure::<4>(&basis, &up);
            } else {
                measure::<8>(&basis, &up);
            }
        }
    }
    #[test]
    fn f16_ceil_and_nonfinite_parity() {
        assert_eq!(f16_ceil(0.), f16::ZERO);
        for &v in &[1e-10_f32, 1e-6, 1e-4, 0.333_333_34, 1.0001, 65503.9] {
            let h = f16_ceil(v);
            assert!(h.to_f32() >= v, "f16_ceil({v})={} < {v}", h.to_f32());
        }
        assert!(f16_ceil(1e6).is_infinite());
        assert!(f16_ceil(f32::NAN).is_infinite());
        let (w, _) = fixture();
        let basis = Basis::build(&w, 8).unwrap();
        let zero_row = vec![0u8; STRIDE];
        let dead = Row::<4>::pack(&basis, &zero_row);
        let finite_p = basis.project(&[0.5; K]);
        assert!(dead.skip(&finite_p, 1., 0.));
        assert!(!dead.skip(&finite_p, f32::INFINITY, 0.));
        let mut nan_p = finite_p;
        nan_p.z[0] = f32::NAN;
        assert!(!dead.skip(&nan_p, 1., 0.));
    }
}
