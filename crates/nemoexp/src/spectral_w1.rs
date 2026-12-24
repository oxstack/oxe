//! Optional CPU MXFP4 decode. W_down maps 3072 channels to 768 latent
//! channels, so use its *left* singular vectors. No activation calibration.
use crate::{
    mxfp4,
    weights::{MatrixPolicy, Plan},
    Shape,
};
use half::f16;
use std::{collections::HashMap, sync::OnceLock};

pub(crate) const K: usize = 768;
pub(crate) const D: usize = 3072;
pub(crate) const STRIDE: usize = K / 32 * 17;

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
pub(crate) fn f16_ceil(v: f32) -> f16 {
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
pub(crate) fn add(dst: &mut [f32], src: &[f32], factor: f32) {
    for (v, w) in dst.iter_mut().zip(src) {
        *v += factor * w;
    }
}
pub(crate) fn random(seed: &mut u64) -> f32 {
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
pub(crate) struct Basis {
    pub(crate) v: Vec<Vec<f32>>,
    pub(crate) captured: f32,
}
impl Basis {
    pub(crate) fn build(w: &[f32], rank: usize) -> Option<Self> {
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
    pub(crate) fn project(&self, x: &[f32]) -> Projection {
        let mut z = [0.; 16];
        let mut rem = [0.; K];
        rem.copy_from_slice(x);
        for (a, v) in z.iter_mut().zip(&self.v) {
            *a = dot(x, v);
            add(&mut rem, v, -*a);
        }
        // Scale before squaring even when the entire residual is subnormal.
        // Accumulate in f64 so one upward f32 step covers the reduction.
        let max_abs = rem.iter().fold(0f32, |a, x| a.max(x.abs()));
        let perp = if max_abs > 0. {
            let m = f64::from(max_abs);
            let inv = m.recip();
            let mut sums = [0.; 8];
            for chunk in rem.as_chunks::<8>().0 {
                for i in 0..8 {
                    let x = f64::from(chunk[i]) * inv;
                    sums[i] += x * x;
                }
            }
            ((m * sums.iter().sum::<f64>().sqrt()) as f32).next_up()
        } else if rem.iter().all(|&v| v == 0.) {
            0.
        } else {
            f32::NAN
        };
        Projection { z, perp }
    }
}
pub(crate) struct Projection {
    pub(crate) z: [f32; 16],
    pub(crate) perp: f32,
}

#[repr(C)]
// Keep the largest-variance coefficient in FP32. Remaining projections
// share a symmetric signed four-bit scale. Quantization makes the skip
// approximate even at c=1. Only an all-zero W1 row gets a dead sentinel.
pub(crate) struct Row<const B: usize> {
    pub(crate) p0: f32,
    pub(crate) alpha: f16,
    pub(crate) scale: f16,
    pub(crate) codes: [u8; B],
}
impl<const B: usize> Row<B> {
    pub(crate) fn pack(basis: &Basis, bytes: &[u8]) -> Self {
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
        let scale = if p.z[..2 * B].iter().all(|v| v.is_finite()) {
            f16_ceil((peak / 7.).next_up().max(f16::MIN_POSITIVE.to_f32()))
        } else {
            f16::INFINITY
        };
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
        if !Self::valid(p, c, tau) {
            return false;
        }
        if self.alpha == f16::NEG_ONE {
            return true;
        }
        self.valid_halves() && self.upper(p, c) <= tau
    }
    pub(crate) fn valid_halves(&self) -> bool {
        let valid_half = |v: f16| v.is_normal() && v.is_sign_positive();
        (self.alpha.to_bits() == 0 || valid_half(self.alpha)) && valid_half(self.scale)
    }
    pub(crate) fn valid(p: &Projection, c: f32, tau: f32) -> bool {
        tau.is_finite()
            && c.is_finite()
            && !c.is_sign_negative()
            && p.perp.is_finite()
            && !p.perp.is_sign_negative()
            // Leave headroom for 16 signed nibble products before scaling.
            // A negative overflow here could otherwise pass the threshold.
            && p.z[..2 * B].iter().all(|v| v.abs() <= f32::MAX / 256.)
    }
    pub(crate) fn radius(p: &Projection, c: f32) -> f32 {
        // Round before multiplying by alpha, including underflow to zero.
        (c * p.perp).next_up()
    }
    #[inline]
    fn upper(&self, p: &Projection, c: f32) -> f32 {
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
        let head = self.p0 * p.z[0];
        let quant = 0.5 * scale * abs_z;
        let residual = Self::radius(p, c) * self.alpha.to_f32();
        // Bound roundoff before cancellation. The packed tail has |q| <= 7,
        // so 16 * quant covers its absolute products plus quant itself.
        // At most 15 additions in abs_z and 8 pairs in sum, with room for
        // the products and final additions (16 EPSILON = 32 unit roundoffs).
        // This protects the sketch arithmetic, not basis approximation.
        let magnitude = head.abs() + 16. * quant + residual;
        let margin = magnitude * (16. * f32::EPSILON) + f32::MIN_POSITIVE;
        head + scale * sum + quant + residual + margin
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
// One byte per index, relative to a worker tile, including row 255.
const TILE: usize = 256;

fn screen<const B: usize>(
    rows: &[Row<B>],
    p: &Projection,
    c: f32,
    tau: f32,
    indices: &mut [u8; TILE],
) -> usize {
    const { assert!(B == 4 || B == 8) };
    assert!(rows.len() <= TILE);
    if !Row::<B>::valid(p, c, tau) {
        for (i, index) in indices[..rows.len()].iter_mut().enumerate() {
            *index = i as u8;
        }
        return rows.len();
    }
    #[cfg(nemo_block_asm)]
    let (full, mut n) = {
        const {
            assert!(size_of::<Row<B>>() == 8 + B);
            assert!(std::mem::offset_of!(Row<B>, alpha) == 4);
            assert!(std::mem::offset_of!(Row<B>, scale) == 6);
            assert!(std::mem::offset_of!(Row<B>, codes) == 8);
        }
        unsafe extern "C" {
            fn nemo_spectral_screen8(
                rows: *const u8,
                groups: usize,
                z: *const f32,
                indices: *mut u8,
                radius: f32,
                tau: f32,
                abs_z: f32,
            ) -> usize;
            fn nemo_spectral_screen16(
                rows: *const u8,
                groups: usize,
                z: *const f32,
                indices: *mut u8,
                radius: f32,
                tau: f32,
                abs_z: f32,
            ) -> usize;
        }
        let full = rows.len() / 4 * 4;
        let n = if full == 0 {
            0
        } else {
            let z = &p.z[..2 * B];
            let abs_z = z[1..].iter().map(|v| v.abs()).sum();
            let kernel = if B == 4 {
                nemo_spectral_screen8
            } else {
                nemo_spectral_screen16
            };
            // SAFETY: only complete groups, repr(C) offsets checked above.
            // The kernel reads 2*B floats and writes at most four bytes
            // per group, including any padding after the last live index.
            unsafe {
                kernel(
                    rows.as_ptr().cast(),
                    full / 4,
                    z.as_ptr(),
                    indices.as_mut_ptr(),
                    Row::<B>::radius(p, c),
                    tau,
                    abs_z,
                )
            }
        };
        assert!(n <= full);
        (full, n)
    };
    #[cfg(not(nemo_block_asm))]
    let (full, mut n) = (0, 0);
    for (i, row) in rows.iter().enumerate().skip(full) {
        if !row.skip(p, c, tau) {
            indices[n] = i as u8;
            n += 1;
        }
    }
    n
}

fn apply<const B: usize>(
    rows: &[Row<B>],
    p: &Projection,
    c: f32,
    w: &[u8],
    x: &mxfp4::Input<'_>,
    out: &mut [f32],
) -> usize {
    let (weights, tail) = w.as_chunks::<STRIDE>();
    assert!(tail.is_empty() && rows.len() == weights.len() && rows.len() == out.len());
    let mut indices = [0; TILE];
    let mut skipped = 0;
    for ((tile, weights), dst) in rows
        .chunks(TILE)
        .zip(weights.chunks(TILE))
        .zip(out.chunks_mut(TILE))
    {
        let n = screen(tile, p, c, 0., &mut indices);
        skipped += tile.len() - n;
        dst.fill(0.);
        for group in indices[..n].chunks(4) {
            let ptrs =
                std::array::from_fn(|i| &weights[usize::from(group[i.min(group.len() - 1)])]);
            let sums = mxfp4::up_rows_4ptr(ptrs, x);
            for (&i, v) in group.iter().zip(sums) {
                dst[usize::from(i)] = v;
            }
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
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            any(target_os = "linux", target_os = "macos"),
            not(nemo_block_asm)
        ))]
        assert_eq!(
            option_env!("OXE_ASM_KERNELS"),
            Some("off"),
            "spectral W1 requires native assembly unless explicitly disabled"
        );
        #[cfg(nemo_block_asm)]
        if plan.dense != crate::weights::DenseQuantMode::Bf16
            && !std::arch::is_aarch64_feature_detected!("dotprod")
        {
            eprintln!("Nano spectral W1 disabled: Q8 requires ARM dotprod");
            return state;
        }
        state.hidden = s.hidden;
        state.experts = s.experts;
        state.row_bytes = if rank == 8 {
            size_of::<Row<4>>()
        } else {
            size_of::<Row<8>>()
        };
        let mut peak = 0f32;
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
            if let Some(basis) = Basis::build(&w, rank) {
                peak = peak.max(basis.captured);
                if basis.captured >= 0.58 {
                    state.bases.insert(b, basis);
                }
            }
        }
        eprintln!(
            "Nano spectral W1 rank={rank} peak_capture={peak:.5} eligible_layers={} native_asm={}",
            state.bases.len(),
            cfg!(nemo_block_asm)
        );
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
    pub fn run(&self, offset: usize, w: &[u8], x: &mxfp4::Input<'_>, out: &mut [f32]) -> usize {
        let range = offset..offset + out.len();
        match self.rows {
            Sketch::Eight(rows) => apply(&rows[range], self.p, 1., w, x, out),
            Sketch::Sixteen(rows) => apply(&rows[range], self.p, 1., w, x, out),
        }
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
            assert_eq!(apply(&rows, &p, f32::INFINITY, w, &input, &mut y), 0);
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
            assert_eq!(kl, 0.);
            max_kl = max_kl.max(kl);
            for (&a, &b) in ref_y.iter().zip(&y) {
                max_error = max_error.max((a - b).abs());
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        let rate = skipped as f32 / 65536.;
        println!(
            "rank={} captured={:.5} skip={rate:.5} max_error={max_error} activation_KL={max_kl:e}",
            2 * B,
            basis.captured
        );
        assert!(rate >= 0.4);
        assert_eq!(max_error, 0.);
        let input = mxfp4::Input::new(&x, false);
        #[cfg(target_arch = "aarch64")]
        let test_compact = std::arch::is_aarch64_feature_detected!("dotprod");
        #[cfg(not(target_arch = "aarch64"))]
        let test_compact = true;
        if test_compact {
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
            let quantized: Vec<_> = compact
                .blocks
                .iter()
                .flat_map(|b| b.values.map(|q| f32::from(q) * b.scale))
                .collect();
            let p = basis.project(&quantized);
            assert!(apply(&rows, &p, 1., w, &compact, &mut y) > 0);
            assert!(ref_y
                .iter()
                .zip(&y)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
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
    fn compare_screen<const B: usize>() {
        let mut seed = 917;
        let mut rows: Vec<Row<B>> = (0..TILE)
            .map(|i| Row {
                p0: random(&mut seed) * 10.,
                alpha: if i % 19 == 0 {
                    f16::NEG_ONE
                } else {
                    f16_ceil(random(&mut seed).abs())
                },
                scale: f16_ceil(random(&mut seed).abs() * 0.125),
                codes: std::array::from_fn(|_| (random(&mut seed) * 128.) as i8 as u8),
            })
            .collect();
        rows[2].scale = f16::INFINITY;
        rows[3].alpha = f16::INFINITY;
        let check = |rows: &[Row<B>], p: &Projection, c: f32, tau: f32| {
            let mut indices = [0; TILE];
            let n = screen(rows, p, c, tau, &mut indices);
            let want: Vec<_> = rows
                .iter()
                .enumerate()
                .filter_map(|(i, r)| (!r.skip(p, c, tau)).then_some(i as u8))
                .collect();
            assert_eq!(&indices[..n], want, "B={B} c={c} tau={tau}");
            n
        };
        for n in 0..=TILE {
            let p = Projection {
                z: std::array::from_fn(|_| random(&mut seed)),
                perp: random(&mut seed).abs(),
            };
            check(&rows[..n], &p, 1., 0.);
            check(&rows, &p, 0.75, random(&mut seed));
            // Compare both sides of a computed FP32 boundary. A contracted
            // multiply or a different reduction tree can flip just one lane.
            let tau = rows[n % TILE].upper(&p, 0.75);
            if tau.is_finite() {
                check(&rows, &p, 0.75, tau);
                check(&rows, &p, 0.75, tau.next_down());
            }
        }
        let mut p = Projection {
            z: [1.; 16],
            perp: 0.,
        };
        for v in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -1., -0.] {
            assert_eq!(check(&rows, &p, v, 0.), TILE);
            if !v.is_finite() {
                p.z[2 * B - 1] = v;
                assert_eq!(check(&rows, &p, 1., 0.), TILE);
                p.z[2 * B - 1] = 1.;
            }
            p.perp = v;
            assert_eq!(check(&rows, &p, 1., 0.), TILE);
            p.perp = 0.;
        }
        assert_eq!(check(&rows, &p, 1., f32::NAN), TILE);
        p.z[1] = f32::MAX;
        assert_eq!(check(&rows, &p, 1., 0.), TILE);
        p.z[1..].fill(0.);
        for bad in [f16::from_bits(1), f16::NAN, f16::NEG_ZERO] {
            for (i, r) in rows.iter_mut().enumerate() {
                r.p0 = -1.;
                r.alpha = if i % 2 == 0 { bad } else { f16::ONE };
                r.scale = if i % 2 == 0 { f16::ONE } else { bad };
                r.codes.fill(0);
            }
            assert_eq!(check(&rows, &p, 1., 0.), TILE);
        }
        // The exact quantization allowance exceeds 1 by 2^-26, lost in
        // the FP32 reduction. Without the margin the row skips at tau=0.
        p.z[1] = 2.;
        p.z[2] = 2f32.powi(-25);
        let exact = -1. + 0.5 * (2. + f64::from(p.z[2]));
        assert!(exact > 0.);
        for r in &mut rows {
            r.alpha = f16::ZERO;
            r.scale = f16::ONE;
            assert!(f64::from(r.upper(&p, 1.)) >= exact);
        }
        assert_eq!(check(&rows, &p, 1., 0.), TILE);
        p.z[1..].fill(0.);
        rows[0].p0 = 1.;
        let boundary = rows[0].upper(&p, 1.);
        // Every compaction mask, including equality on the threshold.
        for mask in 0..16 {
            for (i, r) in rows.iter_mut().enumerate() {
                r.p0 = if mask & (1 << (i % 4)) == 0 {
                    1.
                } else {
                    1f32.next_up()
                };
                r.alpha = f16::ZERO;
                r.scale = f16::ONE;
            }
            assert_eq!(
                check(&rows, &p, 1., boundary),
                (mask as u32).count_ones() as usize * TILE / 4
            );
        }
    }
    #[test]
    fn scalar_screen_parity() {
        compare_screen::<4>();
        compare_screen::<8>();
    }

    #[test]
    fn projection_extremes() {
        let mut basis = Basis {
            v: vec![vec![0.; K]; 8],
            captured: 0.,
        };
        let mut x = [0.; K];
        x[0] = f32::from_bits(1);
        assert!(basis.project(&x).perp > x[0]);
        for i in [0, 7] {
            basis.v[i][0] = f32::NAN;
            let row = Row::<4>::pack(&basis, &[0x11; STRIDE]);
            assert_eq!(row.scale, f16::INFINITY);
            basis.v[i][0] = 0.;
        }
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
