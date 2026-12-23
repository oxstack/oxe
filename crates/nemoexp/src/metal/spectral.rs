//! Optional Metal MXFP4 decode. W_down maps 3072 channels to 768 latent
//! channels, so use its *left* singular vectors. No activation calibration.
use super::{Expert, Image, Mapping, Registration};
use crate::{
    mxfp4,
    weights::{MatrixPolicy, Plan},
    Shape,
};
use half::f16;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
};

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
            abs_z: z[1..].iter().map(|a| a.abs()).sum(),
            c: 1.,
            trace: 0,
            perp: dot(&rem, &rem).sqrt(),
        }
    }
}
#[repr(C)]
struct Projection {
    z: [f32; 16],
    perp: f32,
    abs_z: f32,
    c: f32,
    trace: u32,
}

#[repr(C)]
// Keep the largest-variance coefficient in FP32. Remaining projections
// share a symmetric signed four-bit scale. The shader adds the half-step
// rounding allowance for every quantized coefficient. Only an all-zero W1 row gets a dead sentinel.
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
}

// Reserve space for up to 1024 resident sketches, the 33 bases and
// transient FP32 matrix and subspace workspace before sizing the arena.
const LIMIT: usize = 1024;
pub(crate) fn reserve() -> u64 {
    if rank().is_some() {
        80 << 20
    } else {
        0
    }
}
pub(super) fn rank() -> Option<usize> {
    match std::env::var("OXE_NEMO_METAL_SPECTRAL_W1").as_deref() {
        Ok("8") => Some(8),
        Ok("16") => Some(16),
        _ => None,
    }
}

struct Sketch {
    mapping: std::sync::OnceLock<Mapping>,
    bytes: memmap2::MmapMut,
}
impl Sketch {
    fn pack<const B: usize>(basis: &Basis, data: &[u8]) -> Option<Self> {
        let stride = 8 + B;
        let mut bytes = memmap2::MmapMut::map_anon(4096 * stride).ok()?;
        for (dst, src) in bytes
            .chunks_exact_mut(stride)
            .zip(data.get(..4096 * STRIDE)?.as_chunks::<STRIDE>().0)
        {
            let r = Row::<B>::pack(basis, src);
            if !r.p0.is_finite() || !r.alpha.is_finite() || !r.scale.is_finite() {
                return None;
            }
            dst[..4].copy_from_slice(&r.p0.to_ne_bytes());
            dst[4..6].copy_from_slice(&r.alpha.to_bits().to_ne_bytes());
            dst[6..8].copy_from_slice(&r.scale.to_bits().to_ne_bytes());
            dst[8..].copy_from_slice(&r.codes);
        }
        Some(Self {
            mapping: Default::default(),
            bytes,
        })
    }
}

#[derive(Default)]
pub(crate) struct Spectral {
    bases: HashMap<usize, Basis>,
    // Keys name immutable model experts, never reusable physical slots.
    rows: Mutex<HashMap<(usize, usize), Arc<Sketch>>>,
}
impl Spectral {
    pub(crate) fn load(plan: Option<&Plan>, s: Shape) -> Self {
        let mut state = Self::default();
        if (s.latent, s.d, s.hidden) != (K, D, 4096) {
            return state;
        }
        let (Some(plan), Some(rank)) = (plan, rank()) else {
            return state;
        };
        if !super::enabled() {
            return state;
        }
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

    pub(crate) fn prepare(
        &self,
        b: usize,
        ids: &[usize],
        experts: &[Expert<'_>],
        x: &[f32],
    ) -> Option<Screen> {
        let basis = self.bases.get(&b)?;
        if x.len() != K
            || !x.iter().all(|v| v.is_finite())
            || ids.len() != experts.len()
            || !experts.iter().all(|e| matches!(e, Expert::Resident(..)))
        {
            return None;
        }
        let projection = basis.project(x);
        if !projection.abs_z.is_finite()
            || !projection.z[0].is_finite()
            || !projection.perp.is_finite()
        {
            return None;
        }
        let mut rows = self.rows.lock().ok()?;
        let mut sketches = Vec::with_capacity(ids.len());
        for (&id, expert) in ids.iter().zip(experts) {
            let Expert::Resident(data, _) = expert else {
                return None;
            };
            if let Some(row) = rows.get(&(b, id)) {
                sketches.push(row.clone());
                continue;
            }
            if rows.len() >= LIMIT {
                return None;
            }
            let sketch = Arc::new(if basis.v.len() == 8 {
                Sketch::pack::<4>(basis, data)?
            } else {
                Sketch::pack::<8>(basis, data)?
            });
            rows.insert((b, id), sketch.clone());
            sketches.push(sketch);
        }
        Some(Screen {
            projection,
            rank: basis.v.len() as u32,
            sketches,
        })
    }
}

pub(crate) struct Screen {
    projection: Projection,
    rank: u32,
    sketches: Vec<Arc<Sketch>>,
}
impl Screen {
    pub(super) fn bind(
        &self,
        images: &mut [Image],
    ) -> Option<(u32, *const std::ffi::c_void, usize)> {
        if images.len() != self.sketches.len() {
            return None;
        }
        for (image, sketch) in images.iter_mut().zip(&self.sketches) {
            if image.row_major != 0 || sketch.bytes.len() != 4096 * (8 + self.rank as usize / 2) {
                return None;
            }
            image.index = sketch.bytes.as_ptr().cast();
            image.auxiliary = Registration::map(&sketch.mapping, &sketch.bytes);
        }
        Some((
            self.rank,
            std::ptr::from_ref(&self.projection).cast(),
            size_of::<Projection>(),
        ))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::{
        dispatch,
        tests::{abba, metrics},
        Layer,
    };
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

    #[test]
    fn rounding_and_gate() {
        for v in [1e-9, 0.05, 0.13, 0.99, 1.23456, 65504.] {
            assert!(f16_ceil(v).to_f32() >= v);
        }
        assert!(f16_ceil(65505.).is_infinite());
        assert!(Basis::build(&[], 8).is_none());
    }

    #[test]
    #[ignore = "Apple Silicon, enable Nano Metal"]
    fn w4c_spectral() {
        assert!(crate::metal::enabled());
        let (down, w) = fixture();
        let mut raw = crate::oxmx4z::tests::fixture(K, 4096);
        raw[..w.len()].copy_from_slice(&w);
        raw[..STRIDE].fill(0);
        let storage: Vec<_> = (0..10)
            .map(|i| {
                let mut map = memmap2::MmapMut::map_anon(raw.len()).unwrap();
                map.copy_from_slice(&raw);
                map[..w.len()].rotate_left(i * STRIDE);
                (Registration::default(), map)
            })
            .collect();
        let experts: Vec<_> = storage
            .iter()
            .map(|(r, data)| Expert::Resident(data, r))
            .collect();
        let ids: Vec<_> = (0..10).collect();
        let weights = vec![0.1; 10];
        for rank in [8, 16] {
            let mut state = Spectral::default();
            let start = std::time::Instant::now();
            let basis = Basis::build(&down, rank).unwrap();
            println!("basis construction {:?}", start.elapsed());
            assert!(basis.captured >= 0.58);
            println!("R={rank} captured={}", basis.captured);
            state.bases.insert(4, basis);
            assert!(state.prepare(4, &ids, &experts, &[f32::NAN; K]).is_none());
            let mut seed = 555;
            let mut skips = 0;
            let mut max_kl = 0_f64;
            let mut inputs = Vec::new();
            for _ in 0..16 {
                let mut x = vec![vec![0.; K]];
                for a in &mut x[0] {
                    *a = random(&mut seed) * 0.003;
                }
                for (i, v) in state.bases[&4].v.iter().enumerate() {
                    add(
                        &mut x[0],
                        v,
                        random(&mut seed) * if i == 0 { 1. } else { 0.4 },
                    );
                }
                let layer = Layer {
                    experts: &experts,
                    weights: &weights,
                    x: &x,
                    h: 4096,
                };
                let start = std::time::Instant::now();
                let mut screen = state.prepare(4, &ids, &experts, &x[0]).unwrap();
                if inputs.is_empty() {
                    println!("first ten sketches {:?}", start.elapsed());
                }
                let mut reference = vec![0.; 40960];
                let mut actual = reference.clone();
                let run = |s: Option<&Screen>, t: Option<&mut [f32]>| {
                    dispatch(&[layer], None, false, s, t)
                        .unwrap()
                        .pop()
                        .unwrap()
                };
                let dense = run(None, Some(&mut reference));
                screen.projection.trace = 1;
                screen.projection.c = f32::INFINITY;
                let control = run(Some(&screen), Some(&mut actual));
                assert!(actual
                    .iter()
                    .zip(&reference)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
                assert_eq!(metrics("infinity", &dense, &control).1, 0);
                screen.projection.c = 1.;
                let result = run(Some(&screen), Some(&mut actual));
                skips += actual.iter().filter(|v| v.is_sign_negative()).count();
                for (a, b) in reference
                    .as_chunks::<4096>()
                    .0
                    .iter()
                    .zip(actual.as_chunks::<4096>().0)
                {
                    let mass = |v: &[f32]| v.iter().map(|&a| f64::from(a).exp()).sum::<f64>();
                    let z = mass(a);
                    let kl = a
                        .iter()
                        .zip(b)
                        .map(|(&u, &v)| f64::from(u).exp() * (f64::from(u) - f64::from(v)))
                        .sum::<f64>()
                        / z
                        + (mass(b) / z).ln();
                    assert!(kl.is_finite());
                    max_kl = max_kl.max(kl.abs());
                }
                assert_eq!(actual, reference);
                assert_eq!(metrics("screen", &dense, &result).1, 0);
                inputs.push(x);
            }
            for control in [false, true] {
                println!("infinite c control={control}");
                abba(|b, i| {
                    let x = &inputs[i % inputs.len()];
                    let layer = Layer {
                        experts: &experts,
                        weights: &weights,
                        x,
                        h: 4096,
                    };
                    let mut live =
                        (b || control).then(|| state.prepare(4, &ids, &experts, &x[0]).unwrap());
                    if !b {
                        if let Some(screen) = &mut live {
                            screen.projection.c = f32::INFINITY;
                        }
                    }
                    dispatch(&[layer], None, false, live.as_ref(), None)
                        .unwrap()
                        .pop()
                        .unwrap()
                });
            }
            assert!(skips > 0);
            println!(
                "R={rank} skip={:.3}% max_error=0 activation_KL={max_kl:e}",
                100. * skips as f64 / (16. * 40960.)
            );
        }
    }
}
