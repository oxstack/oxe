//! Optional Metal MXFP4 decode. W_down maps 3072 channels to 768 latent
//! channels, so use its *left* singular vectors. No activation calibration.
use super::{Expert, Image, Mapping, Registration};
#[cfg(test)]
use crate::spectral_w1::{add, f16_ceil, random};
use crate::{
    spectral_w1::{Basis, Row, D, K, STRIDE},
    weights::{MatrixPolicy, Plan},
    Shape,
};
use half::f16;
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex},
};

#[repr(C)]
struct Projection {
    z: [f32; 16],
    perp: f32,
    abs_z: f32,
    c: f32,
    trace: u32,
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
            if !r.p0.is_finite() || (r.alpha != f16::NEG_ONE && !r.valid_halves()) {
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

type Key = (usize, usize);

#[derive(Default)]
struct SketchCache {
    entries: HashMap<Key, Arc<Sketch>>,
    order: VecDeque<Key>,
}

impl SketchCache {
    fn remove(&mut self, key: Key) {
        if self.entries.remove(&key).is_some() {
            self.order.retain(|&k| k != key);
        }
    }

    fn insert(&mut self, key: Key, sketch: Arc<Sketch>) {
        if self.entries.len() >= LIMIT {
            let oldest = self.order.pop_front().unwrap();
            self.entries.remove(&oldest);
        }
        self.order.push_back(key);
        self.entries.insert(key, sketch);
    }
}

#[derive(Default)]
pub(crate) struct Spectral {
    bases: HashMap<usize, Basis>,
    // Keys name immutable model experts, never reusable physical slots.
    rows: Mutex<SketchCache>,
}
impl Spectral {
    pub(crate) fn remove(&mut self, key: Key) {
        if let Ok(rows) = self.rows.get_mut() {
            rows.remove(key);
        }
    }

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
        let p = basis.project(x);
        // Unused coefficients are zero for rank 8. Check all 16 before dispatch.
        if !Row::<8>::valid(&p, 1., 0.) {
            return None;
        }
        let projection = Projection {
            z: p.z,
            perp: Row::<8>::radius(&p, 1.),
            abs_z: p.z[1..].iter().map(|a| a.abs()).sum(),
            c: 1.,
            trace: 0,
        };
        let mut rows = self.rows.lock().ok()?;
        let mut sketches = Vec::with_capacity(ids.len());
        for (&id, expert) in ids.iter().zip(experts) {
            let Expert::Resident(data, _) = expert else {
                return None;
            };
            if let Some(row) = rows.entries.get(&(b, id)) {
                sketches.push(row.clone());
                continue;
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
    fn sketch_eviction_and_readmission() {
        let sketch = Arc::new(Sketch {
            mapping: Default::default(),
            bytes: memmap2::MmapMut::map_anon(4096).unwrap(),
        });
        let mut rows = SketchCache::default();
        for id in 0..LIMIT {
            rows.insert((4, id), sketch.clone());
        }
        rows.remove((4, 0));
        rows.insert((4, 0), sketch.clone());
        rows.insert((5, 0), sketch);
        assert_eq!(rows.entries.len(), LIMIT);
        assert!(rows.entries.contains_key(&(4, 0)));
        assert!(!rows.entries.contains_key(&(4, 1)));
        assert!(rows.entries.contains_key(&(5, 0)));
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
