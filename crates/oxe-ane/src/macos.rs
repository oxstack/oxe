//! In-memory ML Programs. The caller owns resident models and their lifetime.
use super::*;
use std::{ffi::c_void, ptr::NonNull};

extern "C" {
    fn oxe_ane_available() -> bool;
    fn oxe_ane_load(
        data: *const u8,
        len: usize,
        expected_convs: usize,
        image_ffn: bool,
    ) -> *mut c_void;
    fn oxe_ane_release(model: *mut c_void);
    fn oxe_ane_run(
        model: *mut c_void,
        m: usize,
        k: usize,
        n: usize,
        x: *const f32,
        y: *mut f32,
        next: *mut c_void,
        next_n: usize,
    ) -> bool;
}
pub fn available() -> bool {
    // SAFETY: system enumeration has no arguments or retained state.
    unsafe { oxe_ane_available() }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Precision {
    Fp16,
    W8,
    Channel8,
    Palette4,
}

/// Conservative standalone projection allowlist from the M4 Pro scout.
/// False leaves the operation on the caller's Metal path.
pub fn prefer_ane(m: usize, k: usize, n: usize, p: Precision) -> bool {
    matches!(
        (m, k, n, p),
        (8, 2048, 2048 | 4096 | 6144, Precision::Fp16 | Precision::W8)
            | (8, 2048, 8192, Precision::W8)
            | (1024, 4096 | 4608, 12288, Precision::W8)
            | (512 | 1024, 4096, 12288, Precision::Channel8)
    )
}

pub struct Resident {
    handle: NonNull<c_void>,
    first_draft: bool,
    precision: Precision,
    m: usize,
    k: usize,
    n: usize,
}
// SAFETY: MLModel has no thread affinity. Predictions require exclusive access.
unsafe impl Send for Resident {}
impl Drop for Resident {
    fn drop(&mut self) {
        // SAFETY: load transfers one retain, released exactly once.
        unsafe { oxe_ane_release(self.handle.as_ptr()) }
    }
}
impl Resident {
    /// Output-major [N,K] convolution filters. None leaves routing to Metal.
    pub fn projection(
        m: usize,
        k: usize,
        n: usize,
        w: &[f16],
        p: Precision,
    ) -> io::Result<Option<Self>> {
        if !prefer_ane(m, k, n, p) {
            return Ok(None);
        }
        Self::load(m, k, n, &[w], p, true).map(Some)
    }
    /// Fixed Qwen4 DFlash2 feed-forward block. Gate and up are [6144,2048],
    /// down is [2048,6144]. The down projection stays inside the graph.
    pub fn draft_ffn(weights: [&[f16]; 3], p: Precision) -> io::Result<Self> {
        Self::load(8, 2048, 6144, &weights, p, true)
    }
    /// Fixed image-model projections or a gate, up, down triple.
    pub fn image(m: usize, k: usize, w: &[&[f16]], p: Precision) -> io::Result<Self> {
        if !matches!(m, 256 | 512 | 1024) || !matches!(k, 4096 | 4608) || p == Precision::Fp16 {
            return Err(invalid());
        }
        Self::load(m, k, 12288, w, p, true)
    }
    /// Complementary output-major down projection for FP16 chaining.
    pub fn image_down(m: usize, n: usize, w: &[f16], p: Precision) -> io::Result<Self> {
        if !matches!(m, 256 | 512 | 1024) || !matches!(n, 4096 | 4608) || p == Precision::Fp16 {
            return Err(invalid());
        }
        Self::load(m, 12288, n, &[w], p, true)
    }
    fn load(
        m: usize,
        k: usize,
        n: usize,
        w: &[&[f16]],
        p: Precision,
        require: bool,
    ) -> io::Result<Self> {
        if !(1..=1024).contains(&m)
            || !((1..=4608).contains(&k)
                || (k == 12288 && matches!(n, 4096 | 4608) && w.len() == 1))
            || !(1..=12288).contains(&n)
            || !matches!(w.len(), 1 | 3)
            || (k * n * w.len() > 4608 * 12288
                && !(matches!(m, 256 | 512 | 1024)
                    && matches!(k, 4096 | 4608)
                    && n == 12288
                    && p != Precision::Fp16))
            || w.iter()
                .any(|v| v.len() != k * n || v.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid());
        }
        let data = mil::model(m, k, n, w, p);
        // SAFETY: load copies the complete specification before returning.
        let handle = NonNull::new(unsafe {
            oxe_ane_load(
                data.as_ptr(),
                data.len(),
                if require { w.len() } else { 0 },
                require && m >= 256 && w.len() == 3,
            )
        })
        .ok_or_else(|| io::Error::other("Core ML load or ANE placement failed"))?;
        Ok(Self {
            handle,
            precision: p,
            first_draft: w.len() == 3 && require && m == 8,
            m,
            k,
            n: if w.len() == 1 { n } else { k },
        })
    }
    /// Pass the FP16 result directly to a compatible second program.
    /// Both residents remain exclusively borrowed until readback completes.
    pub fn run_pair(&mut self, next: &mut Self, x: &[f32], y: &mut [f32]) -> io::Result<()> {
        if self.m != next.m
            || self.n != next.k
            || x.len() != self.m * self.k
            || y.len() != next.m * next.n
        {
            return Err(invalid());
        }
        // SAFETY: dimensions and full lengths checked, both handles live and distinct.
        if unsafe {
            oxe_ane_run(
                self.handle.as_ptr(),
                self.m,
                self.k,
                self.n,
                x.as_ptr(),
                y.as_mut_ptr(),
                next.handle.as_ptr(),
                next.n,
            )
        } {
            Ok(())
        } else {
            Err(io::Error::other("Core ML pair failed"))
        }
    }
    /// Up to M input rows. Independent unused lanes are zeroed.
    pub fn run(&mut self, x: &[f32], y: &mut [f32]) -> io::Result<()> {
        let rows = x.len() / self.k;
        if rows == 0 || rows > self.m || x.len() != rows * self.k || y.len() != rows * self.n {
            return Err(invalid());
        }
        if rows < self.m {
            let mut src = vec![0.; self.m * self.k];
            src[..x.len()].copy_from_slice(x);
            let mut dst = vec![0.; self.m * self.n];
            self.run(&src, &mut dst)?;
            y.copy_from_slice(&dst[..y.len()]);
            return Ok(());
        }
        // SAFETY: exact contiguous lengths checked above, model exclusively borrowed.
        if unsafe {
            oxe_ane_run(
                self.handle.as_ptr(),
                self.m,
                self.k,
                self.n,
                x.as_ptr(),
                y.as_mut_ptr(),
                std::ptr::null_mut(),
                0,
            )
        } {
            if self.first_draft {
                self.first_draft = false;
                eprintln!("DFlash2: first Core ML feed-forward prediction completed");
            }
            Ok(())
        } else {
            Err(io::Error::other("Core ML prediction failed"))
        }
    }
}

/// Identity of immutable, output-major image weights. Include the layer and
/// projection role in the digest. The hidden width is always 12288.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageKey {
    pub weights: [u8; 32],
    pub m: usize,
    pub k: usize,
    pub ffn: bool,
    pub precision: Precision,
}

impl ImageKey {
    fn charge(self) -> Option<usize> {
        if !matches!(self.m, 256 | 512 | 1024)
            || !matches!(self.k, 4096 | 4608)
            || self.precision == Precision::Fp16
        {
            return None;
        }
        // Two dense FP16 weight copies, both IOSurfaces and three
        // full-width scratch tensors. Core ML's private allocations vary.
        let hidden = 12288;
        let output = if self.ffn { self.k } else { hidden };
        Some(
            4 * self.k * hidden * if self.ffn { 3 } else { 1 }
                + 2 * self.m * (self.k + output + 3 * hidden),
        )
    }
}

const IMAGE_BYTES: usize = 1536 << 20;
const IMAGE_LIMIT: usize = 4;
#[derive(Default)]
pub struct ImageCache(std::collections::VecDeque<(ImageKey, usize, Resident)>);

impl ImageCache {
    /// Exclusive borrow pins the program and both surfaces through prediction.
    /// Staging, compilation and eviction are serialized even across clients.
    pub fn get(
        &mut self,
        key: ImageKey,
        prepare: impl FnOnce() -> Option<Resident>,
    ) -> Option<&mut Resident> {
        let bytes = key.charge()?;
        if let Some(i) = self.0.iter().position(|e| e.0 == key) {
            let entry = self.0.remove(i)?;
            self.0.push_front(entry);
        } else {
            while self.0.len() >= IMAGE_LIMIT
                || self.0.iter().map(|e| e.1).sum::<usize>() + bytes > IMAGE_BYTES
            {
                self.0.pop_back()?;
            }
            let model = prepare()?;
            if (model.m, model.k, model.n, model.precision)
                != (
                    key.m,
                    key.k,
                    if key.ffn { key.k } else { 12288 },
                    key.precision,
                )
            {
                return None;
            }
            self.0.push_front((key, bytes, model));
        }
        Some(&mut self.0.front_mut()?.2)
    }
}

/// A single process budget across both image clients. On contention use
/// the existing fallback rather than queuing behind another compilation.
pub fn image_run(
    key: ImageKey,
    x: &[f32],
    prepare: impl FnOnce() -> Option<Vec<Vec<f16>>>,
) -> Option<Vec<f32>> {
    use std::sync::{LazyLock, Mutex};
    static CACHE: LazyLock<Mutex<ImageCache>> = LazyLock::new(Default::default);
    key.charge()?;
    if x.len() != key.m * key.k || !super::enabled() {
        return None;
    }
    let mut cache = CACHE.try_lock().ok()?;
    let model = cache.get(key, || {
        if !available() {
            return None;
        }
        let w = prepare()?;
        let refs: Vec<_> = w.iter().map(Vec::as_slice).collect();
        Resident::image(key.m, key.k, &refs, key.precision).ok()
    })?;
    let mut out = vec![0.; key.m * model.n];
    if model.run(x, &mut out).is_err() {
        cache.0.pop_front();
        return None;
    }
    Some(out)
}

/// Fused image FFNs remain a separate measurement opt-in.
pub fn image_ffn_enabled() -> bool {
    super::enabled() && std::env::var("OXE_ANE_IMAGE_FFN").as_deref() == Ok("1")
}

/// One resident executable keyed by immutable Program identity and row count.
#[derive(Default)]
pub struct Device(Option<(Program, Resident)>);
impl AneBackend for Device {
    fn gemm(&mut self, p: &Program, x: &[f16], y: &mut [f16]) -> io::Result<()> {
        p.check(x, y)?;
        let m = (x.len() / p.k).min(32);
        if !self
            .0
            .as_ref()
            .is_some_and(|(q, r)| Arc::ptr_eq(&q.weights, &p.weights) && r.m == m)
        {
            let mut w = vec![f16::ZERO; p.n * p.k];
            for c in 0..p.n {
                for r in 0..p.k {
                    w[c * p.k + r] = p.weights[index(panel_width(p.rows, p.width), p.width, r, c)]
                }
            }
            self.0 = Some((
                p.clone(),
                Resident::load(m, p.k, p.n, &[&w], Precision::Fp16, false)?,
            ));
        }
        let model = &mut self.0.as_mut().unwrap().1;
        for (a, b) in x.chunks(m * p.k).zip(y.chunks_mut(m * p.n)) {
            let src: Vec<_> = a.iter().map(|v| v.to_f32()).collect();
            let mut dst = vec![0.; b.len()];
            model.run(&src, &mut dst)?;
            for (v, s) in b.iter_mut().zip(dst) {
                *v = f16::from_f32(s)
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reused_provider_overwrites_tiles_and_partial_batches() {
        if !available() {
            return;
        }
        let mut w = vec![f16::ZERO; 256 * 256];
        for i in 0..256 {
            w[i * 256 + 255 - i] = f16::ONE;
        }
        let mut model = Resident::load(256, 256, 256, &[&w], Precision::W8, false).unwrap();
        for (rows, sign) in [(256, 1.), (33, -1.), (1, 0.), (256, -1.)] {
            let x: Vec<_> = (0..rows * 256).map(|i| sign * (i % 251) as f32).collect();
            let mut y = vec![f32::NAN; x.len()];
            model.run(&x, &mut y).unwrap();
            for (src, dst) in x.as_chunks::<256>().0.iter().zip(y.as_chunks::<256>().0) {
                assert!(src.iter().rev().zip(dst).all(|(a, b)| (a - b).abs() < 0.25));
            }
        }
    }

    #[test]
    fn channel_major_pair_reuses_intermediate() {
        if !available() {
            return;
        }
        let mut w = vec![f16::ZERO; 256 * 256];
        for i in 0..256 {
            w[i * 256 + 255 - i] = f16::from_f32(if i % 2 == 0 { 0.5 } else { 2. });
        }
        let make = || Resident::load(256, 256, 256, &[&w], Precision::Channel8, false).unwrap();
        let (mut first, mut second) = (make(), make());
        let mut y = vec![0.; w.len()];
        assert!(first.run_pair(&mut second, &[], &mut y).is_err());
        for sign in [1., -1., 0.] {
            let x: Vec<_> = (0..w.len()).map(|i| sign * (i % 127) as f32).collect();
            first.run_pair(&mut second, &x, &mut y).unwrap();
            assert!(x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 0.25));
        }
    }

    #[test]
    fn image_admission_is_bounded_before_loading() {
        let key = ImageKey {
            weights: [1; 32],
            m: 1024,
            k: 4608,
            ffn: true,
            precision: Precision::Channel8,
        };
        let bytes = key.charge().unwrap();
        assert!(bytes * 2 <= IMAGE_BYTES && bytes * 3 > IMAGE_BYTES);
        let mut cache = ImageCache::default();
        for invalid in [
            ImageKey {
                m: usize::MAX,
                ..key
            },
            ImageKey {
                k: usize::MAX,
                ..key
            },
            ImageKey {
                precision: Precision::Fp16,
                ..key
            },
        ] {
            assert!(cache
                .get(invalid, || panic!("staging invalid shape"))
                .is_none());
        }
        assert!(Resident::image(1024, 4096, &[&[]], Precision::W8).is_err());
        assert!(Resident::image_down(256, 4608, &[], Precision::Channel8).is_err());
    }

    #[test]
    fn live() {
        if !available() {
            return;
        }
        for p in [Precision::Fp16, Precision::W8] {
            let mut w = vec![f16::ZERO; 64 * 64];
            for i in 0..64 {
                w[i * 64 + i] = f16::ONE
            }
            let mut r = Resident::load(8, 64, 64, &[&w], p, false).unwrap();
            let mut y = [0.; 128];
            r.run(&[1.; 128], &mut y).unwrap();
            assert!(y.iter().all(|v| (v - 1.).abs() < 0.002));
            let mut r = Resident::load(8, 64, 64, &[&w, &w, &w], p, false).unwrap();
            r.run(&[1.; 128], &mut y).unwrap();
            assert!(y.iter().all(|v| (v - 0.731).abs() < 0.005));
        }
    }
}

#[cfg(test)]
mod contract {
    use super::*;

    #[test]
    fn routing_and_bounds() {
        assert!(prefer_ane(1024, 4096, 12288, Precision::W8));
        assert!(!prefer_ane(1024, 12288, 3072, Precision::W8));
        assert!(!prefer_ane(8, 2048, 8192, Precision::Fp16));
        assert!(Resident::projection(8, 2048, 6144, &[], Precision::W8).is_err());
        assert!(Resident::load(usize::MAX, 1, 1, &[&[f16::ONE]], Precision::Fp16, false).is_err());
        assert!(Resident::load(1, 1, 1, &[&[f16::NAN]], Precision::W8, false).is_err());
    }

    #[test]
    fn resident_identity_and_tail_rows() {
        if !available() {
            return;
        }
        let mut device = Device::default();
        let mut w = vec![f16::ZERO; 64 * 64];
        let mut x = vec![f16::ZERO; 33 * 64];
        for i in 0..33 {
            x[i * 64 + 1] = f16::from_f32(i as f32);
        }
        let mut y = vec![f16::NAN; x.len()];
        for sign in [1., -1.] {
            w[64 + 2] = f16::from_f32(sign);
            let p = Program::new(Chip::H14, 64, 64, &w).unwrap();
            for _ in 0..2 {
                device.gemm(&p, &x, &mut y).unwrap();
                for i in 0..33 {
                    assert_eq!(y[i * 64 + 2].to_f32(), sign * i as f32);
                    assert_eq!(y[i * 64 + 1], f16::ZERO);
                }
            }
        }
    }
}
