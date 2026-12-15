//! In-memory ML Programs. The caller owns resident models and their lifetime.
use super::*;
use std::{ffi::c_void, ptr::NonNull};

extern "C" {
    fn oxe_ane_available() -> bool;
    fn oxe_ane_load(data: *const u8, len: usize, expected_convs: usize) -> *mut c_void;
    fn oxe_ane_release(model: *mut c_void);
    fn oxe_ane_run(
        model: *mut c_void,
        m: usize,
        k: usize,
        n: usize,
        x: *const f32,
        y: *mut f32,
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
}

/// Conservative standalone projection allowlist from the M4 Pro scout.
/// False leaves the operation on the caller's Metal path.
pub fn prefer_ane(m: usize, k: usize, n: usize, p: Precision) -> bool {
    matches!(
        (m, k, n, p),
        (8, 2048, 2048 | 4096 | 6144, _)
            | (8, 2048, 8192, Precision::W8)
            | (1024, 4096 | 4608, 12288, Precision::W8)
    )
}

pub struct Resident {
    handle: NonNull<c_void>,
    first_draft: bool,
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
    fn load(
        m: usize,
        k: usize,
        n: usize,
        w: &[&[f16]],
        p: Precision,
        require: bool,
    ) -> io::Result<Self> {
        if !(1..=1024).contains(&m)
            || !(1..=4608).contains(&k)
            || !(1..=12288).contains(&n)
            || !matches!(w.len(), 1 | 3)
            || k * n * w.len() > 4608 * 12288
            || w.iter()
                .any(|v| v.len() != k * n || v.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid());
        }
        let data = mil::model(m, k, n, w, p == Precision::W8);
        // SAFETY: load copies the complete specification before returning.
        let handle = NonNull::new(unsafe {
            oxe_ane_load(data.as_ptr(), data.len(), if require { w.len() } else { 0 })
        })
        .ok_or_else(|| io::Error::other("Core ML load or ANE placement failed"))?;
        Ok(Self {
            handle,
            first_draft: w.len() == 3 && require,
            m,
            k,
            n: if w.len() == 1 { n } else { k },
        })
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
