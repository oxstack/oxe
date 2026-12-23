//! Direct affine QGEMM for Apple10. Both packed formats share a startup gate.
pub const SOURCE: &str = include_str!("nax_direct.metal");
const GROUP: usize = 64;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    U4,
    U8,
}
/// Row-major activations (round to half on upload), N packed weight rows,
/// and [N,K/64] affine parameters. U4 stores even K in the low nibble.
pub struct Problem<'a> {
    pub format: Format,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a: &'a [f32],
    pub packed: &'a [u8],
    pub scales: &'a [f32],
    pub biases: &'a [f32],
}
impl Problem<'_> {
    fn validate(&self, len: usize) -> Option<()> {
        let Self {
            m, n, k, format, ..
        } = *self;
        let weights = n.checked_mul(k)?;
        if m == 0
            || n == 0
            || k == 0
            || !k.is_multiple_of(GROUP)
            || self.a.len() != m.checked_mul(k)?
            || self.packed.len() != weights / if format == Format::U4 { 2 } else { 1 }
            || self.scales.len() != weights / GROUP
            || self.biases.len() != self.scales.len()
            || len != m.checked_mul(n)?
        {
            return None;
        }
        Some(())
    }

    pub fn reference(&self, out: &mut [f64]) -> Option<()> {
        self.validate(out.len())?;
        let Self { n, k, format, .. } = *self;
        for (r, row) in self.a.chunks_exact(k).enumerate() {
            for c in 0..n {
                let mut y = 0.;
                for (g, x) in row.as_chunks::<GROUP>().0.iter().enumerate() {
                    let i = c * (k / GROUP) + g;
                    let mut dot = 0.;
                    let mut sum = 0.;
                    for (l, &v) in x.iter().enumerate() {
                        let j = i * GROUP + l;
                        let q = match format {
                            Format::U4 => (self.packed[j / 2] >> (4 * (j % 2))) & 15,
                            Format::U8 => self.packed[j],
                        };
                        sum += v as f64;
                        dot += v as f64 * q as f64;
                    }
                    y += dot * self.scales[i] as f64 + sum * self.biases[i] as f64;
                }
                if !y.is_finite() {
                    return None;
                }
                out[r * n + c] = y;
            }
        }
        Some(())
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Route {
    FastQmv,
    Skinny,
    Direct,
    Fallback,
}
#[derive(Default)]
pub struct Router {
    verified: bool,
}
impl Router {
    /// Pass true only for Apple10 with Metal 4 pipelines. A dispatch failure,
    /// missed write, excessive score drift or changed winner disables both formats.
    pub fn startup(
        available: bool,
        mut dispatch: impl FnMut(&Problem<'_>, &mut [f32]) -> bool,
    ) -> Self {
        let enabled =
            available && !matches!(std::env::var("OXE_NO_DIRECT_QGEMM").as_deref(), Ok("1"));
        Self {
            verified: enabled
                && [Format::U4, Format::U8]
                    .into_iter()
                    .all(|f| probe(f, &mut dispatch)),
        }
    }
    pub fn route(&self, m: usize, n: usize, k: usize) -> Route {
        if n == 0 || k == 0 || [m, n, k].iter().any(|&x| x > i32::MAX as usize) {
            return Route::Fallback;
        }
        match m {
            2 => Route::FastQmv,
            3..=4 => Route::Skinny,
            8.. if self.verified && k >= 512 && k.is_multiple_of(GROUP) && n.is_multiple_of(64) => {
                Route::Direct
            }
            _ => Route::Fallback,
        }
    }
}
fn winner<T: PartialOrd>(x: &[T]) -> usize {
    (1..x.len()).fold(0, |best, i| if x[i] > x[best] { i } else { best })
}
fn probe(format: Format, dispatch: &mut impl FnMut(&Problem<'_>, &mut [f32]) -> bool) -> bool {
    let (m, n, k) = (35, 128, 512);
    let mut seed = 371u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 24) as u8
    };
    let a: Vec<_> = (0..m * k).map(|_| (byte() as f32 - 120.) / 128.).collect();
    let packed: Vec<_> = (0..n * k / if format == Format::U4 { 2 } else { 1 })
        .map(|_| byte())
        .collect();
    let scales: Vec<_> = (0..n * k / GROUP)
        .map(|_| (1. + byte() as f32) / 8192.)
        .collect();
    let biases: Vec<_> = (0..scales.len())
        .map(|_| (byte() as f32 - 128.) / 128.)
        .collect();
    let p = Problem {
        format,
        m,
        n,
        k,
        a: &a,
        packed: &packed,
        scales: &scales,
        biases: &biases,
    };
    let mut expected = vec![0.; m * n];
    let mut got = vec![f32::NAN; m * n];
    if p.reference(&mut expected).is_none() || !dispatch(&p, &mut got) {
        return false;
    }
    expected
        .chunks_exact(n)
        .zip(got.chunks_exact(n))
        .all(|(x, y)| {
            winner(x) == winner(y)
                && x.iter().zip(y).all(|(&u, &v)| {
                    v.is_finite() && (u - v as f64).abs() <= 0.001 + 0.0001 * u.abs()
                })
        })
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod runtime {
    use super::*;
    use std::sync::OnceLock;

    unsafe extern "C" {
        fn oxe_direct_init(source: *const std::ffi::c_char) -> bool;
        fn oxe_direct_run(
            four: bool,
            m: u32,
            n: u32,
            k: u32,
            a: *const f32,
            w: *const u8,
            s: *const f32,
            b: *const f32,
            y: *mut f32,
        ) -> bool;
    }

    pub fn router() -> &'static Router {
        static ROUTER: OnceLock<Router> = OnceLock::new();
        ROUTER.get_or_init(|| {
            if matches!(std::env::var("OXE_NO_DIRECT_QGEMM").as_deref(), Ok("1")) {
                return Router::default();
            }
            let source = std::ffi::CString::new(SOURCE).unwrap();
            // SAFETY: the source lives through synchronous compilation. Only
            // this initializer writes the process-owned pipeline pair.
            Router::startup(unsafe { oxe_direct_init(source.as_ptr()) }, dispatch)
        })
    }

    fn dispatch(p: &Problem<'_>, out: &mut [f32]) -> bool {
        if p.validate(out.len()).is_none()
            || !p.n.is_multiple_of(64)
            || [p.m, p.n, p.k].iter().any(|&d| d > i32::MAX as usize)
        {
            return false;
        }
        // SAFETY: complete, checked slices live through the joined dispatch.
        // The boot fixture and public route both require initialized pipelines.
        (unsafe {
            oxe_direct_run(
                p.format == Format::U4,
                p.m as u32,
                p.n as u32,
                p.k as u32,
                p.a.as_ptr(),
                p.packed.as_ptr(),
                p.scales.as_ptr(),
                p.biases.as_ptr(),
                out.as_mut_ptr(),
            )
        }) && out.iter().all(|x| x.is_finite())
    }

    /// On false the caller must discard the output and use its fallback.
    pub fn try_direct(p: &Problem<'_>, out: &mut [f32]) -> bool {
        router().route(p.m, p.n, p.k) == Route::Direct && dispatch(p, out)
    }

    #[test]
    fn device_gate() {
        let route = router().route(35, 128, 512);
        eprintln!("device route {route:?}");
        if matches!(std::env::var("OXE_NO_DIRECT_QGEMM").as_deref(), Ok("1")) {
            assert_eq!(route, Route::Fallback);
        }
        for format in [Format::U4, Format::U8] {
            assert_eq!(probe(format, &mut try_direct), route == Route::Direct);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn scalar(p: &Problem<'_>, out: &mut [f32]) -> bool {
        let mut worst = 0f64;
        let mut reference = vec![0.; out.len()];
        p.reference(&mut reference).unwrap();
        for (i, y) in out.iter_mut().enumerate() {
            *y = 0.;
            for j in 0..p.k {
                let off = (i % p.n) * p.k + j;
                let q = match p.format {
                    Format::U8 => p.packed[off],
                    Format::U4 if j % 2 == 0 => p.packed[off / 2] % 16,
                    Format::U4 => p.packed[off / 2] / 16,
                };
                *y += p.a[i / p.n * p.k + j]
                    * (q as f32 * p.scales[off / GROUP] + p.biases[off / GROUP]);
            }
            worst = worst.max((reference[i] - *y as f64).abs());
        }
        let wrong = reference
            .chunks(p.n)
            .zip(out.chunks(p.n))
            .filter(|(x, y)| winner(x) != winner(y))
            .count();
        eprintln!("{:?} wrong={wrong}/{} max_abs={worst}", p.format, p.m);
        true
    }
    #[test]
    fn affine_layout() {
        let mut w = [0u8; 64];
        w[0] = 0x21;
        w[32] = 0x43;
        let mut a = [0f32; 128];
        a[..2].copy_from_slice(&[1., 2.]);
        a[64..66].copy_from_slice(&[3., 4.]);
        let mut p = Problem {
            format: Format::U4,
            m: 1,
            n: 1,
            k: 128,
            a: &a,
            packed: &w,
            scales: &[2., 3.],
            biases: &[1., -1.],
        };
        let mut y = [0.];
        p.reference(&mut y).unwrap();
        assert_eq!(y, [81.]);
        p.packed = &w[..63];
        assert!(p.reference(&mut y).is_none());
        p.n = usize::MAX;
        assert!(p.reference(&mut y).is_none());
    }
    #[test]
    fn startup_gate() {
        let r = Router::startup(true, scalar);
        if matches!(std::env::var("OXE_NO_DIRECT_QGEMM").as_deref(), Ok("1")) {
            assert_eq!(r.route(8, 64, 512), Route::Fallback);
            assert!(!Router::startup(true, |_, _| panic!()).verified);
            return;
        }
        assert_eq!(r.route(8, 64, 512), Route::Direct);
        for (m, n, k) in [(7, 64, 512), (8, 64, 448), (8, 63, 512), (9, 128, 513)] {
            assert_eq!(r.route(m, n, k), Route::Fallback)
        }
        assert_eq!(r.route(2, 64, 512), Route::FastQmv);
        for m in 3..=4 {
            assert_eq!(r.route(m, 64, 512), Route::Skinny)
        }
        assert!(!Router::startup(false, |_, _| panic!()).verified);
        assert!(!Router::startup(true, |_, _| false).verified);
        assert!(!probe(Format::U4, &mut |_, _| true));
        assert!(!probe(Format::U4, &mut |_, y| {
            y.fill(0.);
            true
        }));
    }
}
