//! Private layer storage. Compact modes use one binary16 scale per 32 lanes.
use super::*;
use oxn::tiles::{f32_to_half, half_to_f32};

#[derive(Default, Clone, Copy, Debug, Eq, PartialEq)]
pub enum KvQuant {
    #[default]
    F32,
    Q8_0,
    Q4_0,
}

impl KvQuant {
    pub(super) fn bytes(self) -> usize {
        match self {
            Self::F32 => 128,
            Self::Q8_0 => 34,
            Self::Q4_0 => 18,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Cache {
    Float(Vec<f32>),
    Packed(KvQuant, Vec<u8>),
}
fn zeros<T: Default + Clone>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(Error::other)?;
    v.resize(n, T::default());
    Ok(v)
}
impl Cache {
    pub fn new(mode: KvQuant, n: usize) -> Result<Self> {
        Ok(match mode {
            KvQuant::F32 => Self::Float(zeros(n)?),
            _ => Self::Packed(
                mode,
                zeros((n / 32).checked_mul(mode.bytes()).ok_or_else(invalid)?)?,
            ),
        })
    }
    pub fn write(&mut self, start: usize, x: &[f32]) -> Result<()> {
        match self {
            Self::Float(v) => v[start..][..x.len()].copy_from_slice(x),
            Self::Packed(mode, v) => {
                ensure(
                    start.is_multiple_of(32)
                        && x.len().is_multiple_of(32)
                        && x.iter().all(|v| v.is_finite()),
                )?;
                let bytes = mode.bytes();
                for (dst, row) in v[start / 32 * bytes..]
                    .chunks_exact_mut(bytes)
                    .zip(x.as_chunks::<32>().0)
                {
                    let peak =
                        row.iter()
                            .copied()
                            .fold(0f32, |a, b| if b.abs() > a.abs() { b } else { a });
                    let scale = if bytes == 34 {
                        peak.abs() / 127.
                    } else {
                        peak / -8.
                    };
                    let d = f32_to_half(scale);
                    ensure(half_to_f32(d).is_finite())?;
                    dst[..2].copy_from_slice(&d.to_le_bytes());
                    if scale == 0. {
                        dst[2..].fill(0);
                        continue;
                    }
                    if bytes == 34 {
                        for (b, &f) in dst[2..].iter_mut().zip(row) {
                            *b = (f / scale).round() as i8 as u8;
                        }
                    } else {
                        let q = |x: f32| (x / scale + 8.5).clamp(0., 15.) as u8;
                        for (i, b) in dst[2..].iter_mut().enumerate() {
                            *b = q(row[i]) | q(row[i + 16]) << 4;
                        }
                    }
                }
            }
        }
        Ok(())
    }
    // Expand only the requested head, then use the same NEON dot and
    // weighted accumulation kernels as the uncompressed path.
    #[inline]
    pub fn head<'a>(&'a self, start: usize, tmp: &'a mut [f32; HEAD]) -> &'a [f32] {
        match self {
            Self::Float(v) => &v[start..][..HEAD],
            Self::Packed(mode, v) => {
                let bytes = mode.bytes();
                for (src, row) in v[start / 32 * bytes..]
                    .chunks_exact(bytes)
                    .zip(tmp.as_chunks_mut::<32>().0)
                {
                    let d = half_to_f32(u16::from_le_bytes([src[0], src[1]]));
                    if bytes == 34 {
                        for (f, &q) in row.iter_mut().zip(&src[2..]) {
                            *f = q as i8 as f32 * d;
                        }
                    } else {
                        for (i, &q) in src[2..].iter().enumerate() {
                            row[i] = ((q & 15) as f32 - 8.) * d;
                            row[i + 16] = ((q >> 4) as f32 - 8.) * d;
                        }
                    }
                }
                tmp
            }
        }
    }
}
#[test]
fn packed_heads() {
    let x = std::array::from_fn::<_, HEAD, _>(|i| i as f32 - 64.);
    for mode in [KvQuant::Q8_0, KvQuant::Q4_0] {
        let mut cache = Cache::new(mode, 2 * HEAD).unwrap();
        cache.write(HEAD, &x).unwrap();
        let tolerance = if mode == KvQuant::Q8_0 { 0.3 } else { 8. };
        assert!(cache
            .head(HEAD, &mut [0.; HEAD])
            .iter()
            .zip(x)
            .all(|(a, b)| (a - b).abs() <= tolerance));
        assert!(cache.head(0, &mut [0.; HEAD]).iter().all(|&x| x == 0.));
        let mut nan = x;
        nan[7] = f32::NAN;
        assert!(cache.write(0, &nan).is_err());
        let all_nan = [f32::NAN; HEAD];
        assert!(cache.write(0, &all_nan).is_err());
    }
}
