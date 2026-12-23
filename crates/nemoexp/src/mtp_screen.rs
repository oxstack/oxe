//! Draft-only signed FWHT screens. Scores are never used as target logits.
//!
//! The sign mask is the Walsh pattern (-1)^popcount(a & b) at 8a+b.
//! Its transform is flat even for constant inputs. Both operands use H/8.
//! Fit the Gaussian Lloyd-Max approximation twice before rounding the
//! scale to BF16. Four 16-lane planes encode {-3,-1,1,3}. Plane zero
//! receives an additional ±0.5 per lane, so dots use half-scale units.
use crate::{
    q8,
    weights::{Matrix, MatrixPolicy},
    Result, Row,
};
use rayon::prelude::*;
const D: usize = 3072;
const N: usize = D / 64;
const MAX: usize = 256;

#[repr(C)]
#[derive(Clone, Copy)]
struct Block {
    bits: [u8; 16],
    residual: u16,
    bf16: u16,
}
const _: () = assert!(size_of::<Block>() == 20);
#[repr(C)]
struct Query {
    x: [i8; 64],
    scale: f32,
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    bias: i32,
}

fn rotate(mut v: [f32; 64]) -> [f32; 64] {
    for (i, a) in v.iter_mut().enumerate() {
        if 0x963c5af066ccaa00u64 >> i & 1 != 0 {
            *a = -*a;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        crate::rotation::neon(&mut v);
        v
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        // Fixed strides let LLVM vectorize the independent butterflies.
        #[inline]
        fn stage<const WIDTH: usize>(v: &mut [f32; 64]) {
            let step = WIDTH / 2;
            for pair in v.as_chunks_mut::<WIDTH>().0 {
                let (l, r) = pair.split_at_mut(step);
                for (a, b) in l.iter_mut().zip(r) {
                    (*a, *b) = (*a + *b, *a - *b);
                }
            }
        }
        stage::<2>(&mut v);
        stage::<4>(&mut v);
        stage::<8>(&mut v);
        stage::<16>(&mut v);
        stage::<32>(&mut v);
        stage::<64>(&mut v);
        v.map(|a| a * 0.125)
    }
}
fn code(x: f32, s: f32) -> u8 {
    if x < 0. {
        u8::from(x >= -2. * s)
    } else {
        2 + u8::from(x > 2. * s)
    }
}
impl Block {
    fn scale(self) -> f32 {
        f32::from_bits((self.bf16 as u32) << 16)
    }
    fn pack(src: &[f32; 64]) -> Self {
        let w = rotate(*src);
        let mut s = 0.498 * (w.iter().map(|x| x * x).sum::<f32>() / 64.).sqrt();
        for _ in 0..2 {
            let (mut xy, mut yy) = (0., 0.);
            for (i, &x) in w.iter().enumerate() {
                let mut l = 2. * code(x, s) as f32 - 3.;
                if i < 16 {
                    l += if x > l * s { 0.5 } else { -0.5 };
                }
                xy += x * l;
                yy += l * l;
            }
            s = xy / yy;
        }
        let mut b = Self {
            bits: [0; 16],
            residual: 0,
            bf16: ((s.to_bits() + 0x8000) >> 16) as u16,
        };
        for (i, &x) in w.iter().enumerate() {
            let c = code(x, b.scale());
            b.bits[i % 16] |= c << (2 * (i / 16));
            if i < 16 && x > (2. * c as f32 - 3.) * b.scale() {
                b.residual |= 1 << i;
            }
        }
        b
    }
}
fn prepare(src: &[f32; 64]) -> Query {
    let w = rotate(*src);
    let scale = w.iter().fold(0f32, |a, b| a.max(b.abs())) / 127.;
    let x = if scale > 0. && scale.is_finite() {
        w.map(|a| (a / scale).round().clamp(-127., 127.) as i8)
    } else {
        [0; 64]
    };
    Query {
        x,
        scale,
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        bias: x
            .iter()
            .enumerate()
            .map(|(i, &v)| i32::from(v) * (6 + i32::from(i < 16)))
            .sum(),
    }
}
fn scalar(b: &Block, q: &Query) -> i32 {
    q.x.iter()
        .enumerate()
        .map(|(i, &x)| {
            let c = (b.bits[i % 16] >> (2 * (i / 16))) & 3;
            let extra = if i < 16 {
                2 * i32::from(b.residual >> i & 1) - 1
            } else {
                0
            };
            (4 * i32::from(c) - 6 + extra) * i32::from(x)
        })
        .sum()
}
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

// SAFETY for both kernels: callers check CPU support. All loads stay within
// the fixed-size arrays. Intermediate pair sums fit i16, final dot fits i32.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx(b: &Block, q: &Query) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        let p = _mm_loadu_si128(b.bits.as_ptr().cast());
        let mut bits = _mm256_set_m128i(_mm_srli_epi16::<2>(p), p);
        let mut sum = _mm256_setzero_si256();
        for x in q.x.as_chunks::<32>().0 {
            let w = _mm256_and_si256(bits, _mm256_set1_epi8(3));
            sum = _mm256_add_epi16(
                sum,
                _mm256_maddubs_epi16(w, _mm256_loadu_si256(x.as_ptr().cast())),
            );
            bits = _mm256_srli_epi16::<4>(bits);
        }
        let s = _mm_add_epi16(
            _mm256_castsi256_si128(sum),
            _mm256_extracti128_si256::<1>(sum),
        );
        let bytes = _mm_shuffle_epi8(
            _mm_cvtsi32_si128(b.residual.into()),
            _mm_set_epi64x(0x0101010101010101, 0),
        );
        let mask = _mm_loadu_si128(MASK.as_ptr().cast());
        let pos = _mm_cmpeq_epi8(_mm_and_si128(bytes, mask), mask);
        let extra = _mm_maddubs_epi16(
            _mm_and_si128(pos, _mm_set1_epi8(1)),
            _mm_loadu_si128(q.x.as_ptr().cast()),
        );
        let s = _mm_madd_epi16(_mm_add_epi16(_mm_add_epi16(s, s), extra), _mm_set1_epi16(1));
        let s = _mm_hadd_epi32(s, s);
        2 * _mm_cvtsi128_si32(_mm_hadd_epi32(s, s)) - q.bias
    }
}
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn neon(b: &Block, q: &Query) -> i32 {
    use std::arch::aarch64::*;
    unsafe {
        let mut p = vld1q_u8(b.bits.as_ptr());
        let mut s = vdupq_n_s32(0);
        for x in q.x.as_chunks::<16>().0 {
            let w = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(vshlq_n_u8::<1>(p), vdupq_n_u8(6))),
                vdupq_n_s8(3),
            );
            let x = vld1q_s8(x.as_ptr());
            s = vpadalq_s16(s, vmull_s8(vget_low_s8(w), vget_low_s8(x)));
            s = vpadalq_s16(s, vmull_high_s8(w, x));
            p = vshrq_n_u8::<2>(p);
        }
        let bytes = vcombine_u8(
            vdup_n_u8(b.residual as u8),
            vdup_n_u8((b.residual >> 8) as u8),
        );
        let pos = vtstq_u8(bytes, vld1q_u8(MASK.as_ptr()));
        let x = vld1q_s8(q.x.as_ptr());
        2 * vaddvq_s32(s) + i32::from(vaddlvq_s8(vbslq_s8(pos, x, vnegq_s8(x))))
    }
}
// Keep the whole scan in the target-feature context so the block dot
// inlines and each worker checks the CPU only once per chunk.
macro_rules! scan {
    ($name:ident, $dot:ident, $($attr:meta),*) => {
        $(#[$attr])*
        unsafe fn $name(rows: &[[Block; N]], q: &[Query; N], dst: &mut [f32]) {
            for (row, y) in rows.iter().zip(dst) {
                let mut s = 0.;
                for (b, x) in row.iter().zip(q) {
                    // SAFETY: the scan and its dot have identical feature requirements.
                    #[allow(unused_unsafe)]
                    let dot = unsafe { $dot(b, x) };
                    s += dot as f32 * (x.scale * 0.5 * b.scale());
                }
                *y = s;
            }
        }
    };
}
scan!(portable, scalar,);
#[cfg(target_arch = "x86_64")]
scan!(avx_scan, avx, target_feature(enable = "avx2"));
#[cfg(target_arch = "aarch64")]
scan!(neon_scan, neon, target_feature(enable = "neon"));
#[cfg(nemo_screen_asm)]
const _: () = assert!(size_of::<Query>() == 72 && N == 48);

#[cfg(nemo_screen_asm)]
unsafe extern "C" {
    fn nemo_screen4(rows: *const [Block; N], query: *const Query, scores: *mut f32);
}

fn scan(rows: &[[Block; N]], q: &[Query; N], dst: &mut [f32]) {
    // SAFETY: feature checks dominate the entire row loop.
    unsafe {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            return avx_scan(rows, q, dst);
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            #[cfg(nemo_screen_asm)]
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                let n = rows.len().min(dst.len()) / 4 * 4;
                for (tile, out) in rows[..n]
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(dst[..n].as_chunks_mut::<4>().0)
                {
                    // SAFETY: four complete rows and outputs, N queries, disjoint
                    // buffers. repr(C) strides checked above. No overreads.
                    nemo_screen4(tile.as_ptr(), q.as_ptr(), out.as_mut_ptr());
                }
                return neon_scan(&rows[n..], q, &mut dst[n..]);
            }
            return neon_scan(rows, q, dst);
        }
        portable(rows, q, dst)
    }
}

// Read complete four-row tiles in their stored basis. The query receives
// Nemo's matching rotation for Q4/Q5 before the signed FWHT.
fn unpack(m: &Matrix, row: usize, w: &mut [f32]) {
    if !m.supports_subset() {
        let n = w.len().min(m.cols);
        m.row(row, &mut w[..n]);
        return;
    }
    let r = row % 4;
    let base = (row - r) * (D / 32);
    for (j, x) in w.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let t = base + j * 4;
        if !m.packed.codes.is_empty() {
            let inter = q8::use_dotprod();
            let idx = if inter { t + r } else { row * (D / 32) + j };
            let scale = f32::from_bits(u32::from(m.packed.peaks[idx]) << 16) / 127.;
            for (i, v) in x.iter_mut().enumerate() {
                let a = if inter {
                    m.packed.codes[t..t + 4].as_flattened()[i / 4 * 16 + r * 4 + i % 4]
                } else {
                    m.packed.codes[idx][i]
                };
                *v = scale * f32::from(a);
            }
        } else if let Some(planes) = &m.q5_planes {
            planes.unpack_row(row, w);
            return;
        } else {
            let five = m.policy == MatrixPolicy::Q5Had;
            let bytes = if five {
                crate::q5::BYTES
            } else {
                crate::q4::BYTES
            };
            let tile = &m.data[t * bytes..][..4 * bytes];
            let bits = [tile[2 * r], tile[2 * r + 1]];
            let scale = if five {
                half::f16::from_le_bytes(bits).to_f32()
            } else {
                half::bf16::from_le_bytes(bits).to_f32()
            };
            let codes = &tile[if five { 24 } else { 8 }..];
            for (i, v) in x.iter_mut().enumerate() {
                let lo = (codes[i % 16 / 4 * 16 + 4 * r + i % 4] >> (4 * (i / 16))) & 15;
                let zero = if five {
                    16 * ((tile[8 + 4 * r + i % 4] >> (i / 4)) & 1)
                } else {
                    8
                };
                *v = (f32::from(lo) - f32::from(zero)) * scale;
            }
        }
    }
}

// Two bipolar planes encode h as 2*high + low in {-3,-1,1,3}.
// Count mismatches instead of complementing each XOR for XNOR:
// dot = 3D - 2*(2*high_misses + low_misses).
mod signs {
    use super::{D, N};
    pub(super) type Bits = [u64; N];
    pub(super) type Planes = [Bits; 2];

    #[inline]
    fn portable(w: &Bits, [lo, hi]: &Planes) -> i32 {
        let mut misses = 0;
        for i in 0..N {
            misses += (w[i] ^ lo[i]).count_ones() + 2 * (w[i] ^ hi[i]).count_ones();
        }
        3 * D as i32 - 2 * misses as i32
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "popcnt")]
    fn popcnt(w: &Bits, q: &Planes) -> i32 {
        portable(w, q)
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    fn neon(w: &Bits, [lo, hi]: &Planes) -> i32 {
        use std::arch::aarch64::*;
        // 24 vectors contribute at most 192 per byte in each accumulator.
        const _: () = assert!(N == 48);
        let mut a = vdupq_n_u8(0);
        let mut b = a;
        for i in (0..N).step_by(2) {
            // SAFETY: i is even and i+1 < N in all three arrays.
            unsafe {
                let row = vld1q_u64(w.as_ptr().add(i));
                let count = |x: &Bits| {
                    vcntq_u8(vreinterpretq_u8_u64(veorq_u64(
                        row,
                        vld1q_u64(x.as_ptr().add(i)),
                    )))
                };
                a = vaddq_u8(a, count(lo));
                b = vaddq_u8(b, count(hi));
            }
        }
        3 * D as i32 - 2 * i32::from(vaddlvq_u8(a) + 2 * vaddlvq_u8(b))
    }

    #[inline]
    pub(super) fn dot(w: &Bits, q: &Planes) -> i32 {
        // SAFETY: each target feature is checked before use.
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("popcnt") {
            return unsafe { popcnt(w, q) };
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return unsafe { neon(w, q) };
        }
        portable(w, q)
    }

    #[test]
    fn coarse2_dot() {
        let mut seed = 47u64;
        let mut bits = || {
            std::array::from_fn(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                seed
            })
        };
        for _ in 0..128 {
            let w = bits();
            let q = [bits(), bits()];
            assert_eq!(dot(&w, &q), portable(&w, &q));
        }
        for (lo, hi, value) in [(0, 0, -3), (!0, 0, -1), (0, !0, 1), (!0, !0, 3)] {
            assert_eq!(dot(&[!0; N], &[[lo; N], [hi; N]]), value * D as i32);
        }
    }
}

const COARSE_K: usize = 128;
const COARSE_BYTES: usize = crate::NANO.vocab * (size_of::<signs::Bits>() + 2 + 4) + 32768;

enum Rows {
    Partial(usize),
    Lloyd(Vec<[Block; N]>),
    Coarse {
        bits: Vec<signs::Bits>,
        norms: Vec<half::f16>,
    },
}

// Use the same signed FWHT on both sides to spread activation outliers.
// Common positive factors (query scale and 1/sqrt(D)) don't affect rank.
fn planes(v: &mut [f32; D]) -> signs::Planes {
    for block in v.as_chunks_mut::<64>().0 {
        *block = rotate(*block);
    }
    let scale = 0.498 * (v.iter().map(|x| x * x).sum::<f32>() / D as f32).sqrt();
    let mut q = [[0; N]; 2];
    for (j, block) in v.as_chunks::<64>().0.iter().enumerate() {
        for (i, &x) in block.iter().enumerate() {
            let c = code(x, scale);
            q[0][j] |= u64::from(c & 1) << i;
            q[1][j] |= u64::from(c >> 1) << i;
        }
    }
    q
}

pub(crate) struct Screen {
    rows: Rows,
    scores: Row,
    ids: [usize; MAX],
    scratch: crate::weights::SubsetScratch,
}
impl Screen {
    pub(crate) fn len(&self) -> usize {
        self.scores.len()
    }
    pub(crate) fn coarse(&self) -> bool {
        matches!(self.rows, Rows::Coarse { .. })
    }
    pub(crate) fn configured(
        plan: &crate::weights::Plan,
        charge: impl FnOnce(u64) -> Result<()>,
    ) -> Result<Option<Self>> {
        if plan.fleet {
            return Ok(None);
        }
        let Some(m) = plan.root.m.get("output") else {
            return Ok(None);
        };
        if m.cols != D || plan.latin.as_ref().map_or(m.rows, |v| v.vocab()) != crate::NANO.vocab {
            return Ok(None);
        }
        let mode = std::env::var("OXE_NEMO_MTP_COARSE2").map(|v| v.trim().to_ascii_lowercase());
        let auto = match mode.as_deref() {
            Ok("auto") => Some(true),
            Ok("on") => Some(false),
            Err(std::env::VarError::NotPresent) | Ok("off") => None,
            _ => return Err("expected OXE_NEMO_MTP_COARSE2=auto, on or off".into()),
        };
        let adaptive = std::env::var_os("OXE_NEMO_DRAFT_VOCAB").is_none()
            && std::env::var("OXE_NEMO_MTP_ADAPTIVE_VOCAB").is_ok_and(|v| v != "0" && v != "32768");
        if adaptive {
            return Ok(None);
        }
        if let Ok(raw) = std::env::var("OXE_NEMO_MTP_STAGE1_K") {
            let trimmed = raw.trim();
            if !trimmed.eq_ignore_ascii_case("off") {
                let width = trimmed
                    .parse::<usize>()
                    .ok()
                    .filter(|&k| k > 0 && k < D && k.is_multiple_of(32))
                    .ok_or("invalid partial MTP width")?;
                let n = std::env::var("OXE_NEMO_DRAFT_VOCAB")
                    .map_or(Ok(32768), |s| s.parse::<usize>())
                    .map_err(|_| "invalid draft vocab")?;
                let n = if n == 0 {
                    crate::NANO.vocab
                } else {
                    n.min(crate::NANO.vocab)
                };
                let n = plan.latin.as_ref().map_or(n, |v| v.prefix(n).len());
                if n <= 32 {
                    return Ok(None);
                }
                charge((n * 4 + 32768) as u64)?;
                return Ok(Some(Self::with_rows(Rows::Partial(width), n, 32)));
            }
        }
        if let Some(auto) = auto {
            let overridden = std::env::var_os("OXE_NEMO_MTP_2BIT_SCREEN").is_some()
                || std::env::var_os("OXE_NEMO_DRAFT_VOCAB").is_some();
            if plan.latin.is_none() && m.rows == crate::NANO.vocab && (!auto || !overridden) {
                if let Err(e) = charge(COARSE_BYTES as u64) {
                    return if auto { Ok(None) } else { Err(e) };
                }
                return Ok(Some(Self::new_coarse(m, COARSE_K)));
            }
        }
        if std::env::var("OXE_NEMO_MTP_2BIT_SCREEN").as_deref() != Ok("1") {
            return Ok(None);
        }
        let n = match std::env::var("OXE_NEMO_DRAFT_VOCAB") {
            Ok(s) => match s.parse::<usize>().map_err(|_| "invalid draft vocab")? {
                0 => crate::NANO.vocab,
                n => n.min(crate::NANO.vocab),
            },
            Err(_) => 32768,
        };
        let k = std::env::var("OXE_NEMO_MTP_2BIT_K")
            .unwrap_or_else(|_| "128".into())
            .parse::<usize>()
            .ok()
            .filter(|k| (8..=MAX).contains(k))
            .ok_or("expected OXE_NEMO_MTP_2BIT_K in 8..=256")?;
        let n = plan.latin.as_ref().map_or(n, |v| v.prefix(n).len());
        if n <= k {
            return Ok(None);
        }
        // Include FP32 scores and an upper bound on the retained subset scratch.
        charge((n * (size_of::<[Block; N]>() + 4) + 32768) as u64)?;
        Ok(Some(Self::new(m, n, k)))
    }

    fn new(m: &Matrix, n: usize, k: usize) -> Self {
        assert!(
            m.cols == D
                && m.rows.is_multiple_of(4)
                && n <= m.rows
                && n >= k
                && (8..=MAX).contains(&k)
        );
        let rows = (0..n)
            .into_par_iter()
            .map(|i| {
                let mut w = [0.; D];
                unpack(m, i, &mut w);
                std::array::from_fn(|j| Block::pack(&w.as_chunks::<64>().0[j]))
            })
            .collect();
        Self::with_rows(Rows::Lloyd(rows), n, k)
    }

    pub(crate) fn new_coarse(m: &Matrix, k: usize) -> Self {
        assert!(m.cols == D || (cfg!(test) && m.cols < D && !m.supports_subset()));
        assert!((1..=MAX).contains(&k) && k <= m.rows);
        let (mut bits, mut norms) = (Vec::new(), Vec::new());
        (0..m.rows)
            .into_par_iter()
            .map(|i| {
                let mut w = [0.; D];
                unpack(m, i, &mut w);
                let norm = half::f16::from_f32(w.iter().map(|x| x * x).sum::<f32>().sqrt());
                let row = std::array::from_fn(|j| {
                    let block = rotate(w.as_chunks::<64>().0[j]);
                    block
                        .iter()
                        .enumerate()
                        .fold(0, |bits, (i, &x)| bits | (u64::from(x >= 0.) << i))
                });
                (row, norm)
            })
            .unzip_into_vecs(&mut bits, &mut norms);
        Self::with_rows(Rows::Coarse { bits, norms }, m.rows, k)
    }

    fn with_rows(rows: Rows, n: usize, k: usize) -> Self {
        Self {
            rows,
            scores: vec![0.; n],
            ids: [0; MAX],
            scratch: crate::weights::SubsetScratch::new(D, k * 4),
        }
    }
    pub(crate) fn winner(&mut self, m: &Matrix, x: &Row) -> Result<(u32, f32)> {
        let mut v = [0.; D];
        v[..m.cols].copy_from_slice(x);
        if matches!(m.policy, MatrixPolicy::Rotated | MatrixPolicy::Q5Had) {
            crate::rotation::rotate(&mut v);
        }
        match &self.rows {
            Rows::Partial(width) => {
                let width = *width;
                crate::dispatch::chunks(&mut self.scores, 256, 1, |i, out| {
                    let mut w = [0.; D];
                    for (j, score) in out.iter_mut().enumerate() {
                        #[cfg(nemo_block_asm)]
                        if !m.supports_subset()
                            && m.native_projection(
                                i * 256 + j,
                                width,
                                std::slice::from_ref(x),
                                std::slice::from_mut(score),
                            )
                        {
                            continue;
                        }
                        unpack(m, i * 256 + j, &mut w[..width]);
                        *score = Matrix::native_dot(&w[..width], &v[..width]);
                    }
                });
            }
            Rows::Lloyd(rows) => {
                let q = std::array::from_fn(|j| prepare(&v.as_chunks::<64>().0[j]));
                crate::dispatch::chunks(&mut self.scores, 256, 1, |i, out| {
                    scan(&rows[i * 256..], &q, out)
                });
            }
            Rows::Coarse { .. } if v.iter().all(|&x| x == 0.) => self.scores.fill(0.),
            Rows::Coarse { bits, norms } => {
                let q = planes(&mut v);
                crate::dispatch::chunks(&mut self.scores, 256, 1, |i, out| {
                    let start = i * 256;
                    for ((dst, row), norm) in
                        out.iter_mut().zip(&bits[start..]).zip(&norms[start..])
                    {
                        *dst = signs::dot(row, &q) as f32 * norm.to_f32();
                    }
                });
            }
        }
        let k = self.scratch.scores.len() / 4;
        let ids = &mut self.ids[..k];
        // Strict comparisons preserve the lower ID at the cutoff.
        let mut count = 0;
        for (i, &s) in self.scores.iter().enumerate() {
            if !s.is_finite() {
                return Err("nonfinite MTP screen".into());
            }
            if count == k && s <= self.scores[ids[k - 1]] {
                continue;
            }
            let end = count.min(k - 1);
            let j = ids[..end].partition_point(|&id| self.scores[id] >= s);
            if j < end {
                ids.copy_within(j..end, j + 1);
            }
            ids[j] = i;
            count = (count + 1).min(k);
        }
        if m.supports_subset() {
            // Score complete production tiles to preserve SDOT accumulation order.
            let groups = self.ids.map(|i| i / 4);
            m.project_subset(x, &groups[..k], &mut self.scratch);
        } else {
            let mut w = [0.; D];
            for (&id, dst) in self.ids[..k]
                .iter()
                .zip(self.scratch.scores.as_chunks_mut::<4>().0)
            {
                m.native_row(
                    id,
                    &mut w[..m.cols],
                    std::slice::from_ref(x),
                    &mut dst[id % 4..],
                );
            }
        }
        let mut best = (f32::NEG_INFINITY, 0);
        for (i, &id) in self.ids[..k].iter().enumerate() {
            let s = self.scratch.scores[4 * i + id % 4];
            if !s.is_finite() {
                return Err("nonfinite MTP survivor".into());
            }
            if s > best.0 || (s == best.0 && id < best.1) {
                best = (s, id);
            }
        }
        // Only the reranked survivors are candidates. Adjacent tile lanes
        // may be duplicated or absent from the screen entirely.
        let mass = self.ids[..k]
            .iter()
            .enumerate()
            .map(|(i, &id)| (self.scratch.scores[4 * i + id % 4] - best.0).exp())
            .sum();
        Ok((best.1 as u32, mass))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_alloc::{ACTIVE, COUNT};
    use std::{sync::atomic::Ordering::Relaxed, time::Instant};
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 32) as usize
        }
        fn gaussian(&mut self, x: &mut [f32]) {
            for pair in x.as_chunks_mut::<2>().0 {
                let r = (-2. * (((self.next() + 1) as f32) / 4294967296.).ln()).sqrt();
                let (a, b) = (self.next() as f32 * (std::f32::consts::TAU / 4294967296.)).sin_cos();
                pair[0] = a * r;
                pair[1] = b * r;
            }
        }
    }
    fn bf16(n: usize, seed: u64) -> Matrix {
        let mut m = crate::weights::bench_decay(n, D);
        m.data
            .par_chunks_mut(D * 2)
            .enumerate()
            .for_each(|(i, row)| {
                let mut w = [0.; D];
                Rng((i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)
                    ^ seed.wrapping_mul(0xd1b54a32d192ed03))
                .gaussian(&mut w);
                for (dst, v) in row.as_chunks_mut::<2>().0.iter_mut().zip(w) {
                    *dst = half::bf16::from_f32(v).to_le_bytes();
                }
            });
        m
    }
    #[test]
    fn partial_recall_and_work() {
        let n = 512;
        let m = bf16(n, 75);
        let mut x = vec![0.; D];
        Rng(35).gaussian(&mut x[..D / 2]);
        let full = m.apply(&vec![x.clone()]).pop().unwrap();
        let mut ranked: Vec<_> = (0..n).collect();
        ranked.sort_by(|&a, &b| full[b].total_cmp(&full[a]));
        let mut screen = Screen::with_rows(Rows::Partial(D / 2), n, 32);
        let (id, _) = screen.winner(&m, &x).unwrap();
        assert_eq!(id as usize, ranked[0]);
        assert_eq!(&screen.ids[..32], &ranked[..32]);
        // Native heads rescore individual rows. Compare weight elements, not wall time.
        assert!(n * (D / 2) + 32 * D < n * D);
    }

    #[test]
    #[ignore = "timed synthetic draft benchmark, run alone"]
    fn partial_benchmark() {
        let n = 8192;
        let m = bf16(n, 33);
        let mut x = vec![0.; D];
        let mut rng = Rng(37);
        let mut screen = Screen::with_rows(Rows::Partial(D / 2), n, 32);
        let mut elapsed = [Vec::new(), Vec::new()];
        let mut hits = [0usize; 2];
        for i in 0..33 {
            rng.gaussian(&mut x);
            let start = Instant::now();
            let full = m.project(
                &q8::Shared::new(std::slice::from_ref(&x)),
                n,
                &mut Default::default(),
            );
            let baseline = start.elapsed();
            let start = Instant::now();
            let (id, _) = screen.winner(&m, &x).unwrap();
            let partial = start.elapsed();
            if i == 0 {
                continue;
            }
            elapsed[0].push(baseline);
            elapsed[1].push(partial);
            hits[0] += usize::from(check(&screen, &full[0], id));
            let mut ranked: Vec<_> = (0..n).collect();
            ranked.select_nth_unstable_by(32, |&a, &b| full[0][b].total_cmp(&full[0][a]));
            hits[1] += screen.ids[..32]
                .iter()
                .filter(|id| ranked[..32].contains(id))
                .count();
        }
        let [dense, partial] = elapsed.map(|mut v| {
            v.sort();
            v[16].as_secs_f64()
        });
        eprintln!(
            "synthetic BF16, n={n}, top1={}/32 top32={}/1024, median speedup={:.3}x",
            hits[0],
            hits[1],
            dense / partial
        );
    }

    #[test]
    fn simd_parity() {
        let mut state = 37u32;
        let mut next = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state as i32 >> 16) as f32 / 4096.
        };
        let mut hash = 0u64;
        for _ in 0..128 {
            let row: [Block; N] =
                std::array::from_fn(|_| Block::pack(&std::array::from_fn(|_| next())));
            let q: [Query; N] = std::array::from_fn(|_| prepare(&std::array::from_fn(|_| next())));
            let mut expected = 0.;
            for (b, x) in row.iter().zip(&q) {
                let dot = scalar(b, x);
                // SAFETY: each call checks the instruction set before dispatch.
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") {
                    assert_eq!(unsafe { avx(b, x) }, dot);
                }
                #[cfg(target_arch = "aarch64")]
                if std::arch::is_aarch64_feature_detected!("neon") {
                    assert_eq!(unsafe { neon(b, x) }, dot);
                }
                expected += dot as f32 * (x.scale * 0.5 * b.scale());
                hash = hash.rotate_left(9) ^ dot as u64;
            }
            let mut out = [0.];
            scan(&[row], &q, &mut out);
            assert_eq!(out[0].to_bits(), expected.to_bits());
            hash ^= u64::from(out[0].to_bits());
        }
        assert_eq!(hash, 0x7b64ae634f9af677);
    }

    #[test]
    fn four_row_parity() {
        let mut rng = Rng(173);
        for _ in 0..16 {
            let rows: Vec<[Block; N]> = (0..15)
                .map(|_| {
                    std::array::from_fn(|_| Block {
                        bits: std::array::from_fn(|_| rng.next() as u8),
                        residual: rng.next() as u16,
                        bf16: 0x3800 + (rng.next() % 2048) as u16,
                    })
                })
                .collect();
            let q = std::array::from_fn(|_| {
                let mut x = [0.; 64];
                rng.gaussian(&mut x);
                prepare(&x)
            });
            let mut expected = [0.; 15];
            // SAFETY: portable uses no target-specific instructions.
            unsafe { portable(&rows, &q, &mut expected) };
            for n in 0..=15 {
                let mut out = [f32::NAN; 16];
                scan(&rows, &q, &mut out[..n]);
                assert_eq!(
                    &out.map(f32::to_bits)[..n],
                    &expected.map(f32::to_bits)[..n]
                );
                assert!(out[n].is_nan());
            }
        }
    }

    #[test]
    fn coarse2_norm_breaks_sign_tie_in_last_chunk() {
        // All rows have identical signs, only the last row has twice the norm.
        let n = 260;
        let mut m = crate::weights::bench_decay(n, D);
        for (i, row) in m.data.as_chunks_mut::<{ 2 * D }>().0.iter_mut().enumerate() {
            let w = if i + 1 == n { 2. } else { 1. };
            for dst in row.as_chunks_mut::<2>().0 {
                dst.copy_from_slice(&half::bf16::from_f32(w).to_le_bytes());
            }
        }
        let mut screen = Screen::new_coarse(&m, COARSE_K);
        let (id, mass) = screen.winner(&m, &vec![1.; D]).unwrap();
        assert_eq!(id as usize, n - 1);
        assert_eq!(mass, 1.);
        assert!(screen.ids[1..COARSE_K].iter().copied().eq(0..COARSE_K - 1));
    }

    #[test]
    fn production_survivors() {
        exercise_formats(false);
    }

    #[test]
    #[ignore = "process-wide allocation counter, run alone"]
    fn allocation_probe() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| exercise_formats(true));
    }

    fn exercise_formats(probe: bool) {
        let n = 260;
        let mut rng = Rng(55);
        let mut x = vec![0.; D];
        rng.gaussian(&mut x);
        for policy in [
            MatrixPolicy::Native,
            MatrixPolicy::PeakQ8,
            MatrixPolicy::Rotated,
            MatrixPolicy::Q5Had,
        ] {
            let mut m = bf16(n, 21);
            m.policy = policy;
            match policy {
                MatrixPolicy::Native => {}
                MatrixPolicy::PeakQ8 => {
                    m.packed = q8::pack(&m.data, D).unwrap();
                    m.data.clear();
                }
                MatrixPolicy::Rotated | MatrixPolicy::Q5Had => {
                    let five = policy == MatrixPolicy::Q5Had;
                    let stride = D / 32
                        * if five {
                            crate::q5::BYTES
                        } else {
                            crate::q4::BYTES
                        };
                    let mut data = vec![0; n * stride];
                    for (i, dst) in data.chunks_exact_mut(stride).enumerate() {
                        let mut w = [0.; D];
                        m.row(i, &mut w);
                        if five {
                            crate::q5::pack_row(&mut w, dst).unwrap()
                        } else {
                            crate::q4::pack_row(&mut w, dst).unwrap()
                        }
                    }
                    if five {
                        crate::q5::interleave(&mut data, D)
                    } else {
                        crate::q4::interleave(&mut data, D)
                    }
                    m.data = data;
                }
            }
            let full = m.project(
                &q8::Shared::new(std::slice::from_ref(&x)),
                n,
                &mut Default::default(),
            );
            let mut partial = Screen::with_rows(Rows::Partial(D / 2), n, 32);
            let (id, _) = partial.winner(&m, &x).unwrap();
            check(&partial, &full[0], id);
            for (k, coarse) in [(8, false), (128, false), (256, false), (128, true)] {
                let mut screen = if coarse {
                    Screen::new_coarse(&m, k)
                } else {
                    Screen::new(&m, n, k)
                };
                let (id, mass) = screen.winner(&m, &x).unwrap();
                let expected: f32 = screen.ids[..k]
                    .iter()
                    .map(|&j| (full[0][j] - full[0][id as usize]).exp())
                    .sum();
                assert_eq!(mass.to_bits(), expected.to_bits());
                if probe {
                    COUNT.store(0, Relaxed);
                    ACTIVE.store(true, Relaxed);
                    for _ in 0..64 {
                        assert_eq!(screen.winner(&m, &x).unwrap(), (id, mass));
                    }
                    ACTIVE.store(false, Relaxed);
                    assert_eq!(COUNT.load(Relaxed), 0);
                }
                let hit = check(&screen, &full[0], id);
                if k >= 128 && !coarse {
                    assert!(hit);
                }
                assert_eq!(screen.winner(&m, &vec![0.; D]).unwrap(), (0, k as f32));
                assert!(screen.ids[..k].iter().copied().eq(0..k));
            }
        }
    }
    fn check(screen: &Screen, full: &[f32], id: u32) -> bool {
        for (i, &j) in screen.ids[..screen.scratch.scores.len() / 4]
            .iter()
            .enumerate()
        {
            assert_eq!(
                full[j].to_bits(),
                screen.scratch.scores[4 * i + j % 4].to_bits()
            );
        }
        let mut best = 0;
        for i in 1..full.len() {
            if full[i] > full[best] {
                best = i;
            }
        }
        id as usize == best
    }
    #[test]
    #[ignore = "full BF16 benchmark, run alone in release mode"]
    fn benchmark() {
        // Production calls the draft head from inside the resident decode
        // pool. Enter once, outside the probe, to exclude external job injection.
        rayon::ThreadPoolBuilder::new()
            .build()
            .unwrap()
            .install(run_benchmark);
    }

    #[test]
    #[ignore = "full 262K BF16 head, run alone with optimizations"]
    fn coarse2_benchmark() {
        rayon::ThreadPoolBuilder::new()
            .build()
            .unwrap()
            .install(|| {
                let n = crate::NANO.vocab;
                let m = bf16(n, 37);
                let mut lloyd = Screen::new(&m, n, COARSE_K);
                let mut coarse = Screen::new_coarse(&m, COARSE_K);
                let mut rng = Rng(37);
                let mut x = vec![0.; D];
                m.row(n - 1, &mut x);
                assert_eq!(coarse.winner(&m, &x).unwrap().0 as usize, n - 1);
                let mut times = [0.; 3];
                let mut hits = [0; 2];
                const RUNS: usize = 64;
                for i in 0..=RUNS {
                    rng.gaussian(&mut x);
                    let start = Instant::now();
                    let full = m.project(
                        &q8::Shared::new(std::slice::from_ref(&x)),
                        n,
                        &mut Default::default(),
                    );
                    if i > 0 {
                        times[0] += start.elapsed().as_secs_f64();
                    }
                    for (j, screen) in [&mut lloyd, &mut coarse].into_iter().enumerate() {
                        let start = Instant::now();
                        let (id, _) = screen.winner(&m, &x).unwrap();
                        let elapsed = start.elapsed().as_secs_f64();
                        let hit = check(screen, &full[0], id);
                        if i > 0 {
                            times[j + 1] += elapsed;
                            hits[j] += usize::from(hit);
                        }
                    }
                }
                eprintln!(
                    "threads={} runs={RUNS} full/lloyd/coarse2 ms={:?} hits={hits:?}",
                    rayon::current_num_threads(),
                    times.map(|s| s * 1000. / RUNS as f64)
                );
            });
    }

    fn run_benchmark() {
        let n = 262144;
        for seed in [37, 38] {
            let m = bf16(n, seed);
            let mut screen = Screen::new(&m, n, 128);
            let mut rng = Rng(seed);
            let mut x = vec![0.; D];
            screen.winner(&m, &x).unwrap();
            for case in 0..3 {
                let (mut hits, mut exact, mut proxy) = (0, 0., 0.);
                COUNT.store(0, Relaxed);
                for _ in 0..256 {
                    rng.gaussian(&mut x);
                    if case == 1 {
                        for _ in 0..8 {
                            x[rng.next() % D] *= 32.;
                        }
                    }
                    if case == 2 {
                        let first = rng.next() % (n - 15);
                        for i in 0..16 {
                            let mut w = [0.; D];
                            m.row(first + i, &mut w);
                            let strength = (8. - 1.5 * ((i + 1) as f32).ln()) / (D as f32).sqrt();
                            for (v, a) in x.iter_mut().zip(w) {
                                *v += strength * a;
                            }
                        }
                    }
                    let start = Instant::now();
                    let full = m.project(
                        &q8::Shared::new(std::slice::from_ref(&x)),
                        n,
                        &mut Default::default(),
                    );
                    exact += start.elapsed().as_secs_f64();
                    let start = Instant::now();
                    ACTIVE.store(true, Relaxed);
                    let (id, _) = screen.winner(&m, &x).unwrap();
                    ACTIVE.store(false, Relaxed);
                    proxy += start.elapsed().as_secs_f64();
                    hits += usize::from(check(&screen, &full[0], id));
                }
                assert_eq!(COUNT.load(Relaxed), 0);
                eprintln!("seed={seed} case={case} hits={hits}/256 full={exact} proxy={proxy} speed={} alloc={}",exact/proxy,COUNT.load(Relaxed));
            }
        }
    }
}
