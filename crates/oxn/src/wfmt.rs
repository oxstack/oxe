//! Weight formats of the accelerator linears.
//!
//! `W8`: int8 codes and one half scale per 32 codes in 1152-byte records (`GF_W8`, `tiles::pack_w8_strip`).
//! `Fp16`: each weight as one binary16 element of a 2048-byte tile (no `GF_W8`), the value
//! `f32_to_half(half_to_f32(d) * q)`. Both hold the same Q8_0 values; fp16 rounds `scale * q` to half.
//!
//! A strip is the kc/32 tiles (or records) of one output tile (32 rows) and one K chunk of kc columns.
//! A blob is a run of strips of consecutive output tiles, strip i holding output tile ot0 + i.

use crate::tiles::{self, TILE, TILE_BYTES};
use crate::{
    moe_strip32_bytes, w8a8_kblk_col_bytes, w8a8_weight_bytes, GF_LUT4_IQ3_S, GF_LUT4_IQ3_XXS,
    GF_LUT4_IQ4_XS, GF_Q4K, GF_Q5K, GF_Q6K, GF_W8, MOE_KIND_LUT4_IQ3_S, MOE_KIND_LUT4_IQ3_XXS,
    MOE_KIND_LUT4_IQ4_XS, MOE_KIND_Q4K_8X8, MOE_KIND_Q5K_8X8, MOE_KIND_Q6K_8X8, MOE_KIND_W4A8,
    W8A8_MAX_K_BLK, W8A8_WT_TILE_BYTES,
};

/// Bytes of one W8 record (1024 codes, then 32 half scales).
const W8_RECORD_BYTES: usize = 1152;
const W8_SCALE_OFF: usize = 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WFmt {
    #[default]
    W8,
    Fp16,
}

impl WFmt {
    /// Bytes of one strip: one output tile (32 rows) x `kc` columns.
    pub fn strip_bytes(self, kc: usize) -> usize {
        match self {
            WFmt::W8 => tiles::w8_strip_bytes(kc),
            WFmt::Fp16 => (kc / TILE)
                .checked_mul(TILE_BYTES)
                .expect("wfmt: fp16 strip size overflow"),
        }
    }

    /// The GEMM flags that select this format for the weight operand.
    pub fn gemm_flag(self) -> u32 {
        match self {
            WFmt::W8 => GF_W8,
            WFmt::Fp16 => 0,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            WFmt::W8 => "w8",
            WFmt::Fp16 => "fp16",
        }
    }
}

/// Extended dense weight format for Wave 5 Hexagon v73 kernels:
/// supports `W8`, `Fp16`, native quantized dense GEMM (`Q4K`/`Q5K`/`Q6K`/`LUT4` directly inside
/// `OXN_OP_GEMM`), and 45 TOPS INT8×INT8 HMX (`W8A8` via `OXN_OP_GEMM_W8A8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseWFmt {
    W8,
    Fp16,
    Q4K,
    Q5K,
    Q6K,
    Lut4Iq4Xs,
    Lut4Iq3S,
    Lut4Iq3Xxs,
    W4A8 {
        k_blk: u32,
    },
    W8A8 {
        k_blk: u32,
        fwht64: bool,
        two_pass: bool,
    },
}

impl From<WFmt> for DenseWFmt {
    #[inline]
    fn from(f: WFmt) -> Self {
        match f {
            WFmt::W8 => DenseWFmt::W8,
            WFmt::Fp16 => DenseWFmt::Fp16,
        }
    }
}

impl DenseWFmt {
    /// Bytes for one 32-row output strip across `kc` reduction columns.
    /// For `W8A8`, `kc` must be a multiple of `k_blk`; for native quant formats, `kc % 256 == 0`.
    #[expect(clippy::manual_is_multiple_of)]
    pub fn strip_bytes(self, kc: usize) -> usize {
        match self {
            DenseWFmt::W8 => WFmt::W8.strip_bytes(kc),
            DenseWFmt::Fp16 => WFmt::Fp16.strip_bytes(kc),
            DenseWFmt::Q4K => moe_strip32_bytes(MOE_KIND_Q4K_8X8, kc as u32) as usize,
            DenseWFmt::Q5K => moe_strip32_bytes(MOE_KIND_Q5K_8X8, kc as u32) as usize,
            DenseWFmt::Q6K => moe_strip32_bytes(MOE_KIND_Q6K_8X8, kc as u32) as usize,
            DenseWFmt::Lut4Iq4Xs => moe_strip32_bytes(MOE_KIND_LUT4_IQ4_XS, kc as u32) as usize,
            DenseWFmt::Lut4Iq3S => moe_strip32_bytes(MOE_KIND_LUT4_IQ3_S, kc as u32) as usize,
            DenseWFmt::Lut4Iq3Xxs => moe_strip32_bytes(MOE_KIND_LUT4_IQ3_XXS, kc as u32) as usize,
            DenseWFmt::W4A8 { k_blk } => {
                assert!(matches!(k_blk, 64 | 128) && kc.is_multiple_of(k_blk as usize));
                (kc / k_blk as usize)
                    .checked_mul(crate::w4a8_kblk_col_bytes(k_blk))
                    .expect("W4 strip overflow")
            }
            DenseWFmt::W8A8 { k_blk, .. } => {
                assert!(
                    k_blk > 0 && k_blk % 64 == 0 && kc % k_blk as usize == 0,
                    "DenseWFmt::W8A8: kc={kc} not divisible by k_blk={k_blk}"
                );
                (kc / k_blk as usize)
                    .checked_mul(w8a8_kblk_col_bytes(k_blk))
                    .expect("wfmt: w8a8 strip size overflow")
            }
        }
    }

    /// `OXN_GF_*` weight-format flag for `OXN_OP_GEMM` (0 for `Fp16` and `W8A8`).
    pub const fn gemm_flag(self) -> u32 {
        match self {
            DenseWFmt::W8 => GF_W8,
            DenseWFmt::Fp16 => 0,
            DenseWFmt::Q4K => GF_Q4K,
            DenseWFmt::Q5K => GF_Q5K,
            DenseWFmt::Q6K => GF_Q6K,
            DenseWFmt::Lut4Iq4Xs => GF_LUT4_IQ4_XS,
            DenseWFmt::Lut4Iq3S => GF_LUT4_IQ3_S,
            DenseWFmt::Lut4Iq3Xxs => GF_LUT4_IQ3_XXS,
            DenseWFmt::W4A8 { .. } | DenseWFmt::W8A8 { .. } => 0,
        }
    }

    /// Corresponding `MOE_KIND_*` constant for native 4/5/6-bit formats.
    pub const fn moe_kind(self) -> Option<u32> {
        match self {
            DenseWFmt::Q4K => Some(MOE_KIND_Q4K_8X8),
            DenseWFmt::Q5K => Some(MOE_KIND_Q5K_8X8),
            DenseWFmt::Q6K => Some(MOE_KIND_Q6K_8X8),
            DenseWFmt::Lut4Iq4Xs => Some(MOE_KIND_LUT4_IQ4_XS),
            DenseWFmt::Lut4Iq3S => Some(MOE_KIND_LUT4_IQ3_S),
            DenseWFmt::Lut4Iq3Xxs => Some(MOE_KIND_LUT4_IQ3_XXS),
            DenseWFmt::W8 | DenseWFmt::Fp16 | DenseWFmt::W4A8 { .. } | DenseWFmt::W8A8 { .. } => {
                None
            }
        }
    }

    pub const fn is_native_quant(self) -> bool {
        self.moe_kind().is_some()
    }

    pub const fn is_w8a8(self) -> bool {
        matches!(self, DenseWFmt::W4A8 { .. } | DenseWFmt::W8A8 { .. })
    }

    pub const fn name(self) -> &'static str {
        match self {
            DenseWFmt::W8 => "w8",
            DenseWFmt::Fp16 => "fp16",
            DenseWFmt::Q4K => "q4_k",
            DenseWFmt::Q5K => "q5_k",
            DenseWFmt::Q6K => "q6_k",
            DenseWFmt::Lut4Iq4Xs => "iq4_xs",
            DenseWFmt::Lut4Iq3S => "iq3_s",
            DenseWFmt::Lut4Iq3Xxs => "iq3_xxs",
            DenseWFmt::W4A8 { .. } => "w4a8",
            DenseWFmt::W8A8 { .. } => "w8a8",
        }
    }
}

/// Opt-in / auto selector for `OXN_OP_GEMM_W8A8` controlled by `OXN_W8A8`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W8a8Mode {
    /// Disabled (default): keep W8/FP16 HMX untouched.
    Off,
    /// Enable W8A8 when the DSP skeleton advertises `CAP_GEMM_W8A8` and dimensions are compatible.
    Auto,
    /// Explicitly enabled (`OXN_W8A8=1`/`on`/`true`/`2pass`/`3pass`).
    On,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W8a8Config {
    pub mode: W8a8Mode,
    pub k_blk: u32,
    pub fwht64: bool,
    pub two_pass: bool,
}

impl Default for W8a8Config {
    fn default() -> Self {
        Self {
            mode: W8a8Mode::Off,
            k_blk: 512,
            fwht64: true,
            two_pass: false,
        }
    }
}

impl W8a8Config {
    /// Safe wrap-impossible 3-pass exact 24-bit W8A8 (`±8,388,608 > 512 * 127^2`),
    /// with FWHT-64 rotation and `k_blk = 512`.
    pub const fn safe_auto() -> Self {
        Self {
            mode: W8a8Mode::Auto,
            k_blk: 512,
            fwht64: true,
            two_pass: false,
        }
    }
}

/// Parse `OXN_W8A8` (opt-in; default `Off` so callers opt in explicitly or via `*_default_safe`):
///   - unset / `""` / `0` / `off` / `false`: `Off`
///   - `auto`: `Auto` (FWHT64 + 3-pass exact 24-bit, `k_blk = 512`, 0% wrap risk)
///   - `1` / `on` / `true` / `3pass`: `On` (FWHT64 + 3-pass exact 24-bit, `k_blk = 512`)
///   - `2pass`: `On` (FWHT64 + 2-pass shifted 16-bit, `k_blk = 512`, explicit opt-in)
///   - `nofwht`: `On` (no FWHT64 + 3-pass exact 24-bit, `k_blk = 512`)
pub fn parse_w8a8_env(val: Option<&str>) -> W8a8Config {
    let mut cfg = W8a8Config::default();
    let Some(raw) = val else {
        return cfg;
    };
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "" | "0" | "off" | "false" => cfg.mode = W8a8Mode::Off,
        "auto" => {
            cfg.mode = W8a8Mode::Auto;
            cfg.two_pass = false;
        }
        "1" | "on" | "true" | "3pass" => {
            cfg.mode = W8a8Mode::On;
            cfg.two_pass = false;
        }
        "2pass" => {
            cfg.mode = W8a8Mode::On;
            cfg.two_pass = true;
        }
        "nofwht" => {
            cfg.mode = W8a8Mode::On;
            cfg.fwht64 = false;
            cfg.two_pass = false;
        }
        _ => cfg.mode = W8a8Mode::Off,
    }
    cfg
}

static W8A8_OVERRIDE: std::sync::OnceLock<W8a8Config> = std::sync::OnceLock::new();

pub fn set_w8a8_override(value: W8a8Config) {
    let _ = W8A8_OVERRIDE.set(value);
}

pub fn w8a8_override() -> Option<W8a8Config> {
    W8A8_OVERRIDE.get().copied()
}

pub fn w8a8_env_config() -> W8a8Config {
    if let Some(value) = w8a8_override() {
        return value;
    }
    let val = std::env::var("OXN_W8A8").ok();
    parse_w8a8_env(val.as_deref())
}

/// Resolve `OXN_W8A8` for model-level safe auto-enable: defaults to [`W8a8Config::safe_auto`]
/// (3-pass exact 24-bit + FWHT64 + `k_blk = 512`) when `OXN_W8A8` is unset or empty, while
/// strictly respecting the `OXN_W8A8=0|off|false` kill-switch and any explicit mode override.
pub fn parse_w8a8_env_default_safe(val: Option<&str>) -> W8a8Config {
    match val.map(str::trim) {
        None | Some("") => W8a8Config::safe_auto(),
        Some(s) => parse_w8a8_env(Some(s)),
    }
}

pub fn w8a8_env_config_default_safe() -> W8a8Config {
    if let Some(value) = w8a8_override() {
        return value;
    }
    let val = std::env::var("OXN_W8A8").ok();
    parse_w8a8_env_default_safe(val.as_deref())
}

/// Opt-in selector for Wave 12 Coarse-Scale `W4A8` MoE (`OXN_MOE_W_W4A8`) controlled by `OXN_W4A8_MOE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum W4a8MoeMode {
    /// Disabled (default): keep lossless `:strict` Wave 11A `Q4_K`/`Q5_K`/`Q6_K` MoE untouched.
    #[default]
    Off,
    /// Enable W4A8 MoE when the DSP skeleton advertises `CAP_W4A8_MOE` and shapes are compatible.
    Auto,
    /// Explicitly enabled (`OXN_W4A8_MOE=1|on|true`).
    On,
}

/// Parse `OXN_W4A8_MOE`:
///   - unset / `""` / `0` / `off` / `false`: `Off`
///   - `auto`: `Auto`
///   - `1` / `on` / `true`: `On`
pub fn parse_w4a8_moe_env(val: Option<&str>) -> W4a8MoeMode {
    let Some(raw) = val else {
        return W4a8MoeMode::Off;
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => W4a8MoeMode::Auto,
        "1" | "on" | "true" => W4a8MoeMode::On,
        _ => W4a8MoeMode::Off,
    }
}

static W4A8_MOE_OVERRIDE: std::sync::OnceLock<W4a8MoeMode> = std::sync::OnceLock::new();

pub fn set_w4a8_moe_override(value: W4a8MoeMode) {
    let _ = W4A8_MOE_OVERRIDE.set(value);
}

pub fn w4a8_moe_override() -> Option<W4a8MoeMode> {
    W4A8_MOE_OVERRIDE.get().copied()
}

pub fn w4a8_moe_env_mode() -> W4a8MoeMode {
    if let Some(value) = w4a8_moe_override() {
        return value;
    }
    let val = std::env::var("OXN_W4A8_MOE").ok();
    parse_w4a8_moe_env(val.as_deref())
}

/// Quantize one row `src` (`len == k`) to MSE-optimal symmetric 4-bit `q in [-7, +7]` with one
/// coarse FP32 scale across all `k` elements, writing into one 32-row `OXN_MOE_W_W4A8` strip
/// (`strip.len() == (k/32)*512 + 256`) at row lane `nl in 0..32`.
#[expect(clippy::manual_is_multiple_of)]
pub fn pack_moe_w4a8_strip_row(strip: &mut [u8], nl: usize, src: &[f32], k: usize) {
    debug_assert!(nl < TILE);
    debug_assert!(k > 0 && k % 64 == 0);
    debug_assert_eq!(src.len(), k);
    let nkt = k / TILE;
    let nib_bytes = nkt * 512;
    debug_assert_eq!(strip.len(), nib_bytes + 256);

    let mut amax = 0f32;
    let mut sum_sq = 0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
        sum_sq += v * v;
    }
    if amax <= 1e-30 {
        strip[nib_bytes + nl * 4..nib_bytes + (nl + 1) * 4].copy_from_slice(&0f32.to_le_bytes());
        strip[nib_bytes + 128 + nl * 4..nib_bytes + 128 + (nl + 1) * 4]
            .copy_from_slice(&0i32.to_le_bytes());
        // Write neutral zero (q = 0 -> offset-binary nibble 8) into every lane of row `nl`.
        for kt in 0..nkt {
            let tile = &mut strip[kt * 512..(kt + 1) * 512];
            for i in 0..4 {
                let base = i * 128 + nl * 4;
                for m in 0..4 {
                    tile[base + m] = 0x88;
                }
            }
        }
        return;
    }

    // Single-pass analytic Gaussian-optimal clipping (`min(amax, 2.85 * rms)` for symmetric
    // 4-bit `[-7..+7]`): ~6x faster than 5-pass scalar MSE search with virtually identical cosine.
    let rms = (sum_sq / (k as f32)).sqrt();
    let clip = amax.min((2.85f32 * rms).max(0.68f32 * amax));
    let best_scale = clip / 7.0f32;

    let inv_scale = 1.0f32 / best_scale;
    strip[nib_bytes + nl * 4..nib_bytes + (nl + 1) * 4].copy_from_slice(&best_scale.to_le_bytes());

    let mut sum_q = 0i32;
    for kt in 0..nkt {
        let tile = &mut strip[kt * 512..(kt + 1) * 512];
        let k0 = kt * TILE;
        for i in 0..4 {
            let base = i * 128 + nl * 4;
            for m in 0..4 {
                let kl_lo = i * 8 + m;
                let kl_hi = i * 8 + 4 + m;
                let q_lo = (src[k0 + kl_lo] * inv_scale).round().clamp(-7.0, 7.0) as i32;
                let q_hi = (src[k0 + kl_hi] * inv_scale).round().clamp(-7.0, 7.0) as i32;
                sum_q += q_lo + q_hi;
                let u_lo = (q_lo + 8) as u8;
                let u_hi = (q_hi + 8) as u8;
                tile[base + m] = (u_lo & 0x0f) | ((u_hi & 0x0f) << 4);
            }
        }
    }
    let bias = -128i32 * sum_q;
    strip[nib_bytes + 128 + nl * 4..nib_bytes + 128 + (nl + 1) * 4]
        .copy_from_slice(&bias.to_le_bytes());
}

/// Pack row-major FP32 matrix `w[o, k]` into Wave 12 `OXN_MOE_W_W4A8` layout
/// (`(o / 32)` strips of `(k / 32) * 512 + 256` bytes each).
#[expect(clippy::manual_is_multiple_of)]
pub fn pack_moe_w4a8_from_f32(dst: &mut [u8], w: &[f32], o: usize, k: usize) {
    assert!(o > 0 && o % TILE == 0, "w4a8_moe: o={o} not % 32");
    assert!(k > 0 && k % 64 == 0, "w4a8_moe: k={k} not % 64");
    assert_eq!(w.len(), o * k, "w4a8_moe: w len");
    let strip_b = moe_strip32_bytes(MOE_KIND_W4A8, k as u32) as usize;
    assert_eq!(dst.len(), (o / TILE) * strip_b, "w4a8_moe: dst len");
    for ot in 0..o / TILE {
        let strip = &mut dst[ot * strip_b..(ot + 1) * strip_b];
        for nl in 0..TILE {
            let row = ot * TILE + nl;
            pack_moe_w4a8_strip_row(strip, nl, &w[row * k..(row + 1) * k], k);
        }
    }
}

/// Preserve the Q4_K affine grid. Q5_K matrices use a fitted 16-level
/// grid per group. A strip holds one 640- or 768-byte record per K tile followed
/// by the FP32 row scales and the exact -128 * sum(expanded) corrections.
pub fn pack_moe_grouped_from_q45k_8x8(dst: &mut [u8], src: &[u8], o: usize, k: usize, is_q5: bool) {
    assert!(o <= 4096 && k <= 4096);
    pack_q45k_rows(dst, src, o, k, is_q5, true);
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod grouped;

/// Stream a native matrix to a grouped HMX bank. Keep the iterative fit
/// available for reference measurements and resident verify mirrors.
pub fn pack_moe_grouped_direct(dst: &mut [u8], src: &[u8], o: usize, k: usize, is_q5: bool) {
    assert!((1..=4096).contains(&o) && o.is_multiple_of(32));
    assert!((1..=4096).contains(&k) && k.is_multiple_of(256));
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: this branch is compiled only for NEON targets.
    unsafe {
        if is_q5 {
            grouped::pack::<true>(dst, src, o, k);
        } else {
            grouped::pack::<false>(dst, src, o, k);
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    pack_moe_grouped_from_q45k_8x8(dst, src, o, k, is_q5);
}

fn fit_grid(group: &[f32]) -> (f32, f32) {
    let mut base = group.iter().copied().fold(f32::INFINITY, f32::min);
    let high = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut scale = (high - base) / 15.;
    let n = group.len() as f32;
    // Refit the 16 levels to the occupied Q5 codes.
    for _ in 0..2 {
        if scale == 0. {
            break;
        }
        let (mut sx, mut sy, mut sxx, mut sxy) = (0., 0., 0., 0.);
        for &y in group {
            let x = ((y - base) / scale).round().clamp(0., 15.);
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        }
        let det = n * sxx - sx * sx;
        if det <= 0. {
            break;
        }
        scale = (n * sxy - sx * sy) / det;
        base = (sy - scale * sx) / n;
    }
    (scale, base)
}

/// HVX multiplies and adds in halfwords before the rounded saturating shift.
/// Use the same arithmetic for the scalar bias and the emulator's dot product.
#[inline]
pub(crate) fn expand_q7(q: u8, mult: i16, offset: i16) -> i8 {
    let affine = i16::from(q).wrapping_mul(mult).wrapping_add(offset);
    ((i32::from(affine) + 64) >> 7).clamp(-128, 127) as i8
}

fn pack_grouped_row(strip: &mut [u8], lane: usize, row: &[f32], grid: &[(f32, f32)], fit: bool) {
    let peak = row.iter().fold(0f32, |m, v| m.max(v.abs()));
    let unit = peak / 127.;
    let to_fixed = if unit > 0. { 128. / unit } else { 0. };
    let mut sum = 0i32;
    let size = crate::moe_w4_group(row.len() as u32) as usize;
    let bytes = 512 + 128 * (32 / size);
    for ((tile, group), &(scale, base)) in strip
        .chunks_exact_mut(bytes)
        .zip(row.as_chunks::<32>().0)
        .zip(grid)
    {
        for (part, values) in group.chunks_exact(size).enumerate() {
            let (scale, base) = if fit { fit_grid(values) } else { (scale, base) };
            let mult = (scale * to_fixed).round().clamp(-32768.0, 32767.0) as i16;
            let offset = (base * to_fixed).round().clamp(-32768.0, 32767.0) as i16;
            let meta = 512 + 128 * part + 2 * lane;
            tile[meta..meta + 2].copy_from_slice(&mult.to_le_bytes());
            tile[meta + 64..meta + 66].copy_from_slice(&offset.to_le_bytes());
            for (j, &v) in values.iter().enumerate() {
                let i = j + part * size;
                let q = if scale > 0. {
                    ((v - base) / scale).round().clamp(0., 15.) as u8
                } else {
                    0
                };
                let at = (i / 8) * 128 + 4 * lane + i % 4;
                if i & 4 == 0 {
                    tile[at] = q;
                } else {
                    tile[at] |= q << 4;
                }
                sum += i32::from(expand_q7(q, mult, offset));
            }
        }
    }
    let end = strip.len() - 256 + lane * 4;
    strip[end..end + 4].copy_from_slice(&unit.to_le_bytes());
    strip[end + 128..end + 132].copy_from_slice(&(-128 * sum).to_le_bytes());
}

/// Pack one native `block_q4_Kx8` (`is_q5 = false`) or `block_q5_Kx8` (`is_q5 = true`) matrix
/// `[o, k]` (`o % 32 == 0, k % 256 == 0`) directly into Wave 12 `OXN_MOE_W_W4A8` layout,
/// dequantizing 1 row at a time with `O(k)` stack scratch.
pub fn pack_moe_w4a8_from_q45k_8x8(dst: &mut [u8], src: &[u8], o: usize, k: usize, is_q5: bool) {
    pack_q45k_rows(dst, src, o, k, is_q5, false);
}

fn pack_q45k_rows(dst: &mut [u8], src: &[u8], o: usize, k: usize, is_q5: bool, grouped: bool) {
    assert!(o > 0 && o.is_multiple_of(TILE));
    assert!(k > 0 && k.is_multiple_of(256));
    let blk_bytes = if is_q5 { 1408usize } else { 1152usize };
    let nb = k / 256;
    let src_strip_b = 4 * nb * blk_bytes;
    let kind = if grouped {
        crate::MOE_KIND_W4A8_GROUPED
    } else {
        MOE_KIND_W4A8
    };
    let dst_strip_b = moe_strip32_bytes(kind, k as u32) as usize;
    let mut grid = vec![(0., 0.); if grouped { k / 32 } else { 0 }];
    assert_eq!(src.len(), (o / TILE) * src_strip_b);
    assert_eq!(dst.len(), (o / TILE) * dst_strip_b);
    let qs_base = if is_q5 { 384usize } else { 128usize };
    let mut row_f32 = vec![0f32; k];

    for ot in 0..o / TILE {
        let sstrip = &src[ot * src_strip_b..(ot + 1) * src_strip_b];
        let dstrip = &mut dst[ot * dst_strip_b..(ot + 1) * dst_strip_b];
        for g in 0..4 {
            for j in 0..8 {
                for kb in 0..nb {
                    let b = &sstrip[(g * nb + kb) * blk_bytes..(g * nb + kb + 1) * blk_bytes];
                    let d = tiles::half_to_f32(u16::from_le_bytes([b[2 * j], b[2 * j + 1]]));
                    let dmin =
                        tiles::half_to_f32(u16::from_le_bytes([b[16 + 2 * j], b[16 + 2 * j + 1]]));
                    for ib in 0..8 {
                        let sc = &b[32 + 12 * ib..32 + 12 * ib + 12];
                        let c = j & 3;
                        let sv = if j < 4 {
                            (sc[c] & 63) as u32
                        } else {
                            ((sc[8 + c] & 15) | ((sc[c] >> 6) << 4)) as u32
                        };
                        let mv = if j < 4 {
                            (sc[4 + c] & 63) as u32
                        } else {
                            ((sc[8 + c] >> 4) | ((sc[4 + c] >> 6) << 4)) as u32
                        };
                        let scale = d * sv as f32;
                        let minv = dmin * mv as f32;
                        if grouped {
                            grid[kb * 8 + ib] = (scale, -minv);
                        }
                        let sb = ib >> 1;
                        let hi_nib = (ib & 1) != 0;
                        let out_base = kb * 256 + ib * 32;
                        for kl in 0..32 {
                            let chunk = kl >> 3;
                            let pos = kl & 7;
                            let qbyte = b[qs_base + sb * 256 + chunk * 64 + j * 8 + pos];
                            let mut q = if hi_nib { qbyte >> 4 } else { qbyte & 0x0f } as u32;
                            if is_q5 {
                                let hbyte = b[128 + chunk * 64 + j * 8 + pos];
                                q |= (((hbyte >> ib) & 1) as u32) << 4;
                            }
                            row_f32[out_base + kl] = scale * q as f32 - minv;
                        }
                    }
                }
                if grouped {
                    pack_grouped_row(dstrip, g * 8 + j, &row_f32, &grid, is_q5);
                } else {
                    pack_moe_w4a8_strip_row(dstrip, g * 8 + j, &row_f32, k);
                }
            }
        }
    }
}

/// Pack one native `block_q6_Kx8` matrix `[o, k]` directly into Wave 12 `OXN_MOE_W_W4A8` layout.
#[expect(clippy::manual_is_multiple_of)]
pub fn pack_moe_w4a8_from_q6k_8x8(dst: &mut [u8], src: &[u8], o: usize, k: usize) {
    const BLK_BYTES: usize = 1680;
    assert!(o > 0 && o % TILE == 0);
    assert!(k > 0 && k % 256 == 0);
    let nb = k / 256;
    let src_strip_b = 4 * nb * BLK_BYTES;
    let dst_strip_b = moe_strip32_bytes(MOE_KIND_W4A8, k as u32) as usize;
    assert_eq!(src.len(), (o / TILE) * src_strip_b);
    assert_eq!(dst.len(), (o / TILE) * dst_strip_b);
    let mut row_f32 = vec![0f32; k];

    for ot in 0..o / TILE {
        let sstrip = &src[ot * src_strip_b..(ot + 1) * src_strip_b];
        let dstrip = &mut dst[ot * dst_strip_b..(ot + 1) * dst_strip_b];
        for g in 0..4 {
            for j in 0..8 {
                for kb in 0..nb {
                    let b = &sstrip[(g * nb + kb) * BLK_BYTES..(g * nb + kb + 1) * BLK_BYTES];
                    let d = tiles::half_to_f32(u16::from_le_bytes([b[2 * j], b[2 * j + 1]]));
                    for k_in_blk in 0..256 {
                        let sb16 = k_in_blk >> 4;
                        let sc = b[16 + sb16 * 8 + j] as i8;
                        let half = k_in_blk >> 7;
                        let kh = k_in_blk & 127;
                        let q = kh >> 5;
                        let kl = kh & 31;
                        let chunk = kl >> 3;
                        let pos = kl & 7;
                        let ql_off = 144 + half * 512 + (q & 1) * 256 + chunk * 64 + j * 8 + pos;
                        let qh_off = 1168 + half * 256 + chunk * 64 + j * 8 + pos;
                        let lo4 = if (q & 2) != 0 {
                            b[ql_off] >> 4
                        } else {
                            b[ql_off] & 0x0f
                        };
                        let hi2 = (b[qh_off] >> (q * 2)) & 0x03;
                        let q6 = ((hi2 << 4) | lo4) as i32 - 32;
                        row_f32[kb * 256 + k_in_blk] = d * sc as f32 * q6 as f32;
                    }
                }
                pack_moe_w4a8_strip_row(dstrip, g * 8 + j, &row_f32, k);
            }
        }
    }
}

/// Dequantize Wave 12 `OXN_MOE_W_W4A8` packed matrix `[o, k]` back into row-major `f32` (for Emu & tests).
#[expect(clippy::manual_is_multiple_of)]
pub fn deq_moe_w4a8_matrix_f32(src: &[u8], o: usize, k: usize) -> Vec<f32> {
    assert!(o > 0 && o % TILE == 0);
    assert!(k > 0 && k % 64 == 0);
    let nkt = k / TILE;
    let nib_bytes = nkt * 512;
    let strip_b = nib_bytes + 256;
    assert_eq!(src.len(), (o / TILE) * strip_b);
    let mut out = vec![0f32; o * k];
    for ot in 0..o / TILE {
        let strip = &src[ot * strip_b..(ot + 1) * strip_b];
        for nl in 0..TILE {
            let row = ot * TILE + nl;
            let scale = f32::from_le_bytes(
                strip[nib_bytes + nl * 4..nib_bytes + (nl + 1) * 4]
                    .try_into()
                    .unwrap(),
            );
            for kt in 0..nkt {
                let tile = &strip[kt * 512..(kt + 1) * 512];
                let k0 = kt * TILE;
                for i in 0..4 {
                    let base = i * 128 + nl * 4;
                    for m in 0..4 {
                        let p = tile[base + m];
                        let q_lo = (p & 0x0f) as i32 - 8;
                        let q_hi = (p >> 4) as i32 - 8;
                        out[row * k + k0 + i * 8 + m] = scale * q_lo as f32;
                        out[row * k + k0 + i * 8 + 4 + m] = scale * q_hi as f32;
                    }
                }
            }
        }
    }
    out
}

/// Byte index inside one 1024-byte W8A8 `weight.b` crouton (`kl in 0..32`, `nl in 0..32`).
/// Mirrors `oxn_w8a8_wt_byte_idx` in `npu/oxn/common/oxn_w8a8.h`.
#[inline]
pub const fn w8a8_wt_byte_idx(kl: usize, nl: usize) -> usize {
    (kl >> 2) * 128 + nl * 4 + (kl & 3)
}

/// Normalized 64-point Fast Walsh-Hadamard Transform in place (`H_64 / sqrt(64)`).
/// Orthogonal and involutory (`H * H = I`). Mirrors `oxn_w8a8_fwht64_inplace`.
pub fn fwht64_inplace(v: &mut [f32; 64]) {
    let mut h = 1usize;
    while h < 64 {
        let mut i = 0usize;
        while i < 64 {
            for j in i..i + h {
                let a = v[j];
                let b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
            i += h << 1;
        }
        h <<= 1;
    }
    for x in v.iter_mut() {
        *x *= 0.125;
    }
}

/// One symmetric group, with offset-binary nibbles paired across HVX vectors.
pub(crate) fn pack_w4a8_record_row(rec: &mut [u8], nl: usize, src: &[f32]) {
    let peak = src.iter().fold(0f32, |m, v| m.max(v.abs()));
    let scale = peak / 7.;
    let meta = src.len() * 16 + nl * 4;
    rec[meta..meta + 4].copy_from_slice(&scale.to_le_bytes());
    let mut sum = 0;
    for (k, &v) in src.iter().enumerate() {
        let q = if scale > 0. {
            (v / scale).round_ties_even().clamp(-7., 7.) as i32
        } else {
            0
        };
        sum += q;
        let idx = k / 32 * 1024 + w8a8_wt_byte_idx(k % 32, nl);
        let byte = &mut rec[idx / 256 * 128 + idx % 128];
        let shift = idx / 128 % 2 * 4;
        *byte = (*byte & !(15 << shift)) | (((q + 8) as u8) << shift);
    }
    rec[meta + 128..meta + 132].copy_from_slice(&(-128 * sum).to_le_bytes());
}

/// The scalar record writer remains the independent reference for worker output.
pub(crate) fn pack_w8a8_worker_row(
    rec: &mut [u8],
    nl: usize,
    src: &[f32; 512],
    scratch: &mut [f32; 512],
) {
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    // SAFETY: the build target enables NEON (cfg above).
    unsafe {
        pack_512_neon(rec, nl, src, scratch);
    }
    #[cfg(not(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    )))]
    pack_w8a8_record_row(rec, nl, src, 512, true, scratch);
}

/// Default Klein block. Four adjacent K values occupy one word every 128 bytes.
/// Preserve each butterfly, the normalization, and the separate multiply and
/// signed half adjustment before truncation (a fused multiply-add can change a byte).
#[cfg(all(
    target_arch = "aarch64",
    target_feature = "neon",
    target_endian = "little"
))]
#[target_feature(enable = "neon")]
fn pack_512_neon(rec: &mut [u8], nl: usize, src: &[f32; 512], scratch: &mut [f32; 512]) {
    use std::arch::aarch64::*;
    let mut peak = vdupq_n_f32(0.);
    for (input, output) in src
        .as_chunks::<64>()
        .0
        .iter()
        .zip(scratch.as_chunks_mut::<64>().0)
    {
        // Deinterleave groups of four for strides 1 and 2, then operate
        // on consecutive vectors for strides 4, 8, 16 and 32.
        let mut lanes = [vdupq_n_f32(0.); 16];
        for (x, y) in input
            .as_chunks::<16>()
            .0
            .iter()
            .zip(lanes.as_chunks_mut::<4>().0)
        {
            // SAFETY: x contains exactly 16 floats.
            let float32x4x4_t(a, b, c, d) = unsafe { vld4q_f32(x.as_ptr()) };
            let (p, q) = (vaddq_f32(a, b), vsubq_f32(a, b));
            let (r, s) = (vaddq_f32(c, d), vsubq_f32(c, d));
            let (a, b, c, d) = (
                vaddq_f32(p, r),
                vaddq_f32(q, s),
                vsubq_f32(p, r),
                vsubq_f32(q, s),
            );
            // Transpose back to consecutive lanes without a store/reload.
            let (ab, cd) = (vzip1q_f32(a, b), vzip1q_f32(c, d));
            y[0] = vcombine_f32(vget_low_f32(ab), vget_low_f32(cd));
            y[1] = vcombine_f32(vget_high_f32(ab), vget_high_f32(cd));
            let (ab, cd) = (vzip2q_f32(a, b), vzip2q_f32(c, d));
            y[2] = vcombine_f32(vget_low_f32(ab), vget_low_f32(cd));
            y[3] = vcombine_f32(vget_high_f32(ab), vget_high_f32(cd));
        }
        for stride in [1, 2, 4, 8] {
            for pair in lanes.chunks_exact_mut(2 * stride) {
                let (lo, hi) = pair.split_at_mut(stride);
                for (l, h) in lo.iter_mut().zip(hi) {
                    (*l, *h) = (vaddq_f32(*l, *h), vsubq_f32(*l, *h));
                }
            }
        }
        for (v, lane) in output.as_chunks_mut::<4>().0.iter_mut().zip(lanes) {
            // SAFETY: v contains exactly one vector.
            unsafe {
                let a = vmulq_n_f32(lane, 0.125);
                vst1q_f32(v.as_mut_ptr(), a);
                peak = vmaxnmq_f32(peak, vabsq_f32(a));
            }
        }
    }
    store_neon(rec, nl, scratch, vmaxvq_f32(peak));
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[target_feature(enable = "neon")]
pub(crate) fn pack_bf16_128(rec: &mut [u8], nl: usize, src: &[u8; 256]) -> Result<(), String> {
    use std::arch::aarch64::*;
    let mut scratch = [0f32; 128];
    let mut peak = vdupq_n_f32(0.);
    for (bytes, vals) in src
        .as_chunks::<8>()
        .0
        .iter()
        .zip(scratch.as_chunks_mut::<4>().0)
    {
        // SAFETY: exactly four BF16 values and four writable FP32 lanes.
        unsafe {
            let bits = vreinterpret_u16_u8(vld1_u8(bytes.as_ptr()));
            let v = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(bits)));
            peak = vmaxq_f32(peak, vabsq_f32(v));
            vst1q_f32(vals.as_mut_ptr(), v);
        }
    }
    let amax = vmaxvq_f32(peak);
    if !amax.is_finite() {
        return Err("npu: row contains non-finite weight".into());
    }
    store_neon(rec, nl, &scratch, amax);
    Ok(())
}

#[cfg(all(
    target_arch = "aarch64",
    target_endian = "little",
    target_feature = "neon"
))]
#[target_feature(enable = "neon")]
fn store_neon(rec: &mut [u8], nl: usize, scratch: &[f32], amax: f32) {
    use std::arch::aarch64::*;
    let inv = if amax > 0. { 127. / amax } else { 0. };
    let mut sum = vdupq_n_s32(0);
    let (tiles, meta) = rec.split_at_mut(scratch.len() * TILE);
    for (v, tile) in scratch
        .as_chunks::<4>()
        .0
        .iter()
        .zip(tiles.as_chunks_mut::<128>().0)
    {
        // SAFETY: v contains exactly four floats.
        let x = vmulq_n_f32(unsafe { vld1q_f32(v.as_ptr()) }, inv);
        let half = vbslq_f32(vcgezq_f32(x), vdupq_n_f32(0.5), vdupq_n_f32(-0.5));
        let q = vcvtq_s32_f32(vaddq_f32(x, half));
        let q = vmaxq_s32(vdupq_n_s32(-127), vminq_s32(q, vdupq_n_s32(127)));
        sum = vaddq_s32(sum, q);
        let bytes = vmovn_s16(vcombine_s16(vmovn_s32(q), vdup_n_s16(0)));
        let word = vget_lane_u32::<0>(vreinterpret_u32_s8(bytes));
        tile[nl * 4..nl * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    meta[nl * 4..nl * 4 + 4].copy_from_slice(&(amax * (1. / 127.)).to_le_bytes());
    meta[128 + nl * 4..132 + nl * 4].copy_from_slice(&(-128 * vaddvq_s32(sum)).to_le_bytes());
}

/// Pack one logical output row (`nl in 0..32`) across one `k_blk` slice (`src.len() == k_blk`)
/// into a single W8A8 record (`rec.len() == w8a8_kblk_col_bytes(k_blk as u32)`), using caller-owned
/// scratch `blk_buf` (`blk_buf.len() == k_blk`). Matches `oxn_w8a8_pack_wt_from_f32` bit-for-bit.
/// Returns the L1 norm of the quantized channel in this block.
#[expect(clippy::chunks_exact_to_as_chunks)]
pub fn pack_w8a8_record_row(
    rec: &mut [u8],
    nl: usize,
    src: &[f32],
    k_blk: usize,
    apply_fwht64: bool,
    blk_buf: &mut [f32],
) -> u32 {
    debug_assert!(nl < TILE);
    debug_assert_eq!(src.len(), k_blk);
    debug_assert_eq!(blk_buf.len(), k_blk);
    let wt_bytes = (k_blk / TILE) * W8A8_WT_TILE_BYTES;
    debug_assert_eq!(rec.len(), wt_bytes + 256);

    blk_buf.copy_from_slice(src);
    if apply_fwht64 {
        for chunk in blk_buf.chunks_exact_mut(64) {
            let arr: &mut [f32; 64] = chunk.try_into().unwrap();
            fwht64_inplace(arr);
        }
    }
    let mut amax = 0f32;
    for &val in blk_buf.iter() {
        let a = val.abs();
        if a > amax {
            amax = a;
        }
    }
    let scale = amax * (1.0f32 / 127.0f32);
    let inv_scale = if amax > 0.0 { 127.0f32 / amax } else { 0.0 };
    rec[wt_bytes + nl * 4..wt_bytes + (nl + 1) * 4].copy_from_slice(&scale.to_le_bytes());

    let mut sum = 0i32;
    let mut l1 = 0;
    for (kl_blk, &val) in blk_buf.iter().enumerate() {
        let x = val * inv_scale;
        let q = (if x >= 0.0 { x + 0.5 } else { x - 0.5 }) as i32;
        let q = q.clamp(-127, 127);
        sum += q;
        l1 += q.unsigned_abs();
        let idx = (kl_blk / TILE) * W8A8_WT_TILE_BYTES + w8a8_wt_byte_idx(kl_blk % TILE, nl);
        rec[idx] = (q as i8) as u8;
    }
    let bias = -128i32 * sum;
    rec[wt_bytes + 128 + nl * 4..wt_bytes + 128 + (nl + 1) * 4]
        .copy_from_slice(&bias.to_le_bytes());
    l1
}

/// Pack row-major FP32 weights `w[o][k]` into W8A8 HMX records (`[K/k_blk][O/32]` order,
/// matching `oxn_w8a8_pack_wt_from_f32` in `npu/oxn/common/oxn_w8a8.h` bit-for-bit).
#[expect(clippy::manual_is_multiple_of)]
pub fn pack_w8a8_from_f32(
    dst: &mut [u8],
    w: &[f32],
    o: usize,
    k: usize,
    k_blk: usize,
    apply_fwht64: bool,
) {
    assert!(o > 0 && o % TILE == 0, "w8a8: o={o} not a multiple of 32");
    assert!(
        k_blk > 0 && k_blk % 64 == 0 && k_blk <= W8A8_MAX_K_BLK as usize,
        "w8a8: bad k_blk={k_blk}"
    );
    assert!(
        k > 0 && k % k_blk == 0,
        "w8a8: k={k} not divisible by k_blk={k_blk}"
    );
    assert_eq!(w.len(), o * k, "w8a8: weight slice length");
    let total = w8a8_weight_bytes(o as u32, k as u32, k_blk as u32);
    assert_eq!(dst.len(), total, "w8a8: dst length");
    dst.fill(0);

    let nkb = k / k_blk;
    let not = o / TILE;
    let rec_bytes = w8a8_kblk_col_bytes(k_blk as u32);
    let mut blk_buf = vec![0f32; k_blk];

    for kb in 0..nkb {
        for ot in 0..not {
            let rec = &mut dst[(kb * not + ot) * rec_bytes..(kb * not + ot + 1) * rec_bytes];
            for nl in 0..TILE {
                let n = ot * TILE + nl;
                let src = &w[n * k + kb * k_blk..n * k + (kb + 1) * k_blk];
                pack_w8a8_record_row(rec, nl, src, k_blk, apply_fwht64, &mut blk_buf);
            }
        }
    }
}

/// Dequantize logical row `nl_abs` (`0..o`) of a W8A8 packed blob (`[K/k_blk][O/32]`) back to FP32
/// (in the original unrotated domain when `apply_fwht64` is true, since `FWHT64` is involutory!).
#[expect(clippy::chunks_exact_to_as_chunks)]
pub fn w8a8_dequant_row(
    blob: &[u8],
    o: usize,
    k: usize,
    k_blk: usize,
    apply_fwht64: bool,
    row: usize,
    out: &mut [f32],
) {
    assert_eq!(out.len(), k);
    let nkb = k / k_blk;
    let not = o / TILE;
    let nkt_blk = k_blk / TILE;
    let rec_bytes = w8a8_kblk_col_bytes(k_blk as u32);
    let wt_bytes = nkt_blk * W8A8_WT_TILE_BYTES;
    let ot = row / TILE;
    let nl = row % TILE;
    for kb in 0..nkb {
        let rec = &blob[(kb * not + ot) * rec_bytes..(kb * not + ot + 1) * rec_bytes];
        let scale = f32::from_le_bytes(
            rec[wt_bytes + nl * 4..wt_bytes + (nl + 1) * 4]
                .try_into()
                .unwrap(),
        );
        let dst = &mut out[kb * k_blk..(kb + 1) * k_blk];
        for (kl_blk, d) in dst.iter_mut().enumerate() {
            let idx = (kl_blk / TILE) * W8A8_WT_TILE_BYTES + w8a8_wt_byte_idx(kl_blk % TILE, nl);
            *d = scale * (rec[idx] as i8) as f32;
        }
        if apply_fwht64 {
            for chunk in dst.chunks_exact_mut(64) {
                let arr: &mut [f32; 64] = chunk.try_into().unwrap();
                fwht64_inplace(arr);
            }
        }
    }
}

#[expect(clippy::manual_is_multiple_of)]
fn check_pack(
    q8: &[u8],
    o: usize,
    k: usize,
    kc: usize,
    perm: Option<&[u32]>,
    chunk: usize,
    ot: usize,
) {
    assert!(o % TILE == 0, "wfmt: o={o} not a multiple of 32");
    assert!(k % TILE == 0, "wfmt: k={k} not a multiple of 32");
    assert!(
        kc > 0 && kc % TILE == 0 && k % kc == 0,
        "wfmt: bad kc={kc} for k={k}"
    );
    let q8_bytes = o
        .checked_mul(k / TILE)
        .and_then(|v| v.checked_mul(34))
        .expect("wfmt: q8 shape overflow");
    assert_eq!(q8.len(), q8_bytes, "wfmt: q8 length");
    if let Some(p) = perm {
        assert_eq!(p.len(), o, "wfmt: perm length");
    }
    assert!(chunk < k / kc, "wfmt: chunk {chunk} out of range");
    assert!(ot < o / TILE, "wfmt: output tile {ot} out of range");
}

/// Pack one fp16 strip: K chunk `chunk` of output tile `ot` of the Q8_0 source into `dst`, exactly
/// `WFmt::Fp16.strip_bytes(kc)` bytes. Tile `ktl` of the strip is `dst[ktl * 2048 ..]`, element (k%32, n%32)
/// at u16 index `tiles::wt_elem_idx(k % 32, n % 32)`, little-endian. Packed row n takes source row perm[n]
/// (identity if None). Every byte of `dst` is written.
#[allow(clippy::too_many_arguments)]
pub fn pack_fp16_strip(
    dst: &mut [u8],
    q8: &[u8],
    o: usize,
    k: usize,
    kc: usize,
    perm: Option<&[u32]>,
    chunk: usize,
    ot: usize,
) {
    check_pack(q8, o, k, kc, perm, chunk, ot);
    assert_eq!(
        dst.len(),
        WFmt::Fp16.strip_bytes(kc),
        "pack_fp16_strip: strip length"
    );
    let nb = k / TILE;
    let kct = kc / TILE;
    for nl in 0..TILE {
        let n = ot * TILE + nl;
        let s = match perm {
            Some(p) => p[n] as usize,
            None => n,
        };
        assert!(s < o, "wfmt: permutation row out of range");
        for ktl in 0..kct {
            let kt = chunk * kct + ktl;
            // one 34-byte Q8_0 block: half scale, then 32 int8 codes (code kl of the block is blk[2 + kl])
            let blk: &[u8; 34] = q8[(s * nb + kt) * 34..(s * nb + kt + 1) * 34]
                .try_into()
                .expect("Q8_0 block");
            let d = tiles::half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let mut prod = [0f32; TILE];
            for (p, &c) in prod.iter_mut().zip(&blk[2..]) {
                *p = d * (c as i8) as f32;
            }
            let mut h = [0u16; TILE];
            tiles::f32s_to_halfs(&prod, &mut h);
            // Element (k, n) with k = 2j + b is at u16 index j * 64 + 2 * nl + b (`wt_elem_idx`), so the
            // column pair (h[2j], h[2j + 1]) is one little-endian u32 at u16 index j * 64 + 2 * nl.
            // The checked strip size above makes the multiplication non-overflowing. Keep a
            // checked tile slice as a second bound before any raw stores.
            let tile_base = ktl * TILE_BYTES;
            let tile = &mut dst[tile_base..tile_base + TILE_BYTES];
            let base = tile.as_mut_ptr();
            for j in 0..TILE / 2 {
                let pair = (h[2 * j] as u32) | ((h[2 * j + 1] as u32) << 16);
                let off = (j * 64 + 2 * nl) * 2;
                // SAFETY: nl < 32 and j < 16 imply off + 4 <= 2048, the checked tile's length.
                // The store is unaligned-safe and writes u32 little-endian.
                unsafe { base.add(off).cast::<u32>().write_unaligned(pair.to_le()) };
            }
        }
    }
}

/// The previous element-wise fp16 strip packer, kept as the bit-exact reference for the tests.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn pack_fp16_strip_ref(
    dst: &mut [u8],
    q8: &[u8],
    o: usize,
    k: usize,
    kc: usize,
    perm: Option<&[u32]>,
    chunk: usize,
    ot: usize,
) {
    check_pack(q8, o, k, kc, perm, chunk, ot);
    assert_eq!(
        dst.len(),
        WFmt::Fp16.strip_bytes(kc),
        "pack_fp16_strip: strip length"
    );
    let nb = k / TILE;
    let kct = kc / TILE;
    for ktl in 0..kct {
        let kt = chunk * kct + ktl;
        let tile = &mut dst[ktl * TILE_BYTES..(ktl + 1) * TILE_BYTES];
        for nl in 0..TILE {
            let n = ot * TILE + nl;
            let s = match perm {
                Some(p) => p[n] as usize,
                None => n,
            };
            // one 34-byte Q8_0 block: half scale, then 32 int8 codes (code kl of the block is blk[2 + kl])
            let blk = &q8[(s * nb + kt) * 34..(s * nb + kt + 1) * 34];
            let d = tiles::half_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for kl in 0..TILE {
                let q = blk[2 + kl] as i8;
                let v = tiles::f32_to_half(d * q as f32);
                let idx = tiles::wt_elem_idx(kl, nl);
                tile[2 * idx..2 * idx + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
}

/// Pack one strip in format `fmt` (see `tiles::pack_w8_strip` and [`pack_fp16_strip`]).
#[allow(clippy::too_many_arguments)]
pub fn pack_strip(
    fmt: WFmt,
    dst: &mut [u8],
    q8: &[u8],
    o: usize,
    k: usize,
    kc: usize,
    perm: Option<&[u32]>,
    chunk: usize,
    ot: usize,
) {
    match fmt {
        WFmt::W8 => tiles::pack_w8_strip(dst, q8, o, k, kc, perm, chunk, ot),
        WFmt::Fp16 => pack_fp16_strip(dst, q8, o, k, kc, perm, chunk, ot),
    }
}

/// The kc weights of packed output row `n` (`32 * ot0 <= n`) for one K chunk, as f32, into `out` (len kc).
/// `strips` points at the strips of output tiles `ot0..` of that chunk (strip i = output tile ot0 + i, each
/// `fmt.strip_bytes(kc)` long). W8: `half_to_f32(scale) * q`; Fp16: `half_to_f32(value)`.
///
/// # Safety
/// `strips` must be valid for `((n / 32 - ot0) + 1) * fmt.strip_bytes(kc)` bytes.
#[expect(clippy::manual_is_multiple_of)]
pub unsafe fn weight_row(
    fmt: WFmt,
    strips: *const u8,
    kc: usize,
    ot0: usize,
    n: usize,
    out: &mut [f32],
) {
    assert!(kc > 0 && kc % TILE == 0, "weight_row: bad kc {kc}");
    assert_eq!(out.len(), kc, "weight_row: out length");
    assert!(
        n / TILE >= ot0,
        "weight_row: row {n} before output tile {ot0}"
    );
    let sb = fmt.strip_bytes(kc);
    // SAFETY: the caller's contract covers this strip (strip index n/32 - ot0).
    let strip = unsafe { std::slice::from_raw_parts(strips.add((n / TILE - ot0) * sb), sb) };
    let nl = n % TILE;
    for (kl, o) in out.iter_mut().enumerate() {
        let (kt, kli) = (kl / TILE, kl % TILE);
        *o = match fmt {
            WFmt::W8 => {
                let rec = &strip[kt * W8_RECORD_BYTES..(kt + 1) * W8_RECORD_BYTES];
                let s = 2 * nl;
                let scale = tiles::half_to_f32(u16::from_le_bytes([
                    rec[W8_SCALE_OFF + s],
                    rec[W8_SCALE_OFF + s + 1],
                ]));
                let q = rec[tiles::wt_elem_idx(kli, nl)] as i8;
                scale * q as f32
            }
            WFmt::Fp16 => {
                let tile = &strip[kt * TILE_BYTES..(kt + 1) * TILE_BYTES];
                let i = 2 * tiles::wt_elem_idx(kli, nl);
                tiles::half_to_f32(u16::from_le_bytes([tile[i], tile[i + 1]]))
            }
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emu::Emu;
    use crate::{Backend, GemmArgs, GF_YCOL};

    #[test]
    #[cfg(all(
        target_arch = "aarch64",
        target_endian = "little",
        target_feature = "neon"
    ))]
    fn bf16_records_match_scalar() {
        let mut expected = vec![0; crate::w8a8_kblk_col_bytes(128)];
        let mut actual = vec![0xff; expected.len()];
        for row in 0..32 {
            let mut bytes = [0; 256];
            let mut data = [0.; 128];
            for (i, x) in data.iter_mut().enumerate() {
                let value = (((i * 71 + row * 37) % 255) as f32 - 127.) * row as f32 / 64.;
                let word = (value.to_bits() >> 16) as u16;
                *x = f32::from_bits((word as u32) << 16);
                bytes[i * 2..i * 2 + 2].copy_from_slice(&word.to_le_bytes());
            }
            pack_w8a8_record_row(&mut expected, row, &data, 128, false, &mut [0.; 128]);
            // SAFETY: this test is compiled only with NEON.
            unsafe {
                pack_bf16_128(&mut actual, row, &bytes).unwrap();
            }
        }
        assert_eq!(actual, expected);
        for word in [0x7f80u16, 0xff80, 0x7fc0] {
            let mut bad = [0; 256];
            bad[28..30].copy_from_slice(&word.to_le_bytes());
            // SAFETY: this test is compiled only with NEON.
            assert!(unsafe { pack_bf16_128(&mut actual, 0, &bad) }.is_err());
        }
    }
    #[test]
    #[should_panic(expected = "fp16 strip size overflow")]
    fn fp16_strip_size_rejects_overflow() {
        WFmt::Fp16.strip_bytes((usize::MAX / TILE_BYTES + 1) * TILE);
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    #[should_panic(expected = "q8 shape overflow")]
    fn fp16_pack_rejects_wrapped_shape_before_raw_stores() {
        let k = TILE * ((1usize << 53) + 1);
        let q8 = vec![0; 34816];
        let mut dst = vec![0; TILE_BYTES];
        pack_fp16_strip(&mut dst, &q8, 1024, k, k, None, 0, 0);
    }

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        /// uniform in [-1, 1)
        fn sym(&mut self) -> f32 {
            (self.next() >> 40) as f32 / 16_777_216.0 * 2.0 - 1.0
        }
    }

    /// Random Q8_0 bytes of an o x k linear: a small half scale and 32 random codes per block.
    fn random_q8(r: &mut Rng, o: usize, k: usize) -> Vec<u8> {
        let mut q8 = Vec::with_capacity(o * (k / 32) * 34);
        for _ in 0..o * (k / 32) {
            let d = tiles::f32_to_half(((r.below(2000) as f32) - 1000.0) * 1e-4);
            q8.extend_from_slice(&d.to_le_bytes());
            for _ in 0..32 {
                q8.push(r.next() as u8);
            }
        }
        q8
    }

    fn random_perm(r: &mut Rng, o: usize) -> Vec<u32> {
        let mut p: Vec<u32> = (0..o as u32).collect();
        for i in (1..o).rev() {
            p.swap(i, r.below(i + 1));
        }
        p
    }

    /// The weight (packed row n, reduction index kk) of the packed linear, written from the formulas:
    /// block scale d and code q of source row perm[n], block kk / 32, code kk % 32.
    fn ref_weight(
        q8: &[u8],
        k: usize,
        perm: Option<&[u32]>,
        fmt: WFmt,
        n: usize,
        kk: usize,
    ) -> f32 {
        let s = perm.map_or(n, |p| p[n] as usize);
        let blk = (s * (k / 32) + kk / 32) * 34;
        let d = tiles::half_to_f32(u16::from_le_bytes([q8[blk], q8[blk + 1]]));
        let q = q8[blk + 2 + kk % 32] as i8;
        match fmt {
            WFmt::W8 => d * q as f32,
            WFmt::Fp16 => tiles::half_to_f32(tiles::f32_to_half(d * q as f32)),
        }
    }

    /// Reference bytes of one fp16 strip, element by element.
    fn ref_fp16_strip(
        q8: &[u8],
        k: usize,
        kc: usize,
        perm: Option<&[u32]>,
        chunk: usize,
        ot: usize,
    ) -> Vec<u8> {
        let mut buf = vec![0u8; (kc / 32) * 2048];
        for ktl in 0..kc / 32 {
            for nl in 0..32 {
                for kl in 0..32 {
                    let kk = chunk * kc + ktl * 32 + kl;
                    let n = ot * 32 + nl;
                    let v = ref_weight(q8, k, perm, WFmt::Fp16, n, kk);
                    let idx = ktl * 1024 + (kl / 2) * 64 + 2 * nl + kl % 2;
                    let h = tiles::f32_to_half(v);
                    buf[2 * idx..2 * idx + 2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        buf
    }

    #[test]
    fn fp16_strips_match_reference() {
        let mut r = Rng(0x1f2e_3d4c_5b6a_7988);
        for &(o, k, kc) in &[(64usize, 128usize, 64usize), (96, 256, 256)] {
            let q8 = random_q8(&mut r, o, k);
            let perm = random_perm(&mut r, o);
            for p in [None, Some(&perm[..])] {
                for chunk in 0..k / kc {
                    for ot in 0..o / 32 {
                        let mut got = vec![0xabu8; WFmt::Fp16.strip_bytes(kc)];
                        pack_fp16_strip(&mut got, &q8, o, k, kc, p, chunk, ot);
                        let want = ref_fp16_strip(&q8, k, kc, p, chunk, ot);
                        assert!(
                            got == want,
                            "o {o} k {k} kc {kc} perm {} chunk {chunk} ot {ot}",
                            p.is_some()
                        );
                    }
                }
            }
        }
    }

    /// Q8_0 bytes whose scales hit the special half patterns (zero, subnormal, max finite, inf, NaN, smallest
    /// normal), random bit patterns, and small normals so that products underflow; codes include -128, -1, 0, 127.
    fn random_q8_special(r: &mut Rng, o: usize, k: usize) -> Vec<u8> {
        const SPECIAL: [u16; 16] = [
            0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0200, 0x0400, 0x0800, 0x7bff, 0xfbff, 0x3c00,
            0xbc00, 0x7c00, 0xfc00, 0x7c01, 0xfe55,
        ];
        let mut q8 = Vec::with_capacity(o * (k / 32) * 34);
        for _ in 0..o * (k / 32) {
            let d: u16 = match r.below(4) {
                0 => SPECIAL[r.below(SPECIAL.len())],
                1 => r.next() as u16,
                _ => {
                    let mag = 10f32.powi(-(r.below(12) as i32));
                    tiles::f32_to_half(r.sym() * mag)
                }
            };
            q8.extend_from_slice(&d.to_le_bytes());
            for _ in 0..32 {
                let c = match r.below(8) {
                    0 => -128i8 as u8,
                    1 => 127,
                    2 => 0,
                    3 => 0xff,
                    _ => r.next() as u8,
                };
                q8.push(c);
            }
        }
        q8
    }

    #[test]
    fn fp16_strips_match_ref_bitwise() {
        let mut r = Rng(0x7f4a_7c15_9e37_79b9);
        for &(o, k, kc) in &[
            (64usize, 128usize, 64usize),
            (96, 256, 256),
            (96, 3072, 1536),
        ] {
            for _ in 0..2 {
                let q8 = random_q8_special(&mut r, o, k);
                let perm = random_perm(&mut r, o);
                for p in [None, Some(&perm[..])] {
                    for chunk in 0..k / kc {
                        for ot in 0..o / 32 {
                            let sb = WFmt::Fp16.strip_bytes(kc);
                            let mut got = vec![0xabu8; sb];
                            pack_fp16_strip(&mut got, &q8, o, k, kc, p, chunk, ot);
                            let mut want = vec![0x5au8; sb];
                            pack_fp16_strip_ref(&mut want, &q8, o, k, kc, p, chunk, ot);
                            assert!(
                                got == want,
                                "o {o} k {k} kc {kc} perm {} chunk {chunk} ot {ot}",
                                p.is_some()
                            );
                        }
                    }
                }
            }
        }
    }

    /// Micro-benchmark: `cargo test --release -- --ignored --nocapture bench_pack_fp16`. Packs every strip of a
    /// 3072 x 3072 linear (one K chunk, 96 output tiles) single-threaded: old and new fp16 packer, and
    /// `tiles::pack_w8_strip` for comparison. MB = 10^6 bytes; fp16 rate on output bytes, w8 rate on o*k source bytes.
    #[test]
    #[ignore]
    fn bench_pack_fp16() {
        use std::time::Instant;
        let (o, k, kc) = (3072usize, 3072usize, 3072usize);
        let nt = o / TILE;
        let mut r = Rng(0x0123_4567_89ab_cdef);
        let q8 = random_q8(&mut r, o, k);
        let sb = WFmt::Fp16.strip_bytes(kc);
        let wb = tiles::w8_strip_bytes(kc);
        let mut old = vec![0u8; nt * sb];
        let mut new = vec![0u8; nt * sb];
        let mut w8 = vec![0u8; nt * wb];
        let mb_out = (o * k * 2) as f64 / 1e6;
        let mb_src = (o * k) as f64 / 1e6;
        let (mut sum_old, mut sum_new, mut sum_w8) = (0f64, 0f64, 0f64);
        let reps = 3;
        for rep in 0..reps {
            let t = Instant::now();
            for ot in 0..nt {
                pack_fp16_strip_ref(
                    &mut old[ot * sb..(ot + 1) * sb],
                    std::hint::black_box(&q8),
                    o,
                    k,
                    kc,
                    None,
                    0,
                    ot,
                );
            }
            let t_old = t.elapsed().as_secs_f64();
            let t = Instant::now();
            for ot in 0..nt {
                pack_fp16_strip(
                    &mut new[ot * sb..(ot + 1) * sb],
                    std::hint::black_box(&q8),
                    o,
                    k,
                    kc,
                    None,
                    0,
                    ot,
                );
            }
            let t_new = t.elapsed().as_secs_f64();
            let t = Instant::now();
            for ot in 0..nt {
                tiles::pack_w8_strip(
                    &mut w8[ot * wb..(ot + 1) * wb],
                    std::hint::black_box(&q8),
                    o,
                    k,
                    kc,
                    None,
                    0,
                    ot,
                );
            }
            let t_w8 = t.elapsed().as_secs_f64();
            assert!(
                old == new,
                "bench: new fp16 output differs from the reference"
            );
            let (rate_old, rate_new, rate_w8) = (mb_out / t_old, mb_out / t_new, mb_src / t_w8);
            println!("rep {rep}: fp16 old {rate_old:.0} MB/s, fp16 new {rate_new:.0} MB/s, w8 {rate_w8:.0} MB/s");
            sum_old += rate_old;
            sum_new += rate_new;
            sum_w8 += rate_w8;
        }
        let n = reps as f64;
        println!(
            "mean over {reps} reps: fp16 old {:.0} MB/s, fp16 new {:.0} MB/s ({:.2}x), w8 {:.0} MB/s",
            sum_old / n,
            sum_new / n,
            sum_new / sum_old,
            sum_w8 / n
        );
    }

    #[test]
    fn weight_row_matches_reference_both_formats() {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        let (o, k, kc) = (96usize, 256usize, 64usize);
        let q8 = random_q8(&mut r, o, k);
        let perm = random_perm(&mut r, o);
        for fmt in [WFmt::W8, WFmt::Fp16] {
            let sb = fmt.strip_bytes(kc);
            // output tiles 1 and 2 (ot0 = 1, nt = 2) of every chunk, packed as a blob per chunk
            let (ot0, nt) = (1usize, 2usize);
            let blobs: Vec<Vec<u8>> = (0..k / kc)
                .map(|c| {
                    let mut b = vec![0u8; nt * sb];
                    for i in 0..nt {
                        pack_strip(
                            fmt,
                            &mut b[i * sb..(i + 1) * sb],
                            &q8,
                            o,
                            k,
                            kc,
                            Some(&perm),
                            c,
                            ot0 + i,
                        );
                    }
                    b
                })
                .collect();
            let mut out = vec![0f32; kc];
            for _ in 0..200 {
                let n = (ot0 + r.below(nt)) * 32 + r.below(32);
                for (c, blob) in blobs.iter().enumerate() {
                    unsafe { weight_row(fmt, blob.as_ptr(), kc, ot0, n, &mut out) };
                    for (kl, &w) in out.iter().enumerate() {
                        let want = ref_weight(&q8, k, Some(&perm), fmt, n, c * kc + kl);
                        assert_eq!(
                            w.to_bits(),
                            want.to_bits(),
                            "{fmt:?} row {n} chunk {c} kl {kl}"
                        );
                    }
                }
            }
        }
    }

    fn round_up(n: usize) -> usize {
        n.div_ceil(4096) * 4096
    }

    /// One GEMM per K chunk through the emulator: X (activation tiles), the weight blobs of `fmt`, Y column-major.
    fn emu_gemm(
        fmt: WFmt,
        q8: &[u8],
        x_rows: &[Vec<f32>],
        t: usize,
        k: usize,
        o: usize,
        kc: usize,
    ) -> Vec<f32> {
        let mut e = Emu::new(8 << 20, 1);
        let lay = tiles::ActLayout::new(t, k, kc);
        let xb = e.alloc(0, round_up(lay.bytes())).expect("x buffer");
        for (m, row) in x_rows.iter().enumerate() {
            unsafe { tiles::write_act_row(xb.ptr as *mut u16, &lay, m, 0, row) };
        }
        let nchunks = k / kc;
        let ol = tiles::OutLayout {
            t_pad: lay.t_pad,
            o,
            nchunks,
            ycol: true,
        };
        let yb = e.alloc(0, round_up(ol.bytes())).expect("y buffer");
        let sb = fmt.strip_bytes(kc);
        let wbytes = nchunks * (o / 32) * sb;
        let wb = e.alloc(0, round_up(wbytes)).expect("w buffer");
        for c in 0..nchunks {
            let base = c * (o / 32) * sb;
            let blob = unsafe { std::slice::from_raw_parts_mut(wb.ptr.add(base), (o / 32) * sb) };
            for ot in 0..o / 32 {
                pack_strip(
                    fmt,
                    &mut blob[ot * sb..(ot + 1) * sb],
                    q8,
                    o,
                    k,
                    kc,
                    None,
                    c,
                    ot,
                );
            }
            let a = GemmArgs {
                x_slot: xb.slot,
                x_off: (c * lay.chunk_bytes()) as u32,
                w_slot: wb.slot,
                w_off: base as u32,
                y_slot: yb.slot,
                y_off: (c * ol.chunk_bytes()) as u32,
                t: lay.t_pad as u32,
                k: kc as u32,
                o: o as u32,
                flags: fmt.gemm_flag() | GF_YCOL,
                ..Default::default()
            };
            e.gemm(0, &a).expect("gemm");
        }
        let mut y = vec![0f32; t * o];
        for m in 0..t {
            unsafe {
                tiles::read_out_row(yb.ptr as *const u16, &ol, m, 0, &mut y[m * o..(m + 1) * o])
            };
        }
        y
    }

    #[test]
    fn fp16_strips_match_w8_in_the_emulator() {
        let (t, k, o, kc) = (64usize, 128usize, 64usize, 64usize);
        let mut r = Rng(0x2545_f491_4f6c_dd1d);
        let q8 = random_q8(&mut r, o, k);
        let x_rows: Vec<Vec<f32>> = (0..t).map(|_| (0..k).map(|_| r.sym()).collect()).collect();
        let y_w8 = emu_gemm(WFmt::W8, &q8, &x_rows, t, k, o, kc);
        let y_fp = emu_gemm(WFmt::Fp16, &q8, &x_rows, t, k, o, kc);
        let (mut se, mut sr) = (0f64, 0f64);
        for (a, b) in y_fp.iter().zip(&y_w8) {
            se += ((a - b) as f64).powi(2);
            sr += (*b as f64).powi(2);
        }
        let rel = (se / sr).sqrt();
        assert!(sr > 0.0, "W8 result is zero");
        assert!(rel < 1e-3, "fp16 vs W8 rel RMSE {rel}");
    }

    #[test]
    fn fwht64_is_involutory_and_norm_preserving() {
        let mut r = Rng(0x55aa_1234_9988_7766);
        let mut orig = [0f32; 64];
        for (i, x) in orig.iter_mut().enumerate() {
            *x = r.sym() * 2.0 + if i == 7 { 40.0 } else { 0.0 };
        }
        let norm_orig: f64 = orig.iter().map(|&v| (v as f64).powi(2)).sum();
        let mut rot = orig;
        fwht64_inplace(&mut rot);
        let norm_rot: f64 = rot.iter().map(|&v| (v as f64).powi(2)).sum();
        assert!((norm_orig - norm_rot).abs() / norm_orig < 1e-5);
        // Outlier energy is spread across all 64 lanes.
        let max_rot = rot.iter().fold(0f32, |m, &v| m.max(v.abs()));
        assert!(max_rot < 10.0, "expected outlier spread, got {max_rot}");
        fwht64_inplace(&mut rot);
        for (a, b) in orig.iter().zip(&rot) {
            assert!((a - b).abs() < 1e-4, "involutory mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn worker_writes_every_record_byte_like_scalar() {
        let mut rng = Rng(0x0512_0064);
        let mut expected = vec![0; w8a8_kblk_col_bytes(512)];
        let mut actual = vec![0xff; expected.len()];
        let mut scratch = [0.; 512];
        for row in 0..TILE {
            let mut data = [0.; 512];
            match row {
                0 => {}
                1 => data.fill(-0.),
                2 => data.fill(65504. * 127.),
                3 => data[0] = f32::from_bits(0x3380_0000),
                _ => {
                    for x in &mut data {
                        *x = rng.sym();
                    }
                }
            }
            pack_w8a8_record_row(&mut expected, row, &data, 512, true, &mut scratch);
            pack_w8a8_worker_row(&mut actual, row, &data, &mut scratch);
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn grouped_direct_exact_grids_and_bias() {
        let mut rng = Rng(0x9876_abcd);
        for (o, k) in [(512, 2048), (2048, 512)] {
            for q5 in [false, true] {
                // All 16 levels, with Q5 codes spaced by two. Both fits
                // recover this grid exactly, including the high bit plane.
                let block = if q5 { 1408 } else { 1152 };
                let mut src = vec![0; (o / 8) * (k / 256) * block];
                for b in src.chunks_exact_mut(block) {
                    for d in b[..32].as_chunks_mut::<2>().0 {
                        *d = tiles::f32_to_half(0.125).to_le_bytes();
                    }
                    for x in &mut b[32..128] {
                        *x = rng.next() as u8 | 1;
                    }
                    for ib in 0..8 {
                        for j in 0..8 {
                            let start = rng.below(16);
                            for pos in 0..32 {
                                let q = (((pos + start) % 16) << usize::from(q5)) as u8;
                                let off = pos / 8 * 64 + j * 8 + pos % 8;
                                b[block - 1024 + ib / 2 * 256 + off] |= (q & 15) << (4 * (ib % 2));
                                if q5 {
                                    b[128 + off] |= (q >> 4) << ib;
                                }
                            }
                        }
                    }
                }
                let len = crate::moe_matrix_bytes(crate::MOE_KIND_W4A8_GROUPED, o as u32, k as u32);
                let mut expected = vec![0; len];
                let mut actual = vec![0xff; len];
                pack_moe_grouped_from_q45k_8x8(&mut expected, &src, o, k, q5);
                pack_moe_grouped_direct(&mut actual, &src, o, k, q5);
                assert_eq!(
                    actual.iter().zip(&expected).position(|(x, y)| x != y),
                    None,
                    "o={o} k={k} q5={q5}"
                );
                src.fill(0);
                pack_moe_grouped_direct(&mut actual, &src, o, k, q5);
                assert!(actual.iter().all(|&v| v == 0));
            }
        }
    }

    #[test]
    fn grouped_direct_bias_matches_expansion_on_occupied_ranges() {
        let mut rng = Rng(0x139a_7c30);
        for k in [512, 2048] {
            let split = k == 512;
            let bytes = if split { 768 } else { 640 };
            for q5 in [false, true] {
                let block = if q5 { 1408 } else { 1152 };
                let mut src = vec![0; 4 * (k / 256) * block];
                for b in src.chunks_exact_mut(block) {
                    for x in b.iter_mut() {
                        *x = rng.next() as u8;
                    }
                    for d in b[..32].as_chunks_mut::<2>().0 {
                        *d = tiles::f32_to_half(0.125).to_le_bytes();
                    }
                    // Lane zero of each Q4 octet has scale 3, base -8 and
                    // code 3. Both Q7 coefficients saturate. The resulting
                    // halfword is -3, which rounds to zero.
                    if !q5 {
                        for sc in b[32..128].as_chunks_mut::<12>().0 {
                            sc[0] = 24;
                            sc[4] = 32;
                        }
                        b[16..18].copy_from_slice(&tiles::f32_to_half(0.25).to_le_bytes());
                        for chunk in b[128..].as_chunks_mut::<64>().0 {
                            chunk[..8].fill(0x33);
                        }
                    }
                }
                let mut strip = vec![0; k / 32 * bytes + 256];
                pack_moe_grouped_direct(&mut strip, &src, 32, k, q5);
                let (tiles, trailer) = strip.split_at(k / 32 * bytes);
                for lane in 0..32 {
                    let mut sum = 0i32;
                    for tile in tiles.chunks_exact(bytes) {
                        let read = |pos| i16::from_le_bytes([tile[pos], tile[pos + 1]]);
                        for i in 0..4 {
                            let meta = 512 + 2 * lane + if split { i / 2 * 128 } else { 0 };
                            let pos = i * 128 + lane * 4;
                            for &pair in &tile[pos..pos + 4] {
                                for q in [pair & 15, pair >> 4] {
                                    sum += i32::from(expand_q7(q, read(meta), read(meta + 64)));
                                }
                            }
                        }
                    }
                    if !q5 && lane % 8 == 0 {
                        assert_eq!(sum, 0);
                    }
                    let start = 128 + 4 * lane;
                    assert_eq!(&trailer[start..start + 4], &(-128 * sum).to_le_bytes());
                }
            }
        }
    }

    #[test]
    fn grouped_w4a8_saturates_affine_coefficients() {
        // A narrow occupied range can put the original grid far outside
        // the representable Q7 interval relative to the row peak.
        let mut strip = vec![0; 640 + 256];
        pack_grouped_row(&mut strip, 0, &[1.; 32], &[(4., -3.)], false);
        assert_eq!(&strip[512..514], &i16::MAX.to_le_bytes());
        assert_eq!(&strip[576..578], &i16::MIN.to_le_bytes());
    }

    #[test]
    fn grouped_w4a8_zero_and_asymmetric_bias() {
        for k in [512, 2048] {
            let bytes = moe_strip32_bytes(crate::MOE_KIND_W4A8_GROUPED, k) as usize;
            let expected = if k == 512 { 16 * 768 } else { 64 * 640 };
            assert_eq!(bytes, expected + 256);
            let mut strip = vec![0xff; bytes];
            let mut row = vec![0.; k as usize];
            let grid = vec![(1., -4.); row.len() / 32];
            pack_grouped_row(&mut strip, 0, &row, &grid, true);
            assert_eq!(&strip[expected..expected + 4], &[0; 4]);
            assert_eq!(&strip[expected + 128..expected + 132], &[0; 4]);
            // Two occupied levels, with a negative offset. Each 16-value
            // group expands to eight -46 and eight +127 signed bytes.
            for (i, x) in row.iter_mut().enumerate() {
                *x = if i % 16 < 8 { -4. } else { 11. };
            }
            pack_grouped_row(&mut strip, 0, &row, &grid, k == 512);
            let bias = -128 * (k as i32 / 2) * (127 - 46);
            assert_eq!(&strip[expected + 128..expected + 132], &bias.to_le_bytes());
            assert_eq!(strip[0], 0);
            assert_eq!(strip[128], 0xff);
        }
    }

    #[test]
    fn w8a8_pack_bias_and_dequant_roundtrip() {
        let (o, k, k_blk) = (64usize, 512usize, 256usize);
        let mut r = Rng(0x73c0_cafe_babe_0001);
        let w: Vec<f32> = (0..o * k).map(|_| r.sym() * 0.25).collect();
        for apply_fwht in [false, true] {
            let mut packed = vec![0u8; w8a8_weight_bytes(o as u32, k as u32, k_blk as u32)];
            pack_w8a8_from_f32(&mut packed, &w, o, k, k_blk, apply_fwht);
            // Verify hardware bias == -128 * sum(q_w) for every column and K-block.
            let nkb = k / k_blk;
            let not = o / TILE;
            let rec_b = w8a8_kblk_col_bytes(k_blk as u32);
            let wt_b = (k_blk / TILE) * W8A8_WT_TILE_BYTES;
            for kb in 0..nkb {
                for ot in 0..not {
                    let rec = &packed[(kb * not + ot) * rec_b..(kb * not + ot + 1) * rec_b];
                    for nl in 0..TILE {
                        let mut sum = 0i32;
                        for kl_blk in 0..k_blk {
                            let idx = (kl_blk / TILE) * W8A8_WT_TILE_BYTES
                                + w8a8_wt_byte_idx(kl_blk % TILE, nl);
                            sum += (rec[idx] as i8) as i32;
                        }
                        let bias = i32::from_le_bytes(
                            rec[wt_b + 128 + nl * 4..wt_b + 128 + (nl + 1) * 4]
                                .try_into()
                                .unwrap(),
                        );
                        assert_eq!(bias, -128 * sum, "bias mismatch kb={kb} ot={ot} nl={nl}");
                    }
                }
            }
            // Verify dequant round-trip RMSE < 1%.
            let mut se = 0f64;
            let mut sr = 0f64;
            let mut row_out = vec![0f32; k];
            for row in 0..o {
                w8a8_dequant_row(&packed, o, k, k_blk, apply_fwht, row, &mut row_out);
                for kk in 0..k {
                    let want = w[row * k + kk] as f64;
                    let got = row_out[kk] as f64;
                    se += (got - want).powi(2);
                    sr += want.powi(2);
                }
            }
            let rel = (se / sr).sqrt();
            assert!(
                rel < 0.015,
                "w8a8 dequant rel RMSE {rel} (fwht={apply_fwht})"
            );
        }
    }

    #[test]
    fn parse_w8a8_env_modes() {
        assert_eq!(parse_w8a8_env(None).mode, W8a8Mode::Off);
        assert_eq!(parse_w8a8_env(Some("0")).mode, W8a8Mode::Off);
        assert_eq!(parse_w8a8_env(Some("off")).mode, W8a8Mode::Off);
        let auto = parse_w8a8_env(Some("auto"));
        assert_eq!(auto.mode, W8a8Mode::Auto);
        assert_eq!(auto.k_blk, 512);
        assert!(auto.fwht64 && !auto.two_pass);
        let on1 = parse_w8a8_env(Some("1"));
        assert_eq!(on1.mode, W8a8Mode::On);
        assert_eq!(on1.k_blk, 512);
        assert!(on1.fwht64 && !on1.two_pass);
        let on_kw = parse_w8a8_env(Some("on"));
        assert_eq!(on_kw.mode, W8a8Mode::On);
        assert!(on_kw.fwht64 && !on_kw.two_pass);
        let on3 = parse_w8a8_env(Some("3pass"));
        assert_eq!(on3.mode, W8a8Mode::On);
        assert!(on3.fwht64 && !on3.two_pass);
        let on2 = parse_w8a8_env(Some("2pass"));
        assert_eq!(on2.mode, W8a8Mode::On);
        assert_eq!(on2.k_blk, 512);
        assert!(on2.fwht64 && on2.two_pass);
        let nf = parse_w8a8_env(Some("nofwht"));
        assert_eq!(nf.mode, W8a8Mode::On);
        assert!(!nf.fwht64 && !nf.two_pass);

        // Default-safe resolution: unset/empty enables safe 3-pass; 0/off kill-switch disables;
        // explicit modes override cleanly.
        let ds_none = parse_w8a8_env_default_safe(None);
        assert_eq!(ds_none, W8a8Config::safe_auto());
        assert_eq!(ds_none.mode, W8a8Mode::Auto);
        assert_eq!(ds_none.k_blk, 512);
        assert!(ds_none.fwht64 && !ds_none.two_pass);
        assert_eq!(
            parse_w8a8_env_default_safe(Some("")),
            W8a8Config::safe_auto()
        );
        assert_eq!(parse_w8a8_env_default_safe(Some("0")).mode, W8a8Mode::Off);
        assert_eq!(parse_w8a8_env_default_safe(Some("off")).mode, W8a8Mode::Off);
        assert_eq!(
            parse_w8a8_env_default_safe(Some("false")).mode,
            W8a8Mode::Off
        );
        let ds_2p = parse_w8a8_env_default_safe(Some("2pass"));
        assert_eq!(ds_2p.mode, W8a8Mode::On);
        assert!(ds_2p.fwht64 && ds_2p.two_pass);
    }

    #[test]
    fn dense_wfmt_strip_sizes_and_flags() {
        assert_eq!(DenseWFmt::W8.strip_bytes(256), 8 * 1152);
        assert_eq!(DenseWFmt::Fp16.strip_bytes(256), 8 * 2048);
        assert_eq!(DenseWFmt::Q4K.strip_bytes(256), 4 * 1152);
        assert_eq!(DenseWFmt::Q5K.strip_bytes(256), 4 * 1408);
        assert_eq!(DenseWFmt::Q6K.strip_bytes(256), 4 * 1680);
        assert_eq!(DenseWFmt::Lut4Iq4Xs.strip_bytes(256), 8 * 560);
        assert_eq!(DenseWFmt::Lut4Iq3S.strip_bytes(256), 8 * 560);
        assert_eq!(DenseWFmt::Lut4Iq3Xxs.strip_bytes(256), 8 * 560);
        let w8a8 = DenseWFmt::W8A8 {
            k_blk: 256,
            fwht64: true,
            two_pass: true,
        };
        assert_eq!(w8a8.strip_bytes(512), 2 * (8 * 1024 + 256));
        assert_eq!(DenseWFmt::Q4K.gemm_flag(), GF_Q4K);
        assert_eq!(DenseWFmt::Q5K.gemm_flag(), GF_Q5K);
        assert_eq!(DenseWFmt::Q6K.gemm_flag(), GF_Q6K);
        assert_eq!(DenseWFmt::Lut4Iq4Xs.gemm_flag(), GF_LUT4_IQ4_XS);
    }
}
