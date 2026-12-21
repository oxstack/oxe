//! OXQ2H routed expert format: Hadamard-rotated, dead-neuron-compacted,
//! mixed-rate NEON TBL vector-quantized experts with 100%-RAM-resident mode.
use crate::{
    mxfp4, rotation,
    weights::{Files, Plan},
    Result, NANO,
};
use half::f16;
use rayon::prelude::*;
#[cfg(all(
    test,
    nemo_stq_asm,
    not(feature = "portable-stq"),
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "macos"),
    target_endian = "little"
))]
use std::sync::atomic::{AtomicU64, Ordering};
use std::{
    collections::VecDeque,
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    os::unix::fs::FileExt,
    path::Path,
    sync::atomic::AtomicBool,
};

pub const MAGIC: &[u8; 8] = b"OXQ2H\0\0\x01";
pub const HEADER_PREFIX_BYTES: usize = 64;
pub const CODEBOOKS_BYTES: usize = 832;
pub const DIR_ENTRY_BYTES: usize = 48;
const KEYS: usize = 41 * NANO.experts;
const WEIGHTS: usize = 2 * NANO.latent * NANO.hidden;
const RAW_EXPERT_BYTES: usize = WEIGHTS / 32 * 17;

/// Check whether a file begins with the `OXQ2H\0\0\x01` magic header.
pub fn is_oxq2h(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == MAGIC
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum VqRate {
    /// 3D x 64 centroids (2.000 bpw payload, 2.021 eff, highest SQNR 2.0b).
    Vq3_6 = 0,
    /// 4D x 64 antipodal centroids (1.750 bpw payload, 1.771 eff).
    Vq4Anti6 = 1,
    /// 4D x 64 centroids (1.500 bpw payload, 1.521 eff).
    Vq4_6 = 2,
    /// 2D x 16 centroids (2.000 bpw payload, 2.021 eff, fastest tbl1 2.0b).
    Vq2_4 = 3,
    /// 3D x 16 antipodal pre-negated to 32 (1.667 bpw payload, 1.688 eff, fast tbl2).
    Vq3Anti4 = 4,
}

pub const ALL_RATES: [VqRate; 5] = [
    VqRate::Vq3_6,
    VqRate::Vq4Anti6,
    VqRate::Vq4_6,
    VqRate::Vq2_4,
    VqRate::Vq3Anti4,
];

impl VqRate {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Vq3_6),
            1 => Ok(Self::Vq4Anti6),
            2 => Ok(Self::Vq4_6),
            3 => Ok(Self::Vq2_4),
            4 => Ok(Self::Vq3Anti4),
            _ => Err(format!("invalid OXQ2H rate id: {v}")),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Vq3_6 => "vq3_6",
            Self::Vq4Anti6 => "vq4_anti6",
            Self::Vq4_6 => "vq4_6",
            Self::Vq2_4 => "vq2_4",
            Self::Vq3Anti4 => "vq3_anti4",
        }
    }

    pub const fn dim(self) -> usize {
        match self {
            Self::Vq2_4 => 2,
            Self::Vq3_6 | Self::Vq3Anti4 => 3,
            Self::Vq4Anti6 | Self::Vq4_6 => 4,
        }
    }

    /// Number of base centroids stored for encoding (16 or 64).
    pub const fn k(self) -> usize {
        match self {
            Self::Vq2_4 | Self::Vq3Anti4 => 16,
            Self::Vq3_6 | Self::Vq4Anti6 | Self::Vq4_6 => 64,
        }
    }

    /// Stored codebook entries per coordinate (32 for pre-negated Vq3Anti4).
    pub const fn cb_entries(self) -> usize {
        match self {
            Self::Vq2_4 => 16,
            Self::Vq3Anti4 => 32,
            Self::Vq3_6 | Self::Vq4Anti6 | Self::Vq4_6 => 64,
        }
    }

    pub const fn antipodal(self) -> bool {
        matches!(self, Self::Vq4Anti6 | Self::Vq3Anti4)
    }

    pub const fn has_hi2(self) -> bool {
        matches!(self, Self::Vq3_6 | Self::Vq4Anti6 | Self::Vq4_6)
    }

    pub const fn has_sgn_plane(self) -> bool {
        matches!(self, Self::Vq4Anti6 | Self::Vq3Anti4)
    }

    /// Bytes per 64-vector block (lo4:32 + optional hi2:16 + optional sgn:8).
    pub const fn block_bytes(self) -> usize {
        32 + if self.has_hi2() { 16 } else { 0 } + if self.has_sgn_plane() { 8 } else { 0 }
    }

    /// Payload bytes for one 768-element row (W1) or column (W2), excluding FP16 scale.
    pub const fn payload768(self) -> usize {
        match self {
            Self::Vq3_6 => 192,
            Self::Vq4Anti6 => 168,
            Self::Vq4_6 => 144,
            Self::Vq2_4 => 192,
            Self::Vq3Anti4 => 160,
        }
    }

    /// Bytes for one 4-row W1 group (excluding FP16 scales).
    pub const fn group_bytes(self) -> usize {
        4 * self.payload768()
    }

    /// Number of 64-vector blocks per 768-element W2 column.
    pub const fn w2_blocks(self) -> usize {
        match self {
            Self::Vq2_4 => 6,
            Self::Vq3_6 | Self::Vq3Anti4 => 4,
            Self::Vq4Anti6 | Self::Vq4_6 => 3,
        }
    }

    /// Number of Q8 activation-scale chunks per 768-col W1 row (always 4 W1 blocks per chunk).
    pub const fn n_chunks(self) -> usize {
        match self {
            Self::Vq2_4 => 6,
            Self::Vq3_6 | Self::Vq3Anti4 => 4,
            Self::Vq4Anti6 | Self::Vq4_6 => 3,
        }
    }

    pub const fn chunk_cols(self) -> usize {
        NANO.latent / self.n_chunks()
    }

    pub const fn cb_len(self) -> usize {
        self.dim() * self.cb_entries()
    }

    pub const fn cb_offset(self) -> usize {
        match self {
            Self::Vq3_6 => 0,
            Self::Vq4Anti6 => 192,
            Self::Vq4_6 => 448,
            Self::Vq2_4 => 704,
            Self::Vq3Anti4 => 736,
        }
    }

    pub fn effective_bpw(self) -> f64 {
        ((self.payload768() + 2) * 8) as f64 / NANO.latent as f64
    }
}

/// Converged N(0,1) universal SoA i8 codebooks (1.2M Gaussian samples, 50 k-means iters).
/// Vq3Anti4 stores pre-negated [pos0..15, neg0..15] per coordinate for single-tbl2 lookup.
pub const DEFAULT_CODEBOOKS: [i8; CODEBOOKS_BYTES] = [
    // rate 0: OXVQ3-6 (3 x 64 = 192B)
    -45, -46, -12, 3, -95, 26, 69, -8, 59, 16, 8, 9, -35, -26, 94, -102, -13, -127, 12, 32, 21, 40,
    -74, 8, 15, -121, -87, 94, -30, 25, -34, -17, 74, -35, 47, -36, 35, -48, 49, 82, 115, -19, 21,
    -51, 110, 20, -81, 106, 41, 3, -41, 70, -58, -31, 69, -59, 50, -63, 4, 71, -25, -83, 30, -59,
    22, 20, -77, 122, -56, -88, 42, -27, -36, 29, -29, 3, -60, 89, 67, 8, 23, 11, -24, -37, 68,
    -109, 115, -62, 39, -54, 46, -4, 78, -97, -113, -38, 102, -32, 11, -3, 42, -114, 34, -61, 13,
    38, 64, 71, -71, 102, -11, -1, -15, 35, -61, 76, 11, 69, -53, -36, -3, -68, -9, 2, 6, 60, -45,
    -3, -22, 52, 25, -18, -56, 70, -11, 60, -20, -13, -119, 26, -82, -83, 53, 79, -59, -32, -62,
    114, 15, 1, 11, -27, -103, 32, 19, 87, 35, -74, -32, 10, -4, -32, -48, 14, 110, 48, 41, 42,
    -41, 12, -42, 92, -21, 65, -1, 22, 60, 62, 102, -72, -112, -23, -71, 49, 8, -2, -19, -101, 109,
    -54, 20, -60, // rate 1: OXVQ4-±6 (4 x 64 = 256B)
    8, -28, -71, 39, -120, 8, 28, 51, -78, -37, -29, -79, -67, 76, -41, -56, -5, -32, -14, 13, 69,
    24, -12, -51, -34, -3, 17, -3, 50, 33, 47, 38, 72, 18, 83, -30, -50, 7, 100, 15, 86, -37, 41,
    4, -69, -10, -91, 62, -104, 23, 64, 23, -17, -7, 17, -29, 40, -3, -105, -116, 55, -91, -49, 29,
    -68, 54, -5, -3, 47, -28, 41, -48, -3, 16, 79, 41, -84, -44, -45, -43, 113, 9, -15, 14, -64,
    -65, -51, -68, 52, -51, -95, 9, 12, -24, 6, 29, -100, -16, 57, -44, -59, -20, -2, 69, 66, -14,
    -116, 34, -28, -115, 55, 106, 4, -23, -8, -24, -79, -83, -4, -83, 8, 63, -35, -37, -59, 20,
    -19, -41, -88, -38, 95, 23, -2, -26, -61, 13, -28, -103, -76, -84, 58, 42, 23, -6, 12, 52, 14,
    -52, -26, -47, -15, 38, -20, 23, 19, -127, 92, -46, -5, 72, 36, -68, 36, -40, 25, 0, -30, 63,
    25, -36, -31, -86, 92, 32, 80, 23, 29, 64, -35, -10, -27, 89, 38, -100, 29, -8, -71, 24, -31,
    -34, 28, -94, -66, 47, 46, -17, -10, 27, -7, 14, -21, 75, -32, 1, 36, 73, 109, 16, 54, -113,
    -6, 52, -48, -9, -68, -92, 112, 42, 86, -4, 52, -89, 53, -31, -26, -17, 65, -19, -30, 80, 70,
    -90, -63, -118, 22, -77, -34, 9, -3, 10, 73, -3, 3, -38, 38, -39, 42, 2, -77, 9, 7, -2, 59, 51,
    46, 43, // rate 2: OXVQ4-6 (4 x 64 = 256B)
    41, 79, 70, -85, -108, 59, 79, 2, -7, 46, -73, -127, -89, 64, -29, 13, -32, -10, 16, 24, 77,
    -5, 8, 6, 5, 42, 12, -39, 19, 0, 91, -11, -44, 30, 51, -72, -49, 22, 49, -70, -62, 49, -8, -39,
    31, 96, -18, -93, 36, 84, -88, 122, -59, -57, -79, -66, -16, 5, -4, 109, 89, -27, -23, -2, -14,
    19, -64, -74, 62, 110, -77, -28, -59, 66, 83, -9, -40, -52, -104, 31, 115, 43, -54, -1, 58,
    -125, 8, 52, -53, -9, 124, 18, 62, -78, -7, -37, 90, 29, 28, -7, -27, -9, -40, -45, 6, -98,
    -45, 35, 101, 59, 32, 20, 14, 58, 51, -21, -45, -11, -89, 26, 72, -116, -26, -1, -30, -46, 43,
    29, -4, -5, 8, 66, -23, -39, -44, -33, -112, -105, 38, 1, -42, 46, 40, 97, -52, -101, -31, -69,
    64, -20, 34, 113, -43, 59, 48, -10, 5, 73, -65, -19, 47, -44, 14, 21, 53, 80, -110, 12, 79, 39,
    123, -8, -15, -18, 44, 94, -2, 53, -54, 22, -91, -50, -32, -115, 12, -40, 47, -58, 107, 20,
    -32, -82, -13, -102, -73, -6, 37, -52, 17, -116, 37, 16, -34, -29, 81, 77, 57, 76, -1, -61,
    112, 12, 41, -55, -59, -27, -31, -7, -10, -44, -15, -60, 72, 42, 64, -54, 120, 31, 110, -114,
    -56, -98, -62, 5, 18, 94, 65, 17, 12, 26, 48, -50, -71, 11, -63, -1, -1, 24, -108, 39, 39, -34,
    -20, -20, 19, 91, // rate 3: OXVQ2-4 (2 x 16 = 32B)
    20, 53, -72, 36, -127, 26, -24, -26, -55, -96, 31, 101, 97, -61, -7, 117, -120, 48, -109, -49,
    44, 2, -62, -10, 106, -35, 117, -80, -7, 30, 52, 69,
    // rate 4: OXVQ3-±4 pre-negated (3 x 32 = 96B)
    -14, -77, -18, 0, 24, 100, 127, -42, -6, -104, -78, -76, -64, 41, 46, 14, 14, 77, 18, 0, -24,
    -100, -127, 42, 6, 104, 78, 76, 64, -41, -46, -14, 40, -98, 103, -72, 110, -69, 8, -27, 27,
    -43, 91, 6, 27, -13, 41, 38, -40, 98, -103, 72, -110, 69, -8, 27, -27, 43, -91, -6, -27, 13,
    -41, -38, 48, 36, -22, 107, 56, 57, -23, 53, -19, -66, 53, 106, 1, 72, 16, 125, -48, -36, 22,
    -107, -56, -57, 23, -53, 19, 66, -53, -106, -1, -72, -16, -125,
];

fn cb_slice(codebooks: &[i8; CODEBOOKS_BYTES], rate: VqRate) -> &[i8] {
    &codebooks[rate.cb_offset()..][..rate.cb_len()]
}

fn validate_codebooks(raw: &[u8]) -> Result<[i8; CODEBOOKS_BYTES]> {
    if raw.len() != CODEBOOKS_BYTES {
        return Err("invalid OXQ2H codebook section length".into());
    }
    let mut cb = [0i8; CODEBOOKS_BYTES];
    for (dst, &b) in cb.iter_mut().zip(raw) {
        let v = b as i8;
        if v == i8::MIN {
            return Err("OXQ2H codebook contains -128 (unsupported for antipodal negation)".into());
        }
        *dst = v;
    }
    let p = cb_slice(&cb, VqRate::Vq3Anti4);
    for d in 0..3 {
        let base = d * 32;
        for i in 0..16 {
            if p[base + 16 + i] != -p[base + i] {
                return Err("OXQ2H Vq3Anti4 pre-negated codebook invariant failed".into());
            }
        }
    }
    Ok(cb)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    /// Beat-Q4 dual-tier: top 14% live neurons Q4_HAD (block-256) + bottom 86% OXVQ4-6 (19.99 GiB, 22.70 GiB RSS).
    Titan14,
    /// Dual-tier with extra MemoryMax headroom: top 12% Q4_HAD + bottom 88% OXVQ4-6 (19.44 GiB, 22.15 GiB RSS).
    Titan12,
    /// Dual-tier compact: top 10% Q4_HAD + bottom 90% OXVQ4-6.
    Titan10,
    Hybrid,
    FastHybrid,
    Fast3Tier,
    Qual,
    Pure175,
    Pure167,
    Pure150,
    Pure200Vq2,
    Pure200Vq3,
}

impl Profile {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "titan" | "titan-14" => Ok(Self::Titan14),
            "titan-12" => Ok(Self::Titan12),
            "titan-10" => Ok(Self::Titan10),
            "hybrid" => Ok(Self::Hybrid),
            "fast-hybrid" => Ok(Self::FastHybrid),
            "fast-3tier" => Ok(Self::Fast3Tier),
            "qual" => Ok(Self::Qual),
            "pure-175" | "1.75" => Ok(Self::Pure175),
            "pure-167" | "1.67" => Ok(Self::Pure167),
            "pure-150" | "1.5" | "1.50" => Ok(Self::Pure150),
            "pure-200-vq2" | "2-vq2" => Ok(Self::Pure200Vq2),
            "pure-200-vq3" | "2" | "2.0" | "2-vq3" => Ok(Self::Pure200Vq3),
            _ => Err(format!("unsupported OXQ2H profile/rate: {s}")),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Titan14 => "titan-14",
            Self::Titan12 => "titan-12",
            Self::Titan10 => "titan-10",
            Self::Hybrid => "hybrid",
            Self::FastHybrid => "fast-hybrid",
            Self::Fast3Tier => "fast-3tier",
            Self::Qual => "qual",
            Self::Pure175 => "pure-175",
            Self::Pure167 => "pure-167",
            Self::Pure150 => "pure-150",
            Self::Pure200Vq2 => "pure-200-vq2",
            Self::Pure200Vq3 => "pure-200-vq3",
        }
    }

    pub const fn titan_frac(self) -> Option<f64> {
        match self {
            Self::Titan14 => Some(0.14),
            Self::Titan12 => Some(0.12),
            Self::Titan10 => Some(0.10),
            _ => None,
        }
    }

    pub const fn uniform_rate(self) -> Option<VqRate> {
        match self {
            Self::Titan14 | Self::Titan12 | Self::Titan10 | Self::Pure150 => Some(VqRate::Vq4_6),
            Self::Pure175 => Some(VqRate::Vq4Anti6),
            Self::Pure167 => Some(VqRate::Vq3Anti4),
            Self::Pure200Vq2 => Some(VqRate::Vq2_4),
            Self::Pure200Vq3 => Some(VqRate::Vq3_6),
            _ => None,
        }
    }
}

/// Bytes per 4-neuron `Q4_HAD` (`block-256`) W1 group payload (excl. scales).
pub const Q4H_GROUP_BYTES: usize = 1536;
/// Bytes per `Q4_HAD` (`block-256`) W2 column payload (excl. scales).
pub const Q4H_COL_BYTES: usize = 384;

/// Exact packed expert payload length derived purely from metadata.
/// When `n_salient_g == 0`, reduces identically to the pure-VQ layout.
/// When `n_salient_g > 0` (`OXQ2H-TITAN`):
///   `[w1_hi_sc: 24*h][w2_hi_sc: 24*h][w1_lo_sc: 8*b][w2_lo_sc: 8*b]`
///   `[w1_hi_pay: 1536*h][w1_lo_pay: b*w1_group][w2_hi_pay: 1536*h][w2_lo_pay: b*4*w2_p768]`.
pub fn expert_byte_len(n_live_g: u16, n_salient_g: u16, w1_rate: VqRate, w2_rate: VqRate) -> usize {
    let h = n_salient_g as usize;
    let b = (n_live_g as usize).saturating_sub(h);
    // Scales: 48*h + 16*b (always 16B aligned!).
    48 * h
        + 16 * b
        + h * (Q4H_GROUP_BYTES + 4 * Q4H_COL_BYTES)
        + b * (w1_rate.group_bytes() + 4 * w2_rate.payload768())
}

fn header_total_bytes(count: usize) -> usize {
    HEADER_PREFIX_BYTES + CODEBOOKS_BYTES + count * DIR_ENTRY_BYTES + 32
}

fn data_start_offset(count: usize) -> usize {
    header_total_bytes(count).next_multiple_of(16)
}

fn keys(plan: &Plan) -> impl Iterator<Item = usize> + '_ {
    plan.blocks
        .iter()
        .enumerate()
        .flat_map(|(b, (_, w))| (0..w.expert_count()).map(move |i| b * NANO.experts + i))
}

fn expand_mxfp4(src: &[u8], dst: &mut [f32]) {
    for (b, y) in src
        .as_chunks::<17>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<32>().0)
    {
        for (j, v) in y.iter_mut().enumerate() {
            *v = mxfp4::dequant(b[0], (b[1 + j % 16] >> (4 * (j / 16))) & 15);
        }
    }
}

fn mxfp4_energy(raw: &[u8]) -> f64 {
    let mut x = [0.; 32];
    raw.as_chunks::<17>()
        .0
        .iter()
        .map(|b| {
            expand_mxfp4(b, &mut x);
            x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
        })
        .sum()
}

#[inline]
fn is_exact_pm_zero(v: f32) -> bool {
    (v.to_bits() & 0x7fff_ffff) == 0
}

#[inline]
fn mxfp4_nibble_is_zero(block: &[u8], j: usize) -> bool {
    // Both code 0 (+0.0) and code 8 (-0.0) satisfy (code & 7) == 0.
    (((block[1 + j % 16] >> (4 * (j / 16))) & 15) & 7) == 0
}

/// Exact `±0.0` dead-neuron compaction across `W1 [4096 x 768]` and `W2 [768 x 4096]`.
/// Returns `(live_indices_padded_to_4, dead_count)`.
/// Any neuron whose `W1` row OR `W2` column is identically `±0.0` is stripped with 0-ULP equivalence.
pub fn compact_dead_neurons(raw: &[u8], neuron_order: Option<&[usize]>) -> (Vec<usize>, usize) {
    let (up, down) = raw.split_at(raw.len() / 2);
    let up_row_bytes = NANO.latent / 32 * 17;
    let down_row_bytes = NANO.hidden / 32 * 17;
    debug_assert_eq!(up.len(), NANO.hidden * up_row_bytes);
    debug_assert_eq!(down.len(), NANO.latent * down_row_bytes);

    let mut w1_dead = vec![false; NANO.hidden];
    let mut w1_energy = vec![0.0f64; NANO.hidden];
    for (c, row) in up.chunks_exact(up_row_bytes).enumerate() {
        let mut dead = true;
        let mut e = 0.0f64;
        for blk in row.as_chunks::<17>().0 {
            for j in 0..32 {
                if !mxfp4_nibble_is_zero(blk, j) {
                    dead = false;
                    let v = mxfp4::dequant(blk[0], (blk[1 + j % 16] >> (4 * (j / 16))) & 15);
                    if !is_exact_pm_zero(v) {
                        e += (v as f64) * (v as f64);
                    }
                }
            }
        }
        w1_dead[c] = dead;
        w1_energy[c] = e;
    }

    let mut w2_dead = vec![true; NANO.hidden];
    let mut w2_energy = vec![0.0f64; NANO.hidden];
    for row in down.chunks_exact(down_row_bytes) {
        for (bi, blk) in row.as_chunks::<17>().0.iter().enumerate() {
            let base = bi * 32;
            for j in 0..32 {
                let c = base + j;
                if !mxfp4_nibble_is_zero(blk, j) {
                    w2_dead[c] = false;
                    let v = mxfp4::dequant(blk[0], (blk[1 + j % 16] >> (4 * (j / 16))) & 15);
                    if !is_exact_pm_zero(v) {
                        w2_energy[c] += (v as f64) * (v as f64);
                    }
                }
            }
        }
    }

    let mut live = Vec::with_capacity(NANO.hidden);
    if let Some(order) = neuron_order {
        let mut seen = vec![false; NANO.hidden];
        for &c in order {
            if c < NANO.hidden && !seen[c] {
                seen[c] = true;
                if !w1_dead[c] && !w2_dead[c] {
                    live.push(c);
                }
            }
        }
        for c in 0..NANO.hidden {
            if !seen[c] && !w1_dead[c] && !w2_dead[c] {
                live.push(c);
            }
        }
    } else {
        for c in 0..NANO.hidden {
            if !w1_dead[c] && !w2_dead[c] {
                live.push(c);
            }
        }
        // Rank by zero-calibration w-only sensitivity: ||W1[c]||^2 * ||W2[:, c]||^2.
        live.sort_unstable_by(|&a, &b| {
            let sa = w1_energy[a] * w2_energy[a];
            let sb = w1_energy[b] * w2_energy[b];
            sb.total_cmp(&sa).then(a.cmp(&b))
        });
    }
    let dead_count = NANO.hidden - live.len();
    (live, dead_count)
}

/// Encode a single 768-element rotated vector against a universal SoA i8 codebook.
/// Uses RMS initialization + 3 iterations of alternating optimal-scale (`xy / yy`) fitting.
/// Returns `(scale_f16, indices[n_vecs], signs[n_vecs])`.
fn encode_vec768(
    x: &[f32; NANO.latent],
    rate: VqRate,
    codebooks: &[i8; CODEBOOKS_BYTES],
) -> Result<(f16, [u8; 384], [u8; 384])> {
    let dim = rate.dim();
    let k = rate.k();
    let anti = rate.antipodal();
    let cb = cb_slice(codebooks, rate);
    let stride = rate.cb_entries();
    let n_vecs = NANO.latent / dim;

    let mut s2 = 0.0f64;
    for &v in x {
        s2 += (v as f64) * (v as f64);
    }
    if s2 == 0.0 {
        return Ok((f16::ZERO, [0; 384], [0; 384]));
    }
    let mut cn2 = [0.0f32; 64];
    let mut cb_s2 = 0.0f64;
    for j in 0..k {
        let mut norm = 0.0f32;
        for d in 0..dim {
            let c = cb[d * stride + j] as f32;
            norm += c * c;
        }
        cn2[j] = norm;
        cb_s2 += norm as f64;
    }
    let cb_rms = (cb_s2 / (k * dim) as f64).sqrt();
    let rms = (s2 / NANO.latent as f64).sqrt();
    let mut scale = (rms / cb_rms) as f32;
    let mut indices = [0u8; 384];
    let mut signs = [0u8; 384];

    for iter in 0..4 {
        let mut xy = 0.0f64;
        let mut yy = 0.0f64;
        for t in 0..n_vecs {
            let base = t * dim;
            let mut bi = 0usize;
            let mut bs = 0u8;
            let mut bd = f32::INFINITY;
            for j in 0..k {
                let mut dot = 0.0f32;
                for d in 0..dim {
                    dot += x[base + d] * cb[d * stride + j] as f32;
                }
                if anti {
                    let ad = dot.abs();
                    let dist = cn2[j] * scale - 2.0 * ad;
                    if dist < bd {
                        bd = dist;
                        bi = j;
                        bs = u8::from(dot < 0.0);
                    }
                } else {
                    let dist = cn2[j] * scale - 2.0 * dot;
                    if dist < bd {
                        bd = dist;
                        bi = j;
                    }
                }
            }
            indices[t] = bi as u8;
            signs[t] = bs;
            if iter < 3 {
                let sf = if bs != 0 { -1.0f64 } else { 1.0f64 };
                for d in 0..dim {
                    let cv = cb[d * stride + bi] as f64 * sf;
                    xy += x[base + d] as f64 * cv;
                    yy += cv * cv;
                }
            }
        }
        if iter < 3 && yy > 0.0 && xy > 0.0 {
            scale = (xy / yy) as f32;
        }
    }
    let scale_f16 = f16::from_f32(scale);
    if !scale_f16.is_finite() {
        return Err("invalid OXQ2H scale".into());
    }
    Ok((scale_f16, indices, signs))
}

/// Encode a W2 column with coordinate order `[b][st][d][lane]` matching zero-shuffle `.S` decode.
fn encode_w2_col(
    x: &[f32; NANO.latent],
    rate: VqRate,
    codebooks: &[i8; CODEBOOKS_BYTES],
    out: &mut [u8],
) -> Result<f16> {
    let dim = rate.dim();
    let n_blks = rate.w2_blocks();
    let blk_sz = rate.block_bytes();
    let mut permuted = [0.0f32; NANO.latent];
    for b in 0..n_blks {
        for st in 0..4 {
            let out_base = b * 64 * dim + st * 16 * dim;
            for lane in 0..16 {
                let v = b * 64 + st * 16 + lane;
                for d in 0..dim {
                    permuted[v * dim + d] = x[out_base + d * 16 + lane];
                }
            }
        }
    }
    let (scale, indices, signs) = encode_vec768(&permuted, rate, codebooks)?;
    out.fill(0);
    for b in 0..n_blks {
        let blk = &mut out[b * blk_sz..][..blk_sz];
        for st in 0..4 {
            for lane in 0..16 {
                let v = b * 64 + st * 16 + lane;
                let idx = indices[v];
                blk[16 * (st / 2) + lane] |= (idx & 0x0f) << (4 * (st & 1));
                if rate.has_hi2() {
                    blk[32 + lane] |= ((idx >> 4) & 3) << (2 * st);
                }
                if rate.has_sgn_plane() && signs[v] != 0 {
                    let s_off = if rate.has_hi2() { 48 } else { 32 };
                    blk[s_off + st * 2 + lane / 8] |= 1 << (lane % 8);
                }
            }
        }
    }
    Ok(scale)
}

/// Quantize one 256-element rotated chunk into symmetric 4-bit `q in [-8, 7]` stored as `u = q + 8`.
fn quant_q4h_chunk(seg: &[f32; 256]) -> Result<(f16, [u8; 256])> {
    let peak = seg.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
    if peak == 0.0 {
        return Ok((f16::ZERO, [8u8; 256]));
    }
    let scale = f16::from_f32(peak / 7.0);
    if !scale.is_finite() {
        return Err("invalid OXQ2H Q4_HAD scale".into());
    }
    let sc = scale.to_f32();
    let inv = if sc == 0.0 { 0.0 } else { sc.recip() };
    let mut u = [8u8; 256];
    for (dst, &v) in u.iter_mut().zip(seg) {
        let q = (v * inv).round_ties_even().clamp(-8.0, 7.0) as i8;
        *dst = (q + 8) as u8;
    }
    Ok((scale, u))
}

/// Pack one raw MXFP4 expert (`W1` + `W2`) into `OXQ2H` format with dead-neuron compaction.
/// Returns `(packed_blob, n_live_g, dead_count)`.
pub fn pack_expert(
    raw: &[u8],
    w1_rate: VqRate,
    w2_rate: VqRate,
    codebooks: &[i8; CODEBOOKS_BYTES],
    neuron_order: Option<&[usize]>,
) -> Result<(Vec<u8>, u16, usize)> {
    let (blob, n_live_g, _n_salient_g, dead) =
        pack_expert_dual(raw, 0.0, w1_rate, w2_rate, codebooks, neuron_order)?;
    Ok((blob, n_live_g, dead))
}

/// Pack one raw MXFP4 expert into dual-tier `OXQ2H-TITAN` (when `salient_frac > 0`) or pure-VQ.
/// Returns `(packed_blob, n_live_g, n_salient_g, dead_count)`.
pub fn pack_expert_dual(
    raw: &[u8],
    salient_frac: f64,
    w1_rate: VqRate,
    w2_rate: VqRate,
    codebooks: &[i8; CODEBOOKS_BYTES],
    neuron_order: Option<&[usize]>,
) -> Result<(Vec<u8>, u16, u16, usize)> {
    if raw.len() != RAW_EXPERT_BYTES {
        return Err("invalid OXQ2H source expert size".into());
    }
    let (live, dead_count) = compact_dead_neurons(raw, neuron_order);
    let n_live4 = live.len().div_ceil(4) * 4;
    let n_live_g = n_live4 / 4;
    if n_live_g == 0 {
        return Ok((Vec::new(), 0, 0, dead_count));
    }
    let n_salient_g = if salient_frac > 0.0 {
        if w1_rate != VqRate::Vq4_6 || w2_rate != VqRate::Vq4_6 {
            return Err("OXQ2H-TITAN dual-tier requires Vq4_6 body codec".into());
        }
        ((live.len() as f64 * salient_frac).round() as usize)
            .div_ceil(4)
            .min(n_live_g)
    } else {
        0
    };
    let n_body_g = n_live_g - n_salient_g;
    let n_hi4 = n_salient_g * 4;
    let n_lo4 = n_body_g * 4;
    let total = expert_byte_len(n_live_g as u16, n_salient_g as u16, w1_rate, w2_rate);
    let mut blob = vec![0u8; total];
    let (w1_hi_sc, rest) = blob.split_at_mut(n_salient_g * 24);
    let (w2_hi_sc, rest) = rest.split_at_mut(n_salient_g * 24);
    let (w1_lo_sc, rest) = rest.split_at_mut(n_lo4 * 2);
    let (w2_lo_sc, rest) = rest.split_at_mut(n_lo4 * 2);
    let (w1_hi_pay, rest) = rest.split_at_mut(n_salient_g * Q4H_GROUP_BYTES);
    let (w1_lo_pay, rest) = rest.split_at_mut(n_body_g * w1_rate.group_bytes());
    let (w2_hi_pay, w2_lo_pay) = rest.split_at_mut(n_hi4 * Q4H_COL_BYTES);

    let (up, down) = raw.split_at(raw.len() / 2);
    let up_row_bytes = NANO.latent / 32 * 17;
    let down_row_bytes = NANO.hidden / 32 * 17;
    let up_rows = up.chunks_exact(up_row_bytes).collect::<Vec<_>>();
    let down_rows = down.chunks_exact(down_row_bytes).collect::<Vec<_>>();

    // 1) W1 Head (Q4_HAD block-256)
    if n_salient_g > 0 {
        w1_hi_pay
            .par_chunks_exact_mut(Q4H_GROUP_BYTES)
            .zip(w1_hi_sc.par_chunks_exact_mut(24))
            .enumerate()
            .try_for_each(|(g, (g_out, sc_out))| -> Result<()> {
                g_out.fill(0);
                // Initialize packed nibbles to 8 (zero) for any padded tail rows.
                for b in g_out.iter_mut() {
                    *b = 0x88;
                }
                for r in 0..4 {
                    let Some(&c) = live.get(g * 4 + r) else {
                        for ch in 0..3 {
                            sc_out[ch * 8 + r * 2..][..2].copy_from_slice(&f16::ZERO.to_le_bytes());
                        }
                        continue;
                    };
                    let mut x = [0.0f32; NANO.latent];
                    expand_mxfp4(up_rows[c], &mut x);
                    rotation::rotate(&mut x);
                    for ch in 0..3 {
                        let seg: &[f32; 256] = x[ch * 256..(ch + 1) * 256].try_into().unwrap();
                        let (scale, u) = quant_q4h_chunk(seg)?;
                        sc_out[ch * 8 + r * 2..][..2].copy_from_slice(&scale.to_le_bytes());
                        for b in 0..4 {
                            for st in 0..4 {
                                let step_off = ((ch * 4 + b) * 4 + st) * 32;
                                for v_in in 0..4 {
                                    let lane = r * 4 + v_in;
                                    let v = (b * 16 + st * 4 + v_in) * 4;
                                    g_out[step_off + lane] = u[v] | (u[v + 1] << 4);
                                    g_out[step_off + 16 + lane] = u[v + 2] | (u[v + 3] << 4);
                                }
                            }
                        }
                    }
                }
                Ok(())
            })?;
    }

    // 2) W1 Body (OXVQ)
    let w1_n_chunks = w1_rate.n_chunks();
    let w1_blk_sz = w1_rate.block_bytes();
    let w1_g_bytes = w1_rate.group_bytes();
    w1_lo_pay
        .par_chunks_exact_mut(w1_g_bytes)
        .zip(w1_lo_sc.par_chunks_exact_mut(8))
        .enumerate()
        .try_for_each(|(g, (g_out, sc_out))| -> Result<()> {
            for r in 0..4 {
                let idx_pos = n_hi4 + g * 4 + r;
                let Some(&c) = live.get(idx_pos) else {
                    sc_out[2 * r..2 * r + 2].copy_from_slice(&f16::ZERO.to_le_bytes());
                    continue;
                };
                let mut x = [0.0f32; NANO.latent];
                expand_mxfp4(up_rows[c], &mut x);
                rotation::rotate(&mut x);
                let (scale, indices, signs) = encode_vec768(&x, w1_rate, codebooks)?;
                sc_out[2 * r..2 * r + 2].copy_from_slice(&scale.to_le_bytes());
                for ch in 0..w1_n_chunks {
                    for b in 0..4 {
                        let blk_idx = ch * 4 + b;
                        let blk = &mut g_out[blk_idx * w1_blk_sz..][..w1_blk_sz];
                        for st in 0..4 {
                            for v_in in 0..4 {
                                let v = blk_idx * 16 + st * 4 + v_in;
                                let lane = r * 4 + v_in;
                                let idx = indices[v];
                                blk[16 * (st / 2) + lane] |= (idx & 0x0f) << (4 * (st & 1));
                                if w1_rate.has_hi2() {
                                    blk[32 + lane] |= ((idx >> 4) & 3) << (2 * st);
                                }
                                if w1_rate.has_sgn_plane() && signs[v] != 0 {
                                    let s_off = if w1_rate.has_hi2() { 48 } else { 32 };
                                    blk[s_off + st * 2 + lane / 8] |= 1 << (lane % 8);
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        })?;

    // 3) W2 Head (Q4_HAD block-256 column-major, zero-shuffle [b][st][d][lane])
    if n_hi4 > 0 {
        w2_hi_pay
            .par_chunks_exact_mut(Q4H_COL_BYTES)
            .zip(w2_hi_sc.par_chunks_exact_mut(6))
            .enumerate()
            .try_for_each(|(pos, (c_out, sc_out))| -> Result<()> {
                let Some(&c) = live.get(pos) else {
                    c_out.fill(0x88);
                    sc_out.fill(0);
                    return Ok(());
                };
                let mut x = [0.0f32; NANO.latent];
                for (v, row) in x.iter_mut().zip(&down_rows) {
                    let b = &row[c / 32 * 17..];
                    *v = mxfp4::dequant(b[0], (b[1 + c % 16] >> (4 * (c % 32 / 16))) & 15);
                }
                rotation::rotate(&mut x);
                for blk in 0..3 {
                    let mut permuted = [0.0f32; 256];
                    for st in 0..4 {
                        let base = blk * 256 + st * 64;
                        for lane in 0..16 {
                            for d in 0..4 {
                                permuted[(st * 16 + lane) * 4 + d] = x[base + d * 16 + lane];
                            }
                        }
                    }
                    let (scale, u) = quant_q4h_chunk(&permuted)?;
                    sc_out[blk * 2..blk * 2 + 2].copy_from_slice(&scale.to_le_bytes());
                    for st in 0..4 {
                        let step_off = blk * 128 + st * 32;
                        for lane in 0..16 {
                            let v = (st * 16 + lane) * 4;
                            c_out[step_off + lane] = u[v] | (u[v + 1] << 4);
                            c_out[step_off + 16 + lane] = u[v + 2] | (u[v + 3] << 4);
                        }
                    }
                }
                Ok(())
            })?;
    }

    // 4) W2 Body (OXVQ column-major)
    let w2_p768 = w2_rate.payload768();
    w2_lo_pay
        .par_chunks_exact_mut(w2_p768)
        .zip(w2_lo_sc.par_chunks_exact_mut(2))
        .enumerate()
        .try_for_each(|(pos, (c_out, sc_out))| -> Result<()> {
            let Some(&c) = live.get(n_hi4 + pos) else {
                sc_out.copy_from_slice(&f16::ZERO.to_le_bytes());
                return Ok(());
            };
            let mut x = [0.0f32; NANO.latent];
            for (v, row) in x.iter_mut().zip(&down_rows) {
                let b = &row[c / 32 * 17..];
                *v = mxfp4::dequant(b[0], (b[1 + c % 16] >> (4 * (c % 32 / 16))) & 15);
            }
            rotation::rotate(&mut x);
            let scale = encode_w2_col(&x, w2_rate, codebooks, c_out)?;
            sc_out.copy_from_slice(&scale.to_le_bytes());
            Ok(())
        })?;

    Ok((blob, n_live_g as u16, n_salient_g as u16, dead_count))
}

fn allocate_profile(profile: Profile, scores: &mut [(usize, f64)]) -> Vec<(VqRate, VqRate)> {
    let mut rates = vec![(VqRate::Vq4Anti6, VqRate::Vq4Anti6); KEYS];
    if let Some(u) = profile.uniform_rate() {
        rates.fill((u, u));
        return rates;
    }
    scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let n = scores.len();
    let (r_hi, r_mid, r_lo, p_hi, p_mid) = match profile {
        Profile::Hybrid => (VqRate::Vq3_6, VqRate::Vq4Anti6, VqRate::Vq4_6, 0.25, 0.50),
        Profile::FastHybrid => (
            VqRate::Vq2_4,
            VqRate::Vq3Anti4,
            VqRate::Vq3Anti4,
            0.25,
            0.75,
        ),
        Profile::Fast3Tier => (VqRate::Vq2_4, VqRate::Vq3Anti4, VqRate::Vq4_6, 0.25, 0.50),
        Profile::Qual => (VqRate::Vq3_6, VqRate::Vq4Anti6, VqRate::Vq4_6, 0.35, 0.50),
        _ => unreachable!(),
    };
    let n_hi = (n as f64 * p_hi).round() as usize;
    let n_mid = (n as f64 * p_mid).round() as usize;
    for (rank, &(k, _)) in scores.iter().enumerate() {
        let r = if rank < n_hi {
            r_hi
        } else if rank < n_hi + n_mid {
            r_mid
        } else {
            r_lo
        };
        rates[k] = (r, r);
    }
    rates
}

/// Convert a Nano GGUF or safetensors checkpoint to an `.oxq2h` pack.
pub fn convert(
    checkpoint: &Path,
    output: &Path,
    profile: Profile,
    w2_override: Option<VqRate>,
) -> Result<()> {
    let plan = Files::stq_source(checkpoint)?;
    let source = |k: usize| plan.blocks[k / NANO.experts].1.experts[k % NANO.experts].raw();
    let mut scores = Vec::new();
    let titan_frac = profile.titan_frac().unwrap_or(0.0);
    if profile.uniform_rate().is_none() {
        for k in keys(&plan) {
            scores.push((k, mxfp4_energy(&source(k)?)));
        }
    }
    let mut rates = allocate_profile(profile, &mut scores);
    if let Some(w2) = w2_override {
        for (_, dst) in &mut rates {
            *dst = w2;
        }
    }
    write_records(
        &plan,
        output,
        &DEFAULT_CODEBOOKS,
        titan_frac,
        |k| Ok(rates[k]),
        source,
    )
}

/// Convert using an explicit `nemo_xray` v1 sensitivity profile JSON.
pub fn convert_xray(
    checkpoint: &Path,
    output: &Path,
    profile_path: &Path,
    fast_codecs: bool,
    w2_override: Option<VqRate>,
) -> Result<()> {
    let plan = Files::stq_source(checkpoint)?;
    let rates = xray_rates(&plan, profile_path, fast_codecs, w2_override)?;
    write_records(
        &plan,
        output,
        &DEFAULT_CODEBOOKS,
        0.0,
        |k| Ok(rates[k]),
        |k| plan.blocks[k / NANO.experts].1.experts[k % NANO.experts].raw(),
    )
}

fn xray_rates(
    plan: &Plan,
    path: &Path,
    fast_codecs: bool,
    w2_override: Option<VqRate>,
) -> Result<Vec<(VqRate, VqRate)>> {
    use serde::Deserialize;
    #[derive(Deserialize)]
    struct XProfile {
        version: u32,
        checkpoint: String,
        layers: Vec<Layer>,
    }
    #[derive(Deserialize)]
    struct Layer {
        layer: usize,
        experts: Vec<Expert>,
    }
    #[derive(Deserialize)]
    struct Expert {
        expert_id: usize,
        bucket: String,
    }
    let bytes = crate::weights::json(path, 16 << 20)?;
    let mut profile: XProfile = serde_json::from_slice(&bytes)
        .map_err(|e| format!("invalid xray profile {}: {e}", path.display()))?;
    if profile.version != 1 {
        return Err("unsupported xray profile version".into());
    }
    if profile.checkpoint
        != blake3::Hash::from(plan.checkpoint_fingerprint)
            .to_hex()
            .as_str()
    {
        return Err("xray checkpoint fingerprint mismatch".into());
    }
    let layers = plan
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, (_, w))| !w.experts.is_empty());
    if profile.layers.len() != layers.clone().count() {
        return Err("xray routed layer count mismatch".into());
    }
    profile.layers.sort_unstable_by_key(|l| l.layer);
    let mut rates = vec![(VqRate::Vq4Anti6, VqRate::Vq4Anti6); KEYS];
    let (r_hi, r_mid, r_lo) = if fast_codecs {
        (VqRate::Vq2_4, VqRate::Vq3Anti4, VqRate::Vq4_6)
    } else {
        (VqRate::Vq3_6, VqRate::Vq4Anti6, VqRate::Vq4_6)
    };
    for ((block, (_, w)), mut layer) in layers.zip(profile.layers) {
        if block != layer.layer || layer.experts.len() != w.experts.len() {
            return Err(format!(
                "xray layer ID or expert count mismatch at block {block}"
            ));
        }
        layer.experts.sort_unstable_by_key(|e| e.expert_id);
        for (id, expert) in layer.experts.into_iter().enumerate() {
            if id != expert.expert_id {
                return Err(format!(
                    "missing or duplicate xray expert at block {block}, ID {id}"
                ));
            }
            let r = match expert.bucket.as_str() {
                "High" => r_hi,
                "SafeUnknown" => r_mid,
                "ForeignSpecialist" => r_lo,
                _ => {
                    return Err(format!(
                        "invalid xray bucket at block {block}, ID {id}: {}",
                        expert.bucket
                    ))
                }
            };
            rates[block * NANO.experts + id] = (r, w2_override.unwrap_or(r));
        }
    }
    Ok(rates)
}

/// Convert using a custom per-(block, expert) `(w1_rate, w2_rate)` callback.
pub fn convert_with_rates(
    checkpoint: &Path,
    output: &Path,
    rate: impl Fn(usize, usize) -> Result<(VqRate, VqRate)>,
) -> Result<()> {
    let plan = Files::stq_source(checkpoint)?;
    write_records(
        &plan,
        output,
        &DEFAULT_CODEBOOKS,
        0.0,
        |k| rate(k / NANO.experts, k % NANO.experts),
        |k| plan.blocks[k / NANO.experts].1.experts[k % NANO.experts].raw(),
    )
}

fn write_records(
    plan: &Plan,
    output: &Path,
    codebooks: &[i8; CODEBOOKS_BYTES],
    salient_frac: f64,
    rate: impl Fn(usize) -> Result<(VqRate, VqRate)>,
    source: impl Fn(usize) -> Result<Vec<u8>>,
) -> Result<()> {
    let count = keys(plan).count();
    if count == 0 {
        return Err("checkpoint has no routed experts".into());
    }
    let mut header = Vec::with_capacity(header_total_bytes(count));
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&plan.checkpoint_fingerprint);
    header.extend_from_slice(&0u32.to_le_bytes()); // version_flags
    header.extend_from_slice(&(count as u32).to_le_bytes());
    header.extend_from_slice(&(NANO.latent as u32).to_le_bytes());
    header.extend_from_slice(&(NANO.hidden as u32).to_le_bytes());
    header.extend_from_slice(&(CODEBOOKS_BYTES as u32).to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes()); // reserved
    for &b in codebooks {
        header.push(b as u8);
    }

    let data_start = data_start_offset(count);
    let mut tmp = tempfile::NamedTempFile::new_in(output.parent().unwrap_or(Path::new(".")))
        .map_err(io_error)?;
    tmp.seek(SeekFrom::Start(data_start as u64))
        .map_err(io_error)?;

    let mut offset = data_start;
    let mut total_dead = 0u64;
    let mut total_live = 0u64;
    for k in keys(plan) {
        let (w1_rate, w2_rate) = rate(k)?;
        let raw = source(k)?;
        let (packed, n_live_g, n_salient_g, dead) =
            pack_expert_dual(&raw, salient_frac, w1_rate, w2_rate, codebooks, None)?;
        total_dead += dead as u64;
        total_live += n_live_g as u64 * 4;
        let digest = blake3::hash(&packed);
        header.extend_from_slice(&(offset as u64).to_le_bytes());
        header.extend_from_slice(&n_live_g.to_le_bytes());
        header.extend_from_slice(&n_salient_g.to_le_bytes());
        header.push(w1_rate as u8);
        header.push(w2_rate as u8);
        header.extend_from_slice(&0u16.to_le_bytes()); // flags
        header.extend_from_slice(digest.as_bytes());
        tmp.write_all(&packed).map_err(io_error)?;
        offset = offset
            .checked_add(packed.len())
            .ok_or("OXQ2H file size overflow")?;
    }
    let header_hash = blake3::hash(&header);
    header.extend_from_slice(header_hash.as_bytes());
    let pad = data_start - header.len();
    header.resize(header.len() + pad, 0);
    tmp.rewind().map_err(io_error)?;
    tmp.write_all(&header).map_err(io_error)?;
    tmp.as_file().sync_all().map_err(io_error)?;
    tmp.persist_noclobber(output).map_err(|e| e.to_string())?;
    let payload_bytes = offset - data_start;
    eprintln!(
        "OXQ2H packed {count} experts: live4={total_live} dead_stripped={total_dead} payload={:.3} GiB ({payload_bytes} bytes)",
        payload_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    Ok(())
}

fn io_error(e: std::io::Error) -> String {
    e.to_string()
}

// ============================================================================
// Activation Preparation (shared once per layer across all 10 experts!)
// ============================================================================

/// Pre-rotated, SoA-deinterleaved Q8 activation buffer ready for `.S` `oxe_vq_w1_*`.
pub(crate) struct PreparedX {
    /// Raw SoA bytes: max 6 KiB (for M=5..=8).
    q: [u8; 6144],
    /// Chunk scales: max 6 chunks * 8 tokens = 48 floats.
    scales: [f32; 48],
    dim: usize,
    m: usize,
    n_chunks: usize,
}

impl PreparedX {
    pub(crate) fn new() -> Self {
        Self {
            q: [0; 6144],
            scales: [0.0; 48],
            dim: 0,
            m: 0,
            n_chunks: 0,
        }
    }

    /// Prepare `M` rotated `768`-element rows for a given `VqRate`.
    /// `rows` must hold at least `M` contiguous `768`-float rotated rows.
    pub(crate) fn prepare(&mut self, rate: VqRate, rotated_rows: &[f32], m: usize) {
        debug_assert!((1..=8).contains(&m));
        debug_assert!(rotated_rows.len() >= m * NANO.latent);
        let dim = rate.dim();
        let n_chunks = rate.n_chunks();
        let chunk_cols = NANO.latent / n_chunks;
        let q_stride = if m == 1 {
            16 * dim
        } else if m <= 4 {
            16 * dim * 4
        } else {
            16 * dim * 8
        };
        let sc_stride = if m == 1 {
            1
        } else if m <= 4 {
            4
        } else {
            8
        };
        self.dim = dim;
        self.m = m;
        self.n_chunks = n_chunks;
        let q_total = n_chunks * 4 * q_stride;
        self.q[..q_total].fill(0);
        self.scales[..n_chunks * sc_stride].fill(0.0);

        for tok in 0..m {
            let row = &rotated_rows[tok * NANO.latent..][..NANO.latent];
            for ch in 0..n_chunks {
                let c0 = ch * chunk_cols;
                let seg = &row[c0..c0 + chunk_cols];
                let peak = seg.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                let scale = peak / 127.0;
                let inv = if scale == 0.0 { 0.0 } else { scale.recip() };
                self.scales[ch * sc_stride + tok] = scale;
                for b in 0..4 {
                    let blk_col = b * 16 * dim;
                    let base_q = (ch * 4 + b) * q_stride;
                    for st in 0..4 {
                        for v_in in 0..4 {
                            let vec_col = blk_col + (st * 4 + v_in) * dim;
                            for d in 0..dim {
                                let qv = (seg[vec_col + d] * inv).round_ties_even() as i8;
                                let off = if m == 1 {
                                    // [dim][4 steps x 4B]
                                    base_q + d * 16 + st * 4 + v_in
                                } else if m <= 4 {
                                    // [4 steps][dim][4 tokens x 4B]
                                    base_q + st * (dim * 16) + d * 16 + tok * 4 + v_in
                                } else {
                                    // [4 steps][dim][2 panels x 4 tokens x 4B]
                                    let panel = tok / 4;
                                    let lane = tok % 4;
                                    base_q + st * (dim * 32) + d * 32 + panel * 16 + lane * 4 + v_in
                                };
                                self.q[off] = qv as u8;
                            }
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Portable Scalar Reference Kernels (0-ULP Contract with ARM64 .S!)
// ============================================================================

#[cfg(any(
    test,
    not(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))
))]
#[inline]
fn decode_idx_at(rate: VqRate, blk: &[u8], st: usize, lane: usize) -> (usize, bool) {
    let lo = (blk[16 * (st / 2) + lane] >> (4 * (st & 1))) & 0x0f;
    let hi = if rate.has_hi2() {
        (blk[32 + lane] >> (2 * st)) & 3
    } else {
        0
    };
    let sgn = if rate.has_sgn_plane() {
        let s_off = if rate.has_hi2() { 48 } else { 32 };
        ((blk[s_off + st * 2 + lane / 8] >> (lane % 8)) & 1) != 0
    } else {
        false
    };
    ((lo | (hi << 4)) as usize, sgn)
}

#[cfg(any(
    test,
    not(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))
))]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub(crate) fn w1_ref(
    rate: VqRate,
    w_pay: &[u8],
    x_q: &PreparedX,
    out: &mut [f32],
    codebooks: &[i8; CODEBOOKS_BYTES],
    w_sc: &[u8],
    n_live_g: usize,
    out_stride: usize,
) {
    let m = x_q.m;
    let dim = rate.dim();
    let n_chunks = rate.n_chunks();
    let blk_sz = rate.block_bytes();
    let g_bytes = rate.group_bytes();
    let cb = cb_slice(codebooks, rate);
    let cb_stride = rate.cb_entries();
    let q_stride = if m == 1 {
        16 * dim
    } else if m <= 4 {
        16 * dim * 4
    } else {
        16 * dim * 8
    };
    let sc_stride = if m == 1 {
        1
    } else if m <= 4 {
        4
    } else {
        8
    };
    for g in 0..n_live_g {
        let g_w = &w_pay[g * g_bytes..][..g_bytes];
        let mut sums = [[0.0f32; 4]; 8];
        for ch in 0..n_chunks {
            let mut acc = [[0i32; 4]; 8];
            for b in 0..4 {
                let blk = &g_w[(ch * 4 + b) * blk_sz..][..blk_sz];
                let base_q = (ch * 4 + b) * q_stride;
                for st in 0..4 {
                    for r in 0..4 {
                        for v_in in 0..4 {
                            let lane = r * 4 + v_in;
                            let (mut idx, sgn) = decode_idx_at(rate, blk, st, lane);
                            if rate == VqRate::Vq3Anti4 && sgn {
                                idx += 16;
                            }
                            let flip = rate == VqRate::Vq4Anti6 && sgn;
                            for d in 0..dim {
                                let mut wv = cb[d * cb_stride + idx];
                                if flip {
                                    wv = wv.wrapping_neg();
                                }
                                let wi = wv as i32;
                                for tok in 0..m {
                                    let off = if m == 1 {
                                        base_q + d * 16 + st * 4 + v_in
                                    } else if m <= 4 {
                                        base_q + st * (dim * 16) + d * 16 + tok * 4 + v_in
                                    } else {
                                        let panel = tok / 4;
                                        let l = tok % 4;
                                        base_q
                                            + st * (dim * 32)
                                            + d * 32
                                            + panel * 16
                                            + l * 4
                                            + v_in
                                    };
                                    acc[tok][r] += wi * (x_q.q[off] as i8 as i32);
                                }
                            }
                        }
                    }
                }
            }
            for tok in 0..m {
                let xs = x_q.scales[ch * sc_stride + tok];
                for r in 0..4 {
                    sums[tok][r] = (acc[tok][r] as f32).mul_add(xs, sums[tok][r]);
                }
            }
        }
        for r in 0..4 {
            let ws =
                f16::from_le_bytes([w_sc[(g * 4 + r) * 2], w_sc[(g * 4 + r) * 2 + 1]]).to_f32();
            for tok in 0..m {
                out[tok * out_stride + g * 4 + r] = sums[tok][r] * ws;
            }
        }
    }
}

#[cfg(any(
    test,
    not(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))
))]
pub(crate) fn w2_col_ref(
    rate: VqRate,
    w_col: &[u8],
    scale: f32,
    codebooks: &[i8; CODEBOOKS_BYTES],
    offsets: &[usize],
    values: &[f32],
    out: &mut [f32],
) {
    let dim = rate.dim();
    let n_blks = rate.w2_blocks();
    let blk_sz = rate.block_bytes();
    let cb = cb_slice(codebooks, rate);
    let cb_stride = rate.cb_entries();
    for b in 0..n_blks {
        let blk = &w_col[b * blk_sz..][..blk_sz];
        for st in 0..4 {
            for d in 0..dim {
                let oo = b * 64 * dim + st * 16 * dim + d * 16;
                let mut wv = [0.0f32; 16];
                for (lane, wv_slot) in wv.iter_mut().enumerate() {
                    let (mut idx, sgn) = decode_idx_at(rate, blk, st, lane);
                    if rate == VqRate::Vq3Anti4 && sgn {
                        idx += 16;
                    }
                    let mut v = cb[d * cb_stride + idx];
                    if rate == VqRate::Vq4Anti6 && sgn {
                        v = v.wrapping_neg();
                    }
                    *wv_slot = v as f32;
                }
                for (&off, &h) in offsets.iter().zip(values) {
                    let factor = h * scale;
                    let dst = &mut out[off / 4 + oo..][..16];
                    for (y, &w) in dst.iter_mut().zip(&wv) {
                        *y = w.mul_add(factor, *y);
                    }
                }
            }
        }
    }
}

#[cfg(any(
    test,
    not(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))
))]
#[allow(clippy::needless_range_loop)]
pub(crate) fn q4h_w1_ref(
    w_pay: &[u8],
    x_q: &PreparedX,
    out: &mut [f32],
    w_sc: &[u8],
    n_hi_g: usize,
    out_stride: usize,
) {
    let m = x_q.m;
    let q_stride = if m == 1 {
        64
    } else if m <= 4 {
        256
    } else {
        512
    };
    let sc_stride = if m == 1 {
        1
    } else if m <= 4 {
        4
    } else {
        8
    };
    for g in 0..n_hi_g {
        let g_w = &w_pay[g * Q4H_GROUP_BYTES..][..Q4H_GROUP_BYTES];
        let mut sums = [[0.0f32; 4]; 8];
        for ch in 0..3 {
            let mut acc = [[0i32; 4]; 8];
            for b in 0..4 {
                let blk_off = (ch * 4 + b) * 128;
                let base_q = (ch * 4 + b) * q_stride;
                for st in 0..4 {
                    let step_off = blk_off + st * 32;
                    for r in 0..4 {
                        for v_in in 0..4 {
                            let lane = r * 4 + v_in;
                            let b0 = g_w[step_off + lane];
                            let b1 = g_w[step_off + 16 + lane];
                            let ws = [
                                (b0 & 0x0f) as i8 - 8,
                                (b0 >> 4) as i8 - 8,
                                (b1 & 0x0f) as i8 - 8,
                                (b1 >> 4) as i8 - 8,
                            ];
                            for (d, &w_val) in ws.iter().enumerate() {
                                let wi = w_val as i32;
                                for tok in 0..m {
                                    let off = if m == 1 {
                                        base_q + d * 16 + st * 4 + v_in
                                    } else if m <= 4 {
                                        base_q + st * 64 + d * 16 + tok * 4 + v_in
                                    } else {
                                        let panel = tok / 4;
                                        let l = tok % 4;
                                        base_q + st * 128 + d * 32 + panel * 16 + l * 4 + v_in
                                    };
                                    acc[tok][r] += wi * (x_q.q[off] as i8 as i32);
                                }
                            }
                        }
                    }
                }
            }
            for r in 0..4 {
                let sc_off = g * 24 + ch * 8 + r * 2;
                let wsc = f16::from_le_bytes([w_sc[sc_off], w_sc[sc_off + 1]]).to_f32();
                for tok in 0..m {
                    let factor = wsc * x_q.scales[ch * sc_stride + tok];
                    sums[tok][r] = (acc[tok][r] as f32).mul_add(factor, sums[tok][r]);
                }
            }
        }
        for r in 0..4 {
            for tok in 0..m {
                out[tok * out_stride + g * 4 + r] = sums[tok][r];
            }
        }
    }
}

#[cfg(any(
    test,
    not(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))
))]
pub(crate) fn q4h_w2_col_ref(
    w_col: &[u8],
    scales: &[f32; 3],
    offsets: &[usize],
    values: &[f32],
    out: &mut [f32],
) {
    for (blk, &sc) in scales.iter().enumerate().take(3) {
        for st in 0..4 {
            let step_off = blk * 128 + st * 32;
            for d in 0..4 {
                let oo = blk * 256 + st * 64 + d * 16;
                let mut wv = [0.0f32; 16];
                for lane in 0..16 {
                    let byte = w_col[step_off + (d / 2) * 16 + lane];
                    let nib = if (d & 1) == 0 { byte & 0x0f } else { byte >> 4 };
                    wv[lane] = (nib as i8 - 8) as f32;
                }
                for (&off, &h) in offsets.iter().zip(values) {
                    let factor = h * sc;
                    let dst = &mut out[off / 4 + oo..][..16];
                    for (y, &w) in dst.iter_mut().zip(&wv) {
                        *y = w.mul_add(factor, *y);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Handwritten ARM64 .S Bindings (Linux ELF & macOS Mach-O)
// ============================================================================

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub(crate) struct SparseCol {
    pub col_idx: u32,
    pub n: u32,
    pub off: [u16; 4],
    pub val: [f32; 4],
}

#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub(crate) struct SparseCol8 {
    pub col_idx: u32,
    pub n: u32,
    pub off: [u16; 8],
    pub val: [f32; 8],
}

#[cfg(all(
    nemo_stq_asm,
    not(feature = "portable-stq"),
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "macos"),
    target_endian = "little"
))]
mod arm {
    use super::{SparseCol, SparseCol8};
    #[cfg(target_os = "macos")]
    std::arch::global_asm!(".set OXE_DARWIN, 1");
    std::arch::global_asm!(include_str!("../csrc/oxe_vq_arm64.S"), options(raw));

    pub(super) type W1Fn = unsafe extern "C" fn(
        *const u8,
        *const u8,
        *mut f32,
        *const i8,
        *const f32,
        *const u8,
        usize,
        usize,
    );
    pub(super) type W2M1Fn = unsafe extern "C" fn(
        *const u8,
        *const u32,
        *const f32,
        *mut f32,
        *const i8,
        *const u8,
        usize,
    );
    pub(super) type W2BatchFn =
        unsafe extern "C" fn(*const u8, *const SparseCol, *mut f32, *const i8, *const u8, usize);
    pub(super) type W2Batch8Fn =
        unsafe extern "C" fn(*const u8, *const SparseCol8, *mut f32, *const i8, *const u8, usize);

    macro_rules! w1_syms {
        ($table:ident, $($name:ident),*) => {
            unsafe extern "C" {
                $(fn $name(w: *const u8, x: *const u8, out: *mut f32, cb: *const i8, x_sc: *const f32, w_sc: *const u8, n_live_g: usize, out_stride_bytes: usize);)*
            }
            pub(super) const $table: [W1Fn; 40] = [$($name),*];
        };
    }
    w1_syms!(
        W1,
        oxe_vq_w1_0_m1,
        oxe_vq_w1_0_m2,
        oxe_vq_w1_0_m3,
        oxe_vq_w1_0_m4,
        oxe_vq_w1_0_m5,
        oxe_vq_w1_0_m6,
        oxe_vq_w1_0_m7,
        oxe_vq_w1_0_m8,
        oxe_vq_w1_1_m1,
        oxe_vq_w1_1_m2,
        oxe_vq_w1_1_m3,
        oxe_vq_w1_1_m4,
        oxe_vq_w1_1_m5,
        oxe_vq_w1_1_m6,
        oxe_vq_w1_1_m7,
        oxe_vq_w1_1_m8,
        oxe_vq_w1_2_m1,
        oxe_vq_w1_2_m2,
        oxe_vq_w1_2_m3,
        oxe_vq_w1_2_m4,
        oxe_vq_w1_2_m5,
        oxe_vq_w1_2_m6,
        oxe_vq_w1_2_m7,
        oxe_vq_w1_2_m8,
        oxe_vq_w1_3_m1,
        oxe_vq_w1_3_m2,
        oxe_vq_w1_3_m3,
        oxe_vq_w1_3_m4,
        oxe_vq_w1_3_m5,
        oxe_vq_w1_3_m6,
        oxe_vq_w1_3_m7,
        oxe_vq_w1_3_m8,
        oxe_vq_w1_4_m1,
        oxe_vq_w1_4_m2,
        oxe_vq_w1_4_m3,
        oxe_vq_w1_4_m4,
        oxe_vq_w1_4_m5,
        oxe_vq_w1_4_m6,
        oxe_vq_w1_4_m7,
        oxe_vq_w1_4_m8
    );

    unsafe extern "C" {
        fn oxe_vq_w2_m1_0(
            w: *const u8,
            cols: *const u32,
            vals: *const f32,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );
        fn oxe_vq_w2_m1_1(
            w: *const u8,
            cols: *const u32,
            vals: *const f32,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );
        fn oxe_vq_w2_m1_2(
            w: *const u8,
            cols: *const u32,
            vals: *const f32,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );
        fn oxe_vq_w2_m1_3(
            w: *const u8,
            cols: *const u32,
            vals: *const f32,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );
        fn oxe_vq_w2_m1_4(
            w: *const u8,
            cols: *const u32,
            vals: *const f32,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );

        fn oxe_vq_w2_batch_0(
            w: *const u8,
            cols: *const SparseCol,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );
        fn oxe_vq_w2_batch_1(
            w: *const u8,
            cols: *const SparseCol,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );
        fn oxe_vq_w2_batch_2(
            w: *const u8,
            cols: *const SparseCol,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );
        fn oxe_vq_w2_batch_3(
            w: *const u8,
            cols: *const SparseCol,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );
        fn oxe_vq_w2_batch_4(
            w: *const u8,
            cols: *const SparseCol,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );

        fn oxe_vq_w2_batch8_0(
            w: *const u8,
            cols: *const SparseCol8,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );
        fn oxe_vq_w2_batch8_1(
            w: *const u8,
            cols: *const SparseCol8,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );
        fn oxe_vq_w2_batch8_2(
            w: *const u8,
            cols: *const SparseCol8,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );
        fn oxe_vq_w2_batch8_3(
            w: *const u8,
            cols: *const SparseCol8,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );
        fn oxe_vq_w2_batch8_4(
            w: *const u8,
            cols: *const SparseCol8,
            out: *mut f32,
            cb: *const i8,
            sc: *const u8,
            count: usize,
        );
    }

    pub(super) const W2_M1: [W2M1Fn; 5] = [
        oxe_vq_w2_m1_0,
        oxe_vq_w2_m1_1,
        oxe_vq_w2_m1_2,
        oxe_vq_w2_m1_3,
        oxe_vq_w2_m1_4,
    ];
    pub(super) const W2_BATCH: [W2BatchFn; 5] = [
        oxe_vq_w2_batch_0,
        oxe_vq_w2_batch_1,
        oxe_vq_w2_batch_2,
        oxe_vq_w2_batch_3,
        oxe_vq_w2_batch_4,
    ];
    pub(super) const W2_BATCH8: [W2Batch8Fn; 5] = [
        oxe_vq_w2_batch8_0,
        oxe_vq_w2_batch8_1,
        oxe_vq_w2_batch8_2,
        oxe_vq_w2_batch8_3,
        oxe_vq_w2_batch8_4,
    ];

    pub(super) type Q4hW1Fn =
        unsafe extern "C" fn(*const u8, *const u8, *mut f32, *const f32, *const u8, usize, usize);
    pub(super) type Q4hW2M1Fn =
        unsafe extern "C" fn(*const u8, *const u32, *const f32, *mut f32, *const u8, usize);
    pub(super) type Q4hW2BatchFn =
        unsafe extern "C" fn(*const u8, *const SparseCol, *mut f32, *const u8, usize);
    pub(super) type Q4hW2Batch8Fn =
        unsafe extern "C" fn(*const u8, *const SparseCol8, *mut f32, *const u8, usize);

    unsafe extern "C" {
        fn oxe_q4h_w1_m1(
            w: *const u8,
            x: *const u8,
            out: *mut f32,
            x_sc: *const f32,
            w_sc: *const u8,
            n_hi_g: usize,
            out_stride_bytes: usize,
        );
        fn oxe_q4h_w1_m2(
            w: *const u8,
            x: *const u8,
            out: *mut f32,
            x_sc: *const f32,
            w_sc: *const u8,
            n_hi_g: usize,
            out_stride_bytes: usize,
        );
        fn oxe_q4h_w1_m3(
            w: *const u8,
            x: *const u8,
            out: *mut f32,
            x_sc: *const f32,
            w_sc: *const u8,
            n_hi_g: usize,
            out_stride_bytes: usize,
        );
        fn oxe_q4h_w1_m4(
            w: *const u8,
            x: *const u8,
            out: *mut f32,
            x_sc: *const f32,
            w_sc: *const u8,
            n_hi_g: usize,
            out_stride_bytes: usize,
        );
        fn oxe_q4h_w1_m5(
            w: *const u8,
            x: *const u8,
            out: *mut f32,
            x_sc: *const f32,
            w_sc: *const u8,
            n_hi_g: usize,
            out_stride_bytes: usize,
        );
        fn oxe_q4h_w1_m6(
            w: *const u8,
            x: *const u8,
            out: *mut f32,
            x_sc: *const f32,
            w_sc: *const u8,
            n_hi_g: usize,
            out_stride_bytes: usize,
        );
        fn oxe_q4h_w1_m7(
            w: *const u8,
            x: *const u8,
            out: *mut f32,
            x_sc: *const f32,
            w_sc: *const u8,
            n_hi_g: usize,
            out_stride_bytes: usize,
        );
        fn oxe_q4h_w1_m8(
            w: *const u8,
            x: *const u8,
            out: *mut f32,
            x_sc: *const f32,
            w_sc: *const u8,
            n_hi_g: usize,
            out_stride_bytes: usize,
        );
        pub(super) fn oxe_q4h_w2_m1(
            w: *const u8,
            cols: *const u32,
            vals: *const f32,
            out: *mut f32,
            sc: *const u8,
            count: usize,
        );
        pub(super) fn oxe_q4h_w2_batch(
            w: *const u8,
            cols: *const SparseCol,
            out: *mut f32,
            sc: *const u8,
            count: usize,
        );
        pub(super) fn oxe_q4h_w2_batch8(
            w: *const u8,
            cols: *const SparseCol8,
            out: *mut f32,
            sc: *const u8,
            count: usize,
        );
    }

    pub(super) const Q4H_W1: [Q4hW1Fn; 8] = [
        oxe_q4h_w1_m1,
        oxe_q4h_w1_m2,
        oxe_q4h_w1_m3,
        oxe_q4h_w1_m4,
        oxe_q4h_w1_m5,
        oxe_q4h_w1_m6,
        oxe_q4h_w1_m7,
        oxe_q4h_w1_m8,
    ];
    pub(super) const Q4H_W2_M1: Q4hW2M1Fn = oxe_q4h_w2_m1;
    pub(super) const Q4H_W2_BATCH: Q4hW2BatchFn = oxe_q4h_w2_batch;
    pub(super) const Q4H_W2_BATCH8: Q4hW2Batch8Fn = oxe_q4h_w2_batch8;
}

#[cfg(all(
    test,
    nemo_stq_asm,
    not(feature = "portable-stq"),
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "macos"),
    target_endian = "little"
))]
static NATIVE_W1_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(all(
    test,
    nemo_stq_asm,
    not(feature = "portable-stq"),
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "macos"),
    target_endian = "little"
))]
static NATIVE_W2_CALLS: AtomicU64 = AtomicU64::new(0);

#[inline]
#[allow(clippy::too_many_arguments)]
fn call_w1(
    rate: VqRate,
    w_pay: &[u8],
    x_q: &PreparedX,
    out: &mut [f32],
    codebooks: &[i8; CODEBOOKS_BYTES],
    w_sc: &[u8],
    n_live_g: usize,
    out_stride: usize,
) {
    assert!((1..=8).contains(&x_q.m));
    assert!(n_live_g <= NANO.hidden / 4);
    assert!(out_stride >= n_live_g * 4);
    assert!(w_pay.len() >= n_live_g * rate.group_bytes());
    assert!(w_sc.len() >= n_live_g * 8);
    assert!(out.len() >= (x_q.m - 1) * out_stride + n_live_g * 4);
    if n_live_g == 0 {
        return;
    }
    #[cfg(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    {
        assert!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "dotprod required for OXQ2H ARM64 .S kernel (no silent fallback)"
        );
        #[cfg(test)]
        NATIVE_W1_CALLS.fetch_add(1, Ordering::Relaxed);
        let cb = cb_slice(codebooks, rate);
        let f = arm::W1[rate as usize * 8 + (x_q.m - 1)];
        // SAFETY: all slice bounds asserted above; cb has exact rate.cb_len(); dotprod checked.
        unsafe {
            f(
                w_pay.as_ptr(),
                x_q.q.as_ptr(),
                out.as_mut_ptr(),
                cb.as_ptr(),
                x_q.scales.as_ptr(),
                w_sc.as_ptr(),
                n_live_g,
                out_stride * size_of::<f32>(),
            );
        }
    }
    #[cfg(not(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    )))]
    w1_ref(rate, w_pay, x_q, out, codebooks, w_sc, n_live_g, out_stride);
}

#[inline]
fn flush_w2_m1(
    rate: VqRate,
    w_pay: &[u8],
    cols: &[u32],
    vals: &[f32],
    out: &mut [f32],
    codebooks: &[i8; CODEBOOKS_BYTES],
    w2_sc: &[u8],
) {
    if cols.is_empty() {
        return;
    }
    debug_assert_eq!(cols.len(), vals.len());
    debug_assert!(out.len() >= NANO.latent);
    #[cfg(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    {
        assert!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "dotprod required for OXQ2H ARM64 .S W2 kernel"
        );
        #[cfg(test)]
        NATIVE_W2_CALLS.fetch_add(1, Ordering::Relaxed);
        let cb = cb_slice(codebooks, rate);
        // SAFETY: callers validate col_idx < n_live4, w_pay & w2_sc cover n_live4, out >= 768 floats.
        unsafe {
            arm::W2_M1[rate as usize](
                w_pay.as_ptr(),
                cols.as_ptr(),
                vals.as_ptr(),
                out.as_mut_ptr(),
                cb.as_ptr(),
                w2_sc.as_ptr(),
                cols.len(),
            );
        }
    }
    #[cfg(not(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    )))]
    {
        let p768 = rate.payload768();
        for (&c, &h) in cols.iter().zip(vals) {
            let ci = c as usize;
            let sc = f16::from_le_bytes([w2_sc[ci * 2], w2_sc[ci * 2 + 1]]).to_f32();
            w2_col_ref(
                rate,
                &w_pay[ci * p768..][..p768],
                sc,
                codebooks,
                &[0],
                &[h],
                out,
            );
        }
    }
}

#[inline]
fn flush_w2_batch(
    rate: VqRate,
    w_pay: &[u8],
    batch: &[SparseCol],
    out: &mut [f32],
    codebooks: &[i8; CODEBOOKS_BYTES],
    w2_sc: &[u8],
) {
    if batch.is_empty() {
        return;
    }
    #[cfg(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    {
        assert!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "dotprod required for OXQ2H ARM64 .S W2 kernel"
        );
        #[cfg(test)]
        NATIVE_W2_CALLS.fetch_add(1, Ordering::Relaxed);
        let cb = cb_slice(codebooks, rate);
        // SAFETY: callers validate col_idx < n_live4, n in 1..=4, every off addresses a full 768-float row.
        unsafe {
            arm::W2_BATCH[rate as usize](
                w_pay.as_ptr(),
                batch.as_ptr(),
                out.as_mut_ptr(),
                cb.as_ptr(),
                w2_sc.as_ptr(),
                batch.len(),
            );
        }
    }
    #[cfg(not(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    )))]
    {
        let p768 = rate.payload768();
        for col in batch {
            let ci = col.col_idx as usize;
            let n = col.n as usize;
            let sc = f16::from_le_bytes([w2_sc[ci * 2], w2_sc[ci * 2 + 1]]).to_f32();
            let offs: [usize; 4] = std::array::from_fn(|i| col.off[i] as usize);
            w2_col_ref(
                rate,
                &w_pay[ci * p768..][..p768],
                sc,
                codebooks,
                &offs[..n],
                &col.val[..n],
                out,
            );
        }
    }
}

#[inline]
fn flush_w2_batch8(
    rate: VqRate,
    w_pay: &[u8],
    batch: &[SparseCol8],
    out: &mut [f32],
    codebooks: &[i8; CODEBOOKS_BYTES],
    w2_sc: &[u8],
) {
    if batch.is_empty() {
        return;
    }
    #[cfg(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    {
        assert!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "dotprod required for OXQ2H ARM64 .S W2 kernel"
        );
        #[cfg(test)]
        NATIVE_W2_CALLS.fetch_add(1, Ordering::Relaxed);
        let cb = cb_slice(codebooks, rate);
        // SAFETY: callers validate col_idx < n_live4, n in 1..=8, every off addresses a full 768-float row.
        unsafe {
            arm::W2_BATCH8[rate as usize](
                w_pay.as_ptr(),
                batch.as_ptr(),
                out.as_mut_ptr(),
                cb.as_ptr(),
                w2_sc.as_ptr(),
                batch.len(),
            );
        }
    }
    #[cfg(not(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    )))]
    {
        let p768 = rate.payload768();
        for col in batch {
            let ci = col.col_idx as usize;
            let n = col.n as usize;
            let sc = f16::from_le_bytes([w2_sc[ci * 2], w2_sc[ci * 2 + 1]]).to_f32();
            let offs: [usize; 8] = std::array::from_fn(|i| col.off[i] as usize);
            w2_col_ref(
                rate,
                &w_pay[ci * p768..][..p768],
                sc,
                codebooks,
                &offs[..n],
                &col.val[..n],
                out,
            );
        }
    }
}

#[inline]
fn call_q4h_w1(
    w_pay: &[u8],
    x_q: &PreparedX,
    out: &mut [f32],
    w_sc: &[u8],
    n_hi_g: usize,
    out_stride: usize,
) {
    assert!((1..=8).contains(&x_q.m) && x_q.dim == 4 && x_q.n_chunks == 3);
    assert!(w_pay.len() >= n_hi_g * Q4H_GROUP_BYTES && w_sc.len() >= n_hi_g * 24);
    assert!(out_stride >= n_hi_g * 4 && out.len() >= (x_q.m - 1) * out_stride + n_hi_g * 4);
    if n_hi_g == 0 {
        return;
    }
    #[cfg(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    {
        assert!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "dotprod required for OXQ2H-TITAN Q4_HAD ARM64 .S kernel"
        );
        #[cfg(test)]
        NATIVE_W1_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: all slice bounds verified above; PreparedX matches dim=4, n_chunks=3.
        unsafe {
            arm::Q4H_W1[x_q.m - 1](
                w_pay.as_ptr(),
                x_q.q.as_ptr(),
                out.as_mut_ptr(),
                x_q.scales.as_ptr(),
                w_sc.as_ptr(),
                n_hi_g,
                out_stride * size_of::<f32>(),
            );
        }
    }
    #[cfg(not(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    )))]
    q4h_w1_ref(w_pay, x_q, out, w_sc, n_hi_g, out_stride);
}

#[inline]
fn flush_q4h_w2_m1(w_pay: &[u8], cols: &[u32], vals: &[f32], out: &mut [f32], w2_sc: &[u8]) {
    if cols.is_empty() {
        return;
    }
    #[cfg(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    {
        assert!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "dotprod required for OXQ2H-TITAN Q4_HAD ARM64 .S W2 kernel"
        );
        #[cfg(test)]
        NATIVE_W2_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe {
            arm::Q4H_W2_M1(
                w_pay.as_ptr(),
                cols.as_ptr(),
                vals.as_ptr(),
                out.as_mut_ptr(),
                w2_sc.as_ptr(),
                cols.len(),
            );
        }
    }
    #[cfg(not(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    )))]
    for (&c, &h) in cols.iter().zip(vals) {
        let ci = c as usize;
        let sc: [f32; 3] = std::array::from_fn(|b| {
            let off = ci * 6 + b * 2;
            f16::from_le_bytes([w2_sc[off], w2_sc[off + 1]]).to_f32()
        });
        q4h_w2_col_ref(
            &w_pay[ci * Q4H_COL_BYTES..][..Q4H_COL_BYTES],
            &sc,
            &[0],
            &[h],
            out,
        );
    }
}

#[inline]
fn flush_q4h_w2_batch(w_pay: &[u8], batch: &[SparseCol], out: &mut [f32], w2_sc: &[u8]) {
    if batch.is_empty() {
        return;
    }
    #[cfg(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    {
        assert!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "dotprod required for OXQ2H-TITAN Q4_HAD ARM64 .S W2 kernel"
        );
        #[cfg(test)]
        NATIVE_W2_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe {
            arm::Q4H_W2_BATCH(
                w_pay.as_ptr(),
                batch.as_ptr(),
                out.as_mut_ptr(),
                w2_sc.as_ptr(),
                batch.len(),
            );
        }
    }
    #[cfg(not(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    )))]
    for col in batch {
        let ci = col.col_idx as usize;
        let n = col.n as usize;
        let sc: [f32; 3] = std::array::from_fn(|b| {
            let off = ci * 6 + b * 2;
            f16::from_le_bytes([w2_sc[off], w2_sc[off + 1]]).to_f32()
        });
        let offs: [usize; 4] = std::array::from_fn(|i| col.off[i] as usize);
        q4h_w2_col_ref(
            &w_pay[ci * Q4H_COL_BYTES..][..Q4H_COL_BYTES],
            &sc,
            &offs[..n],
            &col.val[..n],
            out,
        );
    }
}

#[inline]
fn flush_q4h_w2_batch8(w_pay: &[u8], batch: &[SparseCol8], out: &mut [f32], w2_sc: &[u8]) {
    if batch.is_empty() {
        return;
    }
    #[cfg(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    {
        assert!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "dotprod required for OXQ2H-TITAN Q4_HAD ARM64 .S W2 kernel"
        );
        #[cfg(test)]
        NATIVE_W2_CALLS.fetch_add(1, Ordering::Relaxed);
        unsafe {
            arm::Q4H_W2_BATCH8(
                w_pay.as_ptr(),
                batch.as_ptr(),
                out.as_mut_ptr(),
                w2_sc.as_ptr(),
                batch.len(),
            );
        }
    }
    #[cfg(not(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    )))]
    for col in batch {
        let ci = col.col_idx as usize;
        let n = col.n as usize;
        let sc: [f32; 3] = std::array::from_fn(|b| {
            let off = ci * 6 + b * 2;
            f16::from_le_bytes([w2_sc[off], w2_sc[off + 1]]).to_f32()
        });
        let offs: [usize; 8] = std::array::from_fn(|i| col.off[i] as usize);
        q4h_w2_col_ref(
            &w_pay[ci * Q4H_COL_BYTES..][..Q4H_COL_BYTES],
            &sc,
            &offs[..n],
            &col.val[..n],
            out,
        );
    }
}

// ============================================================================
// Worker Panel & OXQ2H Runtime Store (100% RAM-Resident + Ring Fallback!)
// ============================================================================

struct VqWorker {
    rotated: Vec<f32>,
    hidden: Vec<f32>,
    outputs: Vec<f32>,
    prepared: PreparedX,
    zeros: u64,
}

impl VqWorker {
    fn new() -> Self {
        Self {
            rotated: vec![0.0; 8 * NANO.latent],
            hidden: vec![0.0; 8 * NANO.hidden],
            outputs: vec![0.0; 8 * NANO.latent],
            prepared: PreparedX::new(),
            zeros: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        w1_rate: VqRate,
        w2_rate: VqRate,
        n_live_g: usize,
        n_salient_g: usize,
        blob: &[u8],
        codebooks: &[i8; CODEBOOKS_BYTES],
        ranks: &[usize],
        x: &[crate::Row],
    ) {
        let m = ranks.len();
        debug_assert!((1..=8).contains(&m));
        let out = &mut self.outputs[..m * NANO.latent];
        out.fill(0.0);
        if n_live_g == 0 {
            self.zeros = (m * NANO.hidden) as u64;
            return;
        }
        let n_body_g = n_live_g - n_salient_g;
        let n_live4 = n_live_g * 4;
        let n_hi4 = n_salient_g * 4;
        let n_lo4 = n_body_g * 4;
        let expected = expert_byte_len(n_live_g as u16, n_salient_g as u16, w1_rate, w2_rate);
        debug_assert_eq!(blob.len(), expected);
        let (w1_hi_sc, rest) = blob.split_at(n_salient_g * 24);
        let (w2_hi_sc, rest) = rest.split_at(n_salient_g * 24);
        let (w1_lo_sc, rest) = rest.split_at(n_lo4 * 2);
        let (w2_lo_sc, rest) = rest.split_at(n_lo4 * 2);
        let (w1_hi_pay, rest) = rest.split_at(n_salient_g * Q4H_GROUP_BYTES);
        let (w1_lo_pay, rest) = rest.split_at(n_body_g * w1_rate.group_bytes());
        let (w2_hi_pay, w2_lo_pay) = rest.split_at(n_hi4 * Q4H_COL_BYTES);

        for (dst, &rank) in self
            .rotated
            .as_chunks_mut::<{ NANO.latent }>()
            .0
            .iter_mut()
            .zip(ranks)
        {
            dst.copy_from_slice(&x[rank / 10]);
            rotation::rotate(dst);
        }
        self.prepared.prepare(w1_rate, &self.rotated, m);
        // Zero-branch head + body execution sharing the exact same PreparedX!
        if n_salient_g > 0 {
            call_q4h_w1(
                w1_hi_pay,
                &self.prepared,
                &mut self.hidden[..m * n_live4],
                w1_hi_sc,
                n_salient_g,
                n_live4,
            );
        }
        if n_body_g > 0 {
            call_w1(
                w1_rate,
                w1_lo_pay,
                &self.prepared,
                &mut self.hidden[n_hi4..m * n_live4],
                codebooks,
                w1_lo_sc,
                n_body_g,
                n_live4,
            );
        }

        let mut active = 0usize;
        if m == 1 {
            let mut cols = [0u32; 64];
            let mut vals = [0.0f32; 64];
            if n_hi4 > 0 {
                let mut nb = 0usize;
                for (c, &v) in self.hidden.iter().enumerate().take(n_hi4) {
                    if v > 0.0 || v.is_nan() {
                        let s = mxfp4::squared_relu(v);
                        if s != 0.0 {
                            cols[nb] = c as u32;
                            vals[nb] = s;
                            nb += 1;
                            active += 1;
                            if nb == cols.len() {
                                flush_q4h_w2_m1(w2_hi_pay, &cols[..nb], &vals[..nb], out, w2_hi_sc);
                                nb = 0;
                            }
                        }
                    }
                }
                flush_q4h_w2_m1(w2_hi_pay, &cols[..nb], &vals[..nb], out, w2_hi_sc);
            }
            if n_lo4 > 0 {
                let mut nb = 0usize;
                for c in 0..n_lo4 {
                    let v = self.hidden[n_hi4 + c];
                    if v > 0.0 || v.is_nan() {
                        let s = mxfp4::squared_relu(v);
                        if s != 0.0 {
                            cols[nb] = c as u32;
                            vals[nb] = s;
                            nb += 1;
                            active += 1;
                            if nb == cols.len() {
                                flush_w2_m1(
                                    w2_rate,
                                    w2_lo_pay,
                                    &cols[..nb],
                                    &vals[..nb],
                                    out,
                                    codebooks,
                                    w2_lo_sc,
                                );
                                nb = 0;
                            }
                        }
                    }
                }
                flush_w2_m1(
                    w2_rate,
                    w2_lo_pay,
                    &cols[..nb],
                    &vals[..nb],
                    out,
                    codebooks,
                    w2_lo_sc,
                );
            }
        } else if m <= 4 {
            let mut batch = [SparseCol {
                col_idx: 0,
                n: 0,
                off: [0; 4],
                val: [0.0; 4],
            }; 64];
            for (is_hi, start, len) in [(true, 0, n_hi4), (false, n_hi4, n_lo4)] {
                if len == 0 {
                    continue;
                }
                let mut nb = 0usize;
                for c in 0..len {
                    let mut col = SparseCol {
                        col_idx: c as u32,
                        n: 0,
                        off: [0; 4],
                        val: [0.0; 4],
                    };
                    let mut n = 0usize;
                    for r in 0..m {
                        let x_val = self.hidden[r * n_live4 + start + c];
                        if x_val > 0.0 || x_val.is_nan() {
                            let s = mxfp4::squared_relu(x_val);
                            if s != 0.0 {
                                col.off[n] = (r * NANO.latent * 4) as u16;
                                col.val[n] = s;
                                n += 1;
                            }
                        }
                    }
                    if n != 0 {
                        col.n = n as u32;
                        active += n;
                        batch[nb] = col;
                        nb += 1;
                        if nb == batch.len() {
                            if is_hi {
                                flush_q4h_w2_batch(w2_hi_pay, &batch[..nb], out, w2_hi_sc);
                            } else {
                                flush_w2_batch(
                                    w2_rate,
                                    w2_lo_pay,
                                    &batch[..nb],
                                    out,
                                    codebooks,
                                    w2_lo_sc,
                                );
                            }
                            nb = 0;
                        }
                    }
                }
                if is_hi {
                    flush_q4h_w2_batch(w2_hi_pay, &batch[..nb], out, w2_hi_sc);
                } else {
                    flush_w2_batch(w2_rate, w2_lo_pay, &batch[..nb], out, codebooks, w2_lo_sc);
                }
            }
        } else {
            let mut batch = [SparseCol8 {
                col_idx: 0,
                n: 0,
                off: [0; 8],
                val: [0.0; 8],
            }; 64];
            for (is_hi, start, len) in [(true, 0, n_hi4), (false, n_hi4, n_lo4)] {
                if len == 0 {
                    continue;
                }
                let mut nb = 0usize;
                for c in 0..len {
                    let mut col = SparseCol8 {
                        col_idx: c as u32,
                        n: 0,
                        off: [0; 8],
                        val: [0.0; 8],
                    };
                    let mut n = 0usize;
                    for r in 0..m {
                        let x_val = self.hidden[r * n_live4 + start + c];
                        if x_val > 0.0 || x_val.is_nan() {
                            let s = mxfp4::squared_relu(x_val);
                            if s != 0.0 {
                                col.off[n] = (r * NANO.latent * 4) as u16;
                                col.val[n] = s;
                                n += 1;
                            }
                        }
                    }
                    if n != 0 {
                        col.n = n as u32;
                        active += n;
                        batch[nb] = col;
                        nb += 1;
                        if nb == batch.len() {
                            if is_hi {
                                flush_q4h_w2_batch8(w2_hi_pay, &batch[..nb], out, w2_hi_sc);
                            } else {
                                flush_w2_batch8(
                                    w2_rate,
                                    w2_lo_pay,
                                    &batch[..nb],
                                    out,
                                    codebooks,
                                    w2_lo_sc,
                                );
                            }
                            nb = 0;
                        }
                    }
                }
                if is_hi {
                    flush_q4h_w2_batch8(w2_hi_pay, &batch[..nb], out, w2_hi_sc);
                } else {
                    flush_w2_batch8(w2_rate, w2_lo_pay, &batch[..nb], out, codebooks, w2_lo_sc);
                }
            }
        }
        // Dead neurons are mathematically zero ReLU^2 contributions, so count them in zeros.
        self.zeros = (m * NANO.hidden - active) as u64;
    }
}

struct VqEntry {
    offset: u64,
    byte_len: usize,
    n_live_g: u16,
    n_salient_g: u16,
    w1_rate: VqRate,
    w2_rate: VqRate,
    hash: [u8; 32],
    resident: Option<usize>,
}

/// Runtime store for `OXQ2H\0\0\x01` routed experts.
/// When the arena covers `payload_bytes`, all experts are preloaded & verified once
/// into RAM (`full_resident = true`, zero NVMe reads, zero runtime Blake3).
pub(crate) struct VqStore {
    file: File,
    codebooks: [i8; CODEBOOKS_BYTES],
    entries: Vec<Option<VqEntry>>,
    workers: Vec<VqWorker>,
    outputs: Vec<f32>,
    order: Vec<usize>,
    ring: VecDeque<(usize, usize)>,
    refs: Vec<u8>,
    cursor: usize,
    used: usize,
    written: usize,
    total_payload: usize,
    data_start: usize,
    mean: usize,
    count: usize,
    total_live_neurons: u64,
    total_dead_stripped: u64,
    full_resident: bool,
    preload_attempted: bool,
}

fn validate_expert_scales(blob: &[u8], n_live_g: u16, n_salient_g: u16) -> bool {
    let h = n_salient_g as usize;
    let b = (n_live_g as usize).saturating_sub(h);
    let sc_bytes = 48 * h + 16 * b;
    blob[..sc_bytes]
        .as_chunks::<2>()
        .0
        .iter()
        .all(|&x| f16::from_le_bytes(x).is_finite())
}

impl VqStore {
    pub(crate) fn validated(
        path: &Path,
        plan: &Plan,
        workers: usize,
        tokens: usize,
    ) -> Result<(Self, [u8; 32])> {
        let mut file = File::open(path).map_err(io_error)?;
        let count = keys(plan).count();
        if count == 0 {
            return Err("OXQ2H checkpoint has no routed experts".into());
        }
        let raw_hdr_len = header_total_bytes(count) - 32;
        let mut h = vec![0u8; raw_hdr_len];
        let mut checksum = [0u8; 32];
        file.read_exact(&mut h).map_err(io_error)?;
        file.read_exact(&mut checksum).map_err(io_error)?;
        if &h[..8] != MAGIC
            || &h[8..40] != plan.checkpoint_fingerprint.as_slice()
            || blake3::hash(&h).as_bytes() != &checksum
        {
            return Err("invalid OXQ2H header or checkpoint fingerprint".into());
        }
        let version_flags = u32::from_le_bytes(h[40..44].try_into().unwrap());
        let file_count = u32::from_le_bytes(h[44..48].try_into().unwrap()) as usize;
        let latent = u32::from_le_bytes(h[48..52].try_into().unwrap()) as usize;
        let hidden = u32::from_le_bytes(h[52..56].try_into().unwrap()) as usize;
        let cb_bytes = u32::from_le_bytes(h[56..60].try_into().unwrap()) as usize;
        let reserved = u32::from_le_bytes(h[60..64].try_into().unwrap());
        if version_flags != 0
            || file_count != count
            || latent != NANO.latent
            || hidden != NANO.hidden
            || cb_bytes != CODEBOOKS_BYTES
            || reserved != 0
        {
            return Err("unsupported OXQ2H metadata or geometry".into());
        }
        let codebooks = validate_codebooks(&h[64..64 + CODEBOOKS_BYTES])?;

        let data_start = data_start_offset(count);
        let mut offset = data_start;
        let mut entries: Vec<_> = (0..KEYS).map(|_| None).collect();
        let mut total_live_neurons = 0u64;
        let mut total_dead_stripped = 0u64;
        let dir = &h[64 + CODEBOOKS_BYTES..];
        for (k, raw) in keys(plan).zip(dir.as_chunks::<DIR_ENTRY_BYTES>().0) {
            let entry_off = u64::from_le_bytes(raw[0..8].try_into().unwrap());
            let n_live_g = u16::from_le_bytes(raw[8..10].try_into().unwrap());
            let n_salient_g = u16::from_le_bytes(raw[10..12].try_into().unwrap());
            let w1_rate = VqRate::from_u8(raw[12])?;
            let w2_rate = VqRate::from_u8(raw[13])?;
            let flags = u16::from_le_bytes(raw[14..16].try_into().unwrap());
            if entry_off != offset as u64 {
                return Err("non-contiguous OXQ2H expert offset".into());
            }
            if n_live_g as usize > NANO.hidden / 4 {
                return Err("OXQ2H n_live_g exceeds Nano hidden width".into());
            }
            if n_salient_g > n_live_g {
                return Err("OXQ2H n_salient_g exceeds n_live_g".into());
            }
            if n_salient_g > 0 && (w1_rate != VqRate::Vq4_6 || w2_rate != VqRate::Vq4_6) {
                return Err("OXQ2H-TITAN salient head requires Vq4_6 body codec".into());
            }
            if flags != 0 {
                return Err("unsupported OXQ2H expert flags".into());
            }
            let byte_len = expert_byte_len(n_live_g, n_salient_g, w1_rate, w2_rate);
            let live4 = n_live_g as u64 * 4;
            total_live_neurons += live4;
            total_dead_stripped += (NANO.hidden as u64).saturating_sub(live4);
            entries[k] = Some(VqEntry {
                offset: entry_off,
                byte_len,
                n_live_g,
                n_salient_g,
                w1_rate,
                w2_rate,
                hash: raw[16..48].try_into().unwrap(),
                resident: None,
            });
            offset = offset
                .checked_add(byte_len)
                .ok_or("OXQ2H file size overflow")?;
        }
        if file.metadata().map_err(io_error)?.len() != offset as u64 {
            return Err("wrong OXQ2H file length".into());
        }
        let total_payload = offset - data_start;
        Ok((
            Self {
                file,
                codebooks,
                entries,
                workers: (0..workers).map(|_| VqWorker::new()).collect(),
                outputs: vec![0.0; tokens * 10 * NANO.latent],
                order: Vec::with_capacity(tokens * 10),
                ring: VecDeque::with_capacity(count),
                refs: vec![0; KEYS],
                cursor: 0,
                used: 0,
                written: 0,
                total_payload,
                data_start,
                mean: total_payload.div_ceil(count),
                count,
                total_live_neurons,
                total_dead_stripped,
                full_resident: false,
                preload_attempted: false,
            },
            checksum,
        ))
    }

    pub(crate) fn payload_bytes(&self) -> usize {
        self.total_payload
    }

    pub(crate) fn capacity(&self, bytes: usize) -> usize {
        if bytes >= self.total_payload {
            return self.count;
        }
        if self.mean == 0 {
            return self.count;
        }
        (bytes / self.mean).min(self.count)
    }

    pub(crate) fn unused(&self, bytes: usize) -> u64 {
        (bytes.min(self.total_payload) - self.used) as u64
    }

    pub(crate) fn uncommitted(&self, bytes: usize) -> u64 {
        bytes.min(self.total_payload).saturating_sub(self.written) as u64
    }

    pub(crate) fn resize(&mut self, bytes: usize) {
        if self.full_resident && bytes >= self.total_payload {
            return;
        }
        // Clear resident offsets before `clear()` resets `full_resident` (full-resident
        // admission does not populate `ring`).
        self.clear();
        self.preload_attempted = false;
        self.written = self.written.min(bytes);
    }

    pub(crate) fn stats(&self, bytes: usize) -> String {
        format!(
            " stq_format=oxq2h stq_arena_bytes={bytes} stq_capacity_estimate={} stq_resident={} stq_used_bytes={} stq_written_bytes={} oxq2h_full_resident={} oxq2h_live_neurons={} oxq2h_dead_stripped={}",
            self.capacity(bytes),
            if self.full_resident { self.count } else { self.ring.len() },
            self.used,
            self.written,
            u8::from(self.full_resident),
            self.total_live_neurons,
            self.total_dead_stripped,
        )
    }

    fn clear(&mut self) {
        for (k, _) in self.ring.drain(..) {
            self.refs[k] = 0;
            if let Some(e) = self.entries[k].as_mut() {
                e.resident = None;
            }
        }
        if self.full_resident {
            for e in self.entries.iter_mut().flatten() {
                e.resident = None;
            }
            self.full_resident = false;
        }
        self.cursor = 0;
        self.used = 0;
    }

    /// Automatic full-residency admission: when `arena.len() >= total_payload`,
    /// load and Blake3-verify EVERY expert once into RAM for zero NVMe misses forever.
    pub(crate) fn ensure_full_resident(&mut self, arena: &mut [u8]) -> Result<()> {
        if self.full_resident || self.preload_attempted {
            return Ok(());
        }
        self.preload_attempted = true;
        if arena.len() < self.total_payload {
            return Ok(());
        }
        self.clear();
        if self.total_payload > 0 {
            // Read sequentially in bounded chunks to maximize NVMe queue throughput.
            let target = &mut arena[..self.total_payload];
            self.file
                .read_exact_at(target, self.data_start as u64)
                .map_err(io_error)?;
            let data_start = self.data_start;
            let entries: Vec<&VqEntry> = self.entries.iter().flatten().collect();
            entries.par_iter().try_for_each(|e| -> Result<()> {
                let rel = e.offset as usize - data_start;
                let blob = &target[rel..rel + e.byte_len];
                if blake3::hash(blob).as_bytes() != &e.hash
                    || !validate_expert_scales(blob, e.n_live_g, e.n_salient_g)
                {
                    return Err("corrupt OXQ2H expert during full-RAM admission".into());
                }
                Ok(())
            })?;
        }
        for e in self.entries.iter_mut().flatten() {
            e.resident = Some(e.offset as usize - self.data_start);
        }
        self.used = self.total_payload;
        self.written = self.total_payload;
        self.cursor = self.total_payload;
        self.full_resident = true;
        Ok(())
    }

    pub(crate) fn fully_resident(&self) -> bool {
        self.full_resident
    }

    pub(crate) fn is_resident(&self, block: usize, id: usize) -> bool {
        if self.full_resident {
            return self
                .entries
                .get(block * NANO.experts + id)
                .is_some_and(Option::is_some);
        }
        self.entries
            .get(block * NANO.experts + id)
            .and_then(|e| e.as_ref())
            .is_some_and(|e| e.resident.is_some())
    }

    pub(crate) fn advise(&self, block: usize, ids: &[usize]) -> u64 {
        if self.full_resident {
            return 0;
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            let mut submitted = 0;
            for &id in ids {
                let Some(e) = &self.entries[block * NANO.experts + id] else {
                    continue;
                };
                if e.resident.is_some() || e.byte_len == 0 {
                    continue;
                }
                let Ok(offset) = libc::off_t::try_from(e.offset) else {
                    continue;
                };
                // SAFETY: file stays open throughout this pointer-free advisory syscall.
                let rc = unsafe {
                    libc::posix_fadvise(
                        self.file.as_raw_fd(),
                        offset,
                        e.byte_len as libc::off_t,
                        libc::POSIX_FADV_WILLNEED,
                    )
                };
                submitted += u64::from(rc == 0);
            }
            submitted
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (block, ids);
            0
        }
    }

    fn prepare_span(&mut self, capacity: usize, size: usize) -> usize {
        if size == 0 {
            return 0;
        }
        'scan: loop {
            if capacity - self.cursor < size {
                let suffix = self
                    .ring
                    .iter()
                    .take_while(|&&(_, at)| at >= self.cursor)
                    .count();
                self.ring.rotate_left(suffix);
                self.cursor = 0;
            }
            let mut victims = 0;
            for &(key, at) in &self.ring {
                if at < self.cursor || at >= self.cursor + size {
                    break;
                }
                victims += 1;
                if self.refs[key] != 0 {
                    self.refs[key] -= 1;
                    self.cursor = at + self.entries[key].as_ref().unwrap().byte_len;
                    self.ring.rotate_left(victims);
                    continue 'scan;
                }
            }
            return victims;
        }
    }

    fn fetch(
        &mut self,
        k: usize,
        arena: &mut [u8],
    ) -> Result<(VqRate, VqRate, u16, u16, usize, usize, bool)> {
        let entry = self.entries[k].as_ref().ok_or("missing OXQ2H expert")?;
        if entry.n_live_g == 0 {
            return Ok((entry.w1_rate, entry.w2_rate, 0, 0, 0, 0, true));
        }
        if let Some(pos) = entry.resident {
            if !self.full_resident {
                self.refs[k] = (self.refs[k] + 1).min(3);
            }
            return Ok((
                entry.w1_rate,
                entry.w2_rate,
                entry.n_live_g,
                entry.n_salient_g,
                pos,
                entry.byte_len,
                true,
            ));
        }
        let size = entry.byte_len;
        if size > arena.len() {
            return Err("short OXQ2H arena".into());
        }
        let victims = self.prepare_span(arena.len(), size);
        let pos = self.cursor;
        for (old, _) in self.ring.drain(..victims) {
            let e = self.entries[old].as_mut().unwrap();
            self.used -= e.byte_len;
            e.resident = None;
        }
        let e = self.entries[k].as_mut().unwrap();
        let dst = &mut arena[pos..pos + size];
        self.file.read_exact_at(dst, e.offset).map_err(io_error)?;
        if blake3::hash(dst).as_bytes() != &e.hash
            || !validate_expert_scales(dst, e.n_live_g, e.n_salient_g)
        {
            return Err("corrupt OXQ2H expert".into());
        }
        debug_assert!(pos <= self.written);
        self.written = self.written.max(pos + size);
        self.ring.push_back((k, pos));
        self.cursor += size;
        self.used += size;
        e.resident = Some(pos);
        Ok((
            e.w1_rate,
            e.w2_rate,
            e.n_live_g,
            e.n_salient_g,
            pos,
            size,
            false,
        ))
    }

    fn overlaps(&mut self, key: usize, capacity: usize, jobs: &[VqJob<'_>]) -> bool {
        if self.full_resident {
            return false;
        }
        let Some(entry) = &self.entries[key] else {
            return false;
        };
        if entry.resident.is_some() || entry.byte_len == 0 || jobs.is_empty() {
            return false;
        }
        let size = entry.byte_len;
        if size > capacity {
            return true;
        }
        self.prepare_span(capacity, size);
        let pos = self.cursor;
        jobs.iter()
            .any(|j| j.byte_len != 0 && pos < j.pos + j.byte_len && j.pos < pos + size)
    }

    fn dispatch(
        &mut self,
        jobs: &[VqJob<'_>],
        arena: &[u8],
        x: &[crate::Row],
        stats: &mut crate::stats::Stats,
    ) {
        let start = std::time::Instant::now();
        let codebooks = &self.codebooks;
        let workers = &mut self.workers[..jobs.len()];
        crate::dispatch::chunks(workers, 1, 1, |i, worker| {
            let job = jobs[i];
            let blob = &arena[job.pos..job.pos + job.byte_len];
            worker[0].run(
                job.w1_rate,
                job.w2_rate,
                job.n_live_g as usize,
                job.n_salient_g as usize,
                blob,
                codebooks,
                job.ranks,
                x,
            );
        });
        stats.expert_decode_ns += start.elapsed().as_nanos();
        for (worker, job) in workers.iter().zip(jobs) {
            stats.zeros += worker.zeros;
            for (&rank, row) in job
                .ranks
                .iter()
                .zip(worker.outputs.as_chunks::<{ NANO.latent }>().0.iter())
            {
                self.outputs[rank * NANO.latent..][..NANO.latent].copy_from_slice(row);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run(
        &mut self,
        arena: &mut [u8],
        block: usize,
        ids: &[usize],
        weights: &[f32],
        latent: &[crate::Row],
        sum: &mut [crate::Row],
        stats: &mut crate::stats::Stats,
        cancel: Option<&AtomicBool>,
    ) -> Result<()> {
        crate::graph::check_cancel(cancel)?;
        self.ensure_full_resident(arena)?;
        // Only the single proposal row can be shortened by the resident filter.
        // Rank / 10 in dispatch still maps every retained expert to row zero.
        let routes = if block == 40 && latent.len() == 1 && (1..=10).contains(&ids.len()) {
            ids.len()
        } else {
            10
        };
        let count = ids.len();
        if latent.len().checked_mul(routes) != Some(count)
            || weights.len() != count
            || sum.len() != latent.len()
        {
            return Err("invalid OXQ2H route dimensions".into());
        }
        if count > self.outputs.len() / NANO.latent {
            return Err("OXQ2H batch exceeds reserved workspace".into());
        }
        let group = &ids[..count];
        stats.activations += (count * NANO.hidden) as u64;

        let mut order = std::mem::take(&mut self.order);
        order.clear();
        order.extend((0..count).filter(|&i| weights[i] != 0.));
        order.sort_unstable_by_key(|&i| group[i]);
        let res = (|| -> Result<()> {
            let mut jobs = [VqJob::EMPTY; 64];
            let mut n = 0;
            for ranks in order.chunk_by(|&i, &j| group[i] == group[j]) {
                crate::graph::check_cancel(cancel)?;
                let key = block * NANO.experts + group[ranks[0]];
                if self.overlaps(key, arena.len(), &jobs[..n]) {
                    self.dispatch(&jobs[..n], arena, latent, stats);
                    n = 0;
                    crate::graph::check_cancel(cancel)?;
                }
                let (w1_rate, w2_rate, n_live_g, n_salient_g, pos, byte_len, hit) =
                    self.fetch(key, arena)?;
                stats.stq_routes += ranks.len() as u64;
                stats.stq_misses += u64::from(!hit);
                stats.routes += ranks.len() as u64;
                if hit {
                    stats.hits += ranks.len() as u64;
                } else {
                    stats.misses += 1;
                    if block == 40 {
                        stats.mtp_misses += 1;
                    } else if stats.prefilling {
                        stats.prefill_misses += 1;
                    } else {
                        stats.decode_misses += 1;
                    }
                }
                for tile in ranks.chunks(8) {
                    jobs[n] = VqJob {
                        w1_rate,
                        w2_rate,
                        n_live_g,
                        n_salient_g,
                        pos,
                        byte_len,
                        ranks: tile,
                    };
                    n += 1;
                    if n == self.workers.len() {
                        self.dispatch(&jobs[..n], arena, latent, stats);
                        n = 0;
                        crate::graph::check_cancel(cancel)?;
                    }
                }
            }
            if n != 0 {
                self.dispatch(&jobs[..n], arena, latent, stats);
            }
            Ok(())
        })();
        self.order = order;
        res?;

        for (batch, rows) in latent.chunks(8).enumerate() {
            crate::graph::check_cancel(cancel)?;
            for (token, dst) in sum[batch * 8..][..rows.len()].iter_mut().enumerate() {
                let mut rotated = [0.0f32; NANO.latent];
                let first = (batch * 8 + token) * routes;
                for (rank, &weight) in weights[first..][..routes].iter().enumerate() {
                    if weight == 0. {
                        continue;
                    }
                    let row = &self.outputs[(first + rank) * NANO.latent..][..NANO.latent];
                    for (a, v) in rotated.iter_mut().zip(row) {
                        *a += weight * v;
                    }
                }
                rotation::inverse(&mut rotated);
                for (a, v) in dst.iter_mut().zip(rotated) {
                    *a += v;
                }
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct VqJob<'a> {
    w1_rate: VqRate,
    w2_rate: VqRate,
    n_live_g: u16,
    n_salient_g: u16,
    pos: usize,
    byte_len: usize,
    ranks: &'a [usize],
}
impl VqJob<'_> {
    const EMPTY: Self = Self {
        w1_rate: VqRate::Vq4Anti6,
        w2_rate: VqRate::Vq4Anti6,
        n_live_g: 0,
        n_salient_g: 0,
        pos: 0,
        byte_len: 0,
        ranks: &[],
    };
}

/// Memory reserve for OXQ2H store metadata, worker panels, and rank-ordered output buffer.
pub(crate) fn reserve(workers: usize, tokens: usize) -> u64 {
    (8 << 20) + (workers * (192 << 10) + tokens * 10 * (4 * NANO.latent + 8)) as u64
}

#[cfg(any(test, feature = "testkit"))]
pub(crate) fn write_mini_pack(path: &Path, plan: &Plan) {
    let count = keys(plan).count();
    let mut header = Vec::with_capacity(header_total_bytes(count));
    header.extend_from_slice(MAGIC);
    header.extend_from_slice(&plan.checkpoint_fingerprint);
    header.extend_from_slice(&0u32.to_le_bytes());
    header.extend_from_slice(&(count as u32).to_le_bytes());
    header.extend_from_slice(&(NANO.latent as u32).to_le_bytes());
    header.extend_from_slice(&(NANO.hidden as u32).to_le_bytes());
    header.extend_from_slice(&(CODEBOOKS_BYTES as u32).to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    for &b in &DEFAULT_CODEBOOKS {
        header.push(b as u8);
    }
    let data_start = data_start_offset(count);
    let n_live_g = 4u16; // tiny valid compacted expert (16 live neurons) for fast testkit tests!
    let rate = VqRate::Vq4Anti6;
    let size = expert_byte_len(n_live_g, 0, rate, rate);
    let digest = blake3::hash(&vec![0u8; size]);
    let mut off = data_start;
    for _ in keys(plan) {
        header.extend_from_slice(&(off as u64).to_le_bytes());
        header.extend_from_slice(&n_live_g.to_le_bytes());
        header.extend_from_slice(&0u16.to_le_bytes());
        header.push(rate as u8);
        header.push(rate as u8);
        header.extend_from_slice(&0u16.to_le_bytes());
        header.extend_from_slice(digest.as_bytes());
        off += size;
    }
    let h_hash = blake3::hash(&header);
    header.extend_from_slice(h_hash.as_bytes());
    header.resize(data_start, 0);
    let mut file = File::create_new(path).unwrap();
    file.write_all(&header).unwrap();
    file.set_len(off as u64).unwrap();
}

#[cfg(test)]
mod tests;
