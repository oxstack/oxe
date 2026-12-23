//! OXSTQ1 and OXSTQ2 routed weights. Rates are in half bits per weight.
use crate::{mxfp4, rotation, Result};
use half::f16;
use rayon::prelude::*;

#[path = "../../stq_fisher.rs"]
mod fisher;
mod kernel;
mod sparse;
#[cfg(test)]
use kernel::decode;
pub use kernel::{dot, Rate};

// One survivor for each of four interleaved coordinates. Strict comparison
// preserves first-branch tie breaking on all three implementations.
#[inline(always)]
fn update(
    x: &[f32; 4],
    level: f32,
    cost: &[f32; 4],
    path: &[u32; 4],
    code: u32,
    best: &mut [f32; 4],
    next: &mut [u32; 4],
) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is baseline. Every slice spans exactly one unaligned vector.
        unsafe {
            let delta = _mm_sub_ps(_mm_loadu_ps(x.as_ptr()), _mm_set1_ps(level));
            let score = _mm_add_ps(_mm_loadu_ps(cost.as_ptr()), _mm_mul_ps(delta, delta));
            let old = _mm_loadu_ps(best.as_ptr());
            let mask = _mm_castps_si128(_mm_cmplt_ps(score, old));
            let candidate = _mm_or_si128(
                _mm_loadu_si128(path.as_ptr().cast()),
                _mm_set1_epi32(code as i32),
            );
            let kept = _mm_andnot_si128(mask, _mm_loadu_si128(next.as_ptr().cast()));
            _mm_storeu_si128(
                next.as_mut_ptr().cast(),
                _mm_or_si128(kept, _mm_and_si128(mask, candidate)),
            );
            _mm_storeu_ps(best.as_mut_ptr(), _mm_min_ps(score, old));
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline. Each input and destination has four lanes.
        unsafe {
            let delta = vsubq_f32(vld1q_f32(x.as_ptr()), vdupq_n_f32(level));
            let score = vaddq_f32(vld1q_f32(cost.as_ptr()), vmulq_f32(delta, delta));
            let old = vld1q_f32(best.as_ptr());
            let mask = vcltq_f32(score, old);
            let candidate = vorrq_u32(vld1q_u32(path.as_ptr()), vdupq_n_u32(code));
            vst1q_u32(
                next.as_mut_ptr(),
                vbslq_u32(mask, candidate, vld1q_u32(next.as_ptr())),
            );
            vst1q_f32(best.as_mut_ptr(), vbslq_f32(mask, score, old));
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for i in 0..4 {
        let delta = x[i] - level;
        let score = cost[i] + delta * delta;
        if score < best[i] {
            best[i] = score;
            next[i] = path[i] | code;
        }
    }
}

// Four independent paths in parallel. The low bit of each branch selects
// the destination state. Store both survivor paths as eight packed nibbles.
fn search(rate: Rate, x: &[f32; 32], scale: f32, w: &mut [u8], row: usize) {
    let lut = rate.levels().map(|v| v as f32 * scale);
    let mut cost = [[0.; 4], [f32::INFINITY; 4]];
    let mut path = [[0u32; 4]; 2];
    for t in 0..8 {
        let mut best = [[f32::INFINITY; 4]; 2];
        let mut next = [[0u32; 4]; 2];
        for q in 0..if rate.wide(t) { 8 } else { 4 } {
            for prev in 0..2 {
                let d = q & 1;
                update(
                    &x.as_chunks::<4>().0[t],
                    lut[2 * q + prev],
                    &cost[prev],
                    &path[prev],
                    (q as u32) << (4 * t),
                    &mut best[d],
                    &mut next[d],
                );
            }
        }
        cost = best;
        path = next;
    }
    for lane in 0..4 {
        let p = path[usize::from(cost[1][lane] < cost[0][lane])][lane];
        let i = row * 4 + lane;
        for t in 0..8 {
            let q = (p >> (4 * t)) as u8 & 7;
            w[i + 16 * (t / 4)] |= (q & 3) << (2 * (t % 4));
            match rate {
                Rate::TwoAndHalf if t % 2 == 1 => {
                    w[32 + i % 8] |= (q >> 2) << (t / 2 + 4 * (i / 8))
                }
                Rate::Three => w[32 + i] |= (q >> 2) << t,
                _ => {}
            }
        }
    }
}

fn expand(src: &[u8], dst: &mut [f32]) {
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

fn pack_matrix(rate: Rate, src: &[u8], cols: usize) -> Result<Vec<u8>> {
    pack_weighted(rate, src, cols, None)
}

fn pack_weighted(
    rate: Rate,
    src: &[u8],
    cols: usize,
    importance: Option<&[f64]>,
) -> Result<Vec<u8>> {
    let mut result = vec![0; src.len() / 17 / 16 * rate.tile()];
    let stride = cols / 32 * 17;
    result
        .par_chunks_mut(cols / 128 * rate.tile())
        .zip(src.par_chunks(4 * stride))
        .enumerate()
        .try_for_each(|(group, (tiles, rows))| -> Result<()> {
            for (r, row) in rows.chunks_exact(stride).enumerate() {
                let mut x = [0.; crate::NANO.hidden];
                let x = &mut x[..cols];
                expand(row, x);
                rotation::rotate(x);
                for (tile, values) in tiles
                    .chunks_exact_mut(rate.tile())
                    .zip(x.as_chunks::<128>().0)
                {
                    let rms = (values.iter().map(|v| v * v).sum::<f32>() / 128.).sqrt();
                    let scale = f16::from_f32(rms / 42.);
                    if !scale.is_finite() {
                        return Err("invalid STQ weight scale".into());
                    }
                    if let Some(weights) = importance {
                        fisher::pack_row(rate, values, scale, weights[group * 4 + r], tile, r);
                        continue;
                    }
                    tile[2 * r..2 * r + 2].copy_from_slice(&scale.to_le_bytes());
                    for (block, v) in tile[8..]
                        .chunks_exact_mut(rate.bytes())
                        .zip(values.as_chunks::<32>().0)
                    {
                        search(rate, v, scale.to_f32(), block, r);
                    }
                }
            }
            Ok(())
        })?;
    Ok(result)
}

#[inline(always)]
fn accumulate(sum: &mut [f32; 4], dots: &[i32; 4], scales: &[f32; 4], factor: f32) {
    #[cfg(all(target_arch = "aarch64", not(feature = "portable-stq")))]
    {
        use std::arch::aarch64::*;
        // SAFETY: baseline NEON, exactly four lanes per array. Preserve
        // both rounded multiplies before adding to the running sum.
        unsafe {
            let d = vcvtq_f32_s32(vld1q_s32(dots.as_ptr()));
            let w = vmulq_f32(d, vld1q_f32(scales.as_ptr()));
            let result = vaddq_f32(vld1q_f32(sum.as_ptr()), vmulq_n_f32(w, factor));
            vst1q_f32(sum.as_mut_ptr(), result);
        }
    }
    #[cfg(any(not(target_arch = "aarch64"), feature = "portable-stq"))]
    for r in 0..4 {
        sum[r] += (dots[r] as f32 * scales[r]) * factor;
    }
}

// One row per routed rank. Keep the rotated down inputs separate so
// workers can read them while writing disjoint strips of the output.
struct Down {
    q: [[i8; 32]; NANO.hidden / 32],
    factors: [f32; NANO.hidden / 32],
    zeros: usize,
}

#[derive(Default)]
struct Scratch {
    down: Vec<Down>,
    rows: Vec<f32>,
    q: Vec<[i8; 32]>,
    factors: Vec<f32>,
    outputs: Vec<f32>,
}
impl Scratch {
    fn panel(n: usize) -> Self {
        Self {
            rows: vec![0.; n],
            q: vec![[0; 32]; n / 32],
            factors: vec![0.; n / 32],
            ..Self::default()
        }
    }
    fn new() -> Self {
        Self {
            down: (0..10)
                .map(|_| Down {
                    q: [[0; 32]; NANO.hidden / 32],
                    factors: [0.; NANO.hidden / 32],
                    zeros: 0,
                })
                .collect(),
            outputs: vec![0.; 10 * NANO.latent],
            ..Self::panel(10 * NANO.hidden)
        }
    }
    fn project(&mut self, rate: Rate, w: &[u8], cols: usize, m: usize) {
        // Specialize the scale/reduction loop once per projection.
        match m {
            1 => self.project_rows::<1>(rate, w, cols),
            2 => self.project_rows::<2>(rate, w, cols),
            3 => self.project_rows::<3>(rate, w, cols),
            4 => self.project_rows::<4>(rate, w, cols),
            5 => self.project_rows::<5>(rate, w, cols),
            6 => self.project_rows::<6>(rate, w, cols),
            7 => self.project_rows::<7>(rate, w, cols),
            8 => self.project_rows::<8>(rate, w, cols),
            _ => unreachable!("unsupported STQ batch"),
        }
    }
    fn project_rows<const M: usize>(&mut self, rate: Rate, w: &[u8], cols: usize) {
        let rows = w.len() / rate.tile() * 4 * 128 / cols;
        self.prepare::<M>(cols);
        Self::multiply::<M>(
            rate,
            w,
            cols,
            &self.q,
            &self.factors,
            &mut self.rows[..M * rows],
        );
    }

    #[inline]
    fn prepare<const M: usize>(&mut self, cols: usize) {
        self.prepare_rows(cols, M);
    }

    #[inline]
    fn prepare_rows(&mut self, cols: usize, m: usize) {
        for a in 0..m {
            let x = &mut self.rows[a * cols..][..cols];
            rotation::rotate(x);
            for (j, v) in x.as_chunks::<32>().0.iter().enumerate() {
                let k = j * m + a;
                let q = crate::q8::Block::quant(v);
                self.factors[k] = q.scale;
                self.q[k] = q.values;
            }
        }
    }

    #[cfg(all(nemo_stq_asm, not(feature = "portable-stq")))]
    fn fused_stq2<const M: usize>(&mut self, rate: Rate, up: &[u8], down: &[u8]) -> u64 {
        const CHUNK_GROUPS: usize = 256;
        let tiles = NANO.latent / 128;
        let g_bytes = tiles * rate.tile();
        let c_stride = tiles * (2 + rate.bytes());
        let total_groups = NANO.hidden / 4;
        self.prepare::<M>(NANO.latent);
        let out = &mut self.outputs[..M * NANO.latent];
        out.fill(0.);
        let mut active = 0usize;
        let mut g0 = 0usize;
        if M == 1 {
            let mut batch = [sparse::SparseCol1 { w_off: 0, val: 0. }; 64];
            while g0 < total_groups {
                let g = (total_groups - g0).min(CHUNK_GROUPS);
                let ch = g * 4;
                let w_up = &up[g0 * g_bytes..][..g * g_bytes];
                let h_buf = &mut self.rows[..ch];
                kernel::multiply_with_stride::<M>(
                    rate,
                    w_up,
                    NANO.latent,
                    &self.q,
                    &self.factors,
                    h_buf,
                    ch,
                );
                let mut nb = 0usize;
                for (j, &x) in h_buf.iter().enumerate() {
                    if x > 0. || x.is_nan() {
                        let v = mxfp4::squared_relu(x);
                        if v != 0. {
                            active += 1;
                            batch[nb] = sparse::SparseCol1 {
                                w_off: ((g0 * 4 + j) * c_stride) as u32,
                                val: v,
                            };
                            nb += 1;
                            if nb == batch.len() {
                                sparse::flush_batch1(rate, down, &batch[..nb], out, tiles);
                                nb = 0;
                            }
                        }
                    }
                }
                sparse::flush_batch1(rate, down, &batch[..nb], out, tiles);
                g0 += g;
            }
        } else if M <= 4 {
            let mut batch = [sparse::SparseCol {
                w_off: 0,
                n: 0,
                off: [0; 4],
                val: [0.; 4],
            }; 64];
            while g0 < total_groups {
                let g = (total_groups - g0).min(CHUNK_GROUPS);
                let ch = g * 4;
                let w_up = &up[g0 * g_bytes..][..g * g_bytes];
                let h_buf = &mut self.rows[..M * ch];
                kernel::multiply_with_stride::<M>(
                    rate,
                    w_up,
                    NANO.latent,
                    &self.q,
                    &self.factors,
                    h_buf,
                    ch,
                );
                let mut nb = 0usize;
                for j in 0..ch {
                    let mut col = sparse::SparseCol {
                        w_off: ((g0 * 4 + j) * c_stride) as u32,
                        n: 0,
                        off: [0; 4],
                        val: [0.; 4],
                    };
                    let mut n = 0usize;
                    for r in 0..M {
                        let x = h_buf[r * ch + j];
                        if x > 0. || x.is_nan() {
                            let v = mxfp4::squared_relu(x);
                            if v != 0. {
                                col.off[n] = (r * NANO.latent * 4) as u16;
                                col.val[n] = v;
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
                            sparse::flush_batch(rate, down, &batch[..nb], out, tiles);
                            nb = 0;
                        }
                    }
                }
                sparse::flush_batch(rate, down, &batch[..nb], out, tiles);
                g0 += g;
            }
        } else {
            let mut batch = [sparse::SparseCol8 {
                w_off: 0,
                n: 0,
                off: [0; 8],
                val: [0.; 8],
            }; 64];
            while g0 < total_groups {
                let g = (total_groups - g0).min(CHUNK_GROUPS);
                let ch = g * 4;
                let w_up = &up[g0 * g_bytes..][..g * g_bytes];
                let h_buf = &mut self.rows[..M * ch];
                kernel::multiply_with_stride::<M>(
                    rate,
                    w_up,
                    NANO.latent,
                    &self.q,
                    &self.factors,
                    h_buf,
                    ch,
                );
                let mut nb = 0usize;
                for j in 0..ch {
                    let mut col = sparse::SparseCol8 {
                        w_off: ((g0 * 4 + j) * c_stride) as u32,
                        n: 0,
                        off: [0; 8],
                        val: [0.; 8],
                    };
                    let mut n = 0usize;
                    for r in 0..M {
                        let x = h_buf[r * ch + j];
                        if x > 0. || x.is_nan() {
                            let v = mxfp4::squared_relu(x);
                            if v != 0. {
                                col.off[n] = (r * NANO.latent * 4) as u16;
                                col.val[n] = v;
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
                            sparse::flush_batch8(rate, down, &batch[..nb], out, tiles);
                            nb = 0;
                        }
                    }
                }
                sparse::flush_batch8(rate, down, &batch[..nb], out, tiles);
                g0 += g;
            }
        }
        (M * NANO.hidden - active) as u64
    }

    fn multiply<const M: usize>(
        rate: Rate,
        w: &[u8],
        cols: usize,
        q: &[[i8; 32]],
        factors: &[f32],
        dst: &mut [f32],
    ) {
        #[cfg(all(nemo_stq_asm, not(feature = "portable-stq")))]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return kernel::multiply::<M>(rate, w, cols, q, factors, dst);
        }
        let rows = dst.len() / M;
        for (i, group) in w.chunks_exact(cols / 128 * rate.tile()).enumerate() {
            let mut sum = [[0.; 4]; M];
            for (j, tile) in group.chunks_exact(rate.tile()).enumerate() {
                let scales: [f32; 4] = std::array::from_fn(|r| {
                    f16::from_le_bytes([tile[2 * r], tile[2 * r + 1]]).to_f32()
                });
                for (b, block) in tile[8..].chunks_exact(rate.bytes()).enumerate() {
                    let mut dots = [[0; 4]; M];
                    let offset = (j * 4 + b) * M;
                    dot(rate, block, &q[offset..][..M], &mut dots);
                    for a in 0..M {
                        accumulate(&mut sum[a], &dots[a], &scales, factors[offset + a]);
                    }
                }
            }
            for (a, v) in sum.iter().enumerate() {
                dst[a * rows + i * 4..][..4].copy_from_slice(v);
            }
        }
    }
    // The router emits ten distinct IDs for one token. Split both
    // projections across output rows so even a 12-worker team stays busy.
    fn decode(
        &mut self,
        jobs: &[(Rate, usize)],
        arena: &[u8],
        first: usize,
        stats: &mut crate::stats::Stats,
    ) {
        let hidden = &mut self.rows[..jobs.len() * NANO.hidden];
        let start = std::time::Instant::now();
        crate::dispatch::chunks(hidden, 64, 1, |i, dst| {
            let row = i * 64;
            let (rate, pos) = jobs[row / NANO.hidden];
            let stride = NANO.latent / 128 * rate.tile();
            let offset = pos + row % NANO.hidden / 4 * stride;
            Self::multiply::<1>(
                rate,
                &arena[offset..][..16 * stride],
                NANO.latent,
                &self.q,
                &self.factors,
                dst,
            );
            for v in dst {
                *v = mxfp4::squared_relu(*v);
            }
        });
        stats.expert_decode_ns += start.elapsed().as_nanos();
        let start = std::time::Instant::now();
        let down = &mut self.down[..jobs.len()];
        let mut pairs = hidden
            .as_chunks_mut::<{ NANO.hidden }>()
            .0
            .iter_mut()
            .zip(down.iter_mut());
        let mut inputs: [_; 10] = std::array::from_fn(|_| pairs.next());
        crate::dispatch::chunks(&mut inputs[..jobs.len()], 1, 1, |_, slot| {
            let (row, d) = slot[0].take().unwrap();
            d.zeros = row.iter().filter(|&&x| x == 0.).count();
            rotation::rotate(row);
            for (j, v) in row.as_chunks::<32>().0.iter().enumerate() {
                let block = crate::q8::Block::quant(v);
                d.q[j] = block.values;
                d.factors[j] = block.scale;
            }
        });
        stats.zeros += down.iter().map(|d| d.zeros as u64).sum::<u64>();
        let out = &mut self.outputs[first * NANO.latent..][..jobs.len() * NANO.latent];
        crate::dispatch::chunks(out, 32, 1, |i, dst| {
            let row = i * 32;
            let rank = row / NANO.latent;
            let (rate, pos) = jobs[rank];
            let stride = NANO.hidden / 128 * rate.tile();
            let offset = pos + length(rate) / 2 + row % NANO.latent / 4 * stride;
            Self::multiply::<1>(
                rate,
                &arena[offset..][..8 * stride],
                NANO.hidden,
                &down[rank].q,
                &down[rank].factors,
                dst,
            );
        });
        stats.expert_act_ns += start.elapsed().as_nanos();
    }

    #[cfg(test)]
    fn expert(&mut self, rate: Rate, w: &[u8], cols: usize, hidden: usize, m: usize) -> u64 {
        let (up, down) = w.split_at(w.len() / 2);
        self.project(rate, up, cols, m);
        for x in &mut self.rows[..hidden * m] {
            *x = mxfp4::squared_relu(*x);
        }
        let zeros = self.rows[..hidden * m].iter().filter(|&&x| x == 0.).count();
        self.project(rate, down, hidden, m);
        zeros as u64
    }
}

use crate::{
    weights::{Files, Plan},
    NANO,
};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    os::unix::fs::FileExt,
    path::Path,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Stq1,
    Stq2,
}
const MAGIC2: &[u8] = b"OXSTQ2\0\x01";
const MAGIC: &[u8] = b"OXSTQ1\0\x01";
const WEIGHTS: usize = 2 * NANO.latent * NANO.hidden;
const KEYS: usize = 41 * NANO.experts;
fn length(rate: Rate) -> usize {
    WEIGHTS / 512 * rate.tile()
}
fn keys(plan: &Plan) -> impl Iterator<Item = usize> + '_ {
    plan.blocks
        .iter()
        .enumerate()
        .flat_map(|(b, (_, w))| (0..w.expert_count()).map(move |i| b * NANO.experts + i))
}

#[derive(Clone, Copy)]
pub enum Target {
    Uniform(Rate),
    MixedQuarter,
    MixedHalf,
}
fn allocation(target: Target, scores: &mut [(usize, f64)]) -> Vec<Rate> {
    let mut rates = vec![Rate::Two; KEYS];
    if let Target::Uniform(r) = target {
        rates.fill(r);
    } else {
        scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        for &(k, _) in scores.iter().take(
            scores.len()
                / if matches!(target, Target::MixedQuarter) {
                    4
                } else {
                    2
                },
        ) {
            rates[k] = Rate::Three;
        }
    }
    rates
}
fn energy(raw: &[u8]) -> f64 {
    let mut x = [0.; 32];
    raw.as_chunks::<17>()
        .0
        .iter()
        .map(|b| {
            expand(b, &mut x);
            x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>()
        })
        .sum()
}
fn encode(raw: &[u8], rate: Rate, cols: usize, hidden: usize) -> Result<Vec<u8>> {
    let (up, down) = raw.split_at(raw.len() / 2);
    let mut out = pack_matrix(rate, up, cols)?;
    out.extend(pack_matrix(rate, down, hidden)?);
    Ok(out)
}

// Fixed checkpoint-derived record count and order. No untrusted sizes or offsets.
fn header(plan: &Plan) -> Vec<u8> {
    let mut h = MAGIC.to_vec();
    h.extend(plan.checkpoint_fingerprint);
    h
}
/// Stream a Nano GGUF or safetensors checkpoint to a new local pack.
/// Mixed targets rank experts by energy in a separate bounded pass.
pub fn convert(checkpoint: &Path, output: &Path, target: Target) -> Result<()> {
    convert_format(checkpoint, output, target, Format::Stq1)
}

pub fn convert_format(
    checkpoint: &Path,
    output: &Path,
    target: Target,
    format: Format,
) -> Result<()> {
    let plan = Files::stq_source(checkpoint)?;
    let source = |k: usize| plan.blocks[k / NANO.experts].1.experts[k % NANO.experts].raw();
    write_pack(&plan, output, target, format, source)
}

/// Validate the whole survey against the source before encoding any weights.
pub fn convert_xray(
    checkpoint: &Path,
    output: &Path,
    format: Format,
    profile: &Path,
) -> Result<()> {
    convert_xray_budgeted(checkpoint, output, format, profile, None)
}

/// Optional whole-file limit in decimal GB, including the authenticated index.
pub fn convert_xray_budgeted(
    checkpoint: &Path,
    output: &Path,
    format: Format,
    profile: &Path,
    target_gb: Option<f64>,
) -> Result<()> {
    if target_gb.is_some_and(|gb| !gb.is_finite() || gb <= 0.) {
        return Err("--target-gb requires a positive finite number of decimal GB".into());
    }
    let plan = Files::stq_source(checkpoint)?;
    write_profile(&plan, output, format, profile, target_gb, |k| {
        plan.blocks[k / NANO.experts].1.experts[k % NANO.experts].raw()
    })
}

fn write_profile(
    plan: &Plan,
    output: &Path,
    format: Format,
    profile: &Path,
    target_gb: Option<f64>,
    source: impl Fn(usize) -> Result<Vec<u8>>,
) -> Result<()> {
    let rates = profile_rates(plan, profile, target_gb)?;
    write_records(plan, output, format, |k| Ok(rates[k]), source)
}

fn profile_rates(plan: &Plan, path: &Path, target_gb: Option<f64>) -> Result<Vec<Rate>> {
    use serde::Deserialize;
    #[derive(Deserialize)]
    struct Profile {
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
        bpw: f64,
        keep_mass: Option<f64>,
        hits: Option<u64>,
        prompts: Option<u64>,
    }
    let bytes = crate::weights::json(path, 16 << 20)?;
    let mut profile: Profile = serde_json::from_slice(&bytes)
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
    let mut rates = vec![Rate::TwoAndHalf; KEYS];
    let mut high = Vec::new();
    let mut counts = [0usize; 3];
    let mut bytes = index_bytes(keys(plan).count());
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
            let k = block * NANO.experts + id;
            let rate = match (expert.bucket.as_str(), expert.bpw) {
                ("High", 3.0) => Rate::Three,
                ("SafeUnknown", 2.5) => Rate::TwoAndHalf,
                ("ForeignSpecialist", 2.0) => Rate::Two,
                _ => {
                    return Err(format!(
                        "invalid xray bucket or bpw at block {block}, ID {id}"
                    ))
                }
            };
            if rate == Rate::Three && target_gb.is_some() {
                let (Some(mass), Some(hits), Some(prompts)) =
                    (expert.keep_mass, expert.hits, expert.prompts)
                else {
                    return Err(
                        "--target-gb requires xray keep_mass, hits and prompts for High experts"
                            .into(),
                    );
                };
                if !mass.is_finite() || mass < 0. {
                    return Err("invalid xray keep_mass".into());
                }
                high.push((mass, hits, prompts, k));
            }
            counts[rate as usize - 4] += 1;
            bytes += length(rate);
            rates[k] = rate;
        }
    }
    // Compare in decimal GB to avoid rounding an exact byte threshold
    // down by one when multiplying a parsed decimal by 1e9.
    let gb = |n: usize| n as f64 / 1e9;
    if let Some(limit) = target_gb.filter(|&limit| gb(bytes) > limit) {
        let saving = length(Rate::Three) - length(Rate::TwoAndHalf);
        let floor = bytes - high.len() * saving;
        if gb(floor) > limit {
            return Err(format!(
                "--target-gb below minimum {:.9} GB ({floor} bytes) at the 2.5 bpw protected floor",
                gb(floor)
            ));
        }
        // Flattened key breaks ties in (layer, expert_id) order.
        high.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap());
        for (_, _, _, k) in high {
            rates[k] = Rate::TwoAndHalf;
            counts[2] -= 1;
            counts[1] += 1;
            bytes -= saving;
            if gb(bytes) <= limit {
                break;
            }
        }
    }
    eprintln!(
        "XRAY experts by bpw: 3.0={} 2.5={} 2.0={} pack={:.9} GB ({bytes} bytes)",
        counts[2],
        counts[1],
        counts[0],
        gb(bytes)
    );
    Ok(rates)
}

fn index_bytes(count: usize) -> usize {
    40 + 33 * count + 32
}

/// Supply rates by (block, expert) from an external sensitivity profile.
/// The callback must return a rate for every routed trunk and MTP record.
pub fn convert_with_rates(
    checkpoint: &Path,
    output: &Path,
    format: Format,
    rate: impl Fn(usize, usize) -> Result<Rate>,
) -> Result<()> {
    let plan = Files::stq_source(checkpoint)?;
    write_records(
        &plan,
        output,
        format,
        |k| rate(k / NANO.experts, k % NANO.experts),
        |k| plan.blocks[k / NANO.experts].1.experts[k % NANO.experts].raw(),
    )
}

fn write_pack(
    plan: &Plan,
    output: &Path,
    target: Target,
    format: Format,
    source: impl Fn(usize) -> Result<Vec<u8>>,
) -> Result<()> {
    let mut scores = Vec::new();
    if !matches!(target, Target::Uniform(_)) {
        for k in keys(plan) {
            scores.push((k, energy(&source(k)?)));
        }
    }
    let rates = allocation(target, &mut scores);
    write_records(plan, output, format, |k| Ok(rates[k]), source)
}

fn write_records(
    plan: &Plan,
    output: &Path,
    format: Format,
    rate: impl Fn(usize) -> Result<Rate>,
    source: impl Fn(usize) -> Result<Vec<u8>>,
) -> Result<()> {
    let use_fisher = format == Format::Stq2 && fisher::enabled();
    let mut h = header(plan);
    if format == Format::Stq2 {
        h[..8].copy_from_slice(MAGIC2);
    }
    let mut tmp = tempfile::NamedTempFile::new_in(output.parent().unwrap_or(Path::new(".")))
        .map_err(io_error)?;
    tmp.seek(SeekFrom::Start(index_bytes(keys(plan).count()) as u64))
        .map_err(io_error)?;
    for k in keys(plan) {
        let rate = rate(k)?;
        let raw = source(k)?;
        if raw.len() != WEIGHTS / 32 * 17 {
            return Err("invalid STQ source size".into());
        }
        let packed = match format {
            Format::Stq1 => encode(&raw, rate, NANO.latent, NANO.hidden)?,
            Format::Stq2 => {
                let (up, down) = raw.split_at(raw.len() / 2);
                let mut importance = Vec::new();
                if use_fisher {
                    importance.resize(NANO.hidden, 0.);
                    let mut row = vec![0.; NANO.hidden];
                    for raw_row in down.as_chunks::<{ NANO.hidden / 32 * 17 }>().0 {
                        expand(raw_row, &mut row);
                        fisher::accumulate(&mut importance, &row);
                    }
                    fisher::normalize(&mut importance)?;
                }
                let mut bytes = pack_weighted(
                    rate,
                    up,
                    NANO.latent,
                    use_fisher.then_some(importance.as_slice()),
                )?;
                bytes.extend(sparse::pack(rate, down)?);
                bytes
            }
        };
        h.push(rate as u8);
        h.extend(blake3::hash(&packed).as_bytes());
        tmp.write_all(&packed).map_err(io_error)?;
    }
    h.extend(blake3::hash(&h).as_bytes());
    tmp.rewind().map_err(io_error)?;
    tmp.write_all(&h).map_err(io_error)?;
    tmp.as_file().sync_all().map_err(io_error)?;
    crate::cache::discard_file_cache(tmp.as_file());
    tmp.persist_noclobber(output).map_err(|e| e.to_string())?;
    Ok(())
}
fn io_error(e: std::io::Error) -> String {
    e.to_string()
}

struct Entry {
    offset: u64,
    rate: Rate,
    hash: [u8; 32],
    resident: Option<usize>,
}
// One M8 panel per concurrent job. The dense down projection reuses
// the up panel, while sparse down needs separate output rows.
struct Worker {
    panel: Scratch,
    zeros: u64,
}
impl Worker {
    fn run(&mut self, rate: Rate, w: &[u8], ranks: &[usize], x: &[crate::Row]) {
        let (up, down) = w.split_at(w.len() / 2);
        let m = ranks.len();
        debug_assert!((1..=8).contains(&m));
        let s = &mut self.panel;
        for (dst, &rank) in s
            .rows
            .as_chunks_mut::<{ NANO.latent }>()
            .0
            .iter_mut()
            .zip(ranks)
        {
            dst.copy_from_slice(&x[rank / 10]);
        }
        #[cfg(all(nemo_stq_asm, not(feature = "portable-stq")))]
        if !s.outputs.is_empty() && std::arch::is_aarch64_feature_detected!("dotprod") {
            self.zeros = match m {
                1 => s.fused_stq2::<1>(rate, up, down),
                2 => s.fused_stq2::<2>(rate, up, down),
                3 => s.fused_stq2::<3>(rate, up, down),
                4 => s.fused_stq2::<4>(rate, up, down),
                5 => s.fused_stq2::<5>(rate, up, down),
                6 => s.fused_stq2::<6>(rate, up, down),
                7 => s.fused_stq2::<7>(rate, up, down),
                8 => s.fused_stq2::<8>(rate, up, down),
                _ => unreachable!("unsupported STQ batch"),
            };
            return;
        }
        s.project(rate, up, NANO.latent, m);
        let h = &mut s.rows[..m * NANO.hidden];
        for v in &mut *h {
            *v = mxfp4::squared_relu(*v);
        }
        self.zeros = if s.outputs.is_empty() {
            let zeros = h.iter().filter(|&&v| v == 0.).count();
            s.project(rate, down, NANO.hidden, m);
            zeros as u64
        } else {
            sparse::project(rate, down, h, &mut s.outputs[..m * NANO.latent])
        };
    }
}

#[cfg(target_os = "macos")]
fn metal_dispatch(
    buffers: &mut crate::metal::StqBuffers,
    workers: &mut [Worker],
    jobs: &[Job<'_>],
    arena: &[u8],
    x: &[crate::Row],
    sparse: bool,
) -> bool {
    if workers.len() != jobs.len() {
        return false;
    }
    // Each projection has 80 padded rows of staging. Encode independent
    // groups together, joining before CPU quantization of the next projection.
    let width = jobs.iter().map(|j| j.2.len()).max().unwrap_or(1);
    if !(1..=8).contains(&width) {
        return false;
    }
    let capacity = 80 / width;
    for cols in [NANO.latent, NANO.hidden] {
        if sparse && cols == NANO.hidden {
            break;
        }
        for (workers, jobs) in workers.chunks_mut(capacity).zip(jobs.chunks(capacity)) {
            let panels = workers
                .iter_mut()
                .zip(jobs)
                .map(|(worker, &(rate, pos, ranks))| {
                    let s = &mut worker.panel;
                    let m = ranks.len();
                    if cols == NANO.latent {
                        for (row, &rank) in s.rows.chunks_exact_mut(cols).zip(ranks) {
                            row.copy_from_slice(&x[rank / 10]);
                        }
                    }
                    s.prepare_rows(cols, m);
                    crate::metal::StqPanel {
                        offset: pos,
                        input: &s.q,
                        factors: &s.factors,
                        output: if sparse { &mut s.outputs } else { &mut s.rows },
                        rate,
                        m,
                        zeros: &mut worker.zeros,
                    }
                });
            if !crate::metal::stq(buffers, arena, panels, cols, sparse) {
                return false;
            }
        }
    }
    true
}

type Job<'a> = (Rate, usize, &'a [usize]);

// The unaligned STQ2 index requires up to two extra pages for direct I/O.
fn staging_bytes() -> usize {
    length(Rate::Three) + 8192
}

// Includes the index, FIFO, aligned read buffer, single-token scratch and router buffers.
// Each additional panel is at most 188 KiB plus its vector headers.
pub(crate) fn reserve(workers: usize, tokens: usize) -> u64 {
    (staging_bytes() as u64 + (4 << 20)).max(crate::vq::reserve(0, 0))
        + (workers * (192 << 10) + tokens * 10 * (4 * NANO.latent + 8)) as u64
}

pub(crate) struct Store {
    vq: Option<Box<crate::vq::VqStore>>,
    #[cfg(target_os = "macos")]
    buffers: crate::metal::StqBuffers,
    file: File,
    direct: Option<(std::sync::Arc<crate::cache::Source>, memmap2::MmapMut)>,
    entries: Vec<Option<Entry>>,
    scratch: Scratch,
    sparse: bool,
    workers: Vec<Worker>,
    order: Vec<usize>,
    ring: std::collections::VecDeque<(usize, usize)>,
    refs: Vec<u8>,
    cursor: usize,
    used: usize,
    // Successful reads write a contiguous prefix before wrapping to zero.
    // Clearing logical offsets does not release the underlying pages.
    written: usize,
    mean: usize,
    count: usize,
}
impl Drop for Store {
    fn drop(&mut self) {
        // Direct stores share the inode with Source, which advises on drop.
        if self.direct.is_none() {
            crate::cache::discard_file_cache(&self.file);
        }
    }
}
impl Store {
    #[cfg(test)]
    fn open(path: &Path, plan: &mut Plan) -> Result<Self> {
        Self::open_sized(path, plan, crate::dispatch::workers().clamp(4, 64), 64)
    }
    pub(crate) fn open_sized(
        path: &Path,
        plan: &mut Plan,
        workers: usize,
        tokens: usize,
    ) -> Result<Self> {
        let (store, checksum) = Self::validated(path, plan, workers, tokens)?;
        let mut hash = blake3::Hasher::new();
        hash.update(&plan.fingerprint);
        hash.update(&checksum);
        plan.fingerprint = *hash.finalize().as_bytes();
        Ok(store)
    }

    // Server decode borrows the strict plan. Its prompt and snapshot identity
    // must never change when attaching a lossy decode-only sidecar.
    pub(crate) fn validated(
        path: &Path,
        plan: &Plan,
        workers: usize,
        tokens: usize,
    ) -> Result<(Self, [u8; 32])> {
        if crate::vq::is_oxq2h(path) {
            let (vq, checksum) = crate::vq::VqStore::validated(path, plan, workers, tokens)?;
            let file = File::open(path).map_err(io_error)?;
            return Ok((
                Self {
                    vq: Some(Box::new(vq)),
                    #[cfg(target_os = "macos")]
                    buffers: Default::default(),
                    file,
                    direct: None,
                    entries: Vec::new(),
                    scratch: Scratch::default(),
                    sparse: true,
                    order: Vec::new(),
                    workers: Vec::new(),
                    ring: std::collections::VecDeque::new(),
                    refs: Vec::new(),
                    cursor: 0,
                    used: 0,
                    written: 0,
                    mean: 0,
                    count: 0,
                },
                checksum,
            ));
        }
        let mut file = File::open(path).map_err(io_error)?;
        let count = keys(plan).count();
        let mut h = vec![0; index_bytes(count) - 32];
        let mut checksum = [0; 32];
        file.read_exact(&mut h).map_err(io_error)?;
        file.read_exact(&mut checksum).map_err(io_error)?;
        let sparse = h.starts_with(MAGIC2);
        let mut expected = header(plan);
        if sparse {
            expected[..8].copy_from_slice(MAGIC2);
        }
        if count == 0 || !h.starts_with(&expected) || blake3::hash(&h).as_bytes() != &checksum {
            return Err("invalid STQ header or checkpoint".into());
        }
        let mut entries: Vec<_> = (0..KEYS).map(|_| None).collect();
        let start = h.len() + 32;
        let mut offset = start;
        for (k, item) in keys(plan).zip(h[40..].as_chunks::<33>().0) {
            let rate = match item[0] {
                4 => Rate::Two,
                5 => Rate::TwoAndHalf,
                6 => Rate::Three,
                _ => return Err("invalid STQ rate".into()),
            };
            entries[k] = Some(Entry {
                offset: offset as u64,
                rate,
                hash: item[1..].try_into().unwrap(),
                resident: None,
            });
            offset = offset
                .checked_add(length(rate))
                .ok_or("STQ size overflow")?;
        }
        if file.metadata().map_err(io_error)?.len() != offset as u64 {
            return Err("wrong STQ length".into());
        }
        drop(h);
        let mut scratch = if sparse {
            Scratch::default()
        } else {
            Scratch::new()
        };
        scratch.outputs.resize(tokens * 10 * NANO.latent, 0.);
        crate::cache::discard_file_cache(&file);
        let direct = sparse
            .then(|| {
                let src = crate::cache::Source::from_file(path, file.try_clone().ok()?).ok()?;
                if !src.has_direct() {
                    return None;
                }
                Some((src, memmap2::MmapMut::map_anon(staging_bytes()).ok()?))
            })
            .flatten();
        Ok((
            Self {
                vq: None,
                #[cfg(target_os = "macos")]
                buffers: Default::default(),
                file,
                direct,
                entries,
                scratch,
                sparse,
                order: Vec::with_capacity(tokens * 10),
                workers: (0..workers)
                    .map(|_| {
                        let mut panel = Scratch::panel(8 * NANO.hidden);
                        if sparse {
                            panel.outputs.resize(8 * NANO.latent, 0.);
                        }
                        Worker { panel, zeros: 0 }
                    })
                    .collect(),
                ring: std::collections::VecDeque::with_capacity(count),
                refs: vec![0; KEYS],
                cursor: 0,
                used: 0,
                written: 0,
                mean: (offset - start).div_ceil(count),
                count,
            },
            checksum,
        ))
    }
    pub(crate) fn draft_resident(&self, id: usize) -> bool {
        self.vq
            .as_ref()
            .is_some_and(|vq| vq.fully_resident() && vq.is_resident(40, id))
    }

    pub(crate) fn is_vq(&self) -> bool {
        self.vq.is_some()
    }
    pub(crate) fn preload_if_full(&mut self, arena: &mut [u8]) -> Result<()> {
        if let Some(vq) = &mut self.vq {
            return vq.ensure_full_resident(arena);
        }
        Ok(())
    }
    pub(crate) fn payload_bytes(&self) -> usize {
        if let Some(vq) = &self.vq {
            return vq.payload_bytes();
        }
        self.mean * self.count
    }
    pub(crate) fn capacity(&self, bytes: usize) -> usize {
        if let Some(vq) = &self.vq {
            return vq.capacity(bytes);
        }
        (bytes / self.mean).min(self.count)
    }
    pub(crate) fn unused(&self, bytes: usize) -> u64 {
        if let Some(vq) = &self.vq {
            return vq.unused(bytes);
        }
        (bytes.min(self.payload_bytes()) - self.used) as u64
    }
    pub(crate) fn uncommitted(&self, bytes: usize) -> u64 {
        if let Some(vq) = &self.vq {
            return vq.uncommitted(bytes);
        }
        bytes.min(self.payload_bytes()).saturating_sub(self.written) as u64
    }
    pub(crate) fn resize(&mut self, bytes: usize) {
        if let Some(vq) = &mut self.vq {
            vq.resize(bytes);
            return;
        }
        #[cfg(target_os = "macos")]
        {
            self.buffers = Default::default();
        }
        self.written = self.written.min(bytes);
        self.clear();
    }
    pub(crate) fn stats(&self, bytes: usize) -> String {
        if let Some(vq) = &self.vq {
            return vq.stats(bytes);
        }
        format!(" stq_format={} stq_arena_bytes={bytes} stq_capacity_estimate={} stq_resident={} stq_used_bytes={} stq_written_bytes={}",
            if self.sparse {"oxstq2"} else {"oxstq1"}, self.capacity(bytes), self.ring.len(), self.used, self.written)
    }
    fn clear(&mut self) {
        for (k, _) in self.ring.drain(..) {
            self.refs[k] = 0;
            self.entries[k].as_mut().unwrap().resident = None;
        }
        self.cursor = 0;
        self.used = 0;
    }
    // Physical offsets in circular order from cursor. Rotate only metadata,
    // preserving even the cold prefix of a span blocked by a hot record.
    // Each skip consumes one of at most three credits per resident. No
    // credits accrue during a scan, so even a full, hot ring terminates.
    fn prepare_span(&mut self, capacity: usize, size: usize) -> usize {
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
                    self.cursor = at + length(self.entries[key].as_ref().unwrap().rate);
                    self.ring.rotate_left(victims);
                    continue 'scan;
                }
            }
            return victims;
        }
    }

    pub(crate) fn is_resident(&self, block: usize, id: usize) -> bool {
        if let Some(vq) = &self.vq {
            return vq.is_resident(block, id);
        }
        self.entries
            .get(block * NANO.experts + id)
            .and_then(|e| e.as_ref())
            .is_some_and(|e| e.resident.is_some())
    }

    #[cfg(all(test, target_os = "linux", feature = "testkit"))]
    pub(crate) fn has_direct(&self) -> bool {
        self.direct.is_some()
    }

    // Advisory only. Never advance CLOCK or publish unverified records.
    pub(crate) fn advise(&self, block: usize, ids: &[usize]) -> u64 {
        if let Some(vq) = &self.vq {
            return vq.advise(block, ids);
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            if self.direct.is_some() {
                return 0;
            }
            let mut submitted = 0;
            for &id in ids {
                let Some(e) = &self.entries[block * NANO.experts + id] else {
                    continue;
                };
                if e.resident.is_some() {
                    continue;
                }
                let Ok(offset) = libc::off_t::try_from(e.offset) else {
                    continue;
                };
                // SAFETY: the file stays open throughout this pointer-free call.
                let rc = unsafe {
                    libc::posix_fadvise(
                        self.file.as_raw_fd(),
                        offset,
                        length(e.rate) as libc::off_t,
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

    fn fetch(&mut self, k: usize, arena: &mut [u8]) -> Result<(Rate, usize)> {
        let entry = self.entries[k].as_ref().ok_or("missing STQ expert")?;
        let rate = entry.rate;
        if let Some(pos) = entry.resident {
            self.refs[k] = (self.refs[k] + 1).min(3);
            return Ok((rate, pos));
        }
        let size = length(rate);
        if size > arena.len() {
            return Err("short STQ arena".into());
        }
        let victims = self.prepare_span(arena.len(), size);
        let pos = self.cursor;
        // Unpublish before reading, including on a failed or corrupt read.
        for (old, _) in self.ring.drain(..victims) {
            let e = self.entries[old].as_mut().unwrap();
            self.used -= length(e.rate);
            e.resident = None;
        }
        let e = self.entries[k].as_mut().unwrap();
        let dst = &mut arena[pos..pos + size];
        if let Some((source, staging)) = &mut self.direct {
            let span = crate::cache::Span::new(source, e.offset, size)?;
            let range = span.read_into(staging)?;
            dst.copy_from_slice(&staging[range]);
        } else {
            self.file.read_exact_at(dst, e.offset).map_err(io_error)?;
            #[cfg(target_os = "linux")]
            if let (Ok(off), Ok(len)) =
                (libc::off_t::try_from(e.offset), libc::off_t::try_from(size))
            {
                use std::os::fd::AsRawFd;
                // SAFETY: the open file and validated range cover this copied record.
                unsafe {
                    libc::posix_fadvise(self.file.as_raw_fd(), off, len, libc::POSIX_FADV_DONTNEED)
                };
            }
        }
        let (rows, columns) = dst.split_at(if !self.sparse { size } else { size / 2 });
        if blake3::hash(dst).as_bytes() != &e.hash
            || columns
                .chunks_exact(rate.bytes() + 2)
                .any(|t| !f16::from_le_bytes([t[0], t[1]]).is_finite())
            || rows.chunks_exact(e.rate.tile()).any(|t| {
                t[..8]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .any(|v| !f16::from_le_bytes([v[0], v[1]]).is_finite())
            })
        {
            return Err("corrupt STQ expert".into());
        }
        debug_assert!(pos <= self.written);
        self.written = self.written.max(pos + size);
        self.ring.push_back((k, self.cursor));
        self.cursor += size;
        self.used += size;
        e.resident = Some(pos);
        Ok((rate, pos))
    }
}
impl Store {
    fn lookup(
        &mut self,
        k: usize,
        arena: &mut [u8],
        ranks: usize,
        stats: &mut crate::stats::Stats,
    ) -> Result<(Rate, usize)> {
        let hit = self.entries[k]
            .as_ref()
            .is_some_and(|e| e.resident.is_some());
        let job = self.fetch(k, arena)?;
        stats.stq_routes += ranks as u64;
        stats.stq_misses += u64::from(!hit);
        stats.routes += ranks as u64;
        if hit {
            stats.hits += ranks as u64;
        } else {
            stats.misses += 1;
            if k / NANO.experts == 40 {
                stats.mtp_misses += 1;
            } else if stats.prefilling {
                stats.prefill_misses += 1;
            } else {
                stats.decode_misses += 1;
            }
        }
        Ok(job)
    }

    fn use_metal(_stats: &crate::stats::Stats) -> bool {
        #[cfg(target_os = "macos")]
        {
            _stats.fast_stq && !_stats.prefilling && crate::metal::trellis_enabled()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    fn dispatch(
        &mut self,
        jobs: &[Job<'_>],
        arena: &[u8],
        x: &[crate::Row],
        stats: &mut crate::stats::Stats,
    ) {
        let start = std::time::Instant::now();
        let workers = &mut self.workers[..jobs.len()];
        #[cfg(target_os = "macos")]
        let metal = Self::use_metal(stats)
            && metal_dispatch(&mut self.buffers, workers, jobs, arena, x, self.sparse);
        #[cfg(not(target_os = "macos"))]
        let metal = false;
        if !metal {
            crate::dispatch::chunks(workers, 1, 1, |i, worker| {
                let (rate, pos, ranks) = jobs[i];
                worker[0].run(rate, &arena[pos..][..length(rate)], ranks, x);
            });
        }
        stats.expert_decode_ns += start.elapsed().as_nanos();
        for (worker, &(_, _, ranks)) in workers.iter().zip(jobs) {
            stats.zeros += worker.zeros;
            let rows = if self.sparse {
                &worker.panel.outputs
            } else {
                &worker.panel.rows
            };
            for (&rank, row) in ranks
                .iter()
                .zip(rows.as_chunks::<{ NANO.latent }>().0.iter())
            {
                self.scratch.outputs[rank * NANO.latent..][..NANO.latent].copy_from_slice(row);
            }
        }
    }

    // A miss writes one contiguous range, possibly after wrapping. Complete
    // any overlapping borrows before fetch can evict and overwrite them.
    fn overlaps(&mut self, key: usize, capacity: usize, jobs: &[Job<'_>]) -> bool {
        let Some(entry) = &self.entries[key] else {
            return false;
        };
        if entry.resident.is_some() || jobs.is_empty() {
            return false;
        }
        let size = length(entry.rate);
        if size > capacity {
            return true;
        }
        // Leave the hand at the selected cold span. Dispatch cannot change
        // the ring, so fetch will find that span without aging another key.
        self.prepare_span(capacity, size);
        let pos = self.cursor;
        jobs.iter()
            .any(|&(rate, at, _)| pos < at + length(rate) && at < pos + size)
    }

    #[allow(clippy::too_many_arguments)]
    fn wide(
        &mut self,
        arena: &mut [u8],
        block: usize,
        ids: &[usize],
        order: &[usize],
        x: &[crate::Row],
        stats: &mut crate::stats::Stats,
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<()> {
        let mut jobs = [(Rate::Two, 0, &[][..]); 64];
        let mut n = 0;
        for ranks in order.chunk_by(|&i, &j| ids[i] == ids[j]) {
            crate::graph::check_cancel(cancel)?;
            let key = block * NANO.experts + ids[ranks[0]];
            if self.overlaps(key, arena.len(), &jobs[..n]) {
                self.dispatch(&jobs[..n], arena, x, stats);
                n = 0;
                crate::graph::check_cancel(cancel)?;
            }
            let (rate, pos) = self.lookup(key, arena, ranks.len(), stats)?;
            for tile in ranks.chunks(8) {
                jobs[n] = (rate, pos, tile);
                n += 1;
                if n == self.workers.len() {
                    self.dispatch(&jobs[..n], arena, x, stats);
                    n = 0;
                    crate::graph::check_cancel(cancel)?;
                }
            }
        }
        if n != 0 {
            self.dispatch(&jobs[..n], arena, x, stats);
        }
        Ok(())
    }

    // Independent serial reference for decode tests and benchmarks.
    #[cfg(test)]
    fn grouped(
        &mut self,
        arena: &mut [u8],
        block: usize,
        group: &[usize],
        x: &[crate::Row],
        stats: &mut crate::stats::Stats,
    ) -> Result<()> {
        let mut order: [usize; 80] = std::array::from_fn(|i| i);
        let order = &mut order[..group.len()];
        order.sort_unstable_by_key(|&i| group[i]);
        for ranks in order.chunk_by(|&i, &j| group[i] == group[j]) {
            let k = block * NANO.experts + group[ranks[0]];
            let (rate, pos) = self.lookup(k, arena, ranks.len(), stats)?;
            let mut remaining = ranks;
            while !remaining.is_empty() {
                let m = match remaining.len() {
                    8 => 8,
                    4.. => 4,
                    _ => 1,
                };
                let (lanes, rest) = remaining.split_at(m);
                remaining = rest;
                let s = &mut self.scratch;
                for (dst, &i) in s
                    .rows
                    .as_chunks_mut::<{ NANO.latent }>()
                    .0
                    .iter_mut()
                    .zip(lanes)
                {
                    dst.copy_from_slice(&x[i / 10]);
                }
                stats.zeros += s.expert(
                    rate,
                    &arena[pos..pos + length(rate)],
                    NANO.latent,
                    NANO.hidden,
                    m,
                );
                for (row, &i) in s.rows.as_chunks::<{ NANO.latent }>().0.iter().zip(lanes) {
                    s.outputs[i * NANO.latent..][..NANO.latent].copy_from_slice(row);
                }
            }
        }
        Ok(())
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
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<()> {
        if let Some(vq) = &mut self.vq {
            return vq.run(arena, block, ids, weights, latent, sum, stats, cancel);
        }
        crate::graph::check_cancel(cancel)?;
        let count = latent.len() * 10;
        if count > self.scratch.outputs.len() / NANO.latent {
            return Err("STQ batch exceeds reserved workspace".into());
        }
        let group = &ids[..count];
        stats.activations += (count * NANO.hidden) as u64;
        if !self.sparse && latent.len() == 1 && !Self::use_metal(stats) {
            let s = &mut self.scratch;
            s.rows[..NANO.latent].copy_from_slice(&latent[0]);
            s.prepare::<1>(NANO.latent);
            // Finish all borrowed records before a miss can wrap the
            // ring and overwrite one. Hits never move the CLOCK hand.
            let mut jobs = [(Rate::Two, 0); 10];
            let mut first = 0;
            for (i, &id) in group.iter().enumerate() {
                let key = block * NANO.experts + id;
                if i > first
                    && self.entries[key]
                        .as_ref()
                        .is_none_or(|e| e.resident.is_none())
                {
                    self.scratch.decode(&jobs[first..i], arena, first, stats);
                    first = i;
                }
                jobs[i] = self.lookup(key, arena, 1, stats)?;
            }
            self.scratch.decode(&jobs[first..], arena, first, stats);
        } else {
            let mut order = std::mem::take(&mut self.order);
            order.clear();
            order.extend((0..count).filter(|&i| weights[i] != 0.));
            order.sort_unstable_by_key(|&i| group[i]);
            let result = self.wide(arena, block, group, &order, latent, stats, cancel);
            self.order = order;
            result?;
        }
        for_each_group(latent, cancel, |batch, x| {
            for (token, dst) in sum[batch * 8..][..x.len()].iter_mut().enumerate() {
                let mut rotated = [0.; NANO.latent];
                let acc = if self.sparse {
                    &mut rotated[..]
                } else {
                    &mut dst[..]
                };
                let first = (batch * 8 + token) * 10;
                for (rank, &weight) in weights[first..][..10].iter().enumerate() {
                    if weight == 0. {
                        continue;
                    }
                    let row = &self.scratch.outputs[(first + rank) * NANO.latent..][..NANO.latent];
                    for (a, v) in acc.iter_mut().zip(row) {
                        *a += weight * v;
                    }
                }
                if self.sparse {
                    rotation::inverse(&mut rotated);
                    for (a, v) in dst.iter_mut().zip(rotated) {
                        *a += v;
                    }
                }
            }
            Ok(())
        })
    }
}

fn for_each_group(
    latent: &[crate::Row],
    cancel: Option<&std::sync::atomic::AtomicBool>,
    mut process: impl FnMut(usize, &[crate::Row]) -> Result<()>,
) -> Result<()> {
    for (batch, rows) in latent.chunks(8).enumerate() {
        crate::graph::check_cancel(cancel)?;
        process(batch, rows)?;
    }
    Ok(())
}

#[cfg(any(test, feature = "testkit"))]
pub(crate) fn write_mini_pack(path: &Path, plan: &Plan, format: Format) {
    // Sparse file with valid all-zero production records and real digests.
    let mut h = header(plan);
    if format == Format::Stq2 {
        h[..8].copy_from_slice(MAGIC2);
    }
    let size = length(Rate::Two);
    let digest = blake3::hash(&vec![0; size]);
    for _ in keys(plan) {
        h.push(Rate::Two as u8);
        h.extend(digest.as_bytes());
    }
    h.extend(blake3::hash(&h).as_bytes());
    let mut file = File::create_new(path).unwrap();
    file.write_all(&h).unwrap();
    file.set_len((h.len() + size * keys(plan).count()) as u64)
        .unwrap();
}

#[cfg(test)]
pub(crate) mod tests;
