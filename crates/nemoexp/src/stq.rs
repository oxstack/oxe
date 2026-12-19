//! OXSTQ1 and OXSTQ2 routed weights. Rates are in half bits per weight.
use crate::{mxfp4, rotation, Result};
use half::f16;
use rayon::prelude::*;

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
    let mut result = vec![0; src.len() / 17 / 16 * rate.tile()];
    let stride = cols / 32 * 17;
    result
        .par_chunks_mut(cols / 128 * rate.tile())
        .zip(src.par_chunks(4 * stride))
        .try_for_each(|(tiles, rows)| -> Result<()> {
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
    fn outputs_only() -> Self {
        Self {
            outputs: vec![0.; 80 * NANO.latent],
            ..Self::default()
        }
    }
    fn new() -> Self {
        let n = 10 * NANO.hidden;
        Self {
            down: (0..10)
                .map(|_| Down {
                    q: [[0; 32]; NANO.hidden / 32],
                    factors: [0.; NANO.hidden / 32],
                    zeros: 0,
                })
                .collect(),
            rows: vec![0.; n],
            q: vec![[0; 32]; n / 32],
            factors: vec![0.; n / 32],
            ..Self::outputs_only()
        }
    }
    fn project(&mut self, rate: Rate, w: &[u8], cols: usize, m: usize) {
        // Specialize the scale/reduction loop once per projection.
        match m {
            1 => self.project_rows::<1>(rate, w, cols),
            4 => self.project_rows::<4>(rate, w, cols),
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

    fn prepare<const M: usize>(&mut self, cols: usize) {
        for a in 0..M {
            let x = &mut self.rows[a * cols..][..cols];
            rotation::rotate(x);
            for (j, v) in x.as_chunks::<32>().0.iter().enumerate() {
                let k = j * M + a;
                let q = crate::q8::Block::quant(v);
                self.factors[k] = q.scale;
                self.q[k] = q.values;
            }
        }
    }

    fn multiply<const M: usize>(
        rate: Rate,
        w: &[u8],
        cols: usize,
        q: &[[i8; 32]],
        factors: &[f32],
        dst: &mut [f32],
    ) {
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
        .flat_map(|(b, (_, w))| (0..w.experts.len()).map(move |i| b * NANO.experts + i))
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
    let mut h = header(plan);
    if format == Format::Stq2 {
        h[..8].copy_from_slice(MAGIC2);
    }
    let mut tmp = tempfile::NamedTempFile::new_in(output.parent().unwrap_or(Path::new(".")))
        .map_err(io_error)?;
    tmp.seek(SeekFrom::Start(
        (h.len() + 33 * keys(plan).count() + 32) as u64,
    ))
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
                let mut bytes = pack_matrix(rate, up, NANO.latent)?;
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
pub(crate) struct Store {
    file: File,
    entries: Vec<Option<Entry>>,
    scratch: Scratch,
    columns: Vec<sparse::Worker>,
    fifo: std::collections::VecDeque<(usize, usize)>,
    cursor: usize,
    used: usize,
    // Successful reads write a contiguous prefix before wrapping to zero.
    // Clearing logical offsets does not release the underlying pages.
    written: usize,
    mean: usize,
    count: usize,
}
impl Store {
    pub(crate) fn open(path: &Path, plan: &mut Plan) -> Result<Self> {
        let (store, checksum) = Self::validated(path, plan)?;
        let mut hash = blake3::Hasher::new();
        hash.update(&plan.fingerprint);
        hash.update(&checksum);
        plan.fingerprint = *hash.finalize().as_bytes();
        Ok(store)
    }

    // Server decode borrows the strict plan. Its prompt and snapshot identity
    // must never change when attaching a lossy decode-only sidecar.
    pub(crate) fn validated(path: &Path, plan: &Plan) -> Result<(Self, [u8; 32])> {
        let mut file = File::open(path).map_err(io_error)?;
        let count = keys(plan).count();
        let mut h = vec![0; 40 + 33 * count];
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
        // Keep the index, FIFO and panels inside open_stq's 4 MiB reserve.
        // Sparse workers only share the rank-ordered output staging area.
        drop(h);
        Ok((
            Self {
                file,
                entries,
                scratch: if sparse {
                    Scratch::outputs_only()
                } else {
                    Scratch::new()
                },
                columns: if sparse {
                    (0..10).map(|_| sparse::Worker::new()).collect()
                } else {
                    Vec::new()
                },
                fifo: std::collections::VecDeque::with_capacity(count),
                cursor: 0,
                used: 0,
                written: 0,
                mean: (offset - start).div_ceil(count),
                count,
            },
            checksum,
        ))
    }
    pub(crate) fn payload_bytes(&self) -> usize {
        self.mean * self.count
    }
    pub(crate) fn capacity(&self, bytes: usize) -> usize {
        (bytes / self.mean).min(self.count)
    }
    pub(crate) fn unused(&self, bytes: usize) -> u64 {
        (bytes.min(self.payload_bytes()) - self.used) as u64
    }
    pub(crate) fn uncommitted(&self, bytes: usize) -> u64 {
        bytes.min(self.payload_bytes()).saturating_sub(self.written) as u64
    }
    pub(crate) fn resize(&mut self, bytes: usize) {
        self.written = self.written.min(bytes);
        self.clear();
    }
    pub(crate) fn stats(&self, bytes: usize) -> String {
        format!(" stq_format={} stq_arena_bytes={bytes} stq_capacity_estimate={} stq_resident={} stq_used_bytes={} stq_written_bytes={}",
            if self.columns.is_empty() {"oxstq1"} else {"oxstq2"}, self.capacity(bytes), self.fifo.len(), self.used, self.written)
    }
    fn clear(&mut self) {
        for (k, _) in self.fifo.drain(..) {
            self.entries[k].as_mut().unwrap().resident = None;
        }
        self.cursor = 0;
        self.used = 0;
    }
    // FIFO byte ring. A wrap can leave a short unused suffix. Evict all
    // overlapping records before reading so a failed read cannot publish data.
    fn fetch(&mut self, k: usize, arena: &mut [u8]) -> Result<(Rate, usize)> {
        let entry = self.entries[k].as_ref().ok_or("missing STQ expert")?;
        let rate = entry.rate;
        if let Some(pos) = entry.resident {
            return Ok((rate, pos));
        }
        let size = length(rate);
        if size > arena.len() {
            return Err("short STQ arena".into());
        }
        if self.cursor > usize::MAX - 2 * arena.len() {
            self.clear();
        }
        let mut pos = self.cursor % arena.len();
        if pos + size > arena.len() {
            self.cursor += arena.len() - pos;
            pos = 0;
        }
        while let Some(&(old, at)) = self.fifo.front() {
            if self.cursor + size - at <= arena.len() {
                break;
            }
            let e = self.entries[old].as_mut().unwrap();
            self.used -= length(e.rate);
            e.resident = None;
            self.fifo.pop_front();
        }
        let e = self.entries[k].as_mut().unwrap();
        let dst = &mut arena[pos..pos + size];
        self.file.read_exact_at(dst, e.offset).map_err(io_error)?;
        let (rows, columns) = dst.split_at(if self.columns.is_empty() {
            size
        } else {
            size / 2
        });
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
        self.fifo.push_back((k, self.cursor));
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

    // Repeated experts share M4/M8 tiles across tokens. Also used as
    // the serial reference for single-token decode in tests.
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
        for_each_group(latent, cancel, |batch, x| {
            let start = batch * 80;
            let group = &ids[start..][..x.len() * 10];
            stats.activations += (group.len() * NANO.hidden) as u64;
            if !self.columns.is_empty() {
                self.sparse_group(arena, block, group, x, stats)?;
                for (token, dst) in sum[batch * 8..][..x.len()].iter_mut().enumerate() {
                    let mut rotated = [0.; NANO.latent];
                    for rank in token * 10..token * 10 + 10 {
                        let row = &self.scratch.outputs[rank * NANO.latent..][..NANO.latent];
                        for (a, v) in rotated.iter_mut().zip(row) {
                            *a += weights[start + rank] * v;
                        }
                    }
                    rotation::inverse(&mut rotated);
                    for (a, v) in dst.iter_mut().zip(rotated) {
                        *a += v;
                    }
                }
                return Ok(());
            }
            if x.len() == 1 {
                let s = &mut self.scratch;
                s.rows[..NANO.latent].copy_from_slice(&x[0]);
                s.prepare::<1>(NANO.latent);
                // Finish all borrowed records before a miss can wrap the
                // ring and overwrite one. Hits never move the FIFO cursor.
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
                self.grouped(arena, block, group, x, stats)?;
            }
            for (i, row) in self
                .scratch
                .outputs
                .as_chunks::<{ NANO.latent }>()
                .0
                .iter()
                .take(group.len())
                .enumerate()
            {
                for (dst, v) in sum[batch * 8 + i / 10].iter_mut().zip(row) {
                    *dst += weights[start + i] * v;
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

#[cfg(feature = "testkit")]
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
mod tests;
