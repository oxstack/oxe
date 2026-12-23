//! Opt-in persistent team for FQSV2562+ greedy proposals. The measured
//! shortlist cost varied across runs on Snapdragon X Plus. See X-PLUS-W5-5.
use super::*;
use std::sync::{
    atomic::{
        AtomicI32, AtomicU32, AtomicUsize,
        Ordering::{AcqRel, Relaxed},
    },
    OnceLock,
};

pub(super) struct Scratch {
    values: Vec<AtomicU32>,
    dots: Vec<[AtomicI32; 4]>,
}
impl Scratch {
    pub(super) fn new() -> Self {
        Self {
            dots: (0..N / 4).map(|_| Default::default()).collect(),
            values: (0..N / 128).map(|_| AtomicU32::new(0)).collect(),
        }
    }
}

impl Plus {
    pub(super) fn fused_shortlist(
        &self,
        exec: &Executor<'_, '_>,
        m: &Matrix<'_>,
        scratch: &mut PlusScratch,
        b: usize,
    ) -> Result<(usize, f32)> {
        let PlusScratch {
            input,
            x,
            scan: Scratch { values, dots },
            peaks,
            scores,
        } = scratch;
        let rank = self.basis.len() / D - self.exact;
        let query = Phase::new();
        let leading = Phase::new();
        let selected = Phase::new();
        let error = OnceLock::new();
        let scores = Mutex::new(&mut scores[..b * 128]);
        let peaks = Mutex::new(peaks);

        // One persistent pool job and one join. Each dependency needs a
        // team rendezvous before a single worker publishes the next inputs.
        // The relaxed scratch slots have one writer each between barriers.
        let work = |tid: usize, threads: usize, sync: &mut dyn FnMut()| {
            let range = |n: usize| n * tid / threads..n * (tid + 1) / threads;
            let axes = self.basis.as_chunks::<D>().0;
            for group in range(axes.len().div_ceil(4)) {
                let start = 4 * group;
                let end = axes.len().min(start + 4);
                basis_group(&axes[start..end], x, &values[start..end]);
            }
            let Some(q) = query.finish(threads, sync, || Query::new(values, self.exact, rank))
            else {
                return;
            };
            for i in range(N / 128) {
                let peak = self.draft_peak(i, q, dots);
                values[i].store(peak.to_bits(), Relaxed);
            }
            let Some(first) = leading.finish(threads, sync, || {
                pick::<KEEP>(values, &mut peaks.lock().unwrap()[..], None, KEEP)
            }) else {
                return;
            };
            for i in range(KEEP) {
                let peak = self.full_peak(first[i], q, rank, dots);
                values[i].store(peak.to_bits(), Relaxed);
            }
            let Some(blocks) = selected.finish(threads, sync, || {
                let mut ids =
                    pick::<32>(values, &mut peaks.lock().unwrap()[..KEEP], Some(first), b)?;
                ids[..b].sort_unstable();
                Some(ids)
            }) else {
                return;
            };
            // Only packed reranking can fail per worker. No barrier follows it.
            for i in range(b) {
                let mut row = [0.; 128];
                if let Err(e) = m.tile(blocks[i] * 128, input, 1, &mut row) {
                    let _ = error.set(e);
                    return;
                }
                scores.lock().unwrap()[i * 128..][..128].copy_from_slice(&row);
            }
        };
        if let Some(team) = exec.team() {
            team.pool
                .run(|ctx| work(ctx.tid, ctx.nthreads, &mut || ctx.short_phase_barrier()));
        } else {
            work(0, 1, &mut || {});
        }
        if let Some(e) = error.into_inner() {
            return Err(e);
        }
        let blocks = selected.output.into_inner().flatten().ok_or_else(invalid)?;
        let scores = scores.into_inner().map_err(|_| invalid())?;
        let i = crate::fitq_draft::greedy(scores)?;
        Ok((blocks[i / 128] * 128 + i % 128, margin(scores, i)))
    }

    fn draft_peak(&self, block: usize, q: &Query, saved: &[[AtomicI32; 4]]) -> f32 {
        let mut peak = [f32::NEG_INFINITY; 4];
        for (group, dst) in saved.iter().enumerate().skip(block * 32).take(32) {
            let dots = four_dots(
                &self.prefix[group * 4 * FIRST_RANK..][..4 * FIRST_RANK],
                &q.codes[..FIRST_RANK],
            );
            let weights = &self.draft_bias[group * self.exact..][..self.exact];
            for (dst, dot) in dst.iter().zip(dots) {
                dst.store(dot, Relaxed);
            }
            let sums = if self.exact == 8 {
                bias_dot(&weights[..8], &q.bias[..8])
            } else {
                bias_dot(weights, &q.bias[..self.exact])
            };
            update_peak(&mut peak, dots, q.scale, &self.scales[group], sums);
        }
        peak.into_iter().fold(f32::NEG_INFINITY, f32::max)
    }

    fn full_peak(&self, block: usize, q: &Query, rank: usize, saved: &[[AtomicI32; 4]]) -> f32 {
        let tail = rank - FIRST_RANK;
        let stride = self.exact + 4;
        let mut peak = f32::NEG_INFINITY;
        for i in (block * 128..(block + 1) * 128).step_by(4) {
            let prefix = saved[i / 4].each_ref().map(|v| v.load(Relaxed));
            let suffix = four_dots(
                &self.suffix[i * tail..][..4 * tail],
                &q.codes[FIRST_RANK..rank],
            );
            let weights = &self.rows[i * stride..][..4 * stride];
            let mut sums = [0.; 4];
            for (k, &v) in q.bias[..self.exact].iter().enumerate() {
                for j in 0..4 {
                    sums[j] += weights[j * stride + k] * v;
                }
            }
            for j in 0..4 {
                let dot = prefix[j] + suffix[j];
                peak = peak.max(dot as f32 * q.scale * self.scales[i / 4][j] + sums[j]);
            }
        }
        peak
    }
}

const KEEP: usize = 128;

// The last worker to arrive consumes the completed outputs while peers
// wait at the pool's bounded short-phase barrier. Publish even failure so
// every participant exits at the same boundary, including a one-lane run.
struct Phase<T> {
    arrived: AtomicUsize,
    output: OnceLock<Option<T>>,
}
impl<T> Phase<T> {
    fn new() -> Self {
        Self {
            arrived: AtomicUsize::new(0),
            output: OnceLock::new(),
        }
    }
    fn finish(
        &self,
        threads: usize,
        sync: &mut dyn FnMut(),
        reduce: impl FnOnce() -> Option<T>,
    ) -> Option<&T> {
        if self.arrived.fetch_add(1, AcqRel) + 1 == threads {
            let _ = self.output.set(reduce());
        }
        sync();
        self.output.get().unwrap().as_ref()
    }
}

struct Query {
    bias: [f32; 16],
    codes: [i8; 384],
    scale: f32,
}
impl Query {
    fn new(values: &[AtomicU32], exact: usize, rank: usize) -> Option<Self> {
        let mut z = [0.; 400];
        let z = &mut z[..exact + rank];
        for (v, src) in z.iter_mut().zip(values) {
            *v = f32::from_bits(src.load(Relaxed));
            if !v.is_finite() {
                return None;
            }
        }
        let (head, residual) = z.split_at(exact);
        let mut bias = [0.; 16];
        bias[..exact].copy_from_slice(head);
        let scale = residual.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
        let mut codes = [0; 384];
        if scale != 0. {
            for (dst, v) in codes.iter_mut().zip(residual) {
                *dst = (v / scale).round() as i8;
            }
        }
        Some(Self { bias, codes, scale })
    }
}

fn pick<const SIZE: usize>(
    values: &[AtomicU32],
    peaks: &mut [(usize, f32)],
    ids: Option<&[usize; KEEP]>,
    k: usize,
) -> Option<[usize; SIZE]> {
    for (i, dst) in peaks.iter_mut().enumerate() {
        let value = f32::from_bits(values[i].load(Relaxed));
        if !value.is_finite() {
            return None;
        }
        *dst = (ids.map_or(i, |v| v[i]), value);
    }
    select(peaks, k);
    let mut out = [0; SIZE];
    for (dst, &(i, _)) in out[..k].iter_mut().zip(peaks.iter()) {
        *dst = i;
    }
    Some(out)
}

// Four adjacent axes share each pair of query vectors. Separate multiplies
// and adds preserve all eight partial sums and the final scalar lane order.
fn basis_group(axes: &[[f32; D]], x: &[f32], dst: &[AtomicU32]) {
    #[cfg(target_arch = "aarch64")]
    if let [a, b, c, d] = axes {
        use std::arch::aarch64::*;
        let x: &[f32; D] = x.try_into().unwrap();
        // SAFETY: each input is D floats and D is a multiple of eight.
        unsafe {
            let mut accum = [[vdupq_n_f32(0.); 2]; 4];
            for i in (0..D).step_by(8) {
                let lo = vld1q_f32(x.as_ptr().add(i));
                let hi = vld1q_f32(x.as_ptr().add(i + 4));
                for (axis, v) in [a, b, c, d].into_iter().zip(&mut accum) {
                    let p = axis.as_ptr().add(i);
                    v[0] = vaddq_f32(v[0], vmulq_f32(lo, vld1q_f32(p)));
                    v[1] = vaddq_f32(v[1], vmulq_f32(hi, vld1q_f32(p.add(4))));
                }
            }
            for (v, slot) in accum.iter().zip(dst) {
                let mut lanes = [0.; 8];
                vst1q_f32(lanes.as_mut_ptr(), v[0]);
                vst1q_f32(lanes.as_mut_ptr().add(4), v[1]);
                slot.store(lanes.iter().sum::<f32>().to_bits(), Relaxed);
            }
        }
        return;
    }
    for (axis, slot) in axes.iter().zip(dst) {
        slot.store(basis_dot(axis, x).to_bits(), Relaxed);
    }
}

#[inline]
fn update_peak(peak: &mut [f32; 4], dots: [i32; 4], scale: f32, scales: &[f32; 4], sums: [f32; 4]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: every array spans one full vector.
    unsafe {
        use std::arch::aarch64::*;
        let a = vcvtq_f32_s32(vld1q_s32(dots.as_ptr()));
        let b = vmulq_f32(vmulq_n_f32(a, scale), vld1q_f32(scales.as_ptr()));
        let s = vaddq_f32(b, vld1q_f32(sums.as_ptr()));
        vst1q_f32(peak.as_mut_ptr(), vmaxnmq_f32(s, vld1q_f32(peak.as_ptr())));
    }
    #[cfg(not(target_arch = "aarch64"))]
    for j in 0..4 {
        peak[j] = peak[j].max(dots[j] as f32 * scale * scales[j] + sums[j]);
    }
}

#[inline(always)]
fn bias_dot(weights: &[[u16; 4]], bias: &[f32]) -> [f32; 4] {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: one four-lane BF16 group per load and four FP32 outputs.
    unsafe {
        use std::arch::aarch64::*;
        let mut sums = vdupq_n_f32(0.);
        for (w, &v) in weights.iter().zip(bias) {
            let bits = vshlq_n_u32::<16>(vmovl_u16(vld1_u16(w.as_ptr())));
            sums = vaddq_f32(sums, vmulq_n_f32(vreinterpretq_f32_u32(bits), v));
        }
        let mut out = [0.; 4];
        vst1q_f32(out.as_mut_ptr(), sums);
        out
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sums = [0.; 4];
        for (w, &v) in weights.iter().zip(bias) {
            for j in 0..4 {
                sums[j] += f32::from_bits(u32::from(w[j]) << 16) * v;
            }
        }
        sums
    }
}

#[test]
fn grouped_basis_matches_independent_axes() {
    let a: [f32; D] = std::array::from_fn(|i| (i % 23) as f32 / 13. - 1.);
    let x: [f32; D] = std::array::from_fn(|i| (i % 43) as f32 / 19. - 1.);
    let axes: Vec<[f32; D]> = (0..4)
        .map(|j| std::array::from_fn(|i| a[(i + j * 37) % D]))
        .collect();
    for n in 1..=4 {
        let dst: [AtomicU32; 4] = Default::default();
        basis_group(&axes[..n], &x, &dst[..n]);
        for (axis, slot) in axes.iter().zip(&dst).take(n) {
            assert_eq!(slot.load(Relaxed), basis_dot(axis, &x).to_bits());
        }
    }
}

#[test]
fn shortlist_keeps_global_ids_on_ties_and_rejects_nonfinite_scores() {
    let values: [AtomicU32; KEEP] = std::array::from_fn(|_| AtomicU32::new(1f32.to_bits()));
    let first = std::array::from_fn(|i| 2 * (KEEP - i));
    let mut scratch = [(0, 0.); KEEP];
    let mut blocks = pick::<16>(&values, &mut scratch, Some(&first), 16).unwrap();
    blocks.sort_unstable();
    assert_eq!(blocks, std::array::from_fn(|i| 2 * (i + 1)));
    values[KEEP - 1].store(f32::NAN.to_bits(), Relaxed);
    assert!(pick::<16>(&values, &mut scratch, Some(&first), 16).is_none());
}

#[test]
fn ordered_bf16_bias_and_scaled_peak() {
    let weights: [[u16; 4]; 16] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (((i as f32 - 12.0) / (j + 3) as f32).to_bits() >> 16) as u16)
    });
    let bias: [f32; 16] = std::array::from_fn(|i| (i as f32 - 4.0) / 7.0);
    let dots = [-777, 853, 0, 67];
    let scales = [0.25, 0.7, 1.3, 0.01];
    for n in 8..=16 {
        let sums = bias_dot(&weights[..n], &bias[..n]);
        let mut peak = [f32::NEG_INFINITY; 4];
        update_peak(&mut peak, dots, 0.003, &scales, sums);
        for j in 0..4 {
            let mut sum = 0f32;
            for i in 0..n {
                sum += f32::from_bits(u32::from(weights[i][j]) << 16) * bias[i];
            }
            assert_eq!(sums[j].to_bits(), sum.to_bits());
            let expected = dots[j] as f32 * 0.003 * scales[j] + sum;
            assert_eq!(peak[j].to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn shortlist_phase_publishes_failure_to_the_whole_team() {
    let cpus = sched::online_allowed_cpus();
    if cpus.len() < 2 {
        return;
    }
    let pool = sched::Pool::new(&cpus[..cpus.len().min(6)], std::time::Duration::ZERO).unwrap();
    let phase = Phase::<usize>::new();
    let finished = AtomicUsize::new(0);
    pool.run(|ctx| {
        let out = phase.finish(ctx.nthreads, &mut || ctx.short_phase_barrier(), || None);
        if out.is_none() {
            finished.fetch_add(1, Relaxed);
        }
    });
    assert_eq!(finished.load(Relaxed), pool.nthreads());
}
