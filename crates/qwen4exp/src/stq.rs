//! OXQSTQ1 routed projections. The four-row codec and dot schedule are
//! adapted from NeMo E17. Qwen uses SwiGLU and separate gate/up matrices.
use crate::qwen4_experts::{EXPERTS, FF_EXP, LAYERS, N_EMBD, TOP_K};
use half::f16;
mod kernel;
use kernel::{dot, Rate};
mod store;
pub(crate) use store::Sidecar;
pub use store::{check_mapped_fallback, pack};

const MATRIX: usize = N_EMBD * FF_EXP;

// Orthonormal signed Walsh-Hadamard, independent of thread and row order.
fn rotate(row: &mut [f32]) {
    let mut seed = 0x9e3779b9u32;
    let norm = (row.len() as f32).sqrt().recip();
    for v in row.iter_mut() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        *v *= if seed & 1 == 0 { norm } else { -norm };
    }
    let mut stride = 1;
    while stride < row.len() {
        for pair in row.chunks_exact_mut(2 * stride) {
            let (lo, hi) = pair.split_at_mut(stride);
            for (a, b) in lo.iter_mut().zip(hi) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        stride *= 2;
    }
}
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

fn pack_matrix(rate: Rate, src: &mut [f32], cols: usize) -> Result<Vec<u8>, String> {
    let mut result = vec![0; src.len() / 512 * rate.tile()];
    for (tiles, rows) in result
        .chunks_exact_mut(cols / 128 * rate.tile())
        .zip(src.chunks_exact_mut(4 * cols))
    {
        for (r, x) in rows.chunks_exact_mut(cols).enumerate() {
            rotate(x);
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
    }
    Ok(result)
}

struct Scratch {
    rows: Vec<f32>,
    gate: Vec<f32>,
    q: Vec<[i8; 32]>,
    factors: Vec<f32>,
}
impl Scratch {
    fn new() -> Self {
        let n = 8 * N_EMBD;
        Self {
            rows: vec![0.; n],
            gate: vec![0.; 8 * FF_EXP],
            q: vec![[0; 32]; n / 32],
            factors: vec![0.; n / 32],
        }
    }
    fn prepare(&mut self, cols: usize, m: usize) {
        for a in 0..m {
            let x = &mut self.rows[a * cols..][..cols];
            rotate(x);
            for (j, v) in x.as_chunks::<32>().0.iter().enumerate() {
                let k = j * m + a;
                let scale = v.iter().fold(0f32, |p, x| p.max(x.abs())) / 127.;
                self.factors[k] = scale;
                let inv = if scale == 0. { 0. } else { scale.recip() };
                self.q[k] = v.map(|x| (x * inv).round_ties_even() as i8);
            }
        }
    }
    fn project<const REF: bool>(&mut self, rate: Rate, w: &[u8], cols: usize, m: usize) {
        match m {
            1 => self.project_rows::<1, REF>(rate, w, cols),
            4 => self.project_rows::<4, REF>(rate, w, cols),
            8 => self.project_rows::<8, REF>(rate, w, cols),
            _ => unreachable!(),
        }
    }
    fn project_rows<const M: usize, const REF: bool>(&mut self, rate: Rate, w: &[u8], cols: usize) {
        let rows = MATRIX / cols;
        for (i, group) in w.chunks_exact(cols / 128 * rate.tile()).enumerate() {
            let mut sum = [[0.; 4]; M];
            #[cfg(qsa_asm)]
            if !REF && std::arch::is_aarch64_feature_detected!("dotprod") {
                kernel::rows(rate, group, &self.q, &self.factors, &mut sum);
                for (a, v) in sum.iter().enumerate() {
                    self.rows[a * rows + i * 4..][..4].copy_from_slice(v);
                }
                continue;
            }
            for (j, tile) in group.chunks_exact(rate.tile()).enumerate() {
                let scales: [f32; 4] = std::array::from_fn(|r| {
                    f16::from_le_bytes([tile[2 * r], tile[2 * r + 1]]).to_f32()
                });
                for (b, block) in tile[8..].chunks_exact(rate.bytes()).enumerate() {
                    let mut dots = [[0; 4]; M];
                    let offset = (j * 4 + b) * M;
                    if REF {
                        kernel::reference(rate, block, &self.q[offset..][..M], &mut dots)
                    } else {
                        dot(rate, block, &self.q[offset..][..M], &mut dots)
                    }
                    for a in 0..M {
                        for (r, scale) in scales.iter().enumerate() {
                            sum[a][r] += (dots[a][r] as f32 * scale) * self.factors[offset + a];
                        }
                    }
                }
            }
            for (a, v) in sum.iter().enumerate() {
                self.rows[a * rows + i * 4..][..4].copy_from_slice(v);
            }
        }
    }
    fn expert(&mut self, rate: Rate, w: &[u8], m: usize) {
        let size = w.len() / 3;
        self.prepare(N_EMBD, m);
        self.project::<false>(rate, &w[..size], N_EMBD, m);
        let n = m * FF_EXP;
        self.gate[..n].copy_from_slice(&self.rows[..n]);
        self.project::<false>(rate, &w[size..2 * size], N_EMBD, m);
        for (u, g) in self.rows[..n].iter_mut().zip(&self.gate) {
            *u *= g / (1. + (-g).exp());
        }
        self.prepare(FF_EXP, m);
        self.project::<false>(rate, &w[2 * size..], FF_EXP, m);
    }
}

#[cfg(test)]
pub(crate) use store::expand;
#[cfg(test)]
mod tests;
