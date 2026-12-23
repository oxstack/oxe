//! Token sampling. Greedy (temperature <= 0) is exact argmax with lowest-id tie break, which
//! is what the llama.cpp comparison runs use. The stochastic path follows llama.cpp's default
//! chain order (top_k -> top_p -> min_p -> temperature -> dist) but is not bit-compatible with
//! llama.cpp's RNG.

use model::spec_tree::{leviathan_verify, Decision, Proposal};
use oxe_core::leviathan::{self, Distribution};

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub seed: u64,
    /// Sign-aware penalty applied once per distinct prompt or generated token.
    pub repetition_penalty: f32,
    /// OpenAI `presence_penalty` (-2..=2): subtracted once from the logit of every token already
    /// generated in this reply. 0 = off.
    pub presence_penalty: f32,
    /// OpenAI `frequency_penalty` (-2..=2): subtracted per occurrence in this reply. 0 = off.
    pub frequency_penalty: f32,
    /// OpenAI `logit_bias`: (token id, bias) added to the logit before sampling; sorted by id.
    pub logit_bias: Vec<(u32, f32)>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        // llama.cpp common_params_sampling defaults
        SamplingParams {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            seed: 0xFFFF_FFFF,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Vec::new(),
        }
    }
}

impl SamplingParams {
    pub(crate) fn has_fixed_seed(&self) -> bool {
        !matches!(self.seed, 0xFFFF_FFFF | u64::MAX)
    }

    /// Penalties or a logit bias change the logits the sampler sees. Without them the sampler reads
    /// the engine's row as it is (bit-identical output, the greedy fast path stays on).
    pub fn adjusts_logits(&self) -> bool {
        self.has_penalties() || !self.logit_bias.is_empty()
    }

    fn has_penalties(&self) -> bool {
        self.repetition_penalty != 1.0
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
    }
}

#[expect(clippy::chunks_exact_to_as_chunks)]
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    let mut chunks = logits.chunks_exact(8);
    let mut base = 0usize;
    for c in &mut chunks {
        let m0 = c[0].max(c[1]).max(c[2].max(c[3]));
        let m1 = c[4].max(c[5]).max(c[6].max(c[7]));
        if m0.max(m1) > bv {
            for (k, &v) in c.iter().enumerate() {
                if v > bv {
                    bv = v;
                    best = base + k;
                }
            }
        }
        base += 8;
    }
    for (k, &v) in chunks.remainder().iter().enumerate() {
        if v > bv {
            bv = v;
            best = base + k;
        }
    }
    best as u32
}

/// Greedy selection with sparse reserved IDs. Test membership only for
/// potential winners. Ties keep the first token. No legal score yields None.
pub fn argmax_excluding(logits: &[f32], reserved: &[u32]) -> Option<u32> {
    let mut score = f32::NEG_INFINITY;
    let mut best = None;
    for (i, &v) in logits.iter().enumerate() {
        if v > score {
            let id = u32::try_from(i).ok()?;
            if !reserved.contains(&id) {
                score = v;
                best = Some(id);
            }
        }
    }
    best
}

/// Softmax over all logits, top `n` (id, p) by probability (llama-server `get_token_probabilities`).
pub fn top_probs(logits: &[f32], n: usize) -> Vec<(u32, f32)> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f64;
    for &l in logits {
        if l.is_nan() {
            continue;
        }
        sum += ((l - max) as f64).exp();
    }
    let n = n.min(logits.len());
    // partial selection of the n largest
    let mut idx: Vec<u32> = (0..logits.len() as u32)
        .filter(|&i| !logits[i as usize].is_nan())
        .collect();
    if n < idx.len() && n > 0 {
        idx.select_nth_unstable_by(n - 1, |&a, &b| {
            logits[b as usize]
                .total_cmp(&logits[a as usize])
                .then(a.cmp(&b))
        });
        idx.truncate(n);
    }
    idx.sort_by(|&a, &b| {
        logits[b as usize]
            .total_cmp(&logits[a as usize])
            .then(a.cmp(&b))
    });
    idx.truncate(n);
    idx.into_iter()
        .map(|i| (i, (((logits[i as usize] - max) as f64).exp() / sum) as f32))
        .collect()
}

/// Probability of one token under the full softmax.
pub fn token_prob(logits: &[f32], tok: u32) -> f32 {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits
        .iter()
        .filter(|l| !l.is_nan())
        .map(|&l| ((l - max) as f64).exp())
        .sum();
    if logits[tok as usize].is_nan() {
        return 0.;
    }
    (((logits[tok as usize] - max) as f64).exp() / sum) as f32
}

/// Compare two `(token_id, logit)` pairs in canonical descending logit order with lowest-id tie break.
#[inline]
fn cand_is_better(a: (u32, f32), b: (u32, f32)) -> bool {
    match a.1.total_cmp(&b.1) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => a.0 < b.0,
    }
}

/// Min-heap sift-down where `heap[0]` is the WORST element of the current top-k set.
#[inline]
fn sift_down_worst(heap: &mut [(u32, f32)], mut i: usize) {
    let n = heap.len();
    loop {
        let l = 2 * i + 1;
        if l >= n {
            break;
        }
        let r = l + 1;
        let mut worst = i;
        if cand_is_better(heap[worst], heap[l]) {
            worst = l;
        }
        if r < n && cand_is_better(heap[worst], heap[r]) {
            worst = r;
        }
        if worst == i {
            break;
        }
        heap.swap(i, worst);
        i = worst;
    }
}

/// Order-preserving IEEE-754 `f32` bits -> `u32` key matching `f32::total_cmp`.
#[inline(always)]
fn f32_to_ord(bits: u32) -> u32 {
    bits ^ (((bits as i32) >> 31) as u32 | 0x8000_0000)
}

/// 2-pass 12-bit IEEE-754 histogram threshold filter + partial-select / min-heap top-k.
/// Avoids full-vocab `Vec<(u32, f32)>` allocation and `O(V)` partition for large `k > 512`.
fn select_top_k_histogram(logits: &[f32], k: usize, out: &mut Vec<(u32, f32)>) {
    const BITS: usize = 12;
    const SHIFT: usize = 32 - BITS;
    const BINS: usize = 1usize << BITS;
    let mut hist = vec![0u32; BINS + 1];
    for &x in logits {
        let bits = x.to_bits();
        let valid = (bits & 0x7FFF_FFFF) <= 0x7F80_0000;
        let ord = f32_to_ord(bits);
        let bin = if valid { (ord >> SHIFT) as usize } else { BINS };
        hist[bin] += 1;
    }
    let mut above = 0usize;
    let mut thr_bin = None;
    for b in (0..BINS).rev() {
        let c = hist[b] as usize;
        if c == 0 {
            continue;
        }
        if above + c >= k {
            thr_bin = Some(b);
            break;
        }
        above += c;
    }
    let Some(tb) = thr_bin else {
        for (i, &x) in logits.iter().enumerate() {
            if !x.is_nan() {
                out.push((i as u32, x));
            }
        }
        out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        return;
    };
    let thr_ord = (tb as u32) << SHIFT;
    let hi_ord = if tb + 1 < BINS {
        ((tb + 1) as u32) << SHIFT
    } else {
        0xFF80_0001
    };
    let need = k - above;
    if (hist[tb] as usize) <= need * 8 + 64 {
        out.reserve(k.saturating_sub(out.capacity()));
        for (i, &x) in logits.iter().enumerate() {
            let bits = x.to_bits();
            if (bits & 0x7FFF_FFFF) <= 0x7F80_0000 && f32_to_ord(bits) >= thr_ord {
                out.push((i as u32, x));
            }
        }
        if out.len() > k {
            out.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            out.truncate(k);
        }
        out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        return;
    }
    // Heavy threshold bin (e.g. flat ties): keep strictly-above + min-heap of `need` inside bin.
    let mut eq_heap: Vec<(u32, f32)> = Vec::with_capacity(need);
    let mut worst = (0u32, f32::NEG_INFINITY);
    for (i, &x) in logits.iter().enumerate() {
        let bits = x.to_bits();
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            continue;
        }
        let ord = f32_to_ord(bits);
        if ord >= hi_ord {
            out.push((i as u32, x));
        } else if ord >= thr_ord {
            let cand = (i as u32, x);
            if eq_heap.len() < need {
                eq_heap.push(cand);
                if eq_heap.len() == need {
                    for h in (0..need / 2).rev() {
                        sift_down_worst(&mut eq_heap, h);
                    }
                    worst = eq_heap[0];
                }
            } else if cand_is_better(cand, worst) {
                eq_heap[0] = cand;
                sift_down_worst(&mut eq_heap, 0);
                worst = eq_heap[0];
            }
        }
    }
    out.extend_from_slice(&eq_heap);
    out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn threshold_for_strict_scan(worst: f32) -> f32 {
    // Because ids increase left-to-right, exact ties can never beat `worst.0`.
    // The lone IEEE-754 case where `a.total_cmp(&b) == Greater` yet `a > b` is false is
    // `(+0.0, -0.0)`; lowering `-0.0` to its immediate predecessor `-f32::from_bits(1)` catches `+0.0`.
    if worst.to_bits() == 0x8000_0000 {
        -f32::from_bits(1)
    } else {
        worst
    }
}

/// 1-pass NEON `vmaxnmq_f32` 16-wide block-skip filter + exact min-heap top-k.
/// Measured ~6.4x faster than scalar min-heap and ~341x faster than full sort on Oryon (V=262,144, k=20).
#[cfg(target_arch = "aarch64")]
fn select_top_k_neon_16(logits: &[f32], k: usize, out: &mut Vec<(u32, f32)>) {
    use std::arch::aarch64::*;
    out.reserve(k.saturating_sub(out.capacity()));
    let n = logits.len();
    let mut pos = 0usize;
    while pos < n && out.len() < k {
        let v = logits[pos];
        if !v.is_nan() {
            out.push((pos as u32, v));
        }
        pos += 1;
    }
    if out.is_empty() || pos == n {
        out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        return;
    }
    for i in (0..out.len() / 2).rev() {
        sift_down_worst(out, i);
    }
    let mut worst = out[0];
    let mut thr = threshold_for_strict_scan(worst.1);
    while pos + 16 <= n {
        // SAFETY: `pos + 16 <= n` guarantees four contiguous in-bounds `float32x4_t` loads.
        let mx = unsafe {
            let ptr = logits.as_ptr().add(pos);
            let m0 = vmaxnmq_f32(vld1q_f32(ptr), vld1q_f32(ptr.add(4)));
            let m1 = vmaxnmq_f32(vld1q_f32(ptr.add(8)), vld1q_f32(ptr.add(12)));
            vmaxnmvq_f32(vmaxnmq_f32(m0, m1))
        };
        if mx > thr {
            for j in 0..16 {
                let v = logits[pos + j];
                if !v.is_nan() && v > thr {
                    let cand = ((pos + j) as u32, v);
                    if cand_is_better(cand, worst) {
                        out[0] = cand;
                        sift_down_worst(out, 0);
                        worst = out[0];
                        thr = threshold_for_strict_scan(worst.1);
                    }
                }
            }
        }
        pos += 16;
    }
    while pos < n {
        let v = logits[pos];
        if !v.is_nan() && v > thr {
            let cand = (pos as u32, v);
            if cand_is_better(cand, worst) {
                out[0] = cand;
                sift_down_worst(out, 0);
                worst = out[0];
                thr = threshold_for_strict_scan(worst.1);
            }
        }
        pos += 1;
    }
    out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
}

/// Select the top `k` `(token_id, logit)` pairs in descending logit order (lowest-id tie break)
/// WITHOUT running `exp()` over the full vocabulary.
///
/// - For small `k <= 512` (covers default `top_k = 40`, Qwen/Nano `top_k = 20`, etc.): uses a
///   1-pass NEON `vmaxnmq_f32` 16-wide block-skip filter + `k`-element min-heap on `aarch64`
///   (scalar min-heap fallback elsewhere), avoiding both full-vocab `exp()` and allocation.
/// - For larger `512 < k < logits.len()`: uses a 2-pass 12-bit IEEE-754 order-preserving
///   histogram threshold filter + partial-select / min-heap top-k (no 2 MiB full-vocab copy).
fn select_top_k_logits(logits: &[f32], k: usize, out: &mut Vec<(u32, f32)>) {
    out.clear();
    let n = logits.len();
    let k = k.min(n);
    if k == 0 {
        return;
    }
    if k == n {
        out.reserve(n.saturating_sub(out.capacity()));
        out.extend(
            logits
                .iter()
                .enumerate()
                .filter(|(_, l)| !l.is_nan())
                .map(|(i, &l)| (i as u32, l)),
        );
        out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        return;
    }
    if k <= 512 {
        #[cfg(target_arch = "aarch64")]
        {
            select_top_k_neon_16(logits, k, out);
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            out.reserve(k.saturating_sub(out.capacity()));
            let mut valid = logits.iter().enumerate().filter(|(_, l)| !l.is_nan());
            for (i, &l) in valid.by_ref().take(k) {
                out.push((i as u32, l));
            }
            if out.is_empty() {
                return;
            }
            for i in (0..out.len() / 2).rev() {
                sift_down_worst(out, i);
            }
            let mut worst = out[0];
            for (i, &v) in valid {
                if v < worst.1 {
                    continue;
                }
                let cand = (i as u32, v);
                if cand_is_better(cand, worst) {
                    out[0] = cand;
                    sift_down_worst(out, 0);
                    worst = out[0];
                }
            }
            out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            return;
        }
    }
    select_top_k_histogram(logits, k, out);
}

/// Apply `top_k -> top_p -> min_p` filtering into `cand` (output: `(token_id, _)` in descending
/// logit order) while skipping full-vocabulary `exp()` whenever possible:
/// - `top_k > 0 && top_k < V`: selects top-k logits FIRST and computes `exp()` ONLY over those `k`
///   tokens (renormalizing over `k` cancels the full-vocab partition function `Z` identically!).
/// - `top_k <= 0 && top_p >= 1.0 && min_p > 0.0`: filters in logit space (`l >= max + ln(min_p)`)
///   and skips full-vocab `exp()`.
/// - `top_k <= 0 && top_p >= 1.0 && min_p <= 0.0`: skips the `T = 1` softmax pass completely and
///   prunes only dead tail tokens (`(l - max) / T < -60`) that contribute `0.0` in `f64`.
/// - `top_k <= 0 && top_p < 1.0`: skips `exp()` on dead logits (`l < max - 45`) and collects only
///   the nucleus tail (`l >= max - 16`) unless the distribution is unusually flat.
#[expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "negated comparisons preserve the sampler’s behavior for unordered logits"
)]
fn build_filtered_candidates(logits: &[f32], p: &SamplingParams, cand: &mut Vec<(u32, f32)>) {
    cand.clear();
    if logits.is_empty() {
        return;
    }
    let n = logits.len();
    let k = if p.top_k <= 0 {
        n
    } else {
        (p.top_k as usize).min(n)
    };

    // Fast path 1: `top_k > 0 && top_k < V` — select top-k logits BEFORE any `exp()`!
    if k < n {
        select_top_k_logits(logits, k, cand);
        if cand.is_empty() {
            return;
        }
        if p.top_p < 1.0 || p.min_p > 0.0 {
            let max_k = cand
                .iter()
                .map(|&(_, l)| l)
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum_k = 0.0f64;
            for c in cand.iter_mut() {
                let w = ((c.1 - max_k) as f64).exp();
                sum_k += w;
                c.1 = w as f32;
            }
            let sum_k_f32 = sum_k as f32;
            for c in cand.iter_mut() {
                c.1 /= sum_k_f32;
            }
            if p.top_p < 1.0 {
                let mut acc = 0.0f32;
                let mut keep = cand.len();
                for (i, c) in cand.iter().enumerate() {
                    acc += c.1;
                    if acc >= p.top_p {
                        keep = i + 1;
                        break;
                    }
                }
                cand.truncate(keep.max(1));
            }
            if p.min_p > 0.0 {
                let thr = cand[0].1 * p.min_p;
                cand.retain(|c| c.1 >= thr);
            }
        }
        return;
    }

    // Fast path 2: no `top_k`, no `top_p`, `min_p > 0.0` — filter directly in logit space!
    if p.top_p >= 1.0 && p.min_p > 0.0 {
        if !(p.min_p <= 1.0) {
            // `min_p > 1.0` or NaN removes every candidate (total fallback to argmax).
            return;
        }
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max_l.is_finite() {
            let log_min_p = (p.min_p as f64).ln() as f32;
            // Small safety margin below `max_l + ln(min_p)` so boundary rounding is exact.
            let pre_floor = max_l + log_min_p - 1e-4;
            for (i, &l) in logits.iter().enumerate() {
                if l >= pre_floor {
                    cand.push((i as u32, l));
                }
            }
            cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let p0 = ((cand[0].1 - max_l) as f64).exp() as f32;
            let thr = p0 * p.min_p;
            cand.retain(|&(_, l)| (((l - max_l) as f64).exp() as f32) >= thr);
            return;
        }
    }

    // Fast path 3: no `top_k`, no `top_p`, no `min_p` — pure temperature sampling!
    if p.top_p >= 1.0 && p.min_p <= 0.0 {
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max_l.is_finite() && p.temperature.is_finite() && p.temperature > 0.0 {
            // Tokens with `(l - max_l) / T < -60` have weight < 9e-27 (zero impact in f64 vs 1.0).
            let span = (60.0f64 * p.temperature as f64).min(1e30) as f32;
            let floor = max_l - span;
            for (i, &l) in logits.iter().enumerate() {
                if l >= floor {
                    cand.push((i as u32, l));
                }
            }
            cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            return;
        }
    }

    // Fast path 4: `top_k` off, `top_p < 1.0` — skip `exp()` on dead logits (`l < max - 45`) and
    // avoid sorting the full 256K vocabulary when the top nucleus (`l >= max - 16`) reaches `top_p`.
    if p.top_p < 1.0 {
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max_l.is_finite() {
            let exp_floor = max_l - 45.0;
            let nuc_floor = max_l - 16.0;
            let mut sum_all = 0.0f64;
            for (i, &l) in logits.iter().enumerate() {
                if l >= exp_floor {
                    sum_all += ((l - max_l) as f64).exp();
                }
                if l >= nuc_floor {
                    cand.push((i as u32, l));
                }
            }
            if sum_all.is_finite() && sum_all > 0.0 && !cand.is_empty() {
                cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                let mut acc = 0.0f32;
                let mut keep = None;
                for (i, c) in cand.iter_mut().enumerate() {
                    let prob = (((c.1 - max_l) as f64).exp() / sum_all) as f32;
                    c.1 = prob;
                    acc += prob;
                    if keep.is_none() && acc >= p.top_p {
                        keep = Some(i + 1);
                    }
                }
                if let Some(k_keep) = keep {
                    cand.truncate(k_keep.max(1));
                    if p.min_p > 0.0 {
                        let thr = cand[0].1 * p.min_p;
                        cand.retain(|c| c.1 >= thr);
                    }
                    return;
                }
            }
            cand.clear();
        }
    }

    // Full fallback (degenerate NaN/inf rows or ultra-flat distributions across the full vocab).
    select_top_k_logits(logits, n, cand);
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits
        .iter()
        .filter(|l| !l.is_nan())
        .map(|&l| ((l - max) as f64).exp())
        .sum();
    for c in cand.iter_mut() {
        c.1 = (((c.1 - max) as f64).exp() / sum) as f32;
    }
    if cand.is_empty() {
        return;
    }
    let s: f32 = cand.iter().map(|c| c.1).sum();
    for c in cand.iter_mut() {
        c.1 /= s;
    }
    if p.top_p < 1.0 {
        let mut acc = 0.0;
        let mut keep = cand.len();
        for (i, c) in cand.iter().enumerate() {
            acc += c.1;
            if acc >= p.top_p {
                keep = i + 1;
                break;
            }
        }
        cand.truncate(keep.max(1));
    }
    if p.min_p > 0.0 {
        let thr = cand[0].1 * p.min_p;
        cand.retain(|c| c.1 >= thr);
    }
}

/// Compute the exact post-filter target probability distribution `(token_id, prob)` for
/// `top_k -> top_p -> min_p -> temperature`, avoiding full-vocab `exp()` on `top_k > 0` and
/// `min_p` fast paths.
pub fn sample_distribution(logits: &[f32], p: &SamplingParams) -> Vec<(u32, f64)> {
    if logits.is_empty() {
        return Vec::new();
    }
    if p.temperature <= 0.0 {
        return vec![(argmax(logits), 1.0)];
    }
    let mut cand = Vec::new();
    let mut weights = Vec::new();
    let total = filtered_weights(logits, p, &mut cand, &mut weights);
    cand.into_iter()
        .zip(weights)
        .map(|((id, _), w)| (id, w / total))
        .collect()
}

fn filtered_weights(
    logits: &[f32],
    p: &SamplingParams,
    cand: &mut Vec<(u32, f32)>,
    weights: &mut Vec<f64>,
) -> f64 {
    build_filtered_candidates(logits, p, cand);
    weights.clear();
    let m = cand
        .iter()
        .map(|&(id, _)| logits[id as usize] as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.;
    for &(id, _) in cand.iter() {
        let w = ((logits[id as usize] as f64 - m) / p.temperature as f64).exp();
        total += w;
        weights.push(w);
    }
    if total > 0. && total.is_finite() {
        return total;
    }
    // No usable mass (including all-NaN rows): argmax defaults to token zero.
    let token = cand.first().map_or_else(|| argmax(logits), |c| c.0);
    cand.clear();
    cand.push((token, 0.));
    weights.clear();
    weights.push(1.);
    1.
}

pub struct Sampler {
    pub p: SamplingParams,
    rng: u64,
    /// (reply occurrences, present in prompt). Only repetition uses prompt history.
    counts: std::collections::HashMap<u32, (u32, bool)>,
    adjusted: Vec<f32>,
    /// Reusable candidate scratch buffer to avoid per-token heap allocations in `sample_row`.
    cand_buf: Vec<(u32, f32)>,
    /// Reusable temperature-scaled weights buffer.
    weight_buf: Vec<f64>,
    dense_draft: Distribution,
    sibling_target: Distribution,
    sibling_residual: Vec<(usize, f64)>,
}

fn next_u64(rng: &mut u64) -> u64 {
    // splitmix64
    *rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(crate) fn next_f64(rng: &mut u64) -> f64 {
    (next_u64(rng) >> 11) as f64 / (1u64 << 53) as f64
}

impl Sampler {
    #[cfg(all(
        feature = "flash",
        any(target_os = "linux", target_os = "macos"),
        any(target_arch = "aarch64", feature = "fitq-testkit")
    ))]
    pub(crate) fn fitq_draws(&mut self) -> [f64; 3] {
        std::array::from_fn(|_| next_f64(&mut self.rng))
    }

    pub fn new(p: SamplingParams) -> Sampler {
        let seed = if !p.has_fixed_seed() {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(1)
        } else {
            p.seed
        };
        Sampler {
            p,
            rng: seed ^ 0x9E37_79B9_7F4A_7C15,
            counts: Default::default(),
            adjusted: Vec::new(),
            cand_buf: Vec::new(),
            weight_buf: Vec::new(),
            dense_draft: Distribution::default(),
            sibling_target: Distribution::default(),
            sibling_residual: Vec::new(),
        }
    }

    pub(crate) fn with_prompt(p: SamplingParams, prompt: &[u32]) -> Self {
        let mut sampler = Self::new(p);
        if sampler.p.repetition_penalty != 1.0 {
            for &id in prompt {
                sampler.counts.insert(id, (0, true));
            }
        }
        sampler
    }

    /// Record a generated token (the penalties count them). Cheap no-op without penalties.
    pub fn accept(&mut self, t: u32) {
        if self.p.has_penalties() {
            self.counts.entry(t).or_default().0 += 1;
        }
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        self.verify(logits, Proposal::None).token
    }

    /// Draw from the same normalized law later passed to verification.
    #[cfg(all(feature = "flash", test))]
    pub(crate) fn sample_sparse(&mut self, q: &[(u32, f64)]) -> u32 {
        let mut u = next_f64(&mut self.rng);
        for &(id, mass) in q {
            u -= mass;
            if u < 0. {
                return id;
            }
        }
        q.last().unwrap().0
    }

    #[cfg(feature = "flash")]
    pub(crate) fn draw_draft(&mut self, law: &Distribution) -> u32 {
        law.sample(&mut || next_u64(&mut self.rng)) as u32
    }

    pub(crate) fn tree_draw(&mut self, logits: &[f32], proposal: Option<u32>) -> u32 {
        let draft = proposal.map_or(Proposal::None, |token| Proposal::Point { token });
        let token = self.verify(logits, draft).token;
        self.accept(token);
        token
    }

    /// Verify ordered siblings drawn from their conditional draft laws.
    /// Use the same penalties and filter order as serial sampling. The
    /// caller records the token only when it advances the verified path.
    pub fn verify_siblings(
        &mut self,
        logits: &[f32],
        siblings: &[leviathan::Proposal<'_>],
    ) -> Option<leviathan::Decision> {
        if self.p.adjusts_logits() {
            self.adjust(logits);
        }
        let row = if self.p.adjusts_logits() {
            &self.adjusted
        } else {
            logits
        };
        if self.p.temperature <= 0. {
            self.sibling_target
                .set_weights([(argmax(row) as usize, 1.)])?;
        } else {
            filtered_weights(row, &self.p, &mut self.cand_buf, &mut self.weight_buf);
            self.sibling_target.set_weights(
                self.cand_buf
                    .iter()
                    .zip(&self.weight_buf)
                    .map(|(&(id, _), &w)| (id as usize, w)),
            )?;
        }
        leviathan::verify(
            &self.sibling_target,
            siblings,
            &mut self.sibling_residual,
            &mut || next_u64(&mut self.rng),
        )
    }

    /// Counts advance again, one at a time, when the verified queue drains.
    pub(crate) fn undo_tree_counts(&mut self, tokens: &[u32]) {
        if self.p.has_penalties() {
            for t in tokens {
                let (n, prompt) = self.counts.get_mut(t).expect("tree draw recorded");
                *n -= 1;
                if *n == 0 && !*prompt {
                    self.counts.remove(t);
                }
            }
        }
    }

    /// Engine::decode_spec_probs supplies normalized f32 laws, never argmax scores.
    pub(crate) fn verify_dense(
        &mut self,
        logits: &[f32],
        token: u32,
        q: &[f32],
    ) -> Option<leviathan::Decision> {
        let mut draft = std::mem::take(&mut self.dense_draft);
        let decision = draft
            .set_weights(q.iter().copied().map(f64::from).enumerate())
            .and_then(|()| {
                self.verify_siblings(
                    logits,
                    &[leviathan::Proposal {
                        token: token as usize,
                        draft: &draft,
                    }],
                )
            });
        self.dense_draft = draft;
        decision
    }

    /// Draw without advancing penalty history. Call accept only on consumption.
    pub fn verify(&mut self, logits: &[f32], draft: Proposal<'_>) -> Decision {
        if !self.p.adjusts_logits() {
            return self.sample_row(logits, draft);
        }
        self.adjust(logits);
        let row = std::mem::take(&mut self.adjusted);
        let t = self.sample_row(&row, draft);
        self.adjusted = row;
        t
    }

    pub(crate) fn adjust(&mut self, logits: &[f32]) {
        let row = &mut self.adjusted;
        row.clear();
        row.extend_from_slice(logits);
        for (&t, &(n, _)) in &self.counts {
            if let Some(l) = row.get_mut(t as usize) {
                if self.p.repetition_penalty != 1.0 {
                    if *l > 0.0 {
                        *l /= self.p.repetition_penalty;
                    } else {
                        *l *= self.p.repetition_penalty;
                    }
                }
                if n > 0 {
                    *l -= self.p.presence_penalty + self.p.frequency_penalty * n as f32;
                }
            }
        }
        for &(t, b) in &self.p.logit_bias {
            if let Some(l) = row.get_mut(t as usize) {
                *l += b;
            }
        }
    }

    /// The row the last [`Sampler::sample`] chose from: the adjusted copy when penalties or a bias
    /// apply, else `logits` itself. Log-probabilities are reported from this row (the distribution
    /// the token was actually drawn from).
    pub fn effective_row<'a>(&'a self, logits: &'a [f32]) -> &'a [f32] {
        if self.p.adjusts_logits() && self.adjusted.len() == logits.len() {
            &self.adjusted
        } else {
            logits
        }
    }

    fn sample_row(&mut self, logits: &[f32], draft: Proposal<'_>) -> Decision {
        if self.p.temperature <= 0.0 {
            let token = argmax(logits);
            return Decision {
                token,
                accepted: match draft {
                    Proposal::None => false,
                    Proposal::Point { token: d }
                    | Proposal::Dense { token: d, .. }
                    | Proposal::Sparse { token: d, .. } => d == token,
                },
            };
        }
        filtered_weights(logits, &self.p, &mut self.cand_buf, &mut self.weight_buf);
        let target = self
            .cand_buf
            .iter()
            .zip(&self.weight_buf)
            .map(|(&(id, _), &weight)| (id, weight));
        leviathan_verify(target, draft, || next_f64(&mut self.rng))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn siblings_preserve_filtered_target_with_conditional_drafts() {
        let p = SamplingParams {
            temperature: 0.7,
            top_k: 0,
            top_p: 0.96,
            min_p: 0.3,
            seed: 712,
            ..Default::default()
        };
        let logits = [0., -0.35, -0.7, -1.5, -3.];
        let raw = [1., (-0.5f64).exp(), (-1.0f64).exp(), 0., 0.];
        let total: f64 = raw.iter().sum();
        let expected = raw.map(|p| p / total);
        let serial = sample_distribution(&logits, &p);
        assert_eq!(serial.len(), 3);
        for (token, mass) in serial {
            assert!((mass - expected[token as usize]).abs() < 1e-7);
        }

        let weights = [1., 2., 1., 7., 3.];
        let mut first = Distribution::default();
        first.set_weights(weights.into_iter().enumerate()).unwrap();
        let second: [Distribution; 5] = std::array::from_fn(|excluded| {
            let mut law = Distribution::default();
            law.set_weights(
                weights
                    .into_iter()
                    .enumerate()
                    .filter(|&(i, _)| i != excluded),
            )
            .unwrap();
            law
        });
        let mut sampler = Sampler::new(p);
        let mut rng = 1832;
        let mut totals = [0; 5];
        let mut outcomes = [0; 3];
        const TRIALS: usize = 100_000;
        for _ in 0..TRIALS {
            let a = first.sample(&mut || next_u64(&mut rng));
            let b = second[a].sample(&mut || next_u64(&mut rng));
            assert_ne!(a, b);
            let siblings = [
                leviathan::Proposal {
                    token: a,
                    draft: &first,
                },
                leviathan::Proposal {
                    token: b,
                    draft: &second[a],
                },
            ];
            let decision = sampler.verify_siblings(&logits, &siblings).unwrap();
            if let Some(edge) = decision.accepted_edge {
                assert_eq!(decision.token, siblings[edge].token);
            }
            totals[decision.token] += 1;
            outcomes[decision.accepted_edge.unwrap_or(2)] += 1;
        }
        for (i, n) in totals.into_iter().enumerate() {
            assert!((n as f64 / TRIALS as f64 - expected[i]).abs() < 0.007);
        }
        assert_eq!(&totals[3..], &[0, 0]);
        assert!(outcomes.iter().all(|&n| n > 1000), "{outcomes:?}");
    }

    #[test]
    fn sibling_verifier_handles_degenerate_targets_and_disjoint_residuals() {
        let point = |token| {
            let mut law = Distribution::default();
            law.set_weights([(token, 1.)]).unwrap();
            law
        };
        let a = point(0);
        let b = point(1);
        let siblings = [
            leviathan::Proposal {
                token: 0,
                draft: &a,
            },
            leviathan::Proposal {
                token: 1,
                draft: &b,
            },
        ];
        let mut sampler = Sampler::new(SamplingParams {
            temperature: 0.5,
            top_p: 0.99,
            min_p: 0.1,
            seed: 12,
            ..Default::default()
        });
        let masked = f32::NEG_INFINITY;
        let decision = sampler
            .verify_siblings(&[masked, 0., masked], &siblings)
            .unwrap();
        assert_eq!(decision.accepted_edge, Some(1));
        assert_eq!(decision.token, 1);
        assert_eq!(sampler.sibling_residual.capacity(), 0);
        let mut correction = [0; 2];
        for _ in 0..1000 {
            let decision = sampler
                .verify_siblings(&[masked, masked, 0., 0.], &siblings)
                .unwrap();
            assert_eq!(decision.accepted_edge, None);
            correction[decision.token - 2] += 1;
        }
        assert!(correction.iter().all(|&n| (440..560).contains(&n)));
    }

    #[test]
    fn repetition_sign_order_history_and_http_validation() {
        use serde_json::json;
        for chat in [false, true] {
            let parse = |v| crate::api::gen_params(&json!({"repetition_penalty":v}), chat);
            for bad in [json!(0), json!(-1), json!(1e-60), json!(1e60), json!("2")] {
                assert!(parse(bad).is_err());
            }
            assert_eq!(parse(json!(2)).unwrap().sampling.repetition_penalty, 2.);
            assert_eq!(
                crate::api::gen_params(&json!({}), chat)
                    .unwrap()
                    .sampling
                    .repetition_penalty,
                1.
            );
        }
        let request = json!({"model":"test","messages":[{"role":"user","content":"hi"}],"max_tokens":5,"repetition_penalty":1.25});
        assert_eq!(
            crate::anthropic::translate(&request, false).unwrap()["repetition_penalty"],
            1.25
        );
        let mut s = Sampler::with_prompt(
            SamplingParams {
                repetition_penalty: 2.,
                presence_penalty: 0.5,
                frequency_penalty: 0.25,
                logit_bias: vec![(0, 1.)],
                ..Default::default()
            },
            &[1, 1],
        );
        let row = [4., -2., 1.];
        s.accept(0);
        s.accept(0);
        s.accept(1);
        s.undo_tree_counts(&[1]);
        s.adjust(&row);
        assert_eq!(s.effective_row(&row), [2., -4., 1.]);
        for temperature in [0., -1.] {
            let mut greedy = Sampler::with_prompt(
                SamplingParams {
                    temperature,
                    seed: 42,
                    ..Default::default()
                },
                &[1],
            );
            let state = greedy.rng;
            greedy.accept(1);
            assert_eq!(greedy.sample(&[0., 2., 2.]), 1);
            assert_eq!(greedy.rng, state);
            assert!(greedy.adjusted.is_empty() && greedy.counts.is_empty());
        }
    }

    #[test]
    fn point_verification_matches_seeded_filtered_target() {
        for (row, k, top_p, min_p, penalty) in [
            ([0., 0., 0., 0.], 4, 1., 0., 1.),
            ([5., 1., 0., -1.], 4, 1., 0., 1.),
            ([1., 0.9, 0.8, -3.], 3, 0.75, 0.1, 1.),
            ([2., 1., 0., -1.], 4, 1., 0.2, 2.),
            ([1., 2., 3., 4.], 1, 1., 0., 1.),
        ] {
            let params = SamplingParams {
                temperature: 0.6,
                seed: 914,
                top_k: k,
                top_p,
                min_p,
                repetition_penalty: penalty,
                ..Default::default()
            };
            let mut plain = Sampler::new(params.clone());
            let mut spec = Sampler::new(params.clone());
            plain.accept(0);
            spec.accept(0);
            let mut adjusted = row;
            adjusted[0] /= penalty;
            let expected = crate::generate::target_distribution(&adjusted, &params);
            let mut hist = [0_u32; 4];
            for i in 0..50_000 {
                let token = i % 4;
                let d = spec.verify(&row, Proposal::Point { token });
                assert_eq!(d.token, plain.sample(&row));
                assert_eq!(d.accepted, d.token == token);
                hist[d.token as usize] += 1;
            }
            let mut tv = 0.;
            for (id, p) in expected {
                let count = std::mem::take(&mut hist[id as usize]);
                tv += (f64::from(count) / 50_000. - p).abs() / 2.;
            }
            assert_eq!(hist, [0; 4]);
            assert!(tv < 0.011, "TV={tv}");
        }
    }

    #[test]
    fn fixed_seed_excludes_both_random_sentinels() {
        for seed in [0, 42, u64::from(u32::MAX) + 1, u64::MAX - 1] {
            assert!(SamplingParams {
                seed,
                ..Default::default()
            }
            .has_fixed_seed());
        }
        assert!(!SamplingParams::default().has_fixed_seed());
        assert!(!SamplingParams {
            seed: u64::MAX,
            ..Default::default()
        }
        .has_fixed_seed());
    }

    #[test]
    fn seed_minus_one_is_random() {
        let p = crate::api::gen_params(&serde_json::json!({"prompt":"x","seed":-1}), false)
            .unwrap()
            .sampling;
        let a = Sampler::new(p.clone());
        std::thread::sleep(std::time::Duration::from_millis(2));
        let b = Sampler::new(p);
        assert_ne!(a.rng, b.rng);
    }
    #[test]
    fn greedy_and_probs() {
        let l = [0.0, 3.0, 1.0, 3.0];
        assert_eq!(argmax(&l), 1);
        let p = top_probs(&l, 2);
        assert_eq!(p[0].0, 1);
        assert_eq!(p[1].0, 3);
        assert!((p[0].1 - p[1].1).abs() < 1e-6);
        let mut s = Sampler::new(SamplingParams {
            temperature: 0.0,
            ..Default::default()
        });
        assert_eq!(s.sample(&l), 1);
        let mut s = Sampler::new(SamplingParams {
            seed: 7,
            ..Default::default()
        });
        let t = s.sample(&l);
        assert!(t == 1 || t == 3 || t == 2);
    }

    /// REVIEW-v0.1.1 B2: min_p > 1 removed every candidate and `cand.last().unwrap()` panicked
    /// (abort in release). The sampler is total now: an empty list gives the argmax.
    #[test]
    fn min_p_above_one_falls_back_to_argmax() {
        let mut s = Sampler::new(SamplingParams {
            temperature: 1.0,
            min_p: 2.0,
            seed: 1,
            ..Default::default()
        });
        assert_eq!(s.sample(&[0.0, 1.0]), 1);
        let mut s = Sampler::new(SamplingParams {
            temperature: 1.0,
            min_p: f32::INFINITY,
            top_k: 0,
            top_p: 1.0,
            seed: 1,
            ..Default::default()
        });
        assert_eq!(s.sample(&[0.5, 2.0, 1.0]), 1);
    }

    #[test]
    fn nan_rows_and_subnormal_temperature() {
        for (top_k, top_p, min_p) in [
            (1, 1., 0.),
            (4, 1., 0.),
            (0, 0.9, 0.),
            (0, 1., 0.1),
            (0, 1., 0.),
            (513, 1., 0.),
        ] {
            let p = SamplingParams {
                temperature: f32::from_bits(1),
                top_k,
                top_p,
                min_p,
                ..Default::default()
            };
            let mut row = vec![f32::NAN; 520];
            assert_eq!(sample_distribution(&row, &p), vec![(0, 1.)]);
            row[519] = 3.;
            row[2] = 1.;
            let mut s = Sampler::new(p.clone());
            assert_eq!(s.sample(&row), 519);
            assert_eq!(s.verify(&row, Proposal::Point { token: 0 }).token, 519);
            assert_eq!(
                s.verify(
                    &row,
                    Proposal::Sparse {
                        token: 0,
                        probs: &[(0, 1.)]
                    }
                )
                .token,
                519
            );
            row[3] = 3.;
            if top_k != 1 {
                assert_eq!(
                    sample_distribution(&row, &p)
                        .into_iter()
                        .filter(|&(_, w)| w > 0.)
                        .collect::<Vec<_>>(),
                    vec![(3, 0.5), (519, 0.5)]
                );
            }
        }
    }

    /// NaN logits or a vanishing temperature (REVIEW N7) never panic and pick a candidate.
    #[test]
    fn degenerate_inputs_do_not_panic() {
        let mut s = Sampler::new(SamplingParams {
            temperature: 1e-38,
            seed: 3,
            ..Default::default()
        });
        assert_eq!(s.sample(&[0.0, 5.0, 1.0]), 1);
        let mut s = Sampler::new(SamplingParams {
            temperature: 1.0,
            seed: 3,
            ..Default::default()
        });
        let t = s.sample(&[f32::NAN, f32::NAN, f32::NAN]);
        assert!(t < 3);
    }

    /// OpenAI penalties and logit_bias: absent = the row is read as it is (identical picks for a
    /// fixed seed); a bias steers greedy; penalties count this reply's tokens.
    #[test]
    fn penalties_and_logit_bias() {
        let l = [0.0f32, 3.0, 2.9, 1.0];
        let base = SamplingParams {
            seed: 11,
            ..Default::default()
        };
        assert!(!base.adjusts_logits());
        let (mut a, mut b) = (Sampler::new(base.clone()), Sampler::new(base.clone()));
        for _ in 0..50 {
            let t = a.sample(&l);
            b.accept(t);
            assert_eq!(t, b.sample(&l), "no adjustment: same draws");
        }
        let g = SamplingParams {
            temperature: 0.0,
            logit_bias: vec![(3, 5.0)],
            ..Default::default()
        };
        assert_eq!(
            Sampler::new(g).sample(&l),
            3,
            "bias +5 makes token 3 the argmax"
        );
        let g = SamplingParams {
            temperature: 0.0,
            logit_bias: vec![(1, -100.0)],
            ..Default::default()
        };
        assert_eq!(Sampler::new(g).sample(&l), 2);
        let g = SamplingParams {
            temperature: 0.0,
            presence_penalty: 0.5,
            ..Default::default()
        };
        let mut s = Sampler::new(g);
        assert_eq!(s.sample(&l), 1);
        s.accept(1);
        assert_eq!(s.sample(&l), 2, "1 was generated: 3.0 - 0.5 < 2.9");
        let g = SamplingParams {
            temperature: 0.0,
            frequency_penalty: 0.06,
            ..Default::default()
        };
        let mut s = Sampler::new(g);
        s.accept(1);
        assert_eq!(s.sample(&l), 1, "one occurrence: 3.0 - 0.06 > 2.9");
        s.accept(1);
        assert_eq!(s.sample(&l), 2, "two: 3.0 - 0.12 < 2.9");
    }

    /// Codex HOLD (1): the reported distribution is the one the token was drawn from.
    #[test]
    fn effective_row_is_the_adjusted_row() {
        let l = [0.0f32, 2.0];
        let mut s = Sampler::new(SamplingParams {
            temperature: 0.0,
            logit_bias: vec![(0, 10.0)],
            ..Default::default()
        });
        assert_eq!(s.sample(&l), 0);
        let p = token_prob(s.effective_row(&l), 0);
        assert!((p - 0.99966).abs() < 1e-4, "{p}");
        assert_eq!(top_probs(s.effective_row(&l), 1)[0].0, 0);
        let mut s = Sampler::new(SamplingParams {
            temperature: 0.0,
            ..Default::default()
        });
        s.sample(&l);
        assert!(
            std::ptr::eq(s.effective_row(&l).as_ptr(), l.as_ptr()),
            "no adjustment: the engine row itself"
        );
    }

    /// Reference implementation matching the original full-vocab `top_probs` + renormalize +
    /// `top_p` -> `min_p` -> `temperature` sampler for exact numerical / seeded equivalence tests.
    fn ref_sample_row(logits: &[f32], p: &SamplingParams, rng: &mut u64) -> u32 {
        if p.temperature <= 0.0 {
            return argmax(logits);
        }
        let k = if p.top_k <= 0 {
            logits.len()
        } else {
            (p.top_k as usize).min(logits.len())
        };
        let mut cand = top_probs(logits, k);
        if cand.is_empty() {
            return argmax(logits);
        }
        let s: f32 = cand.iter().map(|c| c.1).sum();
        for c in cand.iter_mut() {
            c.1 /= s;
        }
        if p.top_p < 1.0 {
            let mut acc = 0.0;
            let mut keep = cand.len();
            for (i, c) in cand.iter().enumerate() {
                acc += c.1;
                if acc >= p.top_p {
                    keep = i + 1;
                    break;
                }
            }
            cand.truncate(keep.max(1));
        }
        if p.min_p > 0.0 {
            let thr = cand[0].1 * p.min_p;
            cand.retain(|c| c.1 >= thr);
        }
        if cand.is_empty() {
            return argmax(logits);
        }
        let lg: Vec<f64> = cand.iter().map(|c| logits[c.0 as usize] as f64).collect();
        let m = lg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = lg
            .iter()
            .map(|l| ((l - m) / f64::from(p.temperature)).exp())
            .collect();
        let tot: f64 = w.iter().sum();
        if !(tot.is_finite() && tot > 0.0) {
            return cand[0].0;
        }
        *rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = (z >> 11) as f64 / (1u64 << 53) as f64;
        let mut r = u * tot;
        for (i, x) in w.iter().enumerate() {
            r -= x;
            if r <= 0.0 {
                return cand[i].0;
            }
        }
        cand[cand.len() - 1].0
    }

    fn synth_logits(vocab: usize, seed: u64) -> Vec<f32> {
        let mut s = seed ^ 0xA5A5_5A5A_1234_5678;
        let mut out = Vec::with_capacity(vocab);
        for i in 0..vocab {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            // Realistic LLM logit spectrum: bulk around [-8, 0] with ~32 sharp spikes in [4, 15].
            let mut l = -8.0 + u * 8.0;
            if i % 131 == 7 {
                l = 4.0 + u * 11.0;
            }
            if i == 17 || i == 999 {
                l = 12.25; // explicit exact tie to verify lowest-id tie break
            }
            out.push(l);
        }
        out
    }

    #[test]
    fn fast_paths_match_reference_exact_across_all_modes() {
        let logits = synth_logits(4096, 42);
        let configs = [
            // Greedy
            SamplingParams {
                temperature: 0.0,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.05,
                seed: 101,
                ..Default::default()
            },
            // Default llama.cpp chain (top_k=40 -> top_p=0.95 -> min_p=0.05 -> T=0.8)
            SamplingParams {
                temperature: 0.8,
                top_k: 40,
                top_p: 0.95,
                min_p: 0.05,
                seed: 102,
                ..Default::default()
            },
            // top_k = 1
            SamplingParams {
                temperature: 0.9,
                top_k: 1,
                top_p: 1.0,
                min_p: 0.0,
                seed: 103,
                ..Default::default()
            },
            // top_k = 20 only (skips T=1 exp completely)
            SamplingParams {
                temperature: 1.2,
                top_k: 20,
                top_p: 1.0,
                min_p: 0.0,
                seed: 104,
                ..Default::default()
            },
            // Large top_k = 600 (> 512 partial-select path)
            SamplingParams {
                temperature: 0.7,
                top_k: 600,
                top_p: 0.9,
                min_p: 0.02,
                seed: 105,
                ..Default::default()
            },
            // min_p only (top_k=0, top_p=1.0)
            SamplingParams {
                temperature: 0.85,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.05,
                seed: 106,
                ..Default::default()
            },
            // top_p only (top_k=0, min_p=0.0)
            SamplingParams {
                temperature: 0.75,
                top_k: 0,
                top_p: 0.92,
                min_p: 0.0,
                seed: 107,
                ..Default::default()
            },
            // top_p + min_p without top_k
            SamplingParams {
                temperature: 0.9,
                top_k: 0,
                top_p: 0.95,
                min_p: 0.03,
                seed: 108,
                ..Default::default()
            },
            // Pure temperature (top_k=0, top_p=1.0, min_p=0.0)
            SamplingParams {
                temperature: 0.6,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                seed: 109,
                ..Default::default()
            },
        ];

        for (ci, cfg) in configs.iter().enumerate() {
            let mut fast_sampler = Sampler::new(cfg.clone());
            let mut ref_rng = cfg.seed ^ 0x9E37_79B9_7F4A_7C15;
            for step in 0..32 {
                let got = fast_sampler.sample(&logits);
                let exp = ref_sample_row(&logits, cfg, &mut ref_rng);
                assert_eq!(
                    got, exp,
                    "seeded sample mismatch for config #{ci} ({cfg:?}) at step {step}"
                );
            }

            // Distribution parity against `generate::target_distribution` (Leviathan T>0 path).
            let fast_dist = sample_distribution(&logits, cfg);
            let ref_dist = crate::generate::target_distribution(&logits, cfg);
            assert_eq!(
                fast_dist.len(),
                ref_dist.len(),
                "distribution support len mismatch for config #{ci}"
            );
            for (i, (&(fi, fp), &(ri, rp))) in fast_dist.iter().zip(ref_dist.iter()).enumerate() {
                assert_eq!(fi, ri, "token id mismatch at rank {i} for config #{ci}");
                assert!(
                    (fp - rp).abs() < 1e-6,
                    "prob mismatch at rank {i} for config #{ci}: fast={fp} ref={rp}"
                );
            }
        }
    }

    #[test]
    fn leviathan_sampled_spec_equivalence_with_fast_distribution() {
        let logits = synth_logits(2048, 777);
        let params = SamplingParams {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.05,
            seed: 99,
            ..Default::default()
        };
        let fast_p = sample_distribution(&logits, &params);
        let ref_p = crate::generate::target_distribution(&logits, &params);

        // Synthetic draft distribution over the same vocab.
        let mut q = vec![0.0f64; logits.len()];
        let mut q_sum = 0.0f64;
        for &(id, p) in &fast_p {
            let v = (p * 0.85) + 0.002;
            q[id as usize] = v;
            q_sum += v;
        }
        for v in &mut q {
            *v /= q_sum;
        }

        // Exact seeded parity for Leviathan acceptance / residual resampling.
        let mut rng_fast = 0x1234_5678_9ABC_DEF0u64;
        let mut rng_ref = rng_fast;
        for &(draft_tok, _) in fast_p.iter().take(16) {
            let draft = Proposal::Dense {
                token: draft_tok,
                probs: &q,
            };
            let a = leviathan_verify(fast_p.iter().copied(), draft, || next_f64(&mut rng_fast));
            let b = leviathan_verify(ref_p.iter().copied(), draft, || next_f64(&mut rng_ref));
            assert_eq!(a, b, "Leviathan decision diverged on draft_tok={draft_tok}");
            assert_eq!(rng_fast, rng_ref);
        }
    }

    #[test]
    #[ignore = "Oryon 262K vocab sampling microbenchmark"]
    fn bench_262k_topk_candidates() {
        use std::hint::black_box;
        use std::time::Instant;

        fn hist_12bit(logits: &[f32], k: usize, out: &mut Vec<(u32, f32)>) {
            out.clear();
            select_top_k_histogram(logits, k.min(logits.len()), out);
        }

        fn full_sort(logits: &[f32], k: usize, out: &mut Vec<(u32, f32)>) {
            out.clear();
            out.extend(
                logits
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| !l.is_nan())
                    .map(|(i, &l)| (i as u32, l)),
            );
            out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            out.truncate(k);
        }

        let v = 262_144usize;
        let spike_logits = synth_logits(v, 42);
        let mut s = 12345u64;
        let flat_gauss: Vec<f32> = (0..v)
            .map(|_| {
                let mut sum = 0.0f32;
                for _ in 0..6 {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    sum += ((s >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
                }
                sum * 4.0
            })
            .collect();
        for (dist_name, logits) in [("spikes", &spike_logits), ("gauss", &flat_gauss)] {
            for k in [20usize, 40, 600] {
                let iters = 200;
                let mut buf = Vec::with_capacity(v);
                let mut ref_out = Vec::new();
                full_sort(logits, k, &mut ref_out);
                type TopKFn = dyn FnMut(&[f32], usize, &mut Vec<(u32, f32)>);
                let mut bench = |name: &str, f: &mut TopKFn| {
                    f(logits, k, &mut buf);
                    assert_eq!(buf.len(), ref_out.len(), "{name}");
                    for (a, b) in buf.iter().zip(&ref_out) {
                        assert_eq!((a.0, a.1.to_bits()), (b.0, b.1.to_bits()), "{name}");
                    }
                    let mut times = Vec::with_capacity(7);
                    for _ in 0..7 {
                        let t0 = Instant::now();
                        for _ in 0..iters {
                            f(black_box(logits), k, &mut buf);
                            black_box(&buf);
                        }
                        times.push(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
                    }
                    times.sort_by(f64::total_cmp);
                    eprintln!("{dist_name:6} k={k:3} {name:12}: {:8.2} us/row", times[3]);
                };
                bench("full_sort", &mut full_sort);
                bench("select_top_k", &mut select_top_k_logits);
                bench("hist_12bit", &mut hist_12bit);
                #[cfg(target_arch = "aarch64")]
                if k <= 512 {
                    bench("neon_16", &mut select_top_k_neon_16);
                }
            }
        }
        // End-to-end sample() timing for top_k=20, top_p=0.95, temp=0.7, min_p=0.
        let p = SamplingParams {
            temperature: 0.7,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            seed: 7,
            ..Default::default()
        };
        let mut samp = Sampler::new(p);
        let t0 = Instant::now();
        for _ in 0..500 {
            black_box(samp.sample(black_box(&spike_logits)));
        }
        eprintln!(
            "e2e sample() spikes k=20 top_p=0.95 T=0.7: {:.2} us/row",
            t0.elapsed().as_secs_f64() * 1e6 / 500.0
        );
    }

    #[test]
    fn select_top_k_exact_edges_and_262k_parity() {
        let mut ref_buf = Vec::new();
        let mut got_buf = Vec::new();
        let ref_fn = |logits: &[f32], k: usize, out: &mut Vec<(u32, f32)>| {
            out.clear();
            out.extend(
                logits
                    .iter()
                    .enumerate()
                    .filter(|(_, l)| !l.is_nan())
                    .map(|(i, &l)| (i as u32, l)),
            );
            out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            out.truncate(k);
        };
        // Mix of -inf, +inf, -0.0, +0.0, subnormals, NaN, exact ties.
        let mut edge = vec![f32::NAN; 128];
        edge[3] = -0.0;
        edge[17] = -0.0;
        edge[35] = 0.0;
        edge[64] = -f32::INFINITY;
        edge[65] = f32::INFINITY;
        edge[66] = f32::from_bits(1);
        edge[67] = -f32::from_bits(1);
        edge[80] = 2.0;
        edge[99] = 2.0;
        for k in [1, 2, 3, 5, 8, 20, 64, 128] {
            ref_fn(&edge, k, &mut ref_buf);
            select_top_k_logits(&edge, k, &mut got_buf);
            assert_eq!(got_buf.len(), ref_buf.len(), "edge k={k}");
            for (a, b) in got_buf.iter().zip(&ref_buf) {
                assert_eq!((a.0, a.1.to_bits()), (b.0, b.1.to_bits()), "edge k={k}");
            }
            got_buf.clear();
            select_top_k_histogram(&edge, k, &mut got_buf);
            assert_eq!(got_buf.len(), ref_buf.len(), "hist edge k={k}");
            for (a, b) in got_buf.iter().zip(&ref_buf) {
                assert_eq!(
                    (a.0, a.1.to_bits()),
                    (b.0, b.1.to_bits()),
                    "hist edge k={k}"
                );
            }
            got_buf.clear();
        }
        // Full 262K parity including exact flat-tie heavy bin for histogram path.
        let mut flat = vec![1.5f32; 262_144];
        flat[10] = 1.5;
        flat[100_000] = 9.0;
        flat[200_000] = 9.0;
        for k in [20, 40, 600] {
            ref_fn(&flat, k, &mut ref_buf);
            select_top_k_logits(&flat, k, &mut got_buf);
            assert_eq!(got_buf.len(), ref_buf.len(), "flat k={k}");
            for (a, b) in got_buf.iter().zip(&ref_buf) {
                assert_eq!((a.0, a.1.to_bits()), (b.0, b.1.to_bits()), "flat k={k}");
            }
        }
        // Adversarial ascending logits.
        let asc: Vec<f32> = (0..4096).map(|i| i as f32 * 0.01 - 10.0).collect();
        for k in [20, 600] {
            ref_fn(&asc, k, &mut ref_buf);
            select_top_k_logits(&asc, k, &mut got_buf);
            assert_eq!(got_buf.len(), ref_buf.len(), "asc k={k}");
            for (a, b) in got_buf.iter().zip(&ref_buf) {
                assert_eq!((a.0, a.1.to_bits()), (b.0, b.1.to_bits()), "asc k={k}");
            }
        }
    }
}
