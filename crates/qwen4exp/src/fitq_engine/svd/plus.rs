//! FQSV2562+ is usable only by the greedy draft. The packed target still
//! verifies every proposal, even if a producer supplied bad error norms.
use super::*;
use crate::fitq_engine::{Linear, Weight};
use crate::fitq_model::Matrix;
use std::sync::Mutex;

#[cfg(feature = "fitq-fused-shortlist")]
mod fused;

const FIRST_RANK: usize = 192;

pub(in crate::fitq_engine) struct Plus {
    exact: usize,
    basis: Vec<f32>,
    rows: Vec<f32>,
    prefix: Vec<i8>,
    suffix: Vec<i8>,
    draft_bias: Vec<[u16; 4]>,
    scales: Vec<[f32; 4]>,
    scratch: Box<Mutex<PlusScratch>>,
}

struct PlusScratch {
    input: Vec<Activation128>,
    x: Vec<f32>,
    #[cfg(not(feature = "fitq-fused-shortlist"))]
    z: Vec<f32>,
    #[cfg(not(feature = "fitq-fused-shortlist"))]
    q: Vec<i8>,
    #[cfg(feature = "fitq-fused-shortlist")]
    scan: fused::Scratch,
    peaks: Vec<(usize, f32)>,
    scores: Vec<f32>,
}

// Hash in file order and split one rotation at a time, avoiding a second
// vocabulary-sized copy at load. The certificate path reads both halves.
fn split_codes(
    file: &mut impl Read,
    hash: &mut Sha256,
    rank: usize,
    blocks: usize,
) -> Result<(Vec<i8>, Vec<i8>)> {
    let mut prefix = Vec::with_capacity(blocks * 128 * FIRST_RANK);
    let mut suffix = Vec::with_capacity(blocks * 128 * (rank - FIRST_RANK));
    let mut rotation = vec![0i8; 128 * rank];
    for _ in 0..blocks {
        let buf = bytemuck::cast_slice_mut(&mut rotation);
        file.read_exact(buf)?;
        hash.update(buf);
        for row in rotation.chunks_exact(rank) {
            prefix.extend_from_slice(&row[..FIRST_RANK]);
            suffix.extend_from_slice(&row[FIRST_RANK..]);
        }
    }
    Ok((prefix, suffix))
}

#[test]
fn ordered_code_split_preserves_hash_and_full_dots() {
    for rank in [256, 384] {
        let bytes: Vec<u8> = (0..256 * rank).map(|i| (i * 13 + i / rank) as u8).collect();
        let mut hash = Sha256::new();
        let (prefix, suffix) = split_codes(&mut bytes.as_slice(), &mut hash, rank, 2).unwrap();
        assert_eq!(hash.finalize(), Sha256::digest(&bytes));
        let q: Vec<i8> = (0..rank).map(|i| (i * 31) as i8).collect();
        for i in (0..256).step_by(4) {
            let a = four_dots(
                &prefix[i * FIRST_RANK..][..4 * FIRST_RANK],
                &q[..FIRST_RANK],
            );
            let b = four_dots(
                &suffix[i * (rank - FIRST_RANK)..][..4 * (rank - FIRST_RANK)],
                &q[FIRST_RANK..],
            );
            for j in 0..4 {
                let row = bytemuck::cast_slice(&bytes[(i + j) * rank..][..rank]);
                assert_eq!(a[j] + b[j], scalar_dot(row, &q));
            }
        }
    }
}

impl Plus {
    pub(super) fn read(mut file: impl Read, key: &str) -> Result<Self> {
        let mut header = [0u8; 81];
        file.read_exact(&mut header)?;
        let rank = u32::from_le_bytes(header[73..77].try_into().unwrap()) as usize;
        let exact = u32::from_le_bytes(header[77..].try_into().unwrap()) as usize;
        if &header[..9] != b"FQSV2562+"
            || !matches!(rank, 256 | 384)
            || !(8..=16).contains(&exact)
            || key.len() != 64
            || !key.is_ascii()
            || header[9..41]
                .iter()
                .enumerate()
                .any(|(i, &v)| u8::from_str_radix(&key[2 * i..2 * i + 2], 16) != Ok(v))
        {
            return Err(invalid());
        }
        let mut hash = Sha256::new();
        hash.update(&header[73..]);
        let mut basis = vec![0f32; D * (rank + exact)];
        let mut rows = vec![0f32; N * (exact + 4)];
        for buf in [
            bytemuck::cast_slice_mut(&mut basis),
            bytemuck::cast_slice_mut(&mut rows),
        ] {
            file.read_exact(buf)?;
            hash.update(buf);
        }
        let (prefix, suffix) = split_codes(&mut file, &mut hash, rank, N / 128)?;
        if file.read(&mut [0])? != 0
            || hash.finalize()[..] != header[41..73]
            || basis.iter().chain(&rows).any(|v| !v.is_finite())
            || rows
                .chunks_exact(exact + 4)
                .any(|r| r[exact] <= 0. || r[exact + 1..].iter().any(|&v| v < 0.))
        {
            return Err(invalid());
        }
        #[cfg(target_arch = "aarch64")]
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return Err(std::io::Error::other("FQSV2562+ requires ARM dotprod"));
        }
        // Truncated BF16 is confined to proposal ranking. Certification
        // retains the original FP32 bias, scale and three error terms.
        let mut draft_bias = Vec::with_capacity(N / 4 * exact);
        let mut scales = Vec::with_capacity(N / 4);
        let stride = exact + 4;
        for group in rows.chunks_exact(4 * stride) {
            for k in 0..exact {
                draft_bias.push(std::array::from_fn(|j| {
                    (group[j * stride + k].to_bits() >> 16) as u16
                }));
            }
            scales.push(std::array::from_fn(|j| group[j * stride + exact]));
        }
        Ok(Self {
            exact,
            basis,
            rows,
            prefix,
            suffix,
            draft_bias,
            scales,
            scratch: Box::new(Mutex::new(PlusScratch {
                input: Vec::with_capacity(D / 128),
                x: vec![0.; D],
                #[cfg(not(feature = "fitq-fused-shortlist"))]
                z: vec![0.; exact + rank],
                #[cfg(not(feature = "fitq-fused-shortlist"))]
                q: vec![0; rank],
                #[cfg(feature = "fitq-fused-shortlist")]
                scan: fused::Scratch::new(),
                peaks: vec![(0, 0.); N / 128],
                scores: vec![0.; 32 * 128],
            })),
        })
    }

    /// Rank rotations without computing certificate bounds. Quantize the query
    /// once for the row-major signed dot products (rank <= 384 fits in i32).
    pub(super) fn shortlist(
        &self,
        exec: &Executor<'_, '_>,
        h: &[f32],
        output: &Linear<'_>,
        b: usize,
    ) -> Result<(usize, f32)> {
        let Weight::Packed(m) = &output.weight else {
            return Err(invalid());
        };
        if h.len() != D || m.plan.n != N || m.plan.k != D || m.desc.rot_out != 128 {
            return Err(invalid());
        }
        if !matches!(b, 16 | 32) {
            return Err(invalid());
        }
        let mut scratch = self.scratch.lock().map_err(|_| invalid())?;
        let PlusScratch { input, x, .. } = &mut *scratch;
        crate::fitq_experts::prepare_into(m, h, input)?;
        // Expand the rounded query once. Folding the scale into a later
        // reduction would change the original eight FP32 partial sums.
        for (dst, a) in x.as_chunks_mut::<128>().0.iter_mut().zip(input.iter()) {
            *dst = a.q.map(|v| f32::from(v) * a.scale);
        }
        #[cfg(feature = "fitq-fused-shortlist")]
        {
            self.fused_shortlist(exec, m, &mut scratch, b)
        }
        #[cfg(not(feature = "fitq-fused-shortlist"))]
        {
            self.staged_shortlist(exec, m, &mut scratch, b)
        }
    }

    #[cfg(not(feature = "fitq-fused-shortlist"))]
    fn staged_shortlist(
        &self,
        exec: &Executor<'_, '_>,
        m: &Matrix<'_>,
        scratch: &mut PlusScratch,
        b: usize,
    ) -> Result<(usize, f32)> {
        let PlusScratch {
            input,
            x,
            z,
            q,
            peaks,
            scores,
        } = scratch;
        parallel(exec.team(), z, 8, |off, out| {
            for (v, axis) in out.iter_mut().zip(self.basis[off * D..].as_chunks::<D>().0) {
                *v = basis_dot(axis, x);
            }
            Ok(())
        })?;
        if !z.iter().all(|v| v.is_finite()) {
            return Err(invalid());
        }
        let (bias, residual) = z.split_at(self.exact);
        let scale = residual.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
        for (dst, v) in q.iter_mut().zip(residual) {
            *dst = if scale == 0. {
                0
            } else {
                (v / scale).round() as i8
            };
        }
        // The first pass is a draft heuristic only. Recompute full-rank
        // scores for the leading rotations before exact packed block reranking.
        let rank_tail = q.len() - FIRST_RANK;
        let scan = |part: &mut [(usize, f32)], base: Option<usize>| {
            for (j, (block, peak)) in part.iter_mut().enumerate() {
                if let Some(off) = base {
                    *block = off + j;
                }
                *peak = f32::NEG_INFINITY;
                let first = *block * 128;
                for i in (first..first + 128).step_by(4) {
                    let mut dots = four_dots(
                        &self.prefix[i * FIRST_RANK..][..4 * FIRST_RANK],
                        &q[..FIRST_RANK],
                    );
                    if base.is_none() {
                        let tail = four_dots(
                            &self.suffix[i * rank_tail..][..4 * rank_tail],
                            &q[FIRST_RANK..],
                        );
                        for j in 0..4 {
                            dots[j] += tail[j];
                        }
                    }
                    let mut sums = [0.; 4];
                    if base.is_some() {
                        let weights = &self.draft_bias[i / 4 * self.exact..][..self.exact];
                        for (w, &v) in weights.iter().zip(bias) {
                            for j in 0..4 {
                                sums[j] += f32::from_bits(u32::from(w[j]) << 16) * v;
                            }
                        }
                    } else {
                        let stride = self.exact + 4;
                        let weights = &self.rows[i * stride..][..4 * stride];
                        for (k, &v) in bias.iter().enumerate() {
                            for j in 0..4 {
                                sums[j] += weights[j * stride + k] * v;
                            }
                        }
                    }
                    for j in 0..4 {
                        *peak = peak.max(dots[j] as f32 * scale * self.scales[i / 4][j] + sums[j]);
                    }
                }
                if !peak.is_finite() {
                    return Err(invalid());
                }
            }
            Ok(())
        };
        parallel(exec.team(), peaks, 16, |off, part| scan(part, Some(off)))?;
        let keep = 128;
        select(peaks, keep);
        let peaks = &mut peaks[..keep];
        parallel(exec.team(), peaks, 4, |_, part| scan(part, None))?;
        select(peaks, b);
        let blocks = &mut peaks[..b];
        blocks.sort_unstable_by_key(|p| p.0);
        let scores = &mut scores[..b * 128];
        parallel(exec.team(), scores, 128, |off, dst| {
            for (&(block, _), row) in blocks[off / 128..].iter().zip(dst.as_chunks_mut::<128>().0) {
                m.tile(block * 128, input, 1, row)?;
            }
            Ok(())
        })?;
        let i = super::super::greedy(scores)?;
        Ok((blocks[i / 128].0 * 128 + i % 128, margin(scores, i)))
    }

    pub(super) fn winner(
        &self,
        exec: &Executor<'_, '_>,
        h: &[f32],
        output: &Linear<'_>,
    ) -> Result<(usize, usize)> {
        let Weight::Packed(m) = &output.weight else {
            return Err(invalid());
        };
        if h.len() != D || m.plan.n != N || m.plan.k != D || m.desc.rot_out != 128 {
            return Err(invalid());
        }
        let mut input = Vec::new();
        crate::fitq_experts::prepare_into(m, h, &mut input)?;
        // Work with the actual A8 query, including activation rounding.
        let x: Vec<_> = input
            .iter()
            .flat_map(|a| a.q.map(|q| f64::from(q) * f64::from(a.scale)))
            .collect();
        let mut tail = x.clone();
        let mut z = Vec::with_capacity(self.basis.len() / D);
        for axis in self.basis.as_chunks::<D>().0 {
            let v: f64 = axis.iter().zip(&x).map(|(&w, x)| f64::from(w) * x).sum();
            for (t, &w) in tail.iter_mut().zip(axis) {
                *t -= v * f64::from(w);
            }
            z.push(v);
        }
        let norm = |a: &[f64]| a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let (tlen, zlen, xlen) = (norm(&tail), norm(&z), norm(&x));
        let (bias, residual) = z.split_at(self.exact);
        let stride = self.exact + 4;
        let rank = residual.len();
        let mut peaks = vec![(f64::NEG_INFINITY, f64::NEG_INFINITY); N / 128];
        parallel(exec.team(), &mut peaks, 1, |off, part| {
            for (j, (peak, upper)) in part.iter_mut().enumerate() {
                let first = (off + j) * 128;
                let mut energy = 0.;
                for i in first..first + 128 {
                    let row = &self.rows[i * stride..][..stride];
                    let (weights, meta) = row.split_at(self.exact);
                    let mut sum = [0f64; 8];
                    for (q, v) in self.prefix[i * FIRST_RANK..][..FIRST_RANK]
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .chain(
                            self.suffix[i * (rank - FIRST_RANK)..][..rank - FIRST_RANK]
                                .as_chunks::<8>()
                                .0,
                        )
                        .zip(residual.as_chunks::<8>().0)
                    {
                        for l in 0..8 {
                            sum[l] += f64::from(q[l]) * v[l];
                        }
                    }
                    let score = sum.iter().sum::<f64>() * f64::from(meta[0])
                        + weights
                            .iter()
                            .zip(bias)
                            .map(|(&w, v)| f64::from(w) * v)
                            .sum::<f64>();
                    // e = w - B^T a, t = x - B^T z. The second term bounds
                    // residual leakage into the rounded, rotated basis.
                    *peak = peak.max(score);
                    *upper =
                        upper.max(score + tlen * f64::from(meta[1]) + zlen * f64::from(meta[2]));
                    energy += f64::from(meta[3]).powi(2);
                }
                // Block Frobenius norm covers mixing by the inverse FWHT.
                // Engineering allowance for FP32 scale, reduction and export
                // rounding. This is deliberately outside target acceptance.
                *upper += 1e-4 * xlen * energy.sqrt() + 1e-30;
                if !peak.is_finite() || !upper.is_finite() {
                    return Err(invalid());
                }
            }
            Ok(())
        })?;
        let seed = peaks
            .iter()
            .enumerate()
            .max_by(|a, b| a.1 .0.total_cmp(&b.1 .0))
            .unwrap()
            .0;
        let mut initial = [0.; 128];
        m.tile(seed * 128, &input, 1, &mut initial)?;
        let local = super::super::greedy(&initial)?;
        let mut best = (initial[local], seed * 128 + local);
        let blocks: Vec<_> = peaks
            .iter()
            .enumerate()
            .filter_map(|(i, &(_, upper))| (i != seed && upper >= f64::from(best.0)).then_some(i))
            .collect();
        let mut winners = vec![(0f32, 0usize); blocks.len()];
        parallel(exec.team(), &mut winners, 1, |off, part| {
            let mut row = [0.; 128];
            for (dst, &block) in part.iter_mut().zip(&blocks[off..]) {
                m.tile(block * 128, &input, 1, &mut row)?;
                let i = super::super::greedy(&row)?;
                *dst = (row[i], block * 128 + i);
            }
            Ok(())
        })?;
        for candidate in winners {
            if candidate.0 > best.0 || (candidate.0 == best.0 && candidate.1 < best.1) {
                best = candidate;
            }
        }
        Ok((best.1, blocks.len() + 1))
    }
}

#[test]
fn invalid_geometry_before_allocation() {
    let mut header = [0u8; 81];
    header[..9].copy_from_slice(b"FQSV2562+");
    header[73..77].copy_from_slice(&256u32.to_le_bytes());
    for exact in [0u32, 7, 17, u32::MAX] {
        header[77..].copy_from_slice(&exact.to_le_bytes());
        assert!(Plus::read(&header[..], &"0".repeat(64)).is_err());
    }
}

// Preserve the original eight independent sums and final lane order.
fn basis_dot(axis: &[f32; D], x: &[f32]) -> f32 {
    let mut sums = [0f32; 8];
    for (a, x) in axis.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: both chunks and the accumulator hold two full vectors.
        unsafe {
            use std::arch::aarch64::*;
            for i in [0, 4] {
                let p = vmulq_f32(vld1q_f32(a.as_ptr().add(i)), vld1q_f32(x.as_ptr().add(i)));
                let dst = sums.as_mut_ptr().add(i);
                vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), p));
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for j in 0..8 {
            sums[j] += a[j] * x[j];
        }
    }
    sums.iter().sum()
}

#[inline]
fn four_dots(codes: &[i8], q: &[i8]) -> [i32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        assert!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "FQSV2562+ requires ARM dotprod"
        );
        // SAFETY: checked the required instruction set above.
        unsafe { signed_dots(codes, q) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    std::array::from_fn(|j| scalar_dot(&codes[j * q.len()..][..q.len()], q))
}

#[cfg(any(test, not(target_arch = "aarch64")))]
fn scalar_dot(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| i32::from(x) * i32::from(y))
        .sum()
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn signed_dots(codes: &[i8], q: &[i8]) -> [i32; 4] {
    use std::arch::aarch64::*;
    // Each query vector feeds four independent rows. Two accumulators
    // per row break the dependency between successive SDOT instructions.
    let rank = q.len();
    assert!(matches!(rank, 64 | 128 | 192 | 256 | 384) && codes.len() == 4 * rank);
    let mut acc = [[vdupq_n_s32(0); 2]; 4];
    for (i, chunk) in q.as_chunks::<32>().0.iter().enumerate() {
        // SAFETY: the checked input contains four complete rows and each
        // chunk covers two contiguous 16-byte loads in every row.
        unsafe {
            let x = vld1q_s8(chunk.as_ptr());
            let y = vld1q_s8(chunk.as_ptr().add(16));
            for (j, a) in acc.iter_mut().enumerate() {
                let row = codes.as_ptr().add(j * rank + i * 32);
                a[0] = vdotq_s32(a[0], vld1q_s8(row), x);
                a[1] = vdotq_s32(a[1], vld1q_s8(row.add(16)), y);
            }
        }
    }
    let [a, b, c, d] = acc.map(|v| vaddq_s32(v[0], v[1]));
    let sums = vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
    let mut out = [0; 4];
    // SAFETY: the output is exactly one vector.
    unsafe {
        vst1q_s32(out.as_mut_ptr(), sums);
    }
    out
}

#[test]
fn shortlist_dots_are_ordered() {
    let a = std::array::from_fn(|i| (i % 23) as f32 / 13. - 1.);
    let x: [f32; D] = std::array::from_fn(|i| (i % 43) as f32 / 19. - 1.);
    let mut sums = [0f32; 8];
    for i in 0..D {
        sums[i % 8] += a[i] * x[i];
    }
    assert_eq!(
        basis_dot(&a, &x).to_bits(),
        sums.iter().sum::<f32>().to_bits()
    );
    for n in [64, 128, 192, 256, 384] {
        let a: Vec<_> = (0..4 * n).map(|i| (i * 3 + i / n) as i8).collect();
        let b: Vec<_> = (0..n).map(|i| (i * 73) as i8).collect();
        let expected = std::array::from_fn(|i| scalar_dot(&a[i * n..][..n], &b));
        assert_eq!(four_dots(&a, &b), expected);
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: checked feature and valid ranks.
            assert_eq!(unsafe { signed_dots(&a, &b) }, expected);
        }
    }
}

#[test]
#[ignore = "run from a fixture directory containing model/ and plus.bin"]
#[cfg(all(target_arch = "aarch64", target_os = "linux"))]
fn live_shortlist() -> Result<()> {
    use crate::fitq_experts::{quiet_pool, CpuTeam};
    assert!(std::arch::is_aarch64_feature_detected!("dotprod"));
    let model = crate::fitq_model::FitqModel::open_preverified(Path::new("model"), true)?;
    let views = model.load()?;
    let key = model.manifest()["meta"]["tensor_sha256"]["lm_head.weight"]
        .as_str()
        .unwrap();
    let head = Plus::read(std::fs::File::open("plus.bin")?, key)?;
    let output = Linear::load(&views, "lm_head.weight", D, N)?;
    let pool = quiet_pool(6)?;
    let team = CpuTeam::new(&pool)?;
    let exec = Executor::CpuTeam(&team);
    let mut seed = 73u32;
    let queries: Vec<[f32; D]> = (0..64)
        .map(|_| {
            std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32) as f32 / 2147483648.
            })
        })
        .collect();
    for b in [16, 32] {
        let mut reference = Vec::new();
        let mut digest = blake3::Hasher::new();
        for x in &queries {
            let (id, gap) = head.shortlist(&exec, x, &output, b)?;
            digest.update(&(id as u32).to_le_bytes());
            digest.update(&gap.to_le_bytes());
            reference.push((id, gap.to_bits()));
        }
        let mut times = Vec::new();
        for _ in 0..5 {
            for (x, &expected) in queries.iter().zip(&reference) {
                let start = std::time::Instant::now();
                let (id, gap) = head.shortlist(&exec, x, &output, b)?;
                times.push(start.elapsed());
                assert_eq!((id, gap.to_bits()), expected);
            }
        }
        times.sort_unstable();
        eprintln!(
            "blocks={b} median_us={:.3} mean_us={:.3} hash={}",
            times[times.len() / 2].as_secs_f64() * 1e6,
            times.iter().sum::<std::time::Duration>().as_secs_f64() * 1e6 / times.len() as f64,
            digest.finalize()
        );
        for (x, expected) in queries.iter().zip(reference) {
            let (id, gap) = head.shortlist(&Executor::Cpu, x, &output, b)?;
            assert_eq!((id, gap.to_bits()), expected);
        }
    }
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
    Ok(())
}
