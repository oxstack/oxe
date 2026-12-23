//! FQSV2562+ is usable only by the greedy draft. The packed target still
//! verifies every proposal, even if a producer supplied bad error norms.
use super::*;
use crate::fitq_engine::{Linear, Weight};

pub(in crate::fitq_engine) struct Plus {
    exact: usize,
    basis: Vec<f32>,
    rows: Vec<f32>,
    codes: Vec<i8>,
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
        let mut codes = vec![0i8; N * rank];
        for buf in [
            bytemuck::cast_slice_mut(&mut basis),
            bytemuck::cast_slice_mut(&mut rows),
            bytemuck::cast_slice_mut(&mut codes),
        ] {
            file.read_exact(buf)?;
            hash.update(buf);
        }
        if file.read(&mut [0])? != 0
            || hash.finalize()[..] != header[41..73]
            || basis.iter().chain(&rows).any(|v| !v.is_finite())
            || rows
                .chunks_exact(exact + 4)
                .any(|r| r[exact] <= 0. || r[exact + 1..].iter().any(|&v| v < 0.))
        {
            return Err(invalid());
        }
        Ok(Self {
            exact,
            basis,
            rows,
            codes,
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
        let mut input = Vec::new();
        crate::fitq_experts::prepare_into(m, h, &mut input)?;
        let x: Vec<_> = input
            .iter()
            .flat_map(|a| a.q.map(|q| f32::from(q) * a.scale))
            .collect();
        let mut z = vec![0.; self.basis.len() / D];
        parallel(exec.team(), &mut z, 8, |off, out| {
            for (v, axis) in out.iter_mut().zip(self.basis[off * D..].as_chunks::<D>().0) {
                let mut sums = [0f32; 8];
                for (a, x) in axis.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) {
                    for j in 0..8 {
                        sums[j] += a[j] * x[j];
                    }
                }
                *v = sums.iter().sum::<f32>();
            }
            Ok(())
        })?;
        if !z.iter().all(|v| v.is_finite()) {
            return Err(invalid());
        }
        let (bias, residual) = z.split_at(self.exact);
        let scale = residual.iter().map(|v| v.abs()).fold(0., f32::max) / 127.;
        let q: Vec<_> = residual
            .iter()
            .map(|v| {
                if scale == 0. {
                    0
                } else {
                    (v / scale).round() as i8
                }
            })
            .collect();
        let stride = self.exact + 4;
        let mut peaks = vec![f32::NEG_INFINITY; N / 128];
        parallel(exec.team(), &mut peaks, 1, |off, part| {
            for (j, peak) in part.iter_mut().enumerate() {
                let first = (off + j) * 128;
                for i in first..first + 128 {
                    let codes = &self.codes[i * q.len()..][..q.len()];
                    let dot: i32 = codes
                        .iter()
                        .zip(&q)
                        .map(|(&a, &b)| i32::from(a) * i32::from(b))
                        .sum();
                    let w = &self.rows[i * stride..][..stride];
                    let score = dot as f32 * scale * w[self.exact]
                        + w.iter().zip(bias).map(|(w, v)| w * v).sum::<f32>();
                    *peak = peak.max(score);
                }
            }
            Ok(())
        })?;
        rerank_top(exec, m, &input, peaks.into_iter(), b)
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
                    for (q, v) in self.codes[i * rank..][..rank]
                        .as_chunks::<8>()
                        .0
                        .iter()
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
