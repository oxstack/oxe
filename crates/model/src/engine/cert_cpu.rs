//! Adapter for the immutable CPU arena and the exact GEMV used by Engine::head.
use super::*;
use crate::{cert_head_v2::CertHeadV2, dflash::f16_bits_to_f32, weights::Layout};

fn half(b: &[u8], i: usize) -> f32 {
    f16_bits_to_f32(u16::from_le_bytes([b[i], b[i + 1]]))
}

// Inverse of the eight-byte interleaves in repack_subset.cpp. For
// Q4_K also return an absolute envelope before subtracting the minimum.
fn unpack(q: QType, src: &[u8], i: usize, x: &mut [f32]) -> f64 {
    let nr = q.nr();
    let lane = i % nr;
    let start = (i / nr) * nr * q.row_bytes(x.len());
    let mut sq = 0.;
    for (b, block) in src[start..]
        .chunks_exact(q.block_bytes() * nr)
        .zip(x.chunks_exact_mut(q.qk()))
    {
        let scale = half(b, 2 * lane);
        let at = |j: usize| (j / 8 * nr + lane) * 8 + j % 8;
        for (j, v) in block.iter_mut().enumerate() {
            let (a, m) = match q {
                QType::Q8_0 => (scale * b[8 + at(j)] as i8 as f32, 0.),
                QType::Q6K => {
                    let l = b[144 + at(j / 128 * 64 + j % 64)] >> (j / 64 % 2 * 4);
                    let h = b[1168 + at(j / 128 * 32 + j % 32)] >> (j / 32 % 4 * 2);
                    let code = ((l & 15) | ((h & 3) << 4)) as i32 - 32;
                    (
                        scale * b[16 + j / 16 * 8 + lane] as i8 as f32 * code as f32,
                        0.,
                    )
                }
                QType::Q4K => {
                    let s = &b[32 + j / 32 * 12..];
                    let (a, m) = if lane < 4 {
                        (s[lane] & 63, s[lane + 4] & 63)
                    } else {
                        (
                            (s[lane + 4] & 15) | ((s[lane - 4] >> 6) << 4),
                            (s[lane + 4] >> 4) | ((s[lane] >> 6) << 4),
                        )
                    };
                    let code = (b[128 + at(j / 64 * 32 + j % 32)] >> (j / 32 % 2 * 4)) & 15;
                    (
                        scale * a as f32 * code as f32,
                        half(b, 16 + 2 * lane) * m as f32,
                    )
                }
                _ => unreachable!(),
            };
            *v = a - m;
            sq += (a.abs() as f64 + m.abs() as f64).powi(2);
        }
    }
    sq.sqrt()
}

pub(super) fn load(ws: &WeightStore, id: Tid) -> Option<CertHeadV2> {
    let auto = match std::env::var("OXE_CERT_HEAD_V2").as_deref() {
        Ok("on") => false,
        Ok("auto") => true,
        _ => return None,
    };
    let w = ws.refs.get(id)?.as_ref()?;
    if w.n_expert != 1
        || ws.sidecar.is_some()
        || auto && w.rows < 65536
        || w.k > 4096
        || w.rows > 300000
    {
        return None;
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    if crate::weights::mem_available_bytes()? < (2 << 30) {
        return None;
    }
    let bytes = ws.arena.mapped_weight(w)?;
    match w.layout {
        Layout::Packed(q @ (QType::Q6K | QType::Q4K | QType::Q8_0))
            if w.rows.is_multiple_of(q.nr())
                && w.k.is_multiple_of(q.qk())
                && w.rows * q.row_bytes(w.k) == bytes.len() =>
        {
            CertHeadV2::build(w.rows, w.k, |i, x| unpack(q, bytes, i, x))
        }
        Layout::F32 if w.rows * w.k * 4 == bytes.len() => {
            let data = w.f32_slice();
            CertHeadV2::build(w.rows, w.k, |i, x| {
                x.copy_from_slice(&data[i * w.k..][..w.k]);
                x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt()
            })
        }
        _ => None,
    }
}

// Use the activation bytes already produced by normalization (including
// fused Q8_K). The float scratch row can be stale on nonzero workers.
fn activation(ts: &mut ThreadState, q: QType, k: usize) -> Vec<f32> {
    ts.acts.get(q, &ts.xn);
    let data = match q.act() {
        ActType::Q8K => &ts.acts.q8k,
        ActType::Q8_0 => &ts.acts.q80,
    };
    decode_act(q, data, k)
}
fn decode_act(q: QType, data: &[u8], k: usize) -> Vec<f32> {
    let (size, width, off) = match q.act() {
        ActType::Q8K => (292, 256, 4),
        ActType::Q8_0 => (34, 32, 2),
    };
    let mut x = Vec::with_capacity(k);
    for b in data.chunks_exact(size).take(k / width) {
        let d = if off == 4 {
            f32::from_le_bytes(b[..4].try_into().unwrap())
        } else {
            half(b, 0)
        };
        x.extend(b[off..off + width].iter().map(|&a| d * a as i8 as f32));
    }
    x
}

impl Engine<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn certified(
        &self,
        h: &CertHeadV2,
        w: &WeightRef,
        tss: &mut [ThreadState],
        mask: u32,
        rows: Range<usize>,
        run: &Run<'_>,
        best: &mut [(f32, u32)],
        second: &mut [(f32, u32)],
    ) -> bool {
        #[cfg(feature = "hyperdrive")]
        if self.gpu.enabled {
            return false;
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if kernels_sys::metal::forced() {
            return false;
        }
        if mask.count_ones() > 1
            && !w.is_f32()
            && ((self.dec_vl & VL_HEAD != 0) != (self.dec_vl & VL_MV != 0) || self.exact_delta)
        {
            return false;
        }
        let group = if w.is_f32() { 4 } else { w.qtype().nr() };
        if rows.is_empty()
            || rows.end > w.rows
            || !rows.start.is_multiple_of(group)
            || !rows.len().is_multiple_of(group)
        {
            return false;
        }
        let mut lanes = Vec::new();
        let mut queries = Vec::new();
        for (ln, ts) in tss.iter_mut().enumerate() {
            if mask & (1 << ln) == 0 {
                continue;
            }
            let q = if w.is_f32() {
                h.query(&ts.xn)
            } else {
                h.query(&activation(ts, w.qtype(), w.k))
            };
            let Some(q) = q else {
                return false;
            };
            queries.push(q);
            lanes.push(ln);
        }
        let candidates: Vec<_> = run
            .toks
            .iter()
            .take(tss.len())
            .map(|&t| t as usize)
            .collect();
        let mut xs = Vec::with_capacity(lanes.len());
        let mut acts = Vec::with_capacity(lanes.len());
        for &ln in &lanes {
            let ts = &mut tss[ln];
            xs.push(ts.xn.as_ptr());
            acts.push(if w.is_f32() {
                std::ptr::null()
            } else {
                ts.acts.get(w.qtype(), &ts.xn)
            });
        }
        let (pairs, _) = h.refine(rows, group, &queries, &candidates, |i, tile| {
            // Every active lane owns one full eight-float panel. The
            // activation buffers remain immutable throughout refinement.
            let mut outs = [std::ptr::null_mut(); 16];
            for (out, values) in outs.iter_mut().zip(tile) {
                *out = values.as_mut_ptr();
            }
            self.mv_lanes(
                w,
                0,
                i..i + group,
                lanes.len(),
                &outs[..lanes.len()],
                &xs,
                &acts,
            );
        });
        for (ln, [a, b]) in lanes.into_iter().zip(pairs) {
            best[ln] = a;
            second[ln] = b;
        }
        true
    }
}

/// Row-major binary16 adapter for callers outside the packed weight store.
/// Exact refinement uses ordered f32 multiply and add on widened halves.
pub struct F16Head<'a> {
    index: CertHeadV2,
    data: &'a [u16],
    width: usize,
}

impl<'a> F16Head<'a> {
    pub fn new(data: &'a [u16], width: usize) -> Option<Self> {
        if width == 0 || !data.len().is_multiple_of(width) {
            return None;
        }
        let index = CertHeadV2::build(data.len() / width, width, |i, x| {
            for (v, &h) in x.iter_mut().zip(&data[i * width..]) {
                *v = f16_bits_to_f32(h);
            }
            x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>().sqrt()
        })?;
        Some(Self { index, data, width })
    }

    /// None requests dense fallback (including out-of-cone inputs).
    pub fn try_top_two(&self, x: &[f32], candidates: &[usize]) -> Option<(u32, f32, f32)> {
        let q = self.index.query(x)?;
        let (pairs, _) = self.index.refine(
            0..self.data.len() / self.width,
            1,
            &[q],
            candidates,
            |i, out| {
                out[0][0] = self.data[i * self.width..]
                    .iter()
                    .zip(x)
                    .map(|(&h, &v)| f16_bits_to_f32(h) * v)
                    .sum();
            },
        );
        let [(score, id), (second, _)] = pairs[0];
        Some((id, score, second))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cert_head_v2_f16() {
        let mut w = vec![0; 128 * 64];
        w[17 * 64] = 0x3c00;
        w[34 * 64] = 0x3c01;
        let h = F16Head::new(&w, 64).unwrap();
        let mut x = [0.; 64];
        x[0] = 1.;
        assert_eq!(h.try_top_two(&x, &[17]), Some((34, 1. + 1. / 1024., 1.)));
        w[0] = 0x7e00;
        assert!(F16Head::new(&w, 64).is_none());
        assert!(F16Head::new(&w, usize::MAX).is_none());
    }

    #[test]
    fn cert_head_v2_packed_blocks() {
        for q in [QType::Q4K, QType::Q6K, QType::Q8_0] {
            let mut b = vec![0; q.block_x_bytes()];
            for i in 0..q.nr() {
                b[i * 2 + 1] = 0x3c;
            }
            let mut x = vec![0.; q.qk()];
            match q {
                QType::Q4K => {
                    b[31] = 0x40;
                    b[32 + 7 * 12 + 11] = 0x23;
                    b[128 + 127 * 8 + 7] = 0x40;
                }
                QType::Q6K => {
                    b[143] = 2;
                    b[1167] = 0x40;
                    b[1679] = 0x80;
                }
                QType::Q8_0 => b[135] = 8,
                _ => unreachable!(),
            }
            unpack(q, &b, q.nr() - 1, &mut x);
            assert_eq!(x[q.qk() - 1], 8.);
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn cert_head_v2_native_unpack() {
        for q in [QType::Q4K, QType::Q6K, QType::Q8_0] {
            let mut raw: Vec<_> = (0..32 * q.row_bytes(512))
                .map(|i| i.wrapping_mul(71) as u8)
                .collect();
            for b in raw.chunks_exact_mut(q.block_bytes()) {
                match q {
                    QType::Q4K => b[..4].copy_from_slice(&[0, 48, 0, 40]),
                    QType::Q6K => b[208..].copy_from_slice(&[0, 48]),
                    QType::Q8_0 => b[..2].copy_from_slice(&[0, 48]),
                    _ => unreachable!(),
                }
            }
            let mut packed = vec![0; raw.len()];
            kernels_sys::repack(q, &raw, &mut packed, 32, 512);
            for (i, b) in raw.chunks_exact(q.row_bytes(512)).enumerate() {
                let mut x = [0.; 512];
                let mut y = [0.; 512];
                kernels_sys::dequantize_row(q, b, &mut x);
                unpack(q, &packed, i, &mut y);
                assert_eq!(x, y);
            }
        }
    }
}

#[cfg(test)]
mod q6_bench {
    use super::*;
    use std::time::Instant;
    const Q: QType = QType::Q6K;

    // ARM uses the production kernel. Other hosts get a scalar reference
    // with independent integer accumulation over four 32-element stripes.
    #[cfg(target_arch = "aarch64")]
    fn gemv(d: usize, out: &mut [f32], w: &[u8], a: &[u8]) {
        kernels_sys::gemv(Q, d, out, w, a);
    }
    #[cfg(not(target_arch = "aarch64"))]
    fn gemv(d: usize, out: &mut [f32], w: &[u8], a: &[u8]) {
        for (scores, panel) in out
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(w.chunks_exact(Q.row_bytes(d) * 8))
        {
            scores.fill(0.);
            for (b, x) in panel
                .as_chunks::<1680>()
                .0
                .iter()
                .zip(a.as_chunks::<292>().0)
            {
                let dx = f32::from_le_bytes(x[..4].try_into().unwrap());
                for (lane, score) in scores.iter_mut().enumerate() {
                    let mut total = 0;
                    for side in 0..2 {
                        for k in 0..32 {
                            let index = 64 * (k / 8) + lane * 8 + k % 8;
                            let high = b[1168 + side * 256 + index];
                            for stripe in 0..4 {
                                let low = b[144 + side * 512 + stripe % 2 * 256 + index];
                                let code = ((low >> (stripe / 2 * 4)) & 15)
                                    | (((high >> (2 * stripe)) & 3) << 4);
                                let col = 128 * side + 32 * stripe + k;
                                let sc = b[16 + 8 * (col / 16) + lane] as i8;
                                total += (code as i32 - 32) * sc as i32 * x[4 + col] as i8 as i32;
                            }
                        }
                    }
                    *score += (dx * half(b, 2 * lane)) * total as f32;
                }
            }
        }
    }

    fn run(n: usize, d: usize, repeats: usize) {
        let mut state = 37u64;
        let mut byte = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 56) as u8
        };
        let mut w = vec![0; Q.row_bytes(d) * n];
        for (i, b) in w.as_chunks_mut::<1680>().0.iter_mut().enumerate() {
            let first = i.is_multiple_of(d / 256);
            for scale in b[..16].as_chunks_mut::<2>().0 {
                *scale = if first { [0, 40] } else { [0, 32] };
            }
            b[16..144].fill(1);
            if first {
                b[16..48].fill(110);
            }
            for v in &mut b[144..] {
                *v = byte();
            }
        }
        let start = Instant::now();
        let h = CertHeadV2::build(n, d, |i, x| unpack(Q, &w, i, x)).unwrap();
        let build = start.elapsed();
        let mut dense = vec![0.; n];
        let (mut rows, mut dense_us, mut cert_us) = (0, 0, 0);
        for _ in 0..repeats {
            let mut a = vec![0; Q.act().bytes(d)];
            for (i, b) in a.as_chunks_mut::<292>().0.iter_mut().enumerate() {
                b[..4].copy_from_slice(&(if i == 0 { 0.01f32 } else { 0.0001 }).to_le_bytes());
                for (j, v) in b[4..260].iter_mut().enumerate() {
                    *v = if i == 0 && j >= 64 {
                        byte() % 3
                    } else {
                        byte()
                    };
                }
                for j in 0..16 {
                    let s = b[4 + j * 16..][..16]
                        .iter()
                        .map(|&v| v as i8 as i16)
                        .sum::<i16>();
                    b[260 + j * 2..][..2].copy_from_slice(&s.to_le_bytes());
                }
            }
            let t = Instant::now();
            gemv(d, &mut dense, &w, &a);
            let mut ids = [usize::MAX; 2];
            for i in 0..n {
                if ids[0] == usize::MAX || dense[i] > dense[ids[0]] {
                    ids = [i, ids[0]];
                } else if ids[1] == usize::MAX || dense[i] > dense[ids[1]] {
                    ids[1] = i;
                }
            }
            dense_us += t.elapsed().as_micros();
            let t = Instant::now();
            let query = h.query(&decode_act(Q, &a, d)).unwrap();
            let (pairs, count) = h.refine(0..n, 8, &[query], &[], |i, out| {
                gemv(d, &mut out[0], &w[i * Q.row_bytes(d)..], &a)
            });
            cert_us += t.elapsed().as_micros();
            rows += count;
            assert_eq!(
                pairs[0].map(|(v, i)| (v.to_bits(), i as usize)),
                ids.map(|i| (dense[i].to_bits(), i))
            );
        }
        eprintln!("Q6_K {n}x{d} build={build:?} rows={rows}/{} dense_us={dense_us}/{repeats} cert_us={cert_us}/{repeats}",n*repeats);
    }
    #[test]
    fn cert_head_v2_q6_parity() {
        run(512, 512, 8);
    }
    #[test]
    #[ignore = "full-size synthetic packed Q6_K"]
    fn cert_head_v2_q6_bench() {
        for n in [130560, 248320] {
            run(n, 2048, 4);
        }
    }
}
