use super::*;
use model::engine::pfattn::{GParams, Scratch, Tile};

// Same grouped CPU kernel as the MiniCPM prefill path.
pub fn mini(m: usize, n: usize, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    assert_eq!((q.len(), k.len(), v.len()), (m * 4096, n * 256, n * 256));
    assert!(n >= m && n % 32 == 0);
    let (k, v, q) = (half(k), half(v), half(q));
    let gp = GParams::default();
    let mut scr = Scratch::new_pfg(128, 16);
    let mut out = vec![0.; m * 4096];
    for g in 0..2 {
        for t in 0..m {
            let c = t * 4096 + g * 2048;
            let tile = Tile {
                hd: 128,
                ncol: 16,
                group: 16,
                pos0: n - m + t,
                scale: 1. / 128f32.sqrt(),
                k: k[g * n * 128..].as_ptr(),
                vt: v[g * n * 128..].as_ptr(),
                v_stride: n,
                n_ctx: n,
                q16: q[c..].as_ptr(),
            };
            // SAFETY: 16 full query columns, padded stride, both complete KV heads above.
            unsafe { tile.run_g_kq_f32(&mut scr, gp, None, true) }
            for h in 0..16 {
                out[c + h * 128..c + (h + 1) * 128].copy_from_slice(scr.out(h))
            }
        }
    }
    out
}

// Dense causal reference for the Q8 QSA API, independent of the GPU reduction.
pub fn qwen(m: usize, n: usize, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
    let dequant = |x: &[f32]| {
        let mut rows = vec![0.; x.len()];
        for (a, b) in q8(x).chunks_exact(272).zip(rows.chunks_exact_mut(256)) {
            cpu::dequantize_row(QType::Q8_0, a, b);
        }
        rows
    };
    let (k, v) = (dequant(k), dequant(v));
    let mut out = vec![0.; m * 4096];
    for (i, (query, dst)) in q
        .chunks_exact(256)
        .zip(out.chunks_exact_mut(256))
        .enumerate()
    {
        let base = i % 16 / 8 * n * 256;
        let end = base + (n - m + i / 16 + 1) * 256;
        let scores: Vec<_> = k[base..end]
            .chunks_exact(256)
            .map(|row| {
                row.iter()
                    .zip(query)
                    .map(|(&a, &b)| a as f64 * b as f64)
                    .sum::<f64>()
                    / 16.
            })
            .collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.;
        let mut acc = [0f64; 256];
        for (score, row) in scores.into_iter().zip(v[base..end].chunks_exact(256)) {
            let p = (score - max).exp();
            sum += p;
            for (a, &x) in acc.iter_mut().zip(row) {
                *a += p * x as f64
            }
        }
        for (x, a) in dst.iter_mut().zip(acc) {
            *x = (a / sum) as f32
        }
    }
    out
}
