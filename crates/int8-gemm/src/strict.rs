//! FP32 microkernel for projections that prohibit activation requantization.
//! Four rows share each weight load. The independent eight-wide products
//! lower to pairs of NEON FMUL/FADD, without contraction or reassociation.
#[inline]
pub fn dots<const N: usize>(rows: [&[f32]; N], weight: &[f32]) -> [f32; N] {
    let k = weight.len();
    assert!(rows.iter().all(|x| x.len() == k));
    let mut acc = [[0f32; 8]; N];
    let (main, tail) = weight.as_chunks::<8>();
    let inputs = rows.map(|x| x.as_chunks::<8>());
    for (j, w) in main.iter().enumerate() {
        for (a, (x, _)) in acc.iter_mut().zip(&inputs) {
            let v = &x[j];
            for lane in 0..8 {
                a[lane] += v[lane] * w[lane]
            }
        }
    }
    for (a, (_, x)) in acc.iter_mut().zip(inputs) {
        for (v, (x, w)) in a.iter_mut().zip(x.iter().zip(tail)) {
            *v += x * w
        }
    }
    acc.map(|a| a.into_iter().map(f64::from).sum::<f64>() as f32)
}
pub fn project(x: &[f32], weights: &[f32], bias: &[f32], y: &mut [f32]) {
    let n = bias.len();
    assert!(n > 0 && weights.len().is_multiple_of(n));
    let k = weights.len() / n;
    assert!(
        k > 0
            && x.len().is_multiple_of(k)
            && y.len().is_multiple_of(n)
            && x.len() / k == y.len() / n
    );
    for (col, w) in weights.chunks_exact(k).enumerate() {
        let mut inputs = x.chunks_exact(4 * k);
        let mut outputs = y.chunks_exact_mut(4 * n);
        for (src, dst) in inputs.by_ref().zip(outputs.by_ref()) {
            let v = dots::<4>(std::array::from_fn(|i| &src[i * k..][..k]), w);
            for (row, dot) in dst.chunks_exact_mut(n).zip(v) {
                row[col] = dot + bias[col]
            }
        }
        for (src, dst) in inputs
            .remainder()
            .chunks_exact(k)
            .zip(outputs.into_remainder().chunks_exact_mut(n))
        {
            dst[col] = dots([src], w)[0] + bias[col]
        }
    }
}
