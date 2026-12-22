// SPDX-License-Identifier: MIT
use crate::{check, Result};
pub fn hadamard(x: &mut [f64], block: usize) -> Result<()> {
    check(block.is_power_of_two() && x.len().is_multiple_of(block))?;
    let mut h = 1;
    while h < block {
        for pair in x.chunks_exact_mut(2 * h) {
            let (a, b) = pair.split_at_mut(h);
            for (u, v) in a.iter_mut().zip(b) {
                (*u, *v) = (*u + *v, *u - *v);
            }
        }
        h *= 2;
    }
    for v in x {
        *v /= (block as f64).sqrt();
    }
    Ok(())
}
pub fn inverse(x: &mut [f64], block: usize, signs: &[u8]) -> Result<()> {
    if block == 1 {
        return check(signs.is_empty());
    }
    check(signs.len() == 4 * x.len().div_ceil(32))?;
    hadamard(x, block)?;
    for (i, v) in x.iter_mut().enumerate() {
        if signs[i / 8] >> (i % 8) & 1 != 0 {
            *v = -*v;
        }
    }
    Ok(())
}
/// W = R_out^T W_rot R_in, with row-major storage.
pub fn unrotate(
    w: &mut [f64],
    k: usize,
    input: (usize, &[u8]),
    output: (usize, &[u8]),
) -> Result<()> {
    check(k > 0 && !w.is_empty() && w.len().is_multiple_of(k))?;
    for row in w.chunks_exact_mut(k) {
        inverse(row, input.0, input.1)?;
    }
    let mut col = vec![0.; w.len() / k];
    for j in 0..k {
        for (v, row) in col.iter_mut().zip(w.chunks_exact(k)) {
            *v = row[j];
        }
        inverse(&mut col, output.0, output.1)?;
        for (v, row) in col.iter().zip(w.chunks_exact_mut(k)) {
            row[j] = *v;
        }
    }
    Ok(())
}
