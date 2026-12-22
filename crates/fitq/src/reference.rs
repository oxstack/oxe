// SPDX-License-Identifier: MIT
use crate::{
    check,
    code::{CodeId, K0, K1, SYAV},
    Result,
};
pub fn decode(id: CodeId, data: &[u8], values: usize) -> Result<Vec<u8>> {
    let c = id.spec();
    check(
        (32..=256).contains(&values)
            && values.is_multiple_of(32)
            && data.len() == (values / 4 * (c.b + 4 * c.fine)).div_ceil(32) * 4,
    )?;
    if id == CodeId::Plain8 {
        return Ok(data.to_vec());
    }
    let word = |i: usize| u32::from_le_bytes(data[i * 4..][..4].try_into().unwrap());
    let bits = values / 4 * c.b;
    let wc = bits.div_ceil(32);
    check(word(wc - 1) & ((1 << (wc * 32 - bits)) - 1) == 0)?;
    let mut out = Vec::with_capacity(values);
    for t in 0..values / 4 {
        let end = (t + 1) * c.b;
        let mut x = 0u32;
        for i in end + bits - c.l..end + bits {
            let j = i % bits;
            x = x << 1 | ((word(j / 32) >> (31 - j % 32)) & 1);
        }
        let p = t % 4;
        if c.nibbles == 0 {
            let r = x.wrapping_mul(SYAV[p]);
            out.extend(
                r.wrapping_add((r & 0x87878787).wrapping_mul(17))
                    .to_le_bytes(),
            );
            continue;
        }
        let a = x.wrapping_mul(K0[p]).to_le_bytes();
        let b = x.wrapping_mul(K1[p]).to_le_bytes();
        for v in 0..4 {
            let byte = |i| word(wc + i).to_le_bytes()[v];
            let f = match c.fine {
                0 => 0,
                3 => {
                    let j = t / 8 * 3;
                    match t % 8 {
                        6 => byte(j) >> 6 | (byte(j + 1) >> 4 & 4),
                        7 => byte(j + 1) >> 7 | (byte(j + 2) >> 5 & 6),
                        s => byte(j + s / 2) >> (3 * (s % 2)) & 7,
                    }
                }
                n => byte(t / (8 / n)) >> (t * n % 8) & ((1 << n) - 1),
            };
            let q = (a[v] & 15)
                + (a[v] >> 4)
                + if c.nibbles >= 3 { b[v] & 15 } else { 0 }
                + if c.nibbles == 4 { b[v] >> 4 } else { 0 };
            out.push(q * c.coarse_scale + f * c.delta);
        }
    }
    Ok(out)
}
pub fn weight(id: CodeId, q: u8, unit: f32, scale: f32) -> f32 {
    (q as f32 - id.spec().centre) * unit * scale
}
