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

/// Make one Fq3p5 performance fixture tile from 16 normalized rows of 16
/// consecutive weights. Greedy search with a fixed zero suffix to close
/// the circular history. This is a benchmark encoder, without calibration.
pub fn fq3p5_fixture_tile(rows: &[[f32; 16]; 16]) -> [u32; 28] {
    let mut tile = [0u32; 28];
    let mut history = 0u32;
    for t in 0..64 {
        let lane = t / 4;
        let phase = t % 4;
        let mut best = (f32::INFINITY, 0, 0);
        for choice in 0..if t < 61 { 8 } else { 1 } {
            let bits = choice * 9;
            let x = ((history << 6) | bits) & 0xffffff;
            let a = x.wrapping_mul(K0[phase]).to_le_bytes();
            let mut loss = 0.;
            let mut fine = 0;
            for (i, byte) in a.into_iter().enumerate() {
                let residual = rows[lane][phase * 4 + i] + 21. - ((byte & 15) + (byte >> 4)) as f32;
                let level = (residual * 0.25 + 0.5) as u8;
                let level = level.min(3);
                fine |= u32::from(level) << (8 * i + 2 * phase);
                let delta = residual - 4. * f32::from(level);
                loss += delta * delta;
            }
            if loss < best.0 {
                best = (loss, bits, fine);
            }
        }
        history = ((history << 6) | best.1) & 0xffffff;
        let index = t * 6 / 32;
        let end = t * 6 % 32 + 6;
        if end <= 32 {
            tile[index] |= best.1 << (32 - end);
        } else {
            tile[index] |= best.1 >> (end - 32);
            tile[index + 1] |= best.1 << (64 - end);
        }
        tile[12 + lane] |= best.2;
    }
    tile
}

#[test]
fn fixture_fine_bits_are_nearest_given_coarse_history() {
    let rows = std::array::from_fn(|i| std::array::from_fn(|j| (i + j) as f32 - 15.));
    let bytes: Vec<_> = fq3p5_fixture_tile(&rows)
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let q = decode(CodeId::Fq3p5, &bytes, 256).unwrap();
    for (i, (&v, &x)) in q.iter().zip(rows.iter().flatten()).enumerate() {
        let e = v as f32 - 21. - x;
        let fine = bytes[48 + i / 16 * 4 + i % 4] >> (i / 4 % 4 * 2) & 3;
        assert!((e <= 2. || fine == 0) && (e >= -2. || fine == 3));
    }
}
