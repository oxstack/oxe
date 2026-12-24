// SPDX-License-Identifier: MIT
//! Offline diagonal-Hessian beam search in rotated, unit-scaled coordinates.
use crate::{check, code::K0, Result};

#[derive(Clone)]
struct Path {
    error: f64,
    state: u32,
    bytes: [u8; 112],
}

/// Encode one cyclic Fq3p5 tile. Input and Hessian follow reference::decode
/// order. Divide weights by the channel scale and code unit before packing.
/// Returns the packed tile and Hessian-weighted SQNR in dB.
pub fn fq35(values: &[f32; 256], h: &[f32; 256], width: usize) -> Result<([u8; 112], f64)> {
    check(
        (1..=64).contains(&width)
            && values.iter().all(|v| v.is_finite())
            && h.iter().all(|v| v.is_finite() && *v >= 0.)
            && h.iter().any(|v| *v > 0.),
    )?;
    let mut beam = vec![Path {
        error: 0.,
        state: 0,
        bytes: [0; 112],
    }];
    let mut next = Vec::with_capacity(width * 64);
    // First find a plausible final 18-bit history. On pass two force
    // those last three transitions so the decoder wraps to the same state.
    for pass in 0..2 {
        let tail = beam[0].state & 0x3ffff;
        beam.clear();
        beam.push(Path {
            error: 0.,
            state: tail,
            bytes: [0; 112],
        });
        for t in 0..64 {
            next.clear();
            let forced = pass == 1 && t >= 61;
            let start = if forced {
                (tail >> (6 * (63 - t))) & 63
            } else {
                0
            };
            for path in &beam {
                for symbol in start..if forced { start + 1 } else { 64 } {
                    let mut p = path.clone();
                    p.state = ((p.state << 6) | symbol) & 0xffffff;
                    for j in 0..6 {
                        let bit = t * 6 + j;
                        p.bytes[(bit / 8) ^ 3] |=
                            (((symbol >> (5 - j)) & 1) as u8) << (7 - bit % 8);
                    }
                    let coarse = p.state.wrapping_mul(K0[t % 4]).to_le_bytes();
                    for (i, b) in coarse.into_iter().enumerate() {
                        let idx = t * 4 + i;
                        let residual =
                            f64::from(values[idx]) + 21. - f64::from((b & 15) + (b >> 4));
                        let fine = (residual * 0.25).round().clamp(0., 3.) as u8;
                        p.error += f64::from(h[idx]) * (residual - 4. * f64::from(fine)).powi(2);
                        p.bytes[48 + t / 4 * 4 + i] |= fine << (2 * (t % 4));
                    }
                    next.push(p);
                }
            }
            next.sort_unstable_by(|a, b| a.error.total_cmp(&b.error).then(a.state.cmp(&b.state)));
            next.truncate(width);
            std::mem::swap(&mut beam, &mut next);
        }
    }
    let signal: f64 = values
        .iter()
        .zip(h)
        .map(|(&x, &weight)| f64::from(weight) * f64::from(x).powi(2))
        .sum();
    let best = &beam[0];
    let db = if best.error == 0. {
        f64::INFINITY
    } else {
        10. * (signal / best.error).log10()
    };
    Ok((best.bytes, db))
}

#[test]
fn cyclic_sqnr() {
    let h = std::array::from_fn(|i| 1. + (i % 7) as f32);
    let mut x = std::array::from_fn(|i| 8. * (i as f32 * 0.119).sin());
    let (bytes, db) = fq35(&x, &h, 16).unwrap();
    let decoded = crate::reference::decode(crate::code::CodeId::Fq3p5, &bytes, 256).unwrap();
    let mut error = 0.;
    let mut signal = 0.;
    for i in 0..256 {
        signal += f64::from(h[i]) * f64::from(x[i]).powi(2);
        error += f64::from(h[i]) * (f64::from(x[i]) + 21. - f64::from(decoded[i])).powi(2);
    }
    eprintln!("weighted SQNR {db:.4} dB");
    assert!((db - 10. * (signal / error).log10()).abs() < 1e-10);
    assert!((18.3..18.5).contains(&db));
    assert!(!fq35(&[0.; 256], &h, 1).unwrap().1.is_nan());
    x[0] = f32::NAN;
    assert!(fq35(&x, &h, 16).is_err());
    assert!(fq35(&[0.; 256], &[f32::INFINITY; 256], 16).is_err());
}
