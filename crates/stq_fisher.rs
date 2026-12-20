//! Offline only. Both v2 codecs use the same four-row trellis layout.
use super::{f16, kernel::decode, search, Rate};

pub(super) fn enabled() -> bool {
    cfg!(feature = "stq-fisher")
}

// Accumulate before the input rotation, while columns still name channels.
pub(super) fn accumulate(energy: &mut [f64], row: &[f32]) {
    assert_eq!(energy.len(), row.len());
    for (e, &v) in energy.iter_mut().zip(row) {
        *e += f64::from(v).powi(2);
    }
}

pub(super) fn normalize(energy: &mut [f64]) -> Result<(), String> {
    let mean = energy.iter().sum::<f64>() / energy.len() as f64;
    if !mean.is_finite() {
        return Err("nonfinite STQ down energy".into());
    }
    if mean == 0. {
        energy.fill(1.);
        return Ok(());
    }
    let damping = 0.01 * mean;
    let log_geo = energy.iter().map(|e| (e + damping).ln()).sum::<f64>() / energy.len() as f64;
    for e in energy {
        *e = (((*e + damping).ln() - log_geo) / 4.)
            .exp()
            .clamp(1. / 1.5, 1.5);
    }
    Ok(())
}

// A positive channel weight factors out of each independent Viterbi
// recurrence and fixed-path scale optimum. Allocate more candidate paths
// to important channels so the weights actually affect the packed bytes.
pub(super) fn pack_row(
    rate: Rate,
    x: &[f32; 128],
    initial: f16,
    weight: f64,
    tile: &mut [u8],
    r: usize,
) {
    let mut best = f64::INFINITY;
    let mut chosen = [0u8; 4 * 48];
    let mut scale = initial;
    // Symmetric log spacing assigns 3/5 trials to the two clamp
    // endpoints and four trials at neutral importance.
    let trials = (4. + weight.ln() / 1.5_f64.ln()).round() as usize;
    for &factor in &[1., 0.9, 1.1, 1.2, 0.8][..trials] {
        let seed = initial.to_f32() * factor;
        let mut paths = [0u8; 4 * 48];
        let mut levels = [0.; 128];
        for (b, (block, values)) in paths
            .chunks_exact_mut(rate.bytes())
            .zip(x.as_chunks::<32>().0)
            .enumerate()
        {
            search(rate, values, seed, block, r);
            decode(rate, block, |row, i, q| {
                if row == r {
                    levels[32 * b + i] = f64::from(q);
                }
            });
        }
        let mut xy = 0.;
        let mut yy = 0.;
        for (&v, &q) in x.iter().zip(&levels) {
            xy += weight * f64::from(v) * q;
            yy += weight * q * q;
        }
        let fitted = f16::from_f64(xy / yy);
        let candidate = if fitted.is_finite() && fitted.to_f32() * initial.to_f32() > 0. {
            fitted
        } else {
            initial
        };
        let cost = x
            .iter()
            .zip(levels)
            .map(|(&v, q)| weight * (f64::from(v) - candidate.to_f64() * q).powi(2))
            .sum::<f64>();
        if cost < best {
            best = cost;
            chosen = paths;
            scale = candidate;
        }
    }
    tile[2 * r..2 * r + 2].copy_from_slice(&scale.to_le_bytes());
    // The high bits at 2.5 bpw share bytes with another row.
    for (dst, bits) in tile[8..].iter_mut().zip(chosen) {
        *dst |= bits;
    }
}

#[cfg(test)]
#[test]
fn damping_and_clamps() {
    let mut energy = [0.; 4];
    accumulate(&mut energy, &[0., 1., 2., 10.]);
    accumulate(&mut energy, &[0., 2., 1., 0.]);
    assert_eq!(energy, [0., 5., 5., 100.]);
    normalize(&mut energy).unwrap();
    assert_eq!(energy[0], 1. / 1.5);
    assert_eq!(energy[3], 1.5);
    let mut zero = [0.; 4];
    normalize(&mut zero).unwrap();
    assert_eq!(zero, [1.; 4]);
    assert!(normalize(&mut [f64::NAN]).is_err());
}

#[cfg(test)]
pub(super) fn reconstruction(
    rows: &[[f32; 128]],
    paired: bool,
    pack: impl Fn(Rate, Option<&[f64]>) -> Vec<u8>,
) {
    // Orthogonal down columns with alternating gains. For isotropic inputs
    // the squared projection error is the Frobenius error in rotated space.
    let channels = rows.len() >> usize::from(paired);
    let mut weights = vec![0.; channels];
    let mut down = vec![0.; channels];
    for j in 0..channels {
        down[j] = if j % 2 == 0 { 0.25 } else { 4. };
        accumulate(&mut weights, &down);
        down[j] = 0.;
    }
    normalize(&mut weights).unwrap();
    for rate in [Rate::Two, Rate::TwoAndHalf] {
        let baseline = pack(rate, None);
        let improved = pack(rate, Some(&weights));
        assert_eq!(baseline.len(), improved.len());
        assert_eq!(improved.len(), rows.len() / 4 * rate.tile());
        let error = |bytes: &[u8]| {
            let mut sum = 0.;
            for (g, tile) in bytes.chunks_exact(rate.tile()).enumerate() {
                for (b, block) in tile[8..].chunks_exact(rate.bytes()).enumerate() {
                    decode(rate, block, |r, i, q| {
                        let row = 4 * g + r;
                        let scale = f16::from_le_bytes([tile[2 * r], tile[2 * r + 1]]).to_f64();
                        let diff = f64::from(rows[row][32 * b + i]) - scale * f64::from(q);
                        sum += weights[row >> usize::from(paired)] * diff * diff;
                    });
                }
            }
            sum / (rows.len() * 128) as f64
        };
        let (a, b) = (error(&baseline), error(&improved));
        eprintln!(
            "{rate:?} weighted MSE {a:.9} -> {b:.9} ({:.3}% lower)",
            100. * (1. - b / a)
        );
        assert!(b < a);
        // Half at each clamp gives the same total number of Viterbi
        // searches as four trials on every row.
        let uniform = error(&pack(rate, Some(&vec![1.; channels])));
        eprintln!("{rate:?} uniform search MSE {uniform:.9}");
        assert!(b < uniform);
    }
}
