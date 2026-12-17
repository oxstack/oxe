//! Scalar FP32 oracle. No vector reductions or fused multiply-add.
pub const N: usize = 2048;
pub const STRIDE: [usize; 7] = [34, 210, 144, 176, 84, 18, 560];
pub const NAMES: [&str; 7] = ["Q8_0", "Q6_K", "Q4_K", "Q5_K", "Q2_K", "Q2_0", "IQ4_XS_R4"];
pub fn bytes(q: usize) -> usize {
    N * N / [32, 256, 256, 256, 256, 64, 1024][q] * STRIDE[q]
}
pub fn random(seed: &mut u32) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed
}
pub fn synthetic(q: usize, seed: &mut u32) -> Vec<u8> {
    let mut w: Vec<_> = (0..bytes(q)).map(|_| random(seed) as u8).collect();
    for block in w.chunks_exact_mut(STRIDE[q]) {
        if q == 6 {
            for d in block[..16].as_chunks_mut::<4>().0 {
                d.copy_from_slice(&((random(seed) as i32 as f32) * 2f32.powi(-49)).to_le_bytes())
            }
        } else {
            let start = [0, 208, 0, 0, 80, 0][q];
            for d in block[start..start + if (2..=4).contains(&q) { 4 } else { 2 }]
                .as_chunks_mut::<2>()
                .0
            {
                let bits = (random(seed) as u16 & 0x83ff) | 0x1000;
                d.copy_from_slice(&bits.to_le_bytes());
            }
        }
    }
    w
}
fn half(w: &[u8]) -> f32 {
    let h = u16::from_le_bytes([w[0], w[1]]);
    let e = h >> 10 & 31;
    let m = h & 1023;
    let v = match e {
        0 => f32::from(m) * 2f32.powi(-24),
        31 => f32::NAN,
        _ => f32::from(1024 + m) * 2f32.powi(i32::from(e) - 25),
    };
    if h >> 15 == 0 {
        v
    } else {
        -v
    }
}
fn unpack(q: usize, b: &[u8], row: usize, out: &mut [f32]) {
    let d = half(&b[[0, 208, 0, 0, 80, 0, 0][q]..]);
    let m = if (2..=4).contains(&q) {
        half(&b[if q == 4 { 82 } else { 2 }..])
    } else {
        0.
    };
    for (j, a) in out.iter_mut().enumerate() {
        let segment = j / 32;
        let lane = j % 32;
        *a = match q {
            0 => d * (b[j + 2] as i8 as f32),
            1 => {
                let stripe = j / 128;
                let part = segment % 4;
                let lo = (b[stripe * 64 + part % 2 * 32 + lane] >> (4 * (part / 2))) & 15;
                let hi = (b[128 + stripe * 32 + lane] >> (2 * part)) & 3;
                d * (b[192 + j / 16] as i8 as f32) * (f32::from(lo + 16 * hi) - 32.)
            }
            2 | 3 => {
                let s = &b[4..16];
                let (sc, min) = if segment < 4 {
                    (s[segment] & 63, s[segment + 4] & 63)
                } else {
                    (
                        (s[segment + 4] & 15) + ((s[segment - 4] >> 6) << 4),
                        (s[segment + 4] >> 4) + ((s[segment] >> 6) << 4),
                    )
                };
                let mut code =
                    (b[STRIDE[q] - 128 + segment / 2 * 32 + lane] >> (4 * (segment % 2))) & 15;
                if q == 3 {
                    code += ((b[16 + lane] >> segment) & 1) * 16
                }
                d * f32::from(sc) * f32::from(code) - m * f32::from(min)
            }
            4 => {
                let sc = b[j / 16];
                let code = (b[16 + segment / 4 * 32 + lane] >> (segment % 4 * 2)) & 3;
                d * f32::from(sc & 15) * f32::from(code) - m * f32::from(sc >> 4)
            }
            5 => d * (f32::from((b[2 + j / 4] >> (2 * (j % 4))) & 3) - 1.),
            _ => {
                let r = row % 4;
                let scale = f32::from_le_bytes(b[r * 4..r * 4 + 4].try_into().unwrap());
                let code = b[48 + j / 8 * 16 + r % 2 * 8 + j % 8] >> (4 * (r / 2));
                let lut = [
                    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                ];
                scale * (b[16 + segment * 4 + r] as i8 as f32) * lut[usize::from(code & 15)] as f32
            }
        }
    }
}
pub fn project(q: usize, w: &[u8], x: &[f32], t: usize) -> Vec<f32> {
    let mut result = vec![0.; t * N];
    let mut row = [0.; N];
    let width = match q {
        0 => 32,
        5 => 64,
        _ => 256,
    };
    for r in 0..N {
        let base = if q == 6 { r / 4 } else { r } * (N / width) * STRIDE[q];
        for (i, block) in row.chunks_exact_mut(width).enumerate() {
            unpack(q, &w[base + i * STRIDE[q]..][..STRIDE[q]], r, block)
        }
        for n in 0..t {
            result[n * N + r] = row.iter().zip(&x[n * N..]).fold(0., |a, (u, v)| a + u * v);
        }
    }
    result
}
fn dot(a: &[f32], i: usize, j: usize) -> f32 {
    (0..32).map(|l| a[i + l] * a[j + l]).sum()
}
pub fn step(a: &mut [f32], t: usize) {
    for n in 0..t {
        let i = n * 32;
        for r in 0..4 {
            let base = n * 128 + r * 32;
            let v: [f32; 32] =
                std::array::from_fn(|j| a[base + j] + a[860000 + n * N + j] * a[1280 + n * 4 + r]);
            let inv = 1. / (v.iter().map(|s| s * s).sum::<f32>() / 32. + 1e-6).sqrt();
            for j in 0..32 {
                a[2048 + base + j] = v[j] * inv * a[1024 + r * 32 + j]
            }
        }
        for j in 0..32 {
            a[3072 + i + j] = (0..4)
                .map(|r| a[2048 + n * 128 + r * 32 + j] * a[1400 + n * 4 + r])
                .sum()
        }
        for j in 0..32 {
            a[4096 + i + j] = dot(a, 830000 + j * 32, 3072 + i)
        }
    }
    gdn(a, t);
    qsa(a, t);
    for n in 0..t {
        let i = n * 32;
        let scores = 21500 + n * 256;
        for e in 0..256 {
            a[scores + e] = dot(a, 820000 + e * 32, 21000 + i)
        }
        let mut ids: [usize; 256] = std::array::from_fn(|j| j);
        ids.sort_by(|&x, &y| a[scores + y].partial_cmp(&a[scores + x]).unwrap());
        let mut total = 0.;
        for (r, &e) in ids[..8].iter().enumerate() {
            a[24000 + n * 8 + r] = e as f32;
            let mass = (a[scores + e] - a[scores + ids[0]]).exp();
            a[24100 + n * 8 + r] = mass;
            total += mass;
            for j in 0..32 {
                let b = 30000 + e * 3072 + j * 32;
                let gate = dot(a, b, 21000 + i);
                let up = dot(a, b + 1024, 21000 + i);
                a[25000 + n * 256 + r * 32 + j] = gate / (1. + (-gate).exp()) * up;
            }
        }
        for r in 0..8 {
            a[24100 + n * 8 + r] /= total
        }
        for j in 0..32 {
            a[28000 + i + j] = ids[..8]
                .iter()
                .enumerate()
                .map(|(r, &e)| {
                    dot(
                        a,
                        30000 + e * 3072 + 2048 + j * 32,
                        25000 + n * 256 + r * 32,
                    ) * a[24100 + n * 8 + r]
                })
                .sum();
            a[28500 + i + j] = a[3072 + i + j] + a[15000 + i + j] + a[28000 + i + j];
        }
    }
}
pub fn gdn(a: &mut [f32], t: usize) {
    for n in 0..t {
        let src = 5000 + a[4900 + n] as usize * 1024;
        let dst = 6024 + n * 1024;
        for j in 0..32 {
            let mut pred = 0.;
            for l in 0..32 {
                a[dst + l * 32 + j] = a[src + l * 32 + j] * a[4910 + n];
                pred += a[dst + l * 32 + j] * a[4352 + n * 32 + l];
            }
            let delta = (a[4608 + n * 32 + j] - pred) * a[4920 + n];
            let mut out = 0.;
            for l in 0..32 {
                a[dst + l * 32 + j] += delta * a[4352 + n * 32 + l];
                out += a[dst + l * 32 + j] * a[4096 + n * 32 + l];
            }
            a[15000 + n * 32 + j] = out;
        }
    }
}
pub fn qsa(a: &mut [f32], t: usize) {
    for n in 0..t {
        let offsets: [usize; 16] = std::array::from_fn(|j| a[20500 + n * 16 + j] as usize * 32);
        let scores = offsets.map(|b| dot(a, 4096 + n * 32, 16000 + b) / 32f32.sqrt());
        let peak = scores.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let masses = scores.map(|s| (s - peak).exp());
        let sum = masses.iter().sum::<f32>();
        for j in 0..32 {
            a[21000 + n * 32 + j] = offsets
                .iter()
                .zip(masses)
                .map(|(b, m)| a[18048 + b + j] * m)
                .sum::<f32>()
                / sum
        }
    }
}
