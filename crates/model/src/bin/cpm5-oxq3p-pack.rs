//! Deterministic OXQ3P v2 converter. Usage: cpm5-oxq3p-pack TARGET OUTPUT [THREADS] [C|E] [32|64]
use gguf::{GgmlType, Gguf};
use kernels_sys::{dequantize_row, f32_to_f16, QType};
use model::{
    desc::ModelDesc,
    plan::{Ffn, Plan},
    weights,
};
use std::{
    fs::File,
    os::unix::fs::{FileExt, OpenOptionsExt},
    path::Path,
    time::Instant,
};

fn fit(x: &[f32]) -> f32 {
    let peak = x.iter().map(|v| v.abs()).fold(0., f32::max);
    if peak == 0. {
        return 0.;
    }
    // Independent starts allow SIMD across candidates without reassociating sums.
    let mut steps = [0.20, -0.20, 0.25, -0.25, 0.32, -0.32, 0.40, -0.40].map(|s| s * peak);
    for _ in 0..4 {
        let inv = steps.map(f32::recip);
        let mut xy = [0.; 8];
        let mut yy = [0.; 8];
        for &v in x {
            for j in 0..8 {
                let q = (v * inv[j]).round_ties_even().clamp(-4., 3.);
                xy[j] += v * q;
                yy[j] += q * q;
            }
        }
        for j in 0..8 {
            steps[j] = xy[j] / yy[j];
        }
    }
    let mut errors = [0.; 8];
    let inv = steps.map(f32::recip);
    for &v in x {
        for j in 0..8 {
            let diff = v - steps[j] * (v * inv[j]).round_ties_even().clamp(-4., 3.);
            errors[j] += diff * diff;
        }
    }
    steps[(0..8)
        .min_by(|&a, &b| errors[a].total_cmp(&errors[b]))
        .unwrap()]
}

// Interleave eight rows. Each 24-bit word spans eight 8-column stripes.
fn pack_row(x: &[f32; 256], r: usize, p: &mut [u8], group: usize) -> (f32, f32) {
    let mut scales = [0.; 8];
    let scales = &mut scales[..256 / group];
    for (s, values) in scales.iter_mut().zip(x.chunks_exact(group)) {
        *s = fit(values);
    }
    let d = scales.iter().map(|s| s.abs()).fold(0., f32::max) / 127.;
    let mut half = [0];
    f32_to_f16(&[d], &mut half);
    let h = half[0];
    assert!(h < 0x7c00 && x.iter().all(|v| v.is_finite()));
    p[2 * r..2 * r + 2].copy_from_slice(&h.to_le_bytes());
    let d = if h < 1024 {
        h as f32 / 16777216.
    } else {
        f32::from_bits(((h as u32) + 112 * 1024) << 13)
    };
    let (mut power, mut error) = (0., 0.);
    let mut codes = [0u8; 256];
    for (i, &s) in scales.iter().enumerate() {
        let sc = if d == 0. {
            0
        } else {
            (s / d).round_ties_even().clamp(-127., 127.) as i8
        };
        p[16 + 8 * i + r] = sc as u8;
        let step = sc as f32 * d;
        let inv = if sc == 0 { 0. } else { step.recip() };
        for j in i * group..(i + 1) * group {
            let v = x[j];
            let q = (v * inv).round_ties_even().clamp(-4., 3.) as i8;
            let diff = v - q as f32 * step;
            power += v * v;
            error += diff * diff;
            codes[j] = q as u8 & 7;
        }
    }
    for (i, block) in codes.as_chunks::<64>().0.iter().enumerate() {
        for lane in 0..8 {
            let word = (0..8).fold(0u32, |v, s| (v << 3) | u32::from(block[8 * s + lane]));
            let a = 16 + 8 * scales.len() + 192 * i + 8 * r + lane;
            p[a] = (word >> 16) as u8;
            p[a + 64] = (word >> 8) as u8;
            p[a + 128] = word as u8;
        }
    }
    (power, error)
}

// SiLU acts on the gate only. Reciprocal channel factors cancel before
// quantization. Accumulate down norms row-wise to avoid strided reads.
fn balance(up: &mut [f32], down: &mut [f32]) {
    let mut norms = [0f32; 512];
    for row in down.as_chunks::<512>().0 {
        for (sum, v) in norms.iter_mut().zip(row) {
            *sum += v * v;
        }
    }
    for (s, row) in norms
        .iter_mut()
        .zip(up.as_chunks_mut::<2048>().0.iter_mut())
    {
        let u = (row.iter().map(|v| v * v).sum::<f32>() / 2048.).sqrt();
        *s = (u / (*s / 2048.).sqrt().max(1e-12)).sqrt().clamp(0.125, 8.);
        for v in row {
            *v /= *s;
        }
    }
    for row in down.as_chunks_mut::<512>().0 {
        for (v, s) in row.iter_mut().zip(&norms) {
            *v *= s;
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(2..=5).contains(&args.len()) {
        return Err("expected TARGET OUTPUT [THREADS] [C|E] [32|64]".into());
    }
    let n = args.get(2).map_or(Ok(7), |s| s.parse::<usize>())?;
    if !(1..=16).contains(&n) {
        return Err("expected 1..16 workers".into());
    }
    let projections: u8 = match args.get(3).map(String::as_str) {
        None | Some("C") => 7,
        Some("E") => 6,
        _ => return Err("expected C or E".into()),
    };
    let group = args.get(4).map_or(Ok(32), |s| s.parse::<usize>())?;
    if !matches!(group, 32 | 64) {
        return Err("expected 32 or 64".into());
    }
    let panel = 784 + 2048 / group;
    let matrix = panel * 512;
    // Bit zero selects blk.1. Keep blk.1, 2 and 25 through 27 native.
    let layers = ((1u32 << 22) - 1) << 2;
    let path = Path::new(&args[0]);
    let g = Gguf::open(path)?;
    let desc = ModelDesc::from_header(&g.header)?;
    if desc.arch != "minicpm5_moe"
        || (desc.n_embd, desc.ff_exp, desc.n_expert, desc.n_expert_used) != (2048, 512, 160, 16)
    {
        return Err("expected MiniCPM5 MoE".into());
    }
    let plan = Plan::build(&g.header, &desc, 1, 256)?;
    if plan.layers.len() != 28
        || matches!(plan.layers[0].ffn, Ffn::Moe(_))
        || plan
            .layers
            .iter()
            .filter(|layer| matches!(layer.ffn, Ffn::Moe(_)))
            .count()
            != 27
    {
        return Err("expected 27 MoE layers".into());
    }
    let mut jobs = Vec::with_capacity(27 * 160 * 3);
    for (l, layer) in plan.layers.iter().enumerate() {
        let Ffn::Moe(m) = &layer.ffn else { continue };
        if layers & (1 << (l - 1)) == 0 {
            continue;
        }
        for e in 0..160 {
            for (j, id) in [m.gate_exps, m.up_exps, m.down_exps]
                .into_iter()
                .enumerate()
            {
                if projections & (1 << j) == 0 {
                    continue;
                }
                let t = &g.header.tensors[id];
                let k = if j == 2 { 512 } else { 2048 };
                let ty = match t.ty {
                    GgmlType::Q4_K => QType::Q4K,
                    GgmlType::Q6_K => QType::Q6K,
                    _ => return Err("expected Q4_K or Q6_K".into()),
                };
                if t.shape != [k as u64, 1048576 / k as u64, 160] {
                    return Err("bad expert dimensions".into());
                }
                let size = 4096 * ty.block_bytes();
                jobs.push((
                    ty,
                    k,
                    g.tensor_data(t)
                        .get(e * size..(e + 1) * size)
                        .ok_or("short tensor")?,
                ));
            }
        }
    }

    let sha = weights::model_sha256_opt(path, &weights::cache_dir(None)?, false)?;
    let file = File::options()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&args[1])?;
    let work = |worker: usize| -> std::io::Result<(f64, f64)> {
        let mut packed = vec![0; matrix];
        let count = projections.count_ones() as usize;
        let mut values = vec![0.; 1048576 * count];
        let (mut power, mut error) = (0., 0.);
        for idx in (worker..jobs.len() / count).step_by(n) {
            let expert = &jobs[idx * count..][..count];
            for (&(ty, _, src), dst) in expert
                .iter()
                .zip(values.as_chunks_mut::<1048576>().0.iter_mut())
            {
                dequantize_row(ty, src, dst);
            }
            let (up, down) = values[(count - 2) * 1048576..].split_at_mut(1048576);
            balance(up, down);
            for (j, x) in values.as_chunks::<1048576>().0.iter().enumerate() {
                let nb = expert[j].1 / 256;
                for (b, block) in x.as_chunks::<256>().0.iter().enumerate() {
                    let row = b / nb;
                    let start = (row / 8 * nb + b % nb) * panel;
                    let (a, z) = pack_row(block, row % 8, &mut packed[start..start + panel], group);
                    power += a as f64;
                    error += z as f64;
                }
                file.write_all_at(&packed, (128 + (idx * count + j) * matrix) as u64)?;
            }
        }
        Ok((power, error))
    };
    let mut total = (0., 0.);
    std::thread::scope(|s| -> std::io::Result<()> {
        let handles: Vec<_> = (0..n).map(|i| s.spawn(move || work(i))).collect();
        for h in handles {
            let (a, b) = h.join().unwrap()?;
            total.0 += a;
            total.1 += b;
        }
        Ok(())
    })?;
    file.write_all_at(sha.as_bytes(), 8)?;
    file.write_all_at(&layers.to_le_bytes(), 72)?;
    file.write_all_at(&[projections, group as u8], 76)?;
    file.write_all_at(b"OXQ3P002", 0)?;
    file.sync_all()?;
    println!(
        "{} bytes, {:.2} dB SQNR, {:.3} seconds",
        file.metadata()?.len(),
        10. * (total.0 / total.1).log10(),
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    #[test]
    fn deterministic_rows_and_zero_blocks() {
        for group in [32, 64] {
            let mut panel = vec![0; 784 + 2048 / group];
            let mut reverse = panel.clone();
            assert_eq!(pack_row(&[0.; 256], 3, &mut panel, group), (0., 0.));
            assert_eq!(panel, reverse);
            for r in 0..8 {
                let x = std::array::from_fn(|i| ((i * 17 + r * 23) % 101) as f32 - 50.);
                let (power, error) = pack_row(&x, r, &mut panel, group);
                assert!(power > error * 20.);
            }
            for r in (0..8).rev() {
                let x = std::array::from_fn(|i| ((i * 17 + r * 23) % 101) as f32 - 50.);
                pack_row(&x, r, &mut reverse, group);
            }
            assert_eq!(panel, reverse);
        }
    }

    #[test]
    fn all_eight_codes_cross_both_byte_boundaries() {
        // Every stripe contains the full alphabet. Lane zero is 0,1,2,3,-4,-3,-2,-1.
        let x = std::array::from_fn(|j| (((j / 8 + j % 8 + 4) % 8) as f32 - 4.) * 127.);
        for group in [32, 64] {
            let mut panel = vec![0; 784 + 2048 / group];
            let (_, error) = pack_row(&x, 0, &mut panel, group);
            assert_eq!(error, 0.);
            assert_eq!(&panel[..2], &0x3c00u16.to_le_bytes());
            for g in 0..256 / group {
                assert_eq!(panel[16 + 8 * g], 127);
            }
            for planes in panel[16 + 2048 / group..].as_chunks::<192>().0 {
                assert_eq!([planes[0], planes[64], planes[128]], [0x05, 0x39, 0x77]);
            }
        }
    }

    #[test]
    fn diagonal_factors_cancel_and_clamp() {
        let mut up = vec![0.; 512 * 2048];
        let mut down = vec![1.; up.len()];
        for (c, v) in [4., 0.25, 256., 0.].into_iter().enumerate() {
            up[c * 2048..][..2048].fill(v);
        }
        balance(&mut up, &mut down);
        for row in down.as_chunks::<512>().0 {
            assert_eq!(row[..4], [2., 0.5, 8., 0.125]);
            for (i, v) in [4., 0.25, 256., 0.].into_iter().enumerate() {
                assert_eq!(row[i] * up[2048 * i], v);
            }
        }
    }
}
