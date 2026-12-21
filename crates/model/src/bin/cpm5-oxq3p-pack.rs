//! Deterministic OXQ3P v1 converter. Usage: cpm5-oxq3p-pack TARGET OUTPUT [THREADS]
use gguf::{GgmlType, Gguf};
use kernels_sys::{dequantize_row, f32_to_f16, oxq3p::MATRIX, QType};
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
    let mut peak = 0f32;
    for &v in x {
        if v.abs() > peak.abs() {
            peak = v;
        }
    }
    if peak == 0. {
        return 0.;
    }
    // Orient the extra negative level toward the largest outlier.
    let mut s = peak * -0.23;
    for _ in 0..2 {
        let inv = s.recip();
        let (mut xy, mut yy) = (0., 0.);
        for &v in x {
            let q = (v * inv).round_ties_even().clamp(-4., 3.);
            xy += v * q;
            yy += q * q;
        }
        s = xy / yy;
    }
    s
}

// Eight rows. Each sign byte covers eight consecutive 8-column stripes.
// Two low bytes cover four stripes each, so the same row-pair vectors
// feed both SDOT and SMMLA without a shuffle.
fn pack_row(x: &[f32; 256], r: usize, p: &mut [u8]) -> (f32, f32) {
    let scales: [f32; 4] = std::array::from_fn(|i| fit(&x[i * 64..][..64]));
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
    for (i, &s) in scales.iter().enumerate() {
        let sc = if d == 0. {
            0
        } else {
            (s / d).round_ties_even().clamp(-127., 127.) as i8
        };
        p[16 + 8 * i + r] = sc as u8;
        let step = sc as f32 * d;
        let inv = if sc == 0 { 0. } else { step.recip() };
        let base = 48 + 192 * i + 8 * r;
        for j in 0..64 {
            let v = x[64 * i + j];
            let q = (v * inv).round_ties_even().clamp(-4., 3.) as i8;
            let diff = v - q as f32 * step;
            power += v * v;
            error += diff * diff;
            let a = base + j % 8;
            p[a] |= ((q < 0) as u8) << (j / 8);
            p[a + 64 + 64 * (j / 32)] |= (q as u8 & 3) << (2 * ((j / 8) % 4));
        }
    }
    (power, error)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(2..=3).contains(&args.len()) {
        return Err("expected TARGET OUTPUT [THREADS]".into());
    }
    let n = args.get(2).map_or(Ok(7), |s| s.parse::<usize>())?;
    if !(1..=16).contains(&n) {
        return Err("expected 1..16 workers".into());
    }
    let path = Path::new(&args[0]);
    let g = Gguf::open(path)?;
    let desc = ModelDesc::from_header(&g.header)?;
    if desc.arch != "minicpm5_moe"
        || (desc.n_embd, desc.ff_exp, desc.n_expert, desc.n_expert_used) != (2048, 512, 160, 16)
    {
        return Err("expected MiniCPM5 MoE".into());
    }
    let plan = Plan::build(&g.header, &desc, 1, 256)?;
    if plan
        .layers
        .iter()
        .filter(|layer| matches!(layer.ffn, Ffn::Moe(_)))
        .count()
        != 27
    {
        return Err("expected 27 MoE layers".into());
    }
    let mut jobs = Vec::with_capacity(27 * 160 * 3);
    for layer in &plan.layers {
        let Ffn::Moe(m) = &layer.ffn else { continue };
        for e in 0..160 {
            for (j, id) in [m.gate_exps, m.up_exps, m.down_exps]
                .into_iter()
                .enumerate()
            {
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
        let mut packed = vec![0; MATRIX];
        let mut x = [0.; 256];
        let (mut power, mut error) = (0., 0.);
        for idx in (worker..jobs.len()).step_by(n) {
            let (ty, k, src) = jobs[idx];
            packed.fill(0);
            for (b, block) in src.chunks_exact(ty.block_bytes()).enumerate() {
                dequantize_row(ty, block, &mut x);
                let nb = k / 256;
                let row = b / nb;
                let panel = (row / 8 * nb + b % nb) * 816;
                let (a, z) = pack_row(&x, row % 8, &mut packed[panel..panel + 816]);
                power += a as f64;
                error += z as f64;
            }
            file.write_all_at(&packed, (128 + idx * MATRIX) as u64)?;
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
    file.write_all_at(b"OXQ3P001", 0)?;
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
        let mut panel = [0; 816];
        assert_eq!(pack_row(&[0.; 256], 3, &mut panel), (0., 0.));
        assert_eq!(panel, [0; 816]);
        let mut reverse = [0; 816];
        for r in 0..8 {
            let x = std::array::from_fn(|i| ((i * 17 + r * 23) % 101) as f32 - 50.);
            let (power, error) = pack_row(&x, r, &mut panel);
            assert!(power > error * 20.);
        }
        for r in (0..8).rev() {
            let x = std::array::from_fn(|i| ((i * 17 + r * 23) % 101) as f32 - 50.);
            pack_row(&x, r, &mut reverse);
        }
        assert_eq!(panel, reverse);
    }
}
