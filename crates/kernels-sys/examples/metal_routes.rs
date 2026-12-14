//! Exercise real expert weights with deterministic synthetic token routes.
//! Includes submission and readback, excludes one-time packing and setup.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), String> {
    use gguf::{GgmlType, Gguf};
    use kernels_sys::{dequantize_row, metal::routed_matrix, repack, QType};
    use std::time::Instant;
    let file = Gguf::open(std::env::args_os().nth(1).ok_or("expected model GGUF")?)
        .map_err(|e| e.to_string())?;
    let mut ran = false;
    for (ty, q, k, n) in [
        (GgmlType::Q4_K, QType::Q4K, 2048, 512),
        (GgmlType::Q4_K, QType::Q4K, 512, 2048),
        (GgmlType::Q5_K, QType::Q5K, 512, 2048),
        (GgmlType::Q6_K, QType::Q6K, 512, 2048),
    ] {
        let Some(t) = file.header.tensors.iter().find(|t| {
            t.ty == ty
                && t.name.ends_with("_exps.weight")
                && matches!(t.shape.as_slice(), [a,b,160 | 256] if *a == k as u64 && *b == n as u64)
        }) else {
            continue;
        };
        let experts = t.shape[2] as usize;
        let raw = file.tensor_data(t);
        if raw.len() != experts * n * q.row_bytes(k) {
            return Err("unexpected matrix extent".into());
        }
        let mut packed = vec![0; raw.len()];
        repack(q, raw, &mut packed, n * experts, k);
        // One tile per expert. Repeat token IDs across experts, as in top-k routing.
        let ids: Vec<_> = (0..experts * 64)
            .map(|i| ((i * 37) % 2048) as u32)
            .collect();
        let routes: Vec<_> = ids
            .as_chunks::<64>()
            .0
            .iter()
            .map(|r| r.as_slice())
            .collect();
        let x: Vec<_> = (0..2048 * k)
            .map(|i| ((i * 97 % 251) as f32 - 125.) / 128.)
            .collect();
        let mut y = vec![0.; ids.len() * n];
        let mut times = Vec::new();
        for _ in 0..4 {
            let start = Instant::now();
            // Bound each padded output allocation to 64 MiB.
            let batch = (16 << 20) / (64 * n);
            for ((w, group), out) in packed
                .chunks(batch * n * q.row_bytes(k))
                .zip(routes.chunks(batch))
                .zip(y.chunks_mut(batch * 64 * n))
            {
                if !routed_matrix(q, k, n, w, &x, group, out) {
                    return Err(format!("unsupported panel {}", t.name));
                }
            }
            times.push(start.elapsed().as_secs_f64() * 1000.);
        }
        times.remove(0);
        times.sort_by(f64::total_cmp);
        let mut row = vec![0.; k];
        let mut worst = 0f64;
        for e in 0..experts {
            for j in [0, n / 2, n - 1] {
                let off = (e * n + j) * q.row_bytes(k);
                dequantize_row(q, &raw[off..off + q.row_bytes(k)], &mut row);
                let r = e * 64 + j % 64;
                let base = ids[r] as usize * k;
                let mut dot = 0.;
                let mut scale = 0.;
                for i in 0..k {
                    let v = f64::from(row[i]) * f64::from(x[base + i]);
                    dot += v;
                    scale += v.abs();
                }
                let err = (f64::from(y[r * n + j]) - dot).abs() / scale.max(1e-4);
                if !err.is_finite() || err > 0.001 {
                    return Err(format!("expert {e} row {j} normalized error {err}"));
                }
                worst = worst.max(err);
            }
        }
        println!(
            "{} {q:?} experts={experts} median_ms={:.3} max_abs_over_l1={worst:.7}",
            t.name, times[1]
        );
        ran = true;
    }
    ran.then_some(())
        .ok_or_else(|| "no compatible expert weights".into())
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {
    eprintln!("requires Apple Silicon");
}
