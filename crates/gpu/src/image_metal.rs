//! Optional Metal implementations for the existing image dispatch points.
unsafe extern "C" {
    fn oxe_image_run(
        source: *const u8,
        shape: *const u32,
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        out: *mut f32,
    ) -> bool;
}

pub fn forced() -> bool {
    std::env::var("OXE_METAL").as_deref() == Ok("on")
}

fn submit(shape: [u32; 4], x: &[f32], w: &[f32], bias: Option<&[f32]>, out: &mut [f32]) -> bool {
    const SOURCE: &str = concat!(include_str!("image.metal"), "\0");
    let [h, width, k, n] = shape.map(|v| v as usize);
    if !(1..=8192).contains(&h)
        || !(1..=131072).contains(&width)
        || !(1..=16384).contains(&k)
        || !(1..=16384).contains(&n)
    {
        return false;
    }
    let m = h * width;
    let (taps, limit) = if let Some(b) = bias {
        if b.len() != n || n > 512 || !n.is_multiple_of(16) {
            return false;
        }
        (9, 80 << 20)
    } else {
        if !(m | k | n).is_multiple_of(8) {
            return false;
        }
        (1, 320 << 20)
    };
    if x.len() != m * k
        || w.len() != taps * k * n
        || out.len() != m * n
        || (x.len() + w.len() + out.len() + n) * 4 > limit
    {
        return false;
    }
    // SAFETY: complete validated tiles, bounded allocation sizes and
    // synchronous lifetime. A null bias selects the matrix kernel.
    unsafe {
        oxe_image_run(
            SOURCE.as_ptr(),
            shape.as_ptr(),
            x.as_ptr(),
            w.as_ptr(),
            bias.map_or(std::ptr::null(), |b| b.as_ptr()),
            out.as_mut_ptr(),
        )
    }
}

pub(super) fn conv(shape: [usize; 4], x: &[f32], w: &[f32], bias: &[f32], out: &mut [f32]) -> bool {
    if shape.iter().any(|&d| d > 8192) {
        return false;
    }
    submit(shape.map(|v| v as u32), x, w, Some(bias), out)
}

/// Accelerated DiT only. Matrix instructions may reassociate float sums.
pub fn project(x: &[f32], weights: &[f32], k: usize, n: usize) -> Option<Vec<f32>> {
    if !forced()
        || !(8..=16384).contains(&k)
        || !(8..=16384).contains(&n)
        || !x.len().is_multiple_of(k)
        || weights.len() != k * n
    {
        return None;
    }
    let m = x.len() / k;
    if !(256..=131072).contains(&m)
        || !((m | k | n).is_multiple_of(8))
        || (x.len() + weights.len() + m * n + n) * 4 > 320 << 20
    {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(m * n).ok()?;
    out.resize(m * n, 0.);
    if submit(
        [1, m as u32, k as u32, n as u32],
        x,
        weights,
        None,
        &mut out,
    ) && out.iter().all(|v| v.is_finite())
    {
        Some(out)
    } else {
        None
    }
}

/// Chunk both token rows and output channels. Include the extra n floats
/// reserved by submit in the 320 MiB limit, even for bias-free dispatch.
pub fn project_chunked(x: &[f32], weights: &[f32], k: usize, n: usize) -> Option<Vec<f32>> {
    if !forced()
        || !(8..=16384).contains(&k)
        || !(8..=65536).contains(&n)
        || !(k | n).is_multiple_of(8)
        || !x.len().is_multiple_of(k)
        || weights.len() != n * k
    {
        return None;
    }
    let m = x.len() / k;
    // The declarative runner admits 4096 image patches plus 1024 text tokens.
    if !(256..=5120).contains(&m) {
        return None;
    }
    let mut out = Vec::new();
    out.try_reserve_exact(m * n).ok()?;
    out.resize(m * n, 0.);
    for (input, output) in x.chunks(1024 * k).zip(out.chunks_mut(1024 * n)) {
        let rows = (input.len() / k).max(256).next_multiple_of(8);
        let mut padded;
        let input = if input.len() == rows * k {
            input
        } else {
            padded = input.to_vec();
            padded.resize(rows * k, 0.);
            &padded
        };
        let channels = (((320 << 20) / 4 - rows * k) / (k + rows + 1)).min(16384) / 8 * 8;
        for (index, w) in weights.chunks(channels * k).enumerate() {
            let width = w.len() / k;
            let panel = project(input, w, k, width)?;
            for (dst, src) in output.chunks_exact_mut(n).zip(panel.chunks_exact(width)) {
                dst[index * channels..][..width].copy_from_slice(src);
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires Apple GPU"]
    fn image_parity() {
        let data = |n: usize| {
            (0..n)
                .map(|i| ((i * 31 % 67) as f32 - 33.) / 37.)
                .collect::<Vec<_>>()
        };
        let (h, width, k, n) = (16, 16, 64, 32);
        let x = data(h * width * k);
        let w = data(9 * k * n);
        let bias = data(n);
        let mut out = vec![0.; h * width * n];
        assert!(conv([h, width, k, n], &x, &w, &bias, &mut out));
        for pixel in 0..h * width {
            for c in 0..n {
                let mut acc = bias[c];
                for tap in 0..9 {
                    let y = (pixel / width + tap / 3).wrapping_sub(1);
                    let col = (pixel % width + tap % 3).wrapping_sub(1);
                    if y >= h || col >= width {
                        continue;
                    }
                    for i in 0..k {
                        acc = x[(y * width + col) * k + i]
                            .mul_add(w[((c / 16 * 9 + tap) * k + i) * 16 + c % 16], acc);
                    }
                }
                assert_eq!(acc.to_bits(), out[pixel * n + c].to_bits());
            }
        }
        assert!(submit([1, 256, 64, 32], &x, &w[..k * n], None, &mut out));
        let mut error = 0f32;
        for (a, row) in x.chunks_exact(k).zip(out.chunks_exact(n)) {
            for (b, &actual) in w.chunks_exact(k).zip(row) {
                let expected = a.iter().zip(b).fold(0f32, |s, (u, v)| u.mul_add(*v, s));
                assert!(actual.is_finite());
                error = error.max((expected - actual).abs());
            }
        }
        eprintln!("DiT max absolute difference {error}");
        assert!(error < 1e-4);
    }
}
