//! Optional Metal implementations for the existing image dispatch points.
const SOURCE: &str = concat!(include_str!("image.metal"), "\0");
unsafe extern "C" {
    fn oxe_image_prepare(source: *const u8, w: *const f32, bytes: usize) -> usize;
    fn oxe_image_release(handle: usize);
    fn oxe_image_run(
        source: *const u8,
        shape: *const u32,
        x: *const f32,
        w: *const f32,
        bias: *const f32,
        out: *mut f32,
        handle: usize,
        offset: usize,
    ) -> bool;
}

pub fn forced() -> bool {
    std::env::var("OXE_METAL").as_deref() == Ok("on")
}

fn submit(shape: [u32; 4], x: &[f32], w: &[f32], bias: Option<&[f32]>, out: &mut [f32]) -> bool {
    dispatch(shape, x, w, bias, out, None)
}

struct Resident(usize, usize);
impl Drop for Resident {
    fn drop(&mut self) {
        // SAFETY: each nonzero retained ARC handle has one owner.
        unsafe { oxe_image_release(self.0) }
    }
}

fn dispatch(
    shape: [u32; 4],
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    resident: Option<(&Resident, usize)>,
) -> bool {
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
    let (handle, offset) = match resident {
        Some((r, start)) if start <= r.1 && taps * k * n <= r.1 - start => (r.0, start * 4),
        Some(_) => return false,
        None if w.len() == taps * k * n => (0, 0),
        None => return false,
    };
    if x.len() != m * k
        || out.len() != m * n
        || (x.len() + taps * k * n + out.len() + n) * 4 > limit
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
            handle,
            offset,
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

/// Immutable buffers owned by one checkpoint. Keep a stable subset across
/// cyclic layer scans. Dropping the cache releases every retained buffer.
#[derive(Default)]
pub struct WeightCache {
    buffers: std::collections::HashMap<String, Resident>,
    bytes: usize,
}
impl WeightCache {
    pub fn project(
        &mut self,
        name: &str,
        x: &[f32],
        k: usize,
        n: usize,
        load: impl FnOnce() -> Result<Vec<f32>, String>,
    ) -> Result<Option<Vec<f32>>, String> {
        if !(8..=16384).contains(&k)
            || !(8..=65536).contains(&n)
            || !(k | n).is_multiple_of(8)
            || !x.len().is_multiple_of(k)
            || !(256..=5120).contains(&(x.len() / k))
        {
            return Ok(None);
        }
        if let Some(r) = self.buffers.get(name) {
            return Ok(chunked(x, &[], k, n, Some(r)));
        }
        let w = load()?;
        if w.len() != k * n {
            return Err("invalid Metal matrix".into());
        }
        let bytes = w.len() * 4;
        if bytes <= (1 << 30) - self.bytes {
            // SAFETY: newBufferWithBytes copies the complete validated slice synchronously.
            let handle = unsafe { oxe_image_prepare(SOURCE.as_ptr(), w.as_ptr(), bytes) };
            if handle != 0 {
                self.bytes += bytes;
                let r = self
                    .buffers
                    .entry(name.into())
                    .or_insert(Resident(handle, w.len()));
                return Ok(chunked(x, &[], k, n, Some(r)));
            }
        }
        Ok(chunked(x, &w, k, n, None))
    }
}

pub fn project_chunked(x: &[f32], weights: &[f32], k: usize, n: usize) -> Option<Vec<f32>> {
    if !forced() {
        return None;
    }
    chunked(x, weights, k, n, None)
}
fn chunked(
    x: &[f32],
    weights: &[f32],
    k: usize,
    n: usize,
    resident: Option<&Resident>,
) -> Option<Vec<f32>> {
    if !(8..=16384).contains(&k)
        || !(8..=65536).contains(&n)
        || !(k | n).is_multiple_of(8)
        || !x.len().is_multiple_of(k)
        || resident.map_or(weights.len(), |r| r.1) != n * k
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
        for start in (0..n).step_by(channels) {
            let width = channels.min(n - start);
            let w = if resident.is_some() {
                &[][..]
            } else {
                &weights[start * k..(start + width) * k]
            };
            let mut panel = vec![0.; rows * width];
            if !dispatch(
                [1, rows as u32, k as u32, width as u32],
                input,
                w,
                None,
                &mut panel,
                resident.map(|r| (r, start * k)),
            ) || !panel.iter().all(|v| v.is_finite())
            {
                return None;
            }
            for (dst, src) in output.chunks_exact_mut(n).zip(panel.chunks_exact(width)) {
                dst[start..][..width].copy_from_slice(src);
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resident_reuse() {
        let mut cache = WeightCache::default();
        let input = vec![1.; 256 * 128];
        let first = cache
            .project("p", &input, 128, 32, || Ok(vec![0.25; 128 * 32]))
            .unwrap();
        if cache.bytes != 0 {
            let second = cache
                .project("p", &input, 128, 32, || panic!("resident tensor reloaded"))
                .unwrap();
            assert_eq!(first, second);
            if let Some(panel) = second {
                assert_eq!(panel, vec![32.; 256 * 32])
            }
        }
    }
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
