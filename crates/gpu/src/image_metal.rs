//! Optional Metal implementations for the existing image dispatch points.
const SOURCE: &str = concat!(
    include_str!("image.metal"),
    include_str!("klein.metal"),
    "\0"
);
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

/// Explicit mixed-precision pipeline. GEMM weights are output-major and
/// convolution weights use the existing 16-channel NHWC packing.
#[derive(Clone, Copy)]
pub enum Stage<'a> {
    /// Retain the input or its 1x1 output-major projection until Add.
    Save,
    Shortcut {
        weights: &'a [f32],
        bias: &'a [f32],
    },
    Add,
    Upsample,
    /// [3, heads, tokens, 128] pre-scaled QKV to token-major output.
    Attention128,
    MidFlash,
    Pointwise {
        weights: &'a [f32],
        bias: &'a [f32],
    },
    Norm {
        gain: &'a [f32],
        bias: &'a [f32],
        groups: usize,
    },
    Winograd {
        weights: &'a [f32],
        bias: &'a [f32],
        add: bool,
    },

    Dit {
        weights: &'a [f32],
        channels: usize,
    },
    Conv {
        weights: &'a [f32],
        bias: &'a [f32],
    },
    NormSilu {
        gain: &'a [f32],
        bias: &'a [f32],
        groups: usize,
    },
}
#[repr(C)]
struct RawStage {
    shape: [u32; 4],
    taps: u32,
    weights: *const f32,
    bias: *const f32,
}
unsafe extern "C" {
    fn oxe_image_plan(
        source: *const u8,
        stages: *const RawStage,
        count: usize,
        capacity: usize,
        compact: bool,
        replayable: bool,
    ) -> usize;
    fn oxe_image_free(plan: usize);
    fn oxe_image_batch(plan: usize, input: *const f32) -> bool;
    fn oxe_image_read(plan: usize, output: *mut f32);
}

pub fn batch(shape: [usize; 3], x: &[f32], stages: &[Stage<'_>]) -> Result<Vec<f32>, &'static str> {
    if shape.into_iter().try_fold(1usize, usize::checked_mul) != Some(x.len()) {
        return Err("invalid Metal input");
    }
    let mut plan = Batch::prepare(shape, stages, false, false)?;
    plan.run(x)?;
    plan.read()
}

/// Reusable input, weights and ping-pong scratch for a fixed stage sequence.
/// Compact storage rounds activations to FP16 between FP32 accumulations.
pub struct Batch {
    handle: usize,
    input: usize,
    output: usize,
    ready: bool,
}
impl Drop for Batch {
    fn drop(&mut self) {
        // SAFETY: this handle is owned uniquely and all submissions are synchronous.
        unsafe { oxe_image_free(self.handle) }
    }
}
impl Batch {
    pub fn new(
        shape: [usize; 3],
        stages: &[Stage<'_>],
        compact: bool,
    ) -> Result<Self, &'static str> {
        Self::prepare(shape, stages, compact, true)
    }
    fn prepare(
        [mut h, mut w, mut k]: [usize; 3],
        stages: &[Stage<'_>],
        compact: bool,
        replayable: bool,
    ) -> Result<Self, &'static str> {
        const INVALID: &str = "invalid Metal image batch";
        if !(1..=8192).contains(&h)
            || !(1..=131072).contains(&w)
            || !(1..=16384).contains(&k)
            || !(1..=128).contains(&stages.len())
        {
            return Err(INVALID);
        }
        let mut raw = Vec::with_capacity(stages.len());
        let input = h * w * k;
        let mut peak = input;
        let stride = if compact { 2 } else { 4 };
        let mut params = 0;
        let mut residual = None;
        let mut has_skip = false;
        for stage in stages {
            let special = match *stage {
                Stage::MidFlash if compact && k == 1536 && (h * w).is_multiple_of(8) => {
                    Some((7, 512, &[][..], None))
                }
                Stage::Save => Some((2, k, &[][..], None)),
                Stage::Shortcut { weights, bias }
                    if k.checked_mul(bias.len()) == Some(weights.len()) =>
                {
                    Some((3, bias.len(), weights, Some(bias)))
                }
                Stage::Add => Some((4, k, &[][..], None)),
                Stage::Attention128 if stages.len() == 1 && h == 1 && k.is_multiple_of(384) => {
                    Some((6, k / 3, &[][..], None))
                }
                Stage::Upsample => Some((5, k, &[][..], None)),
                _ => None,
            };
            if let Some((op, n, weights, bias)) = special {
                if !(1..=16384).contains(&n) {
                    return Err(INVALID);
                }
                match op {
                    6 | 7 => {}
                    2 | 3 if residual.is_none() => {
                        residual = Some((h, w, n));
                        has_skip = true;
                    }
                    4 if residual.take() == Some((h, w, k)) => {}
                    5 if residual.is_none() && h <= 4096 && w <= 65536 => {
                        h *= 2;
                        w *= 2;
                    }
                    _ => return Err(INVALID),
                }
                peak = peak.max(h * w * n);
                params += weights.len() + bias.map_or(0, <[f32]>::len);
                raw.push(RawStage {
                    shape: [h, w, k, n].map(|v| v as u32),
                    taps: op,
                    weights: weights.as_ptr(),
                    bias: bias.map_or(std::ptr::null(), <[f32]>::as_ptr),
                });
                if op == 6 || op == 7 {
                    k = n;
                }
                continue;
            }
            let (taps, n, groups, weights, bias) = match *stage {
                Stage::Pointwise { weights, bias }
                    if compact && (h * w).is_multiple_of(32) && bias.len().is_multiple_of(32) =>
                {
                    (8, bias.len(), 0, weights, Some(bias))
                }
                Stage::Norm { gain, bias, groups }
                    if groups > 0 && k.is_multiple_of(groups) && bias.len() == k =>
                {
                    (10, k, groups, gain, Some(bias))
                }
                Stage::Winograd { weights, bias, add }
                    if compact
                        && k <= 512
                        && k.is_multiple_of(32)
                        && bias.len() <= 512
                        && (h * w).is_multiple_of(16384)
                        && w.is_multiple_of(32)
                        && h.is_multiple_of(2)
                        && bias.len().is_multiple_of(32) =>
                {
                    if add && residual.take() != Some((h, w, bias.len())) {
                        return Err(INVALID);
                    }
                    (13 + usize::from(add), bias.len(), 0, weights, Some(bias))
                }
                Stage::Dit { weights, channels } => (1, channels, 0, weights, None),
                Stage::Conv { weights, bias } => (9, bias.len(), 0, weights, Some(bias)),
                Stage::NormSilu { gain, bias, groups }
                    if groups > 0 && k.is_multiple_of(groups) && bias.len() == k =>
                {
                    (0, k, groups, gain, Some(bias))
                }
                _ => return Err(INVALID),
            };
            if !(1..=16384).contains(&n)
                || (taps != 0 && !k.is_multiple_of(16))
                || (taps == 9 && n != 3 && !n.is_multiple_of(16))
                || weights.len()
                    != if taps == 0 || taps == 10 {
                        k
                    } else if taps == 9 || taps >= 13 {
                        9 * k * n.next_multiple_of(16)
                    } else {
                        k * n
                    }
            {
                return Err(INVALID);
            }
            peak = peak.max(h * w * n);
            params += weights.len() + bias.map_or(0, <[f32]>::len);
            raw.push(RawStage {
                shape: [h, w, k, if taps == 0 || taps == 10 { groups } else { n }]
                    .map(|v| v as u32),
                taps: taps as u32,
                weights: weights.as_ptr(),
                bias: bias.map_or(std::ptr::null(), <[f32]>::as_ptr),
            });
            k = n;
        }
        if residual.is_some() {
            return Err(INVALID);
        }
        let activations = if replayable {
            input + stages.len().min(2) * peak
        } else {
            2 * peak
        };
        let extra = if raw.iter().any(|s| s.taps >= 13) {
            128 << 20
        } else {
            0
        };
        let limit = if compact && has_skip {
            2048usize << 20
        } else {
            320 << 20
        };
        if (activations + usize::from(has_skip) * peak) * stride + params * 4 + extra > limit
            || peak * stride > 512 << 20
        {
            return Err("Metal image batch exceeds memory budget");
        }
        // SAFETY: all planes have checked lengths. The constructor copies parameters.
        let handle = unsafe {
            oxe_image_plan(
                SOURCE.as_ptr(),
                raw.as_ptr(),
                raw.len(),
                peak * stride,
                compact,
                replayable,
            )
        };
        if handle == 0 {
            return Err("Metal image plan failed");
        }
        Ok(Self {
            handle,
            input,
            output: h * w * k,
            ready: false,
        })
    }
    pub fn run(&mut self, x: &[f32]) -> Result<(), &'static str> {
        self.ready = false;
        if x.len() != self.input {
            return Err("invalid Metal input");
        }
        self.execute(x.as_ptr())
    }
    /// Reuse the last successful input without another host transfer.
    pub fn replay(&mut self) -> Result<(), &'static str> {
        if !self.ready {
            return Err("missing Metal input");
        }
        self.execute(std::ptr::null())
    }
    fn execute(&mut self, input: *const f32) -> Result<(), &'static str> {
        // SAFETY: run supplies a full slice, replay uses the retained input.
        self.ready = unsafe { oxe_image_batch(self.handle, input) };
        self.ready.then_some(()).ok_or("Metal image batch failed")
    }
    pub fn read(&self) -> Result<Vec<f32>, &'static str> {
        if !self.ready {
            return Err("missing Metal output");
        }
        let mut out = Vec::with_capacity(self.output);
        // SAFETY: the successful final stage initialized this exact number of
        // elements. The synchronous read copies every element into spare capacity.
        unsafe {
            oxe_image_read(self.handle, out.as_mut_ptr());
            out.set_len(self.output);
        }
        Ok(out)
    }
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

#[cfg(test)]
mod batch_tests {
    use super::*;
    #[test]
    fn invalid_branches_rejected_before_submission() {
        for ops in [
            &[Stage::Save][..],
            &[Stage::Add],
            &[Stage::Save, Stage::Save, Stage::Add],
            &[Stage::Save, Stage::Upsample, Stage::Add],
            &[Stage::Attention128],
        ] {
            assert!(Batch::new([8, 8, 16], ops, true).is_err());
        }
        assert!(Batch::new([8192, 8192, 128], &[Stage::Upsample], true).is_err());
    }

    #[test]
    fn reject_incomplete_stripes_and_malformed_mid_attention() {
        let w = vec![0.; 9 * 32 * 32];
        let conv = Stage::Winograd {
            weights: &w,
            bias: &[0.; 32],
            add: false,
        };
        assert!(Batch::new([64, 128, 32], &[conv], true).is_err());
        assert!(Batch::new([128, 128, 512], &[Stage::MidFlash], true).is_err());
        assert!(Batch::new([1, 7, 1536], &[Stage::MidFlash], true).is_err());
        assert!(Batch::new([1, 8, 1536], &[Stage::MidFlash], false).is_err());
    }

    #[test]
    #[ignore = "requires Metal"]
    fn pointwise_paired_stripes() {
        // Exercise a single pair and an odd number of pairs. Select from
        // both halves of the last pair and vary the bias across quadrants.
        for k in [16, 48] {
            let x: Vec<_> = (0..32 * k).map(|i| (i % 127) as f32).collect();
            let mut weights = vec![0.; 32 * k];
            let mut bias = [0.; 32];
            for (c, b) in bias.iter_mut().enumerate() {
                *b = c as f32;
                weights[c * k + k - 16 + c % 16] = 1.;
            }
            let mut plan = Batch::new(
                [4, 8, k],
                &[Stage::Pointwise {
                    weights: &weights,
                    bias: &bias,
                }],
                true,
            )
            .unwrap();
            plan.run(&x).unwrap();
            for (i, y) in plan.read().unwrap().into_iter().enumerate() {
                assert_eq!(y, x[(i / 32 + 1) * k - 16 + i % 16] + bias[i % 32]);
            }
        }
    }

    #[test]
    #[ignore = "requires Metal"]
    fn winograd_edges_and_stripe_reuse() {
        let mut w = vec![0.; 9 * 32 * 32];
        // Sample one pixel above and to the left in the matching channel.
        for c in 0..32 {
            w[(c / 16 * 9 * 32 + c) * 16 + c % 16] = 1.;
        }
        let mut plan = Batch::new(
            [256, 128, 32],
            &[
                Stage::Save,
                Stage::Winograd {
                    weights: &w,
                    bias: &[0.; 32],
                    add: true,
                },
            ],
            true,
        )
        .unwrap();
        let x: Vec<_> = (0..256 * 128 * 32).map(|i| (i % 97) as f32).collect();
        plan.run(&x).unwrap();
        for (i, y) in plan.read().unwrap().into_iter().enumerate() {
            let shifted = if i < 128 * 32 || i / 32 % 128 == 0 {
                0.
            } else {
                x[i - 129 * 32]
            };
            assert_eq!(y, x[i] + shifted);
        }
    }

    fn psnr(want: &[f32], got: &[f32]) -> f64 {
        assert_eq!(want.len(), got.len());
        let peak = want.iter().copied().map(f32::abs).fold(0., f32::max);
        let mse = want
            .iter()
            .zip(got)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / want.len() as f64;
        let db = 10. * (f64::from(peak).powi(2) / mse).log10();
        assert!(db >= 45., "PSNR {db}");
        db
    }
    #[test]
    #[ignore = "requires Apple GPU"]
    fn batch_parity() {
        let (h, w, k) = (11, 13, 32);
        let data = |n: usize| {
            (0..n)
                .map(|i| ((i * 31 % 997) as f32 - 498.) / 1024.)
                .collect::<Vec<_>>()
        };
        let x = data(h * w * k);
        let weights = data(9 * k * 80);
        let bias = data(80);
        let gain = vec![1.; k];
        let mut normalized = x.clone();
        for g in 0..4 {
            let group = || {
                x.chunks_exact(k)
                    .flat_map(|v| v[g * 8..][..8].iter().copied())
            };
            let mean = group().sum::<f32>() / (h * w * 8) as f32;
            let var = group().map(|v| (v - mean).powi(2)).sum::<f32>() / (h * w * 8) as f32;
            for p in normalized.chunks_exact_mut(k) {
                for (i, v) in p[g * 8..][..8].iter_mut().enumerate() {
                    let z = (*v - mean) / (var + 1e-6).sqrt() + bias[g * 8 + i];
                    *v = z / (1. + (-z).exp());
                }
            }
        }
        let mut expected = vec![0.; w * h * 80];
        assert!(conv(
            [h, w, k, 80],
            &normalized,
            &weights,
            &bias,
            &mut expected
        ));
        let result = batch(
            [h, w, k],
            &x,
            &[
                Stage::NormSilu {
                    gain: &gain,
                    bias: &bias[..k],
                    groups: 4,
                },
                Stage::Conv {
                    weights: &weights,
                    bias: &bias,
                },
            ],
        )
        .unwrap();
        eprintln!("Norm SiLU Conv PSNR {}", psnr(&expected, &result));
        let dit = batch(
            [h, w, k],
            &x,
            &[Stage::Dit {
                weights: &weights[..k * 80],
                channels: 80,
            }],
        )
        .unwrap();
        for (src, dst) in x.chunks_exact(k).zip(expected.as_chunks_mut::<80>().0) {
            for (out, row) in dst.iter_mut().zip(weights.chunks_exact(k)) {
                *out = src.iter().zip(row).map(|(x, y)| x * y).sum();
            }
        }
        eprintln!("DiT PSNR {}", psnr(&expected, &dit));
    }
    #[test]
    #[ignore = "requires Apple GPU"]
    fn vector_norm_matches_fused_groups() {
        // Repeat the same sixteen groups twice. Each half must have the
        // exact ordered reductions and FP16 rounding of the fused path.
        for k in [128, 256, 512] {
            let pixels = 128 * 129;
            let input: Vec<_> = (0..pixels * (k / 2))
                .map(|i| ((i * 73 % 997) as f32 - 498.) / 256.)
                .collect();
            let doubled: Vec<_> = input
                .chunks_exact(k / 2)
                .flat_map(|row| row.iter().chain(row).copied())
                .collect();
            for plain in [false, true] {
                let run = |channels, groups, x: &[f32]| {
                    let gain: Vec<_> = (0..channels).map(|i| (i % 16) as f32 / 8.).collect();
                    let bias: Vec<_> = (0..channels).map(|i| (i % 32) as f32 / 16. - 1.).collect();
                    let (gain, bias) = (&gain[..], &bias[..]);
                    let stage = if plain {
                        Stage::Norm { gain, bias, groups }
                    } else {
                        Stage::NormSilu { gain, bias, groups }
                    };
                    let mut plan = Batch::new([128, 129, channels], &[stage], true).unwrap();
                    plan.run(x).unwrap();
                    plan.read().unwrap()
                };
                let fused = run(k / 2, 16, &input);
                let split = run(k, 32, &doubled);
                for (row, reference) in split.chunks_exact(k).zip(fused.chunks_exact(k / 2)) {
                    for (i, value) in row.iter().enumerate() {
                        assert_eq!(value.to_bits(), reference[i % (k / 2)].to_bits());
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "requires Apple GPU"]
    fn large_tiles_and_failure_recovery() {
        let data = |n: usize| {
            (0..n)
                .map(|i| ((i * 73 % 127) as f32 - 63.) / 128.)
                .collect::<Vec<_>>()
        };
        let x = data(128 * 96);
        let weights = data(96 * 128);
        let expected = x
            .as_chunks::<96>()
            .0
            .iter()
            .flat_map(|row| {
                weights
                    .as_chunks::<96>()
                    .0
                    .iter()
                    .map(move |w| w.iter().zip(row).map(|(a, b)| a * b).sum::<f32>())
            })
            .collect::<Vec<_>>();
        for compact in [false, true] {
            let mut plan = Batch::new(
                [8, 16, 96],
                &[Stage::Dit {
                    weights: &weights,
                    channels: 128,
                }],
                compact,
            )
            .unwrap();
            assert!(plan.replay().is_err());
            plan.run(&x).unwrap();
            assert!(psnr(&expected, &plan.read().unwrap()) >= if compact { 45. } else { 70. });
            let mut bad = x.clone();
            bad[0] = f32::INFINITY;
            assert!(plan.run(&bad).is_err());
            assert!(plan.read().is_err());
            plan.run(&x).unwrap();
            plan.replay().unwrap();
            assert!(psnr(&expected, &plan.read().unwrap()) >= if compact { 45. } else { 70. });
        }
    }
    #[test]
    #[ignore = "requires Apple GPU and 1024-square activation buffers"]
    fn batch_roof() {
        batch_parity();
        let k = 16;
        let x: Vec<_> = (0..1024 * 1024 * k)
            .map(|i| ((i % 173) as f32 - 86.) / 100.)
            .collect();
        let weights: Vec<_> = (0..9 * k * k)
            .map(|i| ((i % 79) as f32 - 39.) / 256.)
            .collect();
        let bias = vec![0.1; k];
        for conv in [false, true] {
            let (w, b, stage) = if conv {
                (
                    &weights[..],
                    Some(&bias[..]),
                    Stage::Conv {
                        weights: &weights,
                        bias: &bias,
                    },
                )
            } else {
                (
                    &weights[..k * k],
                    None,
                    Stage::Dit {
                        weights: &weights[..k * k],
                        channels: k,
                    },
                )
            };
            let mut out = vec![0.; x.len()];
            let run = |input: &[f32], out: &mut [f32]| {
                // SAFETY: 1024² complete 16-channel rows fit the 320 MiB batch ceiling.
                assert!(unsafe {
                    oxe_image_run(
                        SOURCE.as_ptr(),
                        [1024, 1024, 16, 16].as_ptr(),
                        input.as_ptr(),
                        w.as_ptr(),
                        b.map_or(std::ptr::null(), <[f32]>::as_ptr),
                        out.as_mut_ptr(),
                        0,
                        0,
                    )
                });
            };
            let mut scratch = vec![0.; x.len()];
            for depth in [1, 3] {
                let stages = [stage; 3];
                let tiled = || batch([1024, 1024, k], &x, &stages[..depth]).unwrap();
                let mut baseline = |out: &mut [f32]| {
                    run(&x, out);
                    if depth == 3 {
                        run(out, &mut scratch);
                        run(&scratch, out);
                    }
                };
                baseline(&mut out);
                let db = psnr(&out, &tiled());
                for compact in [false, true] {
                    let mut plan = Batch::new([1024, 1024, k], &stages[..depth], compact).unwrap();
                    plan.run(&x).unwrap();
                    let start = std::time::Instant::now();
                    for _ in 0..20 {
                        plan.replay().unwrap();
                    }
                    let ms = start.elapsed().as_secs_f64() * 50.;
                    let parity = psnr(&out, &plan.read().unwrap());
                    assert!(parity >= if compact { 45. } else { 70. });
                    eprintln!("resident depth={depth} conv={conv} compact={compact} PSNR={parity:.2} ms={ms:.3}");
                }
                for fast in [false, true] {
                    let start = std::time::Instant::now();
                    for _ in 0..5 {
                        if fast {
                            std::hint::black_box(tiled());
                        } else {
                            baseline(&mut out);
                        }
                    }
                    eprintln!(
                        "1024x1024 depth={depth} conv={conv} tiled={fast} PSNR={db:.2} ms={:.3}",
                        start.elapsed().as_secs_f64() * 200.
                    );
                }
            }
        }
    }
}

unsafe extern "C" {
    fn oxe_klein_new(src: *const u8, doubles: u32, singles: u32, relaxed: bool) -> usize;
    fn oxe_klein_load(plan: usize, data: *const f32, n: usize) -> bool;
    fn oxe_klein_step(
        plan: usize,
        txt: *const f32,
        img: *const f32,
        pe: *const f32,
        mods: *const f32,
        out: *mut f32,
    ) -> bool;
    fn oxe_klein_delete(plan: usize);
    fn oxe_image_allocated(src: *const u8) -> u64;
}

/// Current device allocation, including other Metal clients in this process.
pub fn allocated_bytes() -> u64 {
    // SAFETY: static NUL-terminated shader source.
    unsafe { oxe_image_allocated(SOURCE.as_ptr()) }
}

/// Fixed-shape resident graph. Parameters are checked against the graph's
/// ordered list of tensor sizes before copying to persistent buffers.
pub struct KleinGraph(usize);
impl Drop for KleinGraph {
    fn drop(&mut self) {
        // SAFETY: unique ownership, all commands complete before step returns.
        unsafe { oxe_klein_delete(self.0) }
    }
}
impl KleinGraph {
    pub fn new(doubles: u32, singles: u32) -> Result<Self, String> {
        Self::for_mode(doubles, singles, "strict")
    }
    pub fn for_mode(doubles: u32, singles: u32, mode: &str) -> Result<Self, String> {
        let relaxed = matches!(mode, "fast" | "turbo");
        // SAFETY: static NUL-terminated source, native code bounds block counts.
        let handle = unsafe { oxe_klein_new(SOURCE.as_ptr(), doubles, singles, relaxed) };
        if handle == 0 {
            return Err("Metal Klein initialization failed".into());
        }
        Ok(Self(handle))
    }
    pub fn load(&mut self, x: &[f32]) -> Result<(), String> {
        // SAFETY: synchronous copy of the provided slice, validated by length.
        if !unsafe { oxe_klein_load(self.0, x.as_ptr(), x.len()) } {
            return Err("Metal Klein weight rejected".into());
        }
        Ok(())
    }
    pub fn step(
        &mut self,
        txt: &[f32],
        img: &[f32],
        pe: &[f32],
        mods: &[f32],
    ) -> Result<Vec<f32>, String> {
        if txt.len() != 512 * 7680
            || img.len() != 4096 * 128
            || pe.len() != 4608 * 256
            || mods.len() != 17 * 3072
        {
            return Err("invalid Metal Klein input".into());
        }
        let mut out = vec![0.; 4096 * 128];
        // SAFETY: fixed plane lengths checked above. No pointers survive this call.
        if !unsafe {
            oxe_klein_step(
                self.0,
                txt.as_ptr(),
                img.as_ptr(),
                pe.as_ptr(),
                mods.as_ptr(),
                out.as_mut_ptr(),
            )
        } || out.iter().any(|v| !v.is_finite())
        {
            return Err("Metal Klein execution failed".into());
        }
        Ok(out)
    }
}

#[test]
#[ignore = "requires an Apple GPU and resident allocation headroom"]
fn klein_precision_pipeline_creation() {
    // Alternate precision to exercise pipeline cache isolation in one process.
    for mode in ["strict", "fast", "strict", "turbo", "strict"] {
        let graph = KleinGraph::for_mode(1, 1, mode).unwrap();
        drop(graph);
    }
}
