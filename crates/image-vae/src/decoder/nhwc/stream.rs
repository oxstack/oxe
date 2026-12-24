//! Spill large NHWC feature maps to anonymous disk files. Only the
//! current bands and whole-frame row sums are resident. Never spill to tmpfs.
use super::*;
#[cfg(not(target_os = "macos"))]
use rustix::fs::{fadvise, Advice};
use std::{fs::File, io, os::unix::fs::FileExt};

const ROWS: usize = 16;
struct Plane {
    file: File,
    h: usize,
    w: usize,
    c: usize,
}

// A plane can be read several times, including overlapping halo rows.
// Keep it hot through the last consumer. Scratch never needs durability.
impl Drop for Plane {
    fn drop(&mut self) {
        #[cfg(not(target_os = "macos"))]
        let _ = fadvise(&self.file, 0, None, Advice::DontNeed);
    }
}

// The input already includes the source halo and uses whole-frame
// normalization. Quantization is local to each pixel and channel group.
fn band_conv(conv: &Conv, x: &F, up: bool, cx: &Ctx) -> F {
    if cx.int8 && i8_ok(conv, x.w) {
        let q = quantize(x, None, cx);
        let out = conv_i8(conv, &q, up, None, cx);
        q.release(cx);
        out
    } else {
        conv_f32(conv, x, up, None, cx)
    }
}

impl Plane {
    fn new(h: usize, w: usize, c: usize) -> io::Result<Self> {
        let dir = std::env::var_os("XDG_CACHE_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME").map(|s| std::path::PathBuf::from(s).join(".cache"))
            })
            .unwrap_or_else(|| "/var/tmp".into());
        std::fs::create_dir_all(&dir)?;
        let file = tempfile::tempfile_in(dir)?;
        #[cfg(target_os = "linux")]
        if matches!(rustix::fs::fstatfs(&file)?.f_type, 0x01021994 | 0x858458f6) {
            return Err(io::Error::other(
                "large VAE needs disk-backed cache storage",
            ));
        }
        Ok(Self { file, h, w, c })
    }
    fn write(&self, y: usize, data: &[f32]) -> io::Result<()> {
        let offset = (y * self.w * self.c * 4) as u64;
        let bytes = bytemuck::cast_slice(data);
        self.file.write_all_at(bytes, offset)
    }
    fn rows(&self, lo: usize, hi: usize) -> io::Result<F> {
        let mut d = vec![0f32; (hi - lo) * self.w * self.c];
        self.file.read_exact_at(
            bytemuck::cast_slice_mut(&mut d),
            (lo * self.w * self.c * 4) as u64,
        )?;
        Ok(F {
            h: hi - lo,
            w: self.w,
            c: self.c,
            d,
        })
    }
    fn bands(&self) -> impl Iterator<Item = (usize, usize)> {
        let h = self.h;
        (0..h).step_by(ROWS).map(move |y| (y, (y + ROWS).min(h)))
    }
    fn coefficients(&self, norm: &Norm, cx: &Ctx) -> io::Result<GnCoef> {
        let mut sums = Vec::with_capacity(self.h * 2 * self.c);
        for (y, end) in self.bands() {
            cx.par.check()?;
            sums.extend(gn_rows(&self.rows(y, end)?, cx));
        }
        Ok(gn_reduce(&sums, self.h, self.w, self.c, norm, cx.groups))
    }
    fn normalized_conv(
        &self,
        y: usize,
        end: usize,
        co: &GnCoef,
        conv: &Conv,
        cx: &Ctx,
    ) -> io::Result<F> {
        let lo = y.saturating_sub(1);
        let x = self.rows(lo, (end + 1).min(self.h))?;
        let a = apply_global(&x, co, true, cx, Instant::now());
        let b = band_conv(conv, &a, false, cx);
        Ok(band_copy(&b, y - lo, end - lo))
    }
    // Generate an upsampled view with a source halo, retaining exactly
    // the requested output interval even for odd halo endpoints.
    fn view(&self, up: Option<&Conv>, y: usize, end: usize, cx: &Ctx) -> io::Result<F> {
        let Some(conv) = up else {
            return self.rows(y, end);
        };
        let lo = (y / 2).saturating_sub(1);
        let x = self.rows(lo, (end.div_ceil(2) + 1).min(self.h))?;
        let b = band_conv(conv, &x, true, cx);
        Ok(band_copy(&b, y - 2 * lo, end - 2 * lo))
    }
    fn block(self, up: Option<&Conv>, b: &ResBlock, cx: &Ctx) -> io::Result<Self> {
        let s = if up.is_some() { 2 } else { 1 };
        let (h, w) = (self.h * s, self.w * s);
        let hidden = Self::new(h, w, b.conv1.cout)?;
        let residual = Self::new(h, w, b.conv2.cout)?;
        let mut sums = Vec::with_capacity(h * 2 * b.conv1.cin);
        for (y, end) in hidden.bands() {
            cx.par.check()?;
            let x = self.view(up, y, end, cx)?;
            sums.extend(gn_rows(&x, cx));
        }
        let co = gn_reduce(&sums, h, w, b.conv1.cin, &b.norm1, cx.groups);
        for (y, end) in hidden.bands() {
            cx.par.check()?;
            let lo = y.saturating_sub(1);
            let x = self.view(up, lo, (end + 1).min(h), cx)?;
            let a = apply_global(&x, &co, true, cx, Instant::now());
            let branch = band_conv(&b.conv1, &a, false, cx);
            let skip = if let Some(sc) = &b.shortcut {
                conv_f32(sc, &x, false, None, cx)
            } else {
                x
            };
            for (dst, src) in [(&hidden, branch), (&residual, skip)] {
                let pitch = w * dst.c;
                dst.write(y, &src.data()[(y - lo) * pitch..(end - lo) * pitch])?;
            }
        }
        drop(self);
        let co = hidden.coefficients(&b.norm2, cx)?;
        for (y, end) in hidden.bands() {
            cx.par.check()?;
            let a = hidden.normalized_conv(y, end, &co, &b.conv2, cx)?;
            let mut skip = residual.rows(y, end)?;
            for (v, r) in skip.d.iter_mut().zip(a.data()) {
                *v += r;
            }
            residual.write(y, skip.data())?;
        }
        Ok(residual)
    }
}

pub(super) fn finish(dec: &VaeDecoder, x: F, cx: &Ctx) -> io::Result<Vec<f32>> {
    let mut plane = Plane::new(x.h, x.w, x.c)?;
    for (y, end) in plane.bands() {
        cx.par.check()?;
        plane.write(y, &x.data()[y * x.w * x.c..end * x.w * x.c])?;
    }
    drop(x);
    for levels in dec.up.windows(2) {
        let mut up = levels[0].upsample.as_ref();
        for block in &levels[1].blocks {
            plane = plane.block(up.take(), block, cx)?;
        }
    }
    let co = plane.coefficients(&dec.norm_out, cx)?;
    let n = plane.h * plane.w;
    let mut out = vec![0.; n * dec.conv_out.cout];
    for (y, end) in plane.bands() {
        cx.par.check()?;
        let band = plane.normalized_conv(y, end, &co, &dec.conv_out, cx)?;
        // Each task owns one contiguous output row in one channel.
        let rows: Vec<_> = out
            .chunks_exact_mut(n)
            .flat_map(|channel| channel[y * plane.w..end * plane.w].chunks_exact_mut(plane.w))
            .map(std::sync::Mutex::new)
            .collect();
        let height = end - y;
        let pitch = plane.w * band.c;
        cx.par.run(rows.len(), &|i| {
            let channel = i / height;
            let start = (i % height) * pitch;
            let src = &band.data()[start..start + pitch];
            let mut dst = rows[i].lock().unwrap();
            for (v, pixel) in dst.iter_mut().zip(src.chunks_exact(band.c)) {
                *v = pixel[channel];
            }
        });
    }
    cx.par.check()?;
    Ok(out)
}

#[test]
#[ignore = "requires disk-backed cache and Vulkan"]
fn wide_halos() {
    let cx = Ctx::new(8, 32, false, false);
    let make = |i, o, k| {
        Conv::new(
            (0..i * o * k * k)
                .map(|p| (p as f32).sin() * 0.001)
                .collect(),
            vec![0.01; o],
            o,
            i,
            k,
        )
    };
    let norm = |c| Norm {
        w: vec![1.; c],
        b: vec![0.; c],
    };
    let up = make(256, 256, 3);
    let b = ResBlock {
        norm1: norm(256),
        norm2: norm(128),
        conv1: make(256, 128, 3),
        conv2: make(128, 128, 3),
        shortcut: Some(make(256, 128, 1)),
    };
    let input = F {
        h: 19,
        w: 2048,
        c: 256,
        d: (0..19 * 2048 * 256).map(|i| (i as f32).sin()).collect(),
    };
    let plane = Plane::new(input.h, input.w, input.c).unwrap();
    plane.write(0, input.data()).unwrap();
    let expected = resblock(&b, upsample_conv(&up, input, &cx).unwrap(), &cx).unwrap();
    cx.gpu.replace(Some(Default::default()));
    let out = plane.block(Some(&up), &b, &cx).unwrap();
    assert!(cx.gpu.take().unwrap().calls > 0);
    for (y, end) in out.bands() {
        let a = out.rows(y, end).unwrap();
        let reference = &expected.data()[y * out.w * out.c..end * out.w * out.c];
        assert!(a.data() == reference, "different band {y}..{end}");
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn packed_halo_matches_full_frame() {
    if !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    let cx = Ctx::new(3, 32, true, false);
    let c = Conv::new(
        (0..64 * 64 * 9).map(|i| (i as f32).sin() * 0.01).collect(),
        vec![0.01; 64],
        64,
        64,
        3,
    );
    let x = F {
        h: 19,
        w: 24,
        c: 64,
        d: (0..19 * 24 * 64).map(|i| (i as f32).cos()).collect(),
    };
    let plane = Plane::new(x.h, x.w, x.c).unwrap();
    plane.write(0, x.data()).unwrap();
    let expected = upsample_conv(&c, x, &cx).unwrap();
    for (lo, hi) in [(0, 17), (15, 34), (31, 38)] {
        let band = plane.view(Some(&c), lo, hi, &cx).unwrap();
        assert_eq!(band.data(), &expected.data()[lo * 48 * 64..hi * 48 * 64]);
    }
}

#[cfg(target_arch = "aarch64")]
#[test]
fn in_memory_bands_match_full_plane() {
    if !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    let cx = Ctx::new(3, 32, true, false);
    let conv = Conv::new(
        (0..64 * 64 * 9).map(|i| (i as f32).sin() * 0.01).collect(),
        vec![0.01; 64],
        64,
        64,
        3,
    );
    let norm = Norm {
        w: vec![1.; 64],
        b: vec![0.; 64],
    };
    for h in [128, 129, 147] {
        let make = || F {
            h,
            w: 24,
            c: 64,
            d: (0..h * 24 * 64).map(|i| (i as f32).cos()).collect(),
        };
        let residual = make();
        let q = quantize(&make(), Some(&norm), &cx);
        let expected = conv_i8(&conv, &q, false, Some(&residual), &cx);
        for owned in [false, true] {
            let actual = packed_bands(&mut make(), owned, &norm, &conv, Some(&residual), &cx);
            assert!(expected.data() == actual.data());
        }
    }
}

#[test]
fn spilled_decode_matches_full_frame_bits() {
    let (dec, z) = crate::decoder::synthetic_decoder(64);
    let reference = dec.decode_cpu(&z, 128, 4, 4, 1).unwrap();
    let (actual, _) = dec
        .decode_nhwc(
            &z,
            128,
            4,
            4,
            4,
            DecodeOptions {
                hmx: None,
                winograd: false,
                int8: false,
                vulkan: false,
                stream: true,
            },
        )
        .unwrap();
    assert!(actual
        .iter()
        .map(|x| x.to_bits())
        .eq(reference.iter().map(|x| x.to_bits())));
}
