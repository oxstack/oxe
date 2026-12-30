use super::{Manifest, Result, Rgb};
use image::{imageops::FilterType, RgbImage};

const PIXELS: u32 = 4096 * 4096;
pub(super) const SOURCE_SIDE: u32 = 8192;
// Keep one restored RGB PNG including base64 below the client's 80 MiB limit.
const SOURCE_PIXELS: u32 = 20_000_000;
const PRESETS: [(&str, (u32, u32)); 7] = [
    ("1:1", (1024, 1024)),
    ("16:9", (1280, 720)),
    ("9:16", (720, 1280)),
    ("4:5", (896, 1120)),
    ("5:4", (1120, 896)),
    ("3:2", (1248, 832)),
    ("21:9", (1456, 624)),
];

#[derive(serde::Serialize)]
pub(super) struct StepDefaults {
    strict: usize,
    fast: usize,
    turbo: usize,
}

impl StepDefaults {
    pub(super) fn for_mode(&self, mode: &str) -> usize {
        match mode {
            "fast" => self.fast,
            "turbo" => self.turbo,
            _ => self.strict,
        }
    }
}

pub(super) const IDEOGRAM_STEPS: StepDefaults = StepDefaults {
    strict: 12,
    fast: 12,
    turbo: 6,
};
pub(super) const KLEIN_STEPS: StepDefaults = StepDefaults {
    strict: 4,
    fast: 4,
    turbo: 3,
};
pub(super) const IDEOGRAM_FAST_SIZE: (usize, usize) = (512, 512);
pub(super) const IDEOGRAM_FAST_STEPS: usize = 8;
pub(super) const IDEOGRAM_QUALITY_STEPS: [(&str, usize); 5] = [
    ("low", 6),
    ("medium", 8),
    ("standard", 8),
    ("high", 12),
    ("hd", 12),
];

pub fn capabilities(manifest: &Manifest) -> serde_json::Value {
    let edit = matches!(manifest, Manifest::Ideogram { .. });
    let declarative = manifest.is_declarative();
    let mut presets = vec!["auto"];
    presets.extend(PRESETS.map(|(name, _)| name));
    if !declarative {
        presets.extend(["2k", "4k"]);
    }
    // With the 4096-patch cap and 6:1 ratio, 2496 x 416 is the widest
    // declarative grid. The next width would require at least 432 rows.
    let mut caps = serde_json::json!({
        "image_generation":true,"magic_prompt":edit, "edit":edit, "max_references":if edit {4} else {0},
        "magic_prompt_ready":false, "supports_caption_object":edit, "streaming":true, "max_images":4,
        "mask_modes":if edit {vec!["alpha","luma"]} else {vec![]},
        "mask_polarity":if edit {Some("alpha: transparent edits, opaque keeps. luma: white edits, black keeps. Intermediate values blend.")} else {None},
        "output_formats":["png","jpeg"],
        "step_limits":{"strict":if edit {[IDEOGRAM_STEPS.strict; 2]} else {[1,32]}, "fast":[1,32],"turbo":if declarative {None} else {Some([1,32])}},
        "max_side":if declarative {2496} else {4096},
        "max_pixels":if declarative {1024*1024} else {PIXELS}, "presets":presets
    });
    if edit {
        let (width, height) = IDEOGRAM_FAST_SIZE;
        caps["step_defaults"] = serde_json::json!(IDEOGRAM_STEPS);
        caps["step_overrides"] = serde_json::json!([{
            "mode": "fast", "operation": "generation", "size": format!("{width}x{height}"),
            "steps": IDEOGRAM_FAST_STEPS
        }]);
        caps["quality_steps"] = serde_json::json!(IDEOGRAM_QUALITY_STEPS
            .into_iter()
            .collect::<std::collections::BTreeMap<_, _>>());
    } else if matches!(manifest, Manifest::Klein { .. }) {
        caps["step_defaults"] = serde_json::json!(KLEIN_STEPS);
    }
    caps
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ReferenceGeometry {
    pub original: (u32, u32),
    pub encoded: (u32, u32),
    pub tokens: usize,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct OutputGeometry {
    pub inference: (u32, u32),
    pub delivered: (u32, u32),
    pub restore_original_size: bool,
}

fn valid((w, h): (u32, u32)) -> bool {
    w.min(h) >= 256 && w.max(h) <= 4096 && w.max(h) <= 6 * w.min(h)
}

impl ReferenceGeometry {
    pub fn new(original: (u32, u32)) -> Result<Self> {
        let (w, h) = original;
        if w.max(h) > SOURCE_SIDE || w.min(h) == 0 || w * h > SOURCE_PIXELS {
            return Err("reference exceeds decoder limits".into());
        }
        let scale = (f64::from(PIXELS) / f64::from(w * h))
            .sqrt()
            .min(4096. / f64::from(w.max(h)))
            .min(1.);
        let snap = |side| (f64::from(side) * scale) as u32 / 32 * 32;
        let encoded = (snap(w), snap(h));
        if !valid(encoded) {
            return Err("snapped reference must be 256..4096 per side and at most 6:1".into());
        }
        Ok(Self {
            original,
            encoded,
            tokens: ((encoded.0 / 32) * (encoded.1 / 32)) as usize,
        })
    }
}

pub(super) fn reference_rows(refs: impl IntoIterator<Item = ReferenceGeometry>) -> Result<u32> {
    let rows: usize = refs.into_iter().map(|r| r.tokens).sum();
    if rows > 20480 {
        return Err("too many reference tokens".into());
    }
    Ok(rows as u32)
}

fn pair(s: &str, separator: char) -> Result<(u32, u32)> {
    let (w, h) = s.split_once(separator).ok_or("invalid size")?;
    Ok((
        w.parse().map_err(|_| "invalid width")?,
        h.parse().map_err(|_| "invalid height")?,
    ))
}

fn ratio(s: &str) -> Result<(u32, u32)> {
    let (a, b) = pair(s, ':')?;
    if a.min(b) == 0 || a.max(b) > a.min(b).saturating_mul(6) {
        return Err("invalid aspect ratio".into());
    }
    for (_, (w, h)) in PRESETS {
        if u64::from(a) * u64::from(h) == u64::from(b) * u64::from(w) {
            return Ok((w, h));
        }
    }
    // Fit a megapixel in 16-pixel patches. Clamp near the 6:1 boundary.
    let r = f64::from(a.max(b)) / f64::from(a.min(b));
    let short = (64. / r.sqrt()).floor() as u32;
    let long = ((64. * r.sqrt()).floor() as u32).min(6 * short);
    Ok(if a > b {
        (16 * long, 16 * short)
    } else {
        (16 * short, 16 * long)
    })
}

impl OutputGeometry {
    pub fn new(size: Option<&str>, first: Option<ReferenceGeometry>) -> Result<Self> {
        let auto = matches!(size, None | Some("auto"));
        let inference = match size.unwrap_or("auto") {
            "auto" => first.map_or((512, 512), |r| r.encoded),
            "2k" | "2K" => (2048, 2048),
            "4k" | "4K" => (4096, 4096),
            s if s.contains(':') => ratio(s)?,
            s => pair(s, 'x')?,
        };
        if !valid(inference) || inference.0 % 16 != 0 || inference.1 % 16 != 0 {
            return Err(
                "size must be 256..4096 per side, divisible by 16, aspect ratio at most 6:1".into(),
            );
        }
        let delivered = first.filter(|_| auto).map_or(inference, |r| r.original);
        Ok(Self {
            inference,
            delivered,
            restore_original_size: delivered != inference,
        })
    }
}

pub(super) fn resize(rgb: Rgb, (w, h): (u32, u32)) -> Rgb {
    if (rgb.width, rgb.height) == (w as usize, h as usize) {
        return rgb;
    }
    let src = RgbImage::from_raw(rgb.width as u32, rgb.height as u32, rgb.data).expect("RGB plane");
    Rgb {
        width: w as usize,
        height: h as usize,
        data: image::imageops::resize(&src, w, h, FilterType::CatmullRom).into_raw(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_restores_first_reference_only() {
        for (src, grid) in [
            ((1000, 750), (992, 736)),
            ((1920, 1080), (1920, 1056)),
            ((4400, 4400), (4096, 4096)),
            ((5120, 3200), (4096, 2560)),
            ((6000, 3000), (4096, 2048)),
        ] {
            let g = ReferenceGeometry::new(src).unwrap();
            assert_eq!(g.encoded, grid);
            for size in [None, Some("auto")] {
                let out = OutputGeometry::new(size, Some(g)).unwrap();
                assert_eq!(out.inference, grid);
                assert_eq!(out.delivered, src);
                assert!(out.restore_original_size);
            }
            assert!(
                !OutputGeometry::new(Some("1:1"), Some(g))
                    .unwrap()
                    .restore_original_size
            );
            if src.0 <= 1920 {
                let rgb = resize(
                    Rgb {
                        width: grid.0 as usize,
                        height: grid.1 as usize,
                        data: vec![17; (grid.0 * grid.1 * 3) as usize],
                    },
                    src,
                );
                assert_eq!((rgb.width as u32, rgb.height as u32), src);
            }
        }
        assert!(ReferenceGeometry::new((1568, 287)).is_err());
        assert!(ReferenceGeometry::new((8192, 8192)).is_err());
    }

    #[test]
    fn aligned_strict_pixels_are_untouched() {
        for side in [512, 1024] {
            let g = ReferenceGeometry::new((side, side)).unwrap();
            let out = OutputGeometry::new(None, Some(g)).unwrap();
            assert!(!out.restore_original_size);
            let data: Vec<_> = (0..side * side * 3).map(|i| i as u8).collect();
            let ptr = data.as_ptr();
            let img = resize(
                Rgb {
                    width: side as usize,
                    height: side as usize,
                    data: data.clone(),
                },
                g.encoded,
            );
            assert_eq!(img.data, data);
            let same = resize(
                Rgb {
                    width: side as usize,
                    height: side as usize,
                    data,
                },
                out.delivered,
            );
            assert_eq!(same.data.as_ptr(), ptr);
        }
    }

    #[test]
    fn combined_patch_limit() {
        let grid = |w: u32, h: u32| ReferenceGeometry::new((w * 32, h * 32)).unwrap();
        assert_eq!(reference_rows([grid(128, 128), grid(64, 64)]), Ok(20480));
        assert!(reference_rows([grid(128, 128), grid(8, 8), grid(37, 109)]).is_err());
    }
    #[test]
    fn size_presets_and_ratio_bounds() {
        for (name, expected) in PRESETS {
            assert_eq!(
                OutputGeometry::new(Some(name), None).unwrap().inference,
                expected
            );
        }
        for name in ["7:5", "6:1", "1:6", "13:23"] {
            let (w, h) = OutputGeometry::new(Some(name), None).unwrap().inference;
            assert!(w % 16 == 0 && h % 16 == 0 && w * h <= 1024 * 1024);
        }
        for name in ["0:0", "7:1", "1:7", "1:0", "5:3:1"] {
            assert!(OutputGeometry::new(Some(name), None).is_err());
        }
    }
}
