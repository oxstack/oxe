//! Bounded Images API input shared by the supervisor and inference child.
mod cache;
pub mod caption;
mod geometry;
pub mod magic;
mod universal;
use crate::ideogram46::{Sampling, Shards, Stats};
use base64::{engine::general_purpose::STANDARD, Engine};
pub use cache::ImageStageCache;
use cache::{shard_key, RequestDecoder, Transformer};
use cache::{Conditioning, Stages, Stamp, TextKey};
pub use geometry::capabilities;
use geometry::{OutputGeometry, ReferenceGeometry};
use image::{ImageReader, RgbaImage};
use image_dit::ideogram46::Graph;
#[cfg(debug_assertions)]
use image_dit::ideogram46::{miniature, Fixture};
use image_vae::{Rgb, SafeTensors};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    io::Cursor,
    path::{Path, PathBuf},
};
type Result<T> = std::result::Result<T, String>;

/// Base ID first, followed by the aliases advertised by both image listeners.
/// An explicit fast alias can coexist with a strict base.
pub fn routes(
    id: &str,
    fast_default: bool,
    fast: Option<String>,
    turbo: Option<String>,
) -> Vec<(String, &'static str)> {
    let mut routes = vec![
        (id.to_owned(), if fast_default { "fast" } else { "strict" }),
        (format!("{id}:strict"), "strict"),
    ];
    if let Some(alias) = fast {
        routes.push((alias, "fast"));
    }
    if let Some(alias) = turbo {
        routes.push((alias, "turbo"));
    }
    routes
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum InputImage {
    Inline(String),
    Object {
        #[serde(alias = "image_url")]
        b64_json: String,
    },
}

struct Files(Vec<String>);
impl<'de> Deserialize<'de> for Files {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Files;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("one to four base64 references")
            }
            fn visit_str<E: serde::de::Error>(self, s: &str) -> std::result::Result<Files, E> {
                Ok(Files(vec![s.to_owned()]))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Files, A::Error> {
                let mut files = vec![];
                while let Some(s) = seq.next_element::<InputImage>()? {
                    if files.len() == 4 {
                        return Err(serde::de::Error::custom("too many references"));
                    }
                    files.push(match s {
                        InputImage::Inline(value) | InputImage::Object { b64_json: value } => value,
                    })
                }
                Ok(Files(files))
            }
        }
        d.deserialize_any(Visitor)
    }
}
// Serde type errors otherwise identify only the unexpected value. Never echo
// a potentially large prompt, mask or image in a type error.
mod field {
    macro_rules! typed {
        ($($name:ident => $expected:literal),* $(,)?) => {$(
            pub(super) fn $name<'de, D:serde::Deserializer<'de>,T:serde::Deserialize<'de>>(d:D)
                -> std::result::Result<T,D::Error> {
                T::deserialize(d).map_err(|_|serde::de::Error::custom(concat!(stringify!($name)," requires ",$expected)))
            }
        )*}
    }
    typed! {
        stream => "true or false",
        partial_images => "an integer in 0..3",
        oxe_progress => "true or false",
        magic_prompt => "off, auto or on",
        magic_prompt_seed => "a non-negative prompt_seed integer",
        magic_prompt_strict => "true or false",
        prompt => "a string",
        model => "a model ID string",
        fallback_prompt => "a string",
        size => "auto, a ratio or WIDTHxHEIGHT",
        style => "natural or vivid",
        quality => "auto, standard, low, medium, high or hd",
        response_format => "b64_json",
        output_format => "png or jpeg",
        n => "an integer in 1..4",
        seed => "a non-negative integer",
        steps => "an integer in 1..32",
        snapback => "true or false",
        image => "1..4 base64 images",
        mask => "a base64 PNG",
        mask_mode => "alpha or luma",
    }
}
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Fields {
    #[serde(default, deserialize_with = "field::stream")]
    stream: bool,
    #[serde(default, deserialize_with = "field::partial_images")]
    partial_images: Option<usize>,
    oxe_mesh_cfg: Option<MeshCfg>,
    #[serde(default, deserialize_with = "field::oxe_progress")]
    oxe_progress: bool,
    #[serde(deserialize_with = "field::model")]
    model: String,
    #[serde(default, deserialize_with = "field::magic_prompt")]
    magic_prompt: magic::Mode,
    #[serde(alias = "prompt_seed")]
    #[serde(default, deserialize_with = "field::magic_prompt_seed")]
    magic_prompt_seed: Option<u64>,
    #[serde(default, deserialize_with = "field::magic_prompt_strict")]
    magic_prompt_strict: bool,
    #[serde(default, deserialize_with = "caption::input")]
    caption: Option<String>,
    #[serde(default, deserialize_with = "field::fallback_prompt")]
    fallback_prompt: Option<String>,
    #[serde(default, deserialize_with = "field::prompt")]
    prompt: String,
    #[serde(default, deserialize_with = "field::size")]
    size: Option<String>,
    // SDK attribution is accepted but never forwarded to inference.
    #[serde(rename = "user")]
    _user: Option<String>,
    #[serde(default, deserialize_with = "field::style")]
    style: Option<String>,
    #[serde(default, deserialize_with = "field::quality")]
    quality: Option<String>,
    #[serde(default, deserialize_with = "field::response_format")]
    response_format: Option<String>,
    #[serde(default, deserialize_with = "field::output_format")]
    output_format: Option<String>,
    #[serde(default, deserialize_with = "field::n")]
    n: Option<usize>,
    #[serde(default, deserialize_with = "field::seed")]
    seed: Option<u64>,
    #[serde(default, deserialize_with = "field::steps")]
    steps: Option<usize>,
    #[serde(default, deserialize_with = "field::snapback")]
    snapback: Option<bool>,
    #[serde(alias = "images", alias = "image[]", alias = "images[]")]
    #[serde(default, deserialize_with = "field::image")]
    image: Option<Files>,
    #[serde(default, deserialize_with = "field::mask")]
    mask: Option<String>,
    #[serde(default, deserialize_with = "field::mask_mode")]
    mask_mode: Option<String>,
}
struct Reference {
    bytes: Vec<u8>,
    geometry: ReferenceGeometry,
}

impl Reference {
    fn normalized(&self, original: Option<&RgbaImage>) -> Result<Rgb> {
        let rgb = match original {
            Some(src) => reference_rgb(src),
            None => reference_rgb(&decode(&self.bytes)?),
        };
        Ok(geometry::resize(rgb, self.geometry.encoded))
    }
}

pub enum ImageEvent {
    Stage(&'static str),
    Step { current: usize, total: usize },
    Preview { index: usize, png: Vec<u8> },
    Completed(Value),
    Failed(String),
}

/// An operator-provisioned unconditional branch. No request-supplied endpoints.
#[derive(Clone, Copy, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MeshCfg {
    pub conditioning: u64,
    pub guidance: f32,
}
pub struct Job {
    pub oxe_mesh_cfg: Option<MeshCfg>,
    pub guidance: Option<Box<dyn crate::ideogram46::Guidance>>,
    pub stream: bool,
    partial_images: usize,
    oxe_progress: bool,
    pub events: Option<Box<dyn Fn(ImageEvent) + Send + Sync>>,
    pub model: String,
    magic_prompt: magic::Mode,
    magic_seed: u64,
    magic_strict: bool,
    quality: Option<String>,
    output_format: String,
    mask_mode: String,
    style: Option<String>,
    caption: Option<String>,
    fallback_prompt: Option<String>,
    size: Option<String>,
    report: Option<magic::Report>,
    prompt: String,
    width: usize,
    height: usize,
    seed: u64,
    n: usize,
    steps: Option<usize>,
    refs: Vec<Reference>,
    output: OutputGeometry,
    reference_rows: u32,
    biggest_reference: u32,
    mask: Option<Vec<u8>>,
    snapback: bool,
}
fn multipart(ct: &str, body: &[u8]) -> Result<Fields> {
    let boundary = ct
        .split(';')
        .find_map(|s| s.trim().strip_prefix("boundary="))
        .ok_or("missing boundary")?
        .trim_matches('"');
    if boundary.is_empty() || boundary.len() > 70 || boundary.contains(['\r', '\n']) {
        return Err("invalid boundary".into());
    }
    let delim = format!("\r\n--{boundary}");
    let mut tail = body
        .strip_prefix(&delim.as_bytes()[2..])
        .ok_or("bad opening boundary")?;
    let mut fields = serde_json::Map::new();
    let mut files = vec![];
    while !tail.starts_with(b"--") {
        let part = tail.strip_prefix(b"\r\n").ok_or("invalid multipart part")?;
        let split = part
            .windows(4)
            .take(8192)
            .position(|w| w == b"\r\n\r\n")
            .ok_or("invalid part headers")?;
        let header = std::str::from_utf8(&part[..split]).map_err(|_| "invalid part header")?;
        let name = header
            .lines()
            .find(|s| s.to_ascii_lowercase().starts_with("content-disposition:"))
            .and_then(|s| s.split(';').find_map(|v| v.trim().strip_prefix("name=")))
            .ok_or("missing part name")?
            .trim_matches('"');
        let data = &part[split + 4..];
        let end = data
            .windows(delim.len())
            .position(|v| v == delim.as_bytes())
            .ok_or("missing part boundary")?;
        tail = &data[end + delim.len()..];
        let bytes = &data[..end];
        if matches!(name, "image" | "image[]" | "images[]") {
            if files.len() >= 4 {
                return Err("too many images".into());
            }
            files.push(STANDARD.encode(bytes));
            continue;
        }
        let val = if name == "mask" {
            Value::String(STANDARD.encode(bytes))
        } else {
            if bytes.len() > 16384 {
                return Err(format!("{name} exceeds 16384 bytes"));
            }
            let text = std::str::from_utf8(bytes).map_err(|_| "invalid field")?;
            match name {
                "partial_images" | "n" | "steps" | "seed" | "magic_prompt_seed" | "prompt_seed" => {
                    json!(text
                        .parse::<u64>()
                        .map_err(|_| format!("{name} requires a non-negative integer"))?)
                }
                "stream" | "oxe_progress" | "snapback" | "magic_prompt_strict" => {
                    json!(text
                        .parse::<bool>()
                        .map_err(|_| format!("{name} must be true or false"))?)
                }
                _ => json!(text),
            }
        };
        if fields.len() >= 32 || fields.insert(name.into(), val).is_some() {
            return Err("duplicate or excessive fields".into());
        }
    }
    if !files.is_empty() {
        fields.insert("image".into(), json!(files));
    }
    serde_json::from_value(Value::Object(fields)).map_err(|e| e.to_string())
}
fn reader(bytes: &[u8]) -> Result<ImageReader<Cursor<&[u8]>>> {
    let mut r = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|_| "image format")?;
    if !matches!(
        r.format(),
        Some(image::ImageFormat::Png | image::ImageFormat::Jpeg)
    ) {
        return Err("expected PNG or JPEG".into());
    }
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(geometry::SOURCE_SIDE);
    limits.max_image_height = Some(geometry::SOURCE_SIDE);
    limits.max_alloc = Some(256 << 20);
    r.limits(limits);
    Ok(r)
}
fn file(s: &str) -> Result<Vec<u8>> {
    let s = s
        .strip_prefix("data:image/png;base64,")
        .or_else(|| s.strip_prefix("data:image/jpeg;base64,"))
        .unwrap_or(s);
    STANDARD.decode(s).map_err(|_| "invalid base64".into())
}
pub fn parse(ct: &str, body: &[u8], edit: bool) -> Result<Job> {
    parse_bounded(ct, body, edit, 32 << 20)
}

// A 20 MiB multipart upload plus a 4 MiB mask expands to exactly
// 32 MiB of base64. Leave bounded room for framing and escaped prompt bytes.
pub const PREPARED_LIMIT: usize = (32 << 20) + (128 << 10);
pub fn parse_prepared(body: &[u8], edit: bool) -> Result<Job> {
    let job = parse_bounded("application/json", body, edit, PREPARED_LIMIT)?;
    if job.wants_magic() {
        return Err("expected a prepared image request".into());
    }
    Ok(job)
}
fn parse_bounded(ct: &str, body: &[u8], edit: bool, limit: usize) -> Result<Job> {
    if body.len() > limit {
        return Err("body too large".into());
    }
    let f: Fields = match ct.split(';').next().unwrap_or("").trim() {
        "application/json" => serde_json::from_slice(body).map_err(|e| e.to_string())?,
        "multipart/form-data" if edit => multipart(ct, body)?,
        _ => return Err("unsupported media type".into()),
    };
    if f.model.trim().is_empty() || f.model.len() > 128 {
        return Err("model requires 1..128 bytes".into());
    }
    if f.prompt.trim().is_empty() && f.caption.is_none() {
        return Err("provide a non-empty prompt or caption".into());
    }
    if f.prompt.len() > 16384 {
        return Err("prompt exceeds 16384 bytes".into());
    }
    if f.magic_prompt_strict && f.magic_prompt == magic::Mode::Off && f.caption.is_none() {
        return Err("magic_prompt_strict requires magic_prompt on or auto, or a caption".into());
    }
    if f.caption.as_ref().is_some_and(|s| s.len() > 16384) {
        return Err("caption exceeds 16 KiB".into());
    }
    if f.fallback_prompt
        .as_ref()
        .is_some_and(|s| s.trim().is_empty() || s.len() > 16384 || f.caption.is_none())
    {
        return Err("fallback_prompt requires a caption and 1..16384 bytes of plain text".into());
    }
    if f.response_format.as_deref().unwrap_or("b64_json") != "b64_json" {
        return Err(
            "unsupported response_format: local oxe returns b64_json and does not host image URLs"
                .into(),
        );
    }
    let output_format = f.output_format.unwrap_or_else(|| "png".into());
    if !matches!(output_format.as_str(), "png" | "jpeg") {
        return Err("output_format must be png or jpeg".into());
    }
    if f.mask.is_some() && output_format == "jpeg" {
        return Err("mask requires output_format png to preserve protected pixels exactly".into());
    }
    if f.mask.is_none() && f.mask_mode.is_some() {
        return Err("mask_mode requires a mask".into());
    }
    let mask_mode = f.mask_mode.unwrap_or_else(|| "alpha".into());
    if !matches!(mask_mode.as_str(), "alpha" | "luma") {
        return Err("mask_mode must be alpha or luma".into());
    }
    if !matches!(f.style.as_deref(), None | Some("natural" | "vivid")) {
        return Err("unsupported style: use natural or vivid".into());
    }
    if !matches!(
        f.quality.as_deref().unwrap_or("auto"),
        "auto" | "standard" | "low" | "medium" | "high" | "hd"
    ) {
        return Err("quality must be auto, standard, low, medium, high or hd".into());
    }
    if f.partial_images.unwrap_or(1) > 3 {
        return Err("partial_images must be 0..3".into());
    }
    let n = f.n.unwrap_or(1);
    if !(1..=4).contains(&n) {
        return Err("n must be 1..4".into());
    }
    if f.steps.is_some_and(|s| !(1..=32).contains(&s)) {
        return Err("steps must be 1..32".into());
    }
    let files = f.image.map(|v| v.0).unwrap_or_default();
    if files.len() > 4
        || files.is_empty() == edit
        || (!edit && (f.mask.is_some() || f.snapback.is_some()))
    {
        return Err("edits require 1..4 images, generations take none".into());
    }
    let mut refs = vec![];
    let mut total = 0;
    let mut biggest_reference = 0;
    for s in files {
        let b = file(&s).map_err(|e| format!("image: {e}"))?;
        total += b.len();
        if total > 20 << 20 {
            return Err("references exceed 20 MiB".into());
        }
        let g =
            ReferenceGeometry::new(reader(&b)?.into_dimensions().map_err(|_| "invalid image")?)?;
        biggest_reference = biggest_reference.max(g.encoded.0 * g.encoded.1);
        refs.push(Reference {
            bytes: b,
            geometry: g,
        });
    }
    let rows = geometry::reference_rows(refs.iter().map(|r| r.geometry))?;
    let first = refs.first().map(|r| r.geometry);
    let output = OutputGeometry::new(f.size.as_deref(), first)
        .map_err(|e| format!("size: {e} (use auto, a ratio, or WIDTHxHEIGHT)"))?;
    let (width, height) = output.inference;
    let first = first.map(|g| g.original);
    let mask = f
        .mask
        .as_deref()
        .map(file)
        .transpose()
        .map_err(|e| format!("mask: {e}"))?;
    let aligned = first == Some(output.delivered);
    if (mask.is_some() || f.snapback == Some(true)) && !aligned {
        return Err("mask and snapback require size matching image 1".into());
    }
    if let Some(m) = &mask {
        if m.len() > 4 << 20
            || !m.starts_with(b"\x89PNG")
            || reader(m)
                .map_err(|_| "invalid mask PNG")?
                .into_dimensions()
                .ok()
                != first
        {
            return Err("mask must be a PNG up to 4 MiB matching image 1 dimensions".into());
        }
        let decoded = decode(m).map_err(|_| "invalid mask PNG")?;
        if mask_mode == "alpha" && decoded.pixels().all(|p| p[3] == 255) {
            return Err(r#"mask is opaque. OpenAI alpha masks require a transparent hole (alpha 0 edits, 255 keeps). Use mask_mode="luma" for white-on-black masks."#.into());
        }
    }
    if let Some(cfg) = f.oxe_mesh_cfg {
        if edit || n != 1 || !(0.0..=30.).contains(&cfg.guidance) {
            return Err("mesh CFG requires one generation and guidance in 0..30".into());
        }
    }
    Ok(Job {
        oxe_mesh_cfg: f.oxe_mesh_cfg,
        guidance: None,
        stream: f.stream,
        partial_images: f.partial_images.unwrap_or(usize::from(f.stream)),
        oxe_progress: f.oxe_progress,
        events: None,
        model: f.model,
        prompt: f.prompt,
        size: f.size,
        magic_prompt: f.magic_prompt,
        magic_seed: f.magic_prompt_seed.unwrap_or(0),
        magic_strict: f.magic_prompt_strict,
        quality: f.quality,
        style: f.style,
        output_format,
        mask_mode,
        caption: f.caption,
        fallback_prompt: f.fallback_prompt,
        report: None,
        width: width as usize,
        height: height as usize,
        output,
        seed: f.seed.unwrap_or_else(|| {
            std::time::UNIX_EPOCH
                .elapsed()
                .unwrap_or_default()
                .as_nanos() as u64
        }),
        n,
        steps: f.steps,
        refs,
        reference_rows: rows,
        biggest_reference,
        mask,
        snapback: f.snapback.unwrap_or(aligned),
    })
}

#[derive(Deserialize, Clone, Copy)]
#[serde(rename_all = "lowercase")]
pub enum Hmx {
    Fp16,
    W8A8,
    W4A8,
}

// Row sharing keeps CPU copies of up to 3.5 GiB of device weights,
// plus quantization scales and alignment.
const ENCODER_BUDGET: usize = 320 << 20;
const SPLIT_RESERVE: u64 = 4 << 30;
fn klein_cpu_rows() -> u32 {
    std::env::var("OXE_KLEIN_CPU_ROWS_PCT")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n <= 35)
        .unwrap_or(0)
}

// Switching the final blocks between CPU and HMX changes rounding.
// Include this choice in the warm weight key even on encoder cache hits.
fn klein_full_hmx(mode: &str, split: u32, setting: Option<&str>) -> bool {
    match setting {
        Some("1") => true,
        None | Some("auto") => mode == "turbo" && split == 0,
        _ => false,
    }
}

#[test]
fn klein_placement_isolates_fast() {
    assert!(!klein_full_hmx("fast", 0, None));
    assert!(klein_full_hmx("turbo", 0, None));
    assert!(!klein_full_hmx("turbo", 10, None));
    assert!(!klein_full_hmx("turbo", 0, Some("0")));
    assert!(klein_full_hmx("fast", 0, Some("1")));
}

fn klein_hmx_budget(meminfo: &str) -> usize {
    // Leave 6 GiB for SMMLA weights, device I/O, slab rounding, scratch and
    // the OS. Preserve the original placement on missing or tight estimates.
    let available = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))
        .and_then(|s| s.trim().strip_suffix("kB"))
        .and_then(|s| s.trim().parse::<u64>().ok())
        .and_then(|kb| kb.checked_mul(1024))
        .unwrap_or_default();
    if available >= 12 << 30 && usize::BITS >= 64 {
        return (4096u64 << 20) as usize;
    }
    available
        .saturating_sub(6 << 30)
        .clamp(768 << 20, 3090 << 20) as usize
}

#[test]
fn klein_hmx_budget_tracks_available_memory() {
    assert_eq!(
        klein_hmx_budget("MemTotal: 33554432 kB\nMemAvailable: 24000000 kB"),
        (4096u64 << 20) as usize
    );
    assert_eq!(klein_hmx_budget("MemAvailable: 8388608 kB"), 2048 << 20);
    for info in ["", "MemAvailable: 1024 kB", "MemAvailable: invalid kB"] {
        assert_eq!(klein_hmx_budget(info), 768 << 20);
    }
}

/// Leave unattended or CPU-only installations on the portable path.
pub fn klein_npu_default() -> bool {
    cfg!(all(
        feature = "npu-device",
        target_os = "linux",
        target_arch = "aarch64"
    )) && Path::new("/dev/fastrpc-cdsp").exists()
        && std::env::var("OXN_ATTENDED").as_deref() == Ok("1")
}

/// Omission keeps a portable manifest eligible for later device upgrades.
pub fn klein_manifest(manifest: Value) -> Value {
    manifest
}

fn klein_device(requested: bool) -> Result<Option<Box<dyn oxn::Backend>>> {
    if !requested {
        return Ok(None);
    }
    match open_hmx() {
        Ok(dev) => Ok(Some(dev)),
        Err(e) if std::env::var("OXE_KLEIN_REQUIRE_HMX").as_deref() == Ok("1") => Err(e),
        Err(e) => {
            eprintln!("Klein using CPU fallback ({e})");
            Ok(None)
        }
    }
}

fn open_hmx() -> Result<Box<dyn oxn::Backend>> {
    #[cfg(feature = "npu-device")]
    {
        Ok(Box::new(oxn::device::Device::open(1)?))
    }
    #[cfg(not(feature = "npu-device"))]
    {
        Err("HMX requires npu-device".into())
    }
}

#[derive(Deserialize)]
#[serde(tag = "architecture", deny_unknown_fields)]
pub enum Manifest {
    #[serde(rename = "z-image-turbo")]
    ZImageTurbo {
        transformer: PathBuf,
        text_encoder: PathBuf,
        vae: PathBuf,
    },
    #[serde(rename = "flux1-schnell")]
    Schnell {
        transformer: PathBuf,
        conditioning: PathBuf,
        vae: PathBuf,
    },
    #[serde(rename = "flux1-dev")]
    Dev {
        transformer: PathBuf,
        conditioning: PathBuf,
        vae: PathBuf,
    },
    #[serde(rename = "ideogram-4.6")]
    Ideogram {
        transformer: PathBuf,
        text_encoder: PathBuf,
        vae: PathBuf,
        stats: Stats,
        #[serde(default)]
        hmx: Option<Hmx>,
    },
    #[serde(rename = "flux2-klein")]
    Klein {
        transformer: PathBuf,
        text_encoder: PathBuf,
        vae: PathBuf,
        #[serde(default = "klein_npu_default")]
        npu_encoder: bool,
        #[serde(default = "klein_npu_default")]
        npu_dit: bool,
    },
    #[cfg(debug_assertions)]
    #[serde(rename = "test-fixture")]
    Test,
}
fn bytes(p: &Path) -> Result<u64> {
    std::fs::metadata(p)
        .map(|m| m.len())
        .map_err(|e| e.to_string())
}
impl Manifest {
    pub fn is_declarative(&self) -> bool {
        self.pipeline().is_some()
    }
    pub fn open(p: &Path) -> Result<Self> {
        Self::open_with_bytes(p).map(|(m, _)| m)
    }
    pub fn open_with_bytes(p: &Path) -> Result<(Self, Vec<u8>)> {
        use std::io::Read;
        let mut raw = vec![];
        std::fs::File::open(p)
            .and_then(|f| f.take(65537).read_to_end(&mut raw))
            .map_err(|e| e.to_string())?;
        if raw.len() > 65536 {
            return Err("manifest too large".into());
        }
        let m: Self = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        if matches!(&m,Self::Ideogram{stats,..} if !stats.valid()) {
            return Err("invalid latent statistics".into());
        }
        Ok((m, raw))
    }
    /// Peak of disjoint stages. The transformer is read one matrix at a time
    /// for Ideogram. Klein maps the GGUF and expands one block at a time.
    pub fn required(&self) -> Result<u64> {
        let (text, dit, vae) = match self {
            Self::ZImageTurbo { .. } | Self::Schnell { .. } | Self::Dev { .. } => {
                return self.pipeline().unwrap().required();
            }
            Self::Ideogram {
                text_encoder, vae, ..
            } => (text_encoder, 6 << 30, vae),
            Self::Klein {
                text_encoder,
                transformer,
                vae,
                ..
            } => {
                let mapped = bytes(transformer)?;
                if mapped > 18 << 30 {
                    return Err("oversize klein".into());
                }
                (text_encoder, mapped + (4 << 30), vae)
            }
            #[cfg(debug_assertions)]
            Self::Test => return Ok(512 << 20),
        };
        if bytes(vae)? > 512 << 20 {
            return Err("oversize VAE".into());
        }
        let te = bytes(text)?
            .checked_add(3 << 30)
            .ok_or("text stage overflow")?;
        Ok(te.max(dit).max(4 << 30))
    }
}
fn decode(b: &[u8]) -> Result<RgbaImage> {
    Ok(reader(b)?
        .decode()
        .map_err(|_| "invalid image")?
        .into_rgba8())
}
fn reference_rgb(img: &RgbaImage) -> Rgb {
    Rgb {
        width: img.width() as usize,
        height: img.height() as usize,
        data: img.pixels().flat_map(|p| [p[0], p[1], p[2]]).collect(),
    }
}
// sRGB / D65 CIELAB. Apply a single colour offset measured outside the changed core.
fn lab(p: &[u8]) -> [f32; 3] {
    static LINEAR: std::sync::LazyLock<[f32; 256]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|v| {
            let x = v as f32 / 255.;
            if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            }
        })
    });
    let [r, g, b] = [p[0], p[1], p[2]].map(|v| LINEAR[v as usize]);
    let [x, y, z] = [
        (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047,
        0.2126729 * r + 0.7151522 * g + 0.072175 * b,
        (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883,
    ]
    .map(|x| {
        if x > 0.008856 {
            x.cbrt()
        } else {
            7.787 * x + 16. / 116.
        }
    });
    [116. * y - 16., 500. * (x - y), 200. * (y - z)]
}
fn srgb([l, a, b]: [f32; 3]) -> [u8; 3] {
    let t = (l + 16.) / 116.;
    let [x, y, z] = [t + a / 500., t, t - b / 200.].map(|v| {
        if v > 6. / 29. {
            v * v * v
        } else {
            (v - 16. / 116.) / 7.787
        }
    });
    let (x, z) = (x * 0.95047, z * 1.08883);
    [
        3.2404542 * x - 1.5371385 * y - 0.4985314 * z,
        -0.969266 * x + 1.8760108 * y + 0.041556 * z,
        0.0556434 * x - 0.2040259 * y + 1.0572252 * z,
    ]
    .map(encoded)
}

fn transfer(v: f32) -> u8 {
    let x = if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1. / 2.4) - 0.055
    };
    (255. * x).round_ties_even() as u8
}

// Find the first positive f32 that rounds up to each code using the
// original transfer function (including round-to-even at the boundary).
fn encoded(v: f32) -> u8 {
    static CUT: std::sync::LazyLock<[f32; 255]> = std::sync::LazyLock::new(|| {
        std::array::from_fn(|code| {
            let (mut lo, mut hi) = (0, 1f32.to_bits());
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if transfer(f32::from_bits(mid)) as usize > code {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            f32::from_bits(lo)
        })
    });
    CUT.partition_point(|&edge| edge <= v) as u8
}

fn bands<T: Send>(
    pool: Option<&dyn sched::Team>,
    data: &mut [T],
    stride: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let Some(team) = pool.filter(|t| stride > 0 && t.nthreads() > 1 && data.len() / stride >= 256)
    else {
        f(0, data);
        return;
    };
    let rows = (data.len() / stride).div_ceil(team.nthreads()).max(128);
    let chunks: Vec<_> = data
        .chunks_mut(rows * stride)
        .map(std::sync::Mutex::new)
        .collect();
    team.run_job(&|ctx| {
        if let Some(chunk) = chunks.get(ctx.tid) {
            f(ctx.tid * rows, &mut chunk.lock().unwrap());
        }
    });
}
fn match_shade(
    rgb: &mut [u8],
    src: &RgbaImage,
    dist: &[f32],
    w: usize,
    pool: Option<&dyn sched::Team>,
) {
    let mut sum = [0f64; 3];
    let mut count = 0;
    for (i, &r) in dist.iter().enumerate() {
        if r > 0. && r < 60. {
            let a = lab(&src.as_raw()[4 * i..]);
            let b = lab(&rgb[3 * i..]);
            for j in 0..3 {
                sum[j] += f64::from(a[j] - b[j])
            }
            count += 1;
        }
    }
    if count > 50 {
        let offset = sum.map(|v| (v / count as f64) as f32);
        bands(pool, rgb, 3 * w, |row, rgb| {
            for (p, &r) in rgb.chunks_mut(3).zip(&dist[row * w..]) {
                if r < 60. {
                    let mut color = lab(p);
                    for j in 0..3 {
                        color[j] += offset[j]
                    }
                    p.copy_from_slice(&srgb(color))
                }
            }
        });
    }
}
fn chamfer(dist: &mut [f32], w: usize, h: usize) {
    for dir in [1isize, -1] {
        for k in 0..dist.len() {
            let i = if dir > 0 { k } else { dist.len() - 1 - k };
            for (dx, dy, c) in [
                (-1, 0, 1.),
                (0, -1, 1.),
                (-1, -1, 1.4),
                (1, -1, 1.4),
                (-2, -1, 2.1969),
                (2, -1, 2.1969),
                (-1, -2, 2.1969),
                (1, -2, 2.1969),
            ] {
                let x = (i % w) as isize + dir * dx;
                let y = (i / w) as isize + dir * dy;
                if x >= 0 && x < w as isize && y >= 0 && y < h as isize {
                    dist[i] = dist[i].min(dist[y as usize * w + x as usize] + c)
                }
            }
        }
    }
}

fn preview_tokens((h, w): (usize, usize), z: &[f32]) -> (usize, usize, Vec<f32>) {
    let stride = h.max(w).div_ceil(32);
    let mut out = Vec::with_capacity(h.div_ceil(stride) * w.div_ceil(stride) * 128);
    for y in (0..h).step_by(stride) {
        for x in (0..w).step_by(stride) {
            out.extend_from_slice(&z[(y * w + x) * 128..][..128]);
        }
    }
    (h.div_ceil(stride), w.div_ceil(stride), out)
}
// Ideogram integrates from noise at t=0 to the image at t=1. Midway
// through the step count t can still be below 0.25. Estimate the endpoint
// on the preview grid only, leaving the sampler's state untouched.
fn ideogram_preview(
    grid: (usize, usize),
    z: &[f32],
    velocity: &[f32],
    t: f32,
) -> (usize, usize, Vec<f32>) {
    let (h, w, mut tokens) = preview_tokens(grid, z);
    let (_, _, v) = preview_tokens(grid, velocity);
    for (x, dx) in tokens.iter_mut().zip(v) {
        *x += dx * (1.0 - t);
    }
    (h, w, tokens)
}

fn composite(pixel: &mut [u8], original: &[u8], keep: u8) {
    let keep = u32::from(keep);
    for (v, &src) in pixel.iter_mut().zip(original) {
        *v = ((u32::from(src) * keep + u32::from(*v) * (255 - keep) + 127) / 255) as u8;
    }
}

fn restore(
    out: &mut Rgb,
    src: &RgbaImage,
    mask: Option<&RgbaImage>,
    snap: bool,
    pool: Option<&dyn sched::Team>,
) {
    let (w, h) = (out.width, out.height);
    let mut dist = vec![0f32; w * h];
    if snap {
        bands(pool, &mut dist, w, |row, band| {
            // Each vertical pixel costs at least 1 and distance saturates
            // at 60. Include the Gaussian radius outside that halo too.
            let end = row + band.len() / w;
            let top = row.saturating_sub(60);
            let bottom = (end + 60).min(h);
            let start = top.saturating_sub(26);
            let stop = (bottom + 26).min(h);
            let delta = image::ImageBuffer::<image::Luma<f32>, Vec<f32>>::from_fn(
                w as u32,
                (stop - start) as u32,
                |x, y| {
                    let i = (start + y as usize) * w + x as usize;
                    let sum: u16 = out.data[3 * i..3 * i + 3]
                        .iter()
                        .zip(&src.as_raw()[4 * i..])
                        .map(|(&a, &b)| a.abs_diff(b) as u16)
                        .sum();
                    image::Luma([sum as f32 / 765.])
                },
            );
            let mut blur = image::imageops::blur(&delta, 8.).into_raw();
            drop(delta);
            let local = &mut blur[(top - start) * w..(bottom - start) * w];
            for p in local.iter_mut() {
                *p = if *p < 15. / 255. { 60. } else { 0. };
            }
            chamfer(local, w, bottom - top);
            band.copy_from_slice(&local[(row - top) * w..(end - top) * w]);
        });
        match_shade(&mut out.data, src, &dist, w, pool);
    }
    bands(pool, &mut out.data, 3 * w, |row, rgb| {
        for (i, p) in rgb.chunks_mut(3).enumerate() {
            let i = i + row * w;
            let a = 1. - dist[i] / 60.;
            let weight = a * a * (3. - 2. * a);
            let original = &src.as_raw()[i * 4..];
            for (v, &src) in p.iter_mut().zip(original) {
                *v = (src as f32 + weight * (*v as f32 - src as f32)) as u8
            }
            if let Some(m) = mask {
                composite(p, original, m.as_raw()[i * 4 + 3]);
            }
        }
    });
}

use std::sync::atomic::{AtomicBool, Ordering};
struct Interruptible<'a> {
    backend: &'a dyn image_dit::ideogram46::Weights,
    cancel: &'a AtomicBool,
}
impl image_dit::ideogram46::Weights for Interruptible<'_> {
    fn recycle(&self, output: Vec<f32>) {
        self.backend.recycle(output);
    }
    fn cancellation(&self) -> Option<&AtomicBool> {
        Some(self.cancel)
    }
    fn attention_projection(&self, key: &str, qkv: &[f32]) -> Result<Option<Vec<f32>>> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err("image job cancelled".into());
        }
        self.backend.attention_projection(key, qkv)
    }
    fn fused_ffn(&self, layer: usize, x: &[f32]) -> Result<Option<Vec<f32>>> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err("image job cancelled".into());
        }
        self.backend.fused_ffn(layer, x)
    }
    fn project_packed(&self, key: &str, x: &[f32], k: usize, o: usize) -> Option<Vec<f32>> {
        if self.cancel.load(Ordering::Relaxed) {
            return None;
        }
        self.backend.project_packed(key, x, k, o)
    }
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err("image job cancelled".into());
        }
        self.backend.tensor(name, shape)
    }
    fn project(&self, name: &str, x: &[f32], k: usize, o: usize) -> Result<Option<Vec<f32>>> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err("image job cancelled".into());
        }
        self.backend.project(name, x, k, o)
    }
}
impl Job {
    fn emit(&self, event: ImageEvent) {
        if let Some(send) = &self.events {
            send(event)
        }
    }
    fn stage(&self, name: &'static str) {
        if self.oxe_progress {
            self.emit(ImageEvent::Stage(name))
        }
    }
    fn previews(&self) -> bool {
        self.stream && self.partial_images > 0
    }
    fn step(
        &self,
        current: usize,
        total: usize,
        canvas: Option<(&RgbaImage, &RgbaImage)>,
        decode: impl FnOnce() -> Result<Rgb>,
    ) {
        if self.oxe_progress {
            self.emit(ImageEvent::Step { current, total })
        }
        if !self.previews() || self.events.is_none() || current == total {
            return;
        }
        let count = self.partial_images.min(total - 1);
        // Favor mid-to-late steps, reserving a distinct step for each
        // remaining preview even on the shortest schedules.
        if let Some(index) = (0..count)
            .find(|i| ((i + 3) * total).div_ceil(count + 3).min(total - count + i) == current)
        {
            if let Ok(png) = decode().and_then(|rgb| {
                let side = rgb.width.max(rgb.height);
                let mut rgb = if side > 512 {
                    let size = (
                        (rgb.width * 512 / side).max(1) as u32,
                        (rgb.height * 512 / side).max(1) as u32,
                    );
                    geometry::resize(rgb, size)
                } else {
                    rgb
                };
                if let Some((src, mask)) = canvas {
                    for (i, pixel) in rgb.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        let x = (i % rgb.width) * src.width() as usize / rgb.width;
                        let y = (i / rgb.width) * src.height() as usize / rgb.height;
                        let k = 4 * (y * src.width() as usize + x);
                        composite(pixel, &src.as_raw()[k..], mask.as_raw()[k + 3]);
                    }
                }
                image_vae::png::encode_png(&rgb)
            }) {
                self.emit(ImageEvent::Preview { index, png })
            }
        }
    }

    /// Public resolution bucket for route metadata.
    pub fn shape_bucket(&self) -> u64 {
        (self.width as u64) << 32 | self.height as u64
    }
    /// Reserve the maximum of non-overlapping stages, including retained edit inputs.
    pub fn required(&self, manifest: &Manifest, mode: &str) -> Result<u64> {
        self.required_with_base(manifest, mode, manifest.required()?)
    }

    /// Working peak after a reusable W8 prompt. Cold admission still includes
    /// the full text encoder, which has been released before transformer pack.
    pub fn after_encoder(&self, manifest: &Manifest, mode: &str) -> Result<u64> {
        if matches!(
            manifest,
            Manifest::Ideogram {
                hmx: Some(Hmx::W8A8),
                ..
            }
        ) && matches!(mode, "turbo" | "fast")
        {
            self.required_with_base(manifest, mode, 6 << 30)
        } else {
            self.required(manifest, mode)
        }
    }
    fn required_with_base(&self, manifest: &Manifest, mode: &str, base: u64) -> Result<u64> {
        let pixels = self
            .width
            .checked_mul(self.height)
            .ok_or("image area overflow")? as u64;
        let rows = pixels / 256 + u64::from(self.reference_rows) + 2048;
        // The direct FLUX.2 decoder spills large post-attention planes.
        // Preserve the old conservative bound for other decoder shapes.
        let decode = if matches!(manifest, Manifest::Ideogram { .. })
            && pixels > 2048 * 1024
            && !image_vae::decoder::int8_conv()
            && !image_vae::decoder::winograd()
        {
            4 << 30
        } else {
            (2 << 30) + pixels * 1024
        };
        let encode = (2 << 30) + u64::from(self.biggest_reference) * 1024;
        let dit = match manifest {
            Manifest::ZImageTurbo { .. } | Manifest::Schnell { .. } | Manifest::Dev { .. } => {
                self.validate(manifest, mode)?;
                // Nine live IR registers, including fused QKV/MLP planes and panel copies.
                base + rows * 3840 * 4 * 40
            }
            Manifest::Ideogram { .. } => {
                // x, norm, QKV, output/projection or two FFN planes, plus
                // probe and three residuals in approximate modes. Allow packing.
                let planes = if mode == "strict" { 8 } else { 12 };
                let cfg_buffers = if self.oxe_mesh_cfg.is_some() {
                    rows * 128 * 32
                } else {
                    0
                };
                (3 << 30) + rows * 4608 * 4 * planes + cfg_buffers
            }
            Manifest::Klein { npu_dit, .. } => {
                // Fast load overlaps mapped Q8_0, packed rows, float embedders and DMA.
                // Resident loading may overlap the mapped Q8 source, FP16
                // weights, a dequantized panel and FP32 time conditioning.
                let floor = if mode == "strict" {
                    8
                } else if cfg!(all(target_os = "macos", target_arch = "aarch64"))
                    && std::env::var("OXE_KLEIN_METAL").as_deref() == Ok("resident")
                {
                    14
                } else {
                    10
                };
                base.max(floor << 30)
                    + rows * 3072 * 4 * 20
                    + if *npu_dit && mode != "strict" && klein_cpu_rows() > 0 {
                        SPLIT_RESERVE
                    } else {
                        0
                    }
            }
            #[cfg(debug_assertions)]
            Manifest::Test => return Ok(base),
        };
        // A single image queue is live at a time. Allow two 32 MiB VAE
        // stripes plus packed weights, or one panel of DiT activations,
        // FP16 weights and FP32 output. The shared queue replaces incompatible kernels.
        let (vae_scratch, dit_scratch) = image_dit::ideogram46::vulkan_scratch(mode == "strict");
        Ok(base.max(decode + vae_scratch).max(encode).max(
            dit + dit_scratch
                + if self.previews() {
                    decode + vae_scratch
                } else {
                    0
                },
        ))
    }

    pub fn validate(&self, manifest: &Manifest, mode: &str) -> Result<()> {
        // A latent has 128 BF16 channels per 16x16 patch.
        if self.oxe_mesh_cfg.is_some()
            && self
                .width
                .div_ceil(16)
                .saturating_mul(self.height.div_ceil(16))
                > (4 << 20) / (128 * 2)
        {
            return Err("mesh CFG latent exceeds the 4 MiB tensor limit".into());
        }
        if self.oxe_mesh_cfg.is_some()
            && (mode != "fast" || !matches!(manifest, Manifest::Ideogram { .. }))
        {
            return Err("mesh CFG requires a fast Ideogram generation route".into());
        }
        match manifest {
            Manifest::ZImageTurbo { .. } | Manifest::Schnell { .. } | Manifest::Dev { .. }
                if !self.refs.is_empty()
                    || self.width * self.height > 1024 * 1024
                    || !matches!(mode, "strict" | "fast") =>
            {
                Err("declarative generation requires strict or fast, no references and at most 4096 patches".into())
            }
            Manifest::Ideogram { .. }
                if mode == "strict" && self.steps.is_some_and(|n| n != 12) =>
            {
                Err("strict Ideogram requires 12 steps".into())
            }
            Manifest::Klein { .. } if !self.refs.is_empty() => {
                Err("klein supports generation only".into())
            }
            _ => Ok(()),
        }
    }
    fn sample_steps(&self, manifest: &Manifest, mode: &str) -> usize {
        if let Some(steps) = self.steps {
            return steps;
        }
        let size = (self.width, self.height);
        match manifest {
            Manifest::Klein { .. } => geometry::KLEIN_STEPS.for_mode(mode),
            Manifest::Schnell { .. } | Manifest::ZImageTurbo { .. } | Manifest::Dev { .. } => {
                manifest.pipeline().unwrap().steps()
            }
            Manifest::Ideogram { .. } => {
                if mode != "strict" {
                    if let Some((_, steps)) = geometry::IDEOGRAM_QUALITY_STEPS
                        .iter()
                        .find(|(quality, _)| Some(*quality) == self.quality.as_deref())
                    {
                        return *steps;
                    }
                }
                if mode == "fast" && self.refs.is_empty() && size == geometry::IDEOGRAM_FAST_SIZE {
                    return geometry::IDEOGRAM_FAST_STEPS;
                }
                geometry::IDEOGRAM_STEPS.for_mode(mode)
            }
            #[cfg(debug_assertions)]
            Manifest::Test => 12,
        }
    }

    pub fn run(
        &self,
        manifest: &Manifest,
        mode: &str,
        cancel: &std::sync::Arc<AtomicBool>,
    ) -> Result<Value> {
        self.run_stages(manifest, mode, cancel, &mut Stages::default())
    }
    /// Local quality harness. Decode the same generated latent with both
    /// backends. Fused Klein uses direct FP32 as its reference. Legacy
    /// comparisons keep their packed CPU reference for reproducibility.
    pub fn run_vae_pair(&self, manifest: &Manifest, mode: &str) -> Result<(Value, Vec<u8>)> {
        if self.n != 1 || !self.refs.is_empty() || !matches!(mode, "fast" | "turbo") {
            return Err("VAE pair requires one accelerated text-to-image job".into());
        }
        let mut stages = Stages::default();
        stages.reference_png = Some(Vec::new());
        let result = self.run_stages(manifest, mode, &Default::default(), &mut stages)?;
        let reference = stages
            .reference_png
            .filter(|p| !p.is_empty())
            .ok_or("no paired VAE dispatch")?;
        Ok((result, reference))
    }

    fn run_stages(
        &self,
        manifest: &Manifest,
        mode: &str,
        cancel: &std::sync::Arc<AtomicBool>,
        stages: &mut Stages,
    ) -> Result<Value> {
        self.render(manifest, mode, cancel, stages, None)
    }

    /// Local single-image hop. Move the encoder buffer directly to the
    /// caller, avoiding JSON, base64 and a second PNG allocation.
    pub fn run_png(
        &self,
        manifest: &Manifest,
        mode: &str,
        cancel: &std::sync::Arc<AtomicBool>,
    ) -> Result<Vec<u8>> {
        if self.n != 1 {
            return Err("expected one image".into());
        }
        let mut png = Vec::new();
        self.render(
            manifest,
            mode,
            cancel,
            &mut Stages::default(),
            Some(&mut png),
        )?;
        Ok(png)
    }

    fn render(
        &self,
        manifest: &Manifest,
        mode: &str,
        cancel: &std::sync::Arc<AtomicBool>,
        stages: &mut Stages,
        mut raw: Option<&mut Vec<u8>>,
    ) -> Result<Value> {
        self.validate(manifest, mode)?;
        if self.oxe_mesh_cfg.is_some() && self.guidance.is_none() {
            return Err("mesh CFG dispatch missing".into());
        }
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(12));
        #[cfg(target_os = "linux")]
        let threads = if sched::is_apple_silicon() {
            threads.min(sched::placement::compute_cpus().len().max(1))
        } else {
            threads
        };
        let (width, height) = (self.width, self.height);
        let grid = (height / 16, width / 16);
        let count = grid.0 * grid.1;
        self.stage("conditioning");
        let steps = self.sample_steps(manifest, mode);
        let threshold = match mode {
            "fast" => 0.03,
            "turbo" => 0.09,
            _ => 0.,
        };
        let mut data = vec![];
        let mut encode_time = std::time::Duration::ZERO;
        #[cfg(target_arch = "aarch64")]
        let packed_cpu = threshold > 0. && std::arch::is_aarch64_feature_detected!("i8mm");
        #[cfg(not(target_arch = "aarch64"))]
        let packed_cpu = false;
        let mut skips = 0;
        let mut frozen = 0;
        let mut pruned = 0;
        let mut rejected = 0;
        let mut drift = 0.;
        let start = std::time::Instant::now();
        let refs = &self.refs;
        let original = if self.snapback || self.mask.is_some() {
            Some(decode(&refs[0].bytes)?)
        } else {
            None
        };
        let mut mask = self.mask.as_deref().map(decode).transpose()?;
        if self.mask_mode == "luma" {
            use image::Pixel;
            if let Some(m) = &mut mask {
                for p in m.pixels_mut() {
                    p[3] = 255 - p.to_luma()[0];
                }
            }
        }
        if !matches!(manifest, Manifest::Klein{npu_dit:true,..} if packed_cpu) {
            stages.release_npu();
        }
        let paired = stages.reference_png.is_some();
        let vae_hmx = packed_cpu
            && (paired
                || matches!(
                    std::env::var("OXE_VAE_HMX").as_deref(),
                    Ok("1" | "resnet" | "hvx" | "fused" | "graph")
                ));
        let mut session = None;
        let mut prompt = None;
        let enabled = matches!(
            manifest,
            Manifest::Ideogram {
                hmx: Some(Hmx::W8A8),
                ..
            }
        ) && threshold > 0.
            && std::env::var("OXE_IDEOGRAM_RAM_CACHE").as_deref() != Ok("0")
            && std::env::var_os("OXE_IDEOGRAM_CACHE").is_none_or(|p| p.is_empty());
        let available = if enabled {
            oxn::linear::stream::HostWeights::available()
        } else {
            0
        };
        let lookup = std::time::Instant::now();
        let (keep_host, mut warm) = stages.take_ideogram(manifest, mode, enabled, available)?;
        if enabled {
            stages.record("ideogram_w8", warm.is_some(), lookup);
        }
        // Probe the exact NPU arithmetic before opening an encoder PD or
        // releasing a resident transformer. Host-only hits also skip open(1).
        if let Manifest::Ideogram {
            text_encoder,
            hmx: Some(fmt),
            ..
        } = manifest
        {
            if threshold > 0. {
                let mut key = TextKey::ideogram_w8(self, Stamp::read(text_encoder)?, threads);
                if !enabled {
                    key.mode = mode.into();
                }
                key.w4 = matches!(fmt, Hmx::W4A8);
                if matches!(fmt, Hmx::Fp16) {
                    key.arithmetic =
                        qwen3_te::ggml_arithmetic(oxn::wfmt::WFmt::Fp16, ENCODER_BUDGET);
                }
                if let Some(text) = stages.cached_conditioning(&key) {
                    prompt = Some((text.ctx, true));
                    session = warm
                        .as_mut()
                        .and_then(|w| w.session.take().map(|s| (w.stamp.clone(), s)));
                } else if let Some(w) = &mut warm {
                    // FastRPC permits one live session during a cold encode.
                    w.session = None;
                }
            }
        }
        let reference_start = std::time::Instant::now();
        let mut packed = Vec::with_capacity(self.reference_rows as usize * 512);
        let mut grids = vec![];
        let mut reference_cache_hits = 0;
        if let Manifest::Ideogram { vae, stats, .. } = manifest {
            if !refs.is_empty() {
                let stamp = Stamp::read(vae)?;
                let st = SafeTensors::streamed(vae)?;
                for (i, reference) in refs.iter().enumerate() {
                    let g = reference.geometry;
                    if cancel.load(Ordering::Relaxed) {
                        return Err("image job cancelled".into());
                    }
                    let (h, w) = ((g.encoded.1 / 32) as usize, (g.encoded.0 / 32) as usize);
                    grids.push((h, w));
                    let key = cache::ReferenceKey::new(
                        &reference.bytes,
                        &stamp,
                        stats,
                        g.encoded,
                        mode,
                        threads,
                    );
                    let hit = stages.references.append(key, &mut packed, |out| {
                        let img = reference.normalized(original.as_ref().filter(|_| i == 0))?;
                        stats.pack(
                            &image_vae::decoder::encode_mean(&st, &img, threads)?,
                            h,
                            w,
                            out,
                        );
                        Ok(())
                    })?;
                    reference_cache_hits += usize::from(hit);
                }
            }
        }
        #[cfg(debug_assertions)]
        if matches!(manifest, Manifest::Test) {
            for Reference { bytes, geometry: g } in refs {
                let img = decode(bytes)?;
                let img = if img.dimensions() == g.encoded {
                    img
                } else {
                    image::imageops::resize(
                        &img,
                        g.encoded.0,
                        g.encoded.1,
                        image::imageops::FilterType::CatmullRom,
                    )
                };
                grids.push((1, 1));
                packed.extend(
                    img.as_raw()
                        .chunks(512)
                        .take(512)
                        .map(|c| c[0] as f32 / 255.),
                )
            }
        }
        let reference_ms = reference_start.elapsed().as_secs_f64() * 1000.;
        for sample in 0..self.n {
            if cancel.load(Ordering::Relaxed) {
                return Err("image job cancelled".into());
            }
            let seed = self.seed.wrapping_add(sample as u64);
            let mut rgb = match manifest {
                Manifest::ZImageTurbo { .. } | Manifest::Schnell { .. } | Manifest::Dev { .. } => {
                    manifest
                        .pipeline()
                        .unwrap()
                        .generate(self, mode, seed, threads, cancel, stages)?
                }
                Manifest::Ideogram {
                    text_encoder,
                    transformer,
                    vae,
                    stats,
                    hmx,
                } => {
                    let mut spare = None;
                    let (text, use_hmx) = if let Some(pair) = prompt.take() {
                        pair
                    } else {
                        let mut device = if threshold > 0. && hmx.is_some() {
                            match open_hmx() {
                                Ok(dev) => Some(dev),
                                Err(err) => {
                                    eprintln!("Ideogram using CPU/GPU fallback ({err})");
                                    None
                                }
                            }
                        } else {
                            None
                        };
                        let supports_w8 = device.as_mut().is_some_and(|dev| dev.supports_w8a8());
                        let use_hmx =
                            supports_w8 || (device.is_some() && matches!(hmx, Some(Hmx::Fp16)));
                        let backend = if let Some(backend) = device.filter(|_| use_hmx) {
                            qwen3_te::TeBackend::NpuGgml {
                                backend,
                                opts: qwen3_te::npu::NpuOpts {
                                    weights: if matches!(hmx, Some(Hmx::Fp16)) {
                                        oxn::wfmt::WFmt::Fp16
                                    } else {
                                        oxn::wfmt::WFmt::W8
                                    },
                                    budget_bytes: ENCODER_BUDGET,
                                    kc_max: 0,
                                    pack_threads: threads,
                                    io_threads: threads,
                                },
                            }
                        } else if threshold > 0. {
                            qwen3_te::TeBackend::CpuAuto
                        } else {
                            qwen3_te::TeBackend::CpuF32
                        };
                        let key = TextKey {
                            file: Some(Stamp::read(text_encoder)?),
                            prompt: self.prompt.clone(),
                            mode: if enabled { "w8".into() } else { mode.into() },
                            arithmetic: backend.arith(),
                            threads,
                            klein: false,
                            edit: !refs.is_empty(),
                            w4: matches!(hmx, Some(Hmx::W4A8)),
                        };
                        let mut backend = Some(backend);
                        let text = stages
                            .conditioning(key, || {
                                Ok(Conditioning {
                                    ctx: qwen3_te::ideogram46_with_precision(
                                        text_encoder,
                                        &self.prompt,
                                        !refs.is_empty(),
                                        threads,
                                        backend.take().expect("single encoder load"),
                                        matches!(hmx, Some(Hmx::W4A8)),
                                    )?,
                                    n: 0,
                                    ctx_dim: 0,
                                })
                            })?
                            .ctx;
                        // On a prompt hit the encoder never consumed its device.
                        if let Some(qwen3_te::TeBackend::NpuGgml { backend, .. }) = backend {
                            spare = Some(backend);
                        }
                        (text, use_hmx)
                    };
                    if sample + 1 < self.n {
                        prompt = Some((text.clone(), use_hmx));
                    }
                    let spare = std::cell::RefCell::new(spare);
                    let open = || {
                        #[cfg(feature = "npu-device")]
                        if enabled {
                            let available = oxn::linear::stream::HostWeights::available();
                            let limit = if available >= 18 << 30 {
                                4
                            } else if available >= 16 << 30 {
                                3
                            } else if available >= 12 << 30 {
                                2
                            } else {
                                1
                            };
                            let requested = std::env::var("OXE_IDEOGRAM_PDS")
                                .ok()
                                .and_then(|s| s.parse::<usize>().ok())
                                .unwrap_or(
                                    if matches!(
                                        oxn::linear::stream::ideogram_format(),
                                        oxn::wfmt::DenseWFmt::W8A8 { k_blk: 512, .. }
                                    ) {
                                        3
                                    } else {
                                        4
                                    },
                                );
                            for count in (2..=limit.min(requested)).rev() {
                                drop(spare.borrow_mut().take());
                                if let Ok(dev) = oxn::device::Device::open(count) {
                                    return Ok(Box::new(dev) as Box<dyn oxn::Backend>);
                                }
                            }
                        }
                        spare.borrow_mut().take().map_or_else(open_hmx, Ok)
                    };
                    let decoder_key = (Stamp::read(vae)?, "ideogram", packed_cpu);
                    let request_decoder = RequestDecoder::new(decoder_key.clone(), || {
                        image_vae::VaeDecoder::from_safetensors(&SafeTensors::streamed(vae)?, 32)
                    });
                    let (z, cache) = {
                        let start = std::time::Instant::now();
                        let key = shard_key(transformer)?;
                        let (source, hit) = match stages.transformer.take() {
                            Some(Transformer::Streamed(k, source)) if k == key => (*source, true),
                            _ => (Shards::open(transformer)?, false),
                        };
                        let dit_event = stages.events.len();
                        stages.record("dit", hit, start);
                        let result = {
                            let accelerated = hmx.filter(|_| use_hmx).map(|fmt| {
                                let format = match fmt {
                                    Hmx::W4A8 => image_npu::plan::ImageFormat::W4A8,
                                    Hmx::W8A8 => image_npu::plan::ImageFormat::W8A8,
                                    Hmx::Fp16 => image_npu::plan::ImageFormat::Fp16,
                                };
                                let mut hmx =
                                    image_npu::hybrid::IdeogramHmx::new(&source, &open, format)
                                        .with_cache(transformer);
                                hmx.default_attention = enabled
                                    && grid == (32, 32)
                                    && refs.is_empty()
                                    && matches!((mode, steps), ("turbo", 6) | ("fast", 8));
                                hmx.resume(
                                    session
                                        .take()
                                        .filter(|(stamp, _)| stamp == &key)
                                        .map(|(_, s)| s),
                                    warm.take().filter(|w| w.stamp == key).map(|w| {
                                        hmx.tensors.replace(w.tensors);
                                        w.host
                                    }),
                                );
                                hmx.cancel = Some(cancel);
                                hmx
                            });
                            stages.events.last_mut().unwrap()["backend"] =
                                json!(if accelerated.is_some() {
                                    "npu"
                                } else {
                                    "unknown"
                                });
                            let backend: &dyn image_dit::ideogram46::Weights = match &accelerated {
                                Some(h) => h,
                                None => &source,
                            };
                            let weights = Interruptible { backend, cancel };
                            let sampling = std::time::Instant::now();
                            let result = Sampling {
                                graph: Graph::native(threads),
                                weights: &weights,
                                grid,
                                steps,
                                threshold,
                            }
                            .run_observed(
                                text,
                                &packed,
                                &grids,
                                seed,
                                self.guidance.as_deref(),
                                |current, z, velocity, t| {
                                    self.step(
                                        current,
                                        steps,
                                        original.as_ref().zip(mask.as_ref()),
                                        || {
                                            let decoder =
                                                request_decoder.preview(stages, cancel)?;
                                            if !decoder.fits_flux2_budget() {
                                                return Err("VAE shape".into());
                                            }
                                            let (h, w, tokens) =
                                                ideogram_preview(grid, z, velocity, t);
                                            let planes = decoder.decode_fast(
                                                &stats.unpack(&tokens),
                                                128,
                                                h,
                                                w,
                                                threads,
                                            )?;
                                            Ok(image_vae::parallel_rgb(
                                                &planes,
                                                h * 16,
                                                w * 16,
                                                threads,
                                                true,
                                            ))
                                        },
                                    )
                                },
                            )?;
                            stages.events[dit_event]["sample_ms"] =
                                json!(sampling.elapsed().as_secs_f64() * 1000.);
                            if let Some(mut hmx) = accelerated {
                                if sample + 1 < self.n || (vae_hmx && !keep_host) {
                                    session = hmx.into_session().map(|s| (key.clone(), s));
                                } else if keep_host {
                                    let tensors = hmx.tensors.take();
                                    let mut resident =
                                        if oxn::linear::stream::HostWeights::available() >= 6 << 30
                                        {
                                            hmx.take_resident(stages.ideogram_device_budget())
                                        } else {
                                            None
                                        };
                                    if let Some(host) = if let Some(window) = &mut resident {
                                        Some(window.take_host().unwrap_or_default())
                                    } else if vae_hmx {
                                        session = hmx.into_session().map(|s| (key.clone(), s));
                                        session.as_mut().and_then(|(_, s)| s.take_host())
                                    } else {
                                        hmx.into_host()
                                    } {
                                        if oxn::linear::stream::HostWeights::available() >= 4 << 30
                                        {
                                            stages.ideogram_w8 = Some(cache::WarmIdeogram {
                                                stamp: key.clone(),
                                                format: oxn::linear::stream::ideogram_format(),
                                                session: resident,
                                                host,
                                                tensors,
                                            });
                                        }
                                    }
                                }
                            }
                            result
                        };
                        // Keep GGUF mappings request-local.
                        if stages.can_keep_transformer()
                            && transformer.extension().is_none_or(|e| e != "gguf")
                            && !cfg!(all(target_os = "macos", target_arch = "aarch64"))
                        {
                            stages.transformer = Some(Transformer::Streamed(key, Box::new(source)));
                        }
                        result
                    };
                    skips += cache.skips;
                    frozen += cache.frozen;
                    pruned += cache.pruned;
                    rejected += cache.rejected;
                    drift = cache.last_relative_l1;
                    drop(cache);
                    self.stage("decoding");
                    let dec = request_decoder.finish(stages)?.with_cancel(cancel.clone());
                    if !dec.fits_flux2_budget() {
                        return Err("VAE shape".into());
                    }
                    let decode = if packed_cpu {
                        image_vae::VaeDecoder::decode_fast
                    } else {
                        image_vae::VaeDecoder::decode
                    };
                    let vae_start = std::time::Instant::now();
                    let planes = if vae_hmx {
                        let ctx = session
                            .as_mut()
                            .map(|(_, s)| s)
                            .or_else(|| stages.ideogram_w8.as_mut()?.session.as_mut())
                            .map(|s| s.vae_context());
                        let latent = stats.unpack(&z);
                        let result = dec.decode_fast_hmx(
                            &latent,
                            128,
                            grid.0,
                            grid.1,
                            threads,
                            oxn::linear::stream::HostWeights::available(),
                            ctx,
                        );
                        if session.is_none() {
                            let budget = stages.ideogram_device_budget();
                            if let Some(warm) = stages.ideogram_w8.as_mut() {
                                if warm.session.as_mut().is_some_and(|s| !s.finish_vae(budget)) {
                                    warm.session = None;
                                }
                            }
                        }
                        let (planes, calls) = result?;
                        if calls > 0 {
                            stages.record_vae_hmx(vae_start);
                        }
                        if paired {
                            if calls == 0 {
                                return Err("no Ideogram VAE HMX dispatch".into());
                            }
                            let cpu = dec.decode_fast(&latent, 128, grid.0, grid.1, threads)?;
                            stages.reference_png = Some(image_vae::png::encode_png(
                                &image_vae::parallel_rgb(&cpu, height, width, threads, true),
                            )?);
                        }
                        planes
                    } else {
                        decode(&dec, &stats.unpack(&z), 128, grid.0, grid.1, threads)?
                    };
                    stages.keep_decoder(decoder_key, dec);
                    if !planes.iter().all(|v| v.is_finite()) {
                        return Err("non-finite Ideogram decode".into());
                    }
                    profile_time("vae", vae_start);
                    image_vae::parallel_rgb(&planes, height, width, threads, true)
                }
                Manifest::Klein {
                    text_encoder,
                    transformer,
                    vae,
                    npu_encoder,
                    npu_dit,
                } => {
                    if !refs.is_empty() {
                        return Err("klein supports generation only".into());
                    }
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    let (metal, resident) = match std::env::var("OXE_KLEIN_METAL").as_deref() {
                        Ok("resident") if threshold > 0. => (true, true),
                        Ok("1") if threshold > 0. => (true, false),
                        _ => (false, false),
                    };
                    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
                    let (metal, resident) = (false, false);
                    if metal
                        && (!packed_cpu || grid != (64, 64) || vae_hmx || *npu_dit || *npu_encoder)
                    {
                        return Err(
                            "Metal Klein requires 1024-square packed generation without NPU".into(),
                        );
                    }
                    // Keep strict arithmetic unchanged. One bounded placement leaves
                    // CMA room for activation, output and FastRPC command buffers.
                    let key = TextKey {
                        file: Some(Stamp::read(text_encoder)?),
                        prompt: self.prompt.clone(),
                        mode: mode.into(),
                        arithmetic: format!("klein-512-{packed_cpu}-{npu_encoder}"),
                        threads,
                        klein: true,
                        edit: false,
                        w4: false,
                    };
                    let mut fallback = false;
                    let mut used_npu = false;
                    let te = stages.klein_conditioning(
                        key.clone(),
                        *npu_encoder && packed_cpu,
                        |use_npu| {
                            used_npu = use_npu;
                            let backend = if let Some(backend) = klein_device(use_npu)? {
                                qwen3_te::TeBackend::NpuGgml {
                                    backend,
                                    opts: qwen3_te::npu::NpuOpts {
                                        weights: oxn::wfmt::WFmt::W8,
                                        budget_bytes: ENCODER_BUDGET,
                                        kc_max: 0,
                                        pack_threads: threads,
                                        io_threads: threads,
                                    },
                                }
                            } else if packed_cpu {
                                fallback = use_npu;
                                qwen3_te::TeBackend::CpuAuto
                            } else {
                                qwen3_te::TeBackend::CpuF32
                            };
                            let te = qwen3_te::encode_prompt(
                                text_encoder,
                                &self.prompt,
                                backend,
                                threads,
                                512,
                            )
                            .map_err(|e| format!("klein encoder: {e:?}"))?;
                            Ok(Conditioning {
                                ctx: te.ctx,
                                n: te.n,
                                ctx_dim: te.ctx_dim,
                            })
                        },
                    )?;
                    let event = stages.events.last_mut().unwrap();
                    if event["hit"] == false {
                        event["backend"] = json!(if used_npu && !fallback { "npu" } else { "cpu" });
                    }
                    // Never reuse CPU output under the accelerated encoder key.
                    if fallback {
                        stages.forget_conditioning(&key);
                    }
                    let inp = crate::FlowInputs {
                        n_img: count,
                        n_txt: te.n,
                        img0: crate::noise::sdcpp_initial_tokens(seed, grid.0, grid.1, 128),
                        txt: te.ctx,
                        pe: crate::pe::flux2_pe(te.n, grid),
                        sigmas: crate::schedule::flux2_sigmas(steps as u32, count)[..steps]
                            .to_vec(),
                        sigma_end: 0.,
                    };
                    let load = std::time::Instant::now();
                    let observe = |i: usize, x: &[f32], v: &[f32]| {
                        self.step(i + 1, steps, original.as_ref().zip(mask.as_ref()), || {
                            let (h, w, mut z) = preview_tokens(grid, x);
                            let (_, _, vel) = preview_tokens(grid, v);
                            let (sigma, next) = inp.sigma_pair(i);
                            for (a, b) in z.iter_mut().zip(vel) {
                                *a += (next - sigma) * b;
                            }
                            let nchw = crate::latent::tokens_to_nchw(&z, 128, h, w)?;
                            let latent = crate::latent::diffusion_to_vae_latents(&nchw, 128, h, w)?;
                            let dec = image_vae::load_decoder(vae)?.with_cancel(cancel.clone());
                            if !dec.fits_flux2_budget() {
                                return Err("VAE shape".into());
                            }
                            image_vae::decode_with(&dec, &latent, 128, h, w, threads)
                        })
                    };
                    let sample = |model: &mut dyn image_dit::model::DitBackend| {
                        eprintln!("klein transformer load+pack {:?}", load.elapsed());
                        let mut step = std::time::Instant::now();
                        crate::full_ref::with_cancel(cancel, || {
                            crate::sampler::run_flow_inputs_cancellable(
                                model,
                                &inp,
                                cancel,
                                &mut |i, x, v| {
                                    observe(i, x, v);
                                    eprintln!("klein step {i} {:?}", step.elapsed());
                                    step = std::time::Instant::now();
                                },
                            )
                        })
                    };
                    let mut transient = None;
                    let z = if resident {
                        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                        {
                            use image_dit::fast_model::{resident::ResidentKlein, GgufSource};
                            stages.transformer = None;
                            let mut cpus = sched::placement::cluster_strided_cpus(
                                &sched::online_allowed_cpus(),
                            );
                            cpus.truncate(threads);
                            if cpus.is_empty() || te.n != 512 || te.ctx_dim != 7680 {
                                return Err(
                                    "unsupported Metal Klein conditioning or placement".into()
                                );
                            }
                            let pool = sched::DetachedPool::new(
                                &cpus,
                                std::time::Duration::from_micros(200),
                            )
                            .map_err(|e| e.to_string())?;
                            let mut model = {
                                let g = gguf::Gguf::open(transformer).map_err(|e| e.0)?;
                                let src = GgufSource(&g);
                                crate::full_ref::check_klein(&src, te.ctx_dim)?;
                                ResidentKlein::for_mode(&src, &pool, mode)?
                            };
                            let load_ms = load.elapsed().as_secs_f64() * 1000.;
                            let sampling = std::time::Instant::now();
                            let result = crate::sampler::run_checked(
                                &inp,
                                cancel,
                                &mut { observe },
                                |input| model.step(input),
                            )?;
                            stages.events.push(json!({
                                "stage": "dit",
                                "hit": false,
                                "ms": load_ms,
                                "sample_ms": sampling.elapsed().as_secs_f64()*1000.,
                                "backend": "metal-resident"
                            }));
                            result
                        }
                        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
                        unreachable!()
                    } else if packed_cpu {
                        use image_dit::fast_model::{FastModel, GgufSource};
                        let mut cpus = sched::placement::compute_cpus();
                        cpus.truncate(threads);
                        if cpus.is_empty() {
                            return Err("no available image CPUs".into());
                        }
                        if stages.pool.as_ref().is_none_or(|p| p.cpus() != cpus) {
                            stages.pool = Some(
                                sched::DetachedPool::new(
                                    &cpus,
                                    std::time::Duration::from_micros(200),
                                )
                                .map_err(|e| e.to_string())?,
                            );
                        }
                        let cpu_rows_pct = if *npu_dit { klein_cpu_rows() } else { 0 };
                        let full = klein_full_hmx(
                            mode,
                            cpu_rows_pct,
                            std::env::var("OXE_KLEIN_FULL_HMX").ok().as_deref(),
                        );
                        let retain = if cpu_rows_pct > 0 {
                            stages.can_keep_split()
                        } else {
                            stages.can_keep_transformer()
                        };
                        let pool = stages.pool.as_ref().unwrap();
                        let key = Stamp::read(transformer)?;
                        let cached = match stages.transformer.take() {
                            Some(Transformer::Packed(k, dim, w))
                                if !metal && !*npu_dit && k == key && dim == te.ctx_dim =>
                            {
                                Some(w)
                            }
                            Some(Transformer::NpuPacked(k, dim, pct, was_full, w))
                                if *npu_dit
                                    && was_full == full
                                    && pct == cpu_rows_pct
                                    && k == key
                                    && dim == te.ctx_dim =>
                            {
                                Some(w)
                            }
                            _ => None,
                        };
                        let hit = cached.is_some();
                        let mut model = if let Some(weights) = cached {
                            weights.bind(pool)
                        } else {
                            let g = gguf::Gguf::open(transformer).map_err(|e| e.0)?;
                            let src = GgufSource(&g);
                            crate::full_ref::check_klein(&src, te.ctx_dim)?;
                            // FastModel panels the linears while preserving global attention.
                            // Two contiguous groups preserve the total weight budget
                            // without exceeding a single PD's mapping limit.
                            #[cfg(feature = "npu-device")]
                            let dual = if *npu_dit
                                && oxn::linear::stream::HostWeights::available() >= 12 << 30
                            {
                                oxn::device::Device::open(2)
                                    .ok()
                                    .map(|d| Box::new(d) as Box<dyn oxn::Backend>)
                            } else {
                                None
                            };
                            #[cfg(not(feature = "npu-device"))]
                            let dual: Option<Box<dyn oxn::Backend>> = None;
                            let device = match dual {
                                Some(d) => Some(d),
                                None => klein_device(*npu_dit)?,
                            }
                            .map(|backend| {
                                let mut budget_bytes = klein_hmx_budget(
                                    std::fs::read_to_string("/proc/meminfo")
                                        .as_deref()
                                        .unwrap_or_default(),
                                );
                                if !full {
                                    budget_bytes = budget_bytes.min(3090 << 20);
                                }
                                // 2048-token FP16 panels. The widest input is h+mlp,
                                // and the widest output is 3*h+2*mlp.
                                (
                                    backend,
                                    image_dit::npu::NpuConfig {
                                        budget_bytes,
                                        kc_max: 3072,
                                        ycol: true,
                                        pack_threads: threads,
                                        cpu_rows_pct,
                                        weights: oxn::wfmt::WFmt::W8,
                                        max_blob_bytes: 0,
                                        audit: false,
                                        act_bytes: 48 << 20,
                                        out_bytes: 108 << 20,
                                    },
                                )
                            });
                            FastModel::from_source_hmx(
                                &src,
                                pool,
                                if metal {
                                    image_dit::fast::FastConfig {
                                        chunk1: 32,
                                        chunk2: 32,
                                        ..Default::default()
                                    }
                                } else {
                                    Default::default()
                                },
                                device,
                                true,
                            )?
                        }
                        .with_cancel(cancel.clone());
                        if oxn::linear::selective_klein_enabled()
                            && (cpu_rows_pct != 0
                                || model
                                    .npu_stats()
                                    .is_none_or(|s| s.w8a8_linears != 80 || s.cpu_linears != 0))
                        {
                            return Err("selective Klein requires 80 resident W8A8 projections and no CPU split".into());
                        }
                        if !metal {
                            model.temporal_cache(mode, steps);
                        }
                        let load_ms = load.elapsed().as_secs_f64() * 1000.;
                        let sampling = std::time::Instant::now();
                        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                        let result = if metal {
                            crate::sampler::run_checked(&inp, cancel, &mut { observe }, |input| {
                                model.forward_metal(input).map_err(String::from)
                            })?
                        } else {
                            sample(&mut model)?
                        };
                        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
                        let result = sample(&mut model)?;
                        let sample_ms = sampling.elapsed().as_secs_f64() * 1000.;
                        skips += model.temporal_hits();
                        if let Some(stats) = model.npu_stats() {
                            eprintln!(
                                "klein DiT HMX linears={} w8a8={} CPU={} bytes={} pack_s={:.6} reserve_s={:.6} slots={} last_step_calls={} dsp_us={}",
                                stats.linears,
                                stats.w8a8_linears,
                                stats.cpu_linears,
                                stats.weights_bytes,
                                stats.pack_s,
                                stats.reserve_s,
                                stats.mapped_slots,
                                stats.calls,
                                stats.dsp_us
                            );
                        }
                        let accelerated = model.npu_stats().is_some();
                        let packed = model.into_packed();
                        stages
                            .events
                            .push(json!({"stage":"dit","hit":hit,"ms":load_ms,"sample_ms":sample_ms,"backend":if metal{"metal"}else if accelerated{"npu"}else{"cpu"}}));
                        if retain && !metal {
                            let packed = Box::new(packed);
                            stages.transformer = Some(if accelerated {
                                Transformer::NpuPacked(key, te.ctx_dim, cpu_rows_pct, full, packed)
                            } else {
                                Transformer::Packed(key, te.ctx_dim, packed)
                            });
                        } else if vae_hmx && accelerated {
                            transient = Some(packed);
                        }
                        result
                    } else {
                        let key = Stamp::read(transformer)?;
                        let (mut model, hit) = match stages.transformer.take() {
                            Some(Transformer::Reference(k, t, m)) if k == key && t == threads => {
                                (*m, true)
                            }
                            _ => (crate::RefModel::open(transformer, threads)?, false),
                        };
                        let dims = model.dims();
                        if dims.block != image_dit::types::Dims::KLEIN_4B
                            || (dims.ctx_dim, dims.in_ch, dims.out_ch) != (te.ctx_dim, 128, 128)
                        {
                            return Err("klein shape mismatch".into());
                        }
                        stages.record("dit", hit, load);
                        stages.events.last_mut().unwrap()["backend"] = json!("cpu");
                        let sampling = std::time::Instant::now();
                        let result = sample(&mut model)?;
                        stages.events.last_mut().unwrap()["sample_ms"] =
                            json!(sampling.elapsed().as_secs_f64() * 1000.);
                        if stages.can_keep_transformer() && bytes(transformer)? <= 5 << 30 {
                            model.clear_prompt();
                            stages.transformer =
                                Some(Transformer::Reference(key, threads, Box::new(model)));
                        }
                        result
                    };
                    if cancel.load(Ordering::Relaxed) {
                        return Err("image job cancelled".into());
                    }
                    if !z.iter().all(|v| v.is_finite()) {
                        return Err("nonfinite klein latent".into());
                    }
                    let nchw = crate::latent::tokens_to_nchw(&z, 128, grid.0, grid.1)?;
                    let latent =
                        crate::latent::diffusion_to_vae_latents(&nchw, 128, grid.0, grid.1)?;
                    let t = std::time::Instant::now();
                    let key = (Stamp::read(vae)?, "klein", packed_cpu);
                    let dec = stages
                        .decoder(key.clone(), || image_vae::load_decoder(vae))?
                        .with_cancel(cancel.clone());
                    eprintln!("vae_load {:?}", t.elapsed());
                    let t = std::time::Instant::now();
                    if !dec.fits_flux2_budget() {
                        return Err("VAE shape".into());
                    }
                    let rgb = if packed_cpu {
                        let ctx = match stages.transformer.as_mut() {
                            Some(Transformer::NpuPacked(.., packed)) if vae_hmx => {
                                packed.vae_context()
                            }
                            _ => transient.as_mut().and_then(|p| p.vae_context()),
                        };
                        let fused = matches!(
                            std::env::var("OXE_VAE_HMX").as_deref(),
                            Ok("fused" | "graph")
                        );
                        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                        let planes = if resident {
                            Some(dec.resident_metal()?(&latent)?)
                        } else if metal {
                            Some(dec.decode_metal(&latent, 128, grid.0, grid.1, threads)?)
                        } else {
                            None
                        };
                        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
                        let planes: Option<Vec<f32>> = None;
                        let (planes, calls) = if let Some(planes) = planes {
                            (planes, 0)
                        } else {
                            if fused && ctx.is_none() {
                                return Err("fused VAE requires a retained HMX session".into());
                            }
                            let (planes, calls) = dec.decode_fast_hmx(
                                &latent,
                                128,
                                grid.0,
                                grid.1,
                                threads,
                                oxn::linear::stream::HostWeights::available(),
                                ctx,
                            )?;
                            if fused && calls == 0 {
                                return Err("no fused Klein VAE dispatch".into());
                            }
                            (planes, calls)
                        };
                        if calls > 0 {
                            stages.record_vae_hmx(t);
                        }
                        if paired {
                            if calls == 0 {
                                return Err("no Klein VAE HMX dispatch".into());
                            }
                            let cpu = if fused {
                                dec.decode_cpu(&latent, 128, grid.0, grid.1, threads)?
                            } else {
                                dec.decode_fast(&latent, 128, grid.0, grid.1, threads)?
                            };
                            stages.reference_png = Some(image_vae::png::encode_png(
                                &image_vae::parallel_rgb(&cpu, height, width, threads, false),
                            )?);
                        }
                        if !planes.iter().all(|v| v.is_finite()) {
                            return Err("non-finite Klein decode".into());
                        }
                        image_vae::parallel_rgb(&planes, height, width, threads, false)
                    } else {
                        image_vae::decode_with(&dec, &latent, 128, grid.0, grid.1, threads)?
                    };
                    stages.keep_decoder(key, dec);
                    profile_time("vae", t);
                    rgb
                }
                #[cfg(debug_assertions)]
                Manifest::Test => {
                    if count > if cfg!(test) { 1024 } else { 256 } {
                        return Err("fixture size".into());
                    }
                    let key = TextKey {
                        file: None,
                        prompt: self.prompt.clone(),
                        mode: mode.into(),
                        arithmetic: "fixture".into(),
                        threads,
                        klein: false,
                        edit: !refs.is_empty(),
                        w4: false,
                    };
                    let text = stages
                        .conditioning(key, || {
                            let mut text = vec![0.; 52];
                            for (i, b) in self.prompt.bytes().enumerate() {
                                text[i % 52] += b as f32 / 255.
                            }
                            Ok(Conditioning {
                                ctx: text,
                                n: 1,
                                ctx_dim: 52,
                            })
                        })?
                        .ctx;
                    let (z, cache) = Sampling {
                        graph: miniature(2),
                        weights: &Interruptible {
                            backend: &Fixture,
                            cancel,
                        },
                        grid,
                        steps,
                        threshold,
                    }
                    .run_observed(
                        text,
                        &packed,
                        &grids,
                        seed,
                        None,
                        |current, z, _, _| {
                            self.step(current, steps, original.as_ref().zip(mask.as_ref()), || {
                                Ok(Rgb {
                                    width,
                                    height,
                                    data: (0..width * height * 3)
                                        .map(|i| (128. + 32. * z[i % z.len()]) as u8)
                                        .collect(),
                                })
                            })
                        },
                    )?;
                    skips += cache.skips;
                    frozen += cache.frozen;
                    pruned += cache.pruned;
                    rejected += cache.rejected;
                    drift = cache.last_relative_l1;
                    drop(cache);
                    Rgb {
                        width,
                        height,
                        data: (0..width * height * 3)
                            .map(|i| (128. + 32. * z[i % z.len()]) as u8)
                            .collect(),
                    }
                }
            };
            if self.output.restore_original_size {
                rgb = geometry::resize(rgb, self.output.delivered);
            }
            if let Some(src) = &original {
                if stages.pool.is_none() && rgb.height >= 256 {
                    let mut cpus = sched::placement::compute_cpus();
                    cpus.truncate(threads);
                    if cpus.len() > 1 {
                        stages.pool =
                            sched::DetachedPool::new(&cpus, std::time::Duration::from_micros(200))
                                .ok();
                    }
                }
                restore(
                    &mut rgb,
                    src,
                    mask.as_ref(),
                    self.snapback,
                    stages.pool.as_ref().map(|p| p as &dyn sched::Team),
                );
            }
            self.stage("encoding");
            let encoding = std::time::Instant::now();
            let encoded = if self.output_format == "jpeg" && raw.is_none() {
                let mut jpeg = Vec::new();
                image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 95)
                    .encode(
                        &rgb.data,
                        rgb.width as u32,
                        rgb.height as u32,
                        image::ExtendedColorType::Rgb8,
                    )
                    .map_err(|e| e.to_string())?;
                jpeg
            } else {
                image_vae::png::encode_png(&rgb)?
            };
            if let Some(dst) = raw.take() {
                *dst = encoded;
                return Ok(Value::Null);
            }
            let mut entry = serde_json::Map::new();
            entry.insert("b64_json".into(), Value::String(STANDARD.encode(encoded)));
            data.push(Value::Object(entry));
            encode_time += encoding.elapsed();
            profile_time(&self.output_format, encoding);
        }
        let encode_ms = encode_time.as_secs_f64() * 1000.;
        let mut response = json!({
            "created":std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_secs(),
            "data":null,
            "oxe":{
                "width":self.output.delivered.0, "height":self.output.delivered.1,
                "mode":mode, "seed":self.seed, "steps":steps,
                "reference_cache_hits":reference_cache_hits,
                "timings":{
                    "total_ms":start.elapsed().as_secs_f64()*1000.,
                    "reference_ms":reference_ms, (format!("{}_ms",self.output_format)):encode_ms
                },
                "stage_cache":std::mem::take(&mut stages.events),
                "skips":skips, "rejected":rejected, "pruned_patches":pruned,
                "frozen_patches":frozen, "last_relative_l1":drift, "snapback":self.snapback
            }
        });
        response["data"] = Value::Array(data);
        if self.output_format == "png" {
            response["oxe"]["png_ms"] = json!(encode_ms);
        }
        self.annotate(&mut response);
        self.settings(&mut response, manifest, mode);
        Ok(response)
    }
}

pub fn first_png(bytes: &[u8]) -> Result<Vec<u8>> {
    let png = first_image(bytes)?;
    if !png.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err("invalid PNG response".into());
    }
    Ok(png)
}

pub fn first_image(bytes: &[u8]) -> Result<Vec<u8>> {
    // Borrow unescaped base64 directly from the wire. Skip metadata
    // without constructing a second owned JSON tree.
    #[derive(Deserialize)]
    struct Response<'a> {
        #[serde(borrow)]
        data: Vec<Entry<'a>>,
    }
    #[derive(Deserialize)]
    struct Entry<'a> {
        #[serde(borrow)]
        b64_json: Option<std::borrow::Cow<'a, str>>,
    }
    let result: Response<'_> =
        serde_json::from_slice(bytes).map_err(|_| "invalid image response")?;
    file(
        result
            .data
            .first()
            .and_then(|e| e.b64_json.as_deref())
            .ok_or("missing image")?,
    )
}
#[test]
fn snapback_mask_is_absolute() {
    let mut rgb = Rgb {
        width: 128,
        height: 128,
        data: vec![240; 128 * 128 * 3],
    };
    let src = RgbaImage::from_pixel(128, 128, image::Rgba([1, 2, 3, 255]));
    let mut mask = src.clone();
    mask[(64, 64)][3] = 0;
    restore(&mut rgb, &src, Some(&mask), true, None);
    for (i, p) in rgb.data.chunks(3).enumerate() {
        if i == 64 * 128 + 64 {
            assert_eq!(p, [240; 3])
        } else {
            assert_eq!(p, [1, 2, 3])
        }
    }
}

#[test]
fn geometry_4k() {
    let parse_size = |size: &str| {
        parse(
            "application/json",
            json!({"model":"art","prompt":"cat","size":size})
                .to_string()
                .as_bytes(),
            false,
        )
    };
    for size in [
        "4096x4096",
        "3840x2160",
        "4096x688",
        "2560x1440",
        "1536x256",
        "2k",
        "4k",
    ] {
        let job = parse_size(size).unwrap();
        if size == "4k" {
            assert_eq!((job.width, job.height), (4096, 4096))
        }
    }
    for size in ["4096x672", "4112x4112", "256x255", "1025x256", "0x0"] {
        assert!(parse_size(size).is_err())
    }
}

#[test]
fn ideogram_generation_schedules_are_scoped() {
    let manifest = Manifest::Ideogram {
        transformer: Default::default(),
        text_encoder: Default::default(),
        vae: Default::default(),
        stats: Stats {
            shift: vec![0.; 128],
            scale: vec![1.; 128],
        },
        hmx: Some(Hmx::W8A8),
    };
    let mut job = parse(
        "application/json",
        br#"{"model":"art","prompt":"card","size":"512x512"}"#,
        false,
    )
    .unwrap();
    assert_eq!(job.sample_steps(&manifest, "strict"), 12);
    assert_eq!(job.sample_steps(&manifest, "fast"), 8);
    assert_eq!(job.sample_steps(&manifest, "turbo"), 6);
    for (quality, steps) in [
        ("low", 6),
        ("medium", 8),
        ("standard", 8),
        ("high", 12),
        ("hd", 12),
        ("auto", 6),
    ] {
        job.quality = Some(quality.into());
        assert_eq!(job.sample_steps(&manifest, "turbo"), steps);
        assert_eq!(
            job.sample_steps(&manifest, "fast"),
            if quality == "auto" { 8 } else { steps }
        );
        assert_eq!(job.sample_steps(&manifest, "strict"), 12);
    }
    job.quality = Some("high".into());
    job.steps = Some(7);
    assert!(job.validate(&manifest, "strict").is_err());
    assert_eq!(job.sample_steps(&manifest, "fast"), 7);
    job.steps = None;
    for (size, edit, fast) in [
        ((512, 512), false, 8),
        ((1024, 768), false, 12),
        ((512, 512), true, 12),
        ((1280, 720), true, 12),
    ] {
        (job.width, job.height) = size;
        job.refs.clear();
        if edit {
            job.refs.push(Reference {
                bytes: vec![],
                geometry: ReferenceGeometry::new((size.0 as u32, size.1 as u32)).unwrap(),
            });
        }
        for quality in [None, Some("auto")] {
            job.quality = quality.map(str::to_owned);
            assert_eq!(job.sample_steps(&manifest, "turbo"), 6);
            assert_eq!(job.sample_steps(&manifest, "fast"), fast);
            assert_eq!(job.sample_steps(&manifest, "strict"), 12);
        }
        job.quality = Some("high".into());
        assert_eq!(job.sample_steps(&manifest, "turbo"), 12);
        job.steps = Some(7);
        assert_eq!(job.sample_steps(&manifest, "turbo"), 7);
        job.steps = None;
    }
    let caps = capabilities(&manifest);
    assert_eq!(
        caps["step_defaults"],
        json!({"strict":12,"fast":12,"turbo":6})
    );
    assert_eq!(
        caps["step_overrides"],
        json!([{"mode":"fast","operation":"generation","size":"512x512","steps":8}])
    );
    assert_eq!(
        caps["quality_steps"],
        json!({"low":6,"medium":8,"standard":8,"high":12,"hd":12})
    );
}

#[test]
fn memory_budget_scales_with_output_and_reference() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let manifest = Manifest::Ideogram {
        transformer: path.clone(),
        text_encoder: path.clone(),
        vae: path,
        stats: Stats {
            shift: vec![0.; 128],
            scale: vec![1.; 128],
        },
        hmx: None,
    };
    let mut job = parse(
        "application/json",
        br#"{"model":"art","prompt":"sky","size":"4k"}"#,
        false,
    )
    .unwrap();
    job.steps = Some(4);
    for (id, mode) in routes(
        "art",
        true,
        Some("art:fast".into()),
        Some("art:turbo".into()),
    ) {
        assert_eq!(job.validate(&manifest, mode).is_ok(), id != "art:strict");
        let expected = if id == "art:strict" { "strict" } else { "fast" };
        assert_eq!(
            job.required(&manifest, mode),
            job.required(&manifest, expected)
        );
    }
    job.steps = Some(12);
    job.validate(&manifest, "strict").unwrap();
    let (_, scratch) = image_dit::ideogram46::vulkan_scratch(true);
    assert_eq!(
        job.required(&manifest, "strict").unwrap(),
        (3 << 30) + (65536 + 2048) * 4608 * 4 * 8 + scratch
    );
    job.width = 512;
    job.height = 512;
    assert_eq!(job.required(&manifest, "strict").unwrap(), 6 << 30);
    job.biggest_reference = 4096 * 4096;
    assert_eq!(job.required(&manifest, "strict").unwrap(), 18 << 30);
}

#[test]
fn klein_manifest_defaults_and_opt_out() {
    let mut raw =
        json!({"architecture":"flux2-klein","transformer":"d","vae":"v","text_encoder":"t"});
    assert_eq!(klein_manifest(raw.clone()), raw);
    for value in [raw.clone(), klein_manifest(raw.clone())] {
        let Manifest::Klein {
            npu_encoder,
            npu_dit,
            ..
        } = serde_json::from_value(value).unwrap()
        else {
            panic!()
        };
        assert_eq!(
            (npu_encoder, npu_dit),
            (klein_npu_default(), klein_npu_default())
        );
    }
    raw["npu_encoder"] = json!(false);
    raw["npu_dit"] = json!(false);
    let m: Manifest = serde_json::from_value(klein_manifest(raw)).unwrap();
    assert!(matches!(
        m,
        Manifest::Klein {
            npu_encoder: false,
            npu_dit: false,
            ..
        }
    ));
    let job = parse(
        "application/json",
        br#"{"model":"art","prompt":"blue","size":"512x512"}"#,
        false,
    )
    .unwrap();
    assert_eq!(job.sample_steps(&m, "turbo"), 3);
    assert_eq!(job.sample_steps(&m, "fast"), 4);
    assert_eq!(job.sample_steps(&m, "strict"), 4);
    assert_eq!(
        capabilities(&m)["step_defaults"],
        json!({"strict":4,"fast":4,"turbo":3})
    );
}

fn profile_time(stage: &str, start: std::time::Instant) {
    if std::env::var("OXE_IMAGE_PROFILE").as_deref() == Ok("1") {
        eprintln!("image {stage}_us={}", start.elapsed().as_micros());
    }
}

#[cfg(test)]
mod edit_tests {
    use super::*;
    fn png(value: u8, w: usize, h: usize) -> Vec<u8> {
        image_vae::png::encode_png(&Rgb {
            width: w,
            height: h,
            data: vec![value; w * h * 3],
        })
        .unwrap()
    }
    fn edit(body: Value) -> Result<Job> {
        parse(
            "application/json",
            &serde_json::to_vec(&body).unwrap(),
            true,
        )
    }
    #[test]
    fn bad_fields_name_the_control() {
        for (field, value) in [
            ("magic_prompt", json!(true)),
            ("quality", json!("best")),
            ("n", json!(0)),
            ("steps", json!(-1)),
            ("caption", json!([])),
            ("output_format", json!("webp")),
            ("background", json!("blue")),
            ("snapback", json!(1)),
        ] {
            let mut body = json!({"model":"art","prompt":"sky"});
            body[field] = value;
            let err = parse(
                "application/json",
                &serde_json::to_vec(&body).unwrap(),
                false,
            )
            .err()
            .unwrap();
            assert!(err.contains(field), "{err}");
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    fn luma_alpha_and_partial_blends() {
        let src = STANDARD.encode(png(50, 256, 256));
        let mut body = json!({"model":"art","image":src,"mask":src,"prompt":"sky","seed":17,"steps":1,"snapback":false});
        let error = edit(body.clone()).err().unwrap();
        assert!(error.contains("transparent") && error.contains("luma"));
        let render = |body| {
            let job = edit(body).unwrap();
            let result = job
                .run(&Manifest::Test, "fast", &Default::default())
                .unwrap();
            decode(&first_png(&serde_json::to_vec(&result).unwrap()).unwrap()).unwrap()
        };
        let mut full = body.clone();
        full.as_object_mut().unwrap().remove("mask");
        let canvas = render(full);
        let alpha = RgbaImage::from_fn(256, 256, |x, _| image::Rgba([0, 0, 0, x as u8]));
        let mut bytes = Cursor::new(vec![]);
        alpha.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        body["mask"] = json!(STANDARD.encode(bytes.into_inner()));
        let output = render(body.clone());
        for (x, y, p) in output.enumerate_pixels() {
            for c in 0..3 {
                let expected = (50 * x + (255 - x) * u32::from(canvas[(x, y)][c]) + 127) / 255;
                assert_eq!(u32::from(p[c]), expected);
            }
        }
        let gray = image::GrayImage::from_fn(256, 256, |x, _| image::Luma([255 - x as u8]));
        let mut bytes = Cursor::new(vec![]);
        gray.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        body["mask_mode"] = json!("luma");
        body["mask"] = json!(STANDARD.encode(bytes.into_inner()));
        assert_eq!(output, render(body.clone()));
        body["output_format"] = json!("jpeg");
        assert!(edit(body).err().unwrap().contains("png"));
    }

    #[cfg(debug_assertions)]
    #[test]
    fn jpeg_batch_effective_metadata() {
        let job=parse("application/json",br#"{"model":"art","prompt":"sky","seed":11,"size":"256x256","steps":1,"quality":"high","output_format":"jpeg","n":2}"#,false).unwrap();
        let result = job
            .run(&Manifest::Test, "turbo", &Default::default())
            .unwrap();
        let meta = &result["oxe"];
        assert_eq!(meta["effective"]["steps"], 1);
        assert_eq!(meta["effective"]["size"], "256x256");
        assert_eq!(meta["effective"]["timings"], meta["timings"]);
        assert_eq!(meta["effective"]["magic_prompt_status"], "off");
        assert_eq!(meta["ignored_fields"], json!(["quality"]));
        assert!(meta["timings"]["jpeg_ms"].is_number());
        assert_eq!(result["data"].as_array().unwrap().len(), 2);
        for item in result["data"].as_array().unwrap() {
            let bytes = file(item["b64_json"].as_str().unwrap()).unwrap();
            assert!(bytes.starts_with(b"\xff\xd8\xff"));
            assert_eq!(decode(&bytes).unwrap().dimensions(), (256, 256));
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    fn live_mask_restores_full_canvas() {
        let src = STANDARD.encode(png(41, 256, 256));
        let mut mask = RgbaImage::from_pixel(256, 256, image::Rgba([255; 4]));
        for y in 96..112 {
            for x in 96..112 {
                mask[(x, y)][3] = 0;
            }
        }
        let mut bytes = Cursor::new(Vec::new());
        mask.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        let job=edit(json!({"model":"art","image":src,"mask":STANDARD.encode(bytes.into_inner()),"prompt":"sky","size":"256x256","steps":4,"snapback":false})).unwrap();
        let cache = ImageStageCache::default();
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        for mode in ["fast", "turbo"] {
            let render = || {
                cache
                    .run(&job, &Manifest::Test, mode, &cancel, 1 << 30)
                    .unwrap()
            };
            let result = render();
            let retained = cache.retained();
            for _ in 0..3 {
                drop(render());
                assert_eq!(cache.retained(), retained);
                assert_eq!(std::sync::Arc::strong_count(&cancel), 1);
            }
            let full = edit(json!({"model":"art","image":src,"prompt":"sky","steps":4,
                    "snapback":false,"seed":job.seed}))
            .unwrap()
            .run(&Manifest::Test, mode, &cancel)
            .unwrap();
            assert_eq!(
                result["oxe"]["pruned_patches"],
                full["oxe"]["pruned_patches"]
            );
            let canvas =
                decode(&file(full["data"][0]["b64_json"].as_str().unwrap()).unwrap()).unwrap();
            let out =
                decode(&file(result["data"][0]["b64_json"].as_str().unwrap()).unwrap()).unwrap();
            let mut changed = false;
            for (x, y, p) in out.enumerate_pixels() {
                if mask[(x, y)][3] == 255 {
                    assert_eq!(&p.0[..3], &[41; 3]);
                } else {
                    assert_eq!(*p, canvas[(x, y)]);
                    changed |= p.0[..3] != [41; 3];
                }
            }
            assert!(changed);
        }
    }
    #[test]
    fn progressive_previews_favor_later_steps() {
        let mut job = parse(
            "application/json",
            br#"{"model":"art","prompt":"sky","stream":true,"size":"1024x1024"}"#,
            false,
        )
        .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        job.events = Some(Box::new(move |e| tx.send(e).unwrap()));
        let (h, w, x) = preview_tokens((64, 64), &vec![0.; 64 * 64 * 128]);
        assert_eq!((h, w, x.len()), (32, 32, 32 * 32 * 128));
        job.step(1, 4, None, || panic!("early preview"));
        job.step(2, 4, None, || panic!("early preview"));
        job.step(3, 4, None, || {
            Ok(Rgb {
                width: 512,
                height: 512,
                data: vec![42; 512 * 512 * 3],
            })
        });
        let ImageEvent::Preview { index, png } = rx.try_recv().unwrap() else {
            panic!()
        };
        assert_eq!(index, 0);
        assert_eq!(decode(&png).unwrap().dimensions(), (512, 512));
        job.step(4, 4, None, || panic!("duplicate preview"));
        for (total, partials, expected) in [
            (12, 1, vec![9]),
            (12, 2, vec![8, 10]),
            (6, 3, vec![3, 4, 5]),
            (3, 3, vec![1, 2]),
            (1, 3, vec![]),
        ] {
            job.partial_images = partials;
            let mut decoded = vec![];
            for i in 1..=total {
                job.step(i, total, None, || {
                    decoded.push(i);
                    Err("skip".into())
                });
            }
            assert_eq!(decoded, expected);
        }
    }
    #[test]
    fn ideogram_preview_projects_to_clean_endpoint_on_subsampled_grid() {
        let z = vec![0.25; 64 * 64 * 128];
        let mut velocity = vec![1.; z.len()];
        velocity[2 * 128] = -1.;
        let (h, w, pixels) = ideogram_preview((64, 64), &z, &velocity, 0.25);
        assert_eq!((h, w, pixels.len()), (32, 32, 32 * 32 * 128));
        assert_eq!((pixels[0], pixels[128]), (1., -0.5));
        assert_eq!(z[128], 0.25);
    }
    #[test]
    fn ordered_inline_references_match_multipart() {
        let images = [png(127, 256, 256), png(48, 273, 260), png(201, 256, 256)];
        let [a, b, c] = images.each_ref().map(|v| STANDARD.encode(v));
        let tensors = |job: Job| {
            job.refs
                .iter()
                .map(|reference| reference.normalized(None).unwrap().data)
                .collect::<Vec<_>>()
        };
        let mut body = vec![];
        for (k, v) in [
            ("model", &b"art"[..]),
            ("prompt", b"sky"),
            ("image", &images[0]),
            ("images[]", &images[1]),
            ("image", &images[2]),
        ] {
            body.extend(
                format!("--b\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n").as_bytes(),
            );
            body.extend(v);
            body.extend(b"\r\n");
        }
        body.extend(b"--b--\r\n");
        let expected = tensors(parse("multipart/form-data; boundary=b", &body, true).unwrap());
        assert_eq!(
            expected.iter().map(|v| v[0]).collect::<Vec<_>>(),
            [127, 48, 201]
        );
        for fields in [
            json!({"image":[a,b,c]}),
            json!({"images":[a,b,c]}),
            json!({"images":[{"image_url":format!("data:image/png;base64,{a}")},{"b64_json":b},c]}),
        ] {
            let mut request = json!({"model":"art","prompt":"sky"});
            request
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            assert_eq!(tensors(edit(request).unwrap()), expected);
        }
        for bad in [
            json!({"image":a,"images":[b]}),
            json!({"images":[{"image_url":a,"b64_json":b}]}),
            json!({"image":"ref.png"}),
            json!({"images":[{"image_url":"https://example.invalid/image.png"}]}),
        ] {
            let mut request = json!({"model":"art","prompt":"sky"});
            request
                .as_object_mut()
                .unwrap()
                .extend(bad.as_object().unwrap().clone());
            assert!(edit(request).is_err());
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    fn aligned_strict_edit_matches_original_fixture_for_each_sample() {
        let src = png(87, 256, 256);
        let job = edit(
            json!({"model":"art","prompt":"x","image":STANDARD.encode(&src),
            "seed":17,"steps":1,"n":2,"snapback":false}),
        )
        .unwrap();
        let result = job
            .run(&Manifest::Test, "strict", &Default::default())
            .unwrap();
        // Recreate the pre-normalization fixture directly from its RGBA pixels.
        let patches: Vec<_> = decode(&src)
            .unwrap()
            .as_raw()
            .chunks(512)
            .map(|c| c[0] as f32 / 255.)
            .collect();
        let mut text = vec![0.; 52];
        text[0] = b'x' as f32 / 255.;
        for i in 0usize..2 {
            let (z, _) = Sampling {
                graph: miniature(2),
                weights: &Fixture,
                grid: (16, 16),
                steps: 1,
                threshold: 0.,
            }
            .run(text.clone(), &patches, &[(1, 1)], 17 + i as u64)
            .unwrap();
            let expected: Vec<_> = z
                .iter()
                .cycle()
                .take(256 * 256 * 3)
                .map(|v| (128. + 32. * v) as u8)
                .collect();
            let actual =
                decode(&file(result["data"][i]["b64_json"].as_str().unwrap()).unwrap()).unwrap();
            assert_eq!(reference_rgb(&actual).data, expected);
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    fn auto_edit_protects_original_pixels_after_resize() {
        let mut src = RgbaImage::new(269, 259);
        for (x, y, p) in src.enumerate_pixels_mut() {
            *p = image::Rgba([x as u8, y as u8, 88, 255]);
        }
        let mut buf = Cursor::new(vec![]);
        src.write_to(&mut buf, image::ImageFormat::Png).unwrap();
        let image = STANDARD.encode(buf.into_inner());
        let job = edit(json!({
            "model":"art", "prompt":"sky", "image":image, "mask": STANDARD.encode(png(0,269,259)), "mask_mode":"luma",
            "seed":71, "steps":1, "snapback":false
        }))
        .unwrap();
        let result = job
            .run(&Manifest::Test, "strict", &Default::default())
            .unwrap();
        assert_eq!(result["oxe"]["width"], 269);
        assert_eq!(result["oxe"]["height"], 259);
        assert_eq!(result["oxe"]["seed"], 71);
        assert_eq!(result["oxe"]["mode"], "strict");
        assert!(result["oxe"]["timings"]["total_ms"].is_number());
        assert_eq!(
            decode(&first_png(&serde_json::to_vec(&result).unwrap()).unwrap()).unwrap(),
            src
        );
    }
}

#[test]
fn intermediate_decodes_are_opt_in() {
    for (stream, partial, expected) in [(false, 3, 0), (true, 0, 0), (true, 3, 3)] {
        let body = json!({"model":"art","prompt":"sky","stream":stream,"partial_images":partial});
        let mut job = parse("application/json", body.to_string().as_bytes(), false).unwrap();
        job.events = Some(Box::new(|_| {}));
        let mut calls = 0;
        for current in 1..=8 {
            job.step(current, 8, None, || {
                calls += 1;
                Err("test".into())
            });
        }
        assert_eq!(calls, expected)
    }
}

#[cfg(test)]
mod photon_tests {
    use super::*;
    #[test]
    fn transfer_codes() {
        for i in 0..=65536 {
            let v = i as f32 / 65536.;
            assert_eq!(encoded(v), transfer(v));
        }
    }
    #[cfg(debug_assertions)]
    #[test]
    fn png_hop_matches_wire() {
        let job = parse(
            "application/json",
            br#"{"model":"art","prompt":"x","size":"256x256","seed":23,"steps":1}"#,
            false,
        )
        .unwrap();
        let cancel = Default::default();
        let wire = job.run(&Manifest::Test, "strict", &cancel).unwrap();
        let raw = job.run_png(&Manifest::Test, "strict", &cancel).unwrap();
        assert_eq!(raw, first_png(&serde_json::to_vec(&wire).unwrap()).unwrap());
    }

    fn compare(w: usize, h: usize) {
        let cpus = sched::online_allowed_cpus();
        let pool = sched::DetachedPool::new(&cpus[..cpus.len().min(8)], std::time::Duration::ZERO)
            .unwrap();
        let src = RgbaImage::from_fn(w as u32, h as u32, |x, y| {
            image::Rgba([x as u8, y as u8, (x + y) as u8, 255])
        });
        let mask = RgbaImage::from_fn(w as u32, h as u32, |x, y| {
            image::Rgba([0, 0, 0, if (x + 2 * y) % 391 < 12 { 0 } else { 210 }])
        });
        let mut serial = reference_rgb(&src);
        for (i, p) in serial.data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            p[0] = p[0].saturating_add(4);
            if (i / w + i % w) % 270 < 72 {
                p[1] = 255 - p[1];
            }
        }
        let mut parallel = Rgb {
            width: w,
            height: h,
            data: serial.data.clone(),
        };
        let now = std::time::Instant::now();
        baseline::restore(&mut serial, &src, Some(&mask), true);
        let elapsed = now.elapsed();
        let now = std::time::Instant::now();
        restore(&mut parallel, &src, Some(&mask), true, Some(&pool));
        eprintln!("{w}x{h} serial={elapsed:?} parallel={:?}", now.elapsed());
        let max = parallel
            .data
            .iter()
            .zip(&serial.data)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap();
        assert_eq!(max, 0);
    }
    #[test]
    fn uneven_bands() {
        compare(329, 519);
    }
    #[test]
    #[ignore = "release timing"]
    fn restore_benchmark() {
        compare(2048, 1080);
        compare(3840, 2160);
    }
    mod baseline {
        use super::*;
        fn lab(p: &[u8]) -> [f32; 3] {
            let [r, g, b] = [p[0], p[1], p[2]].map(|v| {
                let x = v as f32 / 255.;
                if x <= 0.04045 {
                    x / 12.92
                } else {
                    ((x + 0.055) / 1.055).powf(2.4)
                }
            });
            let [x, y, z] = [
                (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047,
                0.2126729 * r + 0.7151522 * g + 0.072175 * b,
                (0.0193339 * r + 0.119192 * g + 0.9503041 * b) / 1.08883,
            ]
            .map(|x| {
                if x > 0.008856 {
                    x.cbrt()
                } else {
                    7.787 * x + 16. / 116.
                }
            });
            [116. * y - 16., 500. * (x - y), 200. * (y - z)]
        }
        fn srgb([l, a, b]: [f32; 3]) -> [u8; 3] {
            let t = (l + 16.) / 116.;
            let [x, y, z] = [t + a / 500., t, t - b / 200.].map(|v| {
                if v > 6. / 29. {
                    v * v * v
                } else {
                    (v - 16. / 116.) / 7.787
                }
            });
            let (x, z) = (x * 0.95047, z * 1.08883);
            [
                3.2404542 * x - 1.5371385 * y - 0.4985314 * z,
                -0.969266 * x + 1.8760108 * y + 0.041556 * z,
                0.0556434 * x - 0.2040259 * y + 1.0572252 * z,
            ]
            .map(|v| {
                let x = if v <= 0.0031308 {
                    12.92 * v
                } else {
                    1.055 * v.powf(1. / 2.4) - 0.055
                };
                (255. * x).round_ties_even() as u8
            })
        }
        fn match_shade(rgb: &mut [u8], src: &RgbaImage, dist: &[f32]) {
            let mut sum = [0f64; 3];
            let mut count = 0;
            for (i, &r) in dist.iter().enumerate() {
                if r > 0. && r < 60. {
                    let a = lab(&src.as_raw()[4 * i..]);
                    let b = lab(&rgb[3 * i..]);
                    for j in 0..3 {
                        sum[j] += f64::from(a[j] - b[j])
                    }
                    count += 1;
                }
            }
            if count > 50 {
                let offset = sum.map(|v| (v / count as f64) as f32);
                for (p, &r) in rgb.chunks_mut(3).zip(dist) {
                    if r < 60. {
                        let mut color = lab(p);
                        for j in 0..3 {
                            color[j] += offset[j]
                        }
                        p.copy_from_slice(&srgb(color))
                    }
                }
            }
        }

        /// Feather changed regions, then apply the independent API protection mask.
        pub(super) fn restore(
            out: &mut Rgb,
            src: &RgbaImage,
            mask: Option<&RgbaImage>,
            snap: bool,
        ) {
            let (w, h) = (out.width, out.height);
            let mut dist = vec![0f32; w * h];
            if snap {
                let delta = image::ImageBuffer::<image::Luma<f32>, Vec<f32>>::from_fn(
                    w as u32,
                    h as u32,
                    |x, y| {
                        let i = (y as usize * w + x as usize) * 3;
                        let sum: u16 = out.data[i..i + 3]
                            .iter()
                            .zip(src[(x, y)].0)
                            .map(|(&a, b)| a.abs_diff(b) as u16)
                            .sum();
                        image::Luma([sum as f32 / 765.])
                    },
                );
                let blur = image::imageops::blur(&delta, 8.);
                for (i, p) in blur.into_raw().into_iter().enumerate() {
                    if p < 15. / 255. {
                        dist[i] = 60.
                    }
                }
                for dir in [1isize, -1] {
                    for k in 0..dist.len() {
                        let i = if dir > 0 { k } else { dist.len() - 1 - k };
                        for (dx, dy, c) in [
                            (-1, 0, 1.),
                            (0, -1, 1.),
                            (-1, -1, 1.4),
                            (1, -1, 1.4),
                            (-2, -1, 2.1969),
                            (2, -1, 2.1969),
                            (-1, -2, 2.1969),
                            (1, -2, 2.1969),
                        ] {
                            let x = (i % w) as isize + dir * dx;
                            let y = (i / w) as isize + dir * dy;
                            if x >= 0 && x < w as isize && y >= 0 && y < h as isize {
                                dist[i] = dist[i].min(dist[y as usize * w + x as usize] + c)
                            }
                        }
                    }
                }
                match_shade(&mut out.data, src, &dist);
            }
            for (i, p) in out.data.chunks_mut(3).enumerate() {
                let a = 1. - dist[i] / 60.;
                let weight = a * a * (3. - 2. * a);
                let keep = mask.map_or(0, |m| m.as_raw()[4 * i + 3] as u32);
                for (v, &original) in p.iter_mut().zip(&src.as_raw()[i * 4..]) {
                    let edited = (original as f32 + weight * (*v as f32 - original as f32)) as u8;
                    *v =
                        ((original as u32 * keep + edited as u32 * (255 - keep) + 127) / 255) as u8;
                }
            }
        }
    }
}

#[cfg(all(test, debug_assertions))]
#[test]
fn progressive_three_frames() {
    let mut job=parse("application/json",br#"{"model":"art","prompt":"sky","size":"512x512","steps":8,"stream":true,"partial_images":3}"#,false).unwrap();
    let start = std::time::Instant::now();
    let (tx, rx) = std::sync::mpsc::channel();
    job.events = Some(Box::new(move |event| {
        if let ImageEvent::Preview { index, png } = event {
            tx.send((index, start.elapsed(), png)).unwrap()
        }
    }));
    job.run(&Manifest::Test, "turbo", &Default::default())
        .unwrap();
    for index in 0..3 {
        let (actual, elapsed, png) = rx.try_recv().unwrap();
        assert_eq!(actual, index);
        assert_eq!(decode(&png).unwrap().dimensions(), (512, 512));
        eprintln!("synthetic preview {index} at {elapsed:?}");
    }
    assert!(rx.try_recv().is_err());
}

#[test]
fn cfg_plan_survives_supervisor_and_rejects_edits() {
    let body=br#"{"model":"art:fast","prompt":"sky","size":"512x512","oxe_mesh_cfg":{"conditioning":17,"guidance":2.0}}"#;
    let job = parse("application/json", body, false).unwrap();
    let forwarded = parse_prepared(&job.worker_body(), false).unwrap();
    let cfg = forwarded.oxe_mesh_cfg.unwrap();
    assert_eq!((cfg.conditioning, cfg.guidance), (17, 2.0));
    assert!(parse("application/json", body, true).is_err());
    let mut bad: Value = serde_json::from_slice(body).unwrap();
    bad["oxe_mesh_cfg"]["guidance"] = json!(99);
    assert!(parse("application/json", bad.to_string().as_bytes(), false).is_err());
}
