use super::*;
use std::io::Cursor;

const PROMPTS: [(&str, &str); 4] = [
    ("oxe_typography","Quote exact lettering, including case and punctuation. Plan hierarchy, margins and contrast. Inspect the preview for spelling and readability at display size."),
    ("oxe_iterative_edit","Inspect the preview. Choose one focused fix, specify what must stay unchanged and edit to a new file. Compare both previews and repeat only if needed."),
    ("oxe_reference_composition","Use image 1 as the canvas. Number each remaining reference in order and assign its style, subject or lettering role explicitly. Preserve unrelated canvas details."),
    ("oxe_structured_caption","Produce or repair an Ideogram 4.6 JSON caption. For generation use high_level_description and compositional_deconstruction with background and elements. For edits use instruction_caption. Verify with oxe_magic_prompt and check verified before rendering."),
];
pub(super) fn prompts() -> Value {
    json!({"prompts":PROMPTS.map(|(name,description)|json!({"name":name,"description":description,"arguments":[]}))})
}
pub(super) fn prompt(params: &Value) -> Option<Value> {
    if params
        .get("arguments")
        .is_some_and(|a| !a.as_object().is_some_and(|o| o.is_empty()))
    {
        return None;
    }
    let (_, text) = PROMPTS.iter().find(|(name, _)| params["name"] == *name)?;
    Some(json!({"messages":[{"role":"user","content":{"type":"text","text":text}}]}))
}

pub(super) fn definitions() -> [Value; 6] {
    let string = json!({"type":"string","minLength":1});
    let refs = json!({"type":"array","items":string,"minItems":1,"maxItems":4});
    let mut props = json!({"model":string,"prompt":string,"size":string,"seed":{"type":"integer","minimum":0},
        "caption":{"type":["string","object"],"description":"Ordered Ideogram caption, as JSON or a JSON string. May replace prompt."},
        "fallback_prompt":string,"prompt_seed":{"type":"integer","minimum":0},"magic_prompt_strict":{"type":"boolean"}});

    let mut magic = props.clone();
    magic["images"] = refs.clone();
    props["output"] = json!({"type":"string","description":"Relative workspace path such as renders/poster.png or renders/photo.jpg"});
    props["steps"] = json!({"type":"integer","minimum":1,"maximum":32,"description":"Explicit denoising step count. Takes precedence over quality. Ideogram Exact requires 12 steps."});
    props["stream"] = json!({"type":"boolean","description":"Send step previews through notifications/oxe/image_preview"});
    props["preview"] = json!({"type":"boolean","default":true});
    props["magic_prompt"] = json!({"type":"string","enum":["off","auto","on"]});
    props["quality"] = json!({"type":"string","enum":["auto","standard","low","medium","high","hd"],"description":"When steps is omitted, Ideogram Fast and Turbo use low (6 steps), medium or standard (8), or high or hd (12). With auto or omitted quality, Ideogram Turbo uses 6 steps for all sizes and edits."});
    props["n"] = json!({"type":"integer","minimum":1,"maximum":4});
    props["partial_images"] = json!({"type":"integer","minimum":0,"maximum":3});
    props["overwrite"] = json!({"type":"boolean","default":false});
    props["output_format"] = json!({"type":"string","enum":["png","jpeg"]});
    let required = &["model", "output"];
    let generate = tool(
        "oxe_generate_image",
        "Choose an installed image route. Quote exact lettering and specify layout. Save to a workspace image and inspect the inline preview before editing. Ideogram Turbo defaults to 6 steps at every size.",
        props.clone(), required,
    );
    props["image"] = string.clone();
    props["images"] = refs;
    props["mask"] = string;
    props["mask_mode"] = json!({"type":"string","enum":["alpha","luma"],"description":"Alpha (default): transparent edits, opaque keeps. Luma: white edits, black keeps. Use PNG output."});
    props["snapback"] = json!({"type":"boolean","description":"Restore unchanged background areas and match original color tone when output dimensions match image 1 (default true when dimensions match)."});
    let mut edit = tool(
        "oxe_edit_image",
        "Use a workspace PNG or JPEG as image 1 (canvas), then number up to three references by role. Request one focused change, preserve other details, save to a workspace image and compare previews. Ideogram Turbo defaults to 6 steps for edits.",
        props, required,
    );
    edit["inputSchema"]["oneOf"] = json!([{"required":["image"]},{"required":["images"]}]);
    let mut alias = edit.clone();
    alias["name"] = json!("edit_image");
    let mut paint = edit.clone();
    paint["name"] = json!("inpaint");
    paint["inputSchema"]["required"]
        .as_array_mut()
        .unwrap()
        .push(json!("mask"));
    let mut tools = [
        alias,
        paint,
        tool(
            "oxe_list_image_models",
            "Discover installed image routes, modes, sizes and editing capabilities.",
            json!({}),
            &[],
        ),
        generate,
        edit,
        tool(
            "oxe_magic_prompt",
            "Expand a brief or verify a structured caption without diffusion.",
            magic,
            &["model"],
        ),
    ];
    for t in &mut tools {
        if t["inputSchema"]["properties"].get("caption").is_some() {
            t["inputSchema"]["anyOf"] = json!([{"required":["prompt"]},{"required":["caption"]}]);
        }
    }
    tools
}

pub(super) fn timeout() -> Result<Duration> {
    let seconds = std::env::var("OXE_MCP_IMAGE_TIMEOUT_SECS").unwrap_or_else(|_| "1800".into());
    seconds
        .parse::<u64>()
        .ok()
        .filter(|s| (1..=86400).contains(s))
        .map(Duration::from_secs)
        .ok_or_else(|| "OXE_MCP_IMAGE_TIMEOUT_SECS must be 1..86400".into())
}

pub(super) enum Event<'a> {
    Preview(&'a str),
    Progress(String),
}

struct Destination {
    name: String,
    dir: std::fs::File,
    leaf: String,
    overwrite: bool,
}
impl Destination {
    fn new(name: String, jpeg: bool, overwrite: bool) -> Result<Self> {
        use nix::{errno::Errno, fcntl::AtFlags, sys::stat::fstatat};
        let (dir, leaf) = workspace(&name, if jpeg { &["jpg", "jpeg"] } else { &["png"] }, true)
            .map_err(|e| format!("output: {e}"))?;
        match fstatat(&dir, leaf.as_str(), AtFlags::AT_SYMLINK_NOFOLLOW) {
            Err(Errno::ENOENT)=>{},
            Ok(info) if overwrite && (info.st_mode & nix::libc::S_IFMT)==nix::libc::S_IFREG=>{},
            Ok(_)=> {
                return Err(format!("output {name} exists. Choose a new output filename or set overwrite for a regular file"))
            }
            Err(e)=>return Err(format!("output: {e}")),
        }
        Ok(Self {
            name,
            dir,
            leaf,
            overwrite,
        })
    }

    fn publish(&self, tmp: tempfile::NamedTempFile) -> Result<()> {
        use nix::fcntl::{renameat, AtFlags, AT_FDCWD};
        if self.overwrite {
            renameat(AT_FDCWD, tmp.path(), &self.dir, self.leaf.as_str())
        } else {
            // Atomic no-clobber even if the file appeared during inference.
            nix::unistd::linkat(
                AT_FDCWD,
                tmp.path(),
                &self.dir,
                self.leaf.as_str(),
                AtFlags::empty(),
            )
        }
        .map_err(|e| format!("output {}: {e}", self.name))
    }
}

fn destinations(out: &str, n: usize, jpeg: bool, overwrite: bool) -> Result<Vec<Destination>> {
    let (stem, ext) = out
        .rsplit_once('.')
        .ok_or("output requires a .png or .jpeg extension")?;
    (1..=n)
        .map(|i| {
            let name = if i == 1 {
                out.to_owned()
            } else {
                format!("{stem}_{i}.{ext}")
            };
            Destination::new(name, jpeg, overwrite)
        })
        .collect()
}

fn result(data: Value) -> Value {
    json!({"isError":false,"content":[{"type":"text","text":data.to_string()}],"structuredContent":data})
}

fn image_models(server: &Server) -> Result<Value> {
    let mut catalog = server.get("/v1/models")?;
    let rows = catalog["data"]
        .as_array_mut()
        .ok_or("invalid model catalog")?;
    rows.retain(|r| r["kind"] == "image" || r["capabilities"]["image_generation"] == true);
    let mut modes = std::collections::BTreeMap::<String, std::collections::BTreeSet<String>>::new();
    let base = |row: &Value| {
        row["base_id"]
            .as_str()
            .or_else(|| row["id"].as_str())
            .unwrap_or_default()
            .to_owned()
    };
    for row in rows.iter() {
        if let Some(mode) = row["mode"].as_str() {
            modes.entry(base(row)).or_default().insert(mode.to_owned());
        }
    }
    for row in rows {
        if let Some(available) = modes
            .get(&base(row))
            .filter(|_| row["capabilities"].is_object())
        {
            row["capabilities"]["modes"] = json!(available);
        }
    }
    Ok(result(catalog))
}

pub(super) fn call(
    server: &Server,
    name: &str,
    args: &Value,
    progress: bool,
    notify: &mut dyn FnMut(Event<'_>) -> Result<()>,
) -> Result<Value> {
    if name == "oxe_list_image_models" {
        return image_models(server);
    }
    if args.get("prompt").is_none() && args.get("caption").is_none() {
        return Err("provide a prompt or a structured caption".into());
    }
    let magic = name == "oxe_magic_prompt";
    let files: Vec<String> = match (args["image"].as_str(), args["images"].as_array()) {
        (None, None) if magic || name == "oxe_generate_image" => vec![],
        (Some(f), None) => vec![f.to_owned()],
        (None, Some(v)) if (1..=4).contains(&v.len()) => {
            v.iter().map(|s| s.as_str().unwrap().to_owned()).collect()
        }
        _ => return Err("choose exactly one image or 1..4 images".into()),
    };
    let mut body = args.clone();
    for key in ["output", "images", "image", "preview", "overwrite", "mask"] {
        body.as_object_mut().unwrap().remove(key);
    }
    if magic {
        body["magic_prompt"] = json!("on");
    }
    let mut remaining = 20 << 20;
    if !files.is_empty() {
        body["image"] = json!(files
            .iter()
            .map(|f| reference(f, &mut remaining, false))
            .collect::<Result<Vec<_>>>()?)
    }
    if let Some(mask) = args["mask"].as_str() {
        body["mask"] = json!(mask_png(mask)?)
    }
    if magic {
        let path = if files.is_empty() {
            "images/prompt"
        } else {
            "images/prompt?edit=1"
        };
        return Ok(result(
            serde_json::from_slice(&server.post(path, body, 256 << 10)?)
                .map_err(|_| "invalid caption response")?,
        ));
    }
    let path = if files.is_empty() {
        "images/generations"
    } else {
        "images/edits"
    };
    let jpeg = args["output_format"] == "jpeg";
    let n = args["n"].as_u64().unwrap_or(1) as usize;
    let outputs = destinations(
        args["output"].as_str().ok_or("missing output")?,
        n,
        jpeg,
        args["overwrite"] == true,
    )?;
    let stream = args["stream"] == true;
    let partials = args["partial_images"]
        .as_u64()
        .unwrap_or(if stream { 1 } else { 0 });
    let limit = (n as u64 * 80 + 20) << 20;
    let bytes = if stream || progress || partials > 0 {
        body["stream"] = json!(true);
        body["partial_images"] = json!(partials);
        body["oxe_progress"] = json!(progress);
        let mut req = server.http.post(format!("{}/v1/{path}", server.base));
        if let Some(key) = &server.bearer {
            req = req.header("Authorization", key.as_str());
        }
        let response = req
            .config()
            .timeout_global(Some(timeout()?))
            .http_status_as_error(false)
            .build()
            .content_type("application/json")
            .send(body.to_string())
            .map_err(|e| e.to_string())?;
        if !response.status().is_success() {
            return Err(stream_error(
                response.status().as_u16(),
                response.into_body().into_reader(),
            ));
        }
        let mut reader = std::io::BufReader::new(
            response
                .into_body()
                .into_with_config()
                .limit(limit)
                .reader(),
        );
        read_events(&mut reader, notify)?
    } else {
        server.post(path, body, limit)?
    };
    finish(args, files, outputs, &bytes, jpeg)
}

fn stream_error(status: u16, reader: impl std::io::Read) -> String {
    let mut bytes = Vec::new();
    if let Err(e) = reader.take(8192).read_to_end(&mut bytes) {
        return format!("image stream HTTP {status}: {e}");
    }
    format!(
        "image stream HTTP {status}: {}",
        String::from_utf8_lossy(&bytes)
    )
}
#[test]
fn stream_status_and_body() {
    assert_eq!(
        stream_error(422, &b"invalid mask"[..]),
        "image stream HTTP 422: invalid mask"
    );
}
fn png_dimensions(png: &[u8]) -> Result<(u32, u32)> {
    const IEND: &[u8; 12] = b"\0\0\0\0IEND\xae\x42\x60\x82";
    // Require signature (8) + IHDR chunk (25) + trailing IEND chunk (12) so
    // preview=false never persists a truncated PNG payload.
    if png.len() < 45 || !png.ends_with(IEND) {
        return Err("invalid PNG response".into());
    }
    let header = &png[..24];
    if &header[..16] != b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" {
        return Err("invalid PNG response".into());
    }
    let width = u32::from_be_bytes(header[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(header[20..24].try_into().unwrap());
    if !(1..=8192).contains(&width) || !(1..=8192).contains(&height) {
        return Err("invalid PNG dimensions".into());
    }
    Ok((width, height))
}

#[test]
fn dimensions_need_only_ihdr() {
    let mut png = Vec::with_capacity(45);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\x10\0\0\0\x08\0");
    png.extend_from_slice(&[8, 2, 0, 0, 0, 0, 0, 0, 0]);
    png.extend_from_slice(b"\0\0\0\0IEND\xae\x42\x60\x82");
    assert_eq!(png_dimensions(&png).unwrap(), (4096, 2048));
    assert!(png_dimensions(&png[..24]).is_err());
    assert!(png_dimensions(&png[..png.len() - 1]).is_err());
    png[17] = 1;
    assert!(png_dimensions(&png).is_err());
    png[17] = 0;
    png[12] = 0;
    assert!(png_dimensions(&png).is_err());
}

fn finish(
    args: &Value,
    files: Vec<String>,
    outputs: Vec<Destination>,
    bytes: &[u8],
    jpeg: bool,
) -> Result<Value> {
    #[derive(Deserialize)]
    struct Item<'a> {
        b64_json: &'a str,
        revised_prompt: Option<String>,
    }
    #[derive(Deserialize)]
    struct Reply<'a> {
        #[serde(borrow)]
        data: Vec<Item<'a>>,
        oxe: Value,
    }
    let Reply { data: items, oxe } =
        serde_json::from_slice(bytes).map_err(|_| "invalid image response")?;
    if items.len() != outputs.len() {
        return Err("unexpected image batch length".into());
    }
    let mut data = json!({"model":args["model"],"metadata":oxe,"output_paths":[]});
    for key in [
        "seed",
        "mode",
        "steps",
        "timings",
        "effective",
        "prompt_seed",
        "magic_prompt_status",
        "effective_caption",
        "output_format",
    ] {
        if let Some(value) = oxe.get(key) {
            data[key] = value.clone();
        }
    }
    if !files.is_empty() {
        data["images"] = json!(files);
    }
    let mut staged = vec![];
    let mut thumb = None;
    for (i, (out, item)) in outputs.into_iter().zip(items).enumerate() {
        let encoded = STANDARD
            .decode(item.b64_json)
            .map_err(|_| "invalid image base64")?;
        let format = if jpeg {
            if !encoded.starts_with(b"\xff\xd8\xff") || !encoded.ends_with(b"\xff\xd9") {
                return Err("invalid JPEG response".into());
            }
            image::ImageFormat::Jpeg
        } else {
            png_dimensions(&encoded)?;
            image::ImageFormat::Png
        };
        let mut reader = image::ImageReader::with_format(Cursor::new(&encoded), format);
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(8192);
        limits.max_image_height = Some(8192);
        limits.max_alloc = Some(160 << 20);
        reader.limits(limits);
        let img = reader.decode().map_err(|_| "invalid image response")?;
        if i == 0 {
            data["path"] = json!(out.name);
            data["output_path"] = json!(out.name);
            data["width"] = json!(img.width());
            data["height"] = json!(img.height());
            data["bytes"] = json!(encoded.len());
            if let Some(prompt) = item.revised_prompt {
                data["revised_prompt"] = json!(prompt);
            }
            if args["preview"] != false {
                let (size, png) = thumbnail(&img)?;
                data["preview"] = size;
                thumb = Some(png);
            }
        }
        data["output_paths"]
            .as_array_mut()
            .unwrap()
            .push(json!(out.name));
        let mut tmp = tempfile::NamedTempFile::new_in(".").map_err(|e| e.to_string())?;
        tmp.write_all(&encoded).map_err(|e| e.to_string())?;
        staged.push((out, tmp));
    }
    for (out, tmp) in staged {
        out.publish(tmp)?;
    }
    let mut response = result(data);
    if let Some(encoded) = thumb {
        response["content"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"image","mimeType":"image/png","data":encoded}));
    }
    Ok(response)
}

fn mask_png(name: &str) -> Result<String> {
    // The server budgets masks separately from the 20 MiB of references.
    let mut limit = 4 << 20;
    reference(name, &mut limit, true)
}

#[test]
fn image_mask_png_limit_is_inclusive() {
    let mut mask = tempfile::Builder::new()
        .prefix("mask-")
        .suffix(".png")
        .tempfile_in(".")
        .unwrap();
    mask.write_all(b"\x89PNG\r\n\x1a\n").unwrap();
    let name = mask.path().file_name().unwrap().to_str().unwrap();
    mask.as_file().set_len(4 << 20).unwrap();
    assert!(mask_png(name).is_ok());
    mask.as_file().set_len((4 << 20) + 1).unwrap();
    assert_eq!(mask_png(name).unwrap_err(), "expected PNG up to 4 MiB");
}

// Sample directly into the output. A separable resize can allocate a
// full-width floating-point intermediate even with a nearest filter.
fn sample_thumbnail(img: &image::DynamicImage, edge: u32) -> image::DynamicImage {
    use image::GenericImageView;
    let (w, h) = img.dimensions();
    let long = w.max(h);
    let scale = |n: u32| ((n * edge + long / 2) / long).max(1);
    let (tw, th) = (scale(w), scale(h));
    let center = |i: u32, n: u32, size: u32| ((2 * i + 1) * n) / (2 * size);
    if let Some(rgb) = img.as_rgb8() {
        image::RgbImage::from_fn(tw, th, |x, y| {
            *rgb.get_pixel(center(x, w, tw), center(y, h, th))
        })
        .into()
    } else {
        image::RgbaImage::from_fn(tw, th, |x, y| {
            img.get_pixel(center(x, w, tw), center(y, h, th))
        })
        .into()
    }
}

fn thumbnail(img: &image::DynamicImage) -> Result<(Value, String)> {
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    let edge = 768.min(img.width().max(img.height()));
    let mut thumb = sample_thumbnail(img, edge);
    // Only revisit the small thumbnail for incompressible images. Even
    // uncompressed 300 x 300 RGBA8 fits the binary preview budget.
    for attempt in 0..2 {
        let mut buf = Vec::new();
        thumb
            .write_with_encoder(PngEncoder::new_with_quality(
                &mut buf,
                CompressionType::Fast,
                FilterType::Sub,
            ))
            .map_err(|_| "thumbnail encoding failed")?;
        if buf.len() <= 384 << 10 {
            return Ok((
                json!({"width":thumb.width(),"height":thumb.height()}),
                STANDARD.encode(buf),
            ));
        }
        if attempt == 0 {
            thumb = sample_thumbnail(img, 300.min(edge));
        }
    }
    Err("thumbnail exceeds preview budget".into())
}

#[test]
fn detailed_preview_fits_encoded_budget() {
    let mut state = 1u32;
    let img = image::RgbImage::from_fn(768, 768, |_, _| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let [_, r, g, b] = state.to_le_bytes();
        image::Rgb([r, g, b])
    });
    let (size, encoded) = thumbnail(&img.into()).unwrap();
    assert!(encoded.len() <= 512 << 10);
    let png = STANDARD.decode(encoded).unwrap();
    assert!(png.len() <= 384 << 10);
    let decoded = image::load_from_memory(&png).unwrap();
    assert!(decoded.width() < 768);
    assert_eq!(size["width"], decoded.width());
    assert_eq!(size["height"], decoded.height());
}

#[test]
fn large_rgba_preview_keeps_aspect_and_alpha() {
    let img = image::RgbaImage::from_pixel(4096, 2048, image::Rgba([17, 32, 64, 128]));
    let (size, encoded) = thumbnail(&img.into()).unwrap();
    let png = STANDARD.decode(encoded).unwrap();
    assert!(png.len() <= 384 << 10);
    let thumb = image::load_from_memory(&png).unwrap().into_rgba8();
    assert_eq!(size, json!({"width":768,"height":384}));
    assert_eq!(thumb.dimensions(), (768, 384));
    assert_eq!(thumb.get_pixel(767, 383).0, [17, 32, 64, 128]);
}

fn read_events(
    reader: &mut impl BufRead,
    notify: &mut dyn FnMut(Event<'_>) -> Result<()>,
) -> Result<Vec<u8>> {
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            return Err("incomplete image stream".into());
        }
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        let event: Value = serde_json::from_str(data).map_err(|_| "invalid image event")?;
        match event["type"].as_str() {
            Some("image_edit.partial_image" | "image_generation.partial_image") => {
                let png = event["b64_json"]
                    .as_str()
                    .filter(|s| s.len() <= 2 << 20)
                    .ok_or("invalid preview")?;
                let (w, h) = png_dimensions(&STANDARD.decode(png).map_err(|_| "invalid preview")?)?;
                if w > 512 || h > 512 {
                    return Err("oversized preview".into());
                }
                notify(Event::Preview(png))?;
            }
            Some("image_edit.completed" | "image_generation.completed") => {
                let mut item = event;
                let metadata = item["oxe"].take();
                let extra = item["additional_images"].take();
                let mut data = vec![item];
                if let Value::Array(items) = extra {
                    data.extend(items);
                }
                return serde_json::to_vec(&json!({"data":data,"oxe":metadata}))
                    .map_err(|e| e.to_string());
            }
            Some("error") => {
                return Err(event["error"]["message"]
                    .as_str()
                    .unwrap_or("image inference failed")
                    .to_owned())
            }
            Some("oxe.image.progress") => {
                let stage = event["stage"].as_str().unwrap_or("image");
                let message = match (event["current"].as_u64(), event["total"].as_u64()) {
                    (Some(i), Some(n)) => format!("{stage} {i}/{n}"),
                    _ => stage.to_owned(),
                };
                notify(Event::Progress(message))?;
            }
            _ => return Err("image stream failed".into()),
        }
    }
}
