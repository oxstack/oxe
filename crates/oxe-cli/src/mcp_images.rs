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
    let mut props = json!({"model":string,"prompt":string,"size":string,"seed":{"type":"integer","minimum":0},"caption":string});
    let mut magic = props.clone();
    magic["images"] = refs.clone();
    props["output"] = json!({"type":"string","description":"New PNG filename in the workspace, no path separators"});
    props["steps"] = json!({"type":"integer","minimum":1,"maximum":32});
    props["stream"] = json!({"type":"boolean","description":"Send step previews through notifications/oxe/image_preview"});
    props["preview"] = json!({"type":"boolean","default":true});
    props["magic_prompt"] = json!({"type":"string","enum":["off","auto","on"]});
    props["quality"] =
        json!({"type":"string","enum":["auto","standard","low","medium","high","hd"]});
    let required = &["model", "prompt", "output"];
    let generate = tool(
        "oxe_generate_image",
        "Choose an installed image route. Quote exact lettering and specify layout. Save to a new workspace PNG and inspect the inline preview before editing.",
        props.clone(), required,
    );
    props["image"] = string.clone();
    props["images"] = refs;
    props["mask"] = string;
    props["snapback"] = json!({"type":"boolean"});
    let mut edit = tool(
        "oxe_edit_image",
        "Use a workspace PNG or JPEG as image 1 (canvas), then number up to three references by role. Request one focused change, preserve other details, save to a new PNG and compare previews.",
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
    [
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
            &["model", "prompt"],
        ),
    ]
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Args {
    model: String,
    prompt: String,
    output: Option<String>,
    size: Option<String>,
    seed: Option<u64>,
    steps: Option<u8>,
    magic_prompt: Option<String>,
    quality: Option<String>,
    caption: Option<String>,
    preview: Option<bool>,
    stream: Option<bool>,
    image: Option<String>,
    images: Option<Vec<String>>,
    mask: Option<String>,
    snapback: Option<bool>,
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
    notify: &mut dyn FnMut(&str) -> Result<()>,
) -> Result<Value> {
    if name == "oxe_list_image_models" {
        return image_models(server);
    }
    let a: Args = serde_json::from_value(args.clone()).map_err(|_| "invalid image arguments")?;
    if a.steps.is_some_and(|v| !(1..=32).contains(&v))
        || !matches!(
            a.magic_prompt.as_deref(),
            None | Some("auto" | "on" | "off")
        )
        || !matches!(
            a.quality.as_deref(),
            None | Some("auto" | "standard" | "low" | "medium" | "high" | "hd")
        )
    {
        return Err("invalid generation options".into());
    }
    let magic = name == "oxe_magic_prompt";
    if name == "inpaint" && a.mask.is_none() {
        return Err("inpaint requires a PNG mask".into());
    }
    let files = match (a.image, a.images) {
        (None, None) if !matches!(name, "oxe_edit_image" | "edit_image" | "inpaint") => vec![],
        (Some(f), None) => vec![f],
        (None, Some(v)) if (1..=4).contains(&v.len()) => v,
        _ => return Err("choose exactly one image or 1..4 images".into()),
    };
    if let Some(out) = &a.output {
        new_output(out, "png")?
    }
    let mut body = json!({
        "model":a.model,"prompt":a.prompt,"size":a.size,"seed":a.seed,"steps":a.steps,
        "quality":a.quality,"caption":a.caption,"snapback":a.snapback,
        "magic_prompt":a.magic_prompt.as_deref().unwrap_or(if magic{"on"}else{"off"})
    });
    body.as_object_mut().unwrap().retain(|_, v| !v.is_null());
    let mut remaining = 20 << 20;
    if !files.is_empty() {
        body["image"] = json!(files
            .iter()
            .map(|f| reference(f, &mut remaining, false))
            .collect::<Result<Vec<_>>>()?)
    }
    if let Some(mask) = a.mask {
        body["mask"] = json!(mask_png(&mask)?)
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
    let out = a.output.ok_or("missing output")?;
    let bytes = if a.stream == Some(true) {
        body["stream"] = json!(true);
        body["partial_images"] = json!(3);
        let mut req = server.http.post(format!("{}/v1/{path}", server.base));
        if let Some(key) = &server.bearer {
            req = req.header("Authorization", key.as_str());
        }
        let response = req
            .config()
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
                .limit(96 << 20)
                .reader(),
        );
        read_events(&mut reader, notify)?
    } else {
        server.post(path, body, 96 << 20)?
    };
    #[derive(Deserialize)]
    struct Item<'a> {
        b64_json: &'a str,
        revised_prompt: Option<String>,
    }
    #[derive(Deserialize)]
    struct Reply<'a> {
        #[serde(borrow)]
        data: [Item<'a>; 1],
        oxe: Value,
    }
    let Reply {
        data: [Item {
            b64_json,
            revised_prompt,
        }],
        oxe,
    } = serde_json::from_slice(&bytes).map_err(|_| "invalid image response")?;
    let png = STANDARD.decode(b64_json).map_err(|_| "invalid base64")?;
    drop(bytes);
    finish(
        &out,
        &png,
        &a.model,
        oxe,
        revised_prompt,
        files,
        a.preview.unwrap_or(true),
    )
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
    out: &str,
    png: &[u8],
    model: &str,
    oxe: Value,
    revised_prompt: Option<String>,
    files: Vec<String>,
    preview: bool,
) -> Result<Value> {
    let (width, height) = png_dimensions(png)?;
    let mut data = json!({"output_path":out,"path":out,"bytes":png.len(),"model":model,"metadata":oxe,"width":width,"height":height});
    for key in ["seed", "mode", "steps", "timings"] {
        data[key] = oxe[key].clone()
    }
    if let Some(prompt) = revised_prompt {
        data["revised_prompt"] = json!(prompt)
    }
    if !files.is_empty() {
        data["images"] = json!(files)
    }
    let thumbnail = if preview {
        let mut reader = image::ImageReader::with_format(Cursor::new(png), image::ImageFormat::Png);
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(8192);
        limits.max_image_height = Some(8192);
        limits.max_alloc = Some(160 << 20);
        reader.limits(limits);
        let img = reader.decode().map_err(|_| "invalid PNG response")?;
        let (dimensions, encoded) = thumbnail(&img)?;
        data["preview"] = dimensions;
        Some(encoded)
    } else {
        None
    };
    save(out, png)?;
    let mut response = result(data);
    if let Some(encoded) = thumbnail {
        response["content"]
            .as_array_mut()
            .unwrap()
            .push(json!({"type":"image","mimeType":"image/png","data":encoded}))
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
    notify: &mut dyn FnMut(&str) -> Result<()>,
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
                notify(png)?;
            }
            Some("image_edit.completed" | "image_generation.completed") => {
                let mut item = event;
                let metadata = item["oxe"].take();
                return serde_json::to_vec(&json!({"data":[item],"oxe":metadata}))
                    .map_err(|e| e.to_string());
            }
            Some("error") => {
                return Err(event["error"]["message"]
                    .as_str()
                    .unwrap_or("image inference failed")
                    .to_owned())
            }
            Some("oxe.image.progress") => {}
            _ => return Err("image stream failed".into()),
        }
    }
}
