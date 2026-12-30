//! Blocking I/O runs on a worker. Bounded messages wake GPUI only on activity.
use crate::fleet::Master;
use async_channel::Sender;
use base64::{Engine, engine::general_purpose::STANDARD};
use oxe_control::advertise::{AdvertiseApplyResponse, AdvertiseConfigResponse, AdvertisePatch};
pub(crate) use oxe_control::local_auth;
use serde_json::Value as Json;
#[cfg(test)]
use serde_json::json;
use std::{
    io::{BufRead, BufReader, Cursor, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
pub enum Event {
    Registered,
    Reloaded,
    ReloadNeeded,
    ChatComplete,
    Cancelled,
    Inspected(String),
    Offline,
    Unloaded(u64, std::result::Result<Json, String>),
    Snapshot(Box<Snapshot>),
    Delta(String, u128),
    ReasoningDelta(String, u128),
    Timings(Json),
    Wave(Vec<f32>),
    Preview(Vec<u8>),
    Image(gpui::Image, String, Option<String>),
    Denoising(u64, u64),
    Progress(String),
    Note(String),
    Failed(String),
}
#[derive(Default)]
pub struct Snapshot {
    pub local: Json,
    pub cluster: Json,
    pub control: Option<std::net::SocketAddr>,
    pub jobs: Json,
    pub integrations: Json,
    pub advertise_config: bool,
    pub catalog_access: CatalogAccess,
    pub advertise: Option<AdvertiseConfigResponse>,
    pub launcher: Option<std::path::PathBuf>,
    pub curated: Vec<Json>,
    pub models: Vec<Json>,
}
#[derive(Clone, Default)]
pub struct CatalogAccess {
    pub direct: bool,
    pub can_reload: bool,
    pub can_edit_catalog: bool,
    pub config_path: Option<PathBuf>,
}

pub fn endpoint(s: &str) -> Result<String> {
    let s = s.trim().trim_end_matches('/');
    let uri = s.parse::<ureq::http::Uri>()?;
    if !matches!(uri.scheme_str(), Some("http" | "https"))
        || uri.host().is_none()
        || uri.path() != "/"
        || uri.query().is_some()
        || s.contains('@')
    {
        return Err("Use an HTTP(S) origin without a path or credentials".into());
    }
    Ok(s.into())
}
fn agent(timeout: u64) -> ureq::Agent {
    ureq::Agent::config_builder()
        .http_status_as_error(false)
        .proxy(None)
        .max_redirects(0)
        .timeout_connect(Some(Duration::from_secs(3)))
        .timeout_per_read(Some(Duration::from_secs(timeout)))
        .build()
        .into()
}
pub fn get_advertise(addr: std::net::SocketAddr) -> Result<AdvertiseConfigResponse> {
    if !addr.ip().is_loopback() {
        return Err("Choose a loopback engine".into());
    }
    Ok(serde_json::from_value(get_json(
        &agent(10),
        &format!("http://{addr}/_control/v1/advertise"),
    )?)?)
}

pub fn save_advertise(
    addr: std::net::SocketAddr,
    patch: &AdvertisePatch,
) -> Result<AdvertiseApplyResponse> {
    if !addr.ip().is_loopback() {
        return Err("Choose a loopback engine".into());
    }
    let url = format!("http://{addr}/_control/v1/advertise");
    let mut request = agent(25).put(&url);
    if let Some(auth) = local_auth(&url)? {
        request = request.header("Authorization", auth);
    }
    let mut response = request
        .header("Content-Type", "application/json")
        .send(serde_json::to_vec(patch)?)?;
    oxe_control::check_response(&mut response)?;
    let bytes = response
        .body_mut()
        .with_config()
        .limit(4 << 20)
        .read_to_vec()?;
    Ok(serde_json::from_slice(&bytes)?)
}

/// Returns false when the engine has requests in flight.
pub fn reload(addr: std::net::SocketAddr) -> Result<bool> {
    if !addr.ip().is_loopback() {
        return Err("Reload requires a local engine".into());
    }
    let url = format!("http://{addr}/_control/v1/reload");
    let mut request = agent(15).post(&url);
    if let Some(auth) = local_auth(&url)? {
        request = request.header("Authorization", auth);
    }
    let mut response = request.send_empty()?;
    if response.status() == 409 {
        return Ok(false);
    }
    oxe_control::check_response(&mut response)?;
    Ok(true)
}

pub fn unload(addr: std::net::SocketAddr) -> Result<Json> {
    Ok(oxe_control::unload(addr)?)
}

pub fn topology(master: &Master) -> Result<Json> {
    let mut response = agent(5)
        .get(format!("{}/_cluster/status", master.origin))
        .header("Authorization", format!("Bearer {}", master.key))
        .call()?;
    oxe_control::check_response(&mut response)?;
    let data = response
        .body_mut()
        .with_config()
        .limit(4 << 20)
        .read_to_vec()?;
    Ok(serde_json::from_slice(&data)?)
}

pub struct LiveCatalog {
    pub models: Vec<Json>,
    pub curated: Vec<Json>,
    pub integrations: Json,
}

pub fn catalog(addr: std::net::SocketAddr) -> Result<LiveCatalog> {
    let http = agent(5);
    let mut catalog = get_json(&http, &format!("http://{addr}/_control/v1/models"))?;
    let models = std::mem::take(
        catalog["installed"]
            .as_array_mut()
            .ok_or("Invalid model catalog")?,
    );
    let curated = catalog["curated"]
        .as_array_mut()
        .map(std::mem::take)
        .unwrap_or_default();
    let integrations = get_json(&http, &format!("http://{addr}/_control/v1/integrations"))?;
    Ok(LiveCatalog {
        models,
        curated,
        integrations,
    })
}

fn get_json(http: &ureq::Agent, url: &str) -> Result<Json> {
    get_json_until(http, url, None)
}

fn get_json_until(http: &ureq::Agent, url: &str, deadline: Option<Instant>) -> Result<Json> {
    let timeout = deadline
        .map(|end| {
            end.checked_duration_since(Instant::now())
                .ok_or("Discovery timed out")
        })
        .transpose()?;
    let mut req = http.get(url);
    if let Some(auth) = local_auth(url)? {
        req = req.header("Authorization", auth);
    }
    let mut response = req.config().timeout_global(timeout).build().call()?;
    oxe_control::check_response(&mut response)?;
    let data = response
        .body_mut()
        .with_config()
        .limit(4 << 20)
        .read_to_vec()?;
    Ok(serde_json::from_slice(&data)?)
}

pub fn discover(base: &str) -> Result<Snapshot> {
    discover_until(base, None)
}

pub fn discover_when_ready(base: &str) -> Result<Snapshot> {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if let Ok(snapshot) = discover_until(base, Some(deadline)) {
            return Ok(snapshot);
        }
        std::thread::sleep(
            deadline
                .saturating_duration_since(Instant::now())
                .min(Duration::from_millis(100)),
        );
    }
    Err("Engine unavailable. Check the local service and refresh.".into())
}

fn discover_until(base: &str, deadline: Option<Instant>) -> Result<Snapshot> {
    let base = endpoint(base)?;
    let http = agent(5);
    let get = |path: &str| get_json_until(&http, &format!("{base}{path}"), deadline);
    let launcher = crate::terminal::use_launcher();
    if let Some(addr) = crate::control::address(&base)
        && let Ok(caps) = get("/_control/v1/capabilities")
        && caps["protocol"] == 1
        && let Ok(status) = get("/_control/v1/status")
        && let Ok(mut catalog) = get("/_control/v1/models")
        && let Some(models) = catalog["installed"].as_array_mut()
    {
        let mut jobs = get("/_control/v1/jobs").unwrap_or_default();
        let direct = caps["direct"] == true;
        let can_edit_catalog = !direct && caps["can_edit_catalog"].as_bool().unwrap_or(true);
        let advertise_config = can_edit_catalog && caps["advertise_config"] == true;
        return Ok(Snapshot {
            catalog_access: CatalogAccess {
                direct,
                can_reload: !direct && caps["can_reload"].as_bool().unwrap_or(true),
                can_edit_catalog,
                config_path: (!direct)
                    .then(|| caps["config_path"].as_str().map(PathBuf::from))
                    .flatten(),
            },
            local: crate::control::status(&status),
            models: std::mem::take(models),
            curated: catalog["curated"]
                .as_array_mut()
                .map(std::mem::take)
                .unwrap_or_default(),
            control: Some(addr),
            advertise_config,
            advertise: advertise_config
                .then(|| serde_json::from_value(get("/_control/v1/advertise").ok()?).ok())
                .flatten(),
            jobs: jobs.get_mut("jobs").map(Json::take).unwrap_or_default(),
            integrations: get("/_control/v1/integrations").unwrap_or_default(),
            launcher,
            ..Default::default()
        });
    }
    let mut catalog = get("/v1/models")?;
    let models = catalog["data"]
        .as_array_mut()
        .map(std::mem::take)
        .ok_or("Invalid model catalog")?;
    let mut local = get("/_local/status").unwrap_or_default();
    let cluster = get("/_cluster/status").unwrap_or_default();
    if local.is_null()
        && let Some(nodes) = cluster["nodes"].as_array()
    {
        local = nodes
            .iter()
            .find(|n| n["role"] == "master")
            .or_else(|| nodes.first())
            .cloned()
            .unwrap_or_default();
    }
    let mut local = crate::control::status(&local);
    if local["active_requests"].is_number()
        && local.get("active_model").is_none()
        && let [row] = models.as_slice()
        && row["id"].is_string()
    {
        local["active_model"] = row["id"].clone();
    }
    if local["state"].is_null() {
        let state = if local["active_requests"].as_u64().unwrap_or_default() > 0 {
            "busy"
        } else if local["active_model"].is_string() {
            "ready"
        } else {
            "idle"
        };
        local["state"] = state.into();
    }
    Ok(Snapshot {
        catalog_access: CatalogAccess {
            direct: false,
            can_reload: false,
            can_edit_catalog: crate::control::address(&base).is_some(),
            config_path: None,
        },
        local,
        cluster,
        models,
        launcher,
        ..Default::default()
    })
}
fn stream(reader: impl Read, start: Instant, tx: &Sender<Event>) -> Result<()> {
    for line in BufReader::new(reader.take(16 << 20)).lines() {
        let line = line?;
        let Some(data) = line.strip_prefix("data:").map(str::trim) else {
            continue;
        };
        if data == "[DONE]" {
            return Ok(());
        }
        let chunk: Json = serde_json::from_str(data)?;
        if let Some(error) = chunk["error"]["message"].as_str() {
            return Err(error.into());
        }
        let delta = &chunk["choices"][0]["delta"];
        let ms = start.elapsed().as_millis();
        for (key, event) in [
            (
                "reasoning_content",
                Event::ReasoningDelta as fn(String, u128) -> Event,
            ),
            ("content", Event::Delta),
        ] {
            if let Some(text) = delta[key].as_str().filter(|s| !s.is_empty()) {
                tx.send_blocking(event(text.into(), ms))?;
            }
        }
        if chunk["timings"].is_object() {
            tx.send_blocking(Event::Timings(chunk["timings"].clone()))?
        }
    }
    Err("Chat stream interrupted before [DONE]".into())
}
pub(super) fn mask_png(path: &Path) -> Result<Vec<u8>> {
    const LIMIT: u64 = 4 << 20;
    let mut data = Vec::new();
    std::fs::File::open(path)?
        .take(LIMIT + 1)
        .read_to_end(&mut data)?;
    if data.len() as u64 > LIMIT || !data.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Err("Choose a PNG mask up to 4 MiB".into());
    }
    Ok(data)
}
#[test]
fn bounded_png_mask() {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    assert!(mask_png(file.path()).is_err());
    let png = b"\x89PNG\r\n\x1a\n";
    file.write_all(png).unwrap();
    assert_eq!(mask_png(file.path()).unwrap(), png);
    file.as_file().set_len((4 << 20) + 1).unwrap();
    assert!(mask_png(file.path()).is_err());
}
fn image_geometry(bytes: &[u8]) -> Result<(image::ImageFormat, (u32, u32))> {
    let format = image::guess_format(bytes)?;
    if !matches!(format, image::ImageFormat::Png | image::ImageFormat::Jpeg) {
        return Err("Choose a PNG or JPEG image".into());
    }
    let mut reader = image::ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(32 << 20);
    reader.limits(limits);
    let dimensions = reader.into_dimensions()?;
    Ok((format, dimensions))
}

pub(super) fn references(sources: &[crate::Source], mask: Option<&[u8]>) -> Result<Json> {
    if !(1..=4).contains(&sources.len()) {
        return Err("Choose 1–4 references".into());
    }
    let mut remaining = 20 << 20;
    let mut files = Vec::new();
    for (index, source) in sources.iter().enumerate() {
        let mut buf = vec![];
        let bytes = match source {
            crate::Source::File(path) => {
                std::fs::File::open(path)?
                    .take(remaining + 1)
                    .read_to_end(&mut buf)?;
                &buf
            }
            crate::Source::Generated(image) => &image.bytes,
        };
        remaining = remaining
            .checked_sub(bytes.len() as u64)
            .ok_or("References exceed 20 MiB combined")?;
        if !(bytes.starts_with(b"\x89PNG\r\n\x1a\n") || bytes.starts_with(b"\xff\xd8\xff")) {
            return Err("Choose a PNG or JPEG reference".into());
        }
        if index == 0
            && let Some(mask) = mask
        {
            let (_, (w, h)) = image_geometry(bytes)?;
            let (_, (mw, mh)) = image_geometry(mask)?;
            if (w, h) != (mw, mh) {
                return Err(format!(
                    "Mask is {mw} × {mh} px. Match Canvas (Image 1) at {w} × {h} px."
                )
                .into());
            }
        }
        files.push(Json::String(STANDARD.encode(bytes)))
    }
    Ok(Json::Array(files))
}
#[test]
fn mask_must_match_canvas_pixels() {
    fn png(w: u32, h: u32) -> Vec<u8> {
        let mut data = Cursor::new(Vec::new());
        image::DynamicImage::new_rgba8(w, h)
            .write_to(&mut data, image::ImageFormat::Png)
            .unwrap();
        data.into_inner()
    }
    let canvas = crate::Source::Generated(std::sync::Arc::new(gpui::Image::from_bytes(
        gpui::ImageFormat::Png,
        png(2, 3),
    )));
    assert!(references(std::slice::from_ref(&canvas), Some(&png(2, 3))).is_ok());
    let error = references(&[canvas], Some(&png(3, 2)))
        .unwrap_err()
        .to_string();
    assert!(error.contains("Mask is 3 × 2 px"));
    assert!(error.contains("at 2 × 3 px"));
}

#[test]
fn ordered_references_share_one_budget() {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    file.write_all(b"\xff\xd8\xff").unwrap();
    let input = crate::Source::File(file.path().into());
    let generated = crate::Source::Generated(std::sync::Arc::new(gpui::Image::from_bytes(
        gpui::ImageFormat::Png,
        b"\x89PNG\r\n\x1a\n".to_vec(),
    )));
    let pair = [input.clone(), generated.clone()];
    let encoded = references(&pair, None).unwrap();
    assert_eq!(encoded[0], STANDARD.encode(b"\xff\xd8\xff"));
    assert_eq!(encoded[1], STANDARD.encode(b"\x89PNG\r\n\x1a\n"));
    file.as_file().set_len(11 << 20).unwrap();
    assert!(references(&[input.clone(), input], None).is_err());
    assert!(references(&vec![generated; 5], None).is_err());
}
fn image_stream(reader: impl Read, tx: &Sender<Event>) -> Result<Json> {
    for line in BufReader::new(reader.take(96 << 20)).lines() {
        let line = line?;
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let event: Json = serde_json::from_str(data)?;
        match event["type"].as_str() {
            Some("oxe.image.progress") => {
                if let (Some(k), Some(n)) = (event["current"].as_u64(), event["total"].as_u64())
                    && k <= n
                    && n > 0
                {
                    tx.send_blocking(Event::Denoising(k, n))?
                }
            }
            Some("image_generation.partial_image" | "image_edit.partial_image") => {
                let bytes = STANDARD.decode(
                    event["b64_json"]
                        .as_str()
                        .filter(|v| v.len() <= 2 << 20)
                        .ok_or("Missing preview")?,
                )?;
                if !bytes.starts_with(b"\x89PNG\r\n\x1a\n")
                    || bytes.len() < 24
                    || &bytes[12..16] != b"IHDR"
                    || bytes[16..24]
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .any(|w| !(1..=512).contains(&u32::from_be_bytes(*w)))
                {
                    return Err("Invalid preview dimensions".into());
                }
                tx.send_blocking(Event::Preview(bytes))?;
            }
            Some("image_generation.completed" | "image_edit.completed") => return Ok(event),
            Some("error") => {
                return Err(event["error"]["message"]
                    .as_str()
                    .unwrap_or("image inference failed")
                    .to_owned()
                    .into());
            }
            _ => {}
        }
    }
    Err("Incomplete image stream".into())
}
#[test]
fn image_progress() {
    let (tx, rx) = async_channel::bounded(2);
    for kind in ["image_generation", "image_edit"] {
        let input = format!(
            ": keepalive\n\nevent: oxe.image.progress\r\ndata: {{\"type\":\"oxe.image.progress\",\"current\":2,\"total\":8}}\r\n\r\n: keepalive\n\ndata: {{\"type\":\"{kind}.completed\",\"revised_prompt\":\"ok\"}}\n\n"
        );
        assert_eq!(
            image_stream(input.as_bytes(), &tx).unwrap()["revised_prompt"],
            "ok"
        );
        assert!(matches!(rx.try_recv(), Ok(Event::Denoising(2, 8))));
        assert!(rx.is_empty());
    }
    let failed = br#"data: {"type":"error","error":{"message":"tile decode failed"}}

"#;
    assert_eq!(
        image_stream(&failed[..], &tx).unwrap_err().to_string(),
        "tile decode failed"
    );
    assert!(image_stream(&[][..], &tx).is_err())
}
pub fn generation_agent() -> ureq::Agent {
    agent(7200)
}
#[cfg(test)]
fn submit(
    base: &str,
    master: Option<&Master>,
    path: &str,
    payload: Json,
    tx: &Sender<Event>,
) -> Result<()> {
    submit_with_agent(&generation_agent(), base, master, path, payload, tx)
}
pub fn submit_with_agent(
    http: &ureq::Agent,
    base: &str,
    master: Option<&Master>,
    path: &str,
    payload: Json,
    tx: &Sender<Event>,
) -> Result<()> {
    let start = Instant::now();
    let request = if let Some(master) = master {
        http.post(format!("{}/v1/{path}", master.origin))
            .header("Authorization", format!("Bearer {}", master.key))
    } else {
        let req = http.post(format!("{}/v1/{path}", endpoint(base)?));
        if let Some(auth) = local_auth(base)? {
            req.header("Authorization", auth)
        } else {
            req
        }
    };
    let payload = payload.to_string();
    if path.starts_with("images/") && payload.len() > 32 << 20 {
        return Err("Image request exceeds 32 MiB".into());
    }
    let mut response = request
        .config()
        .http_status_as_error(false)
        .build()
        .header("Content-Type", "application/json")
        .send(payload)?;
    oxe_control::check_response(&mut response)?;
    let sse = response
        .headers()
        .get("content-type")
        .is_some_and(|v| v.as_bytes().starts_with(b"text/event-stream"));
    let body = response.body_mut();
    match path {
        "chat/completions" => stream(body.as_reader(), start, tx),
        "audio/speech" => {
            let wav = body.with_config().limit(64 << 20).read_to_vec()?;
            // The player owns the last sender until it exits. Releasing the
            // request here lets the transport close independently of playback.
            let events = tx.clone();
            std::thread::Builder::new()
                .name("audio-playback".into())
                .spawn(move || {
                    if let Err(err) = play(wav, &events) {
                        let _ = events.send_blocking(Event::Failed(err.to_string()));
                    }
                })?;
            Ok(())
        }
        _ => {
            let reply: Json = if sse {
                image_stream(body.as_reader(), tx)?
            } else {
                let data = body.with_config().limit(96 << 20).read_to_vec()?;
                serde_json::from_slice(&data)?
            };
            let item = if sse { &reply } else { &reply["data"][0] };
            let bytes = STANDARD.decode(item["b64_json"].as_str().ok_or("Expected image data")?)?;
            let (format, (w, h)) = image_geometry(&bytes)?;
            if w == 0 || h == 0 || w > 8192 || h > 8192 || u64::from(w) * u64::from(h) > 20_000_000
            {
                return Err("Invalid or oversized image dimensions".into());
            }
            let size = format!("{w} × {h}");
            let detail = &reply["oxe"];
            let effective = &detail["effective"];
            let mode = effective["mode"]
                .as_str()
                .or_else(|| detail["mode"].as_str())
                .map(crate::image_mode_title)
                .unwrap_or("Image");
            let mut summary = format!("{mode} · {size}");
            if let Some(steps) = effective["steps"]
                .as_u64()
                .or_else(|| detail["steps"].as_u64())
            {
                summary.push_str(&format!(" · {steps} steps"));
            }
            if let Some(seed) = effective["seed"]
                .as_u64()
                .or_else(|| detail["seed"].as_u64())
            {
                summary.push_str(&format!(" · Seed {seed}"));
            }
            let magic_status = detail["magic_prompt_status"]
                .as_str()
                .or_else(|| effective["magic_prompt_status"].as_str());
            let (magic_note, expanded) =
                magic_result(magic_status, item["revised_prompt"].as_str());
            if let Some(note) = magic_note {
                summary.push_str(" · ");
                summary.push_str(note);
            }
            summary.push_str(&format!(" · {:.1} seconds", start.elapsed().as_secs_f32()));
            let format = if format == image::ImageFormat::Png {
                gpui::ImageFormat::Png
            } else {
                gpui::ImageFormat::Jpeg
            };
            tx.send_blocking(Event::Image(
                gpui::Image::from_bytes(format, bytes),
                summary,
                expanded.map(str::to_owned),
            ))?;
            Ok(())
        }
    }
}
fn magic_result<'a>(
    status: Option<&str>,
    prompt: Option<&'a str>,
) -> (Option<&'static str>, Option<&'a str>) {
    match status {
        Some("off") => (Some("Magic Prompt off"), None),
        Some("applied") => (Some("Magic Prompt applied"), prompt),
        Some("repaired") => (Some("Magic Prompt applied after repair"), prompt),
        Some("fallback_unavailable") => (Some("Magic Prompt unavailable, used your prompt"), None),
        Some("fallback_invalid") => (
            Some("Magic Prompt returned an invalid expansion, used your prompt"),
            None,
        ),
        _ => (None, None),
    }
}
// oxe speech returns mono PCM16 with a canonical WAV header. Sample a
// short slice at the playback position only while the player is running.
fn play(wav: Vec<u8>, tx: &Sender<Event>) -> Result<()> {
    if wav.len() < 44 || &wav[..4] != b"RIFF" || &wav[8..12] != b"WAVE" || &wav[36..40] != b"data" {
        return Err("Expected PCM WAV".into());
    }
    let rate = u32::from_le_bytes(wav[24..28].try_into()?) as usize;
    if rate == 0 || wav[20..24] != [1, 0, 1, 0] || wav[34..36] != [16, 0] {
        return Err("Expected mono PCM16".into());
    }
    let timeout = Duration::from_secs(((wav.len() - 44) / 2).div_ceil(rate) as u64 + 10);
    let mut file = tempfile::Builder::new().suffix(".wav").tempfile()?;
    file.write_all(&wav)?;
    let players: &[&str] = if cfg!(target_os = "macos") {
        &["afplay"]
    } else {
        &["pw-play", "paplay", "aplay"]
    };
    let mut player = players
        .iter()
        .find_map(|cmd| Command::new(cmd).arg(file.path()).spawn().ok())
        .ok_or("No supported audio player available")?;
    let start = Instant::now();
    loop {
        if let Some(status) = player.try_wait()? {
            return if status.success() {
                Ok(())
            } else {
                Err("Audio playback failed".into())
            };
        }
        let offset = (start.elapsed().as_secs_f64() * rate as f64) as usize;
        let wave = wav[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .skip(offset)
            .take(384)
            .step_by(3)
            .map(|v| i16::from_le_bytes([v[0], v[1]]) as f32 / 32768.)
            .collect();
        if start.elapsed() > timeout {
            let _ = player.kill();
            let _ = player.wait();
            return Err("Audio playback timed out".into());
        }
        if matches!(
            tx.try_send(Event::Wave(wave)),
            Err(async_channel::TrySendError::Closed(_))
        ) {
            let _ = player.kill();
            let _ = player.wait();
            break;
        }
        std::thread::sleep(Duration::from_millis(40));
    }
    Ok(())
}
// Use the sibling CLI so inspection and registration share the runner's
// manifest checks and the same locked catalog transaction.
pub enum LocalAction {
    Inspect,
    RegisterImage,
    RegisterFitq { streamed: bool },
}
pub fn local_setup(
    input: &str,
    action: LocalAction,
    config: Option<&Path>,
) -> std::result::Result<Json, String> {
    let register = !matches!(action, LocalAction::Inspect);
    let mut cmd = std::process::Command::new(crate::terminal::resolve_sibling_oxe());
    let folder = std::path::Path::new(input);
    let fitq = folder.join(oxe_control::checkpoint::MANIFEST).is_file();
    if register && fitq != matches!(action, LocalAction::RegisterFitq { .. }) {
        return Err("Folder format changed. Inspect it again.".into());
    }
    if fitq {
        let path = folder.canonicalize().map_err(|e| e.to_string())?;
        if register {
            cmd.args(["models", "add"]).arg(path);
            if matches!(action, LocalAction::RegisterFitq { streamed: true }) {
                cmd.arg("--streamed-experts");
            }
        } else {
            cmd.args(["admission", "--model"]).arg(path).arg("--json");
        }
    } else {
        cmd.arg("image")
            .arg(if register { "add" } else { "inspect" })
            .arg(input);
        if !register {
            cmd.arg("--json");
        }
    }
    if register && let Some(config) = config {
        cmd.arg("--config").arg(config);
    }
    let mut output = cmd.output().map_err(|e| format!("Cannot run oxe · {e}"))?;
    // Offer the admitted streamed route only when the resident budget failed.
    if cfg!(target_os = "linux")
        && fitq
        && !register
        && !output.status.success()
        && String::from_utf8_lossy(&output.stderr).contains("FITQ resident requires")
    {
        let streamed = cmd
            .arg("--streamed-experts")
            .output()
            .map_err(|e| format!("Cannot run oxe · {e}"))?;
        if streamed.status.success() {
            output = streamed;
        }
    }
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_string());
    }
    if register {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let message = stdout.lines().last().unwrap_or("Registered");
        return Ok(serde_json::json!({"next_step":message}));
    }
    let mut info: Json = serde_json::from_slice(&output.stdout)
        .map_err(|_| "Invalid inspection report".to_owned())?;
    if fitq {
        if info["model"]["format"] != "fitq2" {
            return Err("Expected a native FITQ 2.0 target".into());
        }
        info["local"] = serde_json::json!(true);
        info["readiness"] = serde_json::json!("RunnableNow");
    }
    Ok(info)
}

pub fn hf_spec(url: &str) -> Option<String> {
    let url = url.trim().trim_end_matches('/');
    let from_url = url.strip_prefix("https://huggingface.co/");
    let path = from_url.or_else(|| url.strip_prefix("hf:")).unwrap_or(url);
    let parts = path.split('/').collect::<Vec<_>>();
    if parts.iter().any(|s| {
        s.is_empty()
            || matches!(*s, "." | "..")
            || !s
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    }) {
        return None;
    }
    match parts.as_slice() {
        [org, repo] => Some(format!("hf:{org}/{repo}")),
        [org, repo, "resolve" | "blob", "main", file] if from_url.is_some() => {
            Some(format!("hf:{org}/{repo}:{file}"))
        }
        _ => None,
    }
}
pub fn pull(
    spec: &str,
    config: Option<&Path>,
    dry: bool,
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    tx: &Sender<Event>,
) -> Result<()> {
    let mut cmd = Command::new(crate::terminal::resolve_sibling_oxe());
    cmd.args(["pull", spec]);
    if let Some(config) = config {
        cmd.arg("--config").arg(config);
    }
    if dry {
        cmd.arg("--dry-run");
    }
    run_pull(cmd, dry, &cancel, tx)
}

fn run_pull(
    mut cmd: Command,
    dry: bool,
    cancel: &std::sync::atomic::AtomicBool,
    tx: &Sender<Event>,
) -> Result<()> {
    use std::sync::atomic::Ordering;
    let mut child = cmd
        .stderr(Stdio::piped())
        .stdout(if dry { Stdio::piped() } else { Stdio::null() })
        .spawn()?;
    let stderr = child.stderr.take().unwrap();
    let stdout = child.stdout.take();
    // Keep ownership of the child here. Poll even during DNS, TLS and silent
    // reads, and never signal a PID after the child has been reaped.
    std::thread::scope(|scope| -> Result<()> {
        let logs = scope.spawn(move || {
            let mut last = String::new();
            for line in BufReader::new(stderr).lines() {
                last = line?;
                let _ = tx.send_blocking(Event::Progress(last.clone()));
            }
            Ok::<_, std::io::Error>(last)
        });
        let plan = scope.spawn(move || {
            let mut data = Vec::new();
            if let Some(mut out) = stdout {
                (&mut out).take(8192).read_to_end(&mut data)?;
                std::io::copy(&mut out, &mut std::io::sink())?;
            }
            Ok::<_, std::io::Error>(String::from_utf8_lossy(&data).into_owned())
        });
        let mut stopped = false;
        let status = loop {
            if let Some(status) = child.try_wait()? {
                break status;
            }
            if cancel.load(Ordering::Acquire) || tx.is_closed() {
                stopped = Command::new("/bin/kill")
                    .arg("-TERM")
                    .arg(child.id().to_string())
                    .status()?
                    .success();
                break child.wait()?;
            }
            std::thread::sleep(Duration::from_millis(100));
        };
        let last = logs.join().unwrap()?;
        let plan = plan.join().unwrap()?;
        if stopped && !status.success() {
            tx.send_blocking(Event::Cancelled)?;
        } else if !status.success() {
            return Err(format!("Pull failed · {last}").into());
        } else if dry {
            tx.send_blocking(Event::Inspected(plan))?;
        } else {
            tx.send_blocking(Event::Registered)?;
        }
        Ok(())
    })
}

#[test]
fn cancel_silent_child() {
    let (tx, rx) = async_channel::bounded(4);
    let mut cmd = Command::new("/bin/sleep");
    cmd.arg("15");
    run_pull(cmd, true, &true.into(), &tx).unwrap();
    assert!(matches!(rx.try_recv(), Ok(Event::Cancelled)));
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn urls() {
        assert_eq!(
            hf_spec("https://huggingface.co/org/repo/blob/main/a.gguf").unwrap(),
            "hf:org/repo:a.gguf"
        );
        assert_eq!(hf_spec("org/repo").as_deref(), Some("hf:org/repo"));
        assert_eq!(hf_spec("hf:org/repo").as_deref(), Some("hf:org/repo"));
        assert!(hf_spec("https://huggingface.co/../x").is_none());
        assert!(hf_spec("https://example.org/org/repo").is_none());
        assert!(endpoint("http://localhost:8090/").is_ok());
        assert!(endpoint("https://u@host").is_err());
        assert!(endpoint("http://host/v1").is_err());
    }
    #[test]
    fn sse() {
        let (tx, rx) = async_channel::bounded(4);
        let data = ": ping\r\ndata: {\"choices\":[{\"delta\":{\"reasoning_content\":\"why\",\"content\":\"ø\"}}]}\r\n\r\ndata: {\"timings\":{\"cache_n\":7}}\n\ndata: [DONE]\n";
        stream(data.as_bytes(), Instant::now(), &tx).unwrap();
        assert!(matches!(rx.try_recv(),Ok(Event::ReasoningDelta(s,_)) if s=="why"));
        assert!(matches!(rx.try_recv(),Ok(Event::Delta(s,_)) if s=="ø"));
        assert!(matches!(rx.try_recv(),Ok(Event::Timings(t)) if t["cache_n"]==7));
        let truncated = "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n";
        assert!(stream(truncated.as_bytes(), Instant::now(), &tx).is_err());
        assert!(matches!(rx.try_recv(), Ok(Event::Delta(s, _)) if s == "partial"));
    }
}

#[cfg(test)]
mod http_tests {
    use super::*;
    use std::net::TcpListener;

    // Use real HTTP framing so these cover request paths, content type,
    // streaming and base64 conversion as well as the individual parsers.
    fn server(
        replies: Vec<(&'static str, String)>,
    ) -> (String, std::thread::JoinHandle<Vec<Json>>) {
        server_with_status(replies, "200 OK")
    }
    fn server_with_status(
        replies: Vec<(&'static str, String)>,
        status: &'static str,
    ) -> (String, std::thread::JoinHandle<Vec<Json>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let worker = std::thread::spawn(move || {
            let mut requests = vec![];
            for (route, reply) in replies {
                let (mut stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(&stream);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                assert_eq!(line.trim(), format!("{route} HTTP/1.1"));
                let mut len = 0;
                let mut json_type = false;
                let mut authorized = false;
                let mut valid_host = false;
                loop {
                    line.clear();
                    assert_ne!(reader.read_line(&mut line).unwrap(), 0);
                    if line == "\r\n" {
                        break;
                    }
                    let header = line.trim().to_ascii_lowercase();
                    if let Some(n) = header.strip_prefix("content-length: ") {
                        len = n.parse().unwrap()
                    }
                    valid_host |= header == format!("host: {addr}");
                    authorized |= header == "authorization: bearer test-master";
                    json_type |= header == "content-type: application/json";
                }
                assert_eq!(authorized, reply.contains("managed-test"));
                assert!(valid_host);
                if len > 0 {
                    assert!(json_type);
                    let mut body = vec![0; len];
                    reader.read_exact(&mut body).unwrap();
                    requests.push(serde_json::from_slice(&body).unwrap());
                }
                write!(
                    stream,
                    "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{reply}",
                    reply.len()
                )
                .unwrap();
            }
            requests
        });
        (base, worker)
    }
    #[test]
    fn keyed_advertise_and_unload() {
        // Isolate the key file from concurrent tests without mutating process env.
        if std::env::var_os("ARCADE_KEY_TEST_CHILD").is_none() {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "# ignored\n\n test-master \nsecond").unwrap();
            assert!(
                Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", std::thread::current().name().unwrap()])
                    .env("ARCADE_KEY_TEST_CHILD", "1")
                    .env("OXE_API_KEY_FILE", file.path())
                    .status()
                    .unwrap()
                    .success()
            );
            return;
        }
        assert!(local_auth("https://example.org").unwrap().is_none());
        let patch = serde_json::from_value(json!({"revision":"1","models":[]})).unwrap();
        for status in ["200 OK", "401 Unauthorized"] {
            let ok = status == "200 OK";
            let error = r#"{"error":{"message":"managed-test denied"}}"#;
            let applied = r#"{"saved":true,"reloaded":true,"restarted_active":false,"needs_reload":false,"models":["managed-test"]}"#;
            let released = r#"{"unloaded":"managed-test"}"#;
            let (base, worker) = server_with_status(
                vec![
                    (
                        "PUT /_control/v1/advertise",
                        if ok { applied } else { error }.into(),
                    ),
                    (
                        "POST /_control/v1/unload",
                        if ok { released } else { error }.into(),
                    ),
                ],
                status,
            );
            let addr = crate::control::address(&base).unwrap();
            let saved = save_advertise(addr, &patch);
            let unloaded = unload(addr);
            worker.join().unwrap();
            if ok {
                assert!(saved.unwrap().saved);
                assert_eq!(unloaded.unwrap()["unloaded"], "managed-test");
            } else {
                for e in [saved.unwrap_err(), unloaded.unwrap_err()] {
                    assert!(e.to_string().contains("401"));
                    assert!(!e.to_string().contains("test-master"));
                }
            }
        }
    }

    #[test]
    fn submission_preserves_image_errors() {
        for (status, message) in [
            ("400 Bad Request", "insufficient image memory"),
            ("503 Service Unavailable", "image worker busy"),
        ] {
            let (base, worker) = server_with_status(
                vec![(
                    "POST /v1/images/generations",
                    json!({"error":{"message":message}}).to_string(),
                )],
                status,
            );
            let (tx, _rx) = async_channel::bounded(1);
            let err = submit(&base, None, "images/generations", json!({}), &tx)
                .unwrap_err()
                .to_string();
            worker.join().unwrap();
            assert!(err.contains(message), "{err}");
        }
    }
    #[test]
    fn unload_posts_to_loopback_and_preserves_busy_message() {
        let route = "POST /_control/v1/unload";
        let expected = json!({"unloaded":"demo","status":{"state":"Empty"}});
        let (base, worker) = server(vec![(route, expected.to_string())]);
        assert_eq!(
            unload(crate::control::address(&base).unwrap()).unwrap(),
            expected
        );
        worker.join().unwrap();

        let message = "engine busy, wait for active requests to finish before unloading";
        let (base, worker) = server_with_status(vec![(route, message.into())], "409 Conflict");
        let error = unload(crate::control::address(&base).unwrap()).unwrap_err();
        assert!(error.to_string().contains(message));
        worker.join().unwrap();
        assert!(unload("192.0.2.1:8090".parse().unwrap()).is_err());
    }

    #[test]
    fn managed_master_auth_and_local_reload() {
        let (local, engine) = server(vec![("POST /_control/v1/reload", "{}".into())]);
        let (origin, fleet) = server(vec![
            (
                "GET /_cluster/status",
                r#"{"nodes":[{"name":"managed-test","role":"worker"}]}"#.into(),
            ),
            (
                "POST /v1/chat/completions",
                ": managed-test\n\ndata: [DONE]\n\n".into(),
            ),
        ]);
        let master = Master {
            origin,
            key: "test-master".into(),
        };
        reload(crate::control::address(&local).unwrap()).unwrap();
        assert_eq!(topology(&master).unwrap()["nodes"][0]["role"], "worker");
        let (tx, _rx) = async_channel::bounded(1);
        submit(
            &local,
            Some(&master),
            "chat/completions",
            json!({"model":"demo"}),
            &tx,
        )
        .unwrap();
        assert_eq!(fleet.join().unwrap()[0]["model"], "demo");
        engine.join().unwrap();
    }

    #[test]
    fn busy_reload_is_reported_without_retrying() {
        let (base, worker) = server_with_status(
            vec![("POST /_control/v1/reload", "{}".into())],
            "409 Conflict",
        );
        assert!(!reload(crate::control::address(&base).unwrap()).unwrap());
        worker.join().unwrap();
    }

    #[test]
    fn direct_control_discovery_disables_catalog_writes() {
        let (base, worker) = server(vec![
            ("GET /_control/v1/capabilities", json!({"protocol":1,"direct":true,"can_reload":false,"can_edit_catalog":false,"advertise_config":true}).to_string()),
            ("GET /_control/v1/status", json!({"state":"Ready","model":"demo"}).to_string()),
            ("GET /_control/v1/models", json!({"installed":[{"id":"demo"}]}).to_string()),
            ("GET /_control/v1/jobs", "{}".into()),
            ("GET /_control/v1/integrations", "{}".into()),
        ]);
        let snap = discover(&base).unwrap();
        assert!(snap.catalog_access.direct && snap.control.is_some());
        assert!(
            !snap.catalog_access.can_edit_catalog
                && !snap.catalog_access.can_reload
                && !snap.advertise_config
        );
        worker.join().unwrap();
    }

    #[test]
    fn refreshes_models_and_integrations_together() {
        let (base, worker) = server(vec![
            (
                "GET /_control/v1/models",
                json!({"installed":[{"id":"new"}],"curated":[{"id":"qwen4","installed":true}]})
                    .to_string(),
            ),
            (
                "GET /_control/v1/integrations",
                json!({"claude":{"available":true}}).to_string(),
            ),
        ]);
        let live = catalog(crate::control::address(&base).unwrap()).unwrap();
        assert_eq!(live.models[0]["id"], "new");
        assert_eq!(live.curated[0]["id"], "qwen4");
        assert_eq!(live.curated[0]["installed"], true);
        assert_eq!(live.integrations["claude"]["available"], true);
        worker.join().unwrap();
    }

    #[test]
    fn protocol_one() {
        let (base, worker) = server(vec![
            ("GET /_control/v1/capabilities", json!({"protocol":1,"single_file_qwen4_mtp":true,"config_path":"/etc/oxe/catalog.toml"}).to_string()),
            ("GET /_control/v1/status", json!({"state":"Busy","model":"demo","hardware":{"silicon":"M4"}}).to_string()),
            ("GET /_control/v1/models", json!({"installed":[{"id":"demo","mode":"fast"}],"curated":[{"id":"qwen4","kind":"text","draft":"single-file built-in blk.40 MTP + SAM"}]}).to_string()),
            ("GET /_control/v1/jobs", json!({"jobs":[{"id":1}]}).to_string()),
            ("GET /_control/v1/integrations", json!({"claude":{"available":true}}).to_string()),
            ("GET /_control/v1/events", "event: snapshot\ndata: {\"status\":{\"state\":\"Ready\"},\"jobs\":[]}\n\nevent: jobs\ndata: [{\"id\":2}]\n\nevent: status\ndata: {\"state\":\"Empty\"}\n\n".into()),
        ]);
        let snap = discover(&base).unwrap();
        assert_eq!(
            snap.catalog_access.config_path.as_deref(),
            Some(Path::new("/etc/oxe/catalog.toml"))
        );
        assert_eq!(snap.local["active_model"], "demo");
        assert_eq!(snap.local["silicon"], "M4");
        assert_eq!(snap.models[0]["mode"], "fast");

        assert_eq!(snap.jobs[0]["id"], 1);
        assert_eq!(snap.integrations["claude"]["available"], true);
        use crate::control::{Update, subscribe};
        let sub = subscribe(snap.control.unwrap());
        assert!(
            matches!(sub.updates.recv_blocking(),Ok(Update::Snapshot(s,_,0)) if s["state"]=="Ready")
        );
        assert!(matches!(sub.updates.recv_blocking(),Ok(Update::Jobs(j)) if j[0]["id"]==2));
        assert!(matches!(sub.updates.recv_blocking(),Ok(Update::Status(s)) if s["state"]=="Empty"));
        worker.join().unwrap();
    }

    #[test]
    fn startup_retries_a_listener_with_an_unready_catalog() {
        let (base, worker) = server(vec![
            ("GET /_control/v1/capabilities", "null".into()),
            ("GET /v1/models", "{}".into()),
            ("GET /_control/v1/capabilities", "null".into()),
            (
                "GET /v1/models",
                json!({"data":[{"id":"ready"}]}).to_string(),
            ),
            ("GET /_local/status", "null".into()),
            ("GET /_cluster/status", "null".into()),
        ]);
        assert_eq!(discover_when_ready(&base).unwrap().models[0]["id"], "ready");
        worker.join().unwrap();
    }

    #[test]
    fn discover_cluster_and_chat() {
        let (base, worker) = server(vec![
            ("GET /_control/v1/capabilities", "null".into()),
            (
                "GET /v1/models",
                json!({"data":[{"id":"demo"}]}).to_string(),
            ),
            ("GET /_local/status", "null".into()),
            (
                "GET /_cluster/status",
                json!({"nodes":[{"role":"master","silicon":"M4"}]}).to_string(),
            ),
            (
                "POST /v1/chat/completions",
                "data: {\"choices\":[{\"delta\":{\"content\":\"OK\"}}]}\n\ndata: [DONE]\n\n".into(),
            ),
        ]);
        let snap = discover(&base).unwrap();
        assert_eq!(snap.local["silicon"], "M4");
        let (tx, rx) = async_channel::bounded(4);
        submit(
            &base,
            None,
            "chat/completions",
            json!({"model":snap.models[0]["id"],"stream":true}),
            &tx,
        )
        .unwrap();
        assert!(matches!(rx.try_recv(),Ok(Event::Delta(s,_)) if s=="OK"));
        assert_eq!(worker.join().unwrap()[0]["model"], "demo");
    }
    #[test]
    fn shutdown_interrupts_an_idle_render() {
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let http = generation_agent();
        let worker = http.clone();
        let (tx, _rx) = async_channel::bounded(1);
        let handle = std::thread::spawn(move || {
            submit_with_agent(&worker, &base, None, "images/generations", json!({}), &tx)
        });
        let (mut socket, _) = listener.accept().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let mut buf = [0; 1024];
        assert!(socket.read(&mut buf).unwrap() > 0);
        http.shutdown();
        assert!(std::io::copy(&mut socket, &mut std::io::sink()).is_ok_and(|n| n < 1024));
        assert!(handle.join().unwrap().is_err());
    }
    #[test]
    fn jpeg_results_report_effective_settings_and_magic_fallback() {
        let mut jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new(&mut jpeg)
            .encode(&[0, 0, 0], 1, 1, image::ExtendedColorType::Rgb8)
            .unwrap();
        let reply = json!({
            "data":[{"b64_json": STANDARD.encode(&jpeg), "revised_prompt":"original prompt"}],
            "oxe":{"magic_prompt_status":"fallback_invalid","effective":{"mode":"turbo","steps":6,"seed":4}}
        });
        let (base, worker) = server(vec![("POST /v1/images/generations", reply.to_string())]);
        let (tx, rx) = async_channel::bounded(1);
        submit(
            &base,
            None,
            "images/generations",
            json!({"output_format":"jpeg"}),
            &tx,
        )
        .unwrap();
        let Event::Image(image, summary, expanded) = rx.try_recv().unwrap() else {
            panic!("expected image")
        };
        assert_eq!(image.format, gpui::ImageFormat::Jpeg);
        assert!(summary.starts_with("Turbo (Draft) · 1 × 1 · 6 steps · Seed 4"));
        assert!(summary.contains("invalid expansion, used your prompt"));
        assert!(expanded.is_none());
        assert_eq!(
            magic_result(Some("repaired"), Some("expansion")).1,
            Some("expansion")
        );
        worker.join().unwrap();
    }

    #[test]
    fn png_generation_and_edit() {
        let png=STANDARD.decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=").unwrap();
        let reply = json!({"data":[{"b64_json":STANDARD.encode(&png)}]}).to_string();
        let (base, worker) = server(vec![
            ("POST /v1/images/generations", reply.clone()),
            ("POST /v1/images/edits", reply),
        ]);
        let (tx, rx) = async_channel::bounded(4);
        let mut source = tempfile::NamedTempFile::new().unwrap();
        source.write_all(&png).unwrap();
        submit(
            &base,
            None,
            "images/generations",
            json!({"prompt":"blue"}),
            &tx,
        )
        .unwrap();
        submit(
            &base,
            None,
            "images/edits",
            json!({"image":references(&[crate::Source::File(source.path().into())], None).unwrap(),"prompt":"green"}),
            &tx,
        )
        .unwrap();
        for _ in 0..2 {
            assert!(matches!(rx.try_recv(),Ok(Event::Image(bytes,_,_)) if bytes.bytes==png))
        }
        let edits = &worker.join().unwrap()[1];
        assert!(edits.get("source_path").is_none());
        assert_eq!(edits["image"][0], STANDARD.encode(png));
    }
}

#[derive(Default, PartialEq)]
pub struct Cockpit {
    pub status: Json,
    pub load: String,
    pub verification: String,
    pub acceptance: Option<f32>,
}
impl Cockpit {
    fn sample(status: Json, slots: Json, metrics: &str) -> Self {
        let counter = |key: &str| {
            metrics
                .lines()
                .filter_map(|l| l.split_once(' '))
                .find(|(name, _)| *name == key)
                .and_then(|(_, v)| v.parse::<u64>().ok())
        };
        let ratio = |a, b| {
            let n = counter(b)?;
            (n > 0).then_some(counter(a)? as f32 / n as f32)
        };
        let acceptance = ratio(
            "oxe_speculative_accepted_total",
            "oxe_speculative_drafted_total",
        );
        let depth = ratio(
            "oxe_verification_accepted_total",
            "oxe_verification_rounds_total",
        );
        let percent = acceptance.map_or("—".into(), |r| format!("{:.1}%", 100. * r));
        let depth = depth.map_or("—".into(), |r| format!("{r:.2}"));
        let verification = format!("Accepted {percent}   ·   Verified tokens/round {depth}");
        let slots = slots.as_array().map_or("—".into(), |rows| {
            format!(
                "{}/{}",
                rows.iter().filter(|v| v["is_processing"] == true).count(),
                rows.len()
            )
        });
        let thermal = counter("oxe_thermal_pauses_total").map_or("—".into(), |v| v.to_string());
        let pacing = match counter("oxe_thermal_pacing") {
            Some(0) => "idle",
            Some(_) => "active",
            None => "—",
        };
        let mem = &status["elastic_memory"];
        let parked = mem["parked_bytes"]
            .as_u64()
            .map_or(String::new(), |v| format!(" · {} MiB parked", v >> 20));
        let tune = status["tuned_width"]
            .as_u64()
            .map_or("—".into(), |n| format!("width {n}"));
        let mode = mem["mode"].as_str().unwrap_or("—");
        let load = format!(
            "Slots {slots}   ·   Thermal pacing {pacing} ({thermal} pauses)   ·   Elastic {mode}{parked}   ·   Tune {tune}"
        );
        Self {
            status,
            load,
            verification,
            acceptance,
        }
    }
}

pub fn cockpit(base: &str) -> Result<Cockpit> {
    let base = endpoint(base)?;
    let http = agent(2);
    let end = Instant::now() + Duration::from_secs(2);
    let get = |path: &str| get_json_until(&http, &format!("{base}{path}"), Some(end));
    let status = get("/status")?;
    let slots = get("/slots").unwrap_or_default();
    let mut req = http.get(format!("{base}/metrics"));
    if let Some(auth) = local_auth(&base)? {
        req = req.header("Authorization", auth);
    }
    let metrics = end
        .checked_duration_since(Instant::now())
        .and_then(|remaining| {
            req.config()
                .timeout_global(Some(remaining))
                .build()
                .call()
                .ok()
        })
        .filter(|r| r.status().is_success())
        .and_then(|mut r| {
            r.body_mut()
                .with_config()
                .limit(128 << 10)
                .read_to_string()
                .ok()
        })
        .unwrap_or_default();
    Ok(Cockpit::sample(status, slots, &metrics))
}
#[test]
fn cockpit_denominators() {
    let c = Cockpit::sample(
        json!({"elastic_memory":{"mode":"on","parked_bytes":1048576}}),
        json!([{"is_processing":true},{}]),
        "oxe_speculative_accepted_total 3\noxe_speculative_drafted_total 4\noxe_verification_rounds_total 0\n",
    );
    assert_eq!(c.acceptance, Some(0.75));
    assert!(c.load.contains("1/2") && c.load.contains("1 MiB"));
    assert!(c.verification.ends_with('—'));
}

#[test]
fn preview_does_not_complete_a_job() {
    let (tx, rx) = async_channel::bounded(2);
    let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
    png.extend(512u32.to_be_bytes());
    png.extend(512u32.to_be_bytes());
    for kind in ["image_edit", "image_generation"] {
        let data = format!(
            "data: {}\r\n\r\n",
            json!({"type":format!("{kind}.partial_image"),"b64_json":STANDARD.encode(&png)})
        );
        assert!(image_stream(data.as_bytes(), &tx).is_err());
        assert!(matches!(rx.try_recv(),Ok(Event::Preview(frame)) if frame==png));
        let mut bad = png.clone();
        bad[12..16].copy_from_slice(b"IDAT");
        let bad = data.replace(&STANDARD.encode(&png), &STANDARD.encode(&bad));
        assert!(image_stream(bad.as_bytes(), &tx).is_err());
        assert!(rx.try_recv().is_err());
    }
}
