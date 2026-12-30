//! `oxe serve`: one OpenAI-compatible listener over supervised local engines.
//!
//! Same-model chats share a lifecycle lease. An image may retain a sleeping chat child.
//! SSE bytes pass through unchanged, including `:` comments and in-stream error events.
use crate::models_cmd::{self, Config, ModelConfig};
use bytes::Bytes;
use http_body_util::{combinators::BoxBody, BodyExt, Full, Limited, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use oxe_control::status::ThroughputTelemetry;
use oxe_supervisor::child_auth::ChildAuth;
use oxe_supervisor::lifecycle::{Lifecycle, MemorySample, Model, Policy, RequestLease};
use oxe_supervisor::memory::MemorySource;
use oxe_supervisor::Config as LaunchConfig;
use oxe_supervisor::{admission, client_auth};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::io::{self, ErrorKind, IoSlice};
use std::net::{Ipv4Addr, SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Weak;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

#[path = "control.rs"]
mod control;
#[path = "image_prompt.rs"]
mod image_prompt;
#[path = "mesh_worker.rs"]
mod mesh_worker;
#[path = "profiles.rs"]
pub(crate) mod profiles;
#[path = "reclaim.rs"]
mod reclaim;
use oxe_control::jobs::{Event, Jobs};

type ServeBody = BoxBody<Bytes, Infallible>;

const MAX_REQUEST_BYTES: usize = 32 * 1024 * 1024;
const MAX_UPSTREAM_HEAD: usize = 64 * 1024;
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const UPSTREAM_SILENCE_TIMEOUT: Duration = Duration::from_secs(600);
const POOL_IDLE_TTL: Duration = Duration::from_secs(55);
const POOL_MAX_IDLE: usize = 4;
const HEALTH_FRESHNESS: Duration = Duration::from_millis(1000);
const HEALTH_BODY_LIMIT: usize = 16 * 1024;
const THROUGHPUT_TICK_INTERVAL: Duration = Duration::from_millis(500);
const IDLE_TICK_INTERVAL: Duration = Duration::from_millis(1000);
const TRANSITION_TICK_INTERVAL: Duration = Duration::from_millis(100);
pub(crate) const FORWARD_HEADERS: &[(&str, &str)] = &[
    ("x-oxe-mode", "X-Oxe-Mode"),
    ("x-oxe-session", "X-Oxe-Session"),
    ("x-session-id", "X-Session-Id"),
    ("x-oxe-turn-kind", "X-Oxe-Turn-Kind"),
    ("x-oxe-snapshot", "X-Oxe-Snapshot"),
    ("x-oxe-state-policy", "X-Oxe-State-Policy"),
    ("x-oxe-priority", "X-Oxe-Priority"),
    ("idempotency-key", "Idempotency-Key"),
];

const USAGE: &str = "\
usage: oxe serve [[--model] GGUF_OR_CHECKPOINT] [--fitq-preverified] [--draft-model FITQ2_FOLDER] [--streamed-experts [--hot-experts-bytes N]] [--fair-quantum-ms N] [--mesh-gguf MODEL@IP] [--allow-empty] [--config PATH] [--listen 127.0.0.1:8090] [--allow-remote] [--api-key-file PATH]

Concurrent chats take turns every 250 ms by default. Use --fair-quantum-ms 0 for FIFO.
Serve every model in ~/.config/oxe/models.toml behind one OpenAI-compatible listener.
Use --allow-empty to start before installing models. POST /_control/v1/reload refreshes the local catalog.
GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions,
POST /v1/messages, POST /v1/messages/count_tokens, POST /v1/responses, POST /v1/images/generations, POST /v1/images/edits and POST /v1/images/prompt.
Text defaults to Exact. Images default to Fast. Use MODEL:strict for reference images.
See oxe models --help for speed, memory and quality trade-offs.
GET /slots and /metrics read the ready chat engine.
GET /props and /_local/status expose the catalog and resident state.
Audio models serve POST /v1/audio/speech and realtime models also serve WS /v1/realtime.
POST /v1/audio/transcriptions supports fixture signals only.
Children start on private loopback ports. Image and audio jobs can retain a sleeping chat child.
Non-loopback listeners require both --allow-remote and --api-key-file PATH
(or OXE_API_KEY_FILE). With a key file, every route requires Authorization: Bearer KEY.
Use one key per line.
SIGTERM and SIGINT stop the listener, stop the engine child (TERM, grace, KILL, wait) and exit 0.";

pub fn image(args: &[String]) -> Result<(), String> {
    if matches!(args.first().map(String::as_str), Some("inspect" | "add")) {
        return models_cmd::image_setup(args);
    }
    let mut index = 0;
    while matches!(
        args.get(index).map(String::as_str),
        Some("--listen" | "--endpoint" | "--base-url" | "--api-key-file")
    ) {
        index += 2;
    }
    let command = args
        .get(index)
        .map(String::as_str)
        .filter(|s| matches!(*s, "prompt" | "generate" | "edit"));
    let preview = command == Some("prompt");

    let mut preview_path = None;
    let mut as_json = false;
    let mut prompt = None;
    let mut size = None;
    let mut output = None;
    let mut options = json!({});
    let usage = "usage: oxe image inspect PATH_OR_REPO [--json]
       oxe image add PATH_OR_REPO [--alias NAME] [--config PATH] [--dry-run]
       oxe image [--endpoint URL | --listen HOST:PORT] [--api-key-file PATH]
         [generate|edit] MODEL (PROMPT | --caption-file FILE) OUTPUT [SIZE]
         [--image FILE]... [--mask PNG] [--mask-mode alpha|luma]
         [--quality auto|low|medium|standard|high|hd] [--steps N]
         [--output-format png|jpeg] [--magic-prompt off|auto|on] [--progress] [--preview FILE.png]
       oxe image prompt MODEL --prompt TEXT [--size SIZE] [--image FILE] [--json]

An explicit --steps takes precedence over --quality. Ideogram Turbo defaults to 6 steps.
Masked edits require PNG output.";
    let mut api_key_file: Option<String> = None;
    let mut endpoint = None;
    let mut images = Vec::new();
    let mut remaining = 20u64 << 20;
    let mut pos: Vec<&str> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if command.is_some() && i == index {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("{usage}");
                return Ok(());
            }
            "--preview" if !preview => {
                i += 1;
                preview_path = Some(
                    args.get(i)
                        .ok_or("--preview requires an output PNG path")?
                        .as_str(),
                );
                options["stream"] = json!(true);
                options["partial_images"] = json!(3);
            }
            "--progress" if !preview => {
                options["stream"] = json!(true);
                options["oxe_progress"] = json!(true)
            }
            "--json" if preview => as_json = true,
            flag @ ("--prompt"
            | "--size"
            | "--output"
            | "--caption-file"
            | "--magic-prompt"
            | "--magic-prompt-seed"
            | "--seed"
            | "--steps") => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or_else(|| format!("{flag} requires a value"))?;
                match flag {
                    "--prompt" => prompt = Some(val.as_str()),
                    "--output" => output = Some(val.as_str()),
                    "--size" => size = Some(val.as_str()),
                    "--magic-prompt" => options["magic_prompt"] = json!(val),
                    "--caption-file" => {
                        use std::io::Read;
                        let mut s = String::new();
                        std::fs::File::open(val)
                            .and_then(|f| f.take(16385).read_to_string(&mut s))
                            .map_err(|_| "cannot read caption file")?;
                        if s.len() > 16384 {
                            return Err("caption exceeds 16 KiB".into());
                        }
                        options["caption"] = json!(s);
                    }
                    _ => {
                        options[flag[2..].replace('-', "_")] = json!(val
                            .parse::<u64>()
                            .map_err(|_| "expected unsigned integer")?)
                    }
                }
            }
            flag @ ("--quality" | "--mask-mode" | "--output-format") if !preview => {
                i += 1;
                let val = args.get(i).ok_or(usage)?.as_str();
                let choices: &[&str] = match flag {
                    "--quality" => &["auto", "low", "medium", "standard", "high", "hd"],
                    "--mask-mode" => &["alpha", "luma"],
                    _ => &["png", "jpeg"],
                };
                if !choices.contains(&val) {
                    return Err(format!("{flag} expects {}", choices.join("|")));
                }
                options[flag[2..].replace('-', "_")] = json!(val);
            }
            flag @ ("--image" | "--mask") => {
                use base64::{engine::general_purpose::STANDARD, Engine};
                use std::io::Read;
                i += 1;
                let path = args
                    .get(i)
                    .ok_or_else(|| format!("{flag} requires a file"))?;
                if flag == "--mask" && (preview || options.get("mask").is_some()) {
                    return Err("supply one mask for an image edit".into());
                }
                if flag == "--image" && images.len() == 4 {
                    return Err("at most four references".into());
                }
                let mut bytes = Vec::new();
                std::fs::File::open(path)
                    .and_then(|f| f.take(remaining + 1).read_to_end(&mut bytes))
                    .map_err(|e| e.to_string())?;
                remaining = remaining
                    .checked_sub(bytes.len() as u64)
                    .ok_or("references exceed 20 MiB")?;
                if flag == "--mask" {
                    options["mask"] = json!(STANDARD.encode(bytes));
                } else {
                    images.push(STANDARD.encode(bytes));
                }
            }
            "--api-key-file" => {
                i += 1;
                let Some(path) = args.get(i) else {
                    return Err(format!("--api-key-file requires a path\n{usage}"));
                };
                api_key_file = Some(path.clone());
            }
            flag @ ("--listen" | "--endpoint" | "--base-url") => {
                i += 1;
                let addr = args.get(i).ok_or(usage)?;
                if endpoint.is_some() {
                    return Err("specify the image endpoint once".into());
                }
                endpoint = Some(if flag == "--listen" {
                    format!("http://{addr}")
                } else {
                    let base = addr.trim_end_matches('/');
                    base.strip_suffix("/v1").unwrap_or(base).to_owned()
                });
            }
            arg if arg.starts_with('-') => return Err(format!("unknown flag {arg}\n{usage}")),
            arg => pos.push(arg),
        }
        i += 1;
    }
    let mut args = pos.into_iter();
    let model = args.next().ok_or(usage)?;
    let prompt = prompt
        .or_else(|| {
            if options["caption"].is_string() {
                Some("")
            } else {
                args.next()
            }
        })
        .ok_or(usage)?;
    if !preview {
        output = output.or_else(|| args.next());
    }
    let size = size.or_else(|| args.next()).unwrap_or("auto");
    if args.next().is_some()
        || (!preview && output.is_none())
        || (command == Some("edit") && images.is_empty())
        || (command == Some("generate") && !images.is_empty())
    {
        return Err(usage.into());
    }
    let has_mask = options.get("mask").is_some();
    if has_mask && images.is_empty() {
        return Err("--mask needs an --image canvas".into());
    }
    if !has_mask && options.get("mask_mode").is_some() {
        return Err("--mask-mode requires --mask".into());
    }
    if preview_path.is_some() && preview_path == output {
        return Err("choose distinct preview and final image paths".into());
    }
    let mut jpeg = false;
    if let Some(path) = output {
        let format = image_output_format(path, options["output_format"].as_str(), has_mask)?;
        jpeg = format == "jpeg";
        options["output_format"] = json!(format);
    }
    let endpoint = endpoint.unwrap_or_else(|| {
        crate::preferences::load()
            .unwrap_or_default()
            .local_endpoint()
    });
    let uri = endpoint
        .parse::<ureq::http::Uri>()
        .map_err(|_| "invalid image endpoint")?;
    if !matches!(uri.scheme_str(), Some("http" | "https"))
        || uri.authority().is_none_or(|a| a.as_str().contains('@'))
        || uri.path() != "/"
        || uri.query().is_some()
    {
        return Err("image endpoint must be an HTTP or HTTPS origin".into());
    }
    let auth = if api_key_file.is_some() {
        client_auth::load_keys(api_key_file, "oxe image")?
            .first()
            .map(|key| {
                std::str::from_utf8(key)
                    .map(|token| format!("Bearer {token}"))
                    .map_err(|_| "api key must be valid UTF-8")
            })
            .transpose()?
    } else {
        oxe_control::local_auth(&endpoint).map_err(|e| e.to_string())?
    };
    let mut body = options;
    body["model"] = json!(model);
    body["prompt"] = json!(prompt);
    body["size"] = json!(size);
    if preview && body["magic_prompt"].is_null() {
        body["magic_prompt"] = json!("on");
    }
    let agent = ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .build()
        .new_agent();
    let route = if images.is_empty() {
        "generations"
    } else {
        body["images"] = json!(images);
        "edits"
    };
    let route = match (preview, route) {
        (true, "edits") => "prompt?edit=1",
        (true, _) => "prompt",
        _ => route,
    };
    let url = format!("{endpoint}/v1/images/{route}");
    let mut req = agent.post(&url).header("Content-Type", "application/json");
    if let Some(auth) = auth {
        req = req.header("Authorization", auth);
    }
    let mut response = req
        .send(body.to_string().as_bytes())
        .map_err(|e| e.to_string())?;
    oxe_control::check_response(&mut response)?;
    if response
        .headers()
        .get("content-type")
        .is_some_and(|v| v.as_bytes().starts_with(b"text/event-stream"))
    {
        use std::io::{BufRead, BufReader, Read};
        let reader = BufReader::new(response.body_mut().as_reader().take(80 << 20));
        for line in reader.lines() {
            let line = line.map_err(|_| "image stream interrupted")?;
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let event: Value = serde_json::from_str(data).map_err(|_| "invalid image event")?;
            match event["type"].as_str() {
                Some("oxe.image.progress") => {
                    if let (Some(k), Some(n)) = (event["current"].as_u64(), event["total"].as_u64())
                    {
                        eprintln!("Denoising {k}/{n}")
                    } else if let Some(stage @ ("conditioning" | "decoding" | "encoding")) =
                        event["stage"].as_str()
                    {
                        eprintln!("{stage}")
                    }
                }
                Some("image_generation.partial_image" | "image_edit.partial_image") => {
                    if let Some(path) = preview_path {
                        use base64::{engine::general_purpose::STANDARD, Engine};
                        let bytes = STANDARD
                            .decode(
                                event["b64_json"]
                                    .as_str()
                                    .filter(|v| v.len() <= 2 << 20)
                                    .ok_or("missing preview")?,
                            )
                            .map_err(|_| "invalid preview")?;
                        if !bytes.starts_with(b"\x89PNG\r\n\x1a\n")
                            || bytes.len() < 24
                            || &bytes[12..16] != b"IHDR"
                            || bytes[16..24]
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .any(|w| !(1..=512).contains(&u32::from_be_bytes(*w)))
                        {
                            return Err("invalid preview dimensions".into());
                        }
                        let path = std::path::Path::new(path);
                        let dir = path
                            .parent()
                            .filter(|p| !p.as_os_str().is_empty())
                            .unwrap_or_else(|| std::path::Path::new("."));
                        let mut tmp =
                            tempfile::NamedTempFile::new_in(dir).map_err(|e| e.to_string())?;
                        std::io::Write::write_all(&mut tmp, &bytes).map_err(|e| e.to_string())?;
                        tmp.persist(path)
                            .map_err(|e| format!("cannot save preview: {e}"))?;
                    }
                }
                Some("image_generation.completed" | "image_edit.completed") => {
                    use base64::{engine::general_purpose::STANDARD, Engine};
                    let bytes = STANDARD
                        .decode(event["b64_json"].as_str().ok_or("missing image")?)
                        .map_err(|_| "invalid image")?;
                    return save_image(output.ok_or(usage)?, &bytes, jpeg);
                }
                Some("error") => {
                    return Err(event["error"]["message"]
                        .as_str()
                        .unwrap_or("image inference failed")
                        .to_owned())
                }
                _ => {}
            }
        }
        return Err("incomplete image stream".into());
    }
    let bytes = response
        .body_mut()
        .with_config()
        .limit(80 << 20)
        .read_to_vec()
        .map_err(|e| e.to_string())?;
    if preview {
        let value: Value = serde_json::from_slice(&bytes).map_err(|_| "invalid prompt response")?;
        if as_json {
            println!("{value}")
        } else {
            println!(
                "{}",
                value["data"][0]["revised_prompt"]
                    .as_str()
                    .ok_or("missing revised prompt")?
            )
        }
        return Ok(());
    }
    let image = image_flow::images::first_image(&bytes)?;
    save_image(output.ok_or(usage)?, &image, jpeg)
}

fn image_output_format(
    path: &str,
    requested: Option<&str>,
    has_mask: bool,
) -> Result<&'static str, String> {
    let extension = Path::new(path)
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase);
    let implied = match extension.as_deref() {
        Some("jpg" | "jpeg") => Some("jpeg"),
        Some("png") => Some("png"),
        _ => None,
    };
    let jpeg = requested.or(implied) == Some("jpeg");
    if jpeg && has_mask {
        return Err("masked edits require PNG output to preserve protected pixels".into());
    }
    let format = if jpeg { "jpeg" } else { "png" };
    if implied.is_some_and(|ext| ext != format) {
        return Err("choose an output filename extension matching --output-format".into());
    }
    Ok(format)
}

fn save_image(path: &str, bytes: &[u8], jpeg: bool) -> Result<(), String> {
    let signature: &[u8] = if jpeg {
        b"\xff\xd8\xff"
    } else {
        b"\x89PNG\r\n\x1a\n"
    };
    if !bytes.starts_with(signature) {
        return Err("image response does not match the requested output format".into());
    }
    std::fs::write(path, bytes).map_err(|e| e.to_string())
}

pub fn run(args: &[String]) -> ! {
    #[cfg(all(target_os = "linux", feature = "npu-device"))]
    if args == ["--probe-npu-caps"] {
        profiles::probe_caps();
    }
    let mut config = models_cmd::default_config_path();
    let mut listen: Option<String> = None;
    let mut mesh_spec = None;
    let mut fair_ms = None;
    let mut direct = None;
    let mut fitq_args = Vec::new();
    let mut preverified = false;
    let mut allow_empty = false;
    let mut allow_remote = false;
    let mut api_key_file = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                i += 1;
                config = PathBuf::from(value(args, i, "--config"));
            }
            "--listen" => {
                i += 1;
                listen = Some(value(args, i, "--listen").to_string());
            }
            "--api-key-file" => {
                i += 1;
                api_key_file = Some(value(args, i, "--api-key-file").to_owned());
            }
            "--fair-quantum-ms" => {
                i += 1;
                fair_ms = Some(
                    value(args, i, "--fair-quantum-ms")
                        .parse::<u64>()
                        .ok()
                        .filter(|n| *n <= 600_000)
                        .unwrap_or_else(|| fail("--fair-quantum-ms expects 0..=600000")),
                );
            }
            "--fitq-preverified" => preverified = true,
            "--streamed-experts" => fitq_args.push(args[i].clone()),
            flag @ ("--hot-experts-bytes"
            | "--draft-model"
            | "--spec-type"
            | "--spec-draft-n-max") => {
                fitq_args.push(flag.to_owned());
                i += 1;
                fitq_args.push(value(args, i, flag).to_owned());
            }
            "--model" if direct.is_none() => {
                i += 1;
                direct = Some(value(args, i, "--model"));
            }
            "--mesh-gguf" => {
                i += 1;
                mesh_spec = Some(value(args, i, "--mesh-gguf"));
            }
            "--allow-empty" => allow_empty = true,
            "--allow-remote" => allow_remote = true,
            "-h" | "--help" => {
                use oxe_control::opt_ins::{STREAM, TRUST};
                println!("{USAGE}\n\nDirect FITQ launches\n{STREAM}\n{TRUST}");
                std::process::exit(0)
            }
            path if !path.starts_with('-') && direct.is_none() => direct = Some(path),
            flag => fail(&format!("unknown argument {flag}\n\n{USAGE}")),
        }
        i += 1;
    }
    if (preverified || !fitq_args.is_empty())
        && !direct.is_some_and(|p| std::path::Path::new(p).join("fitq_manifest.json").is_file())
    {
        fail("FITQ options require a direct FITQ2 folder");
    }
    let migration = if direct.is_none() && config == models_cmd::default_config_path() {
        server::upgrade::prepare_models()
            .unwrap_or_else(|e| fail(&format!("{}: {e}", config.display())))
    } else {
        None
    };
    let load = if allow_empty {
        models_cmd::load_or_empty
    } else {
        Config::load
    };
    let mut cfg = if let Some(path) = direct {
        let mut cfg =
            models_cmd::direct_config_with_args(path, fitq_args).unwrap_or_else(|e| fail(&e));
        if preverified {
            cfg.models
                .get_mut("local")
                .unwrap()
                .arguments
                .push("--fitq-preverified".into());
        }
        cfg
    } else {
        let loaded = match &migration {
            Some(change) => Config::parse(&config, change.migrated()),
            None => load(&config),
        };
        loaded.unwrap_or_else(|e| {
            if config.exists() {
                fail(&e)
            } else {
                fail(&format!(
                    "no config at {}; run `oxe models add <model.gguf>` (or `oxe import-oxa`) first\n{e}",
                    config.display()
                ))
            }
        })
    };
    if let Some(listen) = listen {
        cfg.listen = listen;
    }
    cfg.allow_remote |= allow_remote;
    if !allow_empty && cfg.models.is_empty() {
        fail(&format!(
            "no models configured in {}; run `oxe models add <model.gguf>` first",
            config.display()
        ));
    }
    let address: SocketAddr = cfg
        .listen
        .parse()
        .unwrap_or_else(|_| fail(&format!("--listen {}: expected IP:PORT", cfg.listen)));
    let keys = client_auth::load_keys(api_key_file, "oxe serve").unwrap_or_else(|e| fail(&e));
    if !address.ip().is_loopback() && (!cfg.allow_remote || keys.is_empty()) {
        fail(&format!(
            "refusing non-loopback listen address {}; requires --allow-remote and --api-key-file PATH (or OXE_API_KEY_FILE)",
            address
        ));
    }
    let mut host = Host::with_quantum(cfg, fair_ms).unwrap_or_else(|e| fail(&e));
    host.direct = direct.is_some();
    let host = Arc::new(host);
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap_or_else(|e| fail(&format!("tokio runtime: {e}")));
    if let Some(spec) = mesh_spec {
        if keys.is_empty() {
            fail("--mesh-gguf requires an API key")
        }
        let worker = runtime
            .block_on(mesh_worker::Worker::new(spec, &host.cfg))
            .unwrap_or_else(|e| fail(&e.to_string()));
        host.mesh_worker.set(Arc::new(worker)).ok();
    }
    if let Err(error) = runtime.block_on(serve(host, address, keys, RunMode::Foreground(migration)))
    {
        fail(&format!("serve: {error}"));
    }
    std::process::exit(0)
}

pub fn check(
    cfg: Config,
    mut address: SocketAddr,
    keys: Vec<Vec<u8>>,
    model: Option<String>,
) -> Result<(), String> {
    let host = Arc::new(Host::new(cfg)?);
    address.set_port(0);
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?
        .block_on(serve(host, address, keys, RunMode::Check(model)))
        .map_err(|e| e.to_string())
}

enum RunMode {
    Foreground(Option<server::upgrade::CatalogueChange>),
    Check(Option<String>),
}

/// Share the normal engine lifecycle, including signal handling and graceful
/// shutdown. A blocking terminal read must never hold up signal-driven exit.
pub fn temporary(
    cfg: Config,
    listener: TcpListener,
    chat: impl FnOnce() -> Result<(), String> + Send + 'static,
) -> Result<(), String> {
    let mut host = Host::new(cfg)?;
    host.direct = true;
    let host = Arc::new(host);
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::from_std(listener).map_err(|e| e.to_string())?;
        let (tx, rx) = tokio::sync::oneshot::channel();
        std::thread::spawn(move || {
            let _ = tx.send(chat());
        });
        let mut result = Ok(());
        let finished = async {
            result = rx
                .await
                .unwrap_or_else(|_| Err("chat thread stopped".into()));
        };
        serve_listener(
            host,
            listener,
            Vec::new(),
            RunMode::Foreground(None),
            finished,
        )
        .await
        .map_err(|e| e.to_string())?;
        result
    })
}

async fn serve(
    host: Arc<Host>,
    address: SocketAddr,
    keys: Vec<Vec<u8>>,
    mode: RunMode,
) -> io::Result<()> {
    let listener = tokio::net::TcpListener::bind(address).await?;
    serve_listener(host, listener, keys, mode, std::future::pending()).await
}

async fn serve_listener(
    host: Arc<Host>,
    listener: tokio::net::TcpListener,
    keys: Vec<Vec<u8>>,
    mode: RunMode,
    finished: impl std::future::Future<Output = ()>,
) -> io::Result<()> {
    tokio::pin!(finished);
    let address = listener.local_addr()?;
    let access = Arc::new(ClientAccess {
        loopback_port: address.ip().is_loopback().then_some(address.port()),
        keys,
    });
    // SIGTERM (systemd stop, `kill`) and SIGINT (Ctrl-C) both stop accepting, then take the
    // engine down through the supervisor's own stop path instead of leaving it orphaned.
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    let mut interrupt = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?;
    eprintln!(
        "oxe serve: listening on http://{address}/v1 ({} model(s), engine {})",
        host.cfg.models.len(),
        host.binary.display()
    );
    let host = LiveHost::new(host);
    if let RunMode::Foreground(Some(change)) = &mode {
        change.apply()?;
    }
    let checking = matches!(mode, RunMode::Check(_));
    let client = access.clone();
    let verification = async move {
        let RunMode::Check(model) = mode else {
            return std::future::pending().await;
        };
        tokio::task::spawn_blocking(move || {
            crate::start_cmd::verify(address, model, client.keys.first().map(Vec::as_slice))
        })
        .await
        .map_err(io::Error::other)?
        .map_err(io::Error::other)
    };
    tokio::pin!(verification);
    let interrupted = || {
        if checking {
            Err(io::Error::new(ErrorKind::Interrupted, "check interrupted"))
        } else {
            Ok(())
        }
    };
    let result = loop {
        let (stream, peer) = tokio::select! {
            result = &mut verification => break result,
            accepted = listener.accept() => match accepted { Ok(v)=>v, Err(e)=>break Err(e) },
            _ = terminate.recv() => break interrupted(),
            _ = interrupt.recv() => break interrupted(),
            _ = &mut finished => break Ok(()),
        };
        let _ = stream.set_nodelay(true);
        let io = TokioIo::new(stream);
        let access = access.clone();
        let host = host.clone();
        tokio::spawn(async move {
            let service = service_fn(move |request| {
                let host = host.clone();
                let access = access.clone();
                async move { Ok::<_, Infallible>(handle(request, host, &access, address, peer).await) }
            });
            let _ = hyper::server::conn::http1::Builder::new()
                .serve_connection(io, service)
                .with_upgrades()
                .await;
        });
    };
    drop(listener);
    eprintln!("oxe serve: stopping the engine");
    let permit = host.reload.clone().acquire_owned().await.unwrap();
    host.reload.close();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        host.current.blocking_read().shutdown()
    })
    .await
    .unwrap_or_else(|error| Err(io::Error::other(format!("shutdown task: {error}"))))?;
    result
}

pub(crate) struct ClientAccess {
    pub(crate) loopback_port: Option<u16>,
    pub(crate) keys: Vec<Vec<u8>>,
}

impl ClientAccess {
    pub(crate) fn rejection(
        &self,
        headers: &hyper::HeaderMap,
        messages: bool,
    ) -> Option<Response<ServeBody>> {
        if let Some(port) = self.loopback_port {
            let hosts = headers.get_all("host").iter().map(|v| v.as_bytes());
            if let Err(message) = client_auth::check_host(hosts, port, &[]) {
                return Some(request_error(
                    messages,
                    StatusCode::FORBIDDEN,
                    message.into(),
                    "invalid_request_error",
                    "invalid_host",
                ));
            }
        }
        if self.keys.is_empty() {
            return None;
        }
        // Compare every pair, independent of which file entry matches.
        let mut matched = false;
        for token in headers
            .get_all("authorization")
            .iter()
            .filter_map(|v| v.to_str().ok())
            .filter_map(client_auth::bearer_token)
            .chain(
                headers
                    .get_all("x-api-key")
                    .iter()
                    .filter(move |_| messages)
                    .map(|v| v.as_bytes()),
            )
        {
            for key in &self.keys {
                matched |= client_auth::ct_eq(token, key);
            }
        }
        if matched {
            return None;
        }
        let mut reply = request_error(
            messages,
            StatusCode::UNAUTHORIZED,
            "Invalid API Key".into(),
            "authentication_error",
            "invalid_api_key",
        );
        reply.headers_mut().insert(
            "WWW-Authenticate",
            hyper::header::HeaderValue::from_static("Bearer"),
        );
        Some(reply)
    }
}

struct LiveHost {
    decisions: Arc<server::decision::DecisionLog>,
    pending_reload: AtomicBool,
    current: tokio::sync::RwLock<Arc<Host>>,
    reload: Arc<Semaphore>,
    // Cover HTTP work before it acquires a supervisor lease. Streams keep the lease.
    request_admission: tokio::sync::RwLock<()>,
}

impl LiveHost {
    fn new(host: Arc<Host>) -> Arc<Self> {
        Arc::new(Self {
            decisions: Default::default(),
            current: tokio::sync::RwLock::new(host),
            pending_reload: AtomicBool::new(false),
            reload: Arc::new(Semaphore::new(1)),
            request_admission: tokio::sync::RwLock::new(()),
        })
    }
}

async fn handle(
    request: Request<Incoming>,
    live: Arc<LiveHost>,
    access: &ClientAccess,
    address: SocketAddr,
    peer: SocketAddr,
) -> Response<ServeBody> {
    let messages = server::anthropic::is_messages(request.uri().path());
    if let Some(reply) = access.rejection(request.headers(), messages) {
        return reply;
    }
    if request.uri().path().starts_with("/_control/") {
        return control::route(request, live, address, peer, !access.keys.is_empty()).await;
    }
    let host = live.current.read().await.clone();
    match (request.method(), request.uri().path()) {
        (_, path)
            if path.starts_with("/_local/mesh/")
                && host.mesh_worker.get().is_some()
                && host.active_requests.load(Ordering::Acquire) == 0 =>
        {
            let Ok(_request) = live.request_admission.try_read() else {
                return busy_response(messages);
            };
            match host
                .mesh_worker
                .get()
                .unwrap()
                .clone()
                .handle(request, host.clone())
                .await
            {
                Ok(v) => json_response(StatusCode::OK, v),
                Err(_) => busy_response(false),
            }
        }
        (&Method::GET, "/health") | (&Method::GET, "/v1/health") => {
            host.refresh_child_throughput().await;
            json_response(StatusCode::OK, host.health_body())
        }
        (&Method::GET, path @ ("/metrics" | "/slots")) if peer.ip().is_loopback() => {
            let Some(bytes) = host.sample_child(path).await else {
                return error_body(StatusCode::SERVICE_UNAVAILABLE, "no ready inference worker");
            };
            let content = if path == "/slots" {
                "application/json"
            } else {
                "text/plain; version=0.0.4; charset=utf-8"
            };
            Response::builder()
                .header("Content-Type", content)
                .body(Full::new(bytes).boxed())
                .unwrap()
        }
        (&Method::GET, "/status" | "/v1/status") => {
            host.refresh_child_throughput().await;
            let mut status = host.health_body();
            let mut discovery = host.discovery();
            status["throughput"] = discovery["throughput"].take();
            if let Some(fields) = status["throughput"]["silicon"].as_object().cloned() {
                status.as_object_mut().unwrap().extend(fields);
            }
            status["active_backend"] = discovery["active_backend"].take();
            status["mesh_peers"] = host.attach_mesh(&mut status);
            if let Some(mut sample) = host
                .sample_child("/status")
                .await
                .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            {
                for field in ["elastic_memory", "tuned_width", "shadow_strict"] {
                    status[field] = sample[field].take();
                }
            }
            json_response(StatusCode::OK, status)
        }
        (&Method::GET, "/props" | "/_local/status") => {
            host.refresh_child_throughput().await;
            json_response(StatusCode::OK, host.discovery())
        }
        (&Method::GET, "/v1/realtime")
        | (&Method::POST, "/v1/audio/speech" | "/v1/audio/transcriptions") => {
            let Ok(_request) = live.request_admission.try_read() else {
                return busy_response(messages);
            };
            let Some(_admission) = server::http::Admission::enter() else {
                return busy_response(messages);
            };
            audio(request, host).await
        }
        (&Method::GET, path) if path.starts_with("/v1/models/") => {
            let id = &path["/v1/models/".len()..];
            let mut catalog = host.models_body();
            if let Some(row) = catalog["data"]
                .as_array_mut()
                .and_then(|rows| rows.iter_mut().find(|v| v["id"] == id))
            {
                json_response(StatusCode::OK, row.take())
            } else {
                error_body(StatusCode::NOT_FOUND, "unknown model")
            }
        }
        (&Method::GET, "/v1/models") | (&Method::GET, "/models") => {
            let mut catalog = host.models_body();
            catalog["recommended"] = json!(host.recommended());
            if server::responses::has_client_version(request.uri().query().unwrap_or("")) {
                catalog["models"] = json!(host.codex_models());
            }
            json_response(StatusCode::OK, catalog)
        }
        (&Method::POST, "/v1/images/generations" | "/v1/images/edits" | "/v1/images/prompt")
        | (&Method::POST, "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens")
        | (&Method::POST, "/v1/completions")
        | (&Method::POST, "/v1/responses" | "/responses") => {
            let Ok(_request) = live.request_admission.try_read() else {
                return busy_response(messages);
            };
            let Some(_admission) = server::http::Admission::enter() else {
                return busy_response(messages);
            };
            let path = request.uri().path().to_string();
            chat(request, host, path, live.decisions.clone()).await
        }
        (&Method::GET, "/") => json_response(
            StatusCode::OK,
            json!({"service": "oxe", "models": host.cfg.models.len()}),
        ),
        (method, path) => request_error(
            messages,
            StatusCode::NOT_FOUND,
            format!("Unknown route {method} {path}"),
            "invalid_request_error",
            "not_found",
        ),
    }
}

async fn audio(request: Request<Incoming>, host: Arc<Host>) -> Response<ServeBody> {
    static UPLOADS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);
    let Ok(_slot) = UPLOADS.try_acquire() else {
        return busy_response(false);
    };
    let (model, job) = match server::realtime::parse(request).await {
        Ok(v) => v,
        Err(e) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                e.into(),
                "invalid_request_error",
                "invalid_audio",
            )
        }
    };
    let Some(kind) = host
        .cfg
        .models
        .get(&model)
        .filter(|m| m.advertised)
        .and_then(ModelConfig::audio_kind)
    else {
        return openai_error(
            StatusCode::NOT_FOUND,
            "unknown audio model".into(),
            "invalid_request_error",
            "model_not_found",
        );
    };
    if matches!(job, server::realtime::Job::Socket(..)) && kind != "realtime" {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "expected realtime model".into(),
            "invalid_request_error",
            "wrong_modality",
        );
    }
    let full = host.cfg.models[&model].model == Path::new("s2-q8-fixture-v1");
    let path = &host.cfg.models[&model].model;
    let real = path.is_absolute().then(|| path.clone());
    if matches!(&job,server::realtime::Job::Speech(_,_,fish) if *fish!=real.is_some())
        || (real.is_some() && matches!(job, server::realtime::Job::Transcript(..)))
    {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "unsupported voice or transcription".into(),
            "invalid_request_error",
            "wrong_modality",
        );
    }
    let needs_model =
        (full || real.is_some()) && !matches!(job, server::realtime::Job::Transcript(..));
    let required = if real.is_some() {
        8u64 << 30
    } else if needs_model {
        6u64 << 30
    } else {
        256 << 20
    };
    // A shared group must never admit multiple audio allocations.
    static AUDIO: Semaphore = Semaphore::const_new(1);
    let acquire = async {
        let slot = AUDIO.acquire().await.map_err(|_| ServeError::Busy)?;
        let h = host.clone();
        let audio_id = model.clone();
        let shared = tokio::task::spawn_blocking(move || {
            let headroom = oxe_supervisor::memory::image_headroom().unwrap_or(0);
            for (id, companion) in &h.audio_companions {
                if *id != audio_id || headroom < required {
                    companion.pressure();
                }
            }
            h.try_audio_group(required)
        })
        .await
        .map_err(|_| ServeError::Busy)?;
        let (lease, limit) = match shared {
            Some(group) => {
                let limit = host.cfg.models[&group.id].max_concurrent;
                (AudioAdmission::Shared(group), limit)
            }
            None => (AudioAdmission::Exclusive(host.exclusive().await?), 1),
        };
        Ok::<_, ServeError>((slot, lease, limit))
    };
    let Ok(Ok((slot, lease, limit))) = tokio::time::timeout(Duration::from_secs(2), acquire).await
    else {
        return busy_response(false);
    };
    let activity = Activity::new(&host, limit);
    let audio_id = model.clone();
    let ticker = host.clone();
    let admitted = tokio::task::spawn_blocking(move || -> io::Result<_> {
        host.evict_image()?;
        let mut resident = host.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        if let AudioAdmission::Exclusive(ref exclusive) = lease {
            if host.observe_lifecycle(&resident).pid.is_some() {
                host.pool.clear();
                host.clear_healthy();
                let released = host.hibernate(&resident);
                resident
                    .transient(exclusive, required, released, Instant::now())?
                    .finish_transient()?;
            }
        }
        let sample = host.probe.host()?;
        let headroom = oxe_supervisor::memory::image_headroom()?;
        if let AudioAdmission::Shared(group) = &lease {
            let status = resident.status();
            if status.pid != Some(group.pid)
                || status.state != oxe_supervisor::State::Ready
                || !audio_fits(
                    server::cache::meminfo().0.unwrap_or_default(),
                    headroom,
                    sample,
                    host.models[&group.id].required_available_bytes,
                    required,
                )
            {
                return Err(io::Error::other("audio admission changed"));
            }
        }
        if sample.available_bytes.min(headroom) < required
            || (needs_model
                && cfg!(target_os = "linux")
                && (!sample.swap_limit_zero || sample.swap_current_bytes != 0))
        {
            return Err(io::Error::other("insufficient audio headroom"));
        }
        host.observe_lifecycle(&resident);
        drop(resident);
        let companion = host
            .audio_companions
            .get(&audio_id)
            .filter(|_| needs_model)
            .cloned();
        *host.audio_active.lock().unwrap_or_else(|e| e.into_inner()) = Some(audio_id);
        host.jobs.notify(Event::Status);
        server::realtime::Worker::start(
            companion,
            real,
            AudioLease {
                _slot: slot,
                activity,
                _lease: lease,
            },
        )
    })
    .await;
    match admitted {
        Ok(Ok(worker)) => {
            if needs_model {
                ticker.start_ticker();
            }
            server::realtime::respond(model, job, worker).await
        }
        _ => busy_response(false),
    }
}

async fn chat(
    request: Request<Incoming>,
    host: Arc<Host>,
    path: String,
    decisions: Arc<server::decision::DecisionLog>,
) -> Response<ServeBody> {
    let messages = server::anthropic::is_messages(&path);
    let mut forwarded_headers: Vec<(&'static str, String)> = Vec::new();
    let mut has_oxe_mode = false;
    for &(lower, canonical) in FORWARD_HEADERS {
        if lower == "x-oxe-mode" {
            if let Some(mode) = server::http::oxe_mode_header(request.headers()) {
                has_oxe_mode = true;
                forwarded_headers.push((canonical, mode.to_owned()));
            }
            continue;
        }
        if let Some(value) = request
            .headers()
            .get(lower)
            .and_then(|v| v.to_str().ok())
            .filter(|s| !s.is_empty() && !s.contains(['\r', '\n']))
        {
            forwarded_headers.push((canonical, value.to_owned()));
        }
    }
    let image = path.starts_with("/v1/images/");
    let request_edit = request.uri().query() == Some("edit=1");
    static IMAGE_QUEUE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(3);
    let image_permit = if image {
        match IMAGE_QUEUE.try_acquire() {
            Ok(p) => Some(p),
            Err(_) => return busy_response(messages),
        }
    } else {
        None
    };
    let ct = if image {
        request
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_owned()
    } else {
        String::new()
    };
    let read = read_body(request.into_body());
    let result = if image {
        match tokio::time::timeout(Duration::from_secs(30), read).await {
            Ok(result) => result,
            Err(_) => {
                return json_response(
                    StatusCode::REQUEST_TIMEOUT,
                    serde_json::json!({"error":{"message":"image upload timeout"}}),
                )
            }
        }
    } else {
        read.await
    };
    let mut body = match result {
        Ok(body) => body,
        Err(error) => return error_response(messages, error),
    };
    let mut image_job = None;
    let model = if image {
        let parsed = tokio::task::block_in_place(|| {
            image_flow::images::parse(
                &ct,
                &body,
                path.ends_with("/edits") || path.ends_with("/prompt") && request_edit,
            )
        });
        match parsed {
            Ok(job) => {
                let id = job.model.clone();
                image_job = Some(job);
                id
            }
            Err(e) => {
                return request_error(
                    messages,
                    StatusCode::BAD_REQUEST,
                    e,
                    "invalid_request_error",
                    "invalid_image_request",
                )
            }
        }
    } else {
        match extract_route(&body) {
            Ok((Some(model), explicit)) => {
                has_oxe_mode |= explicit;
                model
            }
            Ok((None, _)) => {
                return request_error(
                    messages,
                    StatusCode::BAD_REQUEST,
                    "the request has no model field".into(),
                    "invalid_request_error",
                    "missing_model",
                )
            }
            Err(error) => {
                return request_error(
                    messages,
                    StatusCode::BAD_REQUEST,
                    format!("the request body is not JSON: {error}"),
                    "invalid_request_error",
                    "invalid_json",
                )
            }
        }
    };
    let Some(base_id) = host.resolve_base(&model).map(str::to_owned) else {
        return request_error(
            messages,
            StatusCode::NOT_FOUND,
            format!("model {model:?} is not configured; GET /v1/models lists the available ids"),
            "invalid_request_error",
            "model_not_found",
        );
    };
    if host.cfg.models[&base_id].audio_kind().is_some()
        || host.cfg.models[&base_id].image() != image
    {
        return request_error(
            messages,
            StatusCode::BAD_REQUEST,
            "wrong endpoint for model".into(),
            "invalid_request_error",
            "wrong_modality",
        );
    }
    if let Some(mode) = host.default_header(&model, has_oxe_mode, image) {
        forwarded_headers.push(("X-Oxe-Mode", mode.to_owned()));
    }
    let acquired = if let Some(mut job) = image_job {
        match image_prompt::prepare(&host, &base_id, &mut job, path.ends_with("/prompt")).await {
            Err(e) => return error_response(messages, ServeError::InvalidImage(e)),
            Ok(Some(preview)) => return json_response(StatusCode::OK, preview),
            Ok(None) => {}
        }
        if let Some(report) = job.worker_report() {
            forwarded_headers.push(("X-Oxe-Image-Report", report));
            drop(body);
            body = tokio::task::block_in_place(|| job.worker_body());
            forwarded_headers.push(("Content-Type", "application/json".into()));
        } else {
            forwarded_headers.push(("Content-Type", ct));
        }
        host.acquire_image(&base_id, job).await
    } else {
        host.acquire(&base_id).await
    };
    let mut active = match acquired {
        Err(err @ ServeError::TooLarge) => return error_response(messages, err),
        Ok(active) => active,
        Err(error @ (ServeError::Busy | ServeError::InvalidImage(_))) => {
            return error_response(messages, error)
        }
        Err(ServeError::Unknown) => {
            return request_error(
                messages,
                StatusCode::NOT_FOUND,
                format!("model {model:?} is not configured"),
                "invalid_request_error",
                "model_not_found",
            )
        }
        Err(ServeError::Engine(message)) => {
            return request_error(
                messages,
                StatusCode::SERVICE_UNAVAILABLE,
                format!("model {model:?} could not start: {message}"),
                "unavailable_error",
                "engine_unavailable",
            )
        }
    };
    // A replacement request may fail partway through updating resident KV.
    if !image && !path.ends_with("/count_tokens") {
        host.prefix.lock().unwrap().take();
    }
    let endpoint = host.endpoints[&base_id].clone();
    let req_head = match build_upstream_head(
        &path,
        endpoint.port,
        &endpoint.token,
        &forwarded_headers,
        body.len(),
    ) {
        Ok(head) => head,
        Err(message) => {
            return request_error(
                messages,
                StatusCode::BAD_REQUEST,
                message,
                "invalid_request_error",
                "invalid_request",
            )
        }
    };
    let opened = match open_upstream(
        &host.pool,
        endpoint.port,
        active.pid,
        req_head.as_bytes(),
        &body,
    )
    .await
    {
        Ok(opened) => opened,
        Err(message) => {
            host.clear_healthy();
            return request_error(
                messages,
                StatusCode::BAD_GATEWAY,
                message,
                "server_error",
                "engine_unavailable",
            );
        }
    };
    host.record_healthy(active.pid, Instant::now());
    if !image && (200..300).contains(&opened.status) {
        *host.sleeping.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
    let status = opened.status;
    active.cacheable = image && (200..300).contains(&status);
    let content_type = opened.content_type;
    let prefix = (!image && (200..300).contains(&status))
        .then(|| {
            let mode = forwarded_headers
                .iter()
                .find(|(k, _)| *k == "X-Oxe-Mode")
                .map_or("", |(_, v)| v.as_str());
            let mut prefix = crate::fleet::Prefix::build(&body, &path, &model, mode)?;
            prefix.bind(host.cache_epoch(&base_id, active.pid));
            Some(prefix)
        })
        .flatten();
    let state = UpstreamStream {
        _image_permit: image_permit,
        decisions: ((200..300).contains(&status) && !path.ends_with("/count_tokens"))
            .then(|| (endpoint.clone(), decisions)),
        prefix,
        stream: Some(opened.stream),
        decoder: opened.decoder,
        pending: opened.pending,
        buf: vec![0u8; 16 * 1024],
        keep_alive: opened.keep_alive,
        port: endpoint.port,
        pid: active.pid,
        pool: host.pool.clone(),
        host: host.clone(),
        active: Some(active),
        finished: false,
    };
    let stream = futures_util::stream::unfold(state, |mut state| async move {
        if state.finished {
            return None;
        }
        loop {
            if !state.pending.is_empty() {
                let pending = std::mem::take(&mut state.pending);
                let mut out = Vec::new();
                if state.decoder.feed(&pending, &mut out).is_err() {
                    state.finish_error();
                    return None;
                }
                if !out.is_empty() {
                    return Some((Ok::<_, Infallible>(Frame::data(Bytes::from(out))), state));
                }
                if state.decoder.done() {
                    state.finish_clean();
                    return None;
                }
                if state.finished {
                    return None;
                }
            }
            if state.decoder.done() {
                state.finish_clean();
                return None;
            }
            let read = {
                let Some(stream) = state.stream.as_ref() else {
                    state.finish_error();
                    return None;
                };
                // Time each read separately so SSE comments also reset the silence limit.
                tokio::time::timeout(
                    UPSTREAM_SILENCE_TIMEOUT,
                    read_stream(stream, &mut state.buf),
                )
                .await
            };
            match read {
                Ok(Ok(0)) => {
                    if state.decoder.complete() {
                        state.finish_clean();
                    } else {
                        state.finish_error();
                    }
                    return None;
                }
                Ok(Ok(n)) => {
                    let mut out = Vec::new();
                    if state.decoder.feed(&state.buf[..n], &mut out).is_err() {
                        state.finish_error();
                        return None;
                    }
                    // Return the final frame before collecting child telemetry.
                    // The next poll observes decoder.done() above.
                    if !out.is_empty() {
                        return Some((Ok::<_, Infallible>(Frame::data(Bytes::from(out))), state));
                    }
                    if state.finished {
                        return None;
                    }
                }
                Ok(Err(_)) | Err(_) => {
                    state.finish_error();
                    return None;
                }
            }
        }
    });
    let mut builder = Response::builder()
        .status(StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY))
        .header("Cache-Control", "no-cache");
    if let Some(content_type) = content_type {
        builder = builder.header("Content-Type", content_type);
    }
    builder
        .body(StreamBody::new(stream).boxed())
        .unwrap_or_else(|_| error_body(StatusCode::INTERNAL_SERVER_ERROR, "invalid response"))
}

// ---- Lightweight zero-DOM JSON `"model"` extractor ----

/// Extract the top-level `"model"` string field from a JSON request body without building a
/// `serde_json::Value` DOM for the entire payload. Validates full RFC 8259 syntax so malformed
/// requests still return `400 invalid_json`, and matches `Value::get("model").and_then(as_str)`
/// (last duplicate model wins). Also report any root-level oxe_mode key.
fn extract_route(body: &[u8]) -> Result<(Option<String>, bool), String> {
    let text = std::str::from_utf8(body).map_err(|e| format!("invalid UTF-8: {e}"))?;
    let mut scanner = JsonScanner {
        text,
        bytes: text.as_bytes(),
        pos: 0,
        explicit: false,
    };
    scanner.skip_ws();
    let model = if scanner.peek() == Some(b'{') {
        scanner.scan_root_object()?
    } else {
        scanner.skip_value(0)?;
        None
    };
    scanner.skip_ws();
    if scanner.pos != scanner.bytes.len() {
        return Err("trailing characters".into());
    }
    Ok((model, scanner.explicit))
}

struct JsonScanner<'a> {
    explicit: bool,
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonScanner<'a> {
    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn scan_root_object(&mut self) -> Result<Option<String>, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut model: Option<String> = None;
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(None);
        }
        loop {
            self.skip_ws();
            let (raw_key, key_esc) = self.scan_string_slice()?;
            let decoded;
            let key = if key_esc {
                decoded = decode_json_string(raw_key, true)?;
                decoded.as_str()
            } else {
                &raw_key[1..raw_key.len() - 1]
            };
            let is_model = key == "model";
            let is_oxe_mode = key == "oxe_mode";
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("expected `:` after object key".into());
            }
            self.pos += 1;
            self.skip_ws();
            if is_model {
                if self.peek() == Some(b'"') {
                    let (raw_val, val_esc) = self.scan_string_slice()?;
                    model = Some(decode_json_string(raw_val, val_esc)?);
                } else {
                    self.skip_value(1)?;
                    model = None;
                }
            } else if is_oxe_mode {
                if self.peek() == Some(b'"') {
                    let (raw_val, val_esc) = self.scan_string_slice()?;
                    let decoded = decode_json_string(raw_val, val_esc)?;
                    if !decoded.trim().is_empty() {
                        self.explicit = true;
                    }
                } else {
                    self.skip_value(1)?;
                }
            } else {
                self.skip_value(1)?;
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(model);
                }
                _ => return Err("expected `,` or `}` in object".into()),
            }
        }
    }

    fn scan_string_slice(&mut self) -> Result<(&'a str, bool), String> {
        if self.peek() != Some(b'"') {
            return Err("expected string".into());
        }
        let start = self.pos;
        self.pos += 1;
        let mut escaped = false;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok((&self.text[start..self.pos], escaped));
                }
                b'\\' => {
                    escaped = true;
                    self.pos += 1;
                    let esc = self
                        .peek()
                        .ok_or_else(|| "EOF while parsing a string escape".to_string())?;
                    match esc {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.pos += 1;
                        }
                        b'u' => {
                            self.pos += 1;
                            let code = self.read_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err("lone leading surrogate in hex escape".into());
                                }
                                self.pos += 2;
                                let low = self.read_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid trailing surrogate in hex escape".into());
                                }
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err("lone trailing surrogate in hex escape".into());
                            }
                        }
                        _ => return Err("invalid escape sequence".into()),
                    }
                }
                0x00..=0x1F => return Err("control character found in string".into()),
                _ => {
                    self.pos += 1;
                }
            }
        }
        Err("EOF while parsing a string".into())
    }

    fn read_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "EOF while parsing unicode escape".to_string())?;
        let mut val = 0u16;
        for &b in slice {
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err("invalid unicode escape".into()),
            };
            val = (val << 4) | digit;
        }
        self.pos += 4;
        Ok(val)
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), String> {
        if depth > 128 {
            return Err("recursion limit exceeded".into());
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                self.scan_string_slice()?;
                Ok(())
            }
            Some(b'{') => self.skip_object(depth + 1),
            Some(b'[') => self.skip_array(depth + 1),
            Some(b't') => self.expect_literal(b"true"),
            Some(b'f') => self.expect_literal(b"false"),
            Some(b'n') => self.expect_literal(b"null"),
            Some(b'-' | b'0'..=b'9') => self.skip_number(),
            Some(_) => Err("expected value".into()),
            None => Err("EOF while parsing a value".into()),
        }
    }

    fn skip_object(&mut self, depth: usize) -> Result<(), String> {
        self.pos += 1; // '{'
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            self.scan_string_slice()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("expected `:` after object key".into());
            }
            self.pos += 1;
            self.skip_value(depth)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err("expected `,` or `}` in object".into()),
            }
        }
    }

    fn skip_array(&mut self, depth: usize) -> Result<(), String> {
        self.pos += 1; // '['
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_value(depth)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => return Err("expected `,` or `]` in array".into()),
            }
        }
    }

    fn expect_literal(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err("invalid literal".into())
        }
    }

    fn skip_number(&mut self) -> Result<(), String> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    return Err("leading zero in number".into());
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err("invalid number".into()),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err("expected digit after decimal point".into());
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !self.peek().is_some_and(|b| b.is_ascii_digit()) {
                return Err("expected digit in exponent".into());
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        Ok(())
    }
}

fn decode_json_string(raw: &str, escaped: bool) -> Result<String, String> {
    if !escaped {
        Ok(raw[1..raw.len() - 1].to_string())
    } else {
        serde_json::from_str::<String>(raw).map_err(|e| e.to_string())
    }
}

// ---- Async HTTP/1.1 Keep-Alive Backend Proxy Pool ----

struct PooledConn {
    stream: tokio::net::TcpStream,
    idle_since: Instant,
}

#[derive(Default)]
struct UpstreamPool {
    inner: Mutex<BTreeMap<(u16, u32), Vec<PooledConn>>>,
}

impl UpstreamPool {
    fn take(&self, port: u16, pid: u32) -> Option<tokio::net::TcpStream> {
        let mut map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let list = map.get_mut(&(port, pid))?;
        while let Some(conn) = list.pop() {
            if conn.idle_since.elapsed() >= POOL_IDLE_TTL {
                continue;
            }
            if socket_is_idle_open(&conn.stream) {
                return Some(conn.stream);
            }
        }
        None
    }

    fn put(&self, port: u16, pid: u32, stream: tokio::net::TcpStream) {
        if !socket_is_idle_open(&stream) {
            return;
        }
        let mut map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        // Drop any entries belonging to an older child pid on the same port.
        map.retain(|&(p, old_pid), _| p != port || old_pid == pid);
        let list = map.entry((port, pid)).or_default();
        if list.len() < POOL_MAX_IDLE {
            list.push(PooledConn {
                stream,
                idle_since: Instant::now(),
            });
        }
    }

    fn clear(&self) {
        let mut map = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        map.clear();
    }
}

/// Non-blocking check that an idle keep-alive socket has neither EOF nor stray unread bytes.
fn socket_is_idle_open(stream: &tokio::net::TcpStream) -> bool {
    let mut probe = [0u8; 1];
    matches!(
        stream.try_read(&mut probe),
        Err(ref e) if e.kind() == ErrorKind::WouldBlock
    )
}

fn build_upstream_head(
    path: &str,
    port: u16,
    token: &str,
    headers: &[(&str, String)],
    body_len: usize,
) -> Result<String, String> {
    if !path.starts_with('/') || path.bytes().any(|b| b <= b' ') {
        return Err("invalid upstream request path".into());
    }
    let mut head = String::with_capacity(256);
    let _ = write!(
        head,
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: keep-alive\r\nAccept: text/event-stream\r\nAuthorization: Bearer {token}\r\nContent-Length: {body_len}\r\n"
    );
    if !headers
        .iter()
        .any(|(n, _)| n.eq_ignore_ascii_case("content-type"))
    {
        head.push_str("Content-Type: application/json\r\n");
    }
    for (name, value) in headers {
        if value.contains(['\r', '\n']) {
            return Err("invalid request header value".into());
        }
        let _ = write!(head, "{name}: {value}\r\n");
    }
    head.push_str("\r\n");
    Ok(head)
}

struct UpstreamOpen {
    stream: tokio::net::TcpStream,
    status: u16,
    content_type: Option<String>,
    decoder: BodyDecoder,
    pending: Vec<u8>,
    keep_alive: bool,
}

struct UpstreamStream {
    _image_permit: Option<tokio::sync::SemaphorePermit<'static>>,
    decisions: Option<(Endpoint, Arc<server::decision::DecisionLog>)>,
    prefix: Option<crate::fleet::Prefix>,
    stream: Option<tokio::net::TcpStream>,
    decoder: BodyDecoder,
    pending: Vec<u8>,
    buf: Vec<u8>,
    keep_alive: bool,
    port: u16,
    pid: u32,
    pool: Arc<UpstreamPool>,
    host: Arc<Host>,
    active: Option<Active>,
    finished: bool,
}

impl Drop for UpstreamStream {
    fn drop(&mut self) {
        // A downstream client can stop polling after the last data frame.
        if !self.finished && self.decoder.done() {
            self.finish_clean();
        }
    }
}

impl UpstreamStream {
    fn finish_clean(&mut self) {
        self.finished = true;
        if self.keep_alive && self.decoder.clean_eof() {
            if let Some(stream) = self.stream.take() {
                self.pool.put(self.port, self.pid, stream);
            }
        } else {
            self.stream.take();
        }
        if let Some(p) = self.prefix.as_mut() {
            p.observed = Instant::now();
        }
        if self.prefix.is_some() {
            *self.host.prefix.lock().unwrap() = self.prefix.take();
        }
        self.host.record_healthy(self.pid, Instant::now());
        if let Some(active) = self.active.as_mut() {
            active.clean = true;
        }
        // An image job owns its transient child until collection. Text
        // telemetry must release the request slot and catalog immediately.
        // The endpoint cursor coalesces concurrent snapshots.
        if let (Some((endpoint, log)), Ok(runtime)) =
            (self.decisions.take(), tokio::runtime::Handle::try_current())
        {
            let image = self.active.take().filter(|active| active.image.is_some());
            let pid = self.pid;
            let finished_at = Instant::now();
            runtime.spawn(async move {
                let _pin = image;
                endpoint.collect_decisions(pid, finished_at, &log).await;
            });
        }
        self.active.take();
    }

    fn finish_error(&mut self) {
        self.finished = true;
        self.stream.take();
        self.active.take();
    }
}

async fn connect_upstream(port: u16) -> Result<tokio::net::TcpStream, String> {
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let stream = tokio::time::timeout(
        UPSTREAM_CONNECT_TIMEOUT,
        tokio::net::TcpStream::connect(addr),
    )
    .await
    .map_err(|_| format!("connecting to the engine at 127.0.0.1:{port} timed out"))?
    .map_err(|e| format!("cannot reach the engine at 127.0.0.1:{port}: {e}"))?;
    let _ = stream.set_nodelay(true);
    Ok(stream)
}

async fn open_upstream(
    pool: &UpstreamPool,
    port: u16,
    pid: u32,
    req_head: &[u8],
    body: &[u8],
) -> Result<UpstreamOpen, String> {
    let pooled = pool.take(port, pid);
    let (stream, reused) = match pooled {
        Some(stream) => (stream, true),
        None => (connect_upstream(port).await?, false),
    };
    match exchange_head(stream, req_head, body).await {
        Ok(opened) => Ok(opened),
        Err(ExchangeError::Stale) if reused => {
            // Peer closed the idle keep-alive socket (e.g. Connection: close without header
            // or idle timeout); transparently open one fresh socket and send once.
            let fresh = connect_upstream(port).await?;
            exchange_head(fresh, req_head, body)
                .await
                .map_err(|e| e.into_message())
        }
        Err(e) => Err(e.into_message()),
    }
}

enum ExchangeError {
    Stale,
    Fatal(String),
}

impl ExchangeError {
    fn into_message(self) -> String {
        match self {
            ExchangeError::Stale => {
                "the engine closed the connection before the response headers".into()
            }
            ExchangeError::Fatal(msg) => msg,
        }
    }
}

async fn exchange_head(
    stream: tokio::net::TcpStream,
    req_head: &[u8],
    body: &[u8],
) -> Result<UpstreamOpen, ExchangeError> {
    match tokio::time::timeout(
        UPSTREAM_SILENCE_TIMEOUT,
        write_all_vectored(&stream, req_head, body),
    )
    .await
    {
        Ok(Ok(())) => {}
        Ok(Err(e))
            if matches!(
                e.kind(),
                ErrorKind::BrokenPipe
                    | ErrorKind::ConnectionReset
                    | ErrorKind::ConnectionAborted
                    | ErrorKind::UnexpectedEof
                    | ErrorKind::WriteZero
            ) =>
        {
            return Err(ExchangeError::Stale);
        }
        Ok(Err(e)) => {
            return Err(ExchangeError::Fatal(format!("request write failed: {e}")));
        }
        Err(_) => {
            return Err(ExchangeError::Fatal(
                "timed out writing request to the engine".into(),
            ));
        }
    }

    let mut acc = Vec::with_capacity(512);
    loop {
        let (head_bytes, rest) = read_response_head(
            &stream,
            &mut acc,
            if req_head.starts_with(b"POST /v1/images/") {
                Duration::from_secs(7200)
            } else {
                UPSTREAM_SILENCE_TIMEOUT
            },
        )
        .await?;
        let parsed = parse_response_head(&head_bytes).map_err(ExchangeError::Fatal)?;
        if (100..200).contains(&parsed.status) && parsed.status != 101 {
            // Skip interim 1xx informational responses (e.g. 100 Continue).
            acc = rest;
            continue;
        }
        let framing = framing_of(parsed.status, &parsed.headers).map_err(ExchangeError::Fatal)?;
        let content_type = header(&parsed.headers, "content-type").map(str::to_owned);
        let keep_alive = can_keep_alive(parsed.http11, framing, &parsed.headers);
        return Ok(UpstreamOpen {
            stream,
            status: parsed.status,
            content_type,
            decoder: BodyDecoder::new(framing),
            pending: rest,
            keep_alive,
        });
    }
}

async fn write_all_vectored(
    stream: &tokio::net::TcpStream,
    head: &[u8],
    body: &[u8],
) -> io::Result<()> {
    let mut head_off = 0usize;
    let mut body_off = 0usize;
    while head_off < head.len() || body_off < body.len() {
        stream.writable().await?;
        let res = if head_off < head.len() && body_off < body.len() {
            let slices = [
                IoSlice::new(&head[head_off..]),
                IoSlice::new(&body[body_off..]),
            ];
            stream.try_write_vectored(&slices)
        } else if head_off < head.len() {
            stream.try_write(&head[head_off..])
        } else {
            stream.try_write(&body[body_off..])
        };
        match res {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::WriteZero,
                    "the engine closed the connection",
                ))
            }
            Ok(n) => {
                let head_rem = head.len() - head_off;
                if n <= head_rem {
                    head_off += n;
                } else {
                    head_off = head.len();
                    body_off += n - head_rem;
                }
            }
            Err(ref e) if e.kind() == ErrorKind::WouldBlock => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

async fn read_stream(stream: &tokio::net::TcpStream, buf: &mut [u8]) -> io::Result<usize> {
    loop {
        stream.readable().await?;
        match stream.try_read(buf) {
            Ok(n) => return Ok(n),
            Err(ref e) if e.kind() == ErrorKind::WouldBlock => continue,
            Err(e) => return Err(e),
        }
    }
}

async fn read_response_head(
    stream: &tokio::net::TcpStream,
    acc: &mut Vec<u8>,
    timeout: Duration,
) -> Result<(Vec<u8>, Vec<u8>), ExchangeError> {
    let mut chunk = [0u8; 4096];
    loop {
        if let Some(pos) = find_bytes(acc, b"\r\n\r\n") {
            let rest = acc.split_off(pos + 4);
            acc.truncate(pos);
            let head = std::mem::take(acc);
            return Ok((head, rest));
        }
        if acc.len() > MAX_UPSTREAM_HEAD {
            return Err(ExchangeError::Fatal(
                "engine response head is too large".into(),
            ));
        }
        let read = tokio::time::timeout(timeout, read_stream(stream, &mut chunk)).await;
        match read {
            Ok(Ok(0)) => {
                if acc.is_empty() {
                    return Err(ExchangeError::Stale);
                }
                return Err(ExchangeError::Fatal(
                    "the engine closed the connection before the response headers".into(),
                ));
            }
            Ok(Ok(n)) => acc.extend_from_slice(&chunk[..n]),
            Ok(Err(e))
                if acc.is_empty()
                    && matches!(
                        e.kind(),
                        ErrorKind::ConnectionReset
                            | ErrorKind::ConnectionAborted
                            | ErrorKind::BrokenPipe
                    ) =>
            {
                return Err(ExchangeError::Stale);
            }
            Ok(Err(e)) => return Err(ExchangeError::Fatal(format!("connection read failed: {e}"))),
            Err(_) => {
                return Err(ExchangeError::Fatal(format!(
                    "no bytes from the engine for {} ms",
                    timeout.as_millis()
                )))
            }
        }
    }
}

struct ParsedHead {
    http11: bool,
    status: u16,
    headers: Vec<(String, String)>,
}

fn parse_response_head(head: &[u8]) -> Result<ParsedHead, String> {
    let text = String::from_utf8_lossy(head);
    let mut lines = text.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let mut parts = status_line.split_whitespace();
    let version = parts.next().unwrap_or("");
    let status = parts.next().and_then(|s| s.parse::<u16>().ok());
    if !version.starts_with("HTTP/") {
        return Err(format!("malformed status line: {status_line:?}"));
    }
    let http11 = version == "HTTP/1.1";
    let status = status.ok_or_else(|| format!("malformed status line: {status_line:?}"))?;
    let mut headers = Vec::new();
    for line in lines {
        if line.is_empty() {
            continue;
        }
        match line.split_once(':') {
            Some((name, value)) => {
                headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()))
            }
            None => return Err(format!("malformed header line: {line:?}")),
        }
    }
    Ok(ParsedHead {
        http11,
        status,
        headers,
    })
}

fn header<'h>(headers: &'h [(String, String)], name: &str) -> Option<&'h str> {
    headers
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.as_str())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Framing {
    Eof,
    Length(usize),
    Chunked,
}

fn framing_of(status: u16, headers: &[(String, String)]) -> Result<Framing, String> {
    if matches!(status, 204 | 304) || (100..200).contains(&status) {
        return Ok(Framing::Length(0));
    }
    if let Some(te) = header(headers, "transfer-encoding") {
        if te.to_ascii_lowercase().contains("chunked") {
            return Ok(Framing::Chunked);
        }
    }
    match header(headers, "content-length") {
        Some(cl) => cl
            .parse::<usize>()
            .map(Framing::Length)
            .map_err(|_| format!("bad content-length: {cl:?}")),
        None => Ok(Framing::Eof),
    }
}

fn can_keep_alive(http11: bool, framing: Framing, headers: &[(String, String)]) -> bool {
    if framing == Framing::Eof {
        return false;
    }
    let mut has_close = false;
    let mut has_keep_alive = false;
    for (name, value) in headers {
        if name == "connection" {
            for token in value.split(',').map(|t| t.trim().to_ascii_lowercase()) {
                if token == "close" {
                    has_close = true;
                } else if token == "keep-alive" {
                    has_keep_alive = true;
                }
            }
        }
    }
    if has_close {
        false
    } else {
        http11 || has_keep_alive
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkState {
    Size,
    Data(usize),
    DataEnd,
    Trailer,
}

struct BodyDecoder {
    framing: Framing,
    chunk: ChunkState,
    buf: Vec<u8>,
    remaining: usize,
    done: bool,
    extra_trailing: bool,
}

impl BodyDecoder {
    fn new(framing: Framing) -> Self {
        BodyDecoder {
            framing,
            chunk: ChunkState::Size,
            buf: Vec::new(),
            remaining: match framing {
                Framing::Length(n) => n,
                _ => 0,
            },
            done: framing == Framing::Length(0),
            extra_trailing: false,
        }
    }

    fn done(&self) -> bool {
        self.done
    }

    fn complete(&self) -> bool {
        self.done || self.framing == Framing::Eof
    }

    fn clean_eof(&self) -> bool {
        self.done && !self.extra_trailing && self.buf.is_empty() && self.framing != Framing::Eof
    }

    fn feed(&mut self, raw: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
        if self.done {
            if !raw.is_empty() {
                self.extra_trailing = true;
            }
            return Ok(());
        }
        match self.framing {
            Framing::Eof => out.extend_from_slice(raw),
            Framing::Length(_) => {
                let n = raw.len().min(self.remaining);
                out.extend_from_slice(&raw[..n]);
                self.remaining -= n;
                if raw.len() > n {
                    self.extra_trailing = true;
                }
                self.done = self.remaining == 0;
            }
            Framing::Chunked => {
                self.buf.extend_from_slice(raw);
                self.decode_chunked(out)?;
            }
        }
        Ok(())
    }

    fn decode_chunked(&mut self, out: &mut Vec<u8>) -> Result<(), String> {
        loop {
            match self.chunk {
                ChunkState::Size => {
                    let pos = match find_bytes(&self.buf, b"\r\n") {
                        Some(p) => p,
                        None if self.buf.len() > MAX_UPSTREAM_HEAD => {
                            return Err("chunk size line too long".into())
                        }
                        None => return Ok(()),
                    };
                    let line = String::from_utf8_lossy(&self.buf[..pos]).into_owned();
                    let size_text = line.split(';').next().unwrap_or("").trim();
                    let size = usize::from_str_radix(size_text, 16)
                        .map_err(|_| format!("bad chunk size {size_text:?}"))?;
                    self.buf.drain(..pos + 2);
                    self.chunk = if size == 0 {
                        ChunkState::Trailer
                    } else {
                        ChunkState::Data(size)
                    };
                }
                ChunkState::Data(rem) => {
                    if self.buf.is_empty() {
                        return Ok(());
                    }
                    let n = rem.min(self.buf.len());
                    out.extend_from_slice(&self.buf[..n]);
                    self.buf.drain(..n);
                    self.chunk = if n == rem {
                        ChunkState::DataEnd
                    } else {
                        ChunkState::Data(rem - n)
                    };
                }
                ChunkState::DataEnd => {
                    if self.buf.len() < 2 {
                        return Ok(());
                    }
                    if &self.buf[..2] != b"\r\n" {
                        return Err("missing CRLF after chunk data".into());
                    }
                    self.buf.drain(..2);
                    self.chunk = ChunkState::Size;
                }
                ChunkState::Trailer => {
                    if self.buf.len() < 2 {
                        return Ok(());
                    }
                    if self.buf.starts_with(b"\r\n") {
                        self.buf.drain(..2);
                        self.done = true;
                        if !self.buf.is_empty() {
                            self.extra_trailing = true;
                        }
                        return Ok(());
                    }
                    match find_bytes(&self.buf, b"\r\n\r\n") {
                        Some(p) => {
                            self.buf.drain(..p + 4);
                            self.done = true;
                            if !self.buf.is_empty() {
                                self.extra_trailing = true;
                            }
                            return Ok(());
                        }
                        None if self.buf.len() > MAX_UPSTREAM_HEAD => {
                            return Err("chunk trailer too long".into())
                        }
                        None => return Ok(()),
                    }
                }
            }
        }
    }
}

fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

async fn read_body(mut body: Incoming) -> Result<Vec<u8>, ServeError> {
    let mut out = Vec::new();
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|error| ServeError::Engine(format!("request body: {error}")))?;
        if let Some(data) = frame.data_ref() {
            if out.len() + data.len() > MAX_REQUEST_BYTES {
                return Err(ServeError::TooLarge);
            }
            out.extend_from_slice(data);
        }
    }
    Ok(out)
}

#[derive(Debug)]
enum ServeError {
    TooLarge,
    Busy,
    Unknown,
    InvalidImage(String),
    Engine(String),
}

#[derive(Default, Clone, Copy)]
struct DecisionCursor {
    pid: u32,
    instance: u64,
    seq: u64,
    collected_at: Option<Instant>,
}

#[derive(Clone)]
struct Endpoint {
    decision_cursor: Arc<tokio::sync::Mutex<DecisionCursor>>,
    nemo: bool,
    port: u16,
    token: String,
}

impl Endpoint {
    async fn collect_decisions(
        &self,
        pid: u32,
        finished_at: Instant,
        log: &server::decision::DecisionLog,
    ) {
        let mut cursor = self.decision_cursor.lock().await;
        // A delayed task may run after a newer child was sampled.
        if cursor.collected_at.is_some_and(|at| at >= finished_at) {
            return;
        }
        let mut req_cursor = if cursor.pid == pid {
            *cursor
        } else {
            DecisionCursor {
                pid,
                ..Default::default()
            }
        };
        let after = (req_cursor.instance != 0 || req_cursor.seq != 0)
            .then_some((req_cursor.instance, req_cursor.seq));
        let requested_at = Instant::now();
        let request = Host::child_get(self, "/_control/v1/decisions?limit=256", 2 << 20, after);
        let Ok(Some(body)) = tokio::time::timeout(Duration::from_millis(250), request).await else {
            return;
        };
        let Ok(payload) = serde_json::from_slice::<Value>(&body) else {
            return;
        };
        if !payload["decisions"].is_array() {
            return;
        }
        let inst = payload["instance"].as_u64().unwrap_or(0);
        if inst != 0 && inst != req_cursor.instance {
            req_cursor.instance = inst;
            req_cursor.seq = 0;
        }
        log.ingest(&payload, &mut req_cursor.seq);
        req_cursor.collected_at = Some(requested_at);
        *cursor = req_cursor;
    }
}

// Only live streams (and the FIFO head waiting for a slot) pin the supervisor
// lease. A weak reference lets the idle timer resume after the final drop.
struct ChatGroup {
    id: String,
    pid: u32,
    _lease: RequestLease,
    slots: Arc<Semaphore>,
}

enum ChatAdmission {
    Shared(Arc<ChatGroup>, OwnedSemaphorePermit),
    Exclusive(RequestLease),
}

// Count admitted work from the start of a load through cleanup. Supervisor
// leases alone also cover background operations such as idle unload.
struct Activity(Arc<Host>);

impl Activity {
    fn new(host: &Arc<Host>, limit: usize) -> Self {
        host.active_limit.store(limit, Ordering::Release);
        host.active_requests.fetch_add(1, Ordering::AcqRel);
        host.jobs.notify(Event::Status);
        Self(host.clone())
    }
}

impl Drop for Activity {
    fn drop(&mut self) {
        if self.0.active_requests.fetch_sub(1, Ordering::AcqRel) == 1 {
            if let Ok(runtime) = tokio::runtime::Handle::try_current() {
                let host = Arc::downgrade(&self.0);
                let jobs = self.0.jobs.clone();
                runtime.spawn(async move {
                    if !Host::poll_child_throughput(&host, true).await {
                        jobs.notify(Event::Status);
                    }
                });
                return;
            }
        }
        self.0.jobs.notify(Event::Status);
    }
}

struct Active {
    // Drop the counter before releasing the slot to its next owner.
    activity: Option<Activity>,
    _slot: Option<(OwnedSemaphorePermit, Arc<ChatGroup>)>,
    lease: Option<RequestLease>,
    image: Option<ImageChild>,
    cacheable: bool,
    clean: bool,
    pid: u32,
}

impl Active {
    fn new(lease: RequestLease, pid: u32, activity: Activity) -> Self {
        Self {
            activity: Some(activity),
            lease: Some(lease),
            _slot: None,
            image: None,
            cacheable: false,
            clean: false,
            pid,
        }
    }
}

impl Drop for Active {
    fn drop(&mut self) {
        if let Some(mut image) = self.image.take() {
            let park = self.clean && self.cacheable;
            let activity = self.activity.take().expect("active image");
            let lease = self.lease.take();
            // Even on disconnect, finish TERM and reap before admitting the next turn.
            let runtime = tokio::runtime::Handle::try_current().ok();
            let park = park && runtime.is_some();
            let cleanup = move || {
                activity.0.pool.clear();
                activity.0.clear_healthy();
                let host = &activity.0;
                let mut idle = host.idle_image.lock().unwrap_or_else(|e| e.into_inner());
                if park && !host.closing.load(Ordering::Acquire) {
                    image.since = Instant::now();
                    *idle = Some(image);
                    host.start_ticker();
                } else if let Err(e) = image.child.finish_transient() {
                    eprintln!("oxe serve: image shutdown: {e}");
                }
                drop(idle);
                *activity
                    .0
                    .image_active
                    .lock()
                    .unwrap_or_else(|e| e.into_inner()) = None;
                drop(activity);
                drop(lease);
            };
            if let Some(runtime) = runtime {
                runtime.spawn_blocking(cleanup);
            } else {
                cleanup();
            }
        }
    }
}

enum TickOutcome {
    Stop,
    Ready,
    Transitioning,
}

trait Probe: Send + Sync {
    fn host(&self) -> io::Result<MemorySample>;
    fn child(&self, pid: u32) -> io::Result<MemorySample>;
    fn host_memory_mode(&self) -> bool;
}

struct RealProbe(MemorySource);

impl Probe for RealProbe {
    fn host(&self) -> io::Result<MemorySample> {
        self.0.sample()
    }
    fn child(&self, pid: u32) -> io::Result<MemorySample> {
        self.0.sample_child(pid)
    }
    fn host_memory_mode(&self) -> bool {
        true
    }
}

/// Model-free test samples: the serve tests run a fake child and must not depend on the host's
/// cgroup layout or swap state. Enabled only by the internal test hook.
struct FakeProbe;

impl Probe for FakeProbe {
    fn host(&self) -> io::Result<MemorySample> {
        Ok(sample())
    }
    fn child(&self, _pid: u32) -> io::Result<MemorySample> {
        Ok(sample())
    }
    fn host_memory_mode(&self) -> bool {
        false
    }
}

fn sample() -> MemorySample {
    MemorySample {
        available_bytes: 32 * 1024 * 1024 * 1024,
        swap_free_bytes: 32 * 1024 * 1024 * 1024,
        psi_full_avg10: 0.0,
        swap_current_bytes: 0,
        swap_limit_zero: true,
        oom_events: 0,
        host_oom_kills: 0,
        pids_max_events: 0,
    }
}

enum AudioAdmission {
    Exclusive(RequestLease),
    Shared(Arc<ChatGroup>),
}

fn audio_fits(total: u64, headroom: u64, sample: MemorySample, llm: u64, audio: u64) -> bool {
    // Reserve the full launch budget even if file-backed weights are
    // reclaimable and hence counted in MemAvailable.
    total >= 24 << 30
        && llm > 0
        && sample.swap_limit_zero
        && sample.swap_current_bytes == 0
        && llm
            .checked_add(audio)
            .and_then(|n| n.checked_add(1 << 30))
            .is_some_and(|needed| needed <= sample.available_bytes.min(headroom))
}

struct AudioLease {
    activity: Activity,
    _lease: AudioAdmission,
    _slot: tokio::sync::SemaphorePermit<'static>,
}
impl Drop for AudioLease {
    fn drop(&mut self) {
        *self
            .activity
            .0
            .audio_active
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
    }
}

struct ImageChild {
    child: Lifecycle,
    since: Instant,
    manifest: Vec<u8>,
}

struct Host {
    direct: bool,
    idle_image: Mutex<Option<ImageChild>>,
    closing: AtomicBool,
    mesh_worker: std::sync::OnceLock<Arc<mesh_worker::Worker>>,
    jobs: Arc<Jobs>,
    image_active: Mutex<Option<String>>,
    editable_images: BTreeSet<String>,
    declarative_images: BTreeSet<String>,
    image_capabilities: BTreeMap<String, Value>,
    audio_active: Mutex<Option<String>>,
    audio_companions: BTreeMap<String, Arc<server::realtime::Companion>>,
    companion_ttl: Duration,
    cfg: Config,
    binary: PathBuf,
    models: BTreeMap<String, Model>,
    /// Each public ID selects one child configuration and request mode.
    routes: BTreeMap<String, (String, &'static str)>,
    public: Vec<profiles::Route>,
    base_environment: BTreeMap<String, String>,
    endpoints: BTreeMap<String, Endpoint>,
    auths: BTreeMap<String, ChildAuth>,
    lifecycle: Mutex<Lifecycle>,
    last_status: Mutex<oxe_control::status::ControlStatus>,
    throughput_probe: Arc<tokio::sync::Mutex<()>>,
    child_telemetry: Mutex<Option<(u32, oxe_control::status::EngineTelemetry)>>,
    gate: oxe_supervisor::lifecycle::RequestGate,
    probe: Box<dyn Probe>,
    agent: ureq::Agent,
    pool: Arc<UpstreamPool>,
    sleeping: Mutex<Option<(u32, u64, u64)>>,
    epoch_key: std::collections::hash_map::RandomState,
    prefix: Mutex<Option<crate::fleet::Prefix>>,
    last_healthy: Mutex<Option<(u32, Instant)>>,
    turn: tokio::sync::Mutex<Weak<ChatGroup>>,
    waiters: Semaphore,
    fair_ms: Option<u64>,
    active_limit: AtomicUsize,
    active_requests: AtomicUsize,
    ticker: AtomicBool,
}

fn child_environment(lookup: impl Fn(&str) -> Option<String>) -> BTreeMap<String, String> {
    [
        "HOME",
        "PATH",
        "TMPDIR",
        "XDG_RUNTIME_DIR",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "LANG",
        "LC_ALL",
        "FASTRPC_LIB",
        "DSP_LIBRARY_PATH",
        "OXF_IO",
    ]
    .into_iter()
    .chain(server::startup_check::runtime_keys())
    .filter_map(|key| lookup(key).map(|v| (key.to_owned(), v)))
    .collect()
}

// Compare names against the resolved child environment so runtime keys and
// models.toml entries stay in sync. Never format parent values.
fn ignored_names(
    names: impl IntoIterator<Item = OsString>,
    forwarded: &BTreeMap<String, String>,
) -> Vec<String> {
    let mut ignored = Vec::new();
    for name in names {
        let key = name.to_string_lossy();
        let parent_only = matches!(
            key.as_ref(),
            "OXE_SERVE_FAKE_MEMORY"
                | "OXE_AUDIO_EXCLUSIVE"
                | "OXE_DESKTOP_RECLAIM"
                | "OXE_UPDATE_CHANNEL"
                | "OXE_MODEL_SHA256"
                | "OXE_UPDATE_BASE_URL"
                | "OXE_MODEL_DIR"
                | "OXE_MODELS_DIR"
                | "OXE_CLUSTER_GATE_URL"
                | "OXE_CLUSTER_IROH_KEY"
                | "OXE_CLUSTER_IROH_LOCAL"
                | "OXE_CLUSTER_RELAY_URL"
                | "OXE_CLUSTER_JOIN_KEY_FILE"
                | "OXI_NOISE_DUMPS"
                | "OXI_PE_HANDOFFS"
                | "OXI_VAE_FIXTURE_1024"
                | "OXI_DIT_TOKENS"
                | "OXI_DIT_TUNE"
        );
        if (key.starts_with("OXE_") || key.starts_with("OXN_") || key == "OXI_NPU_STATS")
            && !parent_only
            && !forwarded.contains_key(key.as_ref())
            && !(cfg!(target_os = "macos") && key == "OXE_METAL")
        {
            ignored.push(key.escape_default().to_string());
        }
    }
    ignored.sort_unstable();
    ignored
}

impl Host {
    fn new(cfg: Config) -> Result<Host, String> {
        Self::with_quantum(cfg, None)
    }

    fn with_quantum(cfg: Config, fair_ms: Option<u64>) -> Result<Host, String> {
        Self::with_child_env(cfg, fair_ms, |key| std::env::var(key).ok())
    }

    fn with_child_env(
        mut cfg: Config,
        fair_ms: Option<u64>,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Result<Host, String> {
        let binary = match &cfg.binary {
            Some(binary) => binary.clone(),
            None => std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent().map(|p| p.join("oxe-server")))
                .ok_or("cannot locate the oxe executable")?,
        };
        if !binary.is_absolute() {
            return Err(format!(
                "engine binary {} must be an absolute path",
                binary.display()
            ));
        }
        if !binary.is_file() && cfg.models.values().any(|m| m.audio_kind().is_none()) {
            return Err(format!(
                "engine binary {} is missing; install oxe-server beside oxe or set `binary` in the config",
                binary.display()
            ));
        }
        let fake_memory = std::env::var_os("OXE_SERVE_FAKE_MEMORY").is_some_and(|v| v == "1");
        let probe: Box<dyn Probe> = if fake_memory {
            Box::new(FakeProbe)
        } else {
            Box::new(RealProbe(MemorySource::default()))
        };
        let mut lifecycle = Lifecycle::new(
            cfg.max_waiters,
            Policy {
                idle_timeout: Some(Duration::from_secs(cfg.idle_unload_seconds)),
            },
        );
        lifecycle.forward_child_stderr();
        if probe.host_memory_mode() {
            lifecycle.use_host_memory();
            lifecycle.prepare_launch_memory(reclaim::PREPARE_LAUNCH_MEMORY);
        }
        let gate = lifecycle.requests();
        let run_dir = run_dir();
        let agent = ureq::Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .timeout_global(Some(Duration::from_millis(500)))
            .build()
            .new_agent();
        let mut models = BTreeMap::new();
        let mut routes = BTreeMap::new();
        let mut endpoints = BTreeMap::new();
        let mut auths = BTreeMap::new();
        // The child runs with a cleared environment. Forward only the harmless base it needs
        // to resolve its own caches; credentials and arbitrary ambient variables stay out.
        let mut base_environment = child_environment(&lookup);
        // Resolve once per catalog, never on the request path. Arcade and login
        // services both start this router, so neither needs a frozen settings copy.
        // Resolve once per catalog, never on the request path. Arcade and login
        // services both start this router, so neither needs a frozen settings copy.
        let settings = crate::preferences::load().unwrap_or_default();
        // Keep effective vocabulary switches in the catalog identity so reload
        // cannot retain a child with a different target distribution.
        for switch in ["OXE_NEMO_LATIN_VOCAB_ONLY", "OXE_QWEN4_LATIN_VOCAB_ONLY"] {
            if let Some(explicit) = base_environment.get(switch) {
                cfg.environment.insert(switch.into(), explicit.clone());
            } else if settings.latin_vocab_only {
                cfg.environment
                    .entry(switch.into())
                    .or_insert_with(|| "1".into());
            }
        }
        if cfg.environment.contains_key("OXE_MESH_SECRET") {
            return Err("mesh credentials cannot be set in the catalog".into());
        }
        base_environment.extend(cfg.environment.clone());
        // Desktop reclaim is configured in the launcher's own environment.
        base_environment.remove("OXE_DESKTOP_RECLAIM");
        for (switch, save, path, pack) in [
            (
                "OXE_NEMO_ONLINE_DISTILL",
                "OXE_NEMO_ONLINE_DISTILL_SAVE",
                "oxe/nemo/drafter.oxvd01",
                "OXE_NEMO_VTCM_DRAFTER",
            ),
            (
                "OXE_QWEN4_ONLINE_DISTILL",
                "OXE_QWEN4_ONLINE_DISTILL_SAVE",
                "oxe/vdraft/qwen4-35b-a3b.oxvd01",
                "OXE_QWEN4_VTCM_DRAFTER",
            ),
        ] {
            // A process-level opt-out must also win over the catalog.
            if let Some(explicit) = lookup(switch) {
                base_environment.insert(switch.into(), explicit);
                continue;
            }
            if let Some(value) =
                settings.online_distill_override(base_environment.get(switch).map(String::as_str))
            {
                if value == "0" || (value == "auto" && !base_environment.contains_key(pack)) {
                    continue;
                }
                base_environment.insert(switch.into(), value.into());
                let cache = base_environment
                    .get("XDG_CACHE_HOME")
                    .map(PathBuf::from)
                    .filter(|p| p.is_absolute())
                    .or_else(|| {
                        base_environment
                            .get("HOME")
                            .map(PathBuf::from)
                            .filter(|p| p.is_absolute())
                            .map(|p| p.join(".cache"))
                    });
                if let Some(root) = cache {
                    base_environment
                        .entry(save.to_owned())
                        .or_insert_with(|| root.join(path).display().to_string());
                }
            }
        }
        let ignored = ignored_names(std::env::vars_os().map(|(name, _)| name), &base_environment);
        if !ignored.is_empty() {
            eprintln!(
                "oxe serve warning: child engines ignore {}. Use oxe settings or models.toml for supported options.",
                ignored.join(", ")
            );
        }
        cfg.validate_aliases()?;
        let mut editable_images = BTreeSet::new();
        let mut declarative_images = BTreeSet::new();
        let mut image_bytes = BTreeMap::new();
        let mut image_capabilities = BTreeMap::new();
        for (id, model) in &mut cfg.models {
            if !model.advertised {
                continue;
            }
            if model.image() {
                let manifest = image_flow::images::Manifest::open(&model.model)?;
                image_bytes.insert(id.clone(), manifest.required()?);
                image_capabilities.insert(id.clone(), image_flow::images::capabilities(&manifest));
                if matches!(manifest, image_flow::images::Manifest::Ideogram { .. }) {
                    editable_images.insert(id.clone());
                }
                if manifest.is_declarative() {
                    // Older catalogues enabled turbo for every image model.
                    model.turbo_mode = false;
                    model.turbo_alias = None;
                    declarative_images.insert(id.clone());
                }
            } else if model.audio_kind().is_none() {
                let flag = "--fair-quantum-ms";
                let configured = model
                    .arguments
                    .windows(2)
                    .rev()
                    .find(|a| a[0] == flag)
                    .map(|a| a[1].as_str())
                    .or_else(|| {
                        base_environment
                            .get("OXE_FAIR_QUANTUM_MS")
                            .map(String::as_str)
                    });
                let override_ms = settings.quantum_override(fair_ms, configured);
                let effective =
                    override_ms.or_else(|| configured.and_then(|s| s.trim().parse().ok()));
                if effective == Some(0) {
                    model.max_concurrent = 1;
                }
                if let Some(ms) = override_ms {
                    model.arguments.extend([flag.into(), ms.to_string()]);
                }
            }
        }
        let caps = profiles::capabilities(&cfg);
        let public = profiles::expand(&mut cfg, &caps)?;
        let mut launches = BTreeMap::new();
        for route in &public {
            if cfg.models[&route.child].audio_kind().is_some() {
                continue;
            }
            if routes
                .insert(route.alias.clone(), (route.child.clone(), route.mode))
                .is_some()
            {
                return Err(format!("duplicate public alias {}", route.alias));
            }
            launches.insert(&route.child, route);
        }
        // Accept an explicit strict suffix without duplicating catalog rows.
        for route in &public {
            let m = &cfg.models[&route.child];
            if route.mode == "strict" && !m.image() && m.audio_kind().is_none() {
                let alias = format!("{}:strict", route.base);
                let target = (route.child.clone(), "strict");
                if routes
                    .insert(alias.clone(), target.clone())
                    .is_some_and(|prior| prior != target)
                {
                    return Err(format!(
                        "Route {alias:?} is reserved for Exact. Choose a different alias."
                    ));
                }
            }
        }
        for (id, route) in launches {
            let model = &cfg.models[id];
            let mut worker_env = base_environment.clone();
            let authorized = if model.image() {
                worker_env.remove("OXE_MESH_DRAFTER");
                if !editable_images.contains(id) {
                    worker_env.remove("OXE_MESH_CFG_PEER");
                }
                worker_env.contains_key("OXE_MESH_CFG_PEER")
            } else {
                worker_env.remove("OXE_MESH_CFG_PEER");
                worker_env
                    .get("OXE_MESH_SERVE_DRAFT")
                    .is_some_and(|s| s == "1")
                    && worker_env.contains_key("OXE_MESH_DRAFTER")
            };
            if authorized {
                if let Some(secret) = lookup("OXE_MESH_SECRET") {
                    worker_env.insert("OXE_MESH_SECRET".into(), secret);
                }
            } else {
                worker_env.remove("OXE_MESH_SECRET");
            }
            let (model, endpoint, auth) = prepare_model(
                id,
                model,
                image_bytes.get(id).copied(),
                route,
                &binary,
                &worker_env,
                &run_dir,
                cfg.startup_timeout_seconds,
            )?;
            models.insert(id.clone(), model);
            endpoints.insert(id.clone(), endpoint);
            auths.insert(id.clone(), auth);
        }
        let ttl = server::service::companion_ttl(
            base_environment
                .get("OXE_COMPANION_TTL_SECS")
                .map(String::as_str),
        );
        let audio_companions = cfg
            .models
            .iter()
            .filter(|(_, model)| {
                model.audio_kind().is_some()
                    && (model.model.is_absolute() || model.model == Path::new("s2-q8-fixture-v1"))
            })
            .map(|(id, _)| (id.clone(), Arc::new(server::realtime::Companion::new(ttl))))
            .collect();
        Ok(Host {
            direct: false,
            jobs: Arc::default(),
            image_active: Mutex::default(),
            editable_images,
            declarative_images,
            image_capabilities,
            idle_image: Mutex::default(),
            closing: AtomicBool::new(false),
            turn: tokio::sync::Mutex::default(),
            waiters: Semaphore::new(cfg.max_waiters),
            cfg,
            binary,
            models,
            routes,
            public,
            base_environment,
            endpoints,
            auths,
            lifecycle: Mutex::new(lifecycle),
            last_status: Mutex::new(Self::empty_status()),
            throughput_probe: Arc::default(),
            child_telemetry: Mutex::default(),
            gate,
            probe,
            agent,
            pool: Arc::new(UpstreamPool::default()),
            sleeping: Mutex::new(None),
            audio_active: Mutex::new(None),
            audio_companions,
            companion_ttl: ttl,
            mesh_worker: Default::default(),
            epoch_key: Default::default(),
            prefix: Mutex::default(),
            last_healthy: Mutex::new(None),
            fair_ms,
            active_limit: AtomicUsize::new(1),
            active_requests: AtomicUsize::new(0),
            ticker: AtomicBool::new(false),
        })
    }

    // An additive reload should not evict a warm child. Keep its launch
    // identity, private endpoint and key together, including during hibernation.
    fn can_retain(&self, next: &Host, id: &str) -> bool {
        let (Some(old), Some(new)) = (self.models.get(id), next.models.get(id)) else {
            return false;
        };
        fn environment(c: &LaunchConfig) -> impl Iterator<Item = (&OsString, &OsString)> {
            c.environment
                .iter()
                .filter(|(k, _)| *k != "OXE_API_KEY_FILE")
        }
        fn arguments(c: &LaunchConfig) -> impl Iterator<Item = &OsString> {
            let mut skip = false;
            c.arguments.iter().filter(move |arg| {
                if std::mem::take(&mut skip) {
                    return false;
                }
                skip = *arg == "--port";
                !skip && !arg.to_string_lossy().starts_with("--port=")
            })
        }
        self.binary == next.binary
            && self.base_environment == next.base_environment
            && self.cfg.max_waiters == next.cfg.max_waiters
            && self.cfg.idle_unload_seconds == next.cfg.idle_unload_seconds
            && self.cfg.startup_timeout_seconds == next.cfg.startup_timeout_seconds
            && self.cfg.models[id].max_concurrent == next.cfg.models[id].max_concurrent
            && old.required_available_bytes == new.required_available_bytes
            && environment(&old.config).eq(environment(&new.config))
            && arguments(&old.config).eq(arguments(&new.config))
    }

    fn resolve_base(&self, requested: &str) -> Option<&str> {
        self.routes.get(requested).map(|(base, _)| base.as_str())
    }

    fn default_header(&self, requested: &str, explicit: bool, image: bool) -> Option<&'static str> {
        if explicit {
            return None;
        }
        match self.routes.get(requested)? {
            (_, "strict") if requested.ends_with(":strict") => Some("strict"),
            (_, "turbo") => Some("turbo"),
            (base, "fast")
                if !image
                    && (base == requested
                        || self.cfg.models[base].strict_profile.alias.as_deref()
                            == Some(requested)) =>
            {
                Some("fast")
            }
            _ => None,
        }
    }

    fn record_healthy(&self, pid: u32, now: Instant) {
        if pid == 0 {
            return;
        }
        *self.last_healthy.lock().unwrap_or_else(|e| e.into_inner()) = Some((pid, now));
    }

    fn clear_healthy(&self) {
        *self.prefix.lock().unwrap() = None;
        *self
            .child_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        *self.last_healthy.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    fn is_freshly_healthy(&self, pid: u32, now: Instant) -> bool {
        let guard = self.last_healthy.lock().unwrap_or_else(|e| e.into_inner());
        guard.is_some_and(|(last_pid, at)| {
            last_pid == pid && now.saturating_duration_since(at) < HEALTH_FRESHNESS
        })
    }

    // Scope fingerprints to one loaded child and configured weights, even for identical aliases.
    fn cache_epoch(&self, base: &str, pid: u32) -> u64 {
        use std::hash::BuildHasher;
        self.epoch_key.hash_one((
            base,
            pid,
            &self.cfg.models[base].model,
            &self.cfg.models[base].arguments,
        ))
    }

    fn attach_mesh(&self, status: &mut Value) -> Value {
        let peers = server::routing::local_peers();
        let decoding = self
            .mesh_worker
            .get()
            .is_some_and(|w| w.decoding.load(Ordering::Acquire));
        let peers = json!(peers);
        apply_mesh_status(status, &peers, decoding);
        peers
    }

    fn health_body(&self) -> Value {
        let lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        let status = self.observe_lifecycle(&lifecycle);
        let mut body = json!({
            "status": "ok",
            "models": self.cfg.models.len(),
            "loaded": status.model,
            "state": format!("{:?}", status.state).to_lowercase(),
        });
        if let Some(event) = status.desktop_reclaim {
            body["desktop_reclaim"] = json!(event);
        }
        if status.state == oxe_supervisor::State::Ready {
            if let Some(live) = self
                .child_telemetry
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .filter(|(pid, _)| Some(*pid) == status.pid)
                .and_then(|(_, engine)| engine.throughput.as_ref())
            {
                body["throughput"] = json!(live);
            }
        }
        body
    }

    // Oxa reads per-model capabilities even before the first chat request.
    fn discovery(&self) -> Value {
        let catalog = self.models_body();
        let mut limits = serde_json::Map::new();
        let mut audio = Vec::new();
        let mut images = Vec::new();
        let mut text = Vec::new();
        for row in catalog["data"].as_array().unwrap() {
            let id = row["id"].as_str().unwrap();
            let caps = if let Some(h) = row.get("oxe_hints") {
                audio.push(row);
                h.clone()
            } else if row["kind"] == "image" {
                images.push(id);
                row["capabilities"].clone()
            } else {
                text.push(id);
                json!({"text":true,"prefill_only":true,"cache_warming":true,"snapshot_hint":server::cache::MAX_SNAP,"hint_clear":true})
            };
            let limit = self
                .resolve_base(id)
                .map_or(1, |base| self.cfg.models[base].max_concurrent);
            limits.insert(id.to_owned(),json!({"max_concurrent":limit,"context_window":row["context_window"],"max_output":row["max_output"],"capabilities":caps}));
        }
        // Never block a Tokio worker behind synchronous spawn or sleep.
        let guard = self.lifecycle.try_lock().ok();
        let status = guard.as_ref().map(|l| self.observe_lifecycle(l));
        let resident = status.as_ref().and_then(|s| s.model);
        let engine = status.as_ref().and_then(|status| {
            if status.state != oxe_supervisor::State::Ready {
                return None;
            }
            self.child_telemetry
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .filter(|(pid, _)| Some(*pid) == status.pid)
                .map(|(_, engine)| engine.clone())
        });
        let sleeping = self
            .sleeping
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .filter(|(pid, _, _)| Some(*pid) == status.as_ref().and_then(|s| s.pid));
        let mut hibernated = Vec::new();
        let state = if let Some((_, tokens, rss)) = sleeping {
            hibernated.push(
                json!({"model":resident,"cache_n":tokens,"warm_kv_tokens":tokens,"rss_bytes":rss}),
            );
            "hibernated".into()
        } else {
            status.map_or_else(
                || "loading".into(),
                |s| format!("{:?}", s.state).to_lowercase(),
            )
        };
        let audio_active = self
            .audio_active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let model = resident.or_else(|| text.first().copied());
        let context = model
            .and_then(|id| limits.get(id))
            .map(|r| &r["context_window"]);
        let active = self.active_requests.load(Ordering::Acquire);
        let limit = if active > 0 {
            self.active_limit.load(Ordering::Acquire)
        } else {
            model
                .and_then(|id| self.cfg.models.get(id))
                .map_or(1, |m| m.max_concurrent)
        };
        let epoch = status
            .as_ref()
            .and_then(|s| Some(self.cache_epoch(s.model?, s.pid?)))
            .filter(|_| sleeping.is_none() && active == 0);
        let prefix = self
            .prefix
            .lock()
            .unwrap()
            .clone()
            .filter(|p| p.live(epoch))
            .map(|mut p| {
                p.ttl_ms = p
                    .ttl_ms
                    .saturating_sub(p.observed.elapsed().as_millis() as u64);
                p
            });
        let (total, available) = server::cache::meminfo();
        let engine = engine.unwrap_or_default();
        json!({"mesh_decoding":self.mesh_worker.get().is_some_and(|w|w.decoding.load(Ordering::Acquire)),"mesh_gguf":self.mesh_worker.get().and_then(|w|w.capability()),"prefix":prefix,"cache_epoch":epoch,"state":state,"model":model,"model_alias":model,"n_ctx":context,
            "platform":std::env::consts::OS,"silicon":silicon(),"available_memory_bytes":available,"total_memory_bytes":total,
            "active_model":audio_active.as_deref().or_else(||resident.filter(|_|sleeping.is_none())),"audio_active":audio_active,"hibernated_models":hibernated,
            "active_requests":active,"max_concurrent":limit,"throughput":engine.throughput,"active_backend":engine.active_backend,
            "expert_slots_per_layer":engine.expert_slots_per_layer,"experts_per_layer":engine.experts_per_layer,
            "busy":active>0 || self.gate.active()>0 || server::http::admissions()>0,
            "model_limits":limits,"queued_requests":self.cfg.max_waiters - self.waiters.available_permits(),
            "oxe_hints":{"protocol_version":1,"prefill_only":!text.is_empty(),"cache_warming":!text.is_empty(),"hint_clear":!text.is_empty(),
            "snapshot_keep":if text.is_empty(){0}else{server::cache::MAX_SNAP},
            "text_models":text,"image_models":images,"audio_models":audio}})
    }

    fn codex_models(&self) -> Vec<Value> {
        self.public
            .iter()
            .filter(|r| {
                let m = &self.cfg.models[&r.child];
                m.audio_kind().is_none() && !m.image()
            })
            .enumerate()
            .map(|(priority, r)| {
                let fast = r.mode == "strict"
                    && self
                        .public
                        .iter()
                        .any(|f| f.base == r.base && f.mode == "fast");
                server::responses::codex_model_info(
                    &r.alias,
                    r.mode,
                    u64::from(r.launch.context_window),
                    priority,
                    fast,
                    r.reload_on_switch(),
                )
            })
            .collect()
    }

    fn models_body(&self) -> Value {
        let mut data = Vec::with_capacity(self.routes.len());
        let row = |id: &str, model: &ModelConfig| {
            if let Some(kind) = model.audio_kind() {
                return json!({"id":id,"object":"model","kind":kind,"created":0,"owned_by":"local","oxe_hints":server::realtime::hints(kind=="realtime",model.model==Path::new("s2-q8-fixture-v1"),model.model.is_absolute())});
            }
            if model.image() {
                return json!({"id":id,"object":"model","kind":"image","created":0,"owned_by":"local"});
            }
            json!({
                "id": id,
                "object": "model",
                "created": 0,
                "owned_by": "local",
                "context_window": model.context_window,
                // OpenRouter-style spelling: clients that only know this one (ox, Claude Code)
                // otherwise fall back to a 1M context instead of the configured window.
                "context_length": model.context_window,
                "max_output": model.max_output,
            })
        };
        for r in &self.public {
            let model = &self.cfg.models[&r.child];
            let mut entry = row(&r.alias, model);
            if let Some(format) = &r.fitq_format {
                entry["format"] = json!(format);
                entry["resident_weight_bytes"] = json!(r.fitq_weights);
                entry["residency_mode"] =
                    json!(
                        if model.arguments.iter().any(|a| a == "--streamed-experts") {
                            "streamed-experts"
                        } else {
                            "resident"
                        }
                    );
            }
            if model.image() {
                let edit = self.editable_images.contains(&r.base);
                entry["supports_edit"] = json!(edit);
                entry["capabilities"] = self.image_capabilities[&r.base].clone();
                entry["capabilities"]["magic_prompt_ready"] =
                    json!(edit && image_prompt::ready(self));
            }
            if self.declarative_images.contains(&r.base) {
                entry["max_image_side"] = json!(1024);
            }
            let route = model.route_metadata(&r.base, r.mode);
            entry["base_id"] = json!(route.base_id);
            entry["mode"] = json!(route.mode);
            if route.kind != "audio" {
                entry["kind"] = json!(route.kind);
            }
            if route.kind == "text" {
                let reload = r.reload_on_switch();
                entry["reload_on_switch"] = json!(reload);
                entry["prefill"] = json!(r.launch.prefill);
                entry["placement"] = json!(r.launch.placement);
                entry["kv_mode"] = json!(r.launch.kv_mode);
                use oxe_control::opt_ins;
                if let (Some(mode), Some(tradeoff)) = (
                    opt_ins::mode(route.mode),
                    opt_ins::mode_tradeoff(route.mode),
                ) {
                    entry["description"] = json!(mode.summary);
                    entry["oxe_mode_info"] = json!({
                        "title": mode.title,
                        "summary": mode.summary,
                        "quality": tradeoff.quality,
                        "speed": tradeoff.speed,
                        "switch_behavior": if reload { "reloads_model" } else { "instant" },
                        "when_to_use": tradeoff.when_to_use,
                        "prefill_label": r.launch.prefill.descriptor().title,
                        "kv_label": r.launch.kv_mode.descriptor().title,
                        "placement_label": r.launch.placement.descriptor().title,
                    });
                }
            }
            data.push(entry);
        }
        json!({"object": "list", "data": data})
    }

    fn hibernate(&self, lifecycle: &Lifecycle) -> Option<(u64, u64, MemorySample)> {
        use oxe_supervisor::memory::process_rss_bytes;
        let status = self.observe_lifecycle(lifecycle);
        let pid = status.pid?;
        let endpoint = self.endpoints.get(status.model?)?;
        let before = process_rss_bytes(pid)?;
        let started = Instant::now();
        let mut reply = ureq::Agent::config_builder()
            .proxy(None)
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(10)))
            .build()
            .new_agent()
            .post(format!(
                "http://127.0.0.1:{}/internal/hibernate",
                endpoint.port
            ))
            .header("Authorization", format!("Bearer {}", endpoint.token))
            .send_empty()
            .ok()?;
        let body = reply
            .body_mut()
            .with_config()
            .limit(4096)
            .read_to_string()
            .ok()?;
        let v: Value = serde_json::from_str(&body).ok()?;
        if v["status"] != "hibernated" {
            return None;
        }
        let after = process_rss_bytes(pid)?;
        *self.sleeping.lock().unwrap_or_else(|e| e.into_inner()) =
            Some((pid, v["cache_n"].as_u64()?, after));
        let mut sample = self.probe.child(pid).ok()?;
        sample.available_bytes = sample
            .available_bytes
            .min(oxe_supervisor::memory::image_headroom().ok()?);
        eprintln!("oxe serve: hibernate pid={pid} rss_bytes={before}->{after} cache_n={} elapsed_ms={:.2}",v["cache_n"].as_u64()?,started.elapsed().as_secs_f64()*1000.);
        Some((before, after, sample))
    }

    // Hold this lock through TERM and reap so even an idle tick racing an
    // incoming chat cannot overlap its allocation with the old image child.
    fn evict_image(&self) -> io::Result<Option<String>> {
        let mut idle = self.idle_image.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(image) = idle.take() {
            let model = image.child.status().model.map(str::to_owned);
            image.child.finish_transient()?;
            return Ok(model);
        }
        Ok(None)
    }

    fn pressure_audio(&self) {
        for companion in self.audio_companions.values() {
            companion.pressure();
        }
    }

    // Drive the normal supervisor pressure guard while an image child is parked.
    fn reusable_image(&self, image: &mut ImageChild, required: u64) -> Option<u32> {
        let free = oxe_supervisor::memory::image_headroom().ok()?;
        if image.since.elapsed() >= self.companion_ttl || free < required.max(2 << 30) {
            return None;
        }
        let pid = image.child.status().pid?;
        let sample = self.probe.child(pid).ok()?;
        if sample.available_bytes < required {
            return None;
        }
        let status = image
            .child
            .poll(Instant::now(), Ok(sample), || Ok(true))
            .ok()?;
        (status.state == oxe_supervisor::State::Ready && status.pid == Some(pid)).then_some(pid)
    }

    async fn acquire_image(
        self: &Arc<Self>,
        id: &str,
        job: image_flow::images::Job,
    ) -> Result<Active, ServeError> {
        let lease = self.exclusive().await?;
        let activity = Activity::new(self, 1);
        let host = self.clone();
        let id = id.to_owned();
        tokio::task::spawn_blocking(move || {
            host.pressure_audio();
            let mut model = host.models[&id].clone();
            let (manifest, manifest_bytes) =
                image_flow::images::Manifest::open_with_bytes(&host.cfg.models[&id].model)
                    .map_err(ServeError::Engine)?;
            let (_, mode) = host.routes.get(&job.model).ok_or(ServeError::Unknown)?;
            job.validate(&manifest, mode)
                .map_err(ServeError::InvalidImage)?;
            let needed = job.required(&manifest, mode).map_err(ServeError::Engine)?;
            // The worker validates the exact prompt key before using its
            // smaller working peak. Keep the configured floor on reuse.
            model.required_available_bytes = model.required_available_bytes.max(needed);
            let working = job
                .after_encoder(&manifest, mode)
                .map_err(ServeError::Engine)?;
            let reuse_floor = if working < needed {
                let config = &host.cfg.models[&id];
                admission::required(
                    &config.allocation_budget.to_json(),
                    config.context_window,
                    working,
                )
                .map_err(|e| ServeError::Engine(e.to_string()))?
                .max(working)
            } else {
                model.required_available_bytes
            };
            let previous = host
                .idle_image
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take();
            if let Some(mut image) = previous {
                let same =
                    image.child.status().model == Some(&id) && image.manifest == manifest_bytes;
                if let Some(pid) = host
                    .reusable_image(&mut image, reuse_floor)
                    .filter(|pid| same && host.health(Some(&id), Some(*pid)).unwrap_or(false))
                {
                    let mut active = Active::new(lease, pid, activity);
                    *host.image_active.lock().unwrap_or_else(|e| e.into_inner()) = Some(id);
                    active.image = Some(image);
                    host.jobs.notify(Event::Status);
                    return Ok(active);
                }
                image
                    .child
                    .finish_transient()
                    .map_err(|e| ServeError::Engine(e.to_string()))?;
            }
            let mut resident = host.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
            host.pool.clear();
            host.clear_healthy();
            let mut projected = host
                .probe
                .host()
                .map_err(|e| ServeError::Engine(e.to_string()))?;
            if let Some(pid) = host.observe_lifecycle(&resident).pid {
                projected.available_bytes = projected.available_bytes.saturating_add(
                    oxe_supervisor::memory::process_rss_bytes(pid).unwrap_or_default(),
                );
            }
            if projected.available_bytes < model.required_available_bytes {
                return Err(ServeError::Engine("insufficient memory for image".into()));
            }
            let released = host.hibernate(&resident);
            let mut image = resident
                .transient(
                    &lease,
                    model.required_available_bytes,
                    released,
                    Instant::now(),
                )
                .map_err(|e| ServeError::Engine(e.to_string()))?;
            image
                .load(model, Instant::now(), host.probe.host())
                .map_err(|e| ServeError::Engine(e.to_string()))?;
            let pid = host.wait_ready(&mut image, &id)?;
            let mut active = Active::new(lease, pid, activity);
            *host.image_active.lock().unwrap_or_else(|e| e.into_inner()) = Some(id);
            host.jobs.notify(Event::Status);
            active.image = Some(ImageChild {
                child: image,
                since: Instant::now(),
                manifest: manifest_bytes,
            });
            Ok(active)
        })
        .await
        .map_err(|e| ServeError::Engine(e.to_string()))?
    }

    // Charge only suspended admissions against max_waiters, including the
    // FIFO head. Cancellation drops both the ticket and the pending future.
    async fn bounded<T>(
        &self,
        future: impl std::future::Future<Output = Result<T, ServeError>>,
    ) -> Result<T, ServeError> {
        use futures_util::FutureExt;
        let mut future = std::pin::pin!(future);
        if let Some(result) = future.as_mut().now_or_never() {
            return result;
        }
        // Drop the permit before publishing the new queue depth, including on disconnect.
        struct QueueChange<'a>(&'a Jobs);
        impl Drop for QueueChange<'_> {
            fn drop(&mut self) {
                self.0.notify(Event::Status);
            }
        }
        let changed;
        let _ticket = self.waiters.try_acquire().map_err(|_| ServeError::Busy)?;
        changed = QueueChange(&self.jobs);
        changed.0.notify(Event::Status);
        future.await
    }

    // Join only a ready text child. Never bypass a queued switch or
    // occupy a chat slot. An idle child needs a new group to pin its PID.
    fn try_audio_group(&self, audio: u64) -> Option<Arc<ChatGroup>> {
        if std::env::var("OXE_AUDIO_EXCLUSIVE").as_deref() == Ok("1") {
            return None;
        }
        let total = server::cache::meminfo().0?;
        let headroom = oxe_supervisor::memory::image_headroom().ok()?;
        let sample = self.probe.host().ok()?;
        self.audio_group(|llm| audio_fits(total, headroom, sample, llm, audio))
    }

    fn audio_group(&self, fits: impl FnOnce(u64) -> bool) -> Option<Arc<ChatGroup>> {
        let mut turn = self.turn.try_lock().ok()?;
        let lc = self.lifecycle.try_lock().ok()?;
        let status = lc.status();
        let id = status.model?;
        let pid = status.pid?;
        let cfg = self.cfg.models.get(id)?;
        if status.state != oxe_supervisor::State::Ready
            || cfg.image()
            || cfg.audio_kind().is_some()
            || cfg.max_concurrent < 2
            || self.sleeping.lock().ok()?.is_some()
            || !fits(self.models.get(id)?.required_available_bytes)
        {
            return None;
        }
        if let Some(group) = turn.upgrade() {
            return (group.pid == pid && group.id == id).then_some(group);
        }
        let group = Arc::new(ChatGroup {
            id: id.to_owned(),
            pid,
            _lease: self.gate.try_acquire().ok()?,
            slots: Arc::new(Semaphore::new(cfg.max_concurrent)),
        });
        *turn = Arc::downgrade(&group);
        Some(group)
    }

    async fn exclusive(&self) -> Result<RequestLease, ServeError> {
        self.bounded(async {
            let _turn = self.turn.lock().await;
            self.gate
                .acquire_operation()
                .await
                .map_err(|_| ServeError::Busy)
        })
        .await
    }

    async fn acquire(self: &Arc<Self>, id: &str) -> Result<Active, ServeError> {
        let limit = self
            .cfg
            .models
            .get(id)
            .ok_or(ServeError::Unknown)?
            .max_concurrent;
        if limit == 1 {
            let lease = self.exclusive().await?;
            let activity = Activity::new(self, limit);
            let (lease, pid) = self.ready(id, lease).await?;
            return Ok(Active::new(lease, pid, activity));
        }
        // Keep the FIFO turn through a cold load or switch. Once a writer
        // queues, later readers cannot jump ahead and starve it.
        let (mut turn, admission) = self
            .bounded(async {
                let turn = self.turn.lock().await;
                if let Some(group) = turn.upgrade().filter(|g| g.id == id) {
                    let permit = group
                        .slots
                        .clone()
                        .acquire_owned()
                        .await
                        .expect("open slot pool");
                    return Ok((turn, ChatAdmission::Shared(group, permit)));
                }
                let lease = self
                    .gate
                    .acquire_operation()
                    .await
                    .map_err(|_| ServeError::Busy)?;
                Ok((turn, ChatAdmission::Exclusive(lease)))
            })
            .await?;
        let activity = Activity::new(self, limit);
        let (group, permit) = match admission {
            ChatAdmission::Shared(group, permit) => (group, permit),
            ChatAdmission::Exclusive(lease) => {
                let (lease, pid) = self.ready(id, lease).await?;
                let group = Arc::new(ChatGroup {
                    id: id.to_owned(),
                    pid,
                    _lease: lease,
                    slots: Arc::new(Semaphore::new(limit)),
                });
                let permit = group.slots.clone().try_acquire_owned().expect("first slot");
                *turn = Arc::downgrade(&group);
                (group, permit)
            }
        };
        Ok(Active {
            activity: Some(activity),
            pid: group.pid,
            _slot: Some((permit, group)),
            lease: None,
            image: None,
            cacheable: false,
            clean: false,
        })
    }

    async fn ready(
        self: &Arc<Self>,
        id: &str,
        lease: RequestLease,
    ) -> Result<(RequestLease, u32), ServeError> {
        let image_pending = self.idle_image.try_lock().map_or(true, |v| v.is_some());
        if image_pending {
            let host = self.clone();
            let id = id.to_owned();
            return tokio::task::spawn_blocking(move || {
                host.evict_image()
                    .map_err(|e| ServeError::Engine(e.to_string()))?;
                host.install(&id, lease)
            })
            .await
            .map_err(|e| ServeError::Engine(e.to_string()))?;
        }
        // Hot path: when the requested base model is already resident and was confirmed healthy
        // within HEALTH_FRESHNESS (1000 ms), skip spawn_blocking, /proc reads, and GET /health.
        {
            let lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
            let status = self.observe_lifecycle(&lifecycle);
            if status.state == oxe_supervisor::State::Ready && status.model == Some(id) {
                if let Some(pid) = status.pid {
                    if self.is_freshly_healthy(pid, Instant::now()) {
                        return Ok((lease, pid));
                    }
                }
            }
        }
        let host = self.clone();
        let id = id.to_string();
        tokio::task::spawn_blocking(move || host.install(&id, lease))
            .await
            .map_err(|error| ServeError::Engine(format!("supervisor task: {error}")))?
    }

    fn install(
        self: &Arc<Self>,
        id: &str,
        lease: RequestLease,
    ) -> Result<(RequestLease, u32), ServeError> {
        let model = self.models.get(id).cloned().ok_or(ServeError::Unknown)?;
        let mut lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        let already_ready = {
            let status = self.observe_lifecycle(&lifecycle);
            status.state == oxe_supervisor::State::Ready && status.model == Some(id)
        };
        let host_sample = if already_ready {
            // `load_reserved` returns Ok(()) without inspecting the memory sample when already
            // Ready on the same model; skip the redundant host /proc read.
            Err(io::Error::other("resident model re-check"))
        } else {
            self.pressure_audio();
            self.pool.clear();
            self.clear_healthy();
            self.probe.host()
        };
        lifecycle
            .load_reserved(lease, model, Instant::now(), host_sample)
            .map_err(|error| ServeError::Engine(error.to_string()))?;
        let pid = self.wait_ready(&mut lifecycle, id)?;
        self.record_healthy(pid, Instant::now());
        let lease = lifecycle
            .take_ready_request()
            .ok_or_else(|| ServeError::Engine("engine ready without its load lease".into()))?;
        drop(lifecycle);
        self.jobs.notify(Event::Status);
        self.start_ticker();
        Ok((lease, pid))
    }

    fn wait_ready(&self, lifecycle: &mut Lifecycle, id: &str) -> Result<u32, ServeError> {
        let pid = loop {
            let status = self.observe_lifecycle(lifecycle);
            let pid = status.pid;
            let current = status.model.map(str::to_owned);
            let healthy = || self.health(current.as_deref(), pid);
            let sample = match pid {
                Some(pid) => self.probe.child(pid),
                None => self.probe.host(),
            };
            // A transient memory or health read is not an engine death: keep polling and let
            // Stopped/Failed below decide. The poll still records the latest state.
            let _ = lifecycle.poll_with_reap(Instant::now(), sample, healthy, |_| {
                #[cfg(target_os = "linux")]
                {
                    use server::oxe_engine::{read_proc_cma_meminfo, CMA_LOW_THRESHOLD_KB};
                    let npu = |name: &str| {
                        self.cfg
                            .models
                            .get(name)
                            .is_some_and(|m| oxe_control::advertise::npu_active(&m.arguments))
                    };
                    if current.as_deref().is_some_and(npu) && npu(id) {
                        let end = Instant::now() + Duration::from_millis(500);
                        while read_proc_cma_meminfo()
                            .is_some_and(|m| m.total_kb > 0 && m.free_kb < CMA_LOW_THRESHOLD_KB)
                        {
                            let left = end.saturating_duration_since(Instant::now());
                            if left.is_zero() {
                                break;
                            }
                            std::thread::sleep(left.min(Duration::from_millis(20)));
                        }
                    }
                }
                self.probe.host()
            });
            let status = self.observe_lifecycle(lifecycle);
            if status.state == oxe_supervisor::State::Ready && status.model == Some(id) {
                break status.pid.unwrap_or(0);
            }
            if matches!(
                status.state,
                oxe_supervisor::State::Stopped | oxe_supervisor::State::Failed
            ) {
                self.pool.clear();
                self.clear_healthy();
                return Err(ServeError::Engine(describe(&status)));
            }
            std::thread::sleep(
                lifecycle.startup_poll_delay(Instant::now(), Duration::from_millis(20)),
            );
        };
        Ok(pid)
    }

    fn start_ticker(self: &Arc<Self>) {
        if self.ticker.swap(true, Ordering::SeqCst) {
            return;
        }
        let weak = Arc::downgrade(self);
        tokio::spawn(async move {
            let mut idle_tick = tokio::time::Instant::now() + IDLE_TICK_INTERVAL;
            let mut live_ticks = tokio::time::interval(THROUGHPUT_TICK_INTERVAL);
            live_ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    _ = live_ticks.tick() => {
                        if weak.strong_count() == 0 {
                            break;
                        }
                        Self::poll_child_throughput(&weak, false).await;
                    }
                    _ = tokio::time::sleep_until(idle_tick) => {
                        idle_tick = tokio::time::Instant::now() + IDLE_TICK_INTERVAL;
                        let Some(host) = weak.upgrade() else { break };
                        // Skip the idle procfs and health probes during inference.
                        if host.active_requests.load(Ordering::Acquire) > 0 {
                            continue;
                        }
                        let tick_host = host.clone();
                        match tokio::task::spawn_blocking(move || tick_host.tick()).await {
                            Ok(TickOutcome::Stop) => break,
                            Ok(TickOutcome::Ready) => {
                                idle_tick = tokio::time::Instant::now() + IDLE_TICK_INTERVAL;
                            }
                            Ok(TickOutcome::Transitioning) => {
                                idle_tick = tokio::time::Instant::now() + TRANSITION_TICK_INTERVAL;
                            }
                            Err(_) => {
                                host.ticker.store(false, Ordering::SeqCst);
                                break;
                            }
                        }
                    }
                }
            }
        });
    }

    async fn sample_child(&self, path: &str) -> Option<Bytes> {
        let (pid, endpoint) = self.throughput_endpoint()?;
        let body = tokio::time::timeout(
            Duration::from_millis(300),
            Self::child_get(&endpoint, path, 128 << 10, None),
        )
        .await
        .ok()??;
        (self.throughput_endpoint()?.0 == pid).then_some(body)
    }
    async fn refresh_child_throughput(&self) -> bool {
        tokio::time::timeout(Duration::from_millis(300), async {
            let _probe = self.throughput_probe.lock().await;
            let (pid, endpoint) = self.throughput_endpoint()?;
            let throughput = Self::read_child_throughput(&endpoint).await?;
            self.publish_child_throughput(pid, throughput)
        })
        .await
        .ok()
        .flatten()
        .unwrap_or(false)
    }

    async fn poll_child_throughput(weak: &Weak<Self>, on_completion: bool) -> bool {
        tokio::time::timeout(Duration::from_millis(300), async {
            let probe = weak.upgrade()?.throughput_probe.clone();
            // Serialize samples without pinning the supervisor while a catalog reload can run.
            let _probe = probe.lock().await;
            let (pid, endpoint) = {
                let host = weak.upgrade()?;
                let active = host.active_requests.load(Ordering::Acquire) > 0;
                let watched = host.jobs.subscriber_count() > 0;
                if !(active && watched || on_completion && !active) {
                    return None;
                }
                host.throughput_endpoint()?
            };
            let throughput = Self::read_child_throughput(&endpoint).await?;
            weak.upgrade()?.publish_child_throughput(pid, throughput)
        })
        .await
        .ok()
        .flatten()
        .unwrap_or(false)
    }

    fn throughput_endpoint(&self) -> Option<(u32, Endpoint)> {
        let lifecycle = self.lifecycle.try_lock().ok()?;
        let status = lifecycle.status();
        if status.state != oxe_supervisor::State::Ready {
            return None;
        }
        Some((status.pid?, self.endpoints.get(status.model?)?.clone()))
    }

    async fn read_child_throughput(endpoint: &Endpoint) -> Option<Option<ThroughputTelemetry>> {
        let body = Self::child_get(endpoint, "/health", HEALTH_BODY_LIMIT, None).await?;
        #[derive(serde::Deserialize)]
        struct Sample {
            throughput: Option<ThroughputTelemetry>,
        }
        Some(serde_json::from_slice::<Sample>(&body).ok()?.throughput)
    }

    async fn child_get(
        endpoint: &Endpoint,
        path: &str,
        limit: usize,
        after: Option<(u64, u64)>,
    ) -> Option<Bytes> {
        Self::child_request(endpoint, path, limit, after, None).await
    }
    async fn child_request(
        endpoint: &Endpoint,
        path: &str,
        limit: usize,
        after: Option<(u64, u64)>,
        payload: Option<Vec<u8>>,
    ) -> Option<Bytes> {
        let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, endpoint.port));
        let socket = tokio::net::TcpStream::connect(addr).await.ok()?;
        let _ = socket.set_nodelay(true);
        let (mut sender, connection) = hyper::client::conn::http1::handshake(TokioIo::new(socket))
            .await
            .ok()?;
        let mut builder = Request::builder().uri(path);
        if payload.is_some() {
            builder = builder
                .method(Method::POST)
                .header("Content-Type", "application/json");
        }
        if let Some((instance, seq)) = after {
            if instance != 0 {
                builder = builder.header("X-Oxe-Instance", instance);
            }
            builder = builder.header("X-Oxe-After", seq);
        }
        let request = builder
            .header("Host", addr.to_string())
            .header("Authorization", format!("Bearer {}", endpoint.token))
            .header("Connection", "close")
            .body(Full::new(Bytes::from(payload.unwrap_or_default())))
            .ok()?;
        let response = async {
            let response = sender.send_request(request).await.ok()?;
            if !response.status().is_success() {
                return None;
            }
            Limited::new(response.into_body(), limit)
                .collect()
                .await
                .ok()
                .map(|body| body.to_bytes())
        };
        tokio::pin!(connection, response);
        let body = tokio::select! {
            biased;
            body = &mut response => body?,
            _ = &mut connection => response.await?,
        };
        Some(body)
    }
    fn publish_child_throughput(
        &self,
        pid: u32,
        throughput: Option<ThroughputTelemetry>,
    ) -> Option<bool> {
        let changed = {
            let lifecycle = self.lifecycle.try_lock().ok()?;
            let status = lifecycle.status();
            if status.state != oxe_supervisor::State::Ready || status.pid != Some(pid) {
                return None;
            }
            let mut cache = self
                .child_telemetry
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some((_, engine)) = cache.as_mut().filter(|(child, _)| *child == pid) {
                let changed = engine.throughput != throughput;
                engine.throughput = throughput;
                changed
            } else if throughput.is_some() {
                *cache = Some((
                    pid,
                    oxe_control::status::EngineTelemetry {
                        throughput,
                        ..Default::default()
                    },
                ));
                true
            } else {
                false
            }
        };
        if changed {
            self.jobs.notify(Event::Status);
        }
        Some(changed)
    }

    /// One memory/health poll while a child exists. Runs on `spawn_blocking`, never on a Tokio
    /// worker thread. Clears `ticker` under the lifecycle lock before returning `Stop`.
    fn tick(&self) -> TickOutcome {
        if self.active_requests.load(Ordering::Acquire) > 0 {
            return TickOutcome::Ready;
        }
        let mut audio_resident = self
            .audio_companions
            .values()
            .any(|companion| companion.resident());
        if audio_resident && oxe_supervisor::memory::image_headroom().unwrap_or(0) < 2 << 30 {
            self.pressure_audio();
            audio_resident = false;
        }
        let mut idle = self.idle_image.lock().unwrap_or_else(|e| e.into_inner());
        let image_evicted = idle
            .as_mut()
            .is_some_and(|image| self.reusable_image(image, 0).is_none());
        if image_evicted {
            if let Err(e) = idle.take().unwrap().child.finish_transient() {
                eprintln!("oxe serve: idle image shutdown: {e}");
            }
        }
        let mut lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        let status = self.observe_lifecycle(&lifecycle);
        if status.state == oxe_supervisor::State::Ready && self.gate.active() > 0 {
            return TickOutcome::Ready;
        }
        if status.pid.is_none()
            && matches!(
                status.state,
                oxe_supervisor::State::Stopped | oxe_supervisor::State::Failed
            )
        {
            self.pool.clear();
            self.clear_healthy();
            if idle.is_some() || audio_resident {
                return TickOutcome::Ready;
            }
            self.ticker.store(false, Ordering::SeqCst);
            drop(lifecycle);
            drop(idle);
            self.jobs.notify(Event::Status);
            return TickOutcome::Stop;
        }
        let before = status.state;
        let backend = self
            .child_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let current = status.model.map(str::to_owned);
        let pid = status.pid;
        let mut probed_ok = false;
        let healthy = || {
            let res = self.health(current.as_deref(), pid);
            if matches!(res, Ok(true)) {
                probed_ok = true;
            }
            res
        };
        let sample = match pid {
            Some(pid) => self.probe.child(pid),
            None => self.probe.host(),
        };
        let now = Instant::now();
        let _ = lifecycle.poll(now, sample, healthy);
        let after = self.observe_lifecycle(&lifecycle);
        let changed = before != after.state
            || backend
                != *self
                    .child_telemetry
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
        let outcome = if after.state == oxe_supervisor::State::Ready {
            if probed_ok {
                if let Some(pid) = after.pid {
                    self.record_healthy(pid, now);
                }
            }
            TickOutcome::Ready
        } else if after.pid.is_none()
            && matches!(
                after.state,
                oxe_supervisor::State::Stopped | oxe_supervisor::State::Failed
            )
        {
            self.pool.clear();
            self.clear_healthy();
            if idle.is_some() || audio_resident {
                return TickOutcome::Ready;
            }
            self.ticker.store(false, Ordering::SeqCst);
            TickOutcome::Stop
        } else {
            self.pool.clear();
            self.clear_healthy();
            TickOutcome::Transitioning
        };
        drop(lifecycle);
        drop(idle);
        if changed || image_evicted || matches!(outcome, TickOutcome::Stop) {
            self.jobs.notify(Event::Status);
        }
        outcome
    }

    fn health(&self, id: Option<&str>, pid: Option<u32>) -> io::Result<bool> {
        // A failed probe cannot confirm the previously reported backend.
        *self
            .child_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        let Some(id) = id else {
            return Ok(false);
        };
        let Some(endpoint) = self.endpoints.get(id) else {
            return Ok(false);
        };
        let mut response = self
            .agent
            .get(format!("http://127.0.0.1:{}/health", endpoint.port))
            .header("Authorization", format!("Bearer {}", endpoint.token))
            .call()
            .map_err(|_| io::Error::other("local health probe failed"))?;
        let text = response
            .body_mut()
            .with_config()
            .limit(HEALTH_BODY_LIMIT as u64)
            .read_to_string()
            .map_err(|_| io::Error::other("invalid local health reply"))?;
        let reply = serde_json::from_str::<Value>(&text).unwrap_or_default();
        let ok = reply["status"] == "ok";
        let sample = pid.filter(|_| ok).map(|pid| {
            let info = child_engine_telemetry(reply);
            #[cfg(target_os = "linux")]
            let info = {
                let mut info = info;
                // Missing VmSwap is unknown, never a measured zero.
                info.process_swap_bytes = std::fs::read_to_string(format!("/proc/{pid}/status"))
                    .ok()
                    .and_then(|s| {
                        s.lines().find_map(|line| {
                            line.strip_prefix("VmSwap:")?
                                .trim()
                                .strip_suffix(" kB")?
                                .trim()
                                .parse::<u64>()
                                .ok()?
                                .checked_mul(1024)
                        })
                    });
                info
            };
            (pid, info)
        });
        *self
            .child_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = sample;
        Ok(ok)
    }

    /// SIGTERM/SIGINT teardown: stop admitting engine work, then drive the supervisor's normal
    /// stop path (TERM, grace, KILL, wait) to completion. The deadline bounds a child that
    /// refuses to die, so the parent-death signal is the last resort, never the first.
    fn shutdown(&self) -> io::Result<()> {
        self.closing.store(true, Ordering::Release);
        self.pressure_audio();
        self.evict_image()?;
        self.pool.clear();
        self.clear_healthy();
        let mut lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        lifecycle.shutdown(Instant::now())?;
        self.wait_stopped(&mut lifecycle)
    }

    fn unload_idle(&self) -> io::Result<(Option<String>, Value)> {
        let audio = self
            .audio_companions
            .iter()
            .find(|(_, companion)| companion.resident())
            .map(|(id, _)| id.clone());
        self.pressure_audio();
        let image = self.evict_image()?;
        let mut lifecycle = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        let status = lifecycle.status();
        let model = status
            .model
            .filter(|_| status.pid.is_some())
            .map(str::to_owned);
        self.pool.clear();
        self.clear_healthy();
        self.sleeping
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        self.child_telemetry
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        self.prefix.lock().unwrap_or_else(|e| e.into_inner()).take();
        // Unlike shutdown, unload leaves the lifecycle queue open for the next load.
        lifecycle.unload(Instant::now())?;
        self.wait_stopped(&mut lifecycle)?;
        let status = self.refresh_status(&lifecycle, Some(Self::empty_status()));
        Ok((model.or(image).or(audio), status))
    }

    fn wait_stopped(&self, lifecycle: &mut Lifecycle) -> io::Result<()> {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let status = self.observe_lifecycle(lifecycle);
            if status.pid.is_none()
                && matches!(
                    status.state,
                    oxe_supervisor::State::Stopped | oxe_supervisor::State::Failed
                )
            {
                return Ok(());
            }
            if Instant::now() >= deadline {
                return Err(io::Error::other(
                    "the engine child did not stop before the shutdown deadline",
                ));
            }
            let current = status.model.map(str::to_owned);
            let pid = status.pid;
            let healthy = || self.health(current.as_deref(), pid);
            let sample = match pid {
                Some(pid) => self.probe.child(pid),
                None => self.probe.host(),
            };
            let _ = lifecycle.poll(Instant::now(), sample, healthy);
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

fn describe(status: &oxe_supervisor::lifecycle::Status<'_>) -> String {
    let summary = match status.stop_reason {
        Some(reason) => format!("engine stopped ({reason:?})"),
        None => format!("engine ended in state {:?}", status.state),
    };
    match status.diagnostic {
        Some(detail) => format!("{summary}: {detail}"),
        None => summary,
    }
}

fn required_memory(
    model: &ModelConfig,
    weights: u64,
    qwen4: bool,
    env: &BTreeMap<String, String>,
    w4a8_enabled: bool,
    bank_bytes: u64,
) -> Result<u64, String> {
    let mut budget = model.allocation_budget;
    if w4a8_enabled {
        budget.scratch_bytes = budget
            .scratch_bytes
            .checked_add(bank_bytes)
            .ok_or("W4A8 bank budget overflow")?;
    }
    if qwen4 {
        budget.scratch_bytes = budget
            .scratch_bytes
            .checked_add(gguf::qwen4::draft_budget(
                env.contains_key("OXE_QWEN4_VTCM_DRAFTER"),
                env.get("OXE_QWEN4_ONLINE_DISTILL").map(String::as_str),
            ))
            .ok_or("Qwen4 drafter budget overflow")?;
    }
    let context = model.context_window;
    let mode = gguf::qwen4::parse_nvme_kv_mode(env.get("OXE_QWEN4_NVME_KV").map(String::as_str));
    if qwen4 && mode.active(context as usize) {
        let cache = gguf::qwen4::nvme_cache_bytes(
            env.get("OXE_QWEN4_NVME_KV_CACHE_MB").map(String::as_str),
        ) as u64;
        let capacity = u64::from(context).div_ceil(256) * 256;
        // One pooled F16 key per four positions in each of ten layers.
        // Keep a 64 MiB allowance for page tables, DMA and indexer tails.
        let resident = cache
            .checked_add(64 << 20)
            .and_then(|n| n.checked_add(capacity * 640))
            .ok_or("paged KV budget overflow")?;
        // The pager allocates the full Clock arena even when it exceeds unpaged KV.
        budget.kv_bytes_per_position = 0;
        budget.scratch_bytes = budget
            .scratch_bytes
            .checked_add(resident)
            .ok_or("paged scratch overflow")?;
    }
    if !model.image() && !model.arguments.iter().any(|a| a == "--session-ram-bytes") {
        budget.scratch_bytes = budget
            .scratch_bytes
            .checked_add(server::cache::default_session_ram_bytes(
                server::cache::meminfo().0,
            ))
            .ok_or("session budget overflow")?;
    }
    admission::required(&budget.to_json(), context, weights).map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
fn prepare_model(
    id: &str,
    model: &ModelConfig,
    image_bytes: Option<u64>,
    route: &profiles::Route,
    binary: &Path,
    environment: &BTreeMap<String, String>,
    run_dir: &Path,
    startup_timeout_seconds: u64,
) -> Result<(Model, Endpoint, ChildAuth), String> {
    if model.arguments.iter().any(|word| {
        matches!(
            word.split('=').next().unwrap_or(""),
            "--api-key" | "--api-key-file"
        )
    }) || environment.keys().any(|key| key.starts_with("OXE_API_KEY"))
    {
        return Err(format!(
            "models.{id}: never put engine credentials in the config; oxe serve creates a private child key"
        ));
    }
    let weights = std::fs::metadata(&model.model)
        .map_err(|e| format!("models.{id}: {}: {e}", model.model.display()))?;
    if !weights.is_file() && !weights.is_dir() {
        return Err(format!(
            "models.{id}: {} is not a file",
            model.model.display()
        ));
    }
    let engine = model
        .arguments
        .windows(2)
        .rfind(|pair| pair[0] == "--engine")
        .map_or("oxe", |pair| pair[1].as_str());
    // Match oxe-server's automatic native dispatch as well as explicit
    // catalogs. A shard's file size alone can omit most of the backbone.
    let qwen4 = route.fitq_weights.is_none()
        && (engine == "qwen4"
            || (engine == "oxe"
                && weights.is_file()
                && gguf::Gguf::open(&model.model).is_ok_and(|g| gguf::qwen4::is_35b(&g.header))));
    let nemo = image_bytes.is_none()
        && (engine == "nemochonk"
            || (engine == "oxe"
                && (nemoexp::is_directory(&model.model)
                    || (weights.is_file()
                        && gguf::Gguf::open(&model.model)
                            .is_ok_and(|g| g.header.architecture() == Some("nemochonk"))))));
    let mut child_env = environment.clone();
    use oxe_control::advertise::KvMode;
    if qwen4 {
        match route.launch.kv_mode {
            KvMode::NvmePaged => {
                child_env.insert("OXE_QWEN4_NVME_KV".into(), "on".into());
            }
            KvMode::Q4 | KvMode::Q8 => {
                child_env.insert("OXE_QWEN4_NVME_KV".into(), "off".into());
            }
            KvMode::Default => (),
        }
    } else {
        child_env.remove("OXE_QWEN4_NVME_KV");
    }
    if nemo {
        if let Some(q) = model
            .arguments
            .windows(2)
            .rfind(|p| p[0] == "--oxe-kv-quant")
            .map(|p| p[1].as_str())
        {
            child_env.insert(
                "OXE_NEMO_KV_FP8".into(),
                if q == "q8_0" { "1" } else { "0" }.into(),
            );
            child_env.insert(
                "OXE_KV_TQ4".into(),
                if q == "q4_0" { "on" } else { "off" }.into(),
            );
        }
    }
    let environment = &child_env;
    let resident_bytes = if let Some(bytes) = route.fitq_weights.or(image_bytes) {
        bytes
    } else if nemo {
        nemoexp::inspect_with_env(&model.model, environment)?
    } else if qwen4 {
        gguf::qwen4::Weights::open(&model.model)
            .map_err(|e| format!("models.{id}: {e}"))?
            .admission_resident_bytes()
    } else if weights.is_dir() {
        let weights = model::mlx::Model::open(&model.model)?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let upload = if weights.metal_eligible()
            && kernels_sys::metal::enabled(
                environment
                    .get("OXE_METAL")
                    .map(std::ffi::OsString::from)
                    .or_else(|| std::env::var_os("OXE_METAL"))
                    .as_deref(),
            ) {
            // The shared upload overlaps the file-backed mapping at startup.
            weights.bytes()
        } else {
            0
        };
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        let upload = 0;
        weights
            .bytes()
            .checked_add(upload)
            .ok_or("MLX weight budget overflow")?
    } else {
        weights.len()
    };
    let required = required_memory(
        model,
        resident_bytes,
        qwen4,
        environment,
        route.launch.prefill.w4a8(),
        route.bank_bytes,
    )
    .map_err(|error| format!("models.{id}: {error}"))?;
    let mut arguments: Vec<OsString> = model.arguments.iter().map(OsString::from).collect();
    admission::bind_context(&mut arguments, model.context_window)
        .map_err(|error| format!("models.{id}: {error}"))?;
    let port = free_port().map_err(|e| format!("models.{id}: {e}"))?;
    let auth = ChildAuth::create(run_dir)
        .map_err(|e| format!("models.{id}: child authentication: {e}"))?;
    if !arguments.iter().any(|word| {
        word == "--default-max-tokens"
            || word.to_string_lossy().starts_with("--default-max-tokens=")
    }) {
        arguments.extend([
            "--default-max-tokens".into(),
            model.max_output.to_string().into(),
        ]);
    }
    arguments.extend([
        "--model".into(),
        model.model.clone().into_os_string(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string().into(),
        "--alias".into(),
        model.strict_profile.alias.as_deref().unwrap_or(id).into(),
    ]);
    if !model.image() && model.audio_kind().is_none() && !arguments.iter().any(|a| a == "--slots") {
        arguments.push("--slots".into());
    }
    if let Some(fa) = model.resolved_fast_alias(id) {
        if !arguments.iter().any(|word| {
            word == "--fast-alias" || word.to_string_lossy().starts_with("--fast-alias=")
        }) {
            arguments.extend(["--fast-alias".into(), fa.into()]);
        }
    } else if !model.image()
        && !arguments.iter().any(|word| {
            word == "--fast-alias"
                || word.to_string_lossy().starts_with("--fast-alias=")
                || word == "--no-fast-alias"
        })
    {
        arguments.push("--no-fast-alias".into());
    }
    if model.image() && !model.fast_mode {
        arguments.push("--image-strict-default".into());
    }
    if let Some(alias) = model.resolved_turbo_alias(id) {
        if !arguments.iter().any(|word| {
            word == "--turbo-alias" || word.to_string_lossy().starts_with("--turbo-alias=")
        }) {
            arguments.extend(["--turbo-alias".into(), alias.into()]);
        }
    } else if model.image() {
        arguments.push("--no-image-turbo".into());
    }
    if !model.image()
        && model.audio_kind().is_none()
        && !arguments.iter().any(|arg| arg == "--slots")
    {
        arguments.push("--slots".into());
    }
    let mut child_environment: BTreeMap<OsString, OsString> = environment
        .iter()
        .map(|(key, value)| (OsString::from(key), OsString::from(value)))
        .collect();
    #[cfg(target_os = "macos")]
    {
        for key in [
            "OMP_NUM_THREADS",
            "OMP_WAIT_POLICY",
            "KMP_BLOCKTIME",
            "OXE_METAL",
        ] {
            if let Some(value) = std::env::var_os(key) {
                child_environment.entry(key.into()).or_insert(value);
            }
        }
        child_environment.extend(server::defaults::darwin_omp_defaults(
            &child_environment,
            sched::performance_cpus(),
        ));
    }
    inject_npu_env_if_needed(
        model.image(),
        &model.arguments,
        &mut child_environment,
        model::dflash::probe_npu_device,
    );
    child_environment.insert("OXE_API_KEY_FILE".into(), auth.path().into_os_string());
    let config = LaunchConfig {
        executable: binary.to_path_buf(),
        arguments,
        environment: child_environment,
        startup_timeout: Duration::from_secs(startup_timeout_seconds.max(1)),
        health_interval: Duration::from_millis(250),
        unhealthy_limit: 2,
        term_grace: Duration::from_secs(
            if model.image() || oxe_control::advertise::npu_active(&model.arguments) {
                8
            } else {
                3
            },
        ),
        restart_backoff: Duration::from_secs(1),
        max_restarts: 0,
    };
    Ok((
        Model {
            name: id.to_string(),
            required_available_bytes: required,
            config,
        },
        Endpoint {
            decision_cursor: Default::default(),
            nemo,
            port,
            token: auth.token().to_string(),
        },
        auth,
    ))
}

fn free_port() -> io::Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.local_addr().map(|address| address.port())
}

fn run_dir() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .map(|dir| dir.join("oxe"))
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/oxe/run")))
        .unwrap_or_else(|| std::env::temp_dir().join("oxe"))
}

fn json_response(status: StatusCode, value: Value) -> Response<ServeBody> {
    let body = serde_json::to_vec(&value).unwrap_or_else(|_| b"{}".to_vec());
    Response::builder()
        .status(status)
        .header("Content-Type", "application/json")
        .body(Full::new(Bytes::from(body)).map_err(|e| match e {}).boxed())
        .unwrap_or_else(|_| error_body(StatusCode::INTERNAL_SERVER_ERROR, "invalid response"))
}

fn request_error(
    messages: bool,
    status: StatusCode,
    message: String,
    kind: &str,
    code: &str,
) -> Response<ServeBody> {
    if messages {
        json_response(status, server::anthropic::error(status.as_u16(), &message))
    } else {
        openai_error(status, message, kind, code)
    }
}

fn openai_error(
    status: StatusCode,
    message: String,
    kind: &str,
    code: &str,
) -> Response<ServeBody> {
    json_response(
        status,
        json!({"error": {"message": message, "type": kind, "param": Value::Null, "code": code}}),
    )
}

fn error_response(messages: bool, error: ServeError) -> Response<ServeBody> {
    match error {
        ServeError::TooLarge => request_error(
            messages,
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("the request body exceeds {MAX_REQUEST_BYTES} bytes"),
            "invalid_request_error",
            "payload_too_large",
        ),
        ServeError::Busy => busy_response(messages),
        ServeError::InvalidImage(message) => request_error(
            messages,
            StatusCode::BAD_REQUEST,
            message,
            "invalid_request_error",
            "invalid_image_request",
        ),
        ServeError::Unknown => request_error(
            messages,
            StatusCode::NOT_FOUND,
            "unknown model".into(),
            "invalid_request_error",
            "model_not_found",
        ),
        ServeError::Engine(message) => request_error(
            messages,
            StatusCode::BAD_GATEWAY,
            message,
            "server_error",
            "engine_unavailable",
        ),
    }
}

fn busy_response(messages: bool) -> Response<ServeBody> {
    let mut response = request_error(
        messages,
        StatusCode::SERVICE_UNAVAILABLE,
        "the local model queue is full; retry shortly".into(),
        "unavailable_error",
        "queue_full",
    );
    response
        .headers_mut()
        .insert("Retry-After", "1".parse().expect("static header"));
    response
}

fn error_body(status: StatusCode, message: &str) -> Response<ServeBody> {
    Response::builder()
        .status(status)
        .header("Content-Type", "text/plain")
        .body(
            Full::new(Bytes::from(message.to_string()))
                .map_err(|e| match e {})
                .boxed(),
        )
        .expect("static response")
}

fn value<'a>(args: &'a [String], i: usize, flag: &str) -> &'a str {
    args.get(i)
        .map(String::as_str)
        .unwrap_or_else(|| fail(&format!("missing value for {flag}")))
}

fn fail(message: &str) -> ! {
    eprintln!("oxe serve: {message}");
    std::process::exit(2)
}

/// Auto-inject Hexagon CDSP runtime environment variables (`OXN_ATTENDED`, `FASTRPC_LIB`,
/// `DSP_LIBRARY_PATH`) for child processes configured with `--oxe-npu-prefill auto|device*`,
/// strictly respecting any user override already present in `child_env`.
fn inject_npu_env_if_needed(
    image: bool,
    arguments: &[String],
    child_env: &mut BTreeMap<OsString, OsString>,
    probe: impl FnOnce() -> Option<model::dflash::NpuDeviceInfo>,
) {
    let npu_mode = arguments
        .windows(2)
        .rfind(|pair| pair[0] == "--oxe-npu-prefill")
        .map(|pair| pair[1].trim().to_ascii_lowercase());
    let wants_device = matches!(
        npu_mode.as_deref(),
        Some("auto") | Some("device") | Some("device:w8") | Some("device:fp16")
    );
    if !image && !wants_device {
        return;
    }
    if let Some(info) = probe() {
        child_env
            .entry(OsString::from("OXN_ATTENDED"))
            .or_insert_with(|| OsString::from("1"));
        child_env
            .entry(OsString::from("FASTRPC_LIB"))
            .or_insert_with(|| info.fastrpc_lib.into_os_string());
        child_env
            .entry(OsString::from("DSP_LIBRARY_PATH"))
            .or_insert_with(|| OsString::from(info.dsp_library_path));
    }
}

// Cache the hardware description across status polls. Never publish the hostname.
fn silicon() -> &'static str {
    static CHIP: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    CHIP.get_or_init(|| {
        #[cfg(target_os = "macos")]
        let name = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok());
        #[cfg(not(target_os = "macos"))]
        let name = std::fs::read_to_string("/proc/device-tree/compatible")
            .ok()
            .and_then(|s| s.split_terminator('\0').next_back().map(str::to_owned));
        name.map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| std::env::consts::ARCH.into())
    })
}

#[cfg(test)]
mod tests {
    use super::{audio_fits, ignored_names, inject_npu_env_if_needed};
    use model::dflash::NpuDeviceInfo;
    use std::collections::BTreeMap;
    use std::ffi::OsString;
    use std::path::PathBuf;

    #[test]
    fn cli_image_output_format_supports_jpg_and_protects_masks() {
        use super::image_output_format;
        for file in ["draft.jpg", "draft.jpeg", "draft.JPG"] {
            assert_eq!(image_output_format(file, None, false), Ok("jpeg"));
            assert!(image_output_format(file, None, true).is_err());
            assert!(image_output_format(file, Some("png"), false).is_err());
        }
        assert!(image_output_format("draft.png", Some("jpeg"), false).is_err());
        assert_eq!(image_output_format("edit.png", None, true), Ok("png"));
    }

    #[tokio::test]
    async fn failed_child_poll_preserves_previous_cursor() {
        use super::*;
        let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let endpoint = Endpoint {
            port: listener.local_addr().unwrap().port(),
            token: String::new(),
            nemo: false,
            decision_cursor: Default::default(),
        };
        let mut cursor = endpoint.decision_cursor.lock().await;
        *cursor = DecisionCursor {
            pid: 2,
            instance: 7,
            seq: 11,
            collected_at: None,
        };
        drop(cursor);
        let log = server::decision::DecisionLog::default();
        let reject = async {
            drop(listener.accept().await.unwrap());
        };
        tokio::join!(endpoint.collect_decisions(3, Instant::now(), &log), reject);
        let cursor = endpoint.decision_cursor.lock().await;
        assert_eq!((cursor.pid, cursor.instance, cursor.seq), (2, 7, 11));
        assert!(cursor.collected_at.is_none());
    }

    #[tokio::test]
    async fn drop_after_final_chunk_collects_and_parks_image() {
        use super::*;
        use oxe_supervisor::lifecycle::Policy;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let host = Arc::new(Host::new(long_context_config()).unwrap());
        let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
            .await
            .unwrap();
        let port = listener.local_addr().unwrap().port();
        let socket = connect_upstream(port).await.unwrap();
        let _peer = listener.accept().await.unwrap();
        let endpoint = Endpoint {
            port,
            token: String::new(),
            nemo: false,
            decision_cursor: Default::default(),
        };
        let log = Arc::new(server::decision::DecisionLog::default());
        let active = Active {
            activity: Some(Activity::new(&host, 1)),
            _slot: None,
            lease: None,
            image: Some(ImageChild {
                child: Lifecycle::new(1, Policy { idle_timeout: None }),
                since: Instant::now(),
                manifest: vec![1],
            }),
            cacheable: true,
            clean: false,
            pid: 42,
        };
        let mut state = UpstreamStream {
            _image_permit: None,
            decisions: Some((endpoint.clone(), log.clone())),
            prefix: None,
            stream: Some(socket),
            decoder: BodyDecoder::new(Framing::Chunked),
            pending: vec![],
            buf: vec![],
            keep_alive: true,
            port,
            pid: 42,
            pool: host.pool.clone(),
            host: host.clone(),
            active: Some(active),
            finished: false,
        };
        let mut frame = Vec::new();
        state
            .decoder
            .feed(b"2\r\nok\r\n0\r\n\r\n", &mut frame)
            .unwrap();
        assert_eq!(frame, b"ok");
        drop(state); // no subsequent EOF poll
        assert!(host.pool.take(port, 42).is_some());
        assert_eq!(host.last_healthy.lock().unwrap().unwrap().0, 42);

        tokio::time::timeout(Duration::from_secs(5), async {
            let (mut client, _) = listener.accept().await.unwrap();
            let mut request = vec![];
            while !request.ends_with(b"\r\n\r\n") {
                request.push(client.read_u8().await.unwrap());
            }
            let body = r#"{"instance":7,"decisions":[{"seq":3,"kind":"text","mode":"strict"}]}"#;
            client
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await
                .unwrap();
            while host.idle_image.lock().unwrap().is_none() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        let cursor = endpoint.decision_cursor.lock().await;
        assert_eq!((cursor.pid, cursor.instance, cursor.seq), (42, 7, 3));
        assert_eq!(log.snapshot(1, 0)["decisions"][0]["kind"], "text");
    }

    #[test]
    fn reports_only_dropped_names() {
        let forwarded = BTreeMap::from([
            ("OXE_METAL_TEST".into(), "1".into()),
            ("OXN_CONFIG".into(), "1".into()),
        ]);
        let names = [
            "HOME",
            "OXE_METAL_TEST",
            "OXN_CONFIG",
            "PATH",
            "OXE_MODEL_SHA256",
            "OXE_UPDATE_BASE_URL",
            "OXE_MODEL_DIR",
            "OXE_MODELS_DIR",
            "OXE_DESKTOP_RECLAIM",
        ]
        .map(OsString::from);
        assert!(ignored_names(names, &forwarded).is_empty());
        assert!(
            !super::child_environment(|_| Some("on".into())).contains_key("OXE_DESKTOP_RECLAIM")
        );
        assert_eq!(
            ignored_names(
                ["OXN_UNKNOWN", "OXE_LINE\nBREAK", "OTHER"].map(OsString::from),
                &forwarded
            ),
            ["OXE_LINE\\nBREAK", "OXN_UNKNOWN"]
        );
    }

    #[test]
    fn registered_image_routes_match_manifest() {
        use crate::models_cmd::{image_config, Config};
        use serde_json::json;
        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("weights");
        std::fs::write(&weights, b"stub").unwrap();
        for (arch, turbo) in [
            ("z-image-turbo", false),
            ("flux1-schnell", false),
            ("flux1-dev", false),
            ("flux2-klein", true),
        ] {
            let path = dir.path().join("manifest.json");
            let text = if arch.starts_with("flux1-") {
                "conditioning"
            } else {
                "text_encoder"
            };
            let raw = json!({"architecture":arch,"transformer":weights,text:weights,"vae":weights});
            std::fs::write(&path, raw.to_string()).unwrap();
            let model = image_config(path, &serde_json::from_value(raw).unwrap());
            assert_eq!(model.turbo_mode, turbo);
            let mut cfg = Config::empty(dir.path().join("models.toml"));
            cfg.binary = Some(std::env::current_exe().unwrap());
            cfg.models.insert("art".into(), model);
            let mut cfg = Config::parse(&dir.path().join("models.toml"), &cfg.to_toml()).unwrap();
            assert_eq!(cfg.models["art"].turbo_mode, turbo);
            cfg.models.get_mut("art").unwrap().turbo_mode = true;
            let host = super::Host::new(cfg).unwrap();
            let body = host.models_body();
            let rows = body["data"].as_array().unwrap();
            assert_eq!(rows.iter().any(|row| row["id"] == "art:turbo"), turbo);
            assert!(rows.iter().any(|row| row["mode"] == "strict"));
            assert!(rows
                .iter()
                .all(|row| (row["max_image_side"] == 1024) != turbo));
        }
    }

    fn image_endpoint(
        status: &'static str,
        content_type: &'static str,
        reply: String,
    ) -> (String, std::thread::JoinHandle<serde_json::Value>) {
        use std::io::{BufRead, BufReader, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let worker = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&stream);
            let mut len = 0;
            for line in reader.by_ref().lines() {
                let line = line.unwrap();
                if line.is_empty() {
                    break;
                }
                if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length: ") {
                    len = n.parse().unwrap();
                }
            }
            let mut body = vec![0; len];
            reader.read_exact(&mut body).unwrap();
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()
            )
            .unwrap();
            serde_json::from_slice(&body).unwrap()
        });
        (addr.to_string(), worker)
    }

    #[test]
    fn image_caption_file_preserves_output_and_size_and_ignores_keepalives() {
        let dir = tempfile::tempdir().unwrap();
        let caption = dir.path().join("sign.json");
        std::fs::write(&caption, "{}").unwrap();
        let output = dir.path().join("out.png");
        let reply = concat!(
            ": keepalive\n\n",
            "data: {\"type\":\"oxe.image.progress\",\"current\":1,\"total\":2}\n\n",
            ": keepalive\n\n",
            "data: {\"type\":\"image_generation.completed\",\"b64_json\":\"iVBORw0KGgo=\"}\n\n",
        );
        let (addr, worker) = image_endpoint("200 OK", "text/event-stream", reply.into());
        super::image(&[
            "--listen".into(),
            addr,
            "generate".into(),
            "art".into(),
            "--caption-file".into(),
            caption.display().to_string(),
            output.display().to_string(),
            "16:9".into(),
            "--progress".into(),
        ])
        .unwrap();
        let request = worker.join().unwrap();
        assert_eq!(request["model"], "art");
        assert_eq!(request["caption"], "{}");
        assert_eq!(request["prompt"], "");
        assert_eq!(request["size"], "16:9");
        assert_eq!(request["oxe_progress"], true);
        assert_eq!(std::fs::read(output).unwrap(), b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn image_cli_writes_jpeg_from_json_and_stream_completion() {
        use base64::{engine::general_purpose::STANDARD, Engine};
        let jpeg = [0xff, 0xd8, 0xff, 0xd9];
        let encoded = STANDARD.encode(jpeg);
        let dir = tempfile::tempdir().unwrap();
        for (name, content_type, reply) in [
            (
                "out.jpg",
                "application/json",
                serde_json::json!({"data":[{"b64_json":encoded}]}).to_string(),
            ),
            (
                "out.jpeg",
                "text/event-stream",
                format!(
                    "data: {}\n\n",
                    serde_json::json!({"type":"image_generation.completed", "b64_json":encoded}),
                ),
            ),
        ] {
            let output = dir.path().join(name);
            let (addr, worker) = image_endpoint("200 OK", content_type, reply);
            super::image(&[
                "--endpoint".into(),
                format!("http://{addr}/v1"),
                "generate".into(),
                "art:turbo".into(),
                "poster".into(),
                output.to_string_lossy().into_owned(),
                "--quality".into(),
                "medium".into(),
                "--steps".into(),
                "7".into(),
            ])
            .unwrap();
            let body = worker.join().unwrap();
            assert_eq!(body["quality"], "medium");
            assert_eq!(body["steps"], 7);
            assert_eq!(body["output_format"], "jpeg");
            assert_eq!(std::fs::read(output).unwrap(), jpeg);
        }
    }

    #[test]
    fn image_preserves_server_errors() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("out.png");
        for (status, message) in [
            ("400 Bad Request", "insufficient image memory"),
            ("503 Service Unavailable", "image worker busy"),
        ] {
            let reply = serde_json::json!({"error":{"message":message}}).to_string();
            let (addr, worker) = image_endpoint(status, "application/json", reply);
            let err = super::image(&[
                "--listen".into(),
                addr,
                "art".into(),
                "prompt".into(),
                output.display().to_string(),
            ])
            .unwrap_err();
            worker.join().unwrap();
            assert!(err.contains(message), "{err}");
            assert!(!output.exists());
        }
    }

    #[test]
    fn anthropic_api_key_is_scoped_to_messages_routes() {
        let access = super::ClientAccess {
            loopback_port: None,
            keys: vec![b"test".to_vec()],
        };
        let mut headers = hyper::HeaderMap::new();
        headers.insert("x-api-key", "test".parse().unwrap());
        for path in ["/v1/messages", "/v1/messages/count_tokens"] {
            assert!(access
                .rejection(&headers, server::anthropic::is_messages(path))
                .is_none());
        }
        assert_eq!(access.rejection(&headers, false).unwrap().status(), 401);
        headers.insert("x-api-key", "wrong".parse().unwrap());
        assert_eq!(access.rejection(&headers, true).unwrap().status(), 401);
    }

    #[test]
    fn inject_npu_env_respects_overrides_and_falls_back_cleanly() {
        let fake_info = || {
            Some(NpuDeviceInfo {
                fastrpc_lib: PathBuf::from("/usr/lib/libcdsprpc.so"),
                dsp_library_path: "/home/u/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73".into(),
            })
        };

        let mut image = BTreeMap::new();
        inject_npu_env_if_needed(true, &[], &mut image, fake_info);
        assert_eq!(image[std::ffi::OsStr::new("OXN_ATTENDED")], "1");
        // 1. `--oxe-npu-prefill auto` with NPU present injects defaults.
        let mut env = BTreeMap::new();
        inject_npu_env_if_needed(
            false,
            &["--oxe-npu-prefill".into(), "auto".into()],
            &mut env,
            fake_info,
        );
        assert_eq!(
            env.get(&OsString::from("OXN_ATTENDED")),
            Some(&OsString::from("1"))
        );
        assert_eq!(
            env.get(&OsString::from("FASTRPC_LIB")),
            Some(&OsString::from("/usr/lib/libcdsprpc.so"))
        );
        assert_eq!(
            env.get(&OsString::from("DSP_LIBRARY_PATH")),
            Some(&OsString::from(
                "/home/u/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73"
            ))
        );

        // 2. Existing user overrides win.
        let mut env_ov = BTreeMap::new();
        env_ov.insert(OsString::from("OXN_ATTENDED"), OsString::from("0"));
        env_ov.insert(
            OsString::from("FASTRPC_LIB"),
            OsString::from("/custom/lib.so"),
        );
        env_ov.insert(
            OsString::from("DSP_LIBRARY_PATH"),
            OsString::from("/custom/dsp"),
        );
        inject_npu_env_if_needed(
            false,
            &["--oxe-npu-prefill".into(), "auto".into()],
            &mut env_ov,
            fake_info,
        );
        assert_eq!(
            env_ov.get(&OsString::from("OXN_ATTENDED")),
            Some(&OsString::from("0"))
        );
        assert_eq!(
            env_ov.get(&OsString::from("FASTRPC_LIB")),
            Some(&OsString::from("/custom/lib.so"))
        );
        assert_eq!(
            env_ov.get(&OsString::from("DSP_LIBRARY_PATH")),
            Some(&OsString::from("/custom/dsp"))
        );

        // 3. Missing NPU hardware -> clean CPU-only fallback (no env injected).
        let mut env_none = BTreeMap::new();
        inject_npu_env_if_needed(
            false,
            &["--oxe-npu-prefill".into(), "auto".into()],
            &mut env_none,
            || None,
        );
        assert!(env_none.is_empty());

        // 4. CPU-only model args -> probe not needed, no env injected.
        let mut env_cpu = BTreeMap::new();
        inject_npu_env_if_needed(
            false,
            &["--engine".into(), "oxe".into()],
            &mut env_cpu,
            fake_info,
        );
        assert!(env_cpu.is_empty());
    }

    #[test]
    fn concurrency_defaults_to_two_is_bounded_and_persisted() {
        use crate::models_cmd::Config;
        let cfg = long_context_config();
        assert_eq!(cfg.models["demo"].max_concurrent, 2);
        let parse = |value: &str| {
            Config::parse(
                &cfg.path,
                &cfg.to_toml().replace(
                    "[models.demo]",
                    &format!("[models.demo]\nmax_concurrent = {value}"),
                ),
            )
        };
        for bad in ["0", "-1", "33", "true"] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        let one = parse("1").unwrap();
        assert_eq!(one.models["demo"].max_concurrent, 1);
        assert_eq!(Config::parse(&one.path, &one.to_toml()).unwrap(), one);
    }

    fn long_context_config() -> crate::models_cmd::Config {
        use crate::models_cmd::Config;
        let file = std::env::current_exe().unwrap();
        Config::parse(
            std::path::Path::new("models.toml"),
            &format!(
                r#"
binary = {file:?}
[models.demo]
model = {file:?}
arguments = ["--engine","stub","-c","4096","--session-ram-bytes","0"]
context_window = 4096
max_output = 1024
long_ctx_1m = true
[models.demo.allocation_budget]
kv_bytes_per_position = 11520
scratch_bytes = 0
mtp_state_bytes = 0
margin_bytes = 1
"#
            ),
        )
        .unwrap()
    }

    #[test]
    fn mesh_secret_only_reaches_opted_in_draft_worker() {
        for enabled in ["0", "1"] {
            let host = super::Host::with_child_env(long_context_config(), None, |key| {
                Some(
                    match key {
                        "OXE_MESH_SERVE_DRAFT" => enabled,
                        "OXE_MESH_DRAFTER" | "OXE_MESH_CFG_PEER" => "127.0.0.1:7890",
                        "OXE_MESH_SECRET" => "test-only",
                        _ => return None,
                    }
                    .to_string(),
                )
            })
            .unwrap();
            let env = &host.models["demo"].config.environment;
            assert_eq!(
                env.contains_key(std::ffi::OsStr::new("OXE_MESH_SECRET")),
                enabled == "1"
            );
            assert!(!env.contains_key(std::ffi::OsStr::new("OXE_MESH_CFG_PEER")));
            assert!(!host.base_environment.contains_key("OXE_MESH_SECRET"));
        }
    }
    #[test]
    fn documented_runtime_environment_survives_scrubbing() {
        let mut cfg = long_context_config();
        cfg.environment
            .insert("OXE_DESKTOP_RECLAIM".into(), "off".into());
        let host = super::Host::with_child_env(cfg, None, |key| {
            (key.starts_with("OX")
                || matches!(key, "FASTRPC_LIB" | "DSP_LIBRARY_PATH" | "SSH_AUTH_SOCK"))
            .then(|| format!("value-{key}"))
        })
        .unwrap();
        let env = &host.models["demo"].config.environment;
        assert!(!host.base_environment.contains_key("OXE_DESKTOP_RECLAIM"));
        assert!(!env.contains_key(std::ffi::OsStr::new("OXE_DESKTOP_RECLAIM")));
        for key in ["FASTRPC_LIB", "DSP_LIBRARY_PATH", "OXF_IO"] {
            let value = format!("value-{key}");
            assert_eq!(host.base_environment.get(key), Some(&value), "{key}");
            assert_eq!(
                env.get(std::ffi::OsStr::new(key)).and_then(|v| v.to_str()),
                Some(value.as_str()),
                "{key}"
            );
        }
        for key in server::startup_check::runtime_keys() {
            let value = format!("value-{key}");
            assert_eq!(host.base_environment.get(key), Some(&value), "{key}");
            // The stub must not activate the Qwen-only pager. Admission
            // resolves this one switch separately for each model.
            if key != "OXE_QWEN4_NVME_KV" && key != "OXE_MESH_CFG_PEER" {
                assert_eq!(
                    env.get(std::ffi::OsStr::new(key)).and_then(|v| v.to_str()),
                    Some(value.as_str()),
                    "{key}"
                );
            }
        }
        for line in include_str!("../../../docs/ENVIRONMENT.md").lines() {
            let Some(key) = line
                .strip_prefix("| `")
                .and_then(|s| s.split_once('`'))
                .map(|(k, _)| k)
            else {
                continue;
            };
            if !(key.starts_with("OXE_") || key.starts_with("OXN_") || key == "OXI_NPU_STATS")
                || line.ends_with(" build |")
                || (line.ends_with(" test |") && key != "OXE_FITQ_DECODE_3WAY")
                || matches!(
                    key,
                    "OXE_API_KEY"
                        | "OXE_API_KEY_FILE"
                        | "OXE_AUDIO_EXCLUSIVE"
                        | "OXE_CHANNEL"
                        | "OXE_CLUSTER_GATE_URL"
                        | "OXE_MESH_SECRET"
                        | "OXE_CLUSTER_IROH_KEY"
                        | "OXE_CLUSTER_IROH_LOCAL"
                        | "OXE_CLUSTER_JOIN_KEY_FILE"
                        | "OXE_CLUSTER_RELAY_URL"
                        | "OXE_DESKTOP_RECLAIM"
                        | "OXE_MCP_IMAGE_TIMEOUT_SECS"
                        | "OXE_MODELS_DIR"
                        | "OXE_MODEL_DIR"
                        | "OXE_MODEL_SHA256"
                        | "OXE_SERVE_FAKE_MEMORY"
                        | "OXE_UPDATE_BASE_URL"
                        | "OXE_UPDATE_CHANNEL"
                        | "OXE_WITH_MODEL"
                )
            {
                continue;
            }
            assert!(host.base_environment.contains_key(key), "{key}");
        }
        for key in [
            "OXE_API_KEY",
            "OXE_API_KEY_FILE",
            "OXE_CLUSTER_IROH_KEY",
            "OXE_MCP_IMAGE_TIMEOUT_SECS",
            "OXE_METAL_SECRET",
            "OXE_MESH_SECRET",
            "OXN_TOKEN",
            "OXE_TEST_MODEL",
            "OXE_MODEL_SHA256",
            "SSH_AUTH_SOCK",
        ] {
            assert_ne!(
                env.get(std::ffi::OsStr::new(key)).and_then(|v| v.to_str()),
                Some(format!("value-{key}").as_str()),
                "{key}"
            );
        }
    }

    #[test]
    fn supervised_child_inherits_nano_overrides() {
        let settings = [
            ("OXE_HYPIC_STITCH", "on"),
            ("OXE_NEMO_KV_FP8", "1"),
            ("OXE_KV_TQ4", "on"),
            ("OXE_ADAPTIVE_DRAFTER", "auto"),
            ("OXE_HOT_REWIND_RING", "auto"),
            ("OXE_HOT_REWIND_RING_MB", "32"),
            ("OXE_SNAPSHOT_DELTA_ZSTD", "1"),
            ("OXE_NEMO_METAL", "experimental"),
            ("OXE_NEMO_METAL_ASYNC", "on"),
            ("OXE_NEMO_DENSE_QUANT", "kl_arbitrage"),
            ("OXE_NEMO_METAL_OXMX4Z", "1"),
            ("OXE_NEMO_METAL_SPARSE_W2", "1"),
            ("OXE_NEMO_METAL_SPECTRAL_W1", "16"),
            ("OXE_NEMO_MXFP4_ZIP", "1"),
            ("OXE_NEMO_MXFP4_HOT_UNPACKED_SLOTS", "128"),
            ("OXE_NEMO_W1_SIGMA_PRUNE", "3.5"),
            ("OXE_NEMO_STQ_PATH", "/models/custom.oxstq"),
            ("OXE_NEMO_EAGLE3", "/models/overlay.safetensors"),
            ("OXE_COMPANION_TTL_SECS", "120"),
            ("OXE_METAL_MMA_PREFILL", "on"),
            ("OXE_METAL_PLE_ASYNC_L0", "off"),
            ("OXE_METAL_HEAD_EARLY_STOP", "1"),
            ("OXE_QWEN4_PLE_PERSIST_CACHE_MB", "256"),
            ("OXE_QWEN4_PLE_PACKED", "on"),
            ("OXE_QWEN4_OXQ2H", "auto"),
            ("OXE_QWEN4_OXQ2H_SKIP_R4", "auto"),
            ("OXE_QWEN4_STQ", "off"),
            ("OXE_QWEN4_STQ_PATH", "/models/custom.oxqstq"),
            ("OXE_QWEN4_STQ_SIDECAR", "/models/legacy.oxstq"),
            ("OXE_NEMO_DRAFT_RESIDENT_K", "4"),
            ("OXE_NEMO_DRAFT_RAW", "1"),
            ("OXE_NEMO_MISS_GATE", "on"),
            ("OXE_NEMO_MISS_GATE_MAX_COLD", "1"),
            ("OXE_NEMO_THREADS", "8"),
            ("OXE_NEMO_DECODE_THREADS", "4"),
            ("OXE_NEMO_DECODE_CORES", "0,2-4"),
            ("OXE_TOOL_ESCAPE_SAM", "1"),
            ("OXE_TOOL_SCHEMA_SPEC", "1"),
            ("OXE_MESH_WAVEFRONT", "1"),
            ("OXE_MESH_THUNDERBOLT_PREF", "1"),
            ("OXE_NEMO_FLEET_SPEC_AHEAD", "1"),
            ("OXE_NEMO_DRAFT_VOCAB", "0"),
            ("OXE_NEMO_MTP_COARSE2", "auto"),
            ("OXE_NEMO_LATIN_VOCAB_ONLY", "1"),
            ("OXE_QWEN4_LATIN_VOCAB_ONLY", "1"),
            ("OXE_QWEN4_ATTN_PREFETCH", "on"),
        ];
        // Isolate ambient overrides from concurrent tests.
        if settings
            .iter()
            .any(|(key, value)| std::env::var(key).as_deref() != Ok(*value))
        {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .arg("serve_cmd::tests::supervised_child_inherits_nano_overrides")
                .envs(settings)
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        let host = super::Host::new(long_context_config()).unwrap();
        let environment = &host.models["demo"].config.environment;
        for (key, value) in settings {
            assert_eq!(environment[std::ffi::OsStr::new(key)], value, "{key}");
        }
    }

    #[test]
    fn forwards_draft_batch_and_nano_hmx_switches_to_supervised_children() {
        let ambient = std::collections::BTreeMap::from([
            ("OXE_SPEC_SERIES", "1"),
            ("OXE_NEMO_CURATED", "1"),
            ("OXE_WORKSPACE_SAM", "/tmp/test repo"),
            ("OXE_ONLINE_FAST_WEIGHTS", "1"),
            ("OXE_ASYNC_DRAFT_OVERLAP", "0"),
            ("OXE_COMPILER_ORACLE", "1"),
            ("OXE_QUANTUM_FORK", "off"),
            ("OXE_FUTURE_TURN", "1"),
            ("OXE_FUTURE_TURN_ROOT", "/tmp/project"),
            ("OXE_METAL_KV_Q8_SELF", "1"),
            ("OXE_METAL_LONG_CHAIN_SEGMENT", "1"),
            ("OXE_TURN_STATE_LADDER", "1"),
            ("OXE_TURN_STATE_LADDER_MB", "256"),
            ("OXE_BATCH_MAX_SEQS", "8"),
            ("OXE_NEMO_MAX_BATCH", "8"),
            ("OXE_NEMO_EXPERT_RENDEZVOUS", "1"),
            ("OXE_QWEN4_HYBRID_COHORT", "1"),
            ("OXE_EXPERT_RENDEZVOUS", "1"),
            ("OXE_COHORT_KV_HYBRID", "1"),
            ("OXE_NEMO_HMX_WIDE_KBLK", "1"),
            ("OXE_NEMO_HMX_2PASS", "1"),
            ("OXE_NEMO_MIXER_TILE", "1024"),
            ("OXE_NEMO_ORACLE_PREFETCH", "auto"),
            ("OXE_NEMO_ORACLE_HORIZON", "3"),
        ]);
        let host = super::Host::with_child_env(long_context_config(), None, |key| {
            ambient.get(key).map(|value| value.to_string())
        })
        .unwrap();
        for id in ["demo", "demo:1m"] {
            let env = &host.models[id].config.environment;
            for (&key, &value) in &ambient {
                assert_eq!(env[std::ffi::OsStr::new(key)], value);
            }
        }
    }

    #[test]
    fn nano_admission_validates_child_quantization_before_opening_weights() {
        let mut cfg = long_context_config();
        cfg.models.get_mut("demo").unwrap().arguments[1] = "nemochonk".into();
        cfg.environment
            .insert("OXE_NEMO_DENSE_QUANT".into(), "invalid".into());
        let error = super::Host::new(cfg).err().expect("invalid child mode");
        assert!(error.contains("OXE_NEMO_DENSE_QUANT"), "{error}");
    }

    #[test]
    fn automatic_w4a8_requires_packable_moe_device_and_capability() {
        use oxe_control::advertise::*;
        let mut cfg = long_context_config();
        let m = cfg.models.get_mut("demo").unwrap();
        let caps = HostCapabilities {
            w4a8_moe_supported: true,
            ..Default::default()
        };
        let mut hw = super::profiles::Hardware {
            npu: true,
            moe: true,
            w4_bytes: 4096,
            ..Default::default()
        };
        assert!(!hw.automatic(m, &caps));
        m.arguments
            .extend(["--oxe-npu-prefill".into(), "auto".into()]);
        assert!(!hw.automatic(m, &Default::default()));
        assert!(hw.automatic(m, &caps));
        assert_eq!(
            m.fast_profile.resolve(4096, hw.automatic(m, &caps)).prefill,
            PrefillMode::W4a8Hmx
        );
        m.fast_profile.prefill = Some(PrefillMode::Auto);
        assert_eq!(
            m.fast_profile.resolve(4096, hw.automatic(m, &caps)).prefill,
            PrefillMode::Auto
        );
        hw.w4_bytes = 0;
        assert!(!hw.automatic(m, &caps));
        hw.qwen4 = true;
        assert!(hw.automatic(m, &caps));
        hw.npu = false;
        assert!(!hw.automatic(m, &caps));
    }

    #[test]
    fn bare_fast_route_can_use_its_own_launch() {
        use oxe_control::advertise::*;
        let mut cfg = long_context_config();
        let m = cfg.models.get_mut("demo").unwrap();
        m.strict_profile.alias = Some("demo:strict".into());
        m.fast_profile = VariantProfile {
            enabled: Some(true),
            alias: Some("demo".into()),
            prefill: Some(PrefillMode::W4a8Hmx),
            ..Default::default()
        };
        let host = super::Host::new(cfg).unwrap();
        assert_ne!(host.resolve_base("demo"), host.resolve_base("demo:strict"));
        assert_eq!(host.default_header("demo", false, false), Some("fast"));
        assert_eq!(
            host.default_header("demo:strict", false, false),
            Some("strict")
        );
    }
    #[test]
    fn catalog_cannot_supply_mesh_credentials() {
        let mut cfg = long_context_config();
        cfg.environment
            .insert("OXE_MESH_SECRET".into(), "test-only".into());
        assert!(super::Host::new(cfg).is_err());
    }
    #[test]
    fn typed_routes_round_trip_and_isolate_launch_flags() {
        use oxe_control::advertise::*;
        let mut cfg = long_context_config();
        cfg.recommended_model = Some("quick".into());
        let m = cfg.models.get_mut("demo").unwrap();
        m.arguments
            .extend(["--oxe-npu-prefill".into(), "auto".into()]);
        m.fast_profile = VariantProfile {
            alias: Some("quick".into()),
            prefill: Some(PrefillMode::W4a8Hmx),
            ..Default::default()
        };
        m.turbo_profile = VariantProfile {
            enabled: Some(true),
            prefill: Some(PrefillMode::W4a8W8a8Hmx),
            ..Default::default()
        };
        let text = cfg.to_toml();
        assert!(text.contains("[models.demo.fast]"));
        assert_eq!(cfg, super::Config::parse(&cfg.path, &text).unwrap());
        assert!(
            super::Config::parse(&cfg.path, &text.replace("demo.fast]", "demo.strict]")).is_err()
        );
        let forwarded = [
            "OXN_W4A8_MOE",
            "OXN_W8A8",
            "OXN_NEMO_MXFP4_HMX",
            "OXE_NPU_ATTN",
            "OXE_NPU_TRIPLE_MOE",
            "OXE_NPU_MOE",
            "OXE_NPU_ATTN_HYBRID_GPU_PERMILLE",
            "OXE_HTTP_BATCH_US",
            "OXE_SME2_ROUTERS",
            "OXE_VK_ATTN_F16",
            "OXE_METAL_MMA_PREFILL",
            "OXE_MINI_METAL_FLASH",
            "OXE_METAL_BATCH_QSA",
            "OXE_MINI_METAL_PANEL8",
            "OXE_MINI_METAL_SPANS",
            "OXE_NEMO_METAL_BUCKETS",
            "OXE_MLX_EXPERT_BUCKETS",
            "OXE_MLX_DIRECT_AUDIT",
            "OXE_QWEN4_METAL_SWARM",
            "OXE_KV_TYPE",
            "OXE_BATCH_SPEC",
            "OXE_QWEN4_MULTI_BATCH",
            "OXE_WEIGHTS_BACKING",
            "OXE_THP",
            "OXE_ATTN_FUSED_MIN_KV",
        ];
        let host = super::Host::with_child_env(cfg, None, |key| {
            forwarded.contains(&key).then(|| "1".into())
        })
        .unwrap();
        for (id, w4, w8) in [
            ("demo", "off", "off"),
            ("quick", "auto", "off"),
            ("demo:turbo", "auto", "auto"),
        ] {
            let launch = &host.models[id].config;
            assert_eq!(host.resolve_base(id), Some(id));
            assert_eq!(launch.term_grace.as_secs(), 8);
            assert!(launch.arguments.iter().any(|v| v == "--no-fast-alias"));
            assert!(launch
                .arguments
                .windows(2)
                .any(|p| p[0] == "--oxe-w4a8-moe" && p[1] == w4));
            assert!(launch
                .arguments
                .windows(2)
                .any(|p| p[0] == "--oxe-w8a8" && p[1] == w8));
            for key in forwarded {
                assert_eq!(launch.environment[std::ffi::OsStr::new(key)], "1");
            }
        }
        assert_eq!(host.recommended().as_deref(), Some("quick"));
        let data = host.models_body();
        assert_eq!(data["data"][1]["base_id"], "demo");
        assert_eq!(data["data"][1]["reload_on_switch"], true);
        assert_eq!(data["data"][1]["prefill"], "w4a8_hmx");
        let rows = data["data"].as_array().unwrap();
        for (row, id, title, switch) in [
            (&rows[0], "demo", "Exact", "instant"),
            (&rows[1], "quick", "Fast", "reloads_model"),
            (&rows[2], "demo:turbo", "Turbo", "reloads_model"),
            (&rows[3], "demo:1m", "1M Context", "reloads_model"),
        ] {
            assert_eq!(row["id"], id);
            let info = &row["oxe_mode_info"];
            assert_eq!(info["title"], title);
            assert_eq!(info["switch_behavior"], switch);
            assert_eq!(row["description"], info["summary"]);
            for key in [
                "quality",
                "speed",
                "when_to_use",
                "prefill_label",
                "kv_label",
                "placement_label",
            ] {
                assert!(
                    info[key].as_str().is_some_and(|value| !value.is_empty()),
                    "{key}"
                );
            }
        }
        let mut legacy = rows[1].as_object().unwrap().clone();
        legacy.remove("description").unwrap();
        legacy.remove("oxe_mode_info").unwrap();
        assert_eq!(
            serde_json::Value::Object(legacy),
            serde_json::json!({
                "id":"quick","object":"model","created":0,"owned_by":"local",
                "context_window":4096,"context_length":4096,"max_output":1024,
                "base_id":"demo","mode":"fast","kind":"text","reload_on_switch":true,
                "prefill":"w4a8_hmx","placement":"auto","kv_mode":"default"
            })
        );
        assert_eq!(rows[1]["oxe_mode_info"]["prefill_label"], "AI chip (Fast)");
        assert_eq!(rows[3]["oxe_mode_info"]["kv_label"], "SSD overflow");
        let codex = host.codex_models();
        assert_eq!(codex[3]["display_name"], "demo:1m (1M Context)");
        for row in &codex[1..] {
            assert!(row["description"]
                .as_str()
                .unwrap()
                .contains("Reloads on switch"));
        }
    }

    #[test]
    fn retention_ignores_only_ephemeral_launch_details() {
        let make = || super::Host::new(long_context_config()).unwrap();
        let host = make();
        let mut next = make();
        assert!(host.can_retain(&next, "demo"));
        next.models
            .get_mut("demo")
            .unwrap()
            .config
            .arguments
            .push("--kv-grow".into());
        assert!(!host.can_retain(&next, "demo"));
        let mut next = make();
        next.models
            .get_mut("demo")
            .unwrap()
            .config
            .environment
            .insert("OXN_W8A8".into(), "auto".into());
        assert!(!host.can_retain(&next, "demo"));
        let mut next = make();
        next.base_environment
            .insert("OXE_QWEN4_ONLINE_DISTILL".into(), "1".into());
        assert!(!host.can_retain(&next, "demo"));
        let mut next = make();
        next.models
            .get_mut("demo")
            .unwrap()
            .required_available_bytes += 1;
        assert!(!host.can_retain(&next, "demo"));
        let mut cfg = long_context_config();
        cfg.models
            .insert("other".into(), cfg.models["demo"].clone());
        assert!(host.can_retain(&super::Host::new(cfg).unwrap(), "demo"));
    }

    #[test]
    fn long_context_sister_has_its_own_launch_and_paged_budget() {
        use crate::models_cmd::Config;
        let path = std::path::Path::new("models.toml");
        let cfg = Config::parse(path, &long_context_config().to_toml()).unwrap();
        let collision = cfg.to_toml().replace(
            "long_ctx_1m = true",
            "long_ctx_1m = true\nfast_alias = \"demo:1m\"",
        );
        assert!(Config::parse(path, &collision)
            .unwrap_err()
            .contains("collides"));
        let host = super::Host::new(cfg).unwrap();
        let id = "demo:1m";
        assert_eq!(host.resolve_base(id), Some(id));
        assert_eq!(
            host.discovery()["model_limits"][id]["context_window"],
            1048576
        );
        assert_eq!(
            host.discovery()["model_limits"][id]["capabilities"]["prefill_only"],
            true
        );
        let launch = &host.models[id].config;
        assert!(launch
            .arguments
            .windows(2)
            .any(|a| a[0] == "--ctx-size" && a[1] == "1048576"));
        // The fixture uses a stub. A non-Qwen child must never inherit paging.
        assert!(!launch
            .environment
            .contains_key(std::ffi::OsStr::new("OXE_QWEN4_NVME_KV")));
        let mut m = host.cfg.models[id].clone();
        let fixed = m.allocation_budget.scratch_bytes + 1;
        let cost = |m: &crate::models_cmd::ModelConfig, mode: &str, mb: &str| {
            super::required_memory(
                m,
                0,
                true,
                &std::collections::BTreeMap::from([
                    ("OXE_QWEN4_NVME_KV".into(), mode.into()),
                    ("OXE_QWEN4_NVME_KV_CACHE_MB".into(), mb.into()),
                ]),
                false,
                0,
            )
            .unwrap()
                - fixed
        };
        assert_eq!(cost(&m, "auto", ""), (256 + 64 + 640) << 20);
        assert_eq!(cost(&m, "on", "128"), (128 + 64 + 640) << 20);
        assert_eq!(cost(&m, "off", ""), 11520u64 << 20);
        m.context_window = 65536;
        assert_eq!(cost(&m, "auto", ""), 65536 * 11520);
    }

    #[test]
    fn qwen4_draft_budget_needs_a_pack_and_charges_auto() {
        let model = long_context_config().models["demo"].clone();
        let cost = |env: &std::collections::BTreeMap<String, String>| {
            super::required_memory(&model, 0, true, env, false, 0).unwrap()
        };
        let mut env = std::collections::BTreeMap::new();
        let base = cost(&env);
        env.insert("OXE_QWEN4_ONLINE_DISTILL".into(), "auto".into());
        assert_eq!(cost(&env), base);
        env.insert("OXE_QWEN4_VTCM_DRAFTER".into(), "base".into());
        assert_eq!(cost(&env) - base, 240 << 20);
        env.insert("OXE_QWEN4_ONLINE_DISTILL".into(), "0".into());
        assert_eq!(cost(&env) - base, 48 << 20);
    }

    #[test]
    fn qwen4_paged_budget_charges_the_full_cache_even_when_larger_than_unpaged_kv() {
        let mut model = long_context_config().models["demo"].clone();
        model.context_window = 131_072;
        let cost = |mode: &str| {
            let env = std::collections::BTreeMap::from([
                ("OXE_QWEN4_NVME_KV".into(), mode.into()),
                ("OXE_QWEN4_NVME_KV_CACHE_MB".into(), "2048".into()),
            ]);
            super::required_memory(&model, 0, true, &env, false, 0).unwrap()
                - model.allocation_budget.margin_bytes
        };
        // Q8 K/V versus the Clock arena, pooled indexer and pager overhead.
        assert_eq!(cost("off"), 1440 << 20);
        assert_eq!(cost("on"), (2048u64 + 80 + 64) << 20);
    }

    #[test]
    fn fast_alias_maps_to_base_id_advertises_both_and_passes_cli_flag() {
        use super::Host;
        use crate::models_cmd::{Budget, Config, ModelConfig};

        let dir = std::env::temp_dir().join(format!("oxe-v0510-serve-fast-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let weights = dir.join("demo.gguf");
        std::fs::write(&weights, b"synthetic weights").unwrap();
        let bin = dir.join("oxe-server");
        std::fs::write(&bin, b"#!/bin/sh\n").unwrap();

        let mut cfg = Config::empty(dir.join("models.toml"));
        cfg.binary = Some(bin);
        cfg.models.insert(
            "demo".into(),
            ModelConfig {
                max_concurrent: 1,
                model: weights,
                arguments: vec!["--engine".into(), "stub".into()],
                context_window: 4096,
                max_output: 1024,
                allocation_budget: Budget {
                    kv_bytes_per_position: 1024,
                    scratch_bytes: 0,
                    mtp_state_bytes: 0,
                    margin_bytes: 1048576,
                },
                fast_alias: None,
                fast_mode: true,
                long_ctx_1m: false,
                advertised: true,
                strict_profile: Default::default(),
                fast_profile: Default::default(),
                turbo_profile: Default::default(),
                turbo_alias: None,
                turbo_mode: false,
            },
        );

        let host = Host::new(cfg).unwrap();
        assert_eq!(host.resolve_base("demo"), Some("demo"));
        assert_eq!(host.resolve_base("demo:strict"), Some("demo"));
        assert_eq!(host.resolve_base("demo:fast"), Some("demo"));
        assert_eq!(host.resolve_base("unknown"), None);

        let list = host.models_body();
        let ids: Vec<&str> = list["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["demo", "demo:fast"]);
        assert_eq!(list["data"][1]["reload_on_switch"], false);
        assert_eq!(
            list["data"][1]["oxe_mode_info"]["switch_behavior"],
            "instant"
        );

        // Host::new passes `--fast-alias demo:fast` to oxe-server argv.
        let args: Vec<String> = host.models["demo"]
            .config
            .arguments
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(
            args.windows(2)
                .any(|w| w[0] == "--fast-alias" && w[1] == "demo:fast"),
            "missing --fast-alias demo:fast in {args:?}"
        );

        let codex = host.codex_models();
        assert_eq!(codex.len(), 2);
        assert_eq!(codex[0]["slug"], "demo");
        assert_eq!(codex[0]["visibility"], "list");
        assert_eq!(codex[0]["context_window"], 4096);
        assert_eq!(
            codex[0]["additional_speed_tiers"],
            serde_json::json!(["fast"])
        );
        assert_eq!(codex[0]["service_tiers"][0]["id"], "priority");
        assert_eq!(codex[1]["slug"], "demo:fast");
        assert_eq!(codex[1]["display_name"], "demo:fast (Fast)");
        assert_eq!(codex[1]["visibility"], "list");
        assert_eq!(codex[1]["priority"], 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn turbo_alias_maps_to_base_id_and_advertises_in_models() {
        use super::Host;
        use crate::models_cmd::{Budget, Config, ModelConfig};

        let dir =
            std::env::temp_dir().join(format!("oxe-v0511-serve-turbo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let weights = dir.join("demo.gguf");
        std::fs::write(&weights, b"synthetic weights").unwrap();
        let bin = dir.join("oxe-server");
        std::fs::write(&bin, b"#!/bin/sh\n").unwrap();

        let mut cfg = Config::empty(dir.join("models.toml"));
        cfg.binary = Some(bin);
        cfg.models.insert(
            "demo".into(),
            ModelConfig {
                max_concurrent: 1,
                model: weights,
                arguments: vec!["--engine".into(), "stub".into()],
                context_window: 4096,
                max_output: 1024,
                allocation_budget: Budget {
                    kv_bytes_per_position: 1024,
                    scratch_bytes: 0,
                    mtp_state_bytes: 0,
                    margin_bytes: 1048576,
                },
                fast_alias: None,
                fast_mode: true,
                long_ctx_1m: false,
                advertised: true,
                strict_profile: Default::default(),
                fast_profile: Default::default(),
                turbo_profile: Default::default(),
                turbo_alias: None,
                turbo_mode: true,
            },
        );

        let mut host = Host::new(cfg).unwrap();
        let discovery = host.discovery();
        assert_eq!(
            discovery["model_limits"]["demo:turbo"]["context_window"],
            4096
        );
        assert_eq!(
            discovery["model_limits"]["demo"]["capabilities"]["snapshot_hint"],
            server::cache::MAX_SNAP
        );
        assert_eq!(discovery["oxe_hints"]["prefill_only"], true);
        assert!(discovery["active_model"].is_null());
        assert_eq!(host.resolve_base("demo"), Some("demo"));
        assert_eq!(host.resolve_base("demo:fast"), Some("demo"));
        assert_eq!(host.resolve_base("demo:turbo"), Some("demo"));
        assert_eq!(
            host.default_header("demo:turbo", false, false),
            Some("turbo")
        );
        assert_eq!(host.default_header("demo:turbo", true, false), None);
        assert!(host.models["demo"]
            .config
            .arguments
            .windows(2)
            .any(|w| w[0] == "--turbo-alias" && w[1] == "demo:turbo"));
        assert_eq!(host.default_header("demo:fast", false, false), None);
        assert_eq!(host.default_header("demo", false, false), None);

        let list = host.models_body();
        let ids: Vec<&str> = list["data"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, vec!["demo", "demo:fast", "demo:turbo"]);
        for mode in ["fast", "turbo"] {
            host.routes.insert(
                "fast-default-model".into(),
                ("fast-default-model".into(), mode),
            );
            assert_eq!(
                host.default_header("fast-default-model", false, false),
                Some(mode)
            );
            let (name, explicit) =
                super::extract_route(br#"{"model":"fast-default-model","oxe_mode":"strict"}"#)
                    .unwrap();
            assert_eq!(host.default_header(&name.unwrap(), explicit, false), None);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn extract_model_matches_dom_on_complex_nested_escaped_and_invalid_json() {
        let extract_model = |b: &[u8]| super::extract_route(b).map(|r| r.0);
        assert!(
            super::extract_route(br#"{"model":"fast-default-model","oxe_\u006dode":"strict"}"#)
                .unwrap()
                .1
        );
        assert!(
            !super::extract_route(br#"{"nested":{"oxe_mode":"strict"}}"#)
                .unwrap()
                .1
        );
        use serde_json::Value;

        let dom_extract = |raw: &[u8]| -> Result<Option<String>, ()> {
            let v: Value = serde_json::from_slice(raw).map_err(|_| ())?;
            Ok(v.get("model").and_then(Value::as_str).map(str::to_owned))
        };

        let big_msg = "x".repeat(200_000);
        let huge = format!(
            r#"{{"messages":[{{"role":"system","content":"{big_msg}"}},{{"role":"user","model":"nested-wrong","content":"\"model\":\"fake\""}}],"tools":[{{"type":"function","function":{{"name":"f","parameters":{{"properties":{{"model":{{"type":"string"}}}}}}}}}}],"temperature":0.7e-1,"flag":true,"empty":null,"model":"qwen4-35b-a3b:turbo"}}"#
        );

        let valid_cases: Vec<&[u8]> = vec![
            br#"{"model":"tiny","messages":[]}"#,
            br#"  { "messages" : [ { "model" : "nested" } ] , "model" : "outer" }  "#,
            br#"{"mod\u0065l": "escaped-key"}"#,
            br#"{"model": "qwen4\u003afast\\\"\n\uD83D\uDE80"}"#,
            br#"{"model": "first", "model": "second"}"#,
            br#"{"model": "first", "model": null}"#,
            br#"{"model": 123}"#,
            br#"{"messages": []}"#,
            br#"{}"#,
            br#"[1, 2, 3]"#,
            br#""just a string""#,
            br#"true"#,
            br#"null"#,
            br#"{"a": -0.0, "b": 1e+10, "c": -42, "model": "num-test"}"#,
            huge.as_bytes(),
        ];

        for case in valid_cases {
            let expected = dom_extract(case).expect("valid JSON");
            let actual = extract_model(case).expect("scanner must accept valid JSON");
            assert_eq!(
                actual,
                expected,
                "mismatch on {:?}",
                &case[..case.len().min(120)]
            );
        }

        let invalid_cases: &[&[u8]] = &[
            b"",
            b"   ",
            b"{",
            br#"{"model":"tiny",}"#,
            br#"{"model":"tiny"} trailing"#,
            br#"{"model":"unterminated"#,
            br#"{"model":"bad\xescape"}"#,
            br#"{"model":"\uD800"}"#,
            br#"{"model":"\uDC00"}"#,
            b"{\"model\":\"raw\nnewline\"}",
            b"{\"model\":\"ctrl\x01char\"}",
            br#"{"model":"tiny","n":01}"#,
            br#"{"model":"tiny","n":1.}"#,
            br#"{"model":"tiny","n":1e}"#,
            br#"{"model":tru}"#,
            &[b'{', b'"', b'm', b'"', b':', 0xFF, b'}'],
        ];

        for case in invalid_cases {
            assert!(
                dom_extract(case).is_err(),
                "test case should be invalid JSON: {case:?}"
            );
            assert!(
                extract_model(case).is_err(),
                "scanner must reject invalid JSON: {case:?}"
            );
        }
    }

    #[test]
    fn upstream_pool_reuses_keep_alive_and_recovers_from_stale_close() {
        use super::{build_upstream_head, open_upstream, read_stream, UpstreamPool};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            // 1. Keep-alive server: two sequential requests share 1 TCP connection.
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            let accepts = Arc::new(AtomicUsize::new(0));
            let accepts_srv = accepts.clone();
            let server = tokio::spawn(async move {
                let (stream, _) = listener.accept().await.unwrap();
                accepts_srv.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                for i in 0..2 {
                    let mut req = Vec::new();
                    loop {
                        let n = read_stream(&stream, &mut buf).await.unwrap();
                        if n == 0 {
                            return;
                        }
                        req.extend_from_slice(&buf[..n]);
                        if req.windows(4).any(|w| w == b"\r\n\r\n") {
                            break;
                        }
                    }
                    let req_str = String::from_utf8_lossy(&req);
                    assert!(req_str.contains("Connection: keep-alive"));
                    assert!(req_str.contains("X-Oxe-Session: sess-42"));
                    assert!(req_str.contains("X-Oxe-Mode: turbo"));
                    let payload = format!(": keepalive\n\ndata: turn-{i}\n\n");
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                        payload.len(),
                        payload
                    );
                    super::write_all_vectored(&stream, resp.as_bytes(), &[])
                        .await
                        .unwrap();
                }
            });

            let pool = UpstreamPool::default();
            let headers = vec![
                ("X-Oxe-Session", "sess-42".to_string()),
                ("X-Oxe-Mode", "turbo".to_string()),
            ];
            let body = br#"{"model":"demo:turbo"}"#;
            for i in 0..2 {
                let head =
                    build_upstream_head("/v1/chat/completions", port, "tok", &headers, body.len())
                        .unwrap();
                let mut opened = open_upstream(&pool, port, 999, head.as_bytes(), body)
                    .await
                    .unwrap();
                assert_eq!(opened.status, 200);
                assert!(opened.keep_alive);
                let mut out = Vec::new();
                if !opened.pending.is_empty() {
                    opened.decoder.feed(&opened.pending, &mut out).unwrap();
                }
                let mut tmp = [0u8; 4096];
                while !opened.decoder.done() {
                    let n = read_stream(&opened.stream, &mut tmp).await.unwrap();
                    assert!(n > 0);
                    opened.decoder.feed(&tmp[..n], &mut out).unwrap();
                }
                assert_eq!(String::from_utf8(out).unwrap(), format!(": keepalive\n\ndata: turn-{i}\n\n"));
                assert!(opened.decoder.clean_eof());
                pool.put(port, 999, opened.stream);
            }
            server.await.unwrap();
            assert_eq!(
                accepts.load(Ordering::SeqCst),
                1,
                "both requests must reuse one HTTP/1.1 keep-alive connection"
            );

            // 2. Stale-close server: closes socket immediately after response without sending
            // `Connection: close` (just like the Python fake). Second request must reconnect.
            let listener2 = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port2 = listener2.local_addr().unwrap().port();
            let server2 = tokio::spawn(async move {
                for i in 0..2 {
                    let (stream, _) = listener2.accept().await.unwrap();
                    let mut buf = [0u8; 4096];
                    let _ = read_stream(&stream, &mut buf).await.unwrap();
                    let payload = format!("ok-{i}");
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
                        payload.len(),
                        payload
                    );
                    super::write_all_vectored(&stream, resp.as_bytes(), &[])
                        .await
                        .unwrap();
                    // Drop immediately without `Connection: close` header.
                }
            });

            let pool2 = UpstreamPool::default();
            for i in 0..2 {
                let head = build_upstream_head("/v1/chat/completions", port2, "tok", &[], body.len())
                    .unwrap();
                let mut opened = open_upstream(&pool2, port2, 1001, head.as_bytes(), body)
                    .await
                    .unwrap();
                let mut out = Vec::new();
                if !opened.pending.is_empty() {
                    opened.decoder.feed(&opened.pending, &mut out).unwrap();
                }
                let mut tmp = [0u8; 1024];
                while !opened.decoder.done() {
                    let n = read_stream(&opened.stream, &mut tmp).await.unwrap();
                    opened.decoder.feed(&tmp[..n], &mut out).unwrap();
                }
                assert_eq!(String::from_utf8(out).unwrap(), format!("ok-{i}"));
                pool2.put(port2, 1001, opened.stream);
            }
            server2.await.unwrap();
        });
    }

    #[test]
    fn acquire_fast_path_skips_proc_probes_when_resident_and_freshly_healthy() {
        use super::{sample, Host, Probe};
        use crate::models_cmd::{Budget, Config, ModelConfig};
        use oxe_supervisor::lifecycle::MemorySample;
        use std::io;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::Instant;

        struct CountingProbe {
            host_calls: Arc<AtomicUsize>,
            child_calls: Arc<AtomicUsize>,
        }
        impl Probe for CountingProbe {
            fn host(&self) -> io::Result<MemorySample> {
                self.host_calls.fetch_add(1, Ordering::SeqCst);
                Ok(sample())
            }
            fn child(&self, _pid: u32) -> io::Result<MemorySample> {
                self.child_calls.fetch_add(1, Ordering::SeqCst);
                Ok(sample())
            }
            fn host_memory_mode(&self) -> bool {
                false
            }
        }

        let dir = std::env::temp_dir().join(format!("oxe-v0511-fast-acq-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let weights = dir.join("demo.gguf");
        std::fs::write(&weights, b"synthetic weights").unwrap();

        let mut cfg = Config::empty(dir.join("models.toml"));
        cfg.binary = Some(PathBuf::from("/bin/sleep"));
        cfg.models.insert(
            "demo".into(),
            ModelConfig {
                max_concurrent: 2,
                model: weights,
                arguments: vec!["60".into()],
                context_window: 4096,
                max_output: 1024,
                allocation_budget: Budget {
                    kv_bytes_per_position: 1024,
                    scratch_bytes: 0,
                    mtp_state_bytes: 0,
                    margin_bytes: 1048576,
                },
                fast_alias: None,
                fast_mode: false,
                long_ctx_1m: false,
                advertised: true,
                strict_profile: Default::default(),
                fast_profile: Default::default(),
                turbo_profile: Default::default(),
                turbo_alias: None,
                turbo_mode: false,
            },
        );

        let mut host = Host::new(cfg).unwrap();
        // Use synthetic memory mode (no host cgroup scope launcher) and clean /bin/sleep args.
        let synthetic_lc = oxe_supervisor::lifecycle::Lifecycle::new(
            host.cfg.max_waiters,
            oxe_supervisor::lifecycle::Policy { idle_timeout: None },
        );
        host.gate = synthetic_lc.requests();
        host.lifecycle = std::sync::Mutex::new(synthetic_lc);
        host.models.get_mut("demo").unwrap().config.arguments = vec!["60".into()];
        let host_calls = Arc::new(AtomicUsize::new(0));
        let child_calls = Arc::new(AtomicUsize::new(0));
        host.probe = Box::new(CountingProbe {
            host_calls: host_calls.clone(),
            child_calls: child_calls.clone(),
        });

        // Transition lifecycle to Ready directly via synthetic health.
        {
            let mut lc = host.lifecycle.lock().unwrap();
            let m = host.models["demo"].clone();
            lc.load(m, Instant::now(), Ok(sample())).unwrap();
            lc.poll(Instant::now(), Ok(sample()), || Ok(true)).unwrap();
            let pid = lc.status().pid.unwrap();
            assert_eq!(lc.status().state, oxe_supervisor::State::Ready);
            host.record_healthy(pid, Instant::now());
        }

        let pid = host.lifecycle.lock().unwrap().status().pid.unwrap();
        assert_eq!(host.discovery()["active_model"], "demo");
        *host.sleeping.lock().unwrap() = Some((pid, 35, 2048));
        let sleeping = host.discovery();
        assert_eq!(sleeping["state"], "hibernated");
        assert!(sleeping["active_model"].is_null());
        assert_eq!(sleeping["hibernated_models"][0]["warm_kv_tokens"], 35);
        assert_eq!(sleeping["hibernated_models"][0]["rss_bytes"], 2048);
        *host.sleeping.lock().unwrap() = Some((pid.wrapping_add(1), 35, 2048));
        assert_eq!(host.discovery()["active_model"], "demo");
        *host.sleeping.lock().unwrap() = None;

        let host = Arc::new(host);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let active = host.acquire("demo").await.unwrap();
            assert_eq!(host_calls.load(Ordering::SeqCst), 0);
            assert_eq!(child_calls.load(Ordering::SeqCst), 0);
            assert_eq!(host.active_requests.load(Ordering::SeqCst), 1);
            let second = host.acquire("demo").await.unwrap();
            assert_eq!(second.pid, active.pid);
            {
                let mut queued = std::pin::pin!(host.acquire("demo"));
                assert!(futures_util::FutureExt::now_or_never(queued.as_mut()).is_none());
                assert_eq!(host.discovery()["queued_requests"], 1);
            }
            assert_eq!(host.discovery()["queued_requests"], 0);
            assert!(host
                .audio_group(|llm| audio_fits(16 << 30, 12 << 30, sample(), llm, 8 << 30))
                .is_none());
            let audio = host
                .audio_group(|llm| audio_fits(32 << 30, 26 << 30, sample(), llm, 8 << 30))
                .expect("audio shares a busy group");
            assert_eq!(audio.pid, pid);
            // Exclusive fallback waits for audio as well as both chats.
            let mut writer = std::pin::pin!(host.exclusive());
            assert!(futures_util::FutureExt::now_or_never(writer.as_mut()).is_none());
            drop(active);
            assert!(futures_util::FutureExt::now_or_never(writer.as_mut()).is_none());
            drop(second);
            assert!(futures_util::FutureExt::now_or_never(writer.as_mut()).is_none());
            drop(audio);
            assert!(futures_util::FutureExt::now_or_never(writer.as_mut())
                .unwrap()
                .is_ok());
            assert_eq!(host.active_requests.load(Ordering::SeqCst), 0);
            let idle = host.audio_group(|_| true).expect("pin idle child");
            let chat = host.acquire("demo").await.unwrap();
            assert_eq!(chat.pid, idle.pid);
            drop(chat);
            drop(idle);
        });

        let _ = host.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audio_requires_both_budgets_margin_and_no_swap() {
        use super::{sample, MemorySample};
        let gib = 1u64 << 30;
        let fits = |total: u64, headroom: u64, s| {
            audio_fits(total * gib, headroom * gib, s, 12 * gib, 8 * gib)
        };
        assert!(fits(32, 21, sample()));
        assert!(!fits(16, 21, sample()));
        assert!(!fits(32, 20, sample()));
        assert!(!fits(
            32,
            32,
            MemorySample {
                available_bytes: 20 * gib,
                ..sample()
            }
        ));
        assert!(!fits(
            32,
            32,
            MemorySample {
                swap_limit_zero: false,
                ..sample()
            }
        ));
        assert!(!audio_fits(32 * gib, u64::MAX, sample(), u64::MAX, 1));
    }
}

fn child_engine_telemetry(reply: Value) -> oxe_control::status::EngineTelemetry {
    let backend = [
        &reply["active_backend"],
        &reply["throughput"]["silicon"]["active_backend"],
    ]
    .into_iter()
    .filter_map(Value::as_str)
    .map(str::trim)
    .find(|s| !s.is_empty() && !s.eq_ignore_ascii_case("unknown"))
    .map(str::to_owned);
    let mut info =
        serde_json::from_value::<oxe_control::status::EngineTelemetry>(reply).unwrap_or_default();
    info.active_backend = backend;
    info
}

#[test]
fn child_backend_uses_silicon_when_top_level_is_missing() {
    for (top, expected) in [
        (Value::Null, "CPU"),
        (json!(" "), "CPU"),
        (json!("Metal"), "Metal"),
    ] {
        let mut throughput = json!(oxe_control::status::ThroughputTelemetry::default());
        throughput["silicon"] = json!({"active_backend":"CPU"});
        let info = child_engine_telemetry(json!({"active_backend":top, "throughput":throughput,
            "expert_slots_per_layer":4, "experts_per_layer":256}));
        assert_eq!(info.active_backend.as_deref(), Some(expected));
        assert_eq!(
            (info.expert_slots_per_layer, info.experts_per_layer),
            (Some(4), Some(256))
        );
    }
}

fn apply_mesh_status(status: &mut Value, peers: &Value, decoding: bool) {
    let known = |s: &&str| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("unknown");
    let backend = status["throughput"]["silicon"]["active_backend"]
        .as_str()
        .filter(known)
        .or_else(|| status["active_backend"].as_str().filter(known))
        .or_else(|| (decoding || peers.as_array().is_some_and(|p| !p.is_empty())).then_some("CPU"))
        .map(str::to_owned);
    if let Some(name) = &backend {
        status["active_backend"] = json!(name);
    }
    // An idle child has no throughput sample. Do not synthesize a partial one.
    if let Some(silicon) = status
        .pointer_mut("/throughput/silicon")
        .and_then(Value::as_object_mut)
    {
        if let Some(name) = backend {
            silicon.insert("active_backend".into(), name.into());
        }
        silicon.insert("mesh_peers".into(), peers.clone());
    }
}

#[test]
fn mesh_cpu_fallback_preserves_acceleration() {
    for name in [
        "Metal prefill",
        "Hexagon NPU prefill",
        "Vulkan",
        "unknown",
        "",
    ] {
        let mut status = json!({"throughput":{"silicon":{"active_backend":name}}});
        let peers = json!([{"healthy":true,"state":"prefill"}]);
        apply_mesh_status(&mut status, &peers, false);
        let expected = if matches!(name, "unknown" | "") {
            "CPU"
        } else {
            name
        };
        assert_eq!(status["active_backend"], expected);
        assert_eq!(status["throughput"]["silicon"]["active_backend"], expected);
        assert_eq!(status["throughput"]["silicon"]["mesh_peers"], peers);
    }
    let mut status = json!({});
    apply_mesh_status(&mut status, &json!([]), true);
    assert_eq!(status["active_backend"], "CPU");
    assert!(status.get("throughput").is_none());
}
